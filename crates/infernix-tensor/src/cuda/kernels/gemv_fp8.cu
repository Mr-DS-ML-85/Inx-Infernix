// ══════════════════════════════════════════════════════════════════════════════
// GEMV FP8 — FP8 E4M3/E5M2 matrix-vector multiply
// ══════════════════════════════════════════════════════════════════════════════
//
// FP8 E4M3: 1 sign + 4 exponent + 3 mantissa bits
// FP8 E5M2: 1 sign + 5 exponent + 2 mantissa bits
//
// Pattern: Read FP8 weight, dequantize to FP16/FP32, multiply with FP16/FP32 input
// This is simpler than Q4_K because FP8 is already in a standard format.

extern "C" __global__ void gemv_fp8_e4m3_f32(
    const char* __restrict__ weights,    // FP8 E4M3 weights [rows x cols]
    const float* __restrict__ input,     // FP32 input vector [cols]
    float* __restrict__ output,          // FP32 output vector [rows]
    const float* __restrict__ scale,     // Per-tensor or per-block scale
    int rows,
    int cols,
    int scale_stride  // For per-block: stride between block scales
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    
    // Determine which scale to use
    int scale_idx = (scale_stride > 0) ? (row / scale_stride) : 0;
    float s = scale[scale_idx];

    // Process 4 elements at a time (128-bit loads)
    int col = 0;
    for (; col + 3 < cols; col += 4) {
        // Load 4 FP8 bytes (1 byte each)
        char4 fp8_vals = *reinterpret_cast<const char4*>(&weights[row * cols + col]);
        
        // Dequantize each FP8 E4M3 to float
        float4 vals;
        vals.x = fp8_e4m3_to_float(fp8_vals.x) * s;
        vals.y = fp8_e4m3_to_float(fp8_vals.y) * s;
        vals.z = fp8_e4m3_to_float(fp8_vals.z) * s;
        vals.w = fp8_e4m3_to_float(fp8_vals.w) * s;
        
        // Load input
        float4 in_vals = *reinterpret_cast<const float4*>(&input[col]);
        
        // FMA
        sum += vals.x * in_vals.x;
        sum += vals.y * in_vals.y;
        sum += vals.z * in_vals.z;
        sum += vals.w * in_vals.w;
    }
    
    // Handle remaining elements
    for (; col < cols; col++) {
        char fp8_val = weights[row * cols + col];
        float val = fp8_e4m3_to_float(fp8_val) * s;
        sum += val * input[col];
    }

    output[row] = sum;
}

// FP8 E4M3 to float conversion
__device__ __forceinline__ float fp8_e4m3_to_float(char bits) {
    unsigned int sign = (bits >> 7) & 1;
    unsigned int exp = (bits >> 3) & 0xF;
    unsigned int mantissa = bits & 0x7;
    
    float sign_f = sign ? -1.0f : 1.0f;
    float exp_f = exp - 7;  // Bias = 7
    float mantissa_f = 1.0f + (float)mantissa / 8.0f;
    
    return sign_f * mantissa_f * exp2f(exp_f);
}

// FP8 E5M2 to float conversion
__device__ __forceinline__ float fp8_e5m2_to_float(char bits) {
    unsigned int sign = (bits >> 7) & 1;
    unsigned int exp = (bits >> 2) & 0x1F;
    unsigned int mantissa = bits & 0x3;
    
    float sign_f = sign ? -1.0f : 1.0f;
    float exp_f = exp - 15;  // Bias = 15
    float mantissa_f = 1.0f + (float)mantissa / 4.0f;
    
    return sign_f * mantissa_f * exp2f(exp_f);
}

// ══════════════════════════════════════════════════════════════════════════════
// FP8 E4M3 GEMV with per-block scaling
// ══════════════════════════════════════════════════════════════════════════════

extern "C" __global__ void gemv_fp8_e4m3_block_f32(
    const char* __restrict__ weights,    // FP8 E4M3 weights [rows x cols]
    const float* __restrict__ input,     // FP32 input vector [cols]
    float* __restrict__ output,          // FP32 output vector [rows]
    const float* __restrict__ scales,    // Per-block scales [num_blocks]
    int rows,
    int cols,
    int block_size  // Elements per block (typically 128)
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    
    // Process column blocks
    for (int block_start = 0; block_start < cols; block_start += block_size) {
        int block_idx = block_start / block_size;
        float block_scale = scales[block_idx];
        
        int block_end = min(block_start + block_size, cols);
        
        // Process this block
        for (int col = block_start; col < block_end; col++) {
            char fp8_val = weights[row * cols + col];
            float val = fp8_e4m3_to_float(fp8_val) * block_scale;
            sum += val * input[col];
        }
    }

    output[row] = sum;
}

// ══════════════════════════════════════════════════════════════════════════════
// FP8 E5M2 GEMV (for gradients/wider range)
// ══════════════════════════════════════════════════════════════════════════════

extern "C" __global__ void gemv_fp8_e5m2_f32(
    const char* __restrict__ weights,    // FP8 E5M2 weights [rows x cols]
    const float* __restrict__ input,     // FP32 input vector [cols]
    float* __restrict__ output,          // FP32 output vector [rows]
    const float* __restrict__ scale,     // Per-tensor scale
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    float s = scale[0];

    for (int col = 0; col < cols; col++) {
        char fp8_val = weights[row * cols + col];
        float val = fp8_e5m2_to_float(fp8_val) * s;
        sum += val * input[col];
    }

    output[row] = sum;
}
