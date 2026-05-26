// gemv_f16_v2 — f16 weights, f32 input/output
// Optimized: inline PTX half conversion, 8 rows/block, vectorized loads.
// For LM head: 151936 x 896 f16 = 272MB.
// 8 rows/block, 256 threads (8 warps × 32), 1 warp per row.
// Input loaded to shared memory ONCE per block (shared by 8 warps).

// Inline PTX: convert two packed f16 to two f32
__device__ __forceinline__ float2 half2_to_float2(unsigned int h2) {
    float2 result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result.x) : "h"((unsigned short)(h2 & 0xFFFF)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(result.y) : "h"((unsigned short)(h2 >> 16)));
    return result;
}

// Inline PTX: convert one f16 to f32
__device__ __forceinline__ float half_to_float(unsigned short h) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
    return result;
}

extern "C" __global__ void gemv_f16(
    float* __restrict__ output,
    const float* __restrict__ input,
    const unsigned short* __restrict__ weight,  // f16 weights as raw ushort
    int rows,
    int cols
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;  // 0..7 — one warp per output row
    const int lane_id = tid % 32;

    // 8 rows per block
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= rows) return;

    // ── Load input vector into shared memory ONCE per block ──
    extern __shared__ float s_input[];
    for (int i = tid; i < cols; i += blockDim.x) {
        s_input[i] = input[i];
    }
    __syncthreads();

    float sum = 0.0f;
    const unsigned int* w = reinterpret_cast<const unsigned int*>(weight + row * cols);

    // Process 4 f16 at a time (2 × uint32 = 8 bytes per iteration)
    const int cols4 = cols / 4;
    for (int j = lane_id; j < cols4; j += 32) {
        // Load 2 × uint32 (4 f16 values = 8 bytes)
        unsigned int w01 = __ldg(w + j * 2);
        unsigned int w23 = __ldg(w + j * 2 + 1);

        // Hardware f16→f32 conversion via PTX
        float2 f01 = half2_to_float2(w01);
        float2 f23 = half2_to_float2(w23);

        // Load 4 f32 inputs from shared memory
        int base = j * 4;
        float i0 = s_input[base];
        float i1 = s_input[base + 1];
        float i2 = s_input[base + 2];
        float i3 = s_input[base + 3];

        sum += f01.x * i0 + f01.y * i1 + f23.x * i2 + f23.y * i3;
    }

    // Handle remainder (cols % 4)
    int rem_start = cols4 * 4;
    const unsigned short* w_raw = weight + row * cols;
    for (int j = rem_start + lane_id; j < cols; j += 32) {
        unsigned short w_val = __ldg(w_raw + j);
        sum += half_to_float(w_val) * s_input[j];
    }

    // ── Warp reduction (all 32 lanes → lane 0) ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // Each warp writes its row independently — no block-level reduction needed
    if (lane_id == 0) output[row] = sum;
}
