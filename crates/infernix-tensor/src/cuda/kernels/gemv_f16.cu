// gemv_f16 — f16 weights, f32 input/output
// For LM head: 151936 x 896 f16 = 272MB (vs 544MB f32)

typedef unsigned short ushort;
typedef unsigned int uint32;

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    unsigned int f32_bits;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32_bits = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __int_as_float(f32_bits);
}

extern "C" __global__ void gemv_f16(
    float* __restrict__ output,
    const float* __restrict__ input,
    const unsigned short* __restrict__ weight,  // f16 weights as raw ushort
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;

    float sum = 0.0f;
    const unsigned short* w = weight + row * cols;

    // Process 2 f16s at a time (4 bytes = 2 x ushort)
    int cols2 = cols / 2;
    const unsigned int* w2 = reinterpret_cast<const unsigned int*>(w);
    for (int j = tid; j < cols2; j += blockDim.x) {
        unsigned int packed = __ldg(w2 + j);
        unsigned short w_lo = packed & 0xFFFF;
        unsigned short w_hi = (packed >> 16) & 0xFFFF;
        float w0 = f16_to_f32(w_lo);
        float w1 = f16_to_f32(w_hi);
        // Load 2 f32 inputs
        float2 ii = reinterpret_cast<const float2*>(input)[j];
        sum += w0 * ii.x + w1 * ii.y;
    }
    // Remainder (odd column)
    if (cols & 1) {
        int last = cols - 1;
        float w_val = f16_to_f32(__ldg(w + last));
        sum += w_val * input[last];
    }

    // Warp + block reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float shared[32];
    if (lane_id == 0) shared[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) output[row] = sum;
    }
}
