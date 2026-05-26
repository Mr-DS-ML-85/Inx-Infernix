// gemv_f16 — f16 weights, f32 input/output
// Multi-row: 4 rows per block, 1 warp per row (128 threads).
// Input vector loaded to shared memory ONCE per block (shared by 4 warps).
// For LM head: 151936 x 896 f16 = 272MB, grid = 37984 blocks (was 151936).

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
    int tid = threadIdx.x;
    int warp_id = tid / 32;  // 0..3 — one warp per output row
    int lane_id = tid % 32;

    // 4 rows per block
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    // ── Load input vector into shared memory ONCE per block ──
    extern __shared__ float s_input[];
    for (int i = tid; i < cols; i += blockDim.x) {
        s_input[i] = input[i];
    }
    __syncthreads();

    float sum = 0.0f;
    const unsigned short* w = weight + row * cols;

    // Process 2 f16s at a time (4 bytes = 2 x ushort)
    int cols2 = cols / 2;
    const unsigned int* w2 = reinterpret_cast<const unsigned int*>(w);
    for (int j = lane_id; j < cols2; j += 32) {
        unsigned int packed = __ldg(w2 + j);
        unsigned short w_lo = packed & 0xFFFF;
        unsigned short w_hi = (packed >> 16) & 0xFFFF;
        float w0 = f16_to_f32(w_lo);
        float w1 = f16_to_f32(w_hi);
        // Load 2 f32 inputs from shared memory
        float i0 = s_input[j * 2];
        float i1 = s_input[j * 2 + 1];
        sum += w0 * i0 + w1 * i1;
    }
    // Remainder (odd column)
    if (cols & 1) {
        int last = cols - 1;
        float w_val = f16_to_f32(__ldg(w + last));
        sum += w_val * s_input[last];
    }

    // ── Warp reduction (all 32 lanes → lane 0) ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // Each warp writes its row independently — no block-level reduction needed
    if (lane_id == 0) output[row] = sum;
}
