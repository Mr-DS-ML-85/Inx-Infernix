// Multi-row Q8_0 GEMV for LM head (151936 rows x 896 cols).
// Key optimization: input quantized to Q8 ONCE in shared memory,
// amortized across all rows in the block. This is the llama.cpp mmvq pattern.
//
// Q8_0 block layout: 2 bytes (fp16 scale) + 32 bytes (int8 data) = 34 bytes
// With 896 cols: 28 blocks per row
//
// Grid: (rows/rows_per_block, 1, 1), Block: (256, 1, 1)
// Shared mem: cols bytes for Q8 input

typedef signed char int8_t;

__device__ __forceinline__ float f16_to_f32_lm_q8(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    unsigned int f32_bits;
    if (exp == 0) {
        if (mant == 0) { f32_bits = sign << 31; }
        else { exp = 1; while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
               mant &= 0x3FF;
               f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) {
        f32_bits = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __int_as_float(f32_bits);
}

__device__ __forceinline__ int dp4a_lm_q8(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

extern "C" __global__ void gemv_lm_head_q8_0(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ weight,  // Q8_0 blocks
    int rows, int cols, int blocks_per_row,     // blocks_per_row = cols/32
    int rows_per_block                           // 8
) {
    extern __shared__ int8_t q8_smem[];  // cols bytes for Q8 input
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // Phase 1: Quantize input to Q8 in shared memory (done ONCE per block)
    float amax = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = input[i];
        float av = v < 0 ? -v : v;
        if (av > amax) amax = av;
    }

    // Warp reduction for amax
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFF, amax, offset);
        if (other > amax) amax = other;
    }

    // Cross-warp reduction via smem
    __shared__ float warp_max[8];
    __shared__ float smem_d_in;
    if (lane_id == 0) warp_max[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < 8) ? warp_max[lane_id] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFF, v, offset);
            if (other > v) v = other;
        }
        if (lane_id == 0) smem_d_in = v / 127.0f;
    }
    __syncthreads();
    float d_in = smem_d_in;
    float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

    // Quantize input to Q8
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = input[i] * id;
        int q = (int)(v + (v > 0 ? 0.5f : -0.5f));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q8_smem[i] = (int8_t)q;
    }
    __syncthreads();

    // Phase 2: Process rows — each warp handles one row at a time
    int row_start = blockIdx.x * rows_per_block;

    for (int r = warp_id; r < rows_per_block; r += 8) {  // 8 warps
        int row = row_start + r;
        if (row >= rows) continue;

        float sum = 0.0f;
        int row_off = row * blocks_per_row * 34;

        for (int b = 0; b < blocks_per_row; b++) {
            int off = row_off + b * 34;
            float d_w = f16_to_f32_lm_q8(*(const unsigned short *)(weight + off));
            const signed char * qs = (const signed char *)(weight + off + 2);
            int base = b * 32;

            int sumi = 0;
            int w0 = (int)qs[0]  | ((int)qs[1]  << 8) | ((int)qs[2]  << 16) | ((int)qs[3]  << 24);
            int w1 = (int)qs[4]  | ((int)qs[5]  << 8) | ((int)qs[6]  << 16) | ((int)qs[7]  << 24);
            int w2 = (int)qs[8]  | ((int)qs[9]  << 8) | ((int)qs[10] << 16) | ((int)qs[11] << 24);
            int w3 = (int)qs[12] | ((int)qs[13] << 8) | ((int)qs[14] << 16) | ((int)qs[15] << 24);
            int w4 = (int)qs[16] | ((int)qs[17] << 8) | ((int)qs[18] << 16) | ((int)qs[19] << 24);
            int w5 = (int)qs[20] | ((int)qs[21] << 8) | ((int)qs[22] << 16) | ((int)qs[23] << 24);
            int w6 = (int)qs[24] | ((int)qs[25] << 8) | ((int)qs[26] << 16) | ((int)qs[27] << 24);
            int w7 = (int)qs[28] | ((int)qs[29] << 8) | ((int)qs[30] << 16) | ((int)qs[31] << 24);

            int q0 = (int)q8_smem[base+0]  | ((int)q8_smem[base+1]  << 8) | ((int)q8_smem[base+2]  << 16) | ((int)q8_smem[base+3]  << 24);
            int q1 = (int)q8_smem[base+4]  | ((int)q8_smem[base+5]  << 8) | ((int)q8_smem[base+6]  << 16) | ((int)q8_smem[base+7]  << 24);
            int q2 = (int)q8_smem[base+8]  | ((int)q8_smem[base+9]  << 8) | ((int)q8_smem[base+10] << 16) | ((int)q8_smem[base+11] << 24);
            int q3 = (int)q8_smem[base+12] | ((int)q8_smem[base+13] << 8) | ((int)q8_smem[base+14] << 16) | ((int)q8_smem[base+15] << 24);
            int q4 = (int)q8_smem[base+16] | ((int)q8_smem[base+17] << 8) | ((int)q8_smem[base+18] << 16) | ((int)q8_smem[base+19] << 24);
            int q5 = (int)q8_smem[base+20] | ((int)q8_smem[base+21] << 8) | ((int)q8_smem[base+22] << 16) | ((int)q8_smem[base+23] << 24);
            int q6 = (int)q8_smem[base+24] | ((int)q8_smem[base+25] << 8) | ((int)q8_smem[base+26] << 16) | ((int)q8_smem[base+27] << 24);
            int q7 = (int)q8_smem[base+28] | ((int)q8_smem[base+29] << 8) | ((int)q8_smem[base+30] << 16) | ((int)q8_smem[base+31] << 24);

            sumi = dp4a_lm_q8(w0, q0, sumi);
            sumi = dp4a_lm_q8(w1, q1, sumi);
            sumi = dp4a_lm_q8(w2, q2, sumi);
            sumi = dp4a_lm_q8(w3, q3, sumi);
            sumi = dp4a_lm_q8(w4, q4, sumi);
            sumi = dp4a_lm_q8(w5, q5, sumi);
            sumi = dp4a_lm_q8(w6, q6, sumi);
            sumi = dp4a_lm_q8(w7, q7, sumi);

            sum += d_w * d_in * (float)sumi;
        }

        if (lane_id == 0) output[row] = sum;
    }
}
