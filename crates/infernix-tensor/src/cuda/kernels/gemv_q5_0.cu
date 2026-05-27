// gemv_q5_0_f32 — Q5_0 format GEMV, multi-row (4 rows/block)
// Input loaded to shared memory ONCE per block, shared by all 4 warps.
// Each warp handles one row: loads blocks, quantizes input to Q8 in registers, dp4a.
typedef signed char int8_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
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

__device__ __forceinline__ int get_int_b1(const unsigned char * x, int i32) {
    int x32  = x[4*i32 + 0];
    x32     |= x[4*i32 + 1] << 8;
    x32     |= x[4*i32 + 2] << 16;
    x32     |= x[4*i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

// Multi-row Q5_0 GEMV: 4 rows per block, 128 threads (4 warps × 32).
// Input vector loaded to shared memory ONCE per block (shared by all 4 warps).
// Each warp processes ALL blocks for its assigned row.
extern "C" __global__ void gemv_q5_0_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks
) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;  // 0..3
    int lane_id = tid % 32;

    // 4 rows per block
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    // Load input vector into shared memory ONCE per block
    extern __shared__ float s_input[];
    for (int i = tid; i < cols; i += blockDim.x) {
        s_input[i] = input[i];
    }
    __syncthreads();

    float sum = 0.0f;
    const int row_off = row * num_blocks * 22;

    // Each warp processes ALL blocks for its row (no inter-warp cooperation)
    for (int b = 0; b < num_blocks; b++) {
        int off = row_off + b * 22;
        float d_w = f16_to_f32(*(const unsigned short *)(data + off));
        int base = b * 32;

        // Phase 1: Load input from shared memory + amax + Q8 quantization
        float inp[32];
        inp[0]  = s_input[base + 0];  inp[1]  = s_input[base + 1];
        inp[2]  = s_input[base + 2];  inp[3]  = s_input[base + 3];
        inp[4]  = s_input[base + 4];  inp[5]  = s_input[base + 5];
        inp[6]  = s_input[base + 6];  inp[7]  = s_input[base + 7];
        inp[8]  = s_input[base + 8];  inp[9]  = s_input[base + 9];
        inp[10] = s_input[base + 10]; inp[11] = s_input[base + 11];
        inp[12] = s_input[base + 12]; inp[13] = s_input[base + 13];
        inp[14] = s_input[base + 14]; inp[15] = s_input[base + 15];
        inp[16] = s_input[base + 16]; inp[17] = s_input[base + 17];
        inp[18] = s_input[base + 18]; inp[19] = s_input[base + 19];
        inp[20] = s_input[base + 20]; inp[21] = s_input[base + 21];
        inp[22] = s_input[base + 22]; inp[23] = s_input[base + 23];
        inp[24] = s_input[base + 24]; inp[25] = s_input[base + 25];
        inp[26] = s_input[base + 26]; inp[27] = s_input[base + 27];
        inp[28] = s_input[base + 28]; inp[29] = s_input[base + 29];
        inp[30] = s_input[base + 30]; inp[31] = s_input[base + 31];

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            float av = fabsf(inp[i]);
            if (av > amax) amax = av;
        }

        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

        int my_q8[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q0 = max(-127, min(127, __float2int_rn(inp[k*4+0] * id)));
            int q1 = max(-127, min(127, __float2int_rn(inp[k*4+1] * id)));
            int q2 = max(-127, min(127, __float2int_rn(inp[k*4+2] * id)));
            int q3 = max(-127, min(127, __float2int_rn(inp[k*4+3] * id)));
            my_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }

        // Phase 2: dp4a dot product
        uint32_t qh_val = ((uint32_t)data[off+2]) | ((uint32_t)data[off+3] << 8)
                        | ((uint32_t)data[off+4] << 16) | ((uint32_t)data[off+5] << 24);

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            int packed = get_int_b1(data + off + 6, l);

            int vi0 = (packed & 0x0F0F0F0F);
            vi0 |= ((qh_val >> (l * 8 + 0)) << 4) & 0x00000010;
            vi0 |= ((qh_val >> (l * 8 + 1)) << 11) & 0x00001000;
            vi0 |= ((qh_val >> (l * 8 + 2)) << 18) & 0x00100000;
            vi0 |= ((qh_val >> (l * 8 + 3)) << 25) & 0x10000000;
            vi0 -= 0x10101010;
            sumi = ggml_cuda_dp4a(vi0, my_q8[l * 2], sumi);

            int vi1 = (packed >> 4) & 0x0F0F0F0F;
            vi1 |= ((qh_val >> (l * 8 + 16 + 0)) << 4) & 0x00000010;
            vi1 |= ((qh_val >> (l * 8 + 16 + 1)) << 11) & 0x00001000;
            vi1 |= ((qh_val >> (l * 8 + 16 + 2)) << 18) & 0x00100000;
            vi1 |= ((qh_val >> (l * 8 + 16 + 3)) << 25) & 0x10000000;
            vi1 -= 0x10101010;
            sumi = ggml_cuda_dp4a(vi1, my_q8[l * 2 + 1], sumi);
        }
        sum += d_w * d_in * (float)sumi;
    }

    // Warp reduction (all 32 lanes → lane 0)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // Each warp writes its row independently — no block-level reduction needed
    if (lane_id == 0) output[row] = sum;
}
