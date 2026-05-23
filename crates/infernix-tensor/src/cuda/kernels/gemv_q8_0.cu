// gemv_q8_0_f32 — Q8_0 format GEMV
typedef signed char int8_t;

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

extern "C" __global__ void gemv_q8_0_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;
    float sum = 0.0f;
    const int row_off = row * num_blocks * 34;

    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row_off + b * 34;
        float d_w = f16_to_f32(*(const unsigned short *)(data + off));
        const signed char * qs = (const signed char *)(data + off + 2);
        int base = b * 32;

        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = input[base + i];
            float av = v < 0 ? -v : v;
            if (av > amax) amax = av;
        }
        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        int8_t q8[32];
        for (int i = 0; i < 32; i++) {
            float v = input[base + i] * id;
            int q = (int)(v + (v > 0 ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            q8[i] = (int8_t)q;
        }

        int sumi = 0;
        for (int l = 0; l < 8; l++) {
            int w = (int)qs[l*4] | ((int)qs[l*4+1] << 8) | ((int)qs[l*4+2] << 16) | ((int)qs[l*4+3] << 24);
            int q = (int)q8[l*4] | ((int)q8[l*4+1] << 8) | ((int)q8[l*4+2] << 16) | ((int)q8[l*4+3] << 24);
            sumi = ggml_cuda_dp4a(w, q, sumi);
        }
        sum += d_w * d_in * (float)sumi;
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float shared[32];
    if (lane_id == 0) shared[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) output[row] = sum;
    }
}
