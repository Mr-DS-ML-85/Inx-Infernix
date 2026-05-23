// gemv_q6k_f32 — Q6_K format GEMV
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

extern "C" __global__ void gemv_q6k_f32(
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
    const int row_off = row * num_blocks * 210;

    extern __shared__ float smem[];
    int8_t* q8_smem = (int8_t*)smem;

    // Phase 1: Compute per-block amax and quantize cooperatively
    float local_amax = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        float v = input[i];
        float av = v < 0 ? -v : v;
        if (av > local_amax) local_amax = av;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_amax, offset);
        if (other > local_amax) local_amax = other;
    }
    if (lane_id == 0) smem[warp_id] = local_amax;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, val, offset);
            if (other > val) val = other;
        }
        if (lane_id == 0) smem[0] = val;
    }
    __syncthreads();
    float global_amax = smem[0];
    float d_in = global_amax / 127.0f;
    float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

    for (int i = tid; i < cols; i += blockDim.x) {
        float v = input[i] * id;
        int q = (int)(v + (v > 0 ? 0.5f : -0.5f));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q8_smem[i] = (int8_t)q;
    }
    __syncthreads();

    // Phase 2: dp4a dot product
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row_off + b * 210;
        float d_w = f16_to_f32(*(const unsigned short *)(data + off));
        const unsigned char * ql = data + off + 2;
        const unsigned char * qh = data + off + 66;
        const signed char * scales = (const signed char *)(data + off + 98);
        int base = b * 256;

        float block_sum = 0.0f;
        for (int is = 0; is < 16; is++) {
            int sc = scales[is];
            int ql_off = is * 4;
            int qh_off = is * 2;
            int q8_off = is * 16;
            int sumi = 0;
            for (int l = 0; l < 2; l++) {
                int lo_packed = get_int_b1(ql, ql_off + l);
                int h_packed = get_int_b1(qh, qh_off + l);
                int v0 = (lo_packed & 0x0F0F0F0F) | ((h_packed & 0x03030303) << 4);
                v0 -= 0x20202020;
                int v1 = ((lo_packed >> 4) & 0x0F0F0F0F) | (((h_packed >> 4) & 0x03030303) << 4);
                v1 -= 0x20202020;
                sumi = ggml_cuda_dp4a(v0, *(int *)(q8_smem + base + q8_off + l * 8), sumi);
                sumi = ggml_cuda_dp4a(v1, *(int *)(q8_smem + base + q8_off + l * 8 + 4), sumi);
            }
            block_sum += d_w * sc * (float)sumi;
        }
        sum += d_in * block_sum;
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
