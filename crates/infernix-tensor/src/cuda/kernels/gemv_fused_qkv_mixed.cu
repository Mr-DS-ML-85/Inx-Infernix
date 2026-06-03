// gemv_fused_qkv_mixed — Fused Q+K+V projection with mixed quantization formats.
// Q/K use Q5_0, V uses Q8_0. Input loaded into shared memory ONCE.
// Grid: (q_rows + k_rows + v_rows, 1, 1), Block: (256, 1, 1)
typedef signed char int8_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float f16_to_f32_fqkv(unsigned short h) {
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

__device__ __forceinline__ int get_int_b1_fqkv(const unsigned char * x, int i32) {
    int x32  = x[4*i32 + 0];
    x32     |= x[4*i32 + 1] << 8;
    x32     |= x[4*i32 + 2] << 16;
    x32     |= x[4*i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int dp4a_fqkv(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

// Q5_0 GEMV for one row (block stride)
__device__ __forceinline__ float gemv_row_q5_0(
    const float * __restrict__ smem_input,
    const unsigned char * __restrict__ wdata,
    int row, int cols, int num_blocks,
    int warp_id, int lane_id, int num_warps
) {
    float sum = 0.0f;
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row * num_blocks * 22 + b * 22;
        float d_w = f16_to_f32_fqkv(*(const unsigned short *)(wdata + off));
        int base = b * 32;

        float inp[32];
        for (int i = 0; i < 32; i++)
            inp[i] = (base + i < cols) ? smem_input[base + i] : 0.0f;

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

        uint32_t qh_val = ((uint32_t)wdata[off+2]) | ((uint32_t)wdata[off+3] << 8)
                        | ((uint32_t)wdata[off+4] << 16) | ((uint32_t)wdata[off+5] << 24);

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            int packed = get_int_b1_fqkv(wdata + off + 6, l);

            int vi0 = (packed & 0x0F0F0F0F);
            vi0 |= ((qh_val >> (l * 8 + 0)) << 4) & 0x00000010;
            vi0 |= ((qh_val >> (l * 8 + 1)) << 11) & 0x00001000;
            vi0 |= ((qh_val >> (l * 8 + 2)) << 18) & 0x00100000;
            vi0 |= ((qh_val >> (l * 8 + 3)) << 25) & 0x10000000;
            vi0 -= 0x10101010;
            sumi = dp4a_fqkv(vi0, my_q8[l * 2], sumi);

            int vi1 = (packed >> 4) & 0x0F0F0F0F;
            vi1 |= ((qh_val >> (l * 8 + 16 + 0)) << 4) & 0x00000010;
            vi1 |= ((qh_val >> (l * 8 + 16 + 1)) << 11) & 0x00001000;
            vi1 |= ((qh_val >> (l * 8 + 16 + 2)) << 18) & 0x00100000;
            vi1 |= ((qh_val >> (l * 8 + 16 + 3)) << 25) & 0x10000000;
            vi1 -= 0x10101010;
            sumi = dp4a_fqkv(vi1, my_q8[l * 2 + 1], sumi);
        }
        sum += d_w * d_in * (float)sumi;
    }
    return sum;
}

// Q8_0 GEMV for one row (block stride)
__device__ __forceinline__ float gemv_row_q8_0(
    const float * __restrict__ smem_input,
    const unsigned char * __restrict__ wdata,
    int row, int cols, int num_blocks,
    int warp_id, int lane_id, int num_warps
) {
    float sum = 0.0f;
    const int row_off = row * num_blocks * 34;

    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row_off + b * 34;
        float d_w = f16_to_f32_fqkv(*(const unsigned short *)(wdata + off));
        const signed char * qs = (const signed char *)(wdata + off + 2);
        int base = b * 32;

        // Quantize input to Q8 (from shared memory)
        float inp[32];
        for (int i = 0; i < 32; i++)
            inp[i] = (base + i < cols) ? smem_input[base + i] : 0.0f;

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

        // dp4a dot product with Q8_0 weights (32 int8 values = 8 dp4a calls)
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 8; l++) {
            int w = (int)(unsigned char)qs[l*4] | ((int)(unsigned char)qs[l*4+1] << 8)
                  | ((int)(unsigned char)qs[l*4+2] << 16) | ((int)(unsigned char)qs[l*4+3] << 24);
            sumi = dp4a_fqkv(w, my_q8[l], sumi);
        }
        sum += d_w * d_in * (float)sumi;
    }
    return sum;
}

// Warp reduction to lane 0
__device__ __forceinline__ float warp_reduce_sum(float sum) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    return sum;
}

extern "C" __global__ void gemv_fused_qkv_mixed(
    float * __restrict__ q_out,
    float * __restrict__ k_out,
    float * __restrict__ v_out,
    const float * __restrict__ input,
    const unsigned char * __restrict__ q_data,
    const unsigned char * __restrict__ k_data,
    const unsigned char * __restrict__ v_data,
    int q_rows, int kv_rows, int cols,
    int q_blocks, int kv_blocks, int v_blocks
) {
    int total_rows = q_rows + 2 * kv_rows;
    int row = blockIdx.x;
    if (row >= total_rows) return;

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;  // 8

    // Load input into shared memory ONCE (all threads cooperate)
    extern __shared__ float smem_input[];
    for (int j = tid; j < cols; j += blockDim.x)
        smem_input[j] = input[j];
    __syncthreads();

    float sum;
    if (row < q_rows) {
        sum = gemv_row_q5_0(smem_input, q_data, row, cols, q_blocks, warp_id, lane_id, num_warps);
    } else if (row < q_rows + kv_rows) {
        sum = gemv_row_q5_0(smem_input, k_data, row - q_rows, cols, kv_blocks, warp_id, lane_id, num_warps);
    } else {
        sum = gemv_row_q8_0(smem_input, v_data, row - q_rows - kv_rows, cols, v_blocks, warp_id, lane_id, num_warps);
    }

    // Warp reduction
    sum = warp_reduce_sum(sum);

    __shared__ float shared[32];
    if (lane_id == 0) shared[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane_id == 0) {
            if (blockIdx.x < q_rows)
                q_out[blockIdx.x] = sum;
            else if (blockIdx.x < q_rows + kv_rows)
                k_out[blockIdx.x - q_rows] = sum;
            else
                v_out[blockIdx.x - q_rows - kv_rows] = sum;
        }
    }
}
