// Q4_K GEMV kernel — reference implementation (not loaded at runtime).
// The active kernels are:
//   1. GEMV_Q4K_KERNEL in cuda.rs (inline, loaded as "gemv_q4k" module)
//   2. gemv_quant.cu (loaded as "gemv_quant" module)
//
// This file documents the llama.cpp-style approach for reference.
//
// Key design:
//   - Each warp processes ONE Q4_K block cooperatively (256 weights)
//   - Q8 quantization in registers (zero shared memory for Q8)
//   - Each thread handles 8 unique weights via dp4a
//   - 32 threads x 8 weights = 256 weights per block
//   - Chunked grid for SM utilization on small models
//
// Q4_K block layout (144 bytes per 256 weights):
//   [0-1]   d    (f16) — global scale
//   [2-3]   dmin (f16) — global min scale
//   [4-15]  scales[12] — 8 scales + 8 mins, 6-bit packed
//   [16-143] qs[128]   — 256 x 4-bit weights, packed 2 per byte
//     qs[k] lo nibble = weight 2k, hi nibble = weight 2k+1
//     Thread t reads qs[4t..4t+3] → weights 8t..8t+7

typedef signed char int8_t;
typedef unsigned char uint8_t;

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
    c += a8[0] * b8[0];
    c += a8[1] * b8[1];
    c += a8[2] * b8[2];
    c += a8[3] * b8[3];
    return c;
#endif
}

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

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char * q, unsigned char & sc, unsigned char & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Grid:  (rows * chunks_per_row, 1, 1)
// Block: (256, 1, 1) = 8 warps
// Shared memory: 128 bytes (__shared__ float shared[32] for warp reduction)
extern "C" __global__ void gemv_q4k_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks
) {
    const int chunks_per_row = gridDim.x / rows;
    const int row = blockIdx.x / chunks_per_row;
    const int chunk_idx = blockIdx.x % chunks_per_row;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    const int blocks_per_chunk = (num_blocks + chunks_per_row - 1) / chunks_per_row;
    const int b_start = chunk_idx * blocks_per_chunk;
    int b_end = b_start + blocks_per_chunk;
    if (b_end > num_blocks) b_end = num_blocks;

    float sum = 0.0f;
    const int row_off = row * num_blocks * 144;

    // Prefetch first block's metadata
    int first_b = b_start + warp_id;
    float pf_d_w = 0.0f, pf_dmin_w = 0.0f;
    const unsigned char * pf_scales = nullptr;
    const unsigned char * pf_qs = nullptr;
    if (first_b < b_end) {
        const int pf_off = row_off + first_b * 144;
        pf_d_w = f16_to_f32(__ldg((const unsigned short *)(data + pf_off)));
        pf_dmin_w = f16_to_f32(__ldg((const unsigned short *)(data + pf_off + 2)));
        pf_scales = data + pf_off + 4;
        pf_qs = data + pf_off + 16;
    }

    for (int b = b_start + warp_id; b < b_end; b += num_warps) {
        const int off = row_off + b * 144;
        const int base = b * 256;

        const float d_w = pf_d_w;
        const float dmin_w = pf_dmin_w;
        const unsigned char * scales = pf_scales;
        const unsigned char * qs = pf_qs;

        // Prefetch next block's metadata
        int next_b = b + num_warps;
        if (next_b < b_end) {
            const int next_off = row_off + next_b * 144;
            pf_d_w = f16_to_f32(__ldg((const unsigned short *)(data + next_off)));
            pf_dmin_w = f16_to_f32(__ldg((const unsigned short *)(data + next_off + 2)));
            pf_scales = data + next_off + 4;
            pf_qs = data + next_off + 16;
        }

        // Phase 1: Cooperative Q8 quantization (each thread: 8 elements)
        float local_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            float v = (idx < cols) ? fabsf(input[idx]) : 0.0f;
            if (v > local_amax) local_amax = v;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, local_amax, offset);
            if (other > local_amax) local_amax = other;
        }
        const float amax = __shfl_sync(0xffffffff, local_amax, 0);
        const float d_in = amax / 127.0f;
        const float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

        int8_t my_q8[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            float v = (idx < cols) ? input[idx] * id : 0.0f;
            int q = __float2int_rn(v);
            q = max(-127, min(127, q));
            my_q8[i] = (int8_t)q;
        }

        // Phase 2: Distributed dp4a dot product
        const int group = lane_id >> 2;
        unsigned char sc_val, m_val;
        get_scale_min_k4(group, scales, sc_val, m_val);

        int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                  | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
        int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                  | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

        const int packed = __ldg((const int *)(qs + lane_id * 4));
        const int lo = packed & 0x0F0F0F0F;
        const int hi = (packed >> 4) & 0x0F0F0F0F;

        const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
        const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

        // q8_sum via dp4a with ones-vector (2 instructions vs 8 adds)
        const int ones = 0x01010101;
        const int q8_packed_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                               | (((int)(unsigned int)(unsigned char)my_q8[1]) << 8)
                               | (((int)(unsigned int)(unsigned char)my_q8[2]) << 16)
                               | (((int)(unsigned int)(unsigned char)my_q8[3]) << 24);
        const int q8_packed_hi = ((int)(unsigned int)(unsigned char)my_q8[4])
                               | (((int)(unsigned int)(unsigned char)my_q8[5]) << 8)
                               | (((int)(unsigned int)(unsigned char)my_q8[6]) << 16)
                               | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);
        const float q8_sum = (float)(ggml_cuda_dp4a(q8_packed_lo, ones, 0)
                                   + ggml_cuda_dp4a(q8_packed_hi, ones, 0));

        const float partial = d_w * (float)sc_val * (float)(dot_lo + dot_hi)
                            - dmin_w * (float)m_val * q8_sum;
        sum += d_in * partial;
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // Block reduction across warps
    __shared__ float shared[32];
    if (lane_id == 0) shared[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) {
            if (chunks_per_row > 1) {
                atomicAdd(&output[row], sum);
            } else {
                output[row] = sum;
            }
        }
    }
}
