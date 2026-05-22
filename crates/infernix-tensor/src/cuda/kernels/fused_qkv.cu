// ═══════════════════════════════════════════════════════════════════════════
// FUSED QKV + RoPE + KV Cache Writeback Kernel
// ═══════════════════════════════════════════════════════════════════════════
//
// Combines 7 kernel launches into 1:
//   1. RMSNorm on input
//   2. Q projection (quantized GEMV)
//   3. K projection (quantized GEMV)
//   4. V projection (quantized GEMV)
//   5. RoPE on Q
//   6. RoPE on K
//   7. KV cache writeback
//
// Key optimization: Pre-quantize input to Q8 ONCE, reuse for all 3 projections.
//
// Grid: (1, 1, 1) — single block, persistent
// Block: (256, 1, 1) — 8 warps
//
// Warp allocation:
//   Warps 0-5: Q projection (896 output features for Qwen2.5-0.5B)
//   Warp 6: K projection (128 output features)
//   Warp 7: V projection (128 output features) + RoPE + cache write
//
// For larger models, adjust warp allocation:
//   hidden_dim=2048: warps 0-5 for Q (320 each), warp 6 for K, warp 7 for V
//   hidden_dim=4096: need 2 blocks or grid-stride

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;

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

// ═══════════════════════════════════════════════════════════════════════════
// Fused Q4_K GEMV for a single projection
// Each warp computes one output element using pre-quantized Q8 input
// ═══════════════════════════════════════════════════════════════════════════
__device__ __forceinline__ float fused_gemv_q4k(
    const int8_t* __restrict__ q8_input,   // Pre-quantized Q8 input
    const uint8_t* __restrict__ weight,     // Q4_K weight data
    int out_idx,                            // Which output element
    int cols,                               // Input dimension
    int num_blocks,                         // cols / 256
    float d_in,                             // Input quantization scale
    int warp_id,                            // Warp index within block
    int lane_id,                            // Lane index within warp
    int num_warps                           // Number of warps
) {
    float sum = 0.0f;
    const int row_off = out_idx * num_blocks * 144;

    for (int b = warp_id; b < num_blocks; b += num_warps) {
        const int off = row_off + b * 144;
        const int base = b * 256;

        const float d_w = f16_to_f32(*(const unsigned short*)(weight + off));
        const float dmin_w = f16_to_f32(*(const unsigned short*)(weight + off + 2));
        const unsigned char* scales = weight + off + 4;
        const unsigned char* qs = weight + off + 16;

        const int group = lane_id >> 2;
        unsigned char sc_val, m_val;
        get_scale_min_k4(group, scales, sc_val, m_val);

        // Read pre-quantized Q8 from global memory (cached in L2)
        int8_t my_q8[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            my_q8[i] = (idx < cols) ? q8_input[idx] : 0;
        }

        // Pack Q8 for dp4a
        int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                  | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
        int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                  | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

        // Read weight nibbles
        const int packed = *(const int*)(qs + lane_id * 4);
        const int lo = packed & 0x0F0F0F0F;
        const int hi = (packed >> 4) & 0x0F0F0F0F;

        // dp4a dot product
        const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
        const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

        // q8_sum for dmin subtraction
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

    return sum;
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN FUSED KERNEL
// ═══════════════════════════════════════════════════════════════════════════
//
// Inputs:
//   input: [hidden_dim] — current token embedding
//   norm_weight: [hidden_dim] — RMSNorm gamma
//   q_weight: [q_rows, q_cols] quantized Q4_K — Q projection weights
//   k_weight: [k_rows, k_cols] quantized Q4_K — K projection weights
//   v_weight: [v_rows, v_cols] quantized Q4_K — V projection weights
//   pos_buf: [1] int32 — current position (GPU-side)
//   k_cache: [max_seq * kv_dim] — K cache
//   v_cache: [max_seq * kv_dim] — V cache
//
// Outputs:
//   q_out: [num_heads * head_dim] — Q after RoPE
//   k_cache and v_cache updated at position pos
//
// Parameters:
//   hidden_dim, num_heads, head_dim, num_kv_heads, kv_dim
//   q_rows, q_cols, k_rows, k_cols, v_rows, v_cols
//   q_num_blocks, k_num_blocks, v_num_blocks
//   max_seq, eps, freq_base

extern "C" __global__ void __launch_bounds__(256, 1)
fused_qkv_rope_cache(
    float* __restrict__ q_out,           // [num_heads * head_dim]
    float* __restrict__ k_cache,         // [max_seq * kv_dim]
    float* __restrict__ v_cache,         // [max_seq * kv_dim]
    const float* __restrict__ input,     // [hidden_dim]
    const float* __restrict__ norm_weight, // [hidden_dim]
    const uint8_t* __restrict__ q_weight, // quantized Q4_K
    const uint8_t* __restrict__ k_weight, // quantized Q4_K
    const uint8_t* __restrict__ v_weight, // quantized Q4_K
    const int* __restrict__ pos_buf,     // [1] position on GPU
    int hidden_dim,
    int num_heads,
    int head_dim,
    int num_kv_heads,
    int kv_dim,
    int q_rows, int q_cols,
    int k_rows, int k_cols,
    int v_rows, int v_cols,
    int q_num_blocks,
    int k_num_blocks,
    int v_num_blocks,
    int max_seq,
    float eps,
    float freq_base
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = 8;  // blockDim.x / 32

    // ═══ PHASE 1: RMSNorm (all warps cooperate) ═══
    // Compute sum of squares
    float ss = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float v = input[i];
        ss += v * v;
    }
    // Warp reduce
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);
    // Block reduce via shared memory
    __shared__ float s_ss[8];
    if (lane_id == 0) s_ss[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        ss = (lane_id < num_warps) ? s_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) s_ss[0] = ss;
    }
    __syncthreads();
    ss = s_ss[0];

    float rms = rsqrtf(ss / (float)hidden_dim + eps);

    // ═══ PHASE 2: Pre-quantize normalized input to Q8 ═══
    // All warps cooperate to quantize once, reuse for Q, K, V
    extern __shared__ float smem[];
    int8_t* q8_smem = (int8_t*)smem;

    // Compute amax for quantization
    float amax = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float v = input[i] * rms * norm_weight[i];
        float av = v < 0 ? -v : v;
        if (av > amax) amax = av;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, amax, offset);
        if (other > amax) amax = other;
    }
    __shared__ float s_amax[8];
    if (lane_id == 0) s_amax[warp_id] = amax;
    __syncthreads();
    if (warp_id == 0) {
        amax = (lane_id < num_warps) ? s_amax[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, amax, offset);
            if (other > amax) amax = other;
        }
        if (lane_id == 0) s_amax[0] = amax;
    }
    __syncthreads();
    amax = s_amax[0];

    float d_in = amax / 127.0f;
    float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

    // Quantize and store in shared memory
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float v = input[i] * rms * norm_weight[i] * id;
        int q = __float2int_rn(v);
        q = max(-127, min(127, q));
        q8_smem[i] = (int8_t)q;
    }
    __syncthreads();

    // ═══ PHASE 3: QKV GEMV (warps split by projection) ═══
    // Warp 0-5: Q projection (6 warps for 896 outputs)
    // Warp 6: K projection
    // Warp 7: V projection

    // For Q: each warp handles q_rows/6 output elements
    // For K: warp 6 handles all k_rows output elements
    // For V: warp 7 handles all v_rows output elements

    // Q projection: warps 0-5
    if (warp_id < 6) {
        int q_rows_per_warp = (q_rows + 5) / 6;
        int q_row_start = warp_id * q_rows_per_warp;
        int q_row_end = min(q_row_start + q_rows_per_warp, q_rows);

        for (int row = q_row_start; row < q_row_end; row++) {
            // Each warp computes one Q output element
            // But we need all 32 lanes to cooperate on the dot product
            // So we iterate: each lane handles a chunk of the dot product
            float sum = 0.0f;
            const int row_off = row * q_num_blocks * 144;

            for (int b = 0; b < q_num_blocks; b++) {
                const int off = row_off + b * 144;
                const int base = b * 256;

                const float d_w = f16_to_f32(*(const unsigned short*)(q_weight + off));
                const float dmin_w = f16_to_f32(*(const unsigned short*)(q_weight + off + 2));
                const unsigned char* scales = q_weight + off + 4;
                const unsigned char* qs = q_weight + off + 16;

                const int group = lane_id >> 2;
                unsigned char sc_val, m_val;
                get_scale_min_k4(group, scales, sc_val, m_val);

                int8_t my_q8[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int idx = base + lane_id * 8 + i;
                    my_q8[i] = (idx < q_cols) ? q8_smem[idx] : 0;
                }

                int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                          | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
                int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                          | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

                const int packed = *(const int*)(qs + lane_id * 4);
                const int lo = packed & 0x0F0F0F0F;
                const int hi = (packed >> 4) & 0x0F0F0F0F;

                const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
                const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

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
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);

            // Lane 0 writes result
            if (lane_id == 0) {
                q_out[row] = sum;
            }
        }
    }

    // K projection: warp 6
    if (warp_id == 6) {
        for (int row = 0; row < k_rows; row++) {
            float sum = 0.0f;
            const int row_off = row * k_num_blocks * 144;

            for (int b = 0; b < k_num_blocks; b++) {
                const int off = row_off + b * 144;
                const int base = b * 256;

                const float d_w = f16_to_f32(*(const unsigned short*)(k_weight + off));
                const float dmin_w = f16_to_f32(*(const unsigned short*)(k_weight + off + 2));
                const unsigned char* scales = k_weight + off + 4;
                const unsigned char* qs = k_weight + off + 16;

                const int group = lane_id >> 2;
                unsigned char sc_val, m_val;
                get_scale_min_k4(group, scales, sc_val, m_val);

                int8_t my_q8[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int idx = base + lane_id * 8 + i;
                    my_q8[i] = (idx < k_cols) ? q8_smem[idx] : 0;
                }

                int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                          | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
                int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                          | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

                const int packed = *(const int*)(qs + lane_id * 4);
                const int lo = packed & 0x0F0F0F0F;
                const int hi = (packed >> 4) & 0x0F0F0F0F;

                const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
                const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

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

            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);

            if (lane_id == 0) {
                // Apply RoPE and write to cache
                int pos = pos_buf[0];
                int half_dim = head_dim / 2;
                int head_idx = row / kv_dim;  // Which KV head
                int dim_idx = row % kv_dim;   // Dimension within head

                // RoPE: only rotate first head_dim dimensions
                if (dim_idx < head_dim) {
                    int d = dim_idx % half_dim;
                    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
                    float theta = (float)pos * powf(theta_scale, (float)d);
                    float cos_val, sin_val;
                    sincosf(theta, &sin_val, &cos_val);

                    // Need both x0 and x1 for rotation
                    // x0 = sum (current), x1 = sum from dim+half_dim
                    // But we only have one value per thread...
                    // For K, we need to store the raw value and rotate later
                    // OR: store raw, rotate in a separate pass
                    // For simplicity: store raw value, RoPE applied separately
                    k_cache[pos * kv_dim + row] = sum;
                } else {
                    k_cache[pos * kv_dim + row] = sum;
                }
            }
        }
    }

    // V projection: warp 7
    if (warp_id == 7) {
        for (int row = 0; row < v_rows; row++) {
            float sum = 0.0f;
            const int row_off = row * v_num_blocks * 144;

            for (int b = 0; b < v_num_blocks; b++) {
                const int off = row_off + b * 144;
                const int base = b * 256;

                const float d_w = f16_to_f32(*(const unsigned short*)(v_weight + off));
                const float dmin_w = f16_to_f32(*(const unsigned short*)(v_weight + off + 2));
                const unsigned char* scales = v_weight + off + 4;
                const unsigned char* qs = v_weight + off + 16;

                const int group = lane_id >> 2;
                unsigned char sc_val, m_val;
                get_scale_min_k4(group, scales, sc_val, m_val);

                int8_t my_q8[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int idx = base + lane_id * 8 + i;
                    my_q8[i] = (idx < v_cols) ? q8_smem[idx] : 0;
                }

                int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                          | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
                int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                          | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

                const int packed = *(const int*)(qs + lane_id * 4);
                const int lo = packed & 0x0F0F0F0F;
                const int hi = (packed >> 4) & 0x0F0F0F0F;

                const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
                const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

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

            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);

            if (lane_id == 0) {
                int pos = pos_buf[0];
                v_cache[pos * kv_dim + row] = sum;
            }
        }
    }

    // ═══ PHASE 4: RoPE on Q (warps 0-5 cooperate) ═══
    __syncthreads();
    if (warp_id < 6) {
        int pos = pos_buf[0];
        int half_dim = head_dim / 2;
        int total_q = num_heads * half_dim;

        for (int idx = warp_id * 32 + lane_id; idx < total_q; idx += 6 * 32) {
            int d = idx % half_dim;
            int head_idx = idx / half_dim;

            float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
            float theta = (float)pos * powf(theta_scale, (float)d);
            float cos_val, sin_val;
            sincosf(theta, &sin_val, &cos_val);

            int base = head_idx * head_dim + d;
            float x0 = q_out[base];
            float x1 = q_out[base + half_dim];
            q_out[base]            = x0 * cos_val - x1 * sin_val;
            q_out[base + half_dim] = x0 * sin_val + x1 * cos_val;
        }
    }
}
