// gemv_unified.cu — Single GEMV kernel for ALL quantization formats.
//
// Handles mixed-precision models where different layers use different formats.
// One module load, one kernel entry point, format dispatched at runtime.
//
// Supported formats (format_id):
//   0 = Q4_K  (144 bytes / 256 weights) — scales + mins + nibbles
//   1 = Q5_0  (22 bytes  / 32 weights)  — 5-bit + high-bit
//   2 = Q8_0  (34 bytes  / 32 weights)  — int8 + f16 scale
//   3 = Q6_K  (210 bytes / 256 weights) — 6-bit + scales
//   4 = F32   (128 bytes / 32 weights)  — dequantized float32
//
// Launch configs:
//   Q4_K/Q6_K: grid=(rows,1,1), block=(256,1,1) — 8 warps cooperate per row
//   Q5_0/Q8_0: grid=(rows/4,1,1), block=(128,1,1) — 4 warps, 1 row each
//   F32:       grid=(rows,1,1), block=(256,1,1)

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

// ─── Shared helpers ───

__device__ __forceinline__ int get_int_b1_u(const unsigned char * x, int i32) {
    int x32  = x[4*i32 + 0];
    x32     |= x[4*i32 + 1] << 8;
    x32     |= x[4*i32 + 2] << 16;
    x32     |= x[4*i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int dp4a_u(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

__device__ __forceinline__ float f16_to_f32_u(unsigned short h) {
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

__device__ __forceinline__ void get_scale_min_k4_u(int j, const unsigned char * q, unsigned char & sc, unsigned char & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float silu_u(float x) {
    return x / (1.0f + expf(-x));
}

// ─── Q8 quantization helpers ───

// Cooperative Q8: 32 threads × 8 elements = 256 per block (for Q4_K/Q6_K)
__device__ __forceinline__ void q8_quantize_cooperative(
    const float * input, int base, int cols, int lane_id,
    int8_t my_q8[8], float & d_in_out
) {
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
    d_in_out = d_in;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = base + lane_id * 8 + i;
        float v = (idx < cols) ? input[idx] * id : 0.0f;
        int q = __float2int_rn(v);
        q = max(-127, min(127, q));
        my_q8[i] = (int8_t)q;
    }
}

// Independent Q8: each thread quantizes 32 elements (for Q5_0/Q8_0)
// Input must be in shared memory or accessible at base..base+31
__device__ __forceinline__ void q8_quantize_independent(
    const float * s_input, int base, int cols,
    int my_q8[8], float & d_in_out
) {
    float inp[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        inp[i] = (base + i < cols) ? s_input[base + i] : 0.0f;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        float av = fabsf(inp[i]);
        if (av > amax) amax = av;
    }
    float d_in = amax / 127.0f;
    float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
    d_in_out = d_in;

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int q0 = max(-127, min(127, __float2int_rn(inp[k*4+0] * id)));
        int q1 = max(-127, min(127, __float2int_rn(inp[k*4+1] * id)));
        int q2 = max(-127, min(127, __float2int_rn(inp[k*4+2] * id)));
        int q3 = max(-127, min(127, __float2int_rn(inp[k*4+3] * id)));
        my_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    }
}

// ─── Format-specific dot product functions ───

// Q4_K: 144 bytes/block, 256 weights. Cooperative (32 lanes × 8 weights).
// Returns partial sum for this block.
__device__ __forceinline__ float dot_q4k(
    const unsigned char * data, int off,
    const int8_t my_q8[8], float d_in, int lane_id
) {
    float d_w = f16_to_f32_u(__ldg((const unsigned short *)(data + off)));
    float dmin_w = f16_to_f32_u(__ldg((const unsigned short *)(data + off + 2)));
    const unsigned char * scales = data + off + 4;
    const unsigned char * qs = data + off + 16;

    const int group = lane_id >> 2;
    unsigned char sc_val, m_val;
    get_scale_min_k4_u(group, scales, sc_val, m_val);

    // Pack Q8 for dp4a (lo/hi nibble split)
    int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
              | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
              | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
              | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
    int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
              | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
              | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
              | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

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
    const float q8_sum = (float)(dp4a_u(q8_packed_lo, ones, 0) + dp4a_u(q8_packed_hi, ones, 0));

    // Weight nibbles
    const int packed = __ldg((const int *)(qs + lane_id * 4));
    const int lo = packed & 0x0F0F0F0F;
    const int hi = (packed >> 4) & 0x0F0F0F0F;

    const int dot_lo = dp4a_u(lo, q8_lo, 0);
    const int dot_hi = dp4a_u(hi, q8_hi, 0);

    return d_in * (d_w * (float)sc_val * (float)(dot_lo + dot_hi)
                 - dmin_w * (float)m_val * q8_sum);
}

// Q5_0: 22 bytes/block, 32 weights. Independent (1 thread per block).
// my_q8 is packed int32[8], d_in is input scale.
__device__ __forceinline__ float dot_q50(
    const unsigned char * data, int off,
    const int my_q8[8], float d_in
) {
    float d_w = f16_to_f32_u(__ldg((const unsigned short *)(data + off)));
    // qh at offset+2 is 2-byte aligned, not 4-byte — load byte-by-byte
    uint32_t qh_val = ((uint32_t)data[off+2]) | ((uint32_t)data[off+3] << 8)
                    | ((uint32_t)data[off+4] << 16) | ((uint32_t)data[off+5] << 24);

    // Unpack the pre-quantized activation (my_q8[k] = act[k*4..k*4+3], little-endian)
    signed char act[32];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        act[k*4 + 0] = (signed char)(my_q8[k] & 0xFF);
        act[k*4 + 1] = (signed char)((my_q8[k] >> 8) & 0xFF);
        act[k*4 + 2] = (signed char)((my_q8[k] >> 16) & 0xFF);
        act[k*4 + 3] = (signed char)((my_q8[k] >> 24) & 0xFF);
    }
    const unsigned char * qs = data + off + 6;  // 16 bytes
    // Scalar reference layout (matches CPU from_q5_0 — known correct):
    //   weight[j]    = (qs[j] & 0xF | bit_j(qh)<<4)   - 16
    //   weight[j+16] = (qs[j] >> 4 | bit_{j+16}(qh)<<4) - 16
    int sumi = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        int w_lo = (int)((qs[j] & 0x0F) | (((qh_val >> j)        & 1u) << 4)) - 16;
        int w_hi = (int)((qs[j] >> 4)   | (((qh_val >> (j + 16)) & 1u) << 4)) - 16;
        sumi += w_lo * (int)act[j];
        sumi += w_hi * (int)act[j + 16];
    }
    return d_w * d_in * (float)sumi;
}

// Q8_0: 34 bytes/block, 32 weights. Independent (1 thread per block).
__device__ __forceinline__ float dot_q80(
    const unsigned char * data, int off,
    const int my_q8[8], float d_in
) {
    float d_w = f16_to_f32_u(*(const unsigned short *)(data + off));
    const signed char * qs = (const signed char *)(data + off + 2);

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 8; l++) {
        // Mask each signed byte before packing — otherwise sign-extension of a
        // negative weight byte corrupts the higher bytes of the packed int.
        int w = ((int)qs[l*4]   & 0xFF)
              | (((int)qs[l*4+1] & 0xFF) << 8)
              | (((int)qs[l*4+2] & 0xFF) << 16)
              | (((int)qs[l*4+3] & 0xFF) << 24);
        sumi = dp4a_u(w, my_q8[l], sumi);
    }
    return d_w * d_in * (float)sumi;
}

// Q6_K: 210 bytes/block, 256 weights. Cooperative (32 lanes × 8 weights).
__device__ __forceinline__ float dot_q6k(
    const unsigned char * data, int off, int base,
    const int8_t * q8_smem, float d_in, int lane_id
) {
    // Canonical GGUF Q6_K block (210 bytes): ql[128] qh[64] scales[16] d(f16).
    // Matches the validated CPU from_q6_k group-based layout.
    const unsigned char * ql = data + off;            // 128 bytes
    const unsigned char * qh = data + off + 128;      // 64 bytes
    const signed char  * scales = (const signed char *)(data + off + 192); // 16
    float d_w = f16_to_f32_u(*(const unsigned short *)(data + off + 208));

    // Each lane handles 8 contiguous weights (32 lanes * 8 = 256).
    float sumf = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        int i  = lane_id * 8 + t;     // 0..255
        int ip = i >> 7;              // i / 128
        int k  = (i & 127) >> 5;      // (i % 128) / 32  -> 0..3
        int j  = i & 31;              // i % 32
        int ql_idx = ip * 64 + (k & 1) * 32 + j;
        int nibble = k >> 1;          // 0 for k=0,1 ; 1 for k=2,3
        int lo = (ql[ql_idx] >> (nibble * 4)) & 0x0F;
        int hi = (qh[ip * 32 + j] >> (k * 2)) & 0x03;
        int q  = (int)(lo | (hi << 4)) - 32;
        int sc = scales[ip * 8 + (j >> 4) + k * 2];
        int q8 = (int)q8_smem[base + i];
        sumf += (float)(sc * q * q8);
    }
    return d_in * d_w * sumf;
}

// F32: 128 bytes/block, 32 weights. Independent.
__device__ __forceinline__ float dot_f32(
    const unsigned char * data, int off,
    const float * input, int base
) {
    const float * w = (const float *)(data + off);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        sum += input[base + i] * w[i];
    }
    return sum;
}

// ─── Main unified GEMV kernel ───
//
// For Q4_K/Q6_K (256-weight blocks):
//   Grid: (rows, 1, 1), Block: (256, 1, 1) = 8 warps
//   Each warp handles blocks with stride num_warps.
//   Cooperative Q8: 32 lanes × 8 elements = 256 per block.
//
// For Q5_0/Q8_0 (32-weight blocks):
//   Grid: (rows/4, 1, 1), Block: (128, 1, 1) = 4 warps
//   Each warp = 1 row. Each lane handles 1 block.
//   Input loaded to shared memory once per block.
//
// format_id: 0=Q4_K, 1=Q5_0, 2=Q8_0, 3=Q6_K, 4=F32

extern "C" __global__ void gemv_unified_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks,
    int format_id
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    // ─── Path A: 32-weight formats (Q5_0, Q8_0) ───
    // 8 rows per block, 1 warp per row, input in shared memory
    // OPTIMIZATION: Pre-quantize input to Q8 ONCE (shared across all 8 warps)
    if (format_id == 1 || format_id == 2) {
        int row = blockIdx.x * 8 + warp_id;
        if (row >= rows) return;

        // Load input to shared memory (all 256 threads cooperate)
        extern __shared__ float s_input[];
        // Q8 and d_in go after the float input
        int8_t* s_q8 = (int8_t*)(s_input + cols);
        float* s_din = (float*)(s_q8 + ((cols + 3) & ~3));  // aligned

        for (int i = tid; i < cols; i += blockDim.x)
            s_input[i] = input[i];
        __syncthreads();

        // ── Pre-quantize: all warps cooperate ──
        // Each warp handles blocks: warp_id, warp_id+8, warp_id+16, ...
        for (int b = warp_id; b < num_blocks; b += num_warps) {
            int base = b * 32;
            // Each lane reads 1 value, compute amax via warp reduction
            int idx = base + lane_id;
            float v = (idx < cols) ? s_input[idx] : 0.0f;
            float av = fabsf(v);
            // Warp reduction for amax
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other = __shfl_down_sync(0xffffffff, av, offset);
                if (other > av) av = other;
            }
            float amax = __shfl_sync(0xffffffff, av, 0);
            float d_in = amax / 127.0f;
            float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
            if (lane_id == 0) s_din[b] = d_in;
            // Quantize and store
            if (idx < cols) {
                int q = __float2int_rn(v * id);
                q = max(-127, min(127, q));
                s_q8[idx] = (int8_t)q;
            }
        }
        __syncthreads();

        // ── Compute GEMV using pre-quantized Q8 ──
        float sum = 0.0f;
        const int block_bytes = (format_id == 1) ? 22 : 34;
        const int row_off = row * num_blocks * block_bytes;

        // Each lane handles a subset of blocks
        for (int b = lane_id; b < num_blocks; b += 32) {
            int off = row_off + b * block_bytes;
            int base = b * 32;
            float d_in = s_din[b];

            // Read pre-quantized Q8 from shared memory and pack
            int my_q8[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int q0 = (int)(signed char)s_q8[base + k*4 + 0];
                int q1 = (int)(signed char)s_q8[base + k*4 + 1];
                int q2 = (int)(signed char)s_q8[base + k*4 + 2];
                int q3 = (int)(signed char)s_q8[base + k*4 + 3];
                my_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            }

            if (format_id == 1) {  // Q5_0
                sum += dot_q50(data, off, my_q8, d_in);
            } else {  // Q8_0
                sum += dot_q80(data, off, my_q8, d_in);
            }
        }

        // Warp reduction (all 32 lanes → lane 0)
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);

        if (lane_id == 0) output[row] = sum;
        return;
    }

    // ─── Path B: 256-weight formats (Q4_K, Q6_K) ───
    // 1 row per block, 8 warps cooperate
    if (format_id == 0 || format_id == 3) {
        int row = blockIdx.x;
        if (row >= rows) return;

        // For Q6_K: pre-quantize input to shared memory
        extern __shared__ char smem_u[];
        int8_t * q8_smem = nullptr;
        float global_d_in = 0.0f;

        if (format_id == 3) {  // Q6_K needs shared Q8
            q8_smem = (int8_t *)smem_u;

            // Cooperative global amax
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
            __shared__ float smem_f[32];
            if (lane_id == 0) smem_f[warp_id] = local_amax;
            __syncthreads();
            if (warp_id == 0) {
                float val = (lane_id < num_warps) ? smem_f[lane_id] : 0.0f;
                for (int offset = 16; offset > 0; offset >>= 1) {
                    float other = __shfl_down_sync(0xffffffff, val, offset);
                    if (other > val) val = other;
                }
                if (lane_id == 0) smem_f[0] = val;
            }
            __syncthreads();
            float global_amax = smem_f[0];
            float d_in = global_amax / 127.0f;
            float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
            global_d_in = d_in;

            for (int i = tid; i < cols; i += blockDim.x) {
                float v = input[i] * id;
                int q = (int)(v + (v > 0 ? 0.5f : -0.5f));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                q8_smem[i] = (int8_t)q;
            }
            __syncthreads();
        }

        // Prefetch first block metadata
        const int block_bytes = (format_id == 0) ? 144 : 210;
        const int row_off = row * num_blocks * block_bytes;
        const int b_start = warp_id;

        int first_b = b_start;
        float pf_d_w = 0.0f, pf_dmin_w = 0.0f;
        const unsigned char * pf_scales = nullptr;
        const unsigned char * pf_qs = nullptr;

        // Q4_K prefetch
        if (format_id == 0 && first_b < num_blocks) {
            const int pf_off = row_off + first_b * 144;
            pf_d_w = f16_to_f32_u(__ldg((const unsigned short *)(data + pf_off)));
            pf_dmin_w = f16_to_f32_u(__ldg((const unsigned short *)(data + pf_off + 2)));
            pf_scales = data + pf_off + 4;
            pf_qs = data + pf_off + 16;
        }

        float sum = 0.0f;

        for (int b = warp_id; b < num_blocks; b += num_warps) {
            int off = row_off + b * block_bytes;
            int base = b * 256;

            if (format_id == 0) {  // Q4_K
                // Use prefetched metadata
                const float d_w = pf_d_w;
                const float dmin_w = pf_dmin_w;
                const unsigned char * scales = pf_scales;
                const unsigned char * qs = pf_qs;

                // Prefetch next
                int next_b = b + num_warps;
                if (next_b < num_blocks) {
                    const int next_off = row_off + next_b * 144;
                    pf_d_w = f16_to_f32_u(__ldg((const unsigned short *)(data + next_off)));
                    pf_dmin_w = f16_to_f32_u(__ldg((const unsigned short *)(data + next_off + 2)));
                    pf_scales = data + next_off + 4;
                    pf_qs = data + next_off + 16;
                }

                // Cooperative Q8 quantize
                int8_t my_q8[8];
                float d_in;
                q8_quantize_cooperative(input, base, cols, lane_id, my_q8, d_in);

                // Q4_K dot product
                const int group = lane_id >> 2;
                unsigned char sc_val, m_val;
                get_scale_min_k4_u(group, scales, sc_val, m_val);

                int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                          | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
                int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                          | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                          | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                          | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

                const int ones = 0x01010101;
                const int q8_packed_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                                       | (((int)(unsigned int)(unsigned char)my_q8[1]) << 8)
                                       | (((int)(unsigned int)(unsigned char)my_q8[2]) << 16)
                                       | (((int)(unsigned int)(unsigned char)my_q8[3]) << 24);
                const int q8_packed_hi = ((int)(unsigned int)(unsigned char)my_q8[4])
                                       | (((int)(unsigned int)(unsigned char)my_q8[5]) << 8)
                                       | (((int)(unsigned int)(unsigned char)my_q8[6]) << 16)
                                       | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);
                const float q8_sum = (float)(dp4a_u(q8_packed_lo, ones, 0) + dp4a_u(q8_packed_hi, ones, 0));

                const int packed = __ldg((const int *)(qs + lane_id * 4));
                const int lo = packed & 0x0F0F0F0F;
                const int hi = (packed >> 4) & 0x0F0F0F0F;
                const int dot_lo = dp4a_u(lo, q8_lo, 0);
                const int dot_hi = dp4a_u(hi, q8_hi, 0);

                sum += d_in * (d_w * (float)sc_val * (float)(dot_lo + dot_hi)
                             - dmin_w * (float)m_val * q8_sum);

            } else {  // Q6_K
                sum += dot_q6k(data, off, base, q8_smem, global_d_in, lane_id);
            }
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
            if (lane_id == 0) output[row] = sum;
        }
        return;
    }

    // ─── Path C: F32 ───
    if (format_id == 4) {
        int row = blockIdx.x;
        if (row >= rows) return;
        const float * w = (const float *)data + row * cols;
        float sum = 0.0f;
        for (int j = tid; j < cols; j += blockDim.x)
            sum += input[j] * w[j];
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
}

// ─── Unified fused gate+up GEMV ───
//
// Fused: SiLU(input · gate) * (input · up) in a single kernel.
// Q8 quantization done ONCE, reused for both gate and up dot products.
//
// format_id: 0=Q4_K, 1=Q5_0 (only these two support fused gate+up currently)

extern "C" __global__ void gemv_fused_gate_up_unified_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ gate_data,
    const unsigned char * __restrict__ up_data,
    int rows, int cols, int num_blocks,
    int format_id
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    // ─── Q5_0 fused gate+up (32-weight blocks) ───
    if (format_id == 1) {
        int row = blockIdx.x * 8 + warp_id;
        if (row >= rows) return;

        // Input to shared memory
        extern __shared__ float s_input_fgu[];
        for (int i = tid; i < cols; i += blockDim.x) {
            s_input_fgu[i] = input[i];
        }
        __syncthreads();

        float gate_sum = 0.0f;
        float up_sum = 0.0f;
        const int row_off = row * num_blocks * 22;

        for (int b = lane_id; b < num_blocks; b += 32) {
            int base = b * 32;

            // Q8 quantize ONCE from shared memory
            int my_q8[8];
            float d_in;
            q8_quantize_independent(s_input_fgu, base, cols, my_q8, d_in);

            // Gate dot product
            int gate_off = row_off + b * 22;
            gate_sum += dot_q50(gate_data, gate_off, my_q8, d_in);

            // Up dot product (reuse my_q8!)
            int up_off = row_off + b * 22;
            up_sum += dot_q50(up_data, up_off, my_q8, d_in);
        }

        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
            up_sum   += __shfl_down_sync(0xffffffff, up_sum, offset);
        }

        if (lane_id == 0) output[row] = silu_u(gate_sum) * up_sum;
        return;
    }

    // ─── Q4_K fused gate+up (256-weight blocks) ───
    if (format_id == 0) {
        // Grid: (rows * chunks, 1, 1), Block: (256, 1, 1)
        const int chunks_per_row = gridDim.x / rows;
        const int row = blockIdx.x / chunks_per_row;
        const int chunk_idx = blockIdx.x % chunks_per_row;
        if (row >= rows) return;

        const int blocks_per_chunk = (num_blocks + chunks_per_row - 1) / chunks_per_row;
        const int b_start = chunk_idx * blocks_per_chunk;
        int b_end = b_start + blocks_per_chunk;
        if (b_end > num_blocks) b_end = num_blocks;

        float gate_sum = 0.0f;
        float up_sum = 0.0f;
        const int gate_row_off = row * num_blocks * 144;
        const int up_row_off = row * num_blocks * 144;

        // Prefetch first block metadata
        int first_b = b_start + warp_id;
        float pf_gate_d = 0.0f, pf_gate_dmin = 0.0f;
        const unsigned char * pf_gate_scales = nullptr;
        const unsigned char * pf_gate_qs = nullptr;
        float pf_up_d = 0.0f, pf_up_dmin = 0.0f;
        const unsigned char * pf_up_scales = nullptr;
        const unsigned char * pf_up_qs = nullptr;

        if (first_b < b_end) {
            int goff = gate_row_off + first_b * 144;
            pf_gate_d = f16_to_f32_u(__ldg((const unsigned short *)(gate_data + goff)));
            pf_gate_dmin = f16_to_f32_u(__ldg((const unsigned short *)(gate_data + goff + 2)));
            pf_gate_scales = gate_data + goff + 4;
            pf_gate_qs = gate_data + goff + 16;

            int uoff = up_row_off + first_b * 144;
            pf_up_d = f16_to_f32_u(__ldg((const unsigned short *)(up_data + uoff)));
            pf_up_dmin = f16_to_f32_u(__ldg((const unsigned short *)(up_data + uoff + 2)));
            pf_up_scales = up_data + uoff + 4;
            pf_up_qs = up_data + uoff + 16;
        }

        for (int b = b_start + warp_id; b < b_end; b += num_warps) {
            const int base = b * 256;

            // Use prefetched gate metadata
            const float gd_w = pf_gate_d;
            const float gdmin_w = pf_gate_dmin;
            const unsigned char * g_scales = pf_gate_scales;
            const unsigned char * g_qs = pf_gate_qs;

            // Use prefetched up metadata
            const float ud_w = pf_up_d;
            const float udmin_w = pf_up_dmin;
            const unsigned char * u_scales = pf_up_scales;
            const unsigned char * u_qs = pf_up_qs;

            // Prefetch NEXT block metadata
            int next_b = b + num_warps;
            if (next_b < b_end) {
                int ng = gate_row_off + next_b * 144;
                pf_gate_d = f16_to_f32_u(__ldg((const unsigned short *)(gate_data + ng)));
                pf_gate_dmin = f16_to_f32_u(__ldg((const unsigned short *)(gate_data + ng + 2)));
                pf_gate_scales = gate_data + ng + 4;
                pf_gate_qs = gate_data + ng + 16;

                int nu = up_row_off + next_b * 144;
                pf_up_d = f16_to_f32_u(__ldg((const unsigned short *)(up_data + nu)));
                pf_up_dmin = f16_to_f32_u(__ldg((const unsigned short *)(up_data + nu + 2)));
                pf_up_scales = up_data + nu + 4;
                pf_up_qs = up_data + nu + 16;
            }

            // Cooperative Q8 quantize ONCE
            int8_t my_q8[8];
            float d_in;
            q8_quantize_cooperative(input, base, cols, lane_id, my_q8, d_in);

            // Pack Q8 for dp4a (shared by gate and up)
            int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                      | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                      | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                      | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
            int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                      | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                      | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                      | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

            const int ones = 0x01010101;
            const int q8_packed_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                                   | (((int)(unsigned int)(unsigned char)my_q8[1]) << 8)
                                   | (((int)(unsigned int)(unsigned char)my_q8[2]) << 16)
                                   | (((int)(unsigned int)(unsigned char)my_q8[3]) << 24);
            const int q8_packed_hi = ((int)(unsigned int)(unsigned char)my_q8[4])
                                   | (((int)(unsigned int)(unsigned char)my_q8[5]) << 8)
                                   | (((int)(unsigned int)(unsigned char)my_q8[6]) << 16)
                                   | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);
            const float q8_sum = (float)(dp4a_u(q8_packed_lo, ones, 0) + dp4a_u(q8_packed_hi, ones, 0));

            // Gate dot product
            const int group = lane_id >> 2;
            unsigned char g_sc, g_m;
            get_scale_min_k4_u(group, g_scales, g_sc, g_m);
            int g_packed = __ldg((const int *)(g_qs + lane_id * 4));
            int g_lo = g_packed & 0x0F0F0F0F;
            int g_hi = (g_packed >> 4) & 0x0F0F0F0F;
            int g_dot_lo = dp4a_u(g_lo, q8_lo, 0);
            int g_dot_hi = dp4a_u(g_hi, q8_hi, 0);
            gate_sum += d_in * (gd_w * (float)g_sc * (float)(g_dot_lo + g_dot_hi)
                              - gdmin_w * (float)g_m * q8_sum);

            // Up dot product (reuse Q8!)
            unsigned char u_sc, u_m;
            get_scale_min_k4_u(group, u_scales, u_sc, u_m);
            int u_packed = __ldg((const int *)(u_qs + lane_id * 4));
            int u_lo = u_packed & 0x0F0F0F0F;
            int u_hi = (u_packed >> 4) & 0x0F0F0F0F;
            int u_dot_lo = dp4a_u(u_lo, q8_lo, 0);
            int u_dot_hi = dp4a_u(u_hi, q8_hi, 0);
            up_sum += d_in * (ud_w * (float)u_sc * (float)(u_dot_lo + u_dot_hi)
                            - udmin_w * (float)u_m * q8_sum);
        }

        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
            up_sum   += __shfl_down_sync(0xffffffff, up_sum, offset);
        }

        // Block reduction
        __shared__ float s_gate[32];
        __shared__ float s_up[32];
        if (lane_id == 0) {
            s_gate[warp_id] = gate_sum;
            s_up[warp_id] = up_sum;
        }
        __syncthreads();

        if (warp_id == 0) {
            gate_sum = (lane_id < num_warps) ? s_gate[lane_id] : 0.0f;
            up_sum   = (lane_id < num_warps) ? s_up[lane_id] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
                up_sum   += __shfl_down_sync(0xffffffff, up_sum, offset);
            }
            if (lane_id == 0) {
                if (chunks_per_row > 1) {
                    atomicAdd(&output[row], silu_u(gate_sum) * up_sum);
                } else {
                    output[row] = silu_u(gate_sum) * up_sum;
                }
            }
        }
    }
}
