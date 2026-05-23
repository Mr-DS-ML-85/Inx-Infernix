// gemv_fused_gate_up_q4k — Fused gate+up GEMV with inline SiLU*mul for Q4_K format.
//
// Current path: gate GEMV + up GEMV + silu_mul = 3 launches
// Fused path:   single kernel = 1 launch
//
// Key optimization: Q8 input quantization is done ONCE and shared across
// both gate and up dp4a computations.
//
// Grid: (rows * chunks, 1, 1), Block: (256, 1, 1)
// Output: SiLU(input · gate_weights[row]) * (input · up_weights[row])

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

__device__ __forceinline__ int get_int_b1_fgu_q4k(const unsigned char * x, int i32) {
    int x32  = x[4*i32 + 0];
    x32     |= x[4*i32 + 1] << 8;
    x32     |= x[4*i32 + 2] << 16;
    x32     |= x[4*i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int dp4a_fgu_q4k(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

__device__ __forceinline__ float f16_to_f32_fgu_q4k(unsigned short h) {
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

__device__ __forceinline__ void get_scale_min_k4_fgu(int j, const unsigned char * q, unsigned char & sc, unsigned char & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float silu_fgu(float x) {
    return x / (1.0f + expf(-x));
}

// Compute one Q4_K block's dot product against pre-quantized Q8 input.
__device__ __forceinline__ float q4k_block_dot(
    const unsigned char * data, int off, int cols, float d_in
) {
    float d_w = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(data + off)));
    float dmin_w = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(data + off + 2)));
    const unsigned char * scales = data + off + 4;
    const unsigned char * qs = data + off + 16;

    // Re-quantize input block to Q8 (same as gemv_q4k_f32 Phase 1)
    // We need the original input for this, so we pass it in separately.
    // Actually, for the fused kernel we need to restructure...
    // The Q4_K kernel quantizes input per-warp, so each warp handles its own blocks.
    // We can't easily share Q8 across gate and up because the Q4_K kernel's
    // cooperative quantization pattern is per-warp.

    // Fallback: compute Q8 in the caller and pass as shared memory.
    // For now, just do two separate dot products (still saves 1 launch + silu_mul launch).

    // Actually the Q4_K kernel is different from Q5_0 — it uses cooperative quantization
    // where each lane handles 8 elements of a 256-element block. The Q8 is in registers,
    // not shared memory. So we CAN share it within a single block.

    // But the Q4_K dot product uses per-lane weights (lane_id*4 bytes), not block-level.
    // Each warp processes one Q4_K block cooperatively.
    // So within one iteration of the warp loop, after quantizing once:
    //   - Compute gate dot product (using gate's scales/qs)
    //   - Compute up dot product (using up's scales/qs)
    // Both use the SAME my_q8 from the shared input quantization.

    // This requires passing both gate and up data pointers.
    // We'll handle this in the main kernel body, not in this helper.
    return 0.0f; // placeholder — actual logic is inline in the kernel
}

extern "C" __global__ void gemv_fused_gate_up_q4k(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ gate_data,
    const unsigned char * __restrict__ up_data,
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

    float gate_sum = 0.0f;
    float up_sum = 0.0f;

    const int gate_row_off = row * num_blocks * 144;
    const int up_row_off = row * num_blocks * 144;

    // Prefetch first block metadata for gate
    int first_b = b_start + warp_id;
    float pf_gate_d = 0.0f, pf_gate_dmin = 0.0f;
    const unsigned char * pf_gate_scales = nullptr;
    const unsigned char * pf_gate_qs = nullptr;
    float pf_up_d = 0.0f, pf_up_dmin = 0.0f;
    const unsigned char * pf_up_scales = nullptr;
    const unsigned char * pf_up_qs = nullptr;

    if (first_b < b_end) {
        int goff = gate_row_off + first_b * 144;
        pf_gate_d = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(gate_data + goff)));
        pf_gate_dmin = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(gate_data + goff + 2)));
        pf_gate_scales = gate_data + goff + 4;
        pf_gate_qs = gate_data + goff + 16;

        int uoff = up_row_off + first_b * 144;
        pf_up_d = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(up_data + uoff)));
        pf_up_dmin = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(up_data + uoff + 2)));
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

        // Prefetch NEXT block metadata for both gate and up
        int next_b = b + num_warps;
        if (next_b < b_end) {
            int ng = gate_row_off + next_b * 144;
            pf_gate_d = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(gate_data + ng)));
            pf_gate_dmin = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(gate_data + ng + 2)));
            pf_gate_scales = gate_data + ng + 4;
            pf_gate_qs = gate_data + ng + 16;

            int nu = up_row_off + next_b * 144;
            pf_up_d = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(up_data + nu)));
            pf_up_dmin = f16_to_f32_fgu_q4k(__ldg((const unsigned short *)(up_data + nu + 2)));
            pf_up_scales = up_data + nu + 4;
            pf_up_qs = up_data + nu + 16;
        }

        // Phase 1: Cooperative Q8 quantization (shared by gate and up)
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

        // Pack Q8 for dp4a (shared by both gate and up)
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
        const float q8_sum = (float)(dp4a_fgu_q4k(q8_packed_lo, ones, 0)
                                   + dp4a_fgu_q4k(q8_packed_hi, ones, 0));

        // Phase 2a: Gate dot product (reuse my_q8)
        const int group = lane_id >> 2;
        unsigned char g_sc, g_m;
        get_scale_min_k4_fgu(group, g_scales, g_sc, g_m);

        int g_packed = __ldg((const int *)(g_qs + lane_id * 4));
        int g_lo = g_packed & 0x0F0F0F0F;
        int g_hi = (g_packed >> 4) & 0x0F0F0F0F;
        int g_dot_lo = dp4a_fgu_q4k(g_lo, q8_lo, 0);
        int g_dot_hi = dp4a_fgu_q4k(g_hi, q8_hi, 0);
        float g_partial = gd_w * (float)g_sc * (float)(g_dot_lo + g_dot_hi)
                        - gdmin_w * (float)g_m * q8_sum;
        gate_sum += d_in * g_partial;

        // Phase 2b: Up dot product (reuse my_q8 again!)
        unsigned char u_sc, u_m;
        get_scale_min_k4_fgu(group, u_scales, u_sc, u_m);

        int u_packed = __ldg((const int *)(u_qs + lane_id * 4));
        int u_lo = u_packed & 0x0F0F0F0F;
        int u_hi = (u_packed >> 4) & 0x0F0F0F0F;
        int u_dot_lo = dp4a_fgu_q4k(u_lo, q8_lo, 0);
        int u_dot_hi = dp4a_fgu_q4k(u_hi, q8_hi, 0);
        float u_partial = ud_w * (float)u_sc * (float)(u_dot_lo + u_dot_hi)
                        - udmin_w * (float)u_m * q8_sum;
        up_sum += d_in * u_partial;
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        gate_sum += __shfl_down_sync(0xffffffff, gate_sum, offset);
        up_sum   += __shfl_down_sync(0xffffffff, up_sum, offset);
    }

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
                atomicAdd(&output[row], silu_fgu(gate_sum) * up_sum);
            } else {
                output[row] = silu_fgu(gate_sum) * up_sum;
            }
        }
    }
}
