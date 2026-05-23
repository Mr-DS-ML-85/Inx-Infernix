// Optimized Q4_K GEMV — splits each row across multiple blocks for full GPU utilization.
// Each block handles a CHUNK of the row's weight blocks, then we reduce across blocks.
// This keeps all 24 SMs busy instead of just 7.

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;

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

// ─── Optimized Q4_K GEMV (llama.cpp-style) ───
// Grid: (rows * chunks_per_row, 1, 1) — multiple blocks per row for small models.
// Each warp processes ONE Q4_K block cooperatively.
//
// Key design:
// 1. Cooperative Q8 quantization: 32 threads x 8 elements = 256 per block
// 2. Distributed dp4a: each thread handles 8 unique weights (lane_id * 4 bytes)
// 3. Q8 in registers: zero shared memory for quantized input
// 4. dp4a for q8_sum: 2 dp4a with ones-vector instead of scalar add chain
// 5. __ldg() texture-cache loads for read-only weight data
// 6. Software prefetch: next block's (d, dmin, scales) overlaps current dp4a
//
// Q4_K block: [half d, half dmin, 12 x scales, 128 x qs] = 144 bytes per 256 weights
//   qs layout: byte[k] → lo nibble = weight 2k, hi nibble = weight 2k+1
//   Thread t reads qs[4t..4t+3] → weights 8t..8t+7
//
extern "C" __global__ void gemv_q4k_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks
) {
    // Grid mapping: blockIdx.x = row * chunks + chunk_idx
    const int chunks_per_row = gridDim.x / rows;
    const int row = blockIdx.x / chunks_per_row;
    const int chunk_idx = blockIdx.x % chunks_per_row;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    // Each chunk handles a range of blocks
    const int blocks_per_chunk = (num_blocks + chunks_per_row - 1) / chunks_per_row;
    const int b_start = chunk_idx * blocks_per_chunk;
    int b_end = b_start + blocks_per_chunk;
    if (b_end > num_blocks) b_end = num_blocks;

    float sum = 0.0f;

    // Row offset into weight data: row r's blocks at data[r * num_blocks * 144]
    const int row_off = row * num_blocks * 144;

    // ── Prefetch first block's metadata before the loop ──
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

    // Each warp iterates over its assigned Q4_K blocks
    for (int b = b_start + warp_id; b < b_end; b += num_warps) {
        const int off = row_off + b * 144;
        const int base = b * 256;

        // ── Use prefetched metadata ──
        const float d_w = pf_d_w;
        const float dmin_w = pf_dmin_w;
        const unsigned char * scales = pf_scales;
        const unsigned char * qs = pf_qs;

        // ── Prefetch NEXT block's metadata (overlaps Phase 1 + Phase 2 below) ──
        int next_b = b + num_warps;
        if (next_b < b_end) {
            const int next_off = row_off + next_b * 144;
            pf_d_w = f16_to_f32(__ldg((const unsigned short *)(data + next_off)));
            pf_dmin_w = f16_to_f32(__ldg((const unsigned short *)(data + next_off + 2)));
            pf_scales = data + next_off + 4;
            pf_qs = data + next_off + 16;
        }

        // ── Phase 1: Cooperative Q8 quantization ──
        // Each thread handles 8 consecutive input elements: base + lane_id*8 .. +7
        float local_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            float v = (idx < cols) ? fabsf(input[idx]) : 0.0f;
            if (v > local_amax) local_amax = v;
        }
        // Warp-level amax reduction (all 32 threads contribute)
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, local_amax, offset);
            if (other > local_amax) local_amax = other;
        }
        const float amax = __shfl_sync(0xffffffff, local_amax, 0);
        const float d_in = amax / 127.0f;
        const float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

        // Quantize 8 elements to Q8 in registers
        int8_t my_q8[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            float v = (idx < cols) ? input[idx] * id : 0.0f;
            int q = __float2int_rn(v);
            q = max(-127, min(127, q));
            my_q8[i] = (int8_t)q;
        }

        // ── Phase 2: Distributed dp4a dot product ──
        // Thread t reads qs[4t..4t+3] → 8 weights in group (t/4), all with same (sc, m)
        const int group = lane_id >> 2;  // 0-7
        unsigned char sc_val, m_val;
        get_scale_min_k4(group, scales, sc_val, m_val);

        // Pack Q8 values for dp4a:
        // lo nibbles → weights at even positions: my_q8[0,2,4,6]
        // hi nibbles → weights at odd positions:  my_q8[1,3,5,7]
        int q8_lo = ((int)(unsigned int)(unsigned char)my_q8[0])
                  | (((int)(unsigned int)(unsigned char)my_q8[2]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[4]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[6]) << 24);
        int q8_hi = ((int)(unsigned int)(unsigned char)my_q8[1])
                  | (((int)(unsigned int)(unsigned char)my_q8[3]) << 8)
                  | (((int)(unsigned int)(unsigned char)my_q8[5]) << 16)
                  | (((int)(unsigned int)(unsigned char)my_q8[7]) << 24);

        // Read 4 weight bytes via __ldg (texture cache) and split into lo/hi nibbles
        const int packed = __ldg((const int *)(qs + lane_id * 4));
        const int lo = packed & 0x0F0F0F0F;
        const int hi = (packed >> 4) & 0x0F0F0F0F;

        // dp4a: 4-way int8 dot product (uses __dp4a on sm_61+)
        const int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
        const int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

        // q8_sum for dmin subtraction: dp4a with ones-vector (2 instructions vs 8 adds)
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

        // Accumulate: weight = d_w * sc * q4 - dmin_w * m
        // dot(input, weight) = d_in * (d_w * sc * dot_q4q8 - dmin_w * m * sum_q8)
        const float partial = d_w * (float)sc_val * (float)(dot_lo + dot_hi)
                            - dmin_w * (float)m_val * q8_sum;
        sum += d_in * partial;
    }

    // ── Warp reduction: each lane has a DIFFERENT partial sum ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // ── Block reduction across warps ──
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

// ─── GPU Argmax — single-block parallel reduction ───
// Grid: (1, 1, 1), Block: (256, 1, 1)
// Each thread scans a chunk of vocab using float4 vectorized loads, then warp + shared memory reduction.
// Output: single int32 at out_idx[0].
extern "C" __global__ void argmax_f32(
    const float * __restrict__ logits,
    int * __restrict__ out_idx,
    int vocab_size
) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;

    float best_val = -1e30f;
    int best_idx = 0;

    // ── Phase 1: Vectorized float4 main loop ──
    // 4 floats per load = 4x fewer load instructions, better memory throughput
    const int num_vec4 = vocab_size >> 2;  // vocab_size / 4
    #pragma unroll 4
    for (int i = tid; i < num_vec4; i += blockDim.x) {
        float4 v = __ldg((const float4 *)(logits + i * 4));
        if (v.x > best_val) { best_val = v.x; best_idx = i * 4 + 0; }
        if (v.y > best_val) { best_val = v.y; best_idx = i * 4 + 1; }
        if (v.z > best_val) { best_val = v.z; best_idx = i * 4 + 2; }
        if (v.w > best_val) { best_val = v.w; best_idx = i * 4 + 3; }
    }

    // ── Phase 2: Scalar remainder (vocab_size % 4 elements) ──
    for (int i = num_vec4 * 4 + tid; i < vocab_size; i += blockDim.x) {
        float v = __ldg(logits + i);
        if (v > best_val) { best_val = v; best_idx = i; }
    }

    // ── Warp reduction: find max value and index ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, best_val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    __shared__ float shared_val[32];
    __shared__ int shared_idx[32];
    if (lane_id == 0) {
        shared_val[warp_id] = best_val;
        shared_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < num_warps) ? shared_val[lane_id] : -1e30f;
        int idx = (lane_id < num_warps) ? shared_idx[lane_id] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xffffffff, val, offset);
            int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }
        if (lane_id == 0) out_idx[0] = idx;
    }
}

// ─── Q8_0 GEMV — 1 row per block, 8 warps cooperatively ───
// Block: [2 bytes f16 scale + 32 bytes int8] = 34 bytes per 32 weights
//
// Phase 1: Pre-quantize input to Q8 in shared memory (shared across all warps)
// Phase 2: Each warp handles a subset of blocks, dp4a dot product, then reduce.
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

    extern __shared__ char smem[];
    int8_t* q8 = (int8_t*)smem;
    int smem_off = (cols + 3) & ~3;
    float* block_din = (float*)(smem + smem_off);

    // Phase 1: Pre-quantize input to Q8 in shared memory
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int base = b * 32;
        float v = (base + lane_id < cols) ? input[base + lane_id] : 0.0f;
        float av = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, av, offset);
            if (other > av) av = other;
        }
        float amax = __shfl_sync(0xffffffff, av, 0);
        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        if (lane_id == 0) block_din[b] = d_in;
        int q = __float2int_rn(v * id);
        q = max(-127, min(127, q));
        if (base + lane_id < cols) q8[base + lane_id] = (int8_t)q;
    }
    __syncthreads();

    // Phase 2: dp4a dot product, each warp handles blocks with stride
    float sum = 0.0f;
    const int row_off = row * num_blocks * 34;
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row_off + b * 34;
        float d_w = f16_to_f32(*(const unsigned short *)(data + off));
        const signed char* qs = (const signed char*)(data + off + 2);
        int base = b * 32;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 8; l++) {
            int w = (int)qs[l*4] | ((int)qs[l*4+1] << 8) | ((int)qs[l*4+2] << 16) | ((int)qs[l*4+3] << 24);
            int q = (int)q8[base+l*4] | ((int)q8[base+l*4+1] << 8) | ((int)q8[base+l*4+2] << 16) | ((int)q8[base+l*4+3] << 24);
            sumi = ggml_cuda_dp4a(w, q, sumi);
        }
        sum += d_w * block_din[b] * (float)sumi;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[32];
    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? warp_sums[lane_id] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) output[row] = sum;
    }
}

// ─── Q5_0 x Q8_1 GEMV — optimized ───
// Block: [half d, 4 x uint8 qh, 16 x uint8 qs] = 22 bytes per 32 weights
//
// Key optimizations over scalar version:
// 1. float4 vectorized loads for input (8 loads vs 32 scalar loads)
// 2. __ldg texture-cache loads for qh, qs, and d weight data
// 3. Register-only Q8: quantized input stored as packed int32 in registers (no array spill)
// 4. dp4a integer dot product for the main computation
// 5. #pragma unroll on all fixed-trip loops
// 6. Tree-structured amax reduction (no data dependency chain)
//
// Q5_0 weight decoding:
//   qs byte[k] → lo nibble = weight bits [3:0] for 2k, hi nibble = weight bits [3:0] for 2k+1
//   qh bit[k]  → weight bit [4] for each of the 32 weights
//   5-bit value = (qs_nibble) | (qh_bit << 4), then subtract 16 to center at 0
extern "C" __global__ void gemv_q5_0_f32(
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
    const int row_off = row * num_blocks * 22;

    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int off = row_off + b * 22;
        float d_w = f16_to_f32(__ldg((const unsigned short *)(data + off)));
        int base = b * 32;

        // ── Phase 1: Vectorized input loads + amax + Q8 quantization ──
        // Load 32 floats as 8 float4 loads (8 loads vs 32 scalar loads)
        float inp[32];
        {
            float4 fv;
            fv = __ldg((const float4 *)(input + base + 0));   inp[0]  = fv.x; inp[1]  = fv.y; inp[2]  = fv.z; inp[3]  = fv.w;
            fv = __ldg((const float4 *)(input + base + 4));   inp[4]  = fv.x; inp[5]  = fv.y; inp[6]  = fv.z; inp[7]  = fv.w;
            fv = __ldg((const float4 *)(input + base + 8));   inp[8]  = fv.x; inp[9]  = fv.y; inp[10] = fv.z; inp[11] = fv.w;
            fv = __ldg((const float4 *)(input + base + 12));  inp[12] = fv.x; inp[13] = fv.y; inp[14] = fv.z; inp[15] = fv.w;
            fv = __ldg((const float4 *)(input + base + 16));  inp[16] = fv.x; inp[17] = fv.y; inp[18] = fv.z; inp[19] = fv.w;
            fv = __ldg((const float4 *)(input + base + 20));  inp[20] = fv.x; inp[21] = fv.y; inp[22] = fv.z; inp[23] = fv.w;
            fv = __ldg((const float4 *)(input + base + 24));  inp[24] = fv.x; inp[25] = fv.y; inp[26] = fv.z; inp[27] = fv.w;
            fv = __ldg((const float4 *)(input + base + 28));  inp[28] = fv.x; inp[29] = fv.y; inp[30] = fv.z; inp[31] = fv.w;
        }

        // amax via tree reduction — no dependency chain
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            float av = fabsf(inp[i]);
            if (av > amax) amax = av;
        }

        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;

        // Quantize 32 floats to int8, pack 4 at a time into 8 int32 registers.
        // my_q8[k] holds q8[k*4+0..3] packed as 4 int8 lanes.
        // This is a register-only array — the compiler will keep it in registers.
        int my_q8[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q0 = max(-127, min(127, __float2int_rn(inp[k*4+0] * id)));
            int q1 = max(-127, min(127, __float2int_rn(inp[k*4+1] * id)));
            int q2 = max(-127, min(127, __float2int_rn(inp[k*4+2] * id)));
            int q3 = max(-127, min(127, __float2int_rn(inp[k*4+3] * id)));
            my_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }

        // ── Phase 2: dp4a dot product with vectorized weight loads ──
        // Load qh as a single int32 (4 bytes) via __ldg
        uint32_t qh_val = __ldg((const uint32_t *)(data + off + 2));

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            // Load 4 qs bytes as a single int32 via __ldg (texture cache)
            int packed = __ldg((const int *)(data + off + 6 + l * 4));

            // First 4 weights (lo nibble + qh low bits)
            int vi0 = (packed & 0x0F0F0F0F);
            vi0 |= ((qh_val >> (l * 8 + 0)) << 4) & 0x00000010;
            vi0 |= ((qh_val >> (l * 8 + 1)) << 11) & 0x00001000;
            vi0 |= ((qh_val >> (l * 8 + 2)) << 18) & 0x00100000;
            vi0 |= ((qh_val >> (l * 8 + 3)) << 25) & 0x10000000;
            vi0 -= 0x10101010;
            sumi = ggml_cuda_dp4a(vi0, my_q8[l * 2], sumi);

            // Next 4 weights (hi nibble + qh high bits)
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

    // ── Warp reduction ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // ── Block reduction across warps ──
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

// ─── Q6_K x Q8_1 GEMV ───
// Optimized: pre-quantize input to shared memory instead of per-thread stack array.
// Eliminates 256-byte stack allocation per thread that was spilling to DRAM.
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

    // Pre-quantize input to Q8 in shared memory (cooperative, all warps participate)
    // Pad to next multiple of 256 to handle non-aligned cols safely
    extern __shared__ char smem_q6k[];
    int8_t* q8_smem = (int8_t*)smem_q6k;  // padded_cols bytes needed
    const int padded_cols = (cols + 255) & ~255;  // round up to multiple of 256

    // Phase 1: Compute per-block amax and quantize cooperatively
    // Each thread handles multiple elements with stride
    float local_amax = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        float v = input[i];
        float av = v < 0 ? -v : v;
        if (av > local_amax) local_amax = av;
    }
    // Warp-level amax reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_amax, offset);
        if (other > local_amax) local_amax = other;
    }
    // Cross-warp reduction via shared memory
    float* smem_f = (float*)smem_q6k;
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

    // Quantize input to Q8 in shared memory
    for (int i = tid; i < cols; i += blockDim.x) {
        float v = input[i] * id;
        int q = (int)(v + (v > 0 ? 0.5f : -0.5f));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q8_smem[i] = (int8_t)q;
    }
    __syncthreads();

    // Phase 2: dp4a dot product, each warp processes blocks with stride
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

// ─── F32 GEMV — simple, one block per row ───
extern "C" __global__ void gemv_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;
    float sum = 0.0f;
    const float* w = weight + row * cols;
    for (int j = tid; j < cols; j += blockDim.x)
        sum += input[j] * w[j];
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
