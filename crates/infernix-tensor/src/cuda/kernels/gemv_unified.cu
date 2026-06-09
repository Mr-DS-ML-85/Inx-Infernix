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
    const float d_w    = f16_to_f32_u(__ldg((const unsigned short *)(data + off)));
    const float dmin_w = f16_to_f32_u(__ldg((const unsigned short *)(data + off + 2)));
    const unsigned char * scales = data + off + 4;   // 12 bytes, 6-bit packed
    const unsigned char * qs     = data + off + 16;  // 128 bytes

    // Blocked GGUF layout (matches trusted CPU from_q4_km):
    //   weights jo*64 + 0..31  = lo nibbles of qs[jo*32 + 0..31], scale grp 2*jo
    //   weights jo*64 + 32..63 = hi nibbles of qs[jo*32 + 0..31], scale grp 2*jo+1
    // Lane l owns the 8 consecutive weights base+l*8..+7 (== cooperative Q8 layout),
    // which all fall in one nibble-half and one scale group (group == lane_id>>2).
    const int  jo      = lane_id >> 3;                 // 64-weight super-group (0..3)
    const bool is_hi   = (lane_id & 4) != 0;           // upper nibble half?
    const int  qs_base = jo * 32 + (lane_id & 3) * 8;  // first qs byte for this lane
    const int  group   = lane_id >> 2;                 // 6-bit scale/min selector (0..7)

    unsigned char sc_val, m_val;
    get_scale_min_k4_u(group, scales, sc_val, m_val);

    int dot_q = 0, sum_a = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int q4 = is_hi ? ((qs[qs_base + j] >> 4) & 0x0F)
                       :  (qs[qs_base + j]       & 0x0F);
        int a  = (int)my_q8[j];
        dot_q += q4 * a;
        sum_a += a;
    }
    return d_in * (d_w * (float)sc_val * (float)dot_q
                 - dmin_w * (float)m_val * (float)sum_a);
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
    const unsigned char * data, int off,
    const int8_t my_q8[8], float d_in, int lane_id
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
        int q8 = (int)my_q8[t];   // lane's per-block activation (input[base + lane*8 + t])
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

        // Q4_K and Q6_K both quantize the activation per-block cooperatively
        // inside the dot loop (no global pre-quant — see Q6_K branch below).

        const int block_bytes = (format_id == 0) ? 144 : 210;
        const int row_off = row * num_blocks * block_bytes;

        float sum = 0.0f;

        for (int b = warp_id; b < num_blocks; b += num_warps) {
            int off  = row_off + b * block_bytes;
            int base = b * 256;

            // Per-block cooperative Q8 quantization isolates massive-activation
            // outliers to their own 256-wide block — a single global scale would
            // crush all normal-magnitude inputs to zero (the layer-2 down_proj bug).
            int8_t my_q8[8];
            float d_in;
            q8_quantize_cooperative(input, base, cols, lane_id, my_q8, d_in);

            if (format_id == 0)   // Q4_K
                sum += dot_q4k(data, off, my_q8, d_in, lane_id);
            else                  // Q6_K
                sum += dot_q6k(data, off, my_q8, d_in, lane_id);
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

        for (int b = b_start + warp_id; b < b_end; b += num_warps) {
            const int base = b * 256;

            // Cooperative Q8 quantize ONCE, reused for both gate and up.
            int8_t my_q8[8];
            float d_in;
            q8_quantize_cooperative(input, base, cols, lane_id, my_q8, d_in);

            // Same corrected blocked-layout dot used by Path B (matches CPU oracle).
            const int g_off = gate_row_off + b * 144;
            const int u_off = up_row_off   + b * 144;
            gate_sum += dot_q4k(gate_data, g_off, my_q8, d_in, lane_id);
            up_sum   += dot_q4k(up_data,   u_off, my_q8, d_in, lane_id);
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
