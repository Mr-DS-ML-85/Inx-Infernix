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

// Load 4 bytes as int assuming only 2-byte alignment (two uint16 reads).
// Needed for Q5_0/Q8_0 whose 22/34-byte blocks are not 4-byte aligned, so a
// direct (int*) cast would fault. Matches llama.cpp get_int_b2.
__device__ __forceinline__ int get_int_b2_u(const unsigned char * x, int i32) {
    const unsigned short * x16 = (const unsigned short *) x;  // 2-byte aligned
    return (int)x16[2*i32 + 0] | ((int)x16[2*i32 + 1] << 16);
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

    // Vectorized dot (matches llama.cpp vec_dot_q4_K): load the 8 weight-bytes
    // this lane owns as 2 aligned ints, extract 4 nibbles each into int8x4 with
    // a single shift+mask, then accumulate via dp4a. Integer math is bit-for-bit
    // identical to the scalar loop, but the inner loop collapses from ~8 byte
    // loads + 16 scalar ops to 2 loads + 4 dp4a — instruction count is the
    // dominant cost in this memory-bound GEMV, so this is the headline win.
    // qs_base = jo*32 + (lane&3)*8 and off+16 are both multiples of 8, so the
    // (const int*) cast is always 4-byte aligned.
    const int * qs32 = (const int *)(qs + qs_base);
    const int qi0 = __ldg(qs32 + 0);          // weights base+0..3 (low) / hi
    const int qi1 = __ldg(qs32 + 1);          // weights base+4..7
    int w0, w1;
    if (is_hi) {
        w0 = (qi0 >> 4) & 0x0F0F0F0F;
        w1 = (qi1 >> 4) & 0x0F0F0F0F;
    } else {
        w0 = qi0 & 0x0F0F0F0F;
        w1 = qi1 & 0x0F0F0F0F;
    }
    // Pack the 8 int8 activations this lane owns into 2 int8x4 words.
    const int a0 = (my_q8[0] & 0xFF) | ((my_q8[1] & 0xFF) << 8)
                 | ((my_q8[2] & 0xFF) << 16) | ((my_q8[3] & 0xFF) << 24);
    const int a1 = (my_q8[4] & 0xFF) | ((my_q8[5] & 0xFF) << 8)
                 | ((my_q8[6] & 0xFF) << 16) | ((my_q8[7] & 0xFF) << 24);

    // dot_q = Σ q4·a ; sum_a = Σ a  (0x01010101 sums the four int8 lanes)
    const int dot_q = dp4a_u(w1, a1, dp4a_u(w0, a0, 0));
    const int sum_a = dp4a_u(0x01010101, a1, dp4a_u(0x01010101, a0, 0));

    return d_in * (d_w * (float)sc_val * (float)dot_q
                 - dmin_w * (float)m_val * (float)sum_a);
}

// Q5_0: 22 bytes/block, 32 weights. Independent (1 thread per block).
// Σ of the 32 quantized activations packed in my_q8 (the Q5_0 -16 offset term).
// Depends ONLY on the activation block, so it is computed ONCE per block and
// reused across every weight row (gate AND up) instead of inside each dot.
__device__ __forceinline__ int q8_block_sum(const int my_q8[8]) {
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 8; k++) s = dp4a_u(0x01010101, my_q8[k], s);
    return s;
}

// my_q8 is packed int32[8], d_in is input scale, act_sum = q8_block_sum(my_q8).
__device__ __forceinline__ float dot_q50(
    const unsigned char * data, int off,
    const int my_q8[8], float d_in, int act_sum
) {
    const float d_w = f16_to_f32_u(__ldg((const unsigned short *)(data + off)));
    // qh (4 bytes at off+2) is 2-byte aligned: read as one int (2×u16), not 4
    // byte loads — fewer instructions, which dominates this ~2-op/byte GEMV.
    const uint32_t qh = (uint32_t)get_int_b2_u(data + off + 2, 0);
    const unsigned char * qs = data + off + 6;  // 16 bytes, 2-byte aligned

    // Vectorized dp4a dot (matches llama.cpp vec_dot_q5_0). Reference layout:
    //   weight[j]    = (qs[j] & 0xF | bit_j(qh)<<4)     - 16   (j  = 0..15)
    //   weight[j+16] = (qs[j] >> 4  | bit_{j+16}(qh)<<4) - 16   (j  = 0..15)
    // q5 values are 0..31; weight = q5-16, so Σ(q5-16)·act = Σ q5·act - 16·Σact,
    // and Σact (act_sum) is hoisted out to the caller (shared by gate+up).
    int sumi = 0;   // Σ q5·act
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const int qsi = get_int_b2_u(qs, c);              // qs[4c..4c+3]
        // low nibbles → weights 4c..4c+3, paired with my_q8[c]
        int wl = qsi & 0x0F0F0F0F;
        const uint32_t vhl = qh >> (4 * c);
        wl |= (vhl << 4)  & 0x00000010;
        wl |= (vhl << 11) & 0x00001000;
        wl |= (vhl << 18) & 0x00100000;
        wl |= (vhl << 25) & 0x10000000;
        sumi = dp4a_u(wl, my_q8[c], sumi);
        // high nibbles → weights 16+4c..16+4c+3, paired with my_q8[4+c]
        int wh = (qsi >> 4) & 0x0F0F0F0F;
        const uint32_t vhh = qh >> (16 + 4 * c);
        wh |= (vhh << 4)  & 0x00000010;
        wh |= (vhh << 11) & 0x00001000;
        wh |= (vhh << 18) & 0x00100000;
        wh |= (vhh << 25) & 0x10000000;
        sumi = dp4a_u(wh, my_q8[4 + c], sumi);
    }
    return d_w * d_in * (float)(sumi - 16 * act_sum);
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
                sum += dot_q50(data, off, my_q8, d_in, q8_block_sum(my_q8));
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

// ─── Many-rows-per-warp GEMV for 256-weight formats (Q4_K, Q6_K) ───
//
// Replaces Path B (1 row per CUDA block) for the FFN down projection, which was
// the #1 GPU consumer (36% of decode time at only ~14% of peak DRAM bandwidth).
//
// Path B re-quantized the ENTIRE activation once per output row (896 blocks ⇒ 896×
// redundant Q8 quant + global reads) and gave each warp only ~2 weight-blocks of
// work, so the memory pipeline was never filled. This kernel uses the same design
// that makes the LM head hit ~88% bandwidth (gemv_q5_0_lmhead):
//   1. Quantize the WHOLE activation to Q8 ONCE into shared memory, with the SAME
//      per-256-block scale as q8_quantize_cooperative (so results are bit-identical
//      to Path B — the per-block scale still isolates massive-activation outliers).
//   2. Each WARP owns an output row (32 lanes cooperate, lane ⇒ 8 weights/block) and
//      streams rows grid-stride, so each warp keeps many independent weight loads in
//      flight. Only a warp reduction is needed (no cross-warp block reduction).
//
// Launch: block=(256,1,1) (8 warps). Grid is tuned by the host to balance SM
// occupancy against rows-per-warp (more rows/warp ⇒ more memory-level parallelism
// and less redundant quant; more blocks ⇒ better SM coverage). Grid-stride makes the
// kernel correct for ANY grid size. format_id: 0=Q4_K (144 B), 3=Q6_K (210 B).
// Shared bytes = ((cols+15)&~15) /*int8 s_q8*/ + num_blocks*4 /*float s_din*/.
static __device__ __forceinline__ void bigrows_256_body(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks,
    int format_id
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = blockDim.x >> 5;

    extern __shared__ unsigned char smem_br[];
    signed char * s_q8  = (signed char *)smem_br;            // [cols]
    float       * s_din = (float *)(s_q8 + ((cols + 15) & ~15)); // [num_blocks]

    // ── 1. Quantize the activation once: per-256-block scale, lane owns 8 elems. ──
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        const int base = b * 256;
        float vv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const int idx = base + lane_id * 8 + t;
            float v = (idx < cols) ? input[idx] : 0.0f;
            vv[t] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        const float d_in = amax / 127.0f;
        const float id   = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const int idx = base + lane_id * 8 + t;
            if (idx < cols) {
                int q = __float2int_rn(vv[t] * id);
                q = max(-127, min(127, q));
                s_q8[idx] = (signed char)q;
            }
        }
        if (lane_id == 0) s_din[b] = d_in;
    }
    __syncthreads();

    // ── 2. Each warp streams output rows (grid-stride); 32 lanes cooperate. ──
    const int block_bytes = (format_id == 0) ? 144 : 210;
    const int warps_total  = gridDim.x * num_warps;
    for (int row = blockIdx.x * num_warps + warp_id; row < rows; row += warps_total) {
        const int row_off = row * num_blocks * block_bytes;
        // 4 independent accumulators shorten the per-lane serial add chain from
        // num_blocks (~19) to ~5 and make the final combine pairwise — strictly
        // less f32 rounding error than a single serial sum (recovers the precision
        // of Path B's per-warp split without its 1-row-per-block throughput cost).
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < num_blocks; b++) {
            const int base = b * 256;
            int8_t my_q8[8];
            #pragma unroll
            for (int t = 0; t < 8; t++) my_q8[t] = (int8_t)s_q8[base + lane_id * 8 + t];
            const int off = row_off + b * block_bytes;
            const float c = (format_id == 0) ? dot_q4k(data, off, my_q8, s_din[b], lane_id)
                                             : dot_q6k(data, off, my_q8, s_din[b], lane_id);
            switch (b & 3) { case 0: acc0 += c; break; case 1: acc1 += c; break;
                             case 2: acc2 += c; break; default: acc3 += c; }
        }
        float sum = (acc0 + acc2) + (acc1 + acc3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, o);
        if (lane_id == 0) output[row] = sum;
    }
}

extern "C" __global__ void gemv_bigrows_256_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    int rows, int cols, int num_blocks,
    int format_id
) {
    bigrows_256_body(output, input, data, rows, cols, num_blocks, format_id);
}

// ─── MoE: expert-indirect bigrows GEMV (llama.cpp mul_mat_id pattern) ───
//
// Same math as gemv_bigrows_256_f32, but the weight base is selected from a
// DEVICE-side expert-id buffer: data + ids[k_idx] * expert_stride. Host launch
// args (ids pointer, k_idx, stride) are constant across tokens — only the
// contents of ids[] change (written on-GPU by moe_topk_softmax_f32) — so the
// decode CUDA graph stays valid while routing changes every token.
extern "C" __global__ void gemv_bigrows_256_id_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ data,
    const int * __restrict__ ids, int k_idx,
    unsigned long long expert_stride,   // bytes per expert slab
    int rows, int cols, int num_blocks,
    int format_id
) {
    const unsigned char * edata = data + (unsigned long long)ids[k_idx] * expert_stride;
    bigrows_256_body(output, input, edata, rows, cols, num_blocks, format_id);
}

// ─── Fused gate+up bigrows GEMV (256-weight formats) ───
//
// Persistent-grid fused gate+up that mirrors gemv_bigrows_256_f32 (the down/lm
// kernel design) but emits silu(gate·x) * (up·x) per row. The activation is
// quantized to Q8 ONCE per BLOCK into shared memory (per-256-block scale matches
// q8_quantize_cooperative, bit-identical to the legacy fused kernel) and then
// each warp streams output rows grid-stride. Per block, both gate and up dot
// products consume the SAME shared Q8 row — halves activation re-reads vs the
// old 1-row-per-block fused kernel, and keeps ~2× the weight loads in flight
// because gate and up dp4a pipelines run interleaved per block iteration.
// Launch identical to gemv_bigrows_256_f32 (block=256, smem=cols+pad+num_blocks*4).
// format_id: 0=Q4_K (144 B), 3=Q6_K (210 B).
extern "C" __global__ void gemv_bigrows_256_gate_up_f32(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ gate_data,
    const unsigned char * __restrict__ up_data,
    int rows, int cols, int num_blocks,
    int format_id
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = blockDim.x >> 5;

    extern __shared__ unsigned char smem_brgu[];
    signed char * s_q8  = (signed char *)smem_brgu;                 // [cols] (pad to 16)
    float       * s_din = (float *)(s_q8 + ((cols + 15) & ~15));   // [num_blocks]

    // ── 1. Quantize the activation once: per-256-block scale, lane owns 8 elems. ──
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        const int base = b * 256;
        float vv[8];
        float amax = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const int idx = base + lane_id * 8 + t;
            float v = (idx < cols) ? input[idx] : 0.0f;
            vv[t] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        const float d_in = amax / 127.0f;
        const float id   = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const int idx = base + lane_id * 8 + t;
            if (idx < cols) {
                int q = __float2int_rn(vv[t] * id);
                q = max(-127, min(127, q));
                s_q8[idx] = (signed char)q;
            }
        }
        if (lane_id == 0) s_din[b] = d_in;
    }
    __syncthreads();

    // ── 2. Each warp produces silu(gate)·up for one output row, grid-strided. ──
    const int block_bytes  = (format_id == 0) ? 144 : 210;
    const int warps_total  = gridDim.x * num_warps;
    for (int row = blockIdx.x * num_warps + warp_id; row < rows; row += warps_total) {
        const int gate_row_off = row * num_blocks * block_bytes;
        const int up_row_off   = row * num_blocks * block_bytes;
        // 4-way accumulator split (same precision recovery as bigrows_256_body).
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int b = 0; b < num_blocks; b++) {
            const int base = b * 256;
            int8_t my_q8[8];
            #pragma unroll
            for (int t = 0; t < 8; t++) my_q8[t] = (int8_t)s_q8[base + lane_id * 8 + t];
            const float d_in = s_din[b];
            const int g_off = gate_row_off + b * block_bytes;
            const int u_off = up_row_off   + b * block_bytes;
            const float gc = (format_id == 0)
                ? dot_q4k(gate_data, g_off, my_q8, d_in, lane_id)
                : dot_q6k(gate_data, g_off, my_q8, d_in, lane_id);
            const float uc = (format_id == 0)
                ? dot_q4k(up_data,   u_off, my_q8, d_in, lane_id)
                : dot_q6k(up_data,   u_off, my_q8, d_in, lane_id);
            switch (b & 3) {
                case 0: g0 += gc; u0 += uc; break;
                case 1: g1 += gc; u1 += uc; break;
                case 2: g2 += gc; u2 += uc; break;
                default: g3 += gc; u3 += uc;
            }
        }
        float gate_sum = (g0 + g2) + (g1 + g3);
        float up_sum   = (u0 + u2) + (u1 + u3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gate_sum += __shfl_down_sync(0xffffffff, gate_sum, o);
            up_sum   += __shfl_down_sync(0xffffffff, up_sum,   o);
        }
        if (lane_id == 0) output[row] = silu_u(gate_sum) * up_sum;
    }
}

// ─── MoE router: softmax over ALL expert logits + device-side top-k ───
//
// llama.cpp build_moe_ffn (two flavors, selected by `norm_w`):
//   • OLMoE flavor   (norm_w=0): probs = softmax(logits) over all experts FIRST,
//     then top-k; weights = probs[ids] kept AS-IS.
//   • Mixtral/Qwen3-MoE/Llama4 flavor (norm_w=1): same softmax → top-k, but the
//     k selected weights are RE-normalized so they sum to 1 (each weight /= Σ_k).
//
// Tie → lowest index, matching ggml_argsort_top_k's stable descending order.
// One block; n_expert ≤ smem floats. `expert_weights_scale` lets DeepSeek-style
// arches apply an extra multiplicative scale on the final selected weights.
// ─── Batched router + top-k (continuous batching) ─────────────────────────
//
// Model-agnostic: works for any MoE arch, since it only assumes the standard
// layout — gate_inp is [n_expert, cols] row-major, one token activation per
// "row" of a [n_tok * x_row_stride] buffer. No arch-specific tensor naming.

// moe_router_batch_f32 — gate_inp GEMV for n_tok tokens in ONE launch.
//   out[t*n_expert + i] = <gate_inp[i,:], x[t*x_row_stride + :]>
// One block per (token, row-group); mirrors gemv_f32's float4 loads + warp
// reduction so the router stays negligible next to the expert slabs.
extern "C" __global__ void moe_router_batch_f32(
    const float* __restrict__ gate_inp,
    const float* __restrict__ x,
    float*       __restrict__ out,
    int n_expert, int cols, int n_tok, int x_row_stride)
{
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    const int rows_per_block = 4;
    const int t   = blockIdx.y;
    const int row0 = blockIdx.x * rows_per_block;

    const float* xrow = x + (long long)t * x_row_stride;
    const int cols4 = cols / 4;
    const int remainder = cols - cols4 * 4;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);

    __shared__ float s_red[8][4];   // [warp][row]: blockDim 256 = 8 warps, 4 rows

    for (int r = 0; r < rows_per_block; r++) {
        const int row = row0 + r;
        if (row >= n_expert) return;

        float sum = 0.0f;
        const float4* w4 = reinterpret_cast<const float4*>(gate_inp + (long long)row * cols);
        for (int j = tid; j < cols4; j += blockDim.x) {
            float4 xv = x4[j];
            float4 wv = w4[j];
            sum += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
        const int base = cols4 * 4;
        for (int j = base + tid; j < cols; j += blockDim.x)
            sum += xrow[j] * gate_inp[(long long)row * cols + j];

        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
        if (lane_id == 0) s_red[warp_id][r] = sum;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int wp = 0; wp < num_warps; wp++) tot += s_red[wp][r];
            out[(long long)t * n_expert + row] = tot;
        }
        __syncthreads();
    }
}

extern "C" __global__ void moe_topk_softmax_f32(
    const float * __restrict__ logits,
    int   * __restrict__ ids,
    float * __restrict__ weights,
    int n_expert, int k, int norm_w, float expert_weights_scale
) {
    extern __shared__ float s_probs[];   // [n_expert]
    __shared__ float s_red[256];
    __shared__ int   s_red_i[256];
    const int tid = threadIdx.x;

    // 1. max logit
    float m = __int_as_float(0xff800000); // -inf (NVRTC has no INFINITY)
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, logits[i]);
    s_red[tid] = m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    const float mx = s_red[0];
    __syncthreads();

    // 2. exp + sum → normalized probs in shared
    float part = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float e = __expf(logits[i] - mx);
        s_probs[i] = e;
        part += e;
    }
    s_red[tid] = part;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) s_probs[i] *= inv_sum;
    __syncthreads();

    // 3. top-k by repeated block-wide argmax (k, n_expert both small)
    for (int sel = 0; sel < k; sel++) {
        float best = -1.0f; int best_i = 0x7fffffff;
        for (int i = tid; i < n_expert; i += blockDim.x) {
            const float p = s_probs[i];
            if (p > best || (p == best && i < best_i)) { best = p; best_i = i; }
        }
        s_red[tid] = best; s_red_i[tid] = best_i;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_red[tid + s] > s_red[tid] ||
                    (s_red[tid + s] == s_red[tid] && s_red_i[tid + s] < s_red_i[tid])) {
                    s_red[tid] = s_red[tid + s]; s_red_i[tid] = s_red_i[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids[sel]     = s_red_i[0];
            weights[sel] = s_red[0];
            // All-NaN probs leave best_i = 0x7fffffff — index-guard the
            // exclusion write so the sentinel can't corrupt shared memory.
            if (s_red_i[0] >= 0 && s_red_i[0] < n_expert) {
                s_probs[s_red_i[0]] = -1.0f;   // exclude from later rounds (probs ≥ 0)
            }
        }
        __syncthreads();
    }

    // 4. Mixtral/Qwen3-MoE flavor: renormalize the k selected weights so they
    //    sum to 1.0, then apply expert_weights_scale (DeepSeek-style).
    if (norm_w == 1) {
        if (tid == 0) {
            float s = 0.0f;
            for (int j = 0; j < k; j++) s += weights[j];
            const float inv = (s > 0.0f) ? (expert_weights_scale / s) : 0.0f;
            for (int j = 0; j < k; j++) weights[j] *= inv;
        }
    } else if (expert_weights_scale != 1.0f) {
        if (tid == 0) {
            for (int j = 0; j < k; j++) weights[j] *= expert_weights_scale;
        }
    }
}

// ─── Batched top-k: blockIdx.y selects the token ───────────────────────
// Derived verbatim from `moe_topk_softmax_f32` (only the pointer bases are offset per token),
// so batched routing is bit-identical to the single-token path.
extern "C" __global__ void moe_topk_softmax_batch_f32(
    const float * __restrict__ logits,
    int   * __restrict__ ids,
    float * __restrict__ weights,
    int n_expert, int k, int norm_w, float expert_weights_scale,
    int n_tok
) {
    extern __shared__ float s_probs[];   // [n_expert]
    __shared__ float s_red[256];
    __shared__ int   s_red_i[256];
    const int tid = threadIdx.x;
    // Continuous batching: one block per token (grid.y), each block owns a
    // private [n_expert] logit row and its own [k] id/weight pair.
    const int    t_i     = blockIdx.y;
    const float* __restrict__ logits_t = logits   + (long long)t_i * n_expert;
    int*   __restrict__ ids_t     = ids     + (long long)t_i * k;
    float* __restrict__ weights_t = weights + (long long)t_i * k;

    // 1. max logit
    float m = __int_as_float(0xff800000); // -inf (NVRTC has no INFINITY)
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, logits_t[i]);
    s_red[tid] = m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
        __syncthreads();
    }
    const float mx = s_red[0];
    __syncthreads();

    // 2. exp + sum → normalized probs in shared
    float part = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float e = __expf(logits_t[i] - mx);
        s_probs[i] = e;
        part += e;
    }
    s_red[tid] = part;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_red[0];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) s_probs[i] *= inv_sum;
    __syncthreads();

    // 3. top-k by repeated block-wide argmax (k, n_expert both small)
    for (int sel = 0; sel < k; sel++) {
        float best = -1.0f; int best_i = 0x7fffffff;
        for (int i = tid; i < n_expert; i += blockDim.x) {
            const float p = s_probs[i];
            if (p > best || (p == best && i < best_i)) { best = p; best_i = i; }
        }
        s_red[tid] = best; s_red_i[tid] = best_i;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_red[tid + s] > s_red[tid] ||
                    (s_red[tid + s] == s_red[tid] && s_red_i[tid + s] < s_red_i[tid])) {
                    s_red[tid] = s_red[tid + s]; s_red_i[tid] = s_red_i[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids_t[sel]     = s_red_i[0];
            weights_t[sel] = s_red[0];
            // All-NaN probs leave best_i = 0x7fffffff — index-guard the
            // exclusion write so the sentinel can't corrupt shared memory.
            if (s_red_i[0] >= 0 && s_red_i[0] < n_expert) {
                s_probs[s_red_i[0]] = -1.0f;   // exclude from later rounds (probs ≥ 0)
            }
        }
        __syncthreads();
    }

    // 4. Mixtral/Qwen3-MoE flavor: renormalize the k selected weights so they
    //    sum to 1.0, then apply expert_weights_scale (DeepSeek-style).
    if (norm_w == 1) {
        if (tid == 0) {
            float s = 0.0f;
            for (int j = 0; j < k; j++) s += weights_t[j];
            const float inv = (s > 0.0f) ? (expert_weights_scale / s) : 0.0f;
            for (int j = 0; j < k; j++) weights_t[j] *= inv;
        }
    } else if (expert_weights_scale != 1.0f) {
        if (tid == 0) {
            for (int j = 0; j < k; j++) weights_t[j] *= expert_weights_scale;
        }
    }
}

// ─── MoE router: SIGMOID gate variant (glm4-moe / cohere2moe / afmoe / DeepSeek-family) ───
//
// Ported from llama.cpp topk-moe.cu semantics (LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID).
// Fresh 2026-07-07 scan of llama.cpp confirms these arches default gating_func to
// SIGMOID when the GGUF metadata field is unset:
//   - glm4-moe.cpp:  hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
//   - cohere2moe.cpp: same default
//   - afmoe.cpp: same default
// Additionally READ from GGUF (may be sigmoid): dots1, bailingmoe2, minimax-m2,
// grovemoe, exaone-moe, smallthinker.
//
// Math difference from `moe_topk_softmax_f32`:
//   • probs[i] = sigmoid(logits[i])  — no max reduction, no sum reduction, no
//     shared normalization across experts. Each expert scores independently.
//   • Top-k selection is identical.
//   • Weight normalization (norm_w=1) still divides by top-k sum.
// Same block/grid layout as the softmax version so the launcher stays identical
// modulo the module/function name.
extern "C" __global__ void moe_topk_sigmoid_f32(
    const float * __restrict__ logits,
    int   * __restrict__ ids,
    float * __restrict__ weights,
    int n_expert, int k, int norm_w, float expert_weights_scale
) {
    extern __shared__ float s_probs[];   // [n_expert]
    __shared__ float s_red[256];
    __shared__ int   s_red_i[256];
    const int tid = threadIdx.x;

    // 1. sigmoid over ALL experts (independent — no cross-expert reduction).
    for (int i = tid; i < n_expert; i += blockDim.x) {
        s_probs[i] = 1.0f / (1.0f + __expf(-logits[i]));
    }
    __syncthreads();

    // 2. top-k by repeated block-wide argmax (identical to the softmax version).
    for (int sel = 0; sel < k; sel++) {
        float best = -1.0f; int best_i = 0x7fffffff;
        for (int i = tid; i < n_expert; i += blockDim.x) {
            const float p = s_probs[i];
            if (p > best || (p == best && i < best_i)) { best = p; best_i = i; }
        }
        s_red[tid] = best; s_red_i[tid] = best_i;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_red[tid + s] > s_red[tid] ||
                    (s_red[tid + s] == s_red[tid] && s_red_i[tid + s] < s_red_i[tid])) {
                    s_red[tid] = s_red[tid + s]; s_red_i[tid] = s_red_i[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids[sel]     = s_red_i[0];
            weights[sel] = s_red[0];
            if (s_red_i[0] >= 0 && s_red_i[0] < n_expert) {
                s_probs[s_red_i[0]] = -1.0f;
            }
        }
        __syncthreads();
    }

    // 3. Normalize + scale.
    //   norm_w==1: renormalize the k selected sigmoid probs to sum to 1, then
    //     multiply by expert_weights_scale (GLM-4.5/DeepSeek convention).
    //   norm_w==0: raw sigmoid probs, optionally scaled.
    if (norm_w == 1) {
        if (tid == 0) {
            float s = 0.0f;
            for (int j = 0; j < k; j++) s += weights[j];
            const float inv = (s > 0.0f) ? (expert_weights_scale / s) : 0.0f;
            for (int j = 0; j < k; j++) weights[j] *= inv;
        }
    } else if (expert_weights_scale != 1.0f) {
        if (tid == 0) {
            for (int j = 0; j < k; j++) weights[j] *= expert_weights_scale;
        }
    }
}

// ─── Batched top-k: blockIdx.y selects the token ───────────────────────
// Derived verbatim from `moe_topk_sigmoid_f32` (only the pointer bases are offset per token),
// so batched routing is bit-identical to the single-token path.
extern "C" __global__ void moe_topk_sigmoid_batch_f32(
    const float * __restrict__ logits,
    int   * __restrict__ ids,
    float * __restrict__ weights,
    int n_expert, int k, int norm_w, float expert_weights_scale,
    int n_tok
) {
    extern __shared__ float s_probs[];   // [n_expert]
    __shared__ float s_red[256];
    __shared__ int   s_red_i[256];
    const int tid = threadIdx.x;
    // Continuous batching: one block per token (grid.y), each block owns a
    // private [n_expert] logit row and its own [k] id/weight pair.
    const int    t_i     = blockIdx.y;
    const float* __restrict__ logits_t = logits   + (long long)t_i * n_expert;
    int*   __restrict__ ids_t     = ids     + (long long)t_i * k;
    float* __restrict__ weights_t = weights + (long long)t_i * k;

    // 1. sigmoid over ALL experts (independent — no cross-expert reduction).
    for (int i = tid; i < n_expert; i += blockDim.x) {
        s_probs[i] = 1.0f / (1.0f + __expf(-logits_t[i]));
    }
    __syncthreads();

    // 2. top-k by repeated block-wide argmax (identical to the softmax version).
    for (int sel = 0; sel < k; sel++) {
        float best = -1.0f; int best_i = 0x7fffffff;
        for (int i = tid; i < n_expert; i += blockDim.x) {
            const float p = s_probs[i];
            if (p > best || (p == best && i < best_i)) { best = p; best_i = i; }
        }
        s_red[tid] = best; s_red_i[tid] = best_i;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_red[tid + s] > s_red[tid] ||
                    (s_red[tid + s] == s_red[tid] && s_red_i[tid + s] < s_red_i[tid])) {
                    s_red[tid] = s_red[tid + s]; s_red_i[tid] = s_red_i[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids_t[sel]     = s_red_i[0];
            weights_t[sel] = s_red[0];
            if (s_red_i[0] >= 0 && s_red_i[0] < n_expert) {
                s_probs[s_red_i[0]] = -1.0f;
            }
        }
        __syncthreads();
    }

    // 3. Normalize + scale.
    //   norm_w==1: renormalize the k selected sigmoid probs to sum to 1, then
    //     multiply by expert_weights_scale (GLM-4.5/DeepSeek convention).
    //   norm_w==0: raw sigmoid probs, optionally scaled.
    if (norm_w == 1) {
        if (tid == 0) {
            float s = 0.0f;
            for (int j = 0; j < k; j++) s += weights_t[j];
            const float inv = (s > 0.0f) ? (expert_weights_scale / s) : 0.0f;
            for (int j = 0; j < k; j++) weights_t[j] *= inv;
        }
    } else if (expert_weights_scale != 1.0f) {
        if (tid == 0) {
            for (int j = 0; j < k; j++) weights_t[j] *= expert_weights_scale;
        }
    }
}

// MoE combine: out[i] = (k_idx==0 ? 0 : out[i]) + weights[k_idx] * in[i].
// k_idx==0 doubles as the zero-init so no separate memset is needed in the graph.
extern "C" __global__ void moe_scale_accum_f32(
    float * __restrict__ out,
    const float * __restrict__ in,
    const float * __restrict__ weights,
    int k_idx, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float prev = (k_idx == 0) ? 0.0f : out[i];
        const float add  = weights[k_idx] * in[i];
        // Never propagate a non-finite expert contribution (garbage-dequant
        // NaN/Inf): drop it so one poisoned expert can't NaN the residual
        // stream and take down the next layer's router.
        out[i] = prev + (isfinite(add) ? add : 0.0f);
    }
}

// GPU-side expert-slot resolution for CUDA-graph decode (INX_GPUEXPERT graph
// mode). The host owns a per-layer (expert id -> VRAM slot) table uploaded
// between replays; inside the graph this kernel alone turns the top-k ids into
// the GEMV slot list — no sync, no D2H, no host loop, so the forward body
// stays capturable.
//
// Not-resident experts get a FALLBACK slot (any in-bounds slot — the GEMV
// output for them is garbage but memory-safe) and their expert id is written
// to miss_out for the post-replay host fix-up: the host promotes, refreshes
// the table, and replays the token. miss_out is fully overwritten every
// replay (hit = -1, miss = expert id), so flags never go stale across replays.
extern "C" __global__ void moe_resolve_slots(
    const int * __restrict__ ids,       // top-k expert ids, length n_used
    const int * __restrict__ table,     // base of [n_layers * n_expert] slots
    int table_off,                      // layer * n_expert
    int * __restrict__ slot_out,        // [n_used] slots for the GEMV kernels
    int * __restrict__ miss_out,        // base of [n_layers * n_used] flags
    int miss_off,                       // layer * n_used
    int n_used, int n_expert, int fallback, int n_slots
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_used) return;
    const int e = ids[k];
    int s = -1;
    if (e >= 0 && e < n_expert) s = table[table_off + e];
    if (s >= n_slots || s < -1) s = -1;   // garbage table entry → miss, never OOB
    slot_out[k] = (s >= 0) ? s : fallback;
    miss_out[miss_off + k] = (s >= 0) ? -1 : e;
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
    // Each warp owns one output row; the warp's lanes stream the row's Q5_0
    // blocks directly from global (default caching) and dp4a-dot them. NO shared
    // staging: at this arithmetic intensity (~2 ops/byte) staging weights to
    // shared displaces L1 and adds sync overhead — measured +28% slower, and
    // confirmed by llama.cpp/AWQ practice (direct global loads + dp4a win).
    if (format_id == 1) {
        int row = blockIdx.x * 8 + warp_id;
        if (row >= rows) return;

        // Input to shared memory (reused by both gate and up dots).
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

            // Q8 quantize ONCE from shared memory, reused for gate and up.
            int my_q8[8];
            float d_in;
            q8_quantize_independent(s_input_fgu, base, cols, my_q8, d_in);
            const int as = q8_block_sum(my_q8);   // Σact once, shared by gate+up

            const int off = row_off + b * 22;
            gate_sum += dot_q50(gate_data, off, my_q8, d_in, as);
            up_sum   += dot_q50(up_data,   off, my_q8, d_in, as);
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

// ─── Q5_0 high-throughput GEMV for the LM head ───
// Same many-rows-per-block latency-hiding design as the F16 gemv_f16_v3 (each
// warp streams ROWS_PER_WARP rows so 100s of independent weight loads are in
// flight), but reads Q5_0 weights (2.9× less DRAM than F16) and dp4a-dots them.
// The activation is quantized to Q8 ONCE per block and cached in shared
// (packed int32 my_q8 + scale + Σact), so the hundreds of rows each block
// processes reuse it instead of re-quantizing/re-packing per row.
// Launch: grid=ceil(rows / (nwarps*ROWS_PER_WARP)), block=256 (8 warps).
// Shared bytes = cols*4 + num_blocks*72.
extern "C" __global__ void gemv_q5_0_lmhead(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ weight,   // rows × (num_blocks*22), Q5_0
    int rows, int cols, int num_blocks
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;
    const int ROWS_PER_WARP = 100;

    // Shared layout (4-byte arrays first, byte scratch last to keep alignment):
    //   s_input[cols] | s_q8[num_blocks*8] | s_din[num_blocks] | s_as[num_blocks] | s_q8b[num_blocks*32]
    extern __shared__ unsigned char smem_lh[];
    float * s_input = (float *)smem_lh;
    int   * s_q8    = (int *)(s_input + cols);
    float * s_din   = (float *)(s_q8 + num_blocks * 8);
    int   * s_as    = (int *)(s_din + num_blocks);
    signed char * s_q8b = (signed char *)(s_as + num_blocks);

    for (int i = tid; i < cols; i += blockDim.x) s_input[i] = input[i];
    __syncthreads();

    // Quantize each 32-wide block ONCE (one warp per block, lane == element).
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        const int base = b * 32;
        float v  = (base + lane_id < cols) ? s_input[base + lane_id] : 0.0f;
        float av = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { float t = __shfl_xor_sync(0xffffffff, av, o); av = fmaxf(av, t); }
        float d_in = av / 127.0f;
        float id   = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * id)));
        int as = q;                                  // Σact over the 32 lanes
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) as += __shfl_xor_sync(0xffffffff, as, o);
        s_q8b[base + lane_id] = (signed char)q;
        if (lane_id == 0) { s_din[b] = d_in; s_as[b] = as; }
    }
    __syncthreads();

    // Repack the int8 block values into packed int32 my_q8 (4 lanes per int) ONCE.
    for (int k = tid; k < num_blocks * 8; k += blockDim.x) {
        const int p = k * 4;
        int q0 = (int)s_q8b[p + 0], q1 = (int)s_q8b[p + 1];
        int q2 = (int)s_q8b[p + 2], q3 = (int)s_q8b[p + 3];
        s_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    }
    __syncthreads();

    // Each warp streams ROWS_PER_WARP rows; 32 lanes cooperate per row (lane==block).
    //
    // Rows are retired FOUR at a time. Two reasons, both about keeping loads in
    // flight rather than about arithmetic:
    //   - The old `if (row >= rows) break;` gave the r-loop an unknown trip
    //     count, so nvcc could neither unroll it nor software-pipeline row r+1's
    //     loads under row r's reduction. The bound is now hoisted into r_end.
    //   - One row is only 22*num_blocks bytes per warp (616 B at cols=896), and
    //     each row ends in a 5-step dependent shfl chain. Four independent
    //     accumulators quadruple the bytes in flight per warp and let the four
    //     reduction chains interleave.
    // Per-row accumulation order is UNCHANGED, so results stay bit-identical.
    const int base_row = blockIdx.x * (num_warps * ROWS_PER_WARP) + warp_id * ROWS_PER_WARP;
    int r_end = rows - base_row;
    if (r_end <= 0) return;
    if (r_end > ROWS_PER_WARP) r_end = ROWS_PER_WARP;

    const int row_bytes = num_blocks * 22;
    int r = 0;
    for (; r + 4 <= r_end; r += 4) {
        const int row  = base_row + r;
        const int off0 = row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int b = lane_id; b < num_blocks; b += 32) {
            const int   bo  = off0 + b * 22;
            const int * q8  = &s_q8[b * 8];
            const float din = s_din[b];
            const int   as  = s_as[b];
            s0 += dot_q50(weight, bo,                  q8, din, as);
            s1 += dot_q50(weight, bo + row_bytes,      q8, din, as);
            s2 += dot_q50(weight, bo + 2 * row_bytes,  q8, din, as);
            s3 += dot_q50(weight, bo + 3 * row_bytes,  q8, din, as);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(0xffffffff, s0, offset);
            s1 += __shfl_down_sync(0xffffffff, s1, offset);
            s2 += __shfl_down_sync(0xffffffff, s2, offset);
            s3 += __shfl_down_sync(0xffffffff, s3, offset);
        }
        if (lane_id == 0) {
            output[row]     = s0;
            output[row + 1] = s1;
            output[row + 2] = s2;
            output[row + 3] = s3;
        }
    }
    for (; r < r_end; r++) {
        const int row = base_row + r;
        const int row_off = row * row_bytes;
        float sum = 0.0f;
        for (int b = lane_id; b < num_blocks; b += 32) {
            sum += dot_q50(weight, row_off + b * 22, &s_q8[b * 8], s_din[b], s_as[b]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) output[row] = sum;
    }
}

// ─── Router top-k in ONE warp (no block barriers) ──────────────────────
// Same contract as moe_topk_softmax_f32 / moe_topk_sigmoid_f32: weights are
// the gate probabilities of the selected experts, ties go to the lower index,
// then optional renormalisation and scale. Those kernels spend ~80
// __syncthreads per call on block-wide tree reductions (2 + k of them); here
// lane L owns experts L, L+32, ... (n_expert <= 512) and every reduction is a
// 5-step shuffle. Launch: grid 1, block 32, no shared memory.
extern "C" __global__ void moe_topk_warp_f32(
    const float * __restrict__ logits,
    int   * __restrict__ ids,
    float * __restrict__ weights,
    int n_expert, int k, int norm_w, float expert_weights_scale, int sigmoid_gate
) {
    const int lane = threadIdx.x;
    float p[16];
    const int per = (n_expert + 31) / 32;

    if (sigmoid_gate) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = lane + 32 * j;
            p[j] = (j < per && i < n_expert) ? 1.0f / (1.0f + __expf(-logits[i])) : -1.0f;
        }
    } else {
        float m = __int_as_float(0xff800000);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = lane + 32 * j;
            if (j < per && i < n_expert) m = fmaxf(m, logits[i]);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = lane + 32 * j;
            float e = (j < per && i < n_expert) ? __expf(logits[i] - m) : 0.0f;
            p[j] = e; s += e;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        const float inv = 1.0f / s;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = lane + 32 * j;
            p[j] = (j < per && i < n_expert) ? p[j] * inv : -1.0f;
        }
    }

    float wsum = 0.0f;
    for (int sel = 0; sel < k; sel++) {
        float best = -2.0f; int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = lane + 32 * j;
            if (p[j] > best || (p[j] == best && i < bi)) { best = p[j]; bi = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffff, best, o);
            int   oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (lane == 0) { ids[sel] = bi; weights[sel] = best; }
        wsum += best;
        if (bi >= 0 && bi < n_expert && (bi & 31) == lane) {
            #pragma unroll
            for (int j = 0; j < 16; j++) if (j == (bi >> 5)) p[j] = -1.0f;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float mul = expert_weights_scale;
        if (norm_w == 1) mul = (wsum > 0.0f) ? (expert_weights_scale / wsum) : 0.0f;
        if (norm_w == 1 || expert_weights_scale != 1.0f)
            for (int j = 0; j < k; j++) weights[j] *= mul;
    }
}
