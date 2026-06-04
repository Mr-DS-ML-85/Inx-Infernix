// gemv_fused_qkv_q5_0 — Fused Q+K+V projection in a single kernel launch.
//
// Design (matches the proven unified Path A, fixes the previous 32x-redundant bug):
//   - 8 output rows per block, 1 warp (32 lanes) per row.
//   - The input activation is pre-quantized to Q8 ONCE into shared memory and
//     shared by all 8 warps (no per-warp / per-lane re-quantization).
//   - The 28 weight-blocks of a row are DISTRIBUTED across the 32 lanes
//     (lane l handles blocks l, l+32, ...), then warp-reduced.
//
// Previous bug: every lane in a warp loaded the same 32 inputs and computed an
// identical dot product, and the warp-reduction then SUMMED 32 identical values
// → output was 32x too large AND 32x redundant compute. Fixed here.
//
// Grid:  ((q_rows + 2*kv_rows + 7) / 8, 1, 1)
// Block: (256, 1, 1) = 8 warps
// Smem:  cols*4 (f32 input) + align4(cols) (int8 q8) + num_blocks*4 (f32 scales)
//
// Q/K/V must all be Q5_0 with the SAME cols (so q_blocks == kv_blocks == cols/32).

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

extern "C" __global__ void gemv_fused_qkv_q5_0(
    float * __restrict__ q_out,
    float * __restrict__ k_out,
    float * __restrict__ v_out,
    const float * __restrict__ input,
    const unsigned char * __restrict__ q_data,
    const unsigned char * __restrict__ k_data,
    const unsigned char * __restrict__ v_data,
    int q_rows, int kv_rows, int cols, int q_blocks, int kv_blocks
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;            // 8
    const int total_rows = q_rows + 2 * kv_rows;
    const int num_blocks = cols / 32;                 // q_blocks == kv_blocks

    // Shared memory: f32 input | int8 pre-quantized | f32 per-block scale
    extern __shared__ float s_input[];
    int8_t * s_q8 = (int8_t *)(s_input + cols);
    float  * s_din = (float *)(s_q8 + ((cols + 3) & ~3));

    // 1) Load activation into shared memory once.
    for (int i = tid; i < cols; i += blockDim.x)
        s_input[i] = input[i];
    __syncthreads();

    // 2) Pre-quantize to Q8 once (all warps cooperate, stride by num_warps).
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int idx = b * 32 + lane_id;
        float v = (idx < cols) ? s_input[idx] : 0.0f;
        float av = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, av, off);
            if (o > av) av = o;
        }
        float amax = __shfl_sync(0xffffffff, av, 0);
        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        if (lane_id == 0) s_din[b] = d_in;
        if (idx < cols) {
            int q = __float2int_rn(v * id);
            q = max(-127, min(127, q));
            s_q8[idx] = (int8_t)q;
        }
    }
    __syncthreads();

    // 3) One warp per output row.
    int row = blockIdx.x * 8 + warp_id;
    if (row >= total_rows) return;

    const unsigned char * wdata;
    int local_row;
    float * out;
    if (row < q_rows)                 { wdata = q_data; local_row = row;                  out = q_out; }
    else if (row < q_rows + kv_rows)  { wdata = k_data; local_row = row - q_rows;          out = k_out; }
    else                              { wdata = v_data; local_row = row - q_rows - kv_rows; out = v_out; }

    const int row_off = local_row * num_blocks * 22;
    float sum = 0.0f;

    // Distribute weight-blocks across the 32 lanes.
    for (int b = lane_id; b < num_blocks; b += 32) {
        int off = row_off + b * 22;
        int base = b * 32;
        float d_in = s_din[b];

        // Pack pre-quantized Q8 (4 bytes per dp4a lane group).
        int my_q8[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int q0 = (int)(signed char)s_q8[base + k*4 + 0];
            int q1 = (int)(signed char)s_q8[base + k*4 + 1];
            int q2 = (int)(signed char)s_q8[base + k*4 + 2];
            int q3 = (int)(signed char)s_q8[base + k*4 + 3];
            my_q8[k] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        }

        // Q5_0 weight dequant + dp4a.
        float d_w = f16_to_f32_fqkv(*(const unsigned short *)(wdata + off));
        uint32_t qh_val = ((uint32_t)wdata[off+2]) | ((uint32_t)wdata[off+3] << 8)
                        | ((uint32_t)wdata[off+4] << 16) | ((uint32_t)wdata[off+5] << 24);

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            int packed = (int)(unsigned int)(unsigned char)wdata[off + 6 + l*4]
                       | ((int)(unsigned int)(unsigned char)wdata[off + 6 + l*4 + 1] << 8)
                       | ((int)(unsigned int)(unsigned char)wdata[off + 6 + l*4 + 2] << 16)
                       | ((int)(unsigned int)(unsigned char)wdata[off + 6 + l*4 + 3] << 24);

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

    // Warp reduction → lane 0 writes.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane_id == 0) out[local_row] = sum;
}
