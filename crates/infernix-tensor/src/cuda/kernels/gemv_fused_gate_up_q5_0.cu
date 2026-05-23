// gemv_fused_gate_up_q5_0 — Fused gate+up GEMV with inline SiLU*mul for Q5_0 format.
//
// Current path: gate GEMV + up GEMV + silu_mul = 3 launches
// Fused path:   single kernel = 1 launch
//
// Key optimization: Q8 input quantization is done ONCE and shared across
// both gate and up dp4a computations. This eliminates the redundant input
// load + amax + quantize pass (Phase 1), which is ~40% of GEMV cost.
//
// Grid: (rows, 1, 1), Block: (256, 1, 1) — 1 block per output neuron
// Output: SiLU(input · gate_weights[row]) * (input · up_weights[row])

typedef signed char int8_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float f16_to_f32_fgu(unsigned short h) {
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

__device__ __forceinline__ int get_int_b1_fgu(const unsigned char * x, int i32) {
    int x32  = x[4*i32 + 0];
    x32     |= x[4*i32 + 1] << 8;
    x32     |= x[4*i32 + 2] << 16;
    x32     |= x[4*i32 + 3] << 24;
    return x32;
}

__device__ __forceinline__ int dp4a_fgu(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0]; c += a8[1] * b8[1]; c += a8[2] * b8[2]; c += a8[3] * b8[3];
    return c;
#endif
}

// SiLU activation: x * sigmoid(x) = x / (1 + exp(-x))
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

// Compute dp4a dot product of Q8 input against Q5_0 weights for one block.
// Returns d_in * d_w * sumi (the accumulated partial for this block).
// Uses pre-computed my_q8 (Q8-quantized input) and d_in (input scale).
__device__ __forceinline__ float q50_block_dot(
    const unsigned char * data, int off,
    const int * my_q8, float d_in
) {
    float d_w = f16_to_f32_fgu(*(const unsigned short *)(data + off));
    uint32_t qh_val = ((uint32_t)data[off+2]) | ((uint32_t)data[off+3] << 8)
                    | ((uint32_t)data[off+4] << 16) | ((uint32_t)data[off+5] << 24);

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        int packed = get_int_b1_fgu(data + off + 6, l);

        int vi0 = (packed & 0x0F0F0F0F);
        vi0 |= ((qh_val >> (l * 8 + 0)) << 4) & 0x00000010;
        vi0 |= ((qh_val >> (l * 8 + 1)) << 11) & 0x00001000;
        vi0 |= ((qh_val >> (l * 8 + 2)) << 18) & 0x00100000;
        vi0 |= ((qh_val >> (l * 8 + 3)) << 25) & 0x10000000;
        vi0 -= 0x10101010;
        sumi = dp4a_fgu(vi0, my_q8[l * 2], sumi);

        int vi1 = (packed >> 4) & 0x0F0F0F0F;
        vi1 |= ((qh_val >> (l * 8 + 16 + 0)) << 4) & 0x00000010;
        vi1 |= ((qh_val >> (l * 8 + 16 + 1)) << 11) & 0x00001000;
        vi1 |= ((qh_val >> (l * 8 + 16 + 2)) << 18) & 0x00100000;
        vi1 |= ((qh_val >> (l * 8 + 16 + 3)) << 25) & 0x10000000;
        vi1 -= 0x10101010;
        sumi = dp4a_fgu(vi1, my_q8[l * 2 + 1], sumi);
    }
    return d_in * d_w * (float)sumi;
}

extern "C" __global__ void gemv_fused_gate_up_q5_0(
    float * __restrict__ output,
    const float * __restrict__ input,
    const unsigned char * __restrict__ gate_data,
    const unsigned char * __restrict__ up_data,
    int rows, int cols, int num_blocks
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    const int gate_row_off = row * num_blocks * 22;
    const int up_row_off = row * num_blocks * 22;

    for (int b = warp_id; b < num_blocks; b += num_warps) {
        int base = b * 32;

        // Phase 1: Load input + Q8 quantize ONCE (shared by gate and up)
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

        // Phase 2a: dp4a against gate weights (reuse my_q8)
        int gate_off = gate_row_off + b * 22;
        gate_sum += q50_block_dot(gate_data, gate_off, my_q8, d_in);

        // Phase 2b: dp4a against up weights (reuse my_q8 again!)
        int up_off = up_row_off + b * 22;
        up_sum += q50_block_dot(up_data, up_off, my_q8, d_in);
    }

    // Warp reduction for both sums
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
            // Fused SiLU*mul: SiLU(gate) * up
            output[row] = silu(gate_sum) * up_sum;
        }
    }
}
