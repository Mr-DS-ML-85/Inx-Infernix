// gemv_f32 + argmax_f32 — always needed regardless of model quant format.

typedef signed char int8_t;
typedef unsigned char uint8_t;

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

// ─── F32 GEMV — 1 block/row, float4 vectorized loads ───
// Uses __ldg for weight reads (texture cache) and float4 for input (4x fewer loads).
// For 151936-row LM head: grid = 151936, each block does 896/4 = 224 float4 loads.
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

    // float4 vectorized loads — 4x fewer load instructions
    int cols4 = cols / 4;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* in4 = reinterpret_cast<const float4*>(input);
    for (int j = tid; j < cols4; j += blockDim.x) {
        float4 ww = __ldg(w4 + j);
        float4 ii = in4[j];
        sum += ww.x * ii.x + ww.y * ii.y + ww.z * ii.z + ww.w * ii.w;
    }
    // Remainder
    int base = cols4 * 4;
    for (int j = tid; j < cols - base; j += blockDim.x)
        sum += __ldg(w + base + j) * input[base + j];

    // Warp + block reduction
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

// ─── GPU Argmax — TWO-PASS multi-block reduction (proven ~90% VRAM BW) ───
// Pass 1: each of gridDim.x blocks grid-strides its chunk, reduces to one
//         {val,idx} pair via warp+block shuffle, writes part_val/part_idx[blockIdx].
// Pass 2: a single block reduces the nparts partials → out_idx[0].
// This uses ALL SMs (vs the single-block argmax_f32 which used 1/24 SMs).
extern "C" __global__ void argmax_partial(
    const float * __restrict__ logits,
    float * __restrict__ part_val,
    int   * __restrict__ part_idx,
    int vocab_size
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float best_val = -1e30f;
    int best_idx = 0;
    // Grid-stride scan in increasing index order → ties keep lowest index per thread.
    for (int i = gid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > best_val) { best_val = v; best_idx = i; }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        int   oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val) { best_val = ov; best_idx = oi; }
    }

    __shared__ float sval[32];
    __shared__ int   sidx[32];
    if (lane_id == 0) { sval[warp_id] = best_val; sidx[warp_id] = best_idx; }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps) ? sval[lane_id] : -1e30f;
        int   i = (lane_id < num_warps) ? sidx[lane_id] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int   oi = __shfl_down_sync(0xffffffff, i, offset);
            if (ov > v) { v = ov; i = oi; }
        }
        if (lane_id == 0) { part_val[blockIdx.x] = v; part_idx[blockIdx.x] = i; }
    }
}

// Pass 2: single block reduces nparts partials.
extern "C" __global__ void argmax_final(
    const float * __restrict__ part_val,
    const int   * __restrict__ part_idx,
    int * __restrict__ out_idx,
    int nparts
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;

    float best_val = -1e30f;
    int best_idx = 0;
    for (int i = tid; i < nparts; i += blockDim.x) {
        float v = part_val[i];
        if (v > best_val) { best_val = v; best_idx = part_idx[i]; }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        int   oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val) { best_val = ov; best_idx = oi; }
    }

    __shared__ float sval[32];
    __shared__ int   sidx[32];
    if (lane_id == 0) { sval[warp_id] = best_val; sidx[warp_id] = best_idx; }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps) ? sval[lane_id] : -1e30f;
        int   i = (lane_id < num_warps) ? sidx[lane_id] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int   oi = __shfl_down_sync(0xffffffff, i, offset);
            if (ov > v) { v = ov; i = oi; }
        }
        if (lane_id == 0) out_idx[0] = i;
    }
}

// ─── GPU Argmax — single-block parallel reduction (fallback) ───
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
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }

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
