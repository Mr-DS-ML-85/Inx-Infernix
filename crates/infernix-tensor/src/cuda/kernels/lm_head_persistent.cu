// gemv_f16_v3 — LM head optimized: 800 rows/block (100 per warp), input in smem.
// For 151936×896: ~190 blocks, each warp does 100×14=1400 loads → hides 300-cycle latency.

__device__ __forceinline__ float2 half2_to_float2_v3(unsigned int h2) {
    float2 result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result.x) : "h"((unsigned short)(h2 & 0xFFFF)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(result.y) : "h"((unsigned short)(h2 >> 16)));
    return result;
}

__device__ __forceinline__ float half_to_float_v3(unsigned short h) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
    return result;
}

// LM head: 151936 rows × 896 cols f16
// 800 rows per block, 100 rows per warp, 256 threads (8 warps)
// Each warp processes 100 rows sequentially → 100 × 14 = 1400 loads in flight
// This hides the 300-cycle __ldg latency.
extern "C" __global__ void gemv_f16_v3(
    float* __restrict__ output,
    const float* __restrict__ input,
    const unsigned short* __restrict__ weight,
    int rows,
    int cols
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;  // 0..7
    const int lane_id = tid % 32;

    // Load input to shared memory ONCE per block
    extern __shared__ float s_input[];
    for (int i = tid; i < cols; i += blockDim.x) {
        s_input[i] = input[i];
    }
    __syncthreads();

    // 800 rows per block: 100 per warp
    const int ROWS_PER_WARP = 100;
    const int base_row = blockIdx.x * 800 + warp_id * ROWS_PER_WARP;

    const int cols4 = cols / 4;
    const int rem_start = cols4 * 4;

    // Process 100 rows per warp
    for (int r = 0; r < ROWS_PER_WARP; r++) {
        int row = base_row + r;
        if (row >= rows) return;

        float sum = 0.0f;
        const unsigned int* w = reinterpret_cast<const unsigned int*>(weight + (size_t)row * cols);

        for (int j = lane_id; j < cols4; j += 32) {
            unsigned int w01 = __ldg(w + j * 2);
            unsigned int w23 = __ldg(w + j * 2 + 1);

            float2 f01 = half2_to_float2_v3(w01);
            float2 f23 = half2_to_float2_v3(w23);

            int base = j * 4;
            sum += f01.x * s_input[base]
                 + f01.y * s_input[base + 1]
                 + f23.x * s_input[base + 2]
                 + f23.y * s_input[base + 3];
        }

        // Remainder
        const unsigned short* w_raw = weight + (size_t)row * cols;
        for (int j = rem_start + lane_id; j < cols; j += 32) {
            sum += half_to_float_v3(__ldg(w_raw + j)) * s_input[j];
        }

        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);

        if (lane_id == 0) output[row] = sum;
    }
}
