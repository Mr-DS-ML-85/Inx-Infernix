// warp16_smem GEMV — adapted from cuda_hgemv for f32 weights.
// Key: input loaded to shared memory ONCE per block, 64 output rows per block.
// 4 warps/block, 128 threads. Each group of 2 threads handles one output row.
// Grid: ceil(rows / 64) → 2374 blocks for 151936 rows (vs 151936 for 1-row-per-block).

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 4
#define THREADS_PER_BLOCK 128
#define ROWS_PER_WARP 16
#define ROWS_PER_BLOCK 64
#define THREADS_PER_GROUP 2

extern "C" __global__ void gemv_f32_warp16(
    float * __restrict__ output,
    const float * __restrict__ input,
    const float * __restrict__ weight,
    int rows, int cols
) {
    extern __shared__ float input_smem[];

    // Load input to shared memory
    int iters = (cols + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    for (int i = 0; i < iters; ++i) {
        int idx = i * THREADS_PER_BLOCK + threadIdx.x;
        if (idx < cols) {
            input_smem[idx] = input[idx];
        }
    }
    __syncthreads();

    // Each group of 2 threads handles one output row
    int group_id = threadIdx.x / THREADS_PER_GROUP;
    int group_row = blockIdx.x * ROWS_PER_BLOCK + group_id;
    if (group_row >= rows) return;

    int group_lane_id = threadIdx.x % THREADS_PER_GROUP;
    int cols_iters = (cols + THREADS_PER_GROUP - 1) / THREADS_PER_GROUP;

    float sum = 0.0f;
    const float *w_row = weight + (size_t)group_row * cols;

    for (int i = 0; i < cols_iters; ++i) {
        int idx = i * THREADS_PER_GROUP + group_lane_id;
        if (idx < cols) {
            sum += input_smem[idx] * w_row[idx];
        }
    }

    // Warp-level reduction (only need THREADS_PER_GROUP=2 reduction)
    sum += __shfl_xor_sync(0xffffffff, sum, 1);

    if (group_lane_id == 0) {
        output[group_row] = sum;
    }
}
