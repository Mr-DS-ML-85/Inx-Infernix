// Multi-row F32 GEMV — 8 rows/block, input in shared memory.
// Grid: (ceil(rows/8), 1, 1), Block: (256, 1, 1)
// Input loaded to smem ONCE per block, reused for 8 rows.
// 8 warps × 1 row/warp = 8 rows/block.

extern "C" __global__ void gemv_f32_multirow(
    float * __restrict__ output,
    const float * __restrict__ input,
    const float * __restrict__ weight,
    int rows, int cols, int rows_per_block
) {
    extern __shared__ float smem_input[];

    // Load input into shared memory ONCE per block
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        smem_input[i] = input[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    int row_start = blockIdx.x * rows_per_block;

    for (int r = warp_id; r < rows_per_block; r += 8) {
        int row = row_start + r;
        if (row >= rows) return;

        float sum = 0.0f;
        const float *w_row = weight + (size_t)row * cols;

        // float4 vectorized loads for weights, smem for input
        int cols4 = cols / 4;
        const float4 *w4 = reinterpret_cast<const float4*>(w_row);
        for (int j = lane_id; j < cols4; j += 32) {
            float4 ww = w4[j];
            sum += ww.x * smem_input[j*4] + ww.y * smem_input[j*4+1]
                 + ww.z * smem_input[j*4+2] + ww.w * smem_input[j*4+3];
        }
        // Remainder
        int base = cols4 * 4;
        for (int j = lane_id; j < cols - base; j += 32)
            sum += w_row[base + j] * smem_input[base + j];

        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);

        if (lane_id == 0) output[row] = sum;
    }
}
