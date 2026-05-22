// Optimized f32 GEMV — processes multiple rows per block for better bandwidth utilization.
// Uses float4 vectorized loads to reduce instruction count 4x.
// Grid: (rows / rows_per_block, 1, 1), Block: (256, 1, 1)
// Each block processes rows_per_block output elements.

extern "C" __global__ void gemv_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int rows,
    int cols
) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;

    // Each block handles multiple rows
    int rows_per_block = 4; // Process 4 rows per block
    int row_start = blockIdx.x * rows_per_block;

    // Number of float4 elements for vectorized loads
    int cols4 = cols / 4;
    int remainder = cols - cols4 * 4;

    for (int r = 0; r < rows_per_block; r++) {
        int row = row_start + r;
        if (row >= rows) return;

        float sum = 0.0f;
        const float* w = weight + row * cols;

        // Vectorized float4 loads — 4 elements per load
        const float4* input4 = reinterpret_cast<const float4*>(input);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int j = tid; j < cols4; j += blockDim.x) {
            float4 in_val = input4[j];
            float4 w_val = w4[j];
            sum += in_val.x * w_val.x + in_val.y * w_val.y
                 + in_val.z * w_val.z + in_val.w * w_val.w;
        }

        // Handle remaining elements
        int base = cols4 * 4;
        for (int j = tid; j < remainder; j += blockDim.x)
            sum += input[base + j] * w[base + j];

        // Warp reduction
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
        __syncthreads();
    }
}
