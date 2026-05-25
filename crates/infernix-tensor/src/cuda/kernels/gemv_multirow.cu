// Multi-row F32 GEMV — 8 rows/block, float4 vectorized loads.
// For LM head: 151936 rows / 8 = 18992 blocks (vs 151936 for 1 row/block).
// Input read once per block, shared across 8 rows.
// Grid: (ceil(rows/8), 1, 1), Block: (256, 1, 1)

extern "C" __global__ void gemv_f32_multirow(
    float * __restrict__ output,
    const float * __restrict__ input,
    const float * __restrict__ weight,
    int rows, int cols, int rows_per_block
) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    int row_start = blockIdx.x * rows_per_block;

    for (int r = warp_id; r < rows_per_block; r += 8) {
        int row = row_start + r;
        if (row >= rows) return;

        float sum = 0.0f;
        const float *w_row = weight + (size_t)row * cols;

        // float4 vectorized loads — 4x fewer load instructions
        int cols4 = cols / 4;
        const float4 *w4 = reinterpret_cast<const float4*>(w_row);
        const float4 *in4 = reinterpret_cast<const float4*>(input);
        for (int j = lane_id; j < cols4; j += 32) {
            float4 ww = w4[j];
            float4 ii = in4[j];
            sum += ww.x * ii.x + ww.y * ii.y + ww.z * ii.z + ww.w * ii.w;
        }
        // Remainder
        int base = cols4 * 4;
        for (int j = lane_id; j < cols - base; j += 32)
            sum += w_row[base + j] * input[base + j];

        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);

        if (lane_id == 0) output[row] = sum;
    }
}
