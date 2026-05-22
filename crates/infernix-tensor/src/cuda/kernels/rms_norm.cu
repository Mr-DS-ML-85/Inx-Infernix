// RMSNorm CUDA kernel — proper warp-shuffle reduction.
// One block per row. Each thread processes multiple elements with stride.

extern "C" __global__ void
rms_norm_f32(
    float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    int N, int C, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* x = inp + row * C;
    float* y = out + row * C;

    // Each thread accumulates sum of squares for its stride elements
    float ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float val = x[i];
        ss += val * val;
    }

    // Warp-level reduction using shuffle
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);

    // Cross-warp reduction via shared memory
    __shared__ float shared_ss[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();

    // First warp reduces across all warps
    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();

    float rms = rsqrtf(shared_ss[0] / (float)C + eps);

    // Apply: output = input * rms * weight
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        y[i] = x[i] * rms * weight[i];
    }
}
