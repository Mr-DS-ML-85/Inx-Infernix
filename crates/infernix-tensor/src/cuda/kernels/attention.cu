// GPU Attention kernel — Q@K^T via cuBLAS, softmax via CUDA kernel, @V via cuBLAS
// This keeps all data on GPU for the expensive operations.

// Softmax kernel for attention scores — one block per row
extern "C" __global__ void softmax_f32(
    float* __restrict__ out,
    const float* __restrict__ inp,
    int N, int C
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const float* x = inp + row * C;
    float* y = out + row * C;

    // Find max for numerical stability
    float maxval = -1e30f;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        maxval = fmaxf(maxval, x[i]);

    // Warp reduce max
    for (int offset = 16; offset > 0; offset >>= 1)
        maxval = fmaxf(maxval, __shfl_down_sync(0xffffffff, maxval, offset));

    // Cross-warp reduce via shared memory
    __shared__ float shared_max[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    if (lane_id == 0) shared_max[warp_id] = maxval;
    __syncthreads();
    if (warp_id == 0) {
        maxval = (lane_id < (blockDim.x + 31) / 32) ? shared_max[lane_id] : -1e30f;
        for (int offset = 16; offset > 0; offset >>= 1)
            maxval = fmaxf(maxval, __shfl_down_sync(0xffffffff, maxval, offset));
        if (lane_id == 0) shared_max[0] = maxval;
    }
    __syncthreads();
    maxval = shared_max[0];

    // Compute exp and sum
    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float e = expf(x[i] - maxval);
        y[i] = e;
        sum += e;
    }

    // Warp reduce sum
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    // Cross-warp reduce
    __shared__ float shared_sum[32];
    if (lane_id == 0) shared_sum[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        sum = (lane_id < (blockDim.x + 31) / 32) ? shared_sum[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane_id == 0) shared_sum[0] = sum;
    }
    __syncthreads();
    sum = shared_sum[0];

    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        y[i] *= inv_sum;
}

// Scale kernel — multiply by 1/sqrt(head_dim)
extern "C" __global__ void scale_f32(float* __restrict__ output, const float* __restrict__ input, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = input[idx] * scale;
}

// SiLU activation kernel
extern "C" __global__ void silu_f32(float* __restrict__ output, const float* __restrict__ input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

// Element-wise add
extern "C" __global__ void add_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] + b[idx];
}

// Element-wise mul
extern "C" __global__ void mul_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] * b[idx];
}
