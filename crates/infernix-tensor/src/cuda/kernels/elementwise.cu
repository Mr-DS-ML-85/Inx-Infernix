// Element-wise CUDA kernels: SiLU, add, mul.

// SiLU activation: x * sigmoid(x) = x / (1 + exp(-x))
extern "C" __global__ void
silu_f32(float* __restrict__ output, const float* __restrict__ input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

// Element-wise add: output = a + b
extern "C" __global__ void
add_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] + b[idx];
}

// Element-wise mul: output = a * b
extern "C" __global__ void
mul_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] * b[idx];
}

// Scale: output = input * scale
extern "C" __global__ void
scale_f32(float* __restrict__ output, const float* __restrict__ input, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = input[idx] * scale;
}

// Copy one row from embedding table: output = embed[token_id, :]
// Grid: (hidden_size/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void
copy_embedding(
    float* __restrict__ output,
    const float* __restrict__ embed_table,
    int token_id, int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    output[idx] = embed_table[token_id * hidden_size + idx];
}

// Copy one row from F16 embedding table: output (f32) = embed[token_id, :] (f16)
// Grid: (hidden_size/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void
copy_embedding_f16(
    float* __restrict__ output,
    const __half* __restrict__ embed_table,
    int token_id, int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    output[idx] = __half2float(embed_table[token_id * hidden_size + idx]);
}

// Store a vector into KV cache at a given offset.
// cache: [max_seq_len * kv_dim], src: [kv_dim], offset = pos * kv_dim, n = kv_dim
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void
store_to_cache_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    int offset, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    cache[offset + idx] = src[idx];
}
