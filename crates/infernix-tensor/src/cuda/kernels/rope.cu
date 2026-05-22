// RoPE CUDA kernel — reads pos from GPU memory for CUDA Graph compatibility.
// Each thread handles one (head, dim_pair) combination.
// Layout: [num_heads, head_dim] flattened (single-token decode).

extern "C" __global__ void
rope_f32(
    float* __restrict__ data,
    const int* __restrict__ pos_buf,  // GPU-side pos (single int)
    int num_heads, int head_dim,
    float freq_base
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;

    // Read pos from GPU memory (allows CUDA Graph replay with changing pos)
    int pos = pos_buf[0];

    // theta = pos * freq_base^(-2*d/head_dim)
    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    // Index into flattened [head, dim] tensor
    int base = head_idx * head_dim + d;

    float x0 = data[base];
    float x1 = data[base + half_dim];
    data[base]            = x0 * cos_val - x1 * sin_val;
    data[base + half_dim] = x0 * sin_val + x1 * cos_val;
}
