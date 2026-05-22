// Fused CUDA Kernels — minimize kernel launches per transformer layer.
//
// Instead of launching 5+ separate kernels per layer:
//   RMSNorm → Q/K/V proj → RoPE → Attention → O proj → Residual → FFN
// We fuse operations to reduce PCIe driver overhead.

// ═══════════════════════════════════════════════════════════════════════════
// FUSED: Residual Add + RMSNorm + RoPE
// ═══════════════════════════════════════════════════════════════════════════
//
// Inputs:
//   hidden:     [seq_len, hidden_dim] — current hidden states
//   residual:   [seq_len, hidden_dim] — residual from previous block
//   norm_weight: [hidden_dim] — RMSNorm gamma
//   q_out:      [seq_len, num_heads, head_dim] — Q projections (pre-RoPE)
//   k_out:      [seq_len, num_kv_heads, head_dim] — K projections (pre-RoPE)
//   freq_base:  float — RoPE base frequency
//
// Outputs:
//   hidden_out: [seq_len, hidden_dim] — normalized hidden states (for Q/K/V proj)
//   q_rotated:  [seq_len, num_heads, head_dim] — Q after RoPE
//   k_rotated:  [seq_len, num_kv_heads, head_dim] — K after RoPE
//
// Grid: (seq_len,) — one block per token
// Block: (256,) — threads process hidden_dim in strides

extern "C" __global__ void
fused_residual_norm_rope(
    float* __restrict__ hidden_out,
    float* __restrict__ q_rotated,
    float* __restrict__ k_rotated,
    const float* __restrict__ hidden,
    const float* __restrict__ residual,
    const float* __restrict__ norm_weight,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    int seq_len,
    int hidden_dim,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float rms_norm_eps,
    float freq_base
) {
    int token_idx = blockIdx.x;
    if (token_idx >= seq_len) return;

    int tid = threadIdx.x;
    int half_dim = head_dim / 2;

    // ═══ STEP 1: Residual Add ═══
    // hidden_out = hidden + residual
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        int idx = token_idx * hidden_dim + d;
        hidden_out[idx] = hidden[idx] + residual[idx];
    }
    __syncthreads();

    // ═══ STEP 2: RMSNorm ═══
    // Compute sum of squares for RMSNorm
    float ss = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float val = hidden_out[token_idx * hidden_dim + d];
        ss += val * val;
    }

    // Warp reduce
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);

    // Cross-warp reduce via shared memory
    __shared__ float shared_ss[32];
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();

    float rms = rsqrtf(shared_ss[0] / (float)hidden_dim + rms_norm_eps);

    // Apply: hidden_out = hidden_out * rms * weight
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        int idx = token_idx * hidden_dim + d;
        hidden_out[idx] = hidden_out[idx] * rms * norm_weight[d];
    }
    __syncthreads();

    // ═══ STEP 3: RoPE on Q and K ═══
    // Each thread handles one (head, dim_pair) for Q, then same for K

    // Q RoPE
    int q_total = num_heads * half_dim;
    for (int i = tid; i < q_total; i += blockDim.x) {
        int d = i % half_dim;
        int head_idx = i / half_dim;

        float theta = (float)token_idx * powf(freq_base, -2.0f * (float)d / (float)head_dim);
        float cos_val, sin_val;
        sincosf(theta, &sin_val, &cos_val);

        int base = token_idx * num_heads * head_dim + head_idx * head_dim + d;
        float q0 = q_in[base];
        float q1 = q_in[base + half_dim];

        q_rotated[base]            = q0 * cos_val - q1 * sin_val;
        q_rotated[base + half_dim] = q0 * sin_val + q1 * cos_val;
    }

    // K RoPE
    int k_total = num_kv_heads * half_dim;
    for (int i = tid; i < k_total; i += blockDim.x) {
        int d = i % half_dim;
        int head_idx = i / half_dim;

        float theta = (float)token_idx * powf(freq_base, -2.0f * (float)d / (float)head_dim);
        float cos_val, sin_val;
        sincosf(theta, &sin_val, &cos_val);

        int base = token_idx * num_kv_heads * head_dim + head_idx * head_dim + d;
        float k0 = k_in[base];
        float k1 = k_in[base + half_dim];

        k_rotated[base]            = k0 * cos_val - k1 * sin_val;
        k_rotated[base + half_dim] = k0 * sin_val + k1 * cos_val;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// FUSED: SiLU + Element-wise Multiply (for SwiGLU FFN)
// ═══════════════════════════════════════════════════════════════════════════
// output = silu(gate) * up = gate/(1+exp(-gate)) * up

extern "C" __global__ void fused_silu_mul(
    float* __restrict__ output,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    float u = up[idx];
    output[idx] = (g / (1.0f + expf(-g))) * u;
}

// ═══════════════════════════════════════════════════════════════════════════
// FUSED: Residual Add (in-place, no allocation)
// ═══════════════════════════════════════════════════════════════════════════

extern "C" __global__ void fused_residual_add(
    float* __restrict__ hidden,
    const float* __restrict__ residual,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    hidden[idx] += residual[idx];
}

// ═══════════════════════════════════════════════════════════════════════════
// Existing kernels (kept for backward compatibility)
// ═══════════════════════════════════════════════════════════════════════════

extern "C" __global__ void rms_norm_f32(
    float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    int N, int C, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const float* x = inp + row * C;
    float* y = out + row * C;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        ss += x[i] * x[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);

    __shared__ float shared_ss[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();

    float rms = rsqrtf(shared_ss[0] / (float)C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        y[i] = x[i] * rms * weight[i];
}
