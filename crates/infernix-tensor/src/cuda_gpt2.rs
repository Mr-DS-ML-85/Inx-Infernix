//! GPT-2-style kernels (separate NVRTC compilation unit).
//!
//! Every entry point carries a `_gpt2` suffix so it can never collide with the
//! model-agnostic modules in [`cuda`] — the original kernels stay untouched and
//! are still what every existing arch dispatches to.
//!
//! What lives here is the piece the Llama-shaped forward pass is missing:
//!
//!   * `layernorm_f32_gpt2` — GPT-2 normalization: mean/var with an affine
//!     **weight AND bias**. `rms_norm` subtracts no mean and applies no bias, so
//!     it is numerically a different op and cannot be reused.
//!   * `residual_layernorm_f32_gpt2` — fused `norm(x + residual)` so the FFN
//!     boundary keeps one launch, mirroring `fused_residual_rmsnorm`.
//!   * `gelu_f32_gpt2` — tanh-approximation GELU (`GGML_FFN_GELU`). The dense
//!     GPT-2 FFN is non-gated `gelu(ffn_up)`, where SwiGLU is
//!     `silu(ffn_gate) * ffn_up`.
//!   * `pos_embd_add_gpt2` / `pos_embd_add_graph_gpt2` — absolute learned
//!     position embeddings ("wpe"). Two entry points with identical math: the
//!     host-pos variant for the prefill forward (pos is a Rust `usize`), and the
//!     device-pos variant for `forward_decode`, whose position is read from
//!     `pos_buf` so the launch stays legal inside a CUDA graph capture.
//!
//! Any arch that declares the corresponding `ArchVariant` flags reaches these —
//! they are not GPT-2-exclusive. GPT-2 (and its derivatives, e.g. GPT-Neo, MPT,
//! StarCoder) is simply the first family that needs them.

/// GPT-2 normalization: `(x - mean) / sqrt(var + eps) * weight + bias`.
///
/// One block per row, 256 threads, two-pass reduction over the row.
/// `use_bias = 0` skips the bias term for arches that ship a weight only; the
/// `b` pointer is then never dereferenced (pass the weight as a harmless
/// placeholder so the launcher always has a real device pointer).
pub const GPT2_NORM_KERNEL: &str = r#"
extern "C" __global__ void layernorm_f32_gpt2(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const int use_bias,
    const int n_rows,
    const int row_dim,
    const float eps)
{
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* x = in + (size_t)row * row_dim;
    float*       y = out + (size_t)row * row_dim;

    // mean
    float sum = 0.0f;
    for (int i = threadIdx.x; i < row_dim; i += blockDim.x) sum += x[i];
    __shared__ float s[256];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float mean = s[0] / (float)row_dim;
    __syncthreads();

    // variance
    float v = 0.0f;
    for (int i = threadIdx.x; i < row_dim; i += blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s[0] / (float)row_dim + eps);
    __syncthreads();

    for (int i = threadIdx.x; i < row_dim; i += blockDim.x) {
        float nrm = (x[i] - mean) * inv * w[i];
        if (use_bias) nrm += b[i];
        y[i] = nrm;
    }
}
"#;

/// Fused `a += b; out = layernorm(a)` over one row of `n` elements.
///
/// Mirrors `fused_residual_rmsnorm` for arches that normalize with LayerNorm
/// instead of RMSNorm, so the FFN boundary keeps a single launch — including
/// the in-place update of the running residual. `use_bias` follows the same
/// convention as `layernorm_f32_gpt2`.
pub const GPT2_RESIDUAL_NORM_KERNEL: &str = r#"
extern "C" __global__ void residual_layernorm_f32_gpt2(
    float* __restrict__ out,
    float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int use_bias,
    const int n,
    const float eps)
{
    __shared__ float s[256];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += a[i] + b[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float mean = s[0] / (float)n;
    __syncthreads();

    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float s = a[i] + b[i];
        // Same in-place contract as `fused_residual_rmsnorm`: the residual
        // lands in `a` (the running hidden state) while the normalized copy
        // goes to `out`. Doing it here keeps the FFN boundary at one launch.
        a[i] = s;
        const float d = s - mean;
        v += d * d;
    }
    s[threadIdx.x] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(s[0] / (float)n + eps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float d = (a[i] - mean) * inv * w[i];
        if (use_bias) d += bias[i];
        out[i] = d;
    }
}
"#;

/// In-place tanh-approximation GELU over `n` floats — `GGML_FFN_GELU`.
///
/// `0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))`
pub const GPT2_GELU_KERNEL: &str = r#"
extern "C" __global__ void gelu_f32_gpt2(float* __restrict__ x, const int n)
{
    const int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int)(blockDim.x * gridDim.x);
    for (int i = i0; i < n; i += st) {
        const float v = x[i];
        const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(u));
    }
}
"#;

/// GEGLU (Gemma 1/2): `gate[i] = gelu_tanh(gate[i]) * up[i]` — the gated
/// counterpart of SwiGLU with the same tanh-approximation GELU as above.
pub const GEGLU_KERNEL: &str = r#"
extern "C" __global__ void geglu_mul_f32(float* __restrict__ gate, const float* __restrict__ up,
                                         const int n)
{
    const int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int)(blockDim.x * gridDim.x);
    for (int i = i0; i < n; i += st) {
        const float v = gate[i];
        const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        gate[i] = 0.5f * v * (1.0f + tanhf(u)) * up[i];
    }
}
"#;

/// `hidden[0..n] += wpe[pos * n .. pos * n + n]` — absolute position embedding.
/// Host-supplied `pos` (prefill path).
pub const GPT2_POS_EMBD_KERNEL: &str = r#"
extern "C" __global__ void pos_embd_add_gpt2(
    float* __restrict__ hidden,
    const float* __restrict__ wpe,
    const int pos,
    const int n)
{
    const int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int)(blockDim.x * gridDim.x);
    const float* p = wpe + (size_t)pos * n;
    for (int i = i0; i < n; i += st) hidden[i] += p[i];
}
"#;

/// Same math, but the position is read from device memory.
///
/// `forward_decode` is captured into a CUDA graph, and a device-to-host copy
/// inside the capture region is illegal — so the decode path passes `pos_buf`
/// and this variant dereferences it at launch time. The buffer is rewritten
/// outside the capture, which is exactly what makes the replay land on the
/// right row of `wpe` for every token.
pub const GPT2_POS_EMBD_GRAPH_KERNEL: &str = r#"
extern "C" __global__ void pos_embd_add_graph_gpt2(
    float* __restrict__ hidden,
    const float* __restrict__ wpe,
    const int* __restrict__ pos_buf,
    const int n)
{
    const int pos = *pos_buf;
    const int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int st = (int)(blockDim.x * gridDim.x);
    const float* p = wpe + (size_t)pos * n;
    for (int i = i0; i < n; i += st) hidden[i] += p[i];
}
"#;

/// Load the GPT-2 kernel module. Idempotent; NVRTC compiles only on first call,
/// so the cost is paid once at model load and never stalls a live token.
#[cfg(feature = "cuda")]
pub fn load_gpt2_kernels(ctx: &crate::cuda::CudaContextWrapper) -> Result<(), String> {
    if ctx.has_module("gpt2") { return Ok(()); }
    let src = format!(
        "{GPT2_NORM_KERNEL}\n{GPT2_RESIDUAL_NORM_KERNEL}\n{GPT2_GELU_KERNEL}\n\
         {GEGLU_KERNEL}\n{GPT2_POS_EMBD_KERNEL}\n{GPT2_POS_EMBD_GRAPH_KERNEL}\n"
    );
    ctx.load_ptx("gpt2", &src)
}
