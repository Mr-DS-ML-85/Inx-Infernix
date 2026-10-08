//! GPT-2-family GPU helpers — separate wiring file.
//!
//! Everything the Llama-shaped forward pass is missing for arches that
//! normalize with LayerNorm instead of RMSNorm, activate with GELU instead of
//! SiLU, and learn absolute position embeddings instead of RoPE. The CUDA
//! sources live in [`infernix_tensor::cuda_gpt2`] — this module only launches
//! them, so `llama_cuda.rs` gains a handful of `if arch_variant.…` branches and
//! nothing else.
//!
//! Every function is arch-agnostic: `gpt2` is simply the first arch to set the
//! [`ArchVariant`](crate::llama_cuda::ArchVariant) flags that reach them.

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaSlice, LaunchConfig, PushKernelArg};
#[cfg(feature = "cuda")]
use infernix_core::{InfernixError, Result};
#[cfg(feature = "cuda")]
use infernix_tensor::cuda::CudaContextWrapper;

/// Load the GPT-2 kernel module onto `ctx` (idempotent, one NVRTC pass).
#[cfg(feature = "cuda")]
pub(crate) fn ensure_loaded(ctx: &CudaContextWrapper) -> Result<()> {
    infernix_tensor::cuda_gpt2::load_gpt2_kernels(ctx)
        .map_err(|e| InfernixError::BackendError(format!("gpt2 kernels: {e}")))
}

#[cfg(feature = "cuda")]
fn module(ctx: &CudaContextWrapper) -> Result<infernix_tensor::cuda::TracedModule> {
    ctx.get_module("gpt2").ok_or_else(|| InfernixError::BackendError(
        "gpt2 kernels not loaded — call gpt2_gpu::ensure_loaded at model load".into()))
}

/// GPT-2 LayerNorm over `n_rows` packed rows of `row_dim` floats.
///
/// `bias` is optional — GGUFs that ship `*.norm.weight` without the matching
/// `.bias` pass `None` and the kernel skips the add.
#[cfg(feature = "cuda")]
pub(crate) fn layernorm(
    ctx: &CudaContextWrapper,
    input: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    output: &mut CudaSlice<f32>,
    n_rows: usize,
    row_dim: usize,
    eps: f32,
) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("layernorm_f32_gpt2")
        .map_err(|e| InfernixError::BackendError(format!("layernorm_f32_gpt2: {e}")))?;
    let cfg = LaunchConfig {
        grid_dim: (n_rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // No-bias case: `use_bias = 0`, and the placeholder pointer (the weight
    // itself) is never dereferenced by the kernel.
    let (bias_ptr, use_bias): (&CudaSlice<f32>, i32) = match bias {
        Some(b) => (b, 1),
        None => (weight, 0),
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(output).arg(input).arg(weight).arg(bias_ptr)
            .arg(&use_bias).arg(&(n_rows as i32)).arg(&(row_dim as i32)).arg(&eps)
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("layernorm_f32_gpt2: {e}")))
}

/// Fused `out = layernorm(x + residual)` over one `n`-element row.
///
/// Drops a separate add + norm launch at every FFN boundary. `bias` optional,
/// same convention as [`layernorm`].
#[cfg(feature = "cuda")]
pub(crate) fn residual_layernorm(
    ctx: &CudaContextWrapper,
    hidden: &mut CudaSlice<f32>,
    residual: &CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    output: &mut CudaSlice<f32>,
    n: usize,
    eps: f32,
) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("residual_layernorm_f32_gpt2")
        .map_err(|e| InfernixError::BackendError(format!("residual_layernorm_f32_gpt2: {e}")))?;
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let (bias_ptr, use_bias): (&CudaSlice<f32>, i32) = match bias {
        Some(b) => (b, 1),
        None => (weight, 0),
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(output).arg(hidden).arg(residual).arg(weight).arg(bias_ptr)
            .arg(&use_bias).arg(&(n as i32)).arg(&eps)
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("residual_layernorm_f32_gpt2: {e}")))
}

/// In-place tanh-approximation GELU over `buf[..n]`.
#[cfg(feature = "cuda")]
pub(crate) fn gelu_inplace(ctx: &CudaContextWrapper, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("gelu_f32_gpt2")
        .map_err(|e| InfernixError::BackendError(format!("gelu_f32_gpt2: {e}")))?;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32 + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(buf).arg(&(n as i32))
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gelu_f32_gpt2: {e}")))
}

/// GEGLU in place: `gate[..n] = gelu_tanh(gate) * up`.
#[cfg(feature = "cuda")]
pub(crate) fn geglu_mul(ctx: &CudaContextWrapper, gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>,
                        n: usize) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("geglu_mul_f32")
        .map_err(|e| InfernixError::BackendError(format!("geglu_mul_f32: {e}")))?;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32 + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(gate).arg(up).arg(&(n as i32))
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("geglu_mul_f32: {e}")))
}

/// `hidden += wpe[pos]` — host-side position (prefill path).
#[cfg(feature = "cuda")]
pub(crate) fn pos_embd_add(
    ctx: &CudaContextWrapper,
    hidden: &mut CudaSlice<f32>,
    wpe: &CudaSlice<f32>,
    pos: usize,
    n: usize,
) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("pos_embd_add_gpt2")
        .map_err(|e| InfernixError::BackendError(format!("pos_embd_add_gpt2: {e}")))?;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32 + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(hidden).arg(wpe).arg(&(pos as i32)).arg(&(n as i32))
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("pos_embd_add_gpt2: {e}")))
}

/// `hidden += wpe[pos]` with `pos` read from device memory — decode path.
///
/// Kept out of the host-pos variant so the launch stays inside a CUDA graph
/// capture (no D2H copy of the position).
#[cfg(feature = "cuda")]
pub(crate) fn pos_embd_add_device(
    ctx: &CudaContextWrapper,
    hidden: &mut CudaSlice<f32>,
    wpe: &CudaSlice<f32>,
    pos_buf: &CudaSlice<i32>,
    n: usize,
) -> Result<()> {
    let m = module(ctx)?;
    let f = m.load_function("pos_embd_add_graph_gpt2")
        .map_err(|e| InfernixError::BackendError(format!("pos_embd_add_graph_gpt2: {e}")))?;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32 + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        ctx.stream.launch_builder(&f)
            .arg(hidden).arg(wpe).arg(pos_buf).arg(&(n as i32))
            .launch(cfg)
    }
    .map(|_| ()).map_err(|e| InfernixError::BackendError(format!("pos_embd_add_graph_gpt2: {e}")))
}
