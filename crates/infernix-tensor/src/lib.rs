//! Infernix Tensor — custom tensor library with CPU and CUDA backends.

pub mod cpu;
pub mod ops;
pub mod nn_ops;
pub mod quant;
pub mod ggml_grids;
pub mod ggml_quant;
pub mod dtype;
pub mod storage;

#[cfg(feature = "cuda")]
pub mod cuda;

/// GPT-2-family kernels (LayerNorm / GELU / absolute position embeddings).
/// Separate compilation unit from [`cuda`] — nothing in the original module is
/// touched to add or change a kernel here.
#[cfg(feature = "cuda")]
pub mod cuda_gpt2;

#[cfg(feature = "cuda")]
pub mod kernel_dispatch;

pub use storage::Storage;
pub use dtype::TensorDType;
