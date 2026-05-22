//! Infernix Tensor — custom tensor library with CPU and CUDA backends.

pub mod cpu;
pub mod ops;
pub mod nn_ops;
pub mod quant;
pub mod dtype;
pub mod storage;

#[cfg(feature = "cuda")]
pub mod cuda;

pub use storage::Storage;
pub use dtype::TensorDType;
