//! Backend implementations — Lite (CPU), Turbo (GPU), Hybrid, OpenVINO, Distributed, MLX.

pub mod lite;
pub(crate) mod lite_batch;
pub mod turbo;
#[cfg(feature = "cuda")]
pub(crate) mod turbo_batch;
pub mod hybrid;
pub mod openvino;
pub mod distributed;
pub mod mlx_backend;

pub use lite::LiteBackend;
pub use turbo::TurboBackend;
pub use hybrid::HybridBackend;
pub use openvino::OpenVinoBackend;
pub use distributed::DistributedBackend;
pub use mlx_backend::MlxBackend;

// Re-export for backward compatibility
pub use lite::LiteBackend as CpuBackend;
