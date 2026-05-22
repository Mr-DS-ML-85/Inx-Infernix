//! Model forward passes — architecture-specific implementations.
//!
//! Each module implements a complete forward pass for a model family.
//! All use the same tensor ops (nn_ops) and quantization (quant) infrastructure.

pub mod encoder;
pub mod encoder_decoder;
pub mod vision;
pub mod diffusion;
pub mod audio;
