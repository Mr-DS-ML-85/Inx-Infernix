//! Infernix Model — GGUF reader, SafeTensors loader, tokenizer wrapper, model registry.

pub mod dns;
pub mod gguf;
pub mod safetensors;
pub mod registry;
pub mod tokenizer;
pub mod jinja;
pub mod hf;
pub mod chat_template;
pub mod synthetic_gguf;

pub use gguf::GgufReader;
pub use safetensors::{SafeTensorsFile, SafeTensorsLoader};
pub use registry::{ModelArch, ModelType, ModelConfig, ModelRegistry};
pub use tokenizer::TokenizerWrapper;
// Re-export so downstream crates can write `infernix_model::Mmap` for the
// zero-copy `HostBytes::Mapped` variant in the GPU loader.
pub use memmap2::Mmap;
pub mod maq;
