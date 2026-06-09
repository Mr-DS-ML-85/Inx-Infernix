//! Infernix Engine — backends, scheduler, cache, quantization, sampler,
//! MoE Stackable, DFlash, OLLM, distributed inference.

pub mod backend;
pub mod backends;
pub mod scheduler;
pub mod block_allocator;
pub mod kv_cache;
pub mod sampler;
pub mod turboquant;
pub mod moe_stackable;
pub mod dflash;
pub mod ollm;
pub mod mla;
pub mod distributed;
pub mod multimodal;
pub mod models;
pub mod pipeline;
pub mod llama;
pub mod llama_cuda;
pub mod mitm;
pub mod llama_safetensors;
pub mod ngram_spec;
pub mod engine;
pub mod flags;

pub use engine::InfernixEngine;
pub use backend::Backend;
pub use backends::CpuBackend;
pub use flags::{EngineFlags, FlagOverrides};
pub use moe_stackable::{MoeStackableCache, MoeStackableStats};
pub use dflash::{DFlashEngine, DFlashConfig, DFlashStats};
pub use ollm::{OllmEngine, OllmConfig, SsdKvCache};
pub use mla::{MlaAttention, MlaConfig, MlaKvCache, MlaLayerWeights, MlaStats, Mha2MlaConverter};
pub use distributed::{DistributedCoordinator, DistributedConfig, RdmaManager, CommBackend};
pub use sampler::{Sampler, SamplingParams};
