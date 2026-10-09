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
pub mod mtp;
pub mod ollm;
// CPU-MoE compute path (rayon + AVX2). File existed as untracked WIP;
// registered as a module 2026-07-20 so llama_cuda's `crate::cpu_moe::*`
// call sites resolve.
pub mod cpu_moe;
#[cfg(feature = "cuda")]
pub(crate) mod x8_cache;
pub mod opusedge;
pub mod iq_dequant;
pub mod mla;
pub mod distributed;
pub mod multimodal;
pub mod models;
pub mod pipeline;
pub mod llama;
pub mod llama_cuda;
pub mod gpt2_gpu;
pub mod arch_registry;
pub mod mitm;
pub mod llama_safetensors;
pub mod ngram_spec;
// SGLang-derived modules. All three existed as untracked WIP that was never
// registered; wired 2026-07-25 as part of the Tier-1 SGLang adoption pass
// (see research/sglang_optimizations.md).
//   grammar     -> SGLang §4  structured output / constrained decoding
//   radix_cache -> SGLang §1  RadixAttention prefix sharing
//   spec_decode -> SGLang §5  EAGLE tree-verification speculative decoding
pub mod json_pda;
pub mod grammar;
pub mod radix_cache;
pub mod spec_decode;
pub mod engine;
pub mod flags;

pub use engine::InfernixEngine;
pub use backend::Backend;
pub use backends::CpuBackend;
pub use flags::{EngineFlags, FlagOverrides};
pub use moe_stackable::{MoeStackableCache, MoeStackableStats};
pub use dflash::{DFlashEngine, DFlashConfig, DFlashStats};
pub use mtp::{MtpProposer, MtpWeights, MtpStats};
pub use ollm::{OllmEngine, OllmConfig, SsdKvCache};
pub use mla::{MlaAttention, MlaConfig, MlaKvCache, MlaLayerWeights, MlaStats, Mha2MlaConverter};
pub use distributed::{DistributedCoordinator, DistributedConfig, RdmaManager, CommBackend};
pub use sampler::{Sampler, SamplingParams};
