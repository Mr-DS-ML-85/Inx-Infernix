//! Infernix Engine — the CUDA model (`llama_cuda`), backends, the expert
//! and prefix caches, sampling, speculative decoding and grammar support.

pub mod backend;

/// Prompt accounting of the most recent generation, for the server's `usage`
/// (`prompt_tokens`, `prompt_tokens_details.cached_tokens`): prompt length and
/// how many of its tokens came from the prefix cache instead of a prefill.
pub static LAST_PROMPT_TOKENS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static LAST_PROMPT_CACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Prefill time of the last generation, in microseconds, through the first
/// sampled token (llama.cpp `timings.prompt_ms`). Set by the GPU path.
pub static LAST_PREFILL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub mod backends;
pub mod block_allocator;
pub mod cpu_oe;
pub mod sampler;
pub mod turboquant;
pub mod mtp;
// CPU-MoE compute path (rayon + AVX2). File existed as untracked WIP;
// registered as a module 2026-07-20 so llama_cuda's `crate::cpu_moe::*`
// call sites resolve.
pub mod cpu_affinity;
pub mod cpu_moe;
pub mod odirect;
pub mod ram_expert;
pub mod moe_hot;
pub mod ple_ssd;
pub mod prefill_q36;
pub mod cpu_q8;
pub mod cpu_kq;
pub mod cpu_neon;
pub mod cpu_tile;
pub mod cpu_session;
#[cfg(feature = "cuda")]
pub(crate) mod x8_cache;
pub mod opusedge;
pub mod iq_dequant;
pub mod distributed;
pub mod dist;
pub mod rope_type;
pub mod rope_scaling;
pub mod kv_store;
pub mod multimodal;
pub mod models;
pub mod pipeline;
pub mod llama;
#[cfg(feature = "cuda")]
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
pub mod gbnf;
pub mod tensor_override;
pub mod vision;
pub mod json_schema;
pub mod radix_cache;
pub mod spec_decode;
pub mod engine;

pub use engine::InfernixEngine;
pub use backend::Backend;
pub use backends::CpuBackend;
pub use mtp::{MtpProposer, MtpWeights, MtpStats};
pub use distributed::{DistributedCoordinator, DistributedConfig, RdmaManager, CommBackend};
pub use sampler::{Sampler, SamplingParams};
