//! ARCH REGISTRY — complete port of llama.cpp's model architecture catalog.
//!
//! Auto-generated from `research/inference-engines/llama.cpp/src/llama-arch.cpp`
//! (LLM_ARCH_NAMES, 153 arches) and `llama-model.cpp::llama_model_rope_type`
//! (per-arch RoPE classification), cross-checked with per-model feature scans
//! of `src/models/*.cpp` (155 model files) plus vLLM's
//! `model_executor/models/registry.py` (206 HF classes).
//!
//! This is the *catalog* layer: GGUF arch string → RopeKind + FeatureSet +
//! engine support tier. The runtime dispatch lives in
//! `llama_cuda.rs::ArchVariant::from_arch`; this module is the exhaustive
//! table behind it (and the roadmap for wiring the remaining tiers).
//!
//! Support tiers (from the 2026-07-07 llama.cpp audit + this scan):
//!   T0 — runs today in LlamaGpuModel (dense clones, MoE clones, qwen3/35
//!        family, gemma, deepseek MoE, glm4, MTP head)
//!   T1 — needs one missing primitive (MLA absorb, RWKV, Mamba kernels,
//!        LayerNorm FFN, sigmoid-MoE fix, SWA) — see docs/model-arch-port.md
//!   T2 — non-causal (BERT/T5/embedding/vision/audio) — separate stacks

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    None,
    /// consecutive pairs (llama-style)
    Norm,
    /// split-half / offset by n_rot/2 (gpt-neox style)
    Neox,
    /// multi-section temporal (qwen2-vl style)
    MRope,
    /// interleaved multi-section (qwen3.5 style, mod-3)
    IMRope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FeatureSet {
    pub moe: bool,
    pub shared_experts: bool,
    pub mtp_nextn: bool,
    pub ssm_linear: bool,
    pub rwkv: bool,
    pub mla: bool,
    pub swa: bool,
    pub indexer: bool,
    pub partial_rope: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier { T0, T1, T2 }

pub struct ArchEntry {
    /// GGUF `general.architecture` string
    pub name: &'static str,
    pub rope: RopeKind,
    pub features: FeatureSet,
    pub tier: Tier,
}

pub const ARCHES: &[ArchEntry] = &[
    ArchEntry { name: "(unknown)", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "afmoe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "apertus", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "arcee", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "arctic", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "arwkv7", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: true, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "baichuan", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "bailingmoe", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "bailingmoe2", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "bailingmoe3", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: true, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "bert", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "bitnet", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "bloom", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "chameleon", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "chatglm", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "codeshell", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "cogvlm", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "cohere2", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "cohere2moe", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "command-r", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "dbrx", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "deci", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "deepseek", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "deepseek2", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: true, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "deepseek2-ocr", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "deepseek32", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: true, swa: false, indexer: true, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "deepseek4", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: false, swa: true, indexer: true, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "dflash", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: true, swa: true, indexer: false, partial_rope: true }, tier: Tier::T1 },
    ArchEntry { name: "dots1", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "dots3note", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: true, swa: true, indexer: true, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "dream", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "eagle3", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "ernie4_5", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "ernie4_5-moe", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "eurobert", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "exaone", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "exaone-moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "exaone4", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "falcon", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "falcon-h1", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 }, // un-rejected 2026-09-17: decode-path mamba fixed,
    ArchEntry { name: "gemma", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gemma-embedding", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "gemma2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gemma3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gemma3n", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gemma4", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gemma4-assistant", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "glm-dsa", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: true, swa: false, indexer: true, partial_rope: true }, tier: Tier::T1 },
    ArchEntry { name: "glm4", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "glm4moe", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gpt-oss", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "gpt2", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "gptj", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "gptneox", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "granite", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "granite_swa", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "granitehybrid", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "granitemoe", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "graniteswitch", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "grok", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "grovemoe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "hunyuan-dense", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "hunyuan-moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "hunyuan_vl", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "hy_v3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "hy_v4", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "internlm2", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "jais", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "jais2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "jamba", rope: RopeKind::None, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "jina-bert-v2", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "jina-bert-v3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "kimi-k3", rope: RopeKind::None, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: true, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "kimi-linear", rope: RopeKind::None, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: true, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "laguna", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "lfm2", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "lfm2moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "llada", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "llada-moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "llama", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "llama-embed", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "llama4", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "maincoder", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "mamba", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "mamba2", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "maple", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "mellum", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "mimo2", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "minicpm", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "minicpm3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: true, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "minimax-01", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T1 },
    ArchEntry { name: "minimax-m2", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "minimax-m3", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: true, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "mistral3", rope: RopeKind::Norm, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "mistral4", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "modern-bert", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "mpt", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "muse-glimmer", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "nanbeige", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "nemotron", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "nemotron_h", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "nemotron_h_moe", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "neo-bert", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "nomic-bert", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "nomic-bert-moe", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "olmo", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "olmo2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "olmoe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "openelm", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "orion", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "paddleocr", rope: RopeKind::MRope, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T2 },
    ArchEntry { name: "pangu-embedded", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "phi2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "phi3", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "phimoe", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "plamo", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "plamo2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "plamo3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "plm", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: true, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "pockettts", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "qwen", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen2moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen2vl", rope: RopeKind::MRope, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "qwen3", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen35", rope: RopeKind::IMRope, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "qwen35moe", rope: RopeKind::IMRope, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "qwen3moe", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen3next", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: true, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "qwen3tts", rope: RopeKind::IMRope, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "qwen3vl", rope: RopeKind::IMRope, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "qwen3vlmoe", rope: RopeKind::IMRope, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: true }, tier: Tier::T0 },
    ArchEntry { name: "qwen4exp", rope: RopeKind::IMRope, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: true, rwkv: false, mla: true, swa: false, indexer: true, partial_rope: true }, tier: Tier::T1 },
    ArchEntry { name: "refact", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "rnd1", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "rwkv6", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: true, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "rwkv6qwen2", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: true, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "rwkv7", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: true, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "seed_oss", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "smallthinker", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "smollm3", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "spark2_5", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "stablelm", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "starcoder", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "starcoder2", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
    ArchEntry { name: "step35", rope: RopeKind::Neox, features: FeatureSet { moe: true, shared_experts: false, mtp_nextn: true, ssm_linear: false, rwkv: false, mla: false, swa: true, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "t5", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "t5encoder", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "talkie", rope: RopeKind::Neox, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T1 },
    ArchEntry { name: "wavtokenizer-dec", rope: RopeKind::None, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T2 },
    ArchEntry { name: "xverse", rope: RopeKind::Norm, features: FeatureSet { moe: false, shared_experts: false, mtp_nextn: false, ssm_linear: false, rwkv: false, mla: false, swa: false, indexer: false, partial_rope: false }, tier: Tier::T0 },
];

pub fn lookup(name: &str) -> Option<&'static ArchEntry> {
    ARCHES.iter().find(|a| a.name == name)
}

pub fn supported_names() -> Vec<&'static str> {
    ARCHES.iter().filter(|a| a.tier == Tier::T0).map(|a| a.name).collect()
}

/// HF `architectures` strings registered in vLLM (and sglang via shared HF
/// configs) that have NO llama.cpp GGUF arch counterpart — these load from
/// safetensors/HF only. They are the safetensors-port backlog for
/// `llama_safetensors.rs`. Source: vLLM
/// `model_executor/models/registry.py` (206 classes) minus llama.cpp coverage.
pub const VLLM_ONLY_HF_ARCHES: &[(&str, &str)] = &[
    ("Aquila", "AquilaForCausalLM"),
    ("AXK1", "AXK1ForCausalLM"),
    ("Bamba", "BambaForCausalLM"),
    ("Cwm", "CwmForCausalLM"),
    ("DotsOCR", "DotsOCRForCausalLM"),
    ("Fuyu", "FuyuForCausalLM"),
    ("Glm5Next", "Glm5NextForCausalLM"),
    ("GlmMoeDsa", "GlmMoeDsaForCausalLM"),
    ("GPTBigCode", "GPTBigCodeForCausalLM"),
    ("GptOss", "GptOssForCausalLM"),
    ("HCXVision", "HCXVisionForCausalLM"),
    ("HCXVisionV2", "HCXVisionV2ForCausalLM"),
    ("HrmText", "HrmTextForCausalLM"),
    ("HunYuanDenseV1", "HunYuanDenseV1ForCausalLM"),
    ("HunYuanMoEV1", "HunYuanMoEV1ForCausalLM"),
    ("HyperCLOVAX", "HyperCLOVAXForCausalLM"),
    ("HYV3", "HYV3ForCausalLM"),
    ("HYV4", "HYV4ForCausalLM"),
    ("Inkling", "InklingForCausalLM"),
    ("InternLM3", "InternLM3ForCausalLM"),
    ("IQuestCoder", "IQuestCoderForCausalLM"),
    ("IQuestLoopCoder", "IQuestLoopCoderForCausalLM"),
    ("K2Horizon", "K2HorizonForCausalLM"),
    ("K3DSpark", "K3DSparkForCausalLM"),
    ("KimiLinear", "KimiLinearForCausalLM"),
    ("LongcatFlash", "LongcatFlashForCausalLM"),
    ("LongcatFlashNgram", "LongcatFlashNgramForCausalLM"),
    ("MiMoV2Flash", "MiMoV2FlashForCausalLM"),
    ("MiMoV2", "MiMoV2ForCausalLM"),
    ("MiMoV2Omni", "MiMoV2OmniForCausalLM"),
    ("MiniMaxM1", "MiniMaxM1ForCausalLM"),
    ("MiniMaxM2", "MiniMaxM2ForCausalLM"),
    ("MiniMaxM3Sparse", "MiniMaxM3SparseForCausalLM"),
    ("MiniMaxText01", "MiniMaxText01ForCausalLM"),
    ("Ministral3", "Ministral3ForCausalLM"),
    ("MistralLarge3", "MistralLarge3ForCausalLM"),
    ("Mixtral", "MixtralForCausalLM"),
    ("MoonshotKimia", "MoonshotKimiaForCausalLM"),
    ("Motif", "MotifForCausalLM"),
    ("MuseGlimmer", "MuseGlimmerForCausalLM"),
    ("OPT", "OPTForCausalLM"),
    ("Ouro", "OuroForCausalLM"),
    ("Ovis2_6", "Ovis2_6ForCausalLM"),
    ("Ovis2_6_Moe", "Ovis2_6_MoeForCausalLM"),
    ("PanguEmbedded", "PanguEmbeddedForCausalLM"),
    ("PanguProMoEV2", "PanguProMoEV2ForCausalLM"),
    ("PanguUltraMoE", "PanguUltraMoEForCausalLM"),
    ("Param2MoE", "Param2MoEForCausalLM"),
    ("Persimmon", "PersimmonForCausalLM"),
    ("Phi4Flash", "Phi4FlashForCausalLM"),
    ("Phi4MM", "Phi4MMForCausalLM"),
    ("Phi4Multimodal", "Phi4MultimodalForCausalLM"),
    ("Rnj1", "Rnj1ForCausalLM"),
    ("SarvamMLA", "SarvamMLAForCausalLM"),
    ("SarvamMoE", "SarvamMoEForCausalLM"),
    ("SeedOss", "SeedOssForCausalLM"),
    ("Solar", "SolarForCausalLM"),
    ("Step1", "Step1ForCausalLM"),
    ("Step3p5", "Step3p5ForCausalLM"),
    ("Step3Text", "Step3TextForCausalLM"),
    ("TeleChat2", "TeleChat2ForCausalLM"),
    ("TeleChat3", "TeleChat3ForCausalLM"),
    ("TeleChat", "TeleChatForCausalLM"),
    ("TeleFLM", "TeleFLMForCausalLM"),
    ("Transformers", "TransformersForCausalLM"),
    ("TransformersMoE", "TransformersMoEForCausalLM"),
    ("TransformersMultiModal", "TransformersMultiModalForCausalLM"),
    ("TransformersMultiModalMoE", "TransformersMultiModalMoEForCausalLM"),
    ("UnlimitedOCR", "UnlimitedOCRForCausalLM"),
    ("Zamba2", "Zamba2ForCausalLM"),
];

#[test]
fn vllm_only_registry_nonempty() {
    assert!(VLLM_ONLY_HF_ARCHES.len() >= 60);
    assert!(VLLM_ONLY_HF_ARCHES.iter().any(|(hf, _)| hf.contains("TeleChat")));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_size_matches_llamacpp() {
        // llama.cpp LLM_ARCH_NAMES has 153 entries (incl. clip + unknown);
        // we exclude both, so expect >= 145 real arches.
        assert!(ARCHES.len() >= 145, "arch catalog shrunk: {}", ARCHES.len());
    }

    #[test]
    fn key_arches_present() {
        for n in ["llama","qwen35moe","deepseek32","gemma3","glm4moe","rwkv7","mamba2","kimi-k3"] {
            assert!(lookup(n).is_some(), "missing {n}");
        }
    }

    #[test]
    fn rope_kinds_correct() {
        assert_eq!(lookup("llama").unwrap().rope, RopeKind::Norm);
        assert_eq!(lookup("qwen2").unwrap().rope, RopeKind::Neox);
        assert_eq!(lookup("qwen35moe").unwrap().rope, RopeKind::IMRope);
        assert_eq!(lookup("qwen2vl").unwrap().rope, RopeKind::MRope);
        assert_eq!(lookup("rwkv7").unwrap().rope, RopeKind::None);
        assert_eq!(lookup("deepseek2").unwrap().rope, RopeKind::Norm);
    }

    #[test]
    fn feature_flags_correct() {
        assert!(lookup("deepseek32").unwrap().features.mla);
        assert!(lookup("qwen35moe").unwrap().features.mtp_nextn);
        assert!(lookup("mamba2").unwrap().features.ssm_linear);
        assert!(lookup("hunyuan-moe").unwrap().features.moe); // Mixtral ships as GGUF arch "llama"
    }
}
