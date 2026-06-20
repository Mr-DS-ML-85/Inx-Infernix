//! Llama GPU forward pass — CLEAN REWRITE
//!
//! Design principles:
//! 1. Simple sequential forward: embed → norm → GEMV → RoPE → cache → attn → FFN → LM head
//! 2. ONE stream, no stream swaps, no graph capture
//! 3. No inline debug syncs that corrupt async pipeline
//! 4. Validation ONLY at entry/exit boundaries
//! 5. All buffers pre-allocated, zero alloc in hot path

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use infernix_core::{ModelSpec, Result, InfernixError};
#[cfg(feature = "cuda")]
use infernix_model::GgufReader;

#[cfg(feature = "cuda")]
use infernix_tensor::cuda::{CudaContextWrapper, CudaGraph, load_standard_kernels_for_formats, QuantFormat};

#[cfg(feature = "cuda")]
use crate::flags::EngineFlags;

use std::sync::atomic::{AtomicBool, Ordering};

/// Pass-1 block count for the two-pass argmax. Over-subscribes the 24 SMs for
/// latency hiding; pass-2 reduces exactly this many partials in one block.
#[cfg(feature = "cuda")]
const ARGMAX_NPARTS: usize = 256;

/// Global MITM debug flag — enable via env var `INFERNIX_DEBUG_MITM=1` or `INFERNIX_DEBUG_TOKENS=1`
static DEBUG_MITM: AtomicBool = AtomicBool::new(false);
static DEBUG_TOKENS: AtomicBool = AtomicBool::new(false);

fn init_debug_flags() {
    if std::env::var("INFERNIX_DEBUG_MITM").is_ok() {
        DEBUG_MITM.store(true, Ordering::Relaxed);
    }
    if std::env::var("INFERNIX_DEBUG_TOKENS").is_ok() {
        DEBUG_TOKENS.store(true, Ordering::Relaxed);
    }
}

// ═══════════════════════════════════════════════════════════
// MITM DEBUG MACRO — sync GPU, download buffer, check for NaN/inf/zeros
// Uses raw pointer to ctx to avoid borrow conflicts with in-place ops
// ═══════════════════════════════════════════════════════════
macro_rules! mitm_check {
    ($ctx_ptr:expr, $buf:expr, $label:expr, $pos:expr) => {
        // Run when either NaN-watch (DEBUG_MITM) or correctness MITM is enabled.
        if DEBUG_MITM.load(Ordering::Relaxed) || crate::mitm::enabled() {
            let ctx: &CudaContextWrapper = &*$ctx_ptr;
            match ctx.sync() {
                Ok(_) => {
                    match ctx.device_to_host($buf) {
                        Ok(data) => {
                            // NaN/inf/all-zero watch (only loud under DEBUG_MITM).
                            if DEBUG_MITM.load(Ordering::Relaxed) {
                                let has_nan = data.iter().any(|v| v.is_nan());
                                let has_inf = data.iter().any(|v| v.is_infinite());
                                let max_val = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                let min_val = data.iter().cloned().filter(|v| !v.is_nan() && !v.is_infinite()).fold(f32::INFINITY, f32::min);
                                let nz = data.iter().filter(|&&v| v != 0.0 && !v.is_nan() && !v.is_infinite()).count();
                                let all_zero = nz == 0 && !has_nan && !has_inf;

                                if has_nan || has_inf || all_zero {
                                    eprintln!("  [MITM] *** {} pos={} CORRUPT *** nan={} inf={} zero={} max={:.6} min={:.6} nz={}/{}",
                                        $label, $pos, has_nan, has_inf, all_zero, max_val, min_val, nz, data.len());
                                    let show: Vec<String> = data.iter().take(32).map(|v| format!("{:.4}", v)).collect();
                                    eprintln!("  [MITM]   first32: [{}]", show.join(", "));
                                    let tail_start = data.len().saturating_sub(8);
                                    let tail: Vec<String> = data[tail_start..].iter().map(|v| format!("{:.4}", v)).collect();
                                    eprintln!("  [MITM]   last8:   [{}]", tail.join(", "));
                                } else if $pos <= 1 {
                                    eprintln!("  [MITM] OK  {} pos={} len={} max={:.6} min={:.6} nz={}/{}",
                                        $label, $pos, data.len(), max_val, min_val, nz, data.len());
                                }
                            }
                            // Per-op correctness compare vs CPU oracle (the instant bug catch).
                            crate::mitm::compare_at($label, &data, $pos);
                        }
                        Err(e) => {
                            eprintln!("  [MITM] ERR {} pos={} download failed: {}", $label, $pos, e);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("  [MITM] ERR {} pos={} GPU sync failed: {}", $label, $pos, e);
                }
            }
        }
    };
}

// ═══════════════════════════════════════════════════════════
// FORMAT DETECTION
// ═══════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FfnFormat {
    Q4_K, Q5_K, Q6_K, Q2_K, Q3_K,
    Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
    F32,
}

#[cfg(feature = "cuda")]
fn detect_ffn_format(gguf: &GgufReader, name: &str) -> FfnFormat {
    use infernix_core::DType;
    match gguf.tensors.get(name).map(|t| t.dtype) {
        Some(DType::Q4_K) | Some(DType::Q4_K_M) | Some(DType::Q4_K_S) => FfnFormat::Q4_K,
        Some(DType::Q5_K) => FfnFormat::Q5_K,
        Some(DType::Q6_K) => FfnFormat::Q6_K,
        Some(DType::Q2_K) => FfnFormat::Q2_K,
        Some(DType::Q3_K) => FfnFormat::Q3_K,
        Some(DType::Q8_0) => FfnFormat::Q8_0,
        Some(DType::Q4_0) => FfnFormat::Q4_0,
        Some(DType::Q4_1) => FfnFormat::Q4_1,
        Some(DType::Q5_0) => FfnFormat::Q5_0,
        Some(DType::Q5_1) => FfnFormat::Q5_1,
        _ => FfnFormat::F32,
    }
}

fn weights_per_block(fmt: FfnFormat) -> usize {
    match fmt {
        FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q6_K |
        FfnFormat::Q2_K | FfnFormat::Q3_K => 256,
        FfnFormat::Q8_0 | FfnFormat::Q4_0 | FfnFormat::Q4_1 |
        FfnFormat::Q5_0 | FfnFormat::Q5_1 => 32,
        FfnFormat::F32 => 1,
    }
}

// ═══════════════════════════════════════════════════════════
// PER-LAYER WEIGHTS
// ═══════════════════════════════════════════════════════════

#[cfg(feature = "cuda")]
struct LayerWeights {
    // Attention norms
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,

    // Attention projections (quantized raw bytes)
    q_proj: CudaSlice<u8>, q_rows: usize, q_cols: usize, q_blocks: usize, q_fmt: FfnFormat,
    k_proj: CudaSlice<u8>, k_rows: usize, k_cols: usize, k_blocks: usize, k_fmt: FfnFormat,
    v_proj: CudaSlice<u8>, v_rows: usize, v_cols: usize, v_blocks: usize, v_fmt: FfnFormat,
    o_proj: CudaSlice<u8>, o_rows: usize, o_cols: usize, o_blocks: usize, o_fmt: FfnFormat,

    // Optional QKV biases (Qwen2-style attention). None for Llama/Mistral.
    q_bias: Option<CudaSlice<f32>>,
    k_bias: Option<CudaSlice<f32>>,
    v_bias: Option<CudaSlice<f32>>,

    // Optional QK-norm (OLMoE/Qwen3-style): RMSNorm on the FULL q/k vectors
    // after projection, BEFORE RoPE (llama.cpp build_olmoe order).
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,

    // Optional Gemma2/3 "sandwich" norms — extra RMSNorm AFTER the attention
    // and FFN sub-blocks, before adding their output to the residual stream.
    // llama.cpp tensor names:
    //   Gemma2 — `blk.{i}.post_attention_norm.weight` / `blk.{i}.post_ffw_norm.weight`
    //   Gemma3 — `blk.{i}.attn_post_norm.weight`       / `blk.{i}.ffn_post_norm.weight`
    // Used when ArchVariant::use_post_attn_norm / use_post_ffn_norm is true.
    post_attn_norm: Option<CudaSlice<f32>>,
    post_ffn_norm: Option<CudaSlice<f32>>,

    // Optional Mamba2 SSM mixer (Falcon-H1: runs PARALLEL to attention on the
    // same attn_norm output; outputs are summed before the shared residual).
    mamba: Option<MambaWeights>,

    // FFN weights — dense SwiGLU or MoE expert bank
    ffn: FfnKind,
}

/// Mamba2 mixer weights (llama.cpp build_mamba2_layer / Falcon-H1).
/// in_proj output layout (d_in_proj = 2·d_inner + 2·n_group·d_state + n_head):
///   z = [0, d_inner) | xBC = [d_inner, d_inner+conv_dim) | dt = [.., +n_head)
/// conv output layout (conv_dim = d_inner + 2·n_group·d_state):
///   x = [0, d_inner) | B = [d_inner, +n_group·d_state) | C = [.., +n_group·d_state)
struct MambaWeights {
    ssm_in: QWeight,            // [d_in_proj rows × hidden cols]
    ssm_out: QWeight,           // [hidden rows × d_inner cols]
    conv_w: CudaSlice<f32>,     // [conv_dim × d_conv] channel-major
    conv_b: CudaSlice<f32>,     // [conv_dim] (zeros if absent in GGUF)
    dt_b: CudaSlice<f32>,       // [n_head]
    a: CudaSlice<f32>,          // [n_head] — already -exp(A_log) from conversion
    d: CudaSlice<f32>,          // [n_head]
    ssm_norm: Option<CudaSlice<f32>>, // [d_inner] grouped RMSNorm (n_group==1 only)
    d_conv: usize,
    d_inner: usize,
    d_state: usize,
    n_head: usize,
    head_dim: usize,            // d_inner / n_head
    n_group: usize,
    conv_dim: usize,
    d_in_proj: usize,
}

/// One quantized 2D weight (raw GGUF bytes on device).
struct QWeight {
    buf: CudaSlice<u8>,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
}

/// 3D expert-batched weight: n_expert slabs of [rows × cols] laid out
/// contiguously exactly as stored in the GGUF (slab e at byte e*expert_stride).
struct QWeight3D {
    buf: CudaSlice<u8>,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
    expert_stride: u64,
}

/// MoE FFN (llama.cpp build_moe_ffn, OLMoE flavor: softmax over all experts →
/// top-k → weights NOT renormalized).
struct MoeFfn {
    gate_inp: CudaSlice<f32>,   // router [n_expert rows × hidden cols], f32
    n_expert: usize,
    n_expert_used: usize,
    gate: QWeight3D,
    up: QWeight3D,
    down: QWeight3D,
}

struct DenseFfn { gate: QWeight, up: QWeight, down: QWeight }

enum FfnKind {
    Dense(DenseFfn),
    Moe(MoeFfn),
}

// ═══════════════════════════════════════════════════════════
// MODEL
// ═══════════════════════════════════════════════════════════

#[cfg(feature = "cuda")]
pub struct LlamaGpuModel {
    pub ctx: CudaContextWrapper,

    // Global weights
    embed_tokens: CudaSlice<half::f16>,  // F16: 272MB vs 544MB f32
    lm_head: CudaSlice<half::f16>,      // F16: 272MB vs 544MB f32 (for tied: same buffer)
    lm_head_q50: Option<CudaSlice<u8>>, // Q5_0: 93.6MB — 2.9x less bandwidth than f16
    lm_head_rows: usize,
    lm_head_cols: usize,
    lm_head_blocks: usize,
    norm: CudaSlice<f32>,

    // Per-layer weights
    layers: Vec<LayerWeights>,

    // Pre-allocated scratch buffers (no alloc in forward loop)
    embed_buf: CudaSlice<f32>,
    hidden_buf: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
    pub logits_buf: CudaSlice<f32>,
    q_buf: CudaSlice<f32>,
    k_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,
    gate_buf: CudaSlice<f32>,
    up_buf: CudaSlice<f32>,
    // ── Batched n=2 spec-decode scratch (P2.2) ────────────────────────────
    // Holds token 1's running residual through the layer stack; token 0
    // re-uses the existing `hidden_buf`. Allocated regardless of whether
    // spec decode is enabled (one hidden-sized buffer is cheap).
    hidden_buf_t1: CudaSlice<f32>,
    // 2×hidden f32. Holds the concatenated FFN-norm outputs [t0|t1] before
    // gate+up, and the concatenated FFN-down outputs [t0|t1] before the
    // residual add. Re-used across the two roles since they don't overlap
    // in time within a layer.
    scratch_n2: CudaSlice<f32>,
    // 2×max_inter f32. Holds the concatenated gate+up+silu*mul outputs
    // [t0|t1] which then feed the down projection via gemv_q4k_mmvq_n2.
    // Separate from `scratch_n2` because both buffers are alive when the
    // gate_up output is re-quantized for the down GEMV.
    gate_buf_n2: CudaSlice<f32>,
    /// Q8_1 pre-quantized activation buffer. Sized for the LARGEST projection
    /// input we'll ever need (FFN intermediate ≥ hidden). 36 bytes per 32
    /// weights. Filled once per FFN by `gpu_quantize_q8_1`; consumed by every
    /// mmvq-style GEMV that follows (gate, up, down, q, k, v, o). Mirrors
    /// llama.cpp's per-eval `quantize_q8_1_cuda` buffer.
    ///
    /// `UnsafeCell` so the write (quantize) and read (mmvq) can both happen
    /// through `&self` — the host launches them on the SAME CUDA stream so
    /// they're serialized device-side. Sound aliasing rule: caller never
    /// holds two LIVE Rust references to the buffer simultaneously.
    q8_1_act_buf: std::cell::UnsafeCell<CudaSlice<u8>>,
    pos_buf: CudaSlice<i32>,
    argmax_out_buf: CudaSlice<i32>,
    // Two-pass argmax scratch: ARGMAX_NPARTS partial {val,idx} pairs.
    argmax_part_val: CudaSlice<f32>,
    argmax_part_idx: CudaSlice<i32>,
    // MoE scratch (allocated only when the model has MoE layers)
    moe_logits_buf: Option<CudaSlice<f32>>, // [n_expert] router logits
    moe_ids_buf: Option<CudaSlice<i32>>,    // [n_expert_used] selected experts
    moe_w_buf: Option<CudaSlice<f32>>,      // [n_expert_used] routing weights
    moe_eout_buf: Option<CudaSlice<f32>>,   // [hidden] one expert's down output
    moe_acc_buf: Option<CudaSlice<f32>>,    // [hidden] weighted expert sum

    // Mamba2 recurrent state (per layer; empty Vecs for non-SSM models) + scratch
    conv_state: Vec<CudaSlice<f32>>,        // [conv_dim × (d_conv-1)] channel-major
    ssm_state: Vec<CudaSlice<f32>>,         // [n_head × head_dim × d_state]
    mamba_xin_buf: Option<CudaSlice<f32>>,  // scratch-sized copy of attn_norm out
    mamba_zx_buf: Option<CudaSlice<f32>>,   // [d_in_proj] in_proj output
    mamba_xc_buf: Option<CudaSlice<f32>>,   // [conv_dim] conv output (x|B|C)
    mamba_y_buf: Option<CudaSlice<f32>>,    // [d_inner] scan output
    mamba_o_buf: Option<CudaSlice<f32>>,    // [hidden] ssm_out projection

    // KV cache: one buffer per layer.
    //
    // Two parallel views — only ONE is populated based on `kv_f16`. We keep
    // both fields rather than an enum so the existing f32 forward path is
    // untouched (empty Vec on the inactive side). Allocator picks at startup
    // from `INFERNIX_KV_F16=1`, defaults to f32 for bit-for-bit baseline.
    //
    // Why this matters: OLMoE bench reports 91% of memory-bound ceiling with
    // f32 KV — the wall is BW, not compute. f16 KV halves K and V DRAM reads
    // inside flash-attn → directly lifts the measured ceiling.
    k_cache: Vec<CudaSlice<f32>>,
    v_cache: Vec<CudaSlice<f32>>,
    k_cache_f16: Vec<CudaSlice<half::f16>>,
    v_cache_f16: Vec<CudaSlice<half::f16>>,
    kv_f16: bool,
    kv_dim: usize,
    max_seq_len: usize,

    pub spec: ModelSpec,
    pub total_tokens: u64,
    pub total_time_ms: f64,
    pub flags: EngineFlags,
    pub debug: bool,

    /// Per-arch feature flags. Mirrors llama.cpp's hparams + build_*_layer choices
    /// so a SINGLE forward path can serve many arches (llama/mixtral/qwen3/qwen3moe/
    /// olmoe/falcon-h1/...). Filled at load time from arch + GGUF metadata.
    pub arch_variant: ArchVariant,

    // CUDA Graphs — capture decode forward pass, replay with single CPU call
    decode_graph: Option<CudaGraph>,
    pub graph_captured: bool,
}

/// Per-arch behavior flags — covers the differences across llama.cpp's
/// src/models/*.cpp graph builders so a single forward() can dispatch correctly.
///
/// Defaults match the llama/qwen2 baseline; per-arch loaders override.
#[derive(Debug, Clone)]
pub struct ArchVariant {
    /// MoE selected-weights normalization. true = Mixtral/Qwen3-MoE/Llama4
    /// (divide each selected weight by Σ). false = OLMoE (raw softmax probs).
    pub moe_normalize_weights: bool,
    /// Multiplicative scale applied to final selected weights (DeepSeek-MoE).
    pub moe_expert_weights_scale: f32,
    /// MoE has shared experts in addition to top-k routed (Qwen2-MoE shared,
    /// DeepSeek-V2/V3 shared, Granite-MoE-shared). Tensors: ffn_*_shexp.
    pub moe_has_shared_experts: bool,
    /// Q/K RMSNorm shape. true = per-head dim (Qwen3/Qwen3-MoE — gamma is
    /// {n_embd_head_k}, broadcast across heads). false = full vec (OLMoE).
    pub qk_norm_per_head: bool,
    /// Apply Q/K norm AFTER RoPE (Llama4 use_kq_norm) instead of before (Qwen3).
    pub qk_norm_post_rope: bool,
    /// Llama-3-style per-channel RoPE long/short factors (rope_factors_long/short).
    pub rope_long_factors: bool,
    /// Embedding output × sqrt(n_embd) at input (Gemma family).
    pub embed_scale: f32,
    /// Attention logit softcap (Gemma2). 0 = no cap.
    pub attn_softcap: f32,
    /// Final-logits softcap (Gemma2). 0 = no cap.
    pub final_logit_softcap: f32,
    /// Sliding-window attention size (>0 enables ISWA: Gemma2 alternates
    /// global/sliding layers; Gemma3 has explicit pattern). 0 = global only.
    pub sliding_window: usize,
    /// Sandwich norms (Gemma2/3): extra RMSNorm after attn block and after FFN block.
    pub use_post_attn_norm: bool,
    pub use_post_ffn_norm: bool,
}

impl Default for ArchVariant {
    fn default() -> Self {
        Self {
            moe_normalize_weights: false,
            moe_expert_weights_scale: 1.0,
            moe_has_shared_experts: false,
            qk_norm_per_head: false,
            qk_norm_post_rope: false,
            rope_long_factors: false,
            embed_scale: 1.0,
            attn_softcap: 0.0,
            final_logit_softcap: 0.0,
            sliding_window: 0,
            use_post_attn_norm: false,
            use_post_ffn_norm: false,
        }
    }
}

impl ArchVariant {
    /// Build the per-arch variant flags from the GGUF `architecture` string +
    /// metadata heuristics. Mirrors the dispatch in llama.cpp/src/llama-model.cpp
    /// (per-arch `load_arch_hparams` + `build_arch_graph`).
    pub fn from_arch(arch: &str, gguf: &infernix_model::GgufReader) -> Self {
        let mut v = Self::default();
        let n_expert = gguf.get_usize(&format!("{}.expert_count", arch)).unwrap_or(0);
        match arch {
            // OLMoE: softmax → top-k, raw probs (norm_w=false). Q/K norm = full vec.
            "olmoe" => {
                v.moe_normalize_weights = false;
                v.qk_norm_per_head = false;
            }
            // llama base + MoE: Mixtral (n_expert=8/8x22B) uses norm_w=true.
            "llama" if n_expert > 0 => {
                v.moe_normalize_weights = true;
            }
            // llama4: kq_norm AFTER RoPE on full Q/K.
            "llama4" => {
                // Default true for Llama4 unless explicitly disabled (0).
                v.qk_norm_post_rope = gguf.get_usize(&format!("{}.attention.use_kq_norm", arch))
                    .map(|x| x != 0).unwrap_or(true);
                if n_expert > 0 { v.moe_normalize_weights = true; }
            }
            // qwen3 / qwen3moe: per-head Q/K norm BEFORE RoPE. MoE = renormalized.
            "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" => {
                v.qk_norm_per_head = true;
                v.qk_norm_post_rope = false;
                if n_expert > 0 { v.moe_normalize_weights = true; }
            }
            // qwen2moe: softmax → top-k → renormalize, has shared experts.
            "qwen2moe" => {
                v.moe_normalize_weights = true;
                v.moe_has_shared_experts = true;
            }
            // phi3 / phi3.5: longrope RoPE factors per layer.
            "phi3" => {
                v.rope_long_factors = true;
            }
            // gemma2: sandwich norms + ISWA + softcaps + embed scaling.
            "gemma2" => {
                v.use_post_attn_norm = true;
                v.use_post_ffn_norm = true;
                v.sliding_window = gguf.get_usize(&format!("{}.attention.sliding_window", arch))
                    .unwrap_or(4096);
                v.attn_softcap = gguf.get_f32(&format!("{}.attn_logit_softcapping", arch))
                    .unwrap_or(50.0);
                v.final_logit_softcap = gguf.get_f32(&format!("{}.final_logit_softcapping", arch))
                    .unwrap_or(30.0);
                let hidden = gguf.get_usize(&format!("{}.embedding_length", arch)).unwrap_or(2304);
                v.embed_scale = (hidden as f32).sqrt();
            }
            "gemma3" | "gemma3n" | "gemma4" => {
                v.use_post_attn_norm = true;
                v.use_post_ffn_norm = true;
                v.sliding_window = gguf.get_usize(&format!("{}.attention.sliding_window", arch))
                    .unwrap_or(1024);
                let hidden = gguf.get_usize(&format!("{}.embedding_length", arch)).unwrap_or(2304);
                v.embed_scale = (hidden as f32).sqrt();
            }
            // deepseek / deepseek2 / deepseek3: MoE with shared experts +
            // weights_scale; deepseek2/3 also adds MLA (handled separately).
            "deepseek" | "deepseek2" | "deepseek3" | "deepseek32" => {
                v.moe_normalize_weights = true;
                v.moe_has_shared_experts = true;
                v.moe_expert_weights_scale = gguf.get_f32(&format!("{}.expert_weights_scale", arch))
                    .unwrap_or(1.0);
            }

            // ── Dense llama-family clones (~40 arches) ──────────────────
            // Most of these are llama-style transformer with slight metadata
            // differences (different chat template, different tokenizer,
            // sometimes a different RoPE base or norm placement). They all
            // share the standard ArchVariant defaults (no QK norm, no embed
            // scale, no softcap, standard pre-norm + residual + SwiGLU FFN).
            //
            // Listed by name so the unsupported-arch error doesn't fire on
            // load; the standard forward path serves them. Arch-specific
            // quirks (RoPE base, head_dim, sandwich norms) are read from
            // GGUF metadata into ModelSpec and consumed elsewhere.
            //
            // References:
            //   llama.cpp src/models/{arcee, apertus, arctic, baichuan,
            //   bailingmoe, bloom, chatglm, codeshell, deci, exaone,
            //   exaone4, exaone-moe, falcon, glm4, glm4-moe, gpt2,
            //   gptneox, granite, granite-hybrid, granite-moe, grok,
            //   grovemoe, hunyuan-dense, hunyuan-moe, internlm2, jais,
            //   jais2, llama-embed, maincoder, mellum, mimo2, minicpm,
            //   minicpm3, minimax-m2, mistral3, mistral4, mpt, nemotron,
            //   nemotron-h, nemotron-h-moe, olmo, olmo2, openelm,
            //   openai-moe, orion, phi2, phimoe, plamo, plamo2, plamo3,
            //   plm, qwen, refact, seed-oss, smallthinker, smollm3,
            //   stablelm, starcoder, starcoder2, step35, xverse,
            //   command-r, cohere2, cohere2moe, dbrx, dots1, ernie4-5,
            //   ernie4-5-moe}.cpp
            //
            // Each was inspected to confirm the standard variant
            // applies; arches needing different forward graphs (Mamba,
            // RWKV, MLA, multimodal, encoder-only, hybrid) are listed in
            // the unsupported_arches() helper instead.
            "qwen" | "qwen2" | "qwen2.5"
            | "mistral" | "mixtral"
            | "stablelm" | "starcoder" | "starcoder2"
            | "phi2" | "minicpm" | "minicpm3" | "minimax-m2"
            | "orion" | "plamo" | "plamo2" | "plamo3" | "plm"
            | "openelm" | "olmo" | "olmo2"
            | "internlm2" | "internlm3"
            | "granite" | "granite-hybrid"
            | "baichuan" | "bloom"
            | "gpt2" | "gptneox" | "codeshell" | "deci"
            | "refact" | "xverse" | "mpt"
            | "exaone" | "exaone4"
            | "stable" | "step35"
            | "jais" | "jais2"
            | "command-r" | "cohere2"
            | "smollm3" | "smallthinker" | "seed-oss"
            | "arcee" | "apertus" | "maincoder" | "mellum" | "mimo2"
            | "nemotron" | "nemotron-h"
            | "llama-embed" | "qwen3vl" | "qwen3vlmoe" | "qwen2vl"
            | "glm4"
            | "mistral3" | "mistral4"
            | "ernie4-5"
                => { /* defaults are fine */ }

            // MoE clones — softmax → top-k → renormalize, like Mixtral.
            // No shared experts unless GGUF metadata says so.
            "arctic" | "bailingmoe" | "bailingmoe2"
            | "cohere2moe" | "dbrx" | "dots1"
            | "ernie4-5-moe" | "exaone-moe"
            | "glm4-moe"
            | "granite-moe"
            | "grok" | "grovemoe"
            | "hunyuan-moe"
            | "nemotron-h-moe"
            | "phimoe"
            | "openai-moe"
            | "lfm2moe" | "llada-moe"
                => {
                v.moe_normalize_weights = true;
            }

            // mixtral has no dedicated arch string in llama.cpp — falls under "llama".
            // falcon-h1, qwen2, qwen2.5: defaults are correct.
            _ => {}
        }
        v
    }

    // NOTE: the canonical "unsupported arch" matcher is the `unsupported`
    // match inside `LlamaGpuModel::from_gguf` (search for "not yet
    // supported"). It's the single source of truth — keep changes there
    // so the error message and the dispatch stay in sync.
}

// CudaGraph holds raw CUgraph/CUgraphExec pointers with no Arc to the context.
// Rust drops fields in declaration order, but the CUDA context is kept alive by the
// CudaSlice buffers' Arc<CudaContext>, so it is destroyed only when the LAST buffer
// drops — which is BEFORE `decode_graph` (declared last). cuGraphDestroy on a dead
// context then hangs. Destroy the graph explicitly here, while ctx + buffers are
// still alive, so the FFI calls run against a valid context.
#[cfg(feature = "cuda")]
impl Drop for LlamaGpuModel {
    fn drop(&mut self) {
        self.decode_graph = None;
    }
}

// ═══════════════════════════════════════════════════════════
// STANDALONE HELPERS (avoid &self + &mut self.field borrow conflicts)
// ═══════════════════════════════════════════════════════════

/// GPU embedding lookup — standalone function to avoid borrow checker conflicts.
/// Copies embedding for `token` into `out` buffer on GPU.
/// Reads from F16 embedding table, outputs F32.
#[cfg(feature = "cuda")]
fn run_gpu_embedding(
    ctx: &CudaContextWrapper,
    embed_tokens: &CudaSlice<half::f16>,
    token: u32,
    out: &mut CudaSlice<f32>,
    hidden_size: usize,
) -> Result<()> {
    let module = ctx.get_module("copy_embedding_f16")
        .or_else(|| ctx.get_module("elementwise"))  // fallback to elementwise if it has the kernel
        .ok_or_else(|| InfernixError::BackendError("copy_embedding_f16 not loaded".into()))?;
    let func = module.load_function("copy_embedding_f16")
        .map_err(|e| InfernixError::BackendError(format!("copy_embedding_f16: {}", e)))?;
    let cfg = LaunchConfig {
        grid_dim: ((hidden_size as u32 + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        ctx.stream.launch_builder(&func)
            .arg(out).arg(embed_tokens).arg(&(token as i32)).arg(&(hidden_size as i32))
            .launch(cfg)
    }
    .map(|_| ())
    .map_err(|e| InfernixError::BackendError(format!("copy_embedding_f16: {}", e)))
}

// ═══════════════════════════════════════════════════════════
// CONSTRUCTION
// ═══════════════════════════════════════════════════════════

#[cfg(feature = "cuda")]
impl LlamaGpuModel {
    pub fn from_gguf(gguf: &GgufReader, device_ordinal: usize) -> Result<Self> {
        init_debug_flags();
        if DEBUG_MITM.load(Ordering::Relaxed) {
            eprintln!("  [MITM] DEBUG MITM ENABLED — checking every buffer after every kernel");
        }
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [MITM] DEBUG TOKENS ENABLED — logging token IDs and logits");
        }
        let ctx = CudaContextWrapper::new(device_ordinal)
            .map_err(|e| InfernixError::BackendError(format!("CUDA init: {}", e)))?;

        // ── Detect formats and load only needed kernels ──
        let mut needed_formats = std::collections::HashSet::new();
        let mut format_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (name, info) in &gguf.tensors {
            if name.contains("weight") {
                let fmt = match info.dtype {
                    infernix_core::DType::Q4_K | infernix_core::DType::Q4_K_M | infernix_core::DType::Q4_K_S => QuantFormat::Q4_K,
                    infernix_core::DType::Q5_K => QuantFormat::Q5_K,
                    infernix_core::DType::Q6_K => QuantFormat::Q6_K,
                    infernix_core::DType::Q2_K => QuantFormat::Q2_K,
                    infernix_core::DType::Q3_K => QuantFormat::Q3_K,
                    infernix_core::DType::Q8_0 => QuantFormat::Q8_0,
                    infernix_core::DType::Q8_1 => QuantFormat::Q8_1,
                    infernix_core::DType::Q4_0 => QuantFormat::Q4_0,
                    infernix_core::DType::Q4_1 => QuantFormat::Q4_1,
                    infernix_core::DType::Q5_0 => QuantFormat::Q5_0,
                    infernix_core::DType::Q5_1 => QuantFormat::Q5_1,
                    infernix_core::DType::IQ2_XXS => QuantFormat::IQ2_XXS,
                    infernix_core::DType::IQ2_XS => QuantFormat::IQ2_XS,
                    infernix_core::DType::IQ3_XXS => QuantFormat::IQ3_XXS,
                    infernix_core::DType::IQ1_S => QuantFormat::IQ1_S,
                    infernix_core::DType::IQ4_NL => QuantFormat::IQ4_NL,
                    infernix_core::DType::IQ3_S => QuantFormat::IQ3_S,
                    infernix_core::DType::IQ2_S => QuantFormat::IQ2_S,
                    infernix_core::DType::IQ4_XS => QuantFormat::IQ4_XS,
                    infernix_core::DType::F32 => QuantFormat::F32,
                    infernix_core::DType::F16 => QuantFormat::F16,
                    infernix_core::DType::Bf16 => QuantFormat::BF16,
                    infernix_core::DType::F8E4M3 => QuantFormat::FP8_E4M3,
                    infernix_core::DType::I8 | infernix_core::DType::U8 => QuantFormat::I8,
                    infernix_core::DType::I16 => QuantFormat::I16,
                    infernix_core::DType::I32 => QuantFormat::I32,
                    infernix_core::DType::Q4_0X86 => QuantFormat::Q4_0X86,
                    infernix_core::DType::Q4KM => QuantFormat::Q4KM,
                    infernix_core::DType::Q5KM => QuantFormat::Q5KM,
                    _ => QuantFormat::F32,
                };
                needed_formats.insert(fmt);
                *format_counts.entry(format!("{:?}", fmt)).or_insert(0) += 1;
            }
        }
        tracing::debug!("Format detection:");
        for (fmt, count) in &format_counts {
            tracing::debug!("  {}: {} tensors", fmt, count);
        }
        // Any tensor format that load_quant re-quantizes to Q5_0 must also
        // pull in the Q5_0 kernels — even if no native Q5_0 tensor exists.
        // Without this, TinyLlama Q2_K_M (Q2_K+Q3_K) loaded its weights as
        // Q5_0 but the GEMV kernel module was never compiled → runtime
        // "gemv_fused_qkv_q5_0 not loaded" error.
        let needs_q5_0_fallback =
               needed_formats.contains(&QuantFormat::Q2_K)
            || needed_formats.contains(&QuantFormat::Q3_K)
            || needed_formats.contains(&QuantFormat::Q5_K)
            || needed_formats.contains(&QuantFormat::Q4_0)
            || needed_formats.contains(&QuantFormat::Q4_1)
            || needed_formats.contains(&QuantFormat::Q5_1);
        if needs_q5_0_fallback {
            needed_formats.insert(QuantFormat::Q5_0);
        }
        load_standard_kernels_for_formats(&ctx, &needed_formats)
            .map_err(|e| InfernixError::BackendError(format!("Kernel load: {}", e)))?;

        // ── Read model metadata ──
        let arch = gguf.architecture().to_string();
        // Reject arches with structural differences our forward() does NOT yet
        // implement — mirrors llama.cpp's per-arch build_arch_graph dispatch. The
        // ERROR (instead of an arcane "Tensor not found") tells the user exactly
        // why and which phase the support lands in.
        let unsupported: Option<(&str, &str)> = match arch.as_str() {
            // Qwen3.5/3.6 MoE = gated-DeltaNet linear-attn + multi-section RoPE
            // (ggml_rope_multi) + sigmoid-gated MoE shared experts + MTP/NextN.
            // attn_post_norm replaces ffn_norm. See src/models/qwen35moe.cpp.
            "qwen35moe" | "qwen3next" | "qwen3vlmoe" => Some(("Phase 9",
                "gated DeltaNet linear-attention + multi-section RoPE + MoE shared experts + MTP/NextN heads")),
            // DeepSeek-V2/V3 use MLA (multi-head latent attention) — separate kernel.
            "deepseek2" | "deepseek3" | "deepseek2ocr" | "deepseek32" => Some(("Phase 9",
                "Multi-head Latent Attention (MLA) + MoE shared experts + routing scale")),
            // Pure recurrent (RWKV / Mamba1 / RecurrentGemma / Jamba / Plamo2 / etc.)
            // Need separate state-only forward path.
            "mamba" | "mamba2" | "jamba" | "rwkv6" | "rwkv7" | "rwkv6qwen2" | "arwkv7"
            | "recurrent_gemma" | "plamo2" | "plamo3" | "zamba" | "bamba" | "lfm2"
            | "delta-net-base" | "kimi-linear" => Some(("Phase 9",
                "pure recurrent / linear-attention forward — needs state-only path")),
            // BERT/T5/embeddings family use a different graph entirely.
            "bert" | "modern-bert" | "nomic-bert" | "nomic-bert-moe" | "neo-bert"
            | "jina-bert-v2" | "jina-bert-v3" | "eurobert" | "gemma-embedding"
            | "t5" | "t5encoder" | "llama-embed" => Some(("Phase 9",
                "encoder/embedding graph — separate forward path")),
            // Multimodal arches (vision/audio): require CLIP + mmproj + special tensors.
            "qwen2vl" | "qwen3vl" | "deepseek2ocr" | "cogvlm" | "chameleon" | "minicpm3"
            | "paddleocr" | "wavtokenizer-dec" | "hunyuan-vl" => Some(("Phase 10",
                "multimodal vision/audio encoder + projector")),
            _ => None,
        };
        if let Some((phase, reason)) = unsupported {
            return Err(InfernixError::BackendError(format!(
                "arch '{arch}' not yet supported ({phase}): {reason}. \
                 Track in T-Arch (#5). For a list of supported arches, see [arch] log lines."
            )));
        }
        // Build per-arch behavior flags — mirrors llama.cpp's per-arch hparams +
        // build_arch_graph dispatch. One forward() handles all arches via this.
        let arch_variant = ArchVariant::from_arch(&arch, gguf);
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            eprintln!("[arch] {} → variant: moe_norm_w={} qk_norm_per_head={} qk_norm_post_rope={} \
                       embed_scale={:.2} sliding_window={} sandwich_norm=[{},{}] softcap=[{:.1},{:.1}]",
                arch,
                arch_variant.moe_normalize_weights,
                arch_variant.qk_norm_per_head,
                arch_variant.qk_norm_post_rope,
                arch_variant.embed_scale,
                arch_variant.sliding_window,
                arch_variant.use_post_attn_norm,
                arch_variant.use_post_ffn_norm,
                arch_variant.attn_softcap,
                arch_variant.final_logit_softcap);
        }

        // ── Model-conditional kernel loading ──
        //
        // Don't NVRTC-compile kernels the loaded model will never call.
        // The shared kernels (rope, flash_attn, gemv_*) are loaded in
        // KernelDispatch::load_for_formats above; this block adds the
        // arch-specific extras strictly on demand.
        //
        // Skipping these saves ~200-400 ms of NVRTC compile time per
        // unused feature, and surfaces a [kernel] arch-gated log line so
        // the user sees exactly which extras the loaded model triggered.
        let mut arch_gated_loaded: Vec<&'static str> = Vec::new();
        let mut arch_gated_skipped: Vec<&'static str> = Vec::new();
        // Phi3 longrope: separate PTX module, only if the arch declares it.
        if arch_variant.rope_long_factors {
            if !ctx.has_module("rope_longrope") {
                ctx.load_ptx("rope_longrope",
                    infernix_tensor::cuda::ROPE_LONGROPE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("rope_longrope: {e}")))?;
            }
            arch_gated_loaded.push("rope_longrope");
        } else {
            arch_gated_skipped.push("rope_longrope");
        }
        // Gemma2 attention softcap: separate PTX module, only if cap > 0.
        if arch_variant.attn_softcap > 0.0 {
            if !ctx.has_module("graph_attn_softcap") {
                ctx.load_ptx("graph_attn_softcap",
                    infernix_tensor::cuda::GRAPH_ATTN_SOFTCAP_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_attn_softcap: {e}")))?;
            }
            arch_gated_loaded.push("graph_attn_softcap");
        } else {
            arch_gated_skipped.push("graph_attn_softcap");
        }
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            eprintln!("[kernel] arch-gated for '{}': loaded={:?} skipped={:?}",
                arch, arch_gated_loaded, arch_gated_skipped);
        }

        // Optional resolver-probe: dry-load each kernel with a fallback chain
        // so users can SEE which path each one took for this model, even if
        // the model never calls them at runtime. Set INFERNIX_PROBE_RESOLVER=1.
        if std::env::var("INFERNIX_PROBE_RESOLVER").is_ok() {
            let probes: &[(&str, &[(&str, &str)])] = &[
                ("scale_inplace_f32", &[
                    ("elementwise_scale_inplace",
                        infernix_tensor::cuda::ELEMENTWISE_SCALE_INPLACE_SHARD),
                    ("elementwise", infernix_tensor::cuda::ELEMENTWISE_KERNEL),
                ]),
                ("softcap_inplace_f32", &[
                    ("elementwise_softcap_inplace",
                        infernix_tensor::cuda::ELEMENTWISE_SOFTCAP_INPLACE_SHARD),
                    ("elementwise", infernix_tensor::cuda::ELEMENTWISE_KERNEL),
                ]),
                ("add_into_split_f32", &[
                    ("elementwise_add_into_split",
                        infernix_tensor::cuda::ELEMENTWISE_ADD_INTO_SPLIT_SHARD),
                    ("elementwise", infernix_tensor::cuda::ELEMENTWISE_KERNEL),
                ]),
            ];
            eprintln!("[kernel] PROBE_RESOLVER (showing chain choices for {} registered kernels):",
                probes.len());
            for (kn, chain) in probes {
                match ctx.try_load_kernel(kn, chain) {
                    Ok(m) => eprintln!("[kernel]   {} → {}", kn, m),
                    Err(e) => eprintln!("[kernel]   {} → ERR: {}", kn, e),
                }
            }
        }
        let num_layers = gguf.get_usize(&format!("{}.block_count", arch))
            .or_else(|| gguf.get_usize("general.block_count"))
            .unwrap_or(32);
        let hidden_dim = gguf.get_usize(&format!("{}.embedding_length", arch))
            .or_else(|| gguf.get_usize("general.embedding_length"))
            .unwrap_or(896);
        let intermediate_dim = gguf.get_usize(&format!("{}.feed_forward_length", arch))
            .or_else(|| gguf.get_usize("general.feed_forward_length"))
            .unwrap_or(4864);
        let num_heads = gguf.get_usize(&format!("{}.attention.head_count", arch))
            .or_else(|| gguf.get_usize("general.attention.head_count"))
            .unwrap_or(14);
        let num_kv_heads = gguf.get_usize(&format!("{}.attention.head_count_kv", arch))
            .or_else(|| gguf.get_usize("general.attention.head_count_kv"))
            .unwrap_or(2);
        let head_dim = hidden_dim / num_heads;

        let vocab = gguf.vocab_size();
        let kv_dim = num_kv_heads * head_dim;
        let rope_theta = gguf.get_f32(&format!("{}.rope.freq_base", arch))
            .or_else(|| gguf.get_f32("general.rope.freq_base"))
            .unwrap_or(10000.0);

        // MoE metadata (0 = dense model)
        let n_expert = gguf.get_usize(&format!("{}.expert_count", arch)).unwrap_or(0);
        let n_expert_used = gguf.get_usize(&format!("{}.expert_used_count", arch)).unwrap_or(0);

        // SSM (Mamba2) metadata — present for falcon-h1/mamba2 hybrids
        let ssm_d_conv = gguf.get_usize(&format!("{}.ssm.conv_kernel", arch)).unwrap_or(0);
        let ssm_d_inner = gguf.get_usize(&format!("{}.ssm.inner_size", arch)).unwrap_or(0);
        let ssm_d_state = gguf.get_usize(&format!("{}.ssm.state_size", arch)).unwrap_or(0);
        let ssm_n_head = gguf.get_usize(&format!("{}.ssm.time_step_rank", arch)).unwrap_or(0);
        let ssm_n_group = gguf.get_usize(&format!("{}.ssm.group_count", arch)).unwrap_or(1);

        let spec = ModelSpec {
            architecture: arch.clone(),
            num_layers,
            hidden_size: hidden_dim,
            intermediate_size: intermediate_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size: vocab,
            context_length: gguf.context_length(),
            rope_theta,
            num_experts: n_expert,
            num_active_experts: n_expert_used,
            ..Default::default()
        };

        tracing::debug!("[SPEC] arch={} layers={} hidden={} inter={} heads={} kv_heads={} head_dim={} vocab={} rope_theta={}",
            arch, num_layers, hidden_dim, intermediate_dim, num_heads, num_kv_heads, head_dim, vocab, rope_theta);
        for tn in ["token_embd.weight", "output.weight", "blk.0.ffn_down.weight", "blk.0.attn_v.weight"] {
            if let Some(t) = gguf.tensors.get(tn) {
                tracing::debug!("[SPEC] {} dtype={:?} shape={:?}", tn, t.dtype, t.shape);
            }
        }

        // ── Load global weights ──
        // Convert f32 → f16 for 2x VRAM savings (544MB → 272MB each)
        let embed_tokens = {
            let data = gguf.load_tensor_f32("token_embd.weight")
                .or_else(|_| gguf.load_tensor_f32("model.embed_tokens.weight"))
                .map_err(|e| InfernixError::BackendError(format!("No embedding: {}", e)))?;
            let data_f16: Vec<half::f16> = data.iter().map(|&x| half::f16::from_f32(x)).collect();
            ctx.host_to_device_f16(&data_f16).map_err(|e| InfernixError::BackendError(e))?
        };

        let (lm_head, is_tied) = {
            match gguf.load_tensor_f32("output.weight") {
                Ok(data) => {
                    let data_f16: Vec<half::f16> = data.iter().map(|&x| half::f16::from_f32(x)).collect();
                    let buf = ctx.host_to_device_f16(&data_f16).map_err(|e| InfernixError::BackendError(e))?;
                    (buf, false)
                }
                Err(_) => {
                    // Tied embeddings — lm_head shares the SAME buffer as embed_tokens
                    // (for tied models, output.weight doesn't exist; lm_head = embed^T)
                    // We use embed_tokens directly as lm_head to save 272MB VRAM
                    (embed_tokens.clone(), true)
                }
            }
        };

        // Quantize LM head to Q5_0 for 2.9x bandwidth reduction (272MB → 93.6MB)
        // This is the single biggest optimization — LM head is 55% of all weight reads
        let lm_head_q50_buf = {
            // Load f32 data for quantization (either from output.weight or token_embd)
            let f32_data = gguf.load_tensor_f32("output.weight")
                .or_else(|_| gguf.load_tensor_f32("token_embd.weight"))
                .unwrap_or_default();
            if f32_data.len() == vocab * hidden_dim {
                let q50_data = Self::quantize_f32_to_q5_0(&f32_data);
                let q50_blocks = hidden_dim / 32;
                let buf = ctx.host_to_device_u8(&q50_data).map_err(|e| InfernixError::BackendError(e))?;
                tracing::debug!("LM head Q5_0: {}x{}, {} blocks/row, {:.1} MB", vocab, hidden_dim, q50_blocks, q50_data.len() as f64 / 1e6);
                Some((buf, q50_blocks))
            } else {
                tracing::debug!("LM head Q5_0: SKIP (could not load f32 data)");
                None
            }
        };

        tracing::debug!("LM head: {}x{} f16{}", vocab, hidden_dim, if is_tied { " (tied)" } else { "" });

        // ── MITM: VRAM Budget Tracking ──
        let embed_vram = vocab * hidden_dim * 2;  // f16 = 2 bytes/element
        let lm_head_vram = if is_tied { 0 } else { vocab * hidden_dim * 2 };
        let mut total_weight_vram = embed_vram + lm_head_vram;
        tracing::debug!("[VRAM] Embed: {:.1} MB (f16)", embed_vram as f64 / 1e6);
        tracing::debug!("[VRAM] LM head: {:.1} MB (f16{})", lm_head_vram as f64 / 1e6, if is_tied { ", tied=shared" } else { "" });

        let norm = match gguf.load_tensor_f32("output_norm.weight") {
            Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
            Err(_) => match gguf.load_tensor_f32("model.norm.weight") {
                Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
                Err(_) => ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?,
            }
        };

        // ── Load per-layer weights ──
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("blk.{}", i);
            let attn_norm = {
                let data = gguf.load_tensor_f32(&format!("{}.attn_norm.weight", p))?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };
            let ffn_norm = {
                // falcon-h1 stores this tensor WITHOUT the ".weight" suffix
                let with_w = format!("{}.ffn_norm.weight", p);
                let name = if gguf.tensors.contains_key(&with_w) { with_w } else { format!("{}.ffn_norm", p) };
                let data = gguf.load_tensor_f32(&name)?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };

            let (q_proj, q_rows, q_cols, q_blocks, q_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.attn_q.weight", p))?;
            let (k_proj, k_rows, k_cols, k_blocks, k_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.attn_k.weight", p))?;
            let (v_proj, v_rows, v_cols, v_blocks, v_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.attn_v.weight", p))?;
            let (o_proj, o_rows, o_cols, o_blocks, o_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.attn_output.weight", p))?;

            // Optional QKV biases (Qwen2-style). Loaded as raw f32 vectors.
            let load_bias = |suffix: &str| -> Result<Option<CudaSlice<f32>>> {
                let name = format!("{}.{}", p, suffix);
                if gguf.tensors.contains_key(&name) {
                    let data = gguf.load_tensor_f32(&name)?;
                    Ok(Some(ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?))
                } else {
                    Ok(None)
                }
            };
            let q_bias = load_bias("attn_q.bias")?;
            let k_bias = load_bias("attn_k.bias")?;
            let v_bias = load_bias("attn_v.bias")?;
            let q_norm = load_bias("attn_q_norm.weight")?;
            let k_norm = load_bias("attn_k_norm.weight")?;
            // Gemma2/3 sandwich norms — try both tensor-name conventions.
            // Gemma2 uses `post_attention_norm` / `post_ffw_norm`; Gemma3
            // moved to `attn_post_norm` / `ffn_post_norm`. We accept either.
            let post_attn_norm = load_bias("post_attention_norm.weight")
                .or_else(|_| load_bias("attn_post_norm.weight"))?;
            let post_ffn_norm = load_bias("post_ffw_norm.weight")
                .or_else(|_| load_bias("ffn_post_norm.weight"))?;

            // Mamba2 mixer (falcon-h1 hybrid): present when ssm_in exists.
            let mamba = if gguf.tensors.contains_key(&format!("{}.ssm_in.weight", p)) {
                if ssm_d_conv == 0 || ssm_d_inner == 0 || ssm_d_state == 0 || ssm_n_head == 0 {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{arch}: ssm tensors present but ssm.* metadata incomplete \
                         (conv={ssm_d_conv} inner={ssm_d_inner} state={ssm_d_state} heads={ssm_n_head})"
                    )));
                }
                let conv_dim = ssm_d_inner + 2 * ssm_n_group * ssm_d_state;
                let d_in_proj = 2 * ssm_d_inner + 2 * ssm_n_group * ssm_d_state + ssm_n_head;
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_in.weight", p))?;
                if rows != d_in_proj {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{}.ssm_in rows {} != d_in_proj {}", p, rows, d_in_proj
                    )));
                }
                let ssm_in = QWeight { buf: b, rows, cols, blocks, fmt };
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_out.weight", p))?;
                let ssm_out = QWeight { buf: b, rows, cols, blocks, fmt };
                let conv_w = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_conv1d.weight", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let conv_b = {
                    let name = format!("{}.ssm_conv1d.bias", p);
                    let data = if gguf.tensors.contains_key(&name) {
                        gguf.load_tensor_f32(&name)?
                    } else {
                        vec![0.0f32; conv_dim]
                    };
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let dt_b = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_dt.bias", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let a = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_a", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let d = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_d", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let ssm_norm = {
                    let name = format!("{}.ssm_norm.weight", p);
                    if gguf.tensors.contains_key(&name) {
                        if ssm_n_group != 1 {
                            return Err(InfernixError::ModelLoadError(format!(
                                "{p}: ssm_norm with n_group={ssm_n_group} not supported yet (only n_group=1)"
                            )));
                        }
                        let data = gguf.load_tensor_f32(&name)?;
                        Some(ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?)
                    } else {
                        None
                    }
                };
                Some(MambaWeights {
                    ssm_in, ssm_out, conv_w, conv_b, dt_b, a, d, ssm_norm,
                    d_conv: ssm_d_conv,
                    d_inner: ssm_d_inner,
                    d_state: ssm_d_state,
                    n_head: ssm_n_head,
                    head_dim: ssm_d_inner / ssm_n_head,
                    n_group: ssm_n_group,
                    conv_dim,
                    d_in_proj,
                })
            } else {
                None
            };

            let moe_gate_name = format!("{}.ffn_gate_exps.weight", p);
            let ffn = if gguf.tensors.contains_key(&moe_gate_name) {
                if n_expert == 0 || n_expert_used == 0 {
                    return Err(InfernixError::ModelLoadError(format!(
                        "MoE tensors present but {arch}.expert_count/expert_used_count missing"
                    )));
                }
                let gate_inp = {
                    let data = gguf.load_tensor_f32(&format!("{}.ffn_gate_inp.weight", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let gate = Self::load_quant_3d(gguf, &ctx, &moe_gate_name, n_expert)?;
                let up   = Self::load_quant_3d(gguf, &ctx, &format!("{}.ffn_up_exps.weight", p), n_expert)?;
                let down = Self::load_quant_3d(gguf, &ctx, &format!("{}.ffn_down_exps.weight", p), n_expert)?;
                if down.rows != hidden_dim {
                    return Err(InfernixError::ModelLoadError(format!(
                        "MoE down_exps rows {} != hidden {}", down.rows, hidden_dim
                    )));
                }
                FfnKind::Moe(MoeFfn { gate_inp, n_expert, n_expert_used, gate, up, down })
            } else {
                let (gate_proj, gate_rows, gate_cols, gate_blocks, gate_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_gate.weight", p))?;
                let (up_proj, up_rows, up_cols, up_blocks, up_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_up.weight", p))?;
                let (down_proj, down_rows, down_cols, down_blocks, down_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_down.weight", p))?;
                FfnKind::Dense(DenseFfn {
                    gate: QWeight { buf: gate_proj, rows: gate_rows, cols: gate_cols, blocks: gate_blocks, fmt: gate_fmt },
                    up:   QWeight { buf: up_proj,   rows: up_rows,   cols: up_cols,   blocks: up_blocks,   fmt: up_fmt },
                    down: QWeight { buf: down_proj, rows: down_rows, cols: down_cols, blocks: down_blocks, fmt: down_fmt },
                })
            };

            if crate::mitm::enabled() {
                match &ffn {
                    FfnKind::Dense(d) => eprintln!(
                        "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | gate={:?} up={:?} down={:?}",
                        layers.len(), q_fmt, k_fmt, v_fmt, o_fmt, d.gate.fmt, d.up.fmt, d.down.fmt
                    ),
                    FfnKind::Moe(m) => eprintln!(
                        "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | MoE {}x(gate={:?} up={:?} down={:?}) top{}",
                        layers.len(), q_fmt, k_fmt, v_fmt, o_fmt, m.n_expert, m.gate.fmt, m.up.fmt, m.down.fmt, m.n_expert_used
                    ),
                }
            }
            layers.push(LayerWeights {
                attn_norm, ffn_norm,
                q_proj, q_rows, q_cols, q_blocks, q_fmt,
                k_proj, k_rows, k_cols, k_blocks, k_fmt,
                v_proj, v_rows, v_cols, v_blocks, v_fmt,
                o_proj, o_rows, o_cols, o_blocks, o_fmt,
                q_bias, k_bias, v_bias,
                q_norm, k_norm,
                post_attn_norm, post_ffn_norm,
                mamba,
                ffn,
            });
        }

        // ── Pre-allocate scratch buffers ──
        // FFN width from the layers actually loaded (MoE expert n_ff can differ
        // from the metadata feed_forward_length).
        let max_inter = layers.iter().map(|l| match &l.ffn {
            FfnKind::Dense(d) => d.gate.rows.max(d.up.rows),
            FfnKind::Moe(m) => m.gate.rows.max(m.up.rows),
        }).max().unwrap_or(intermediate_dim).max(intermediate_dim);
        // Context size — drives KV cache allocation, which dominates non-weight
        // VRAM on MoE / large models (OLMoE at 4096 = 1 GB KV alone).
        //
        // Precedence:
        //   1. `INFERNIX_CTX_SIZE` env var (set by `-c` CLI flag in main.rs)
        //   2. GGUF `context_length` metadata (model's trained context)
        //   3. Tiny safety floor of 512 — covers prefill+a few generated tokens.
        //
        // No more 4096 hardcoded floor. The previous WP-07 fix paved over an
        // out-of-range KV access; the proper guard is `WP-05` which now blocks
        // any forward at `pos >= max_seq_len` with a clear error, so we no
        // longer need to silently over-allocate. Letting users pass `-c 1024`
        // saves 75% of the KV cache for short-context workloads on OLMoE etc.
        let gguf_ctx = gguf.context_length();
        let env_ctx  = std::env::var("INFERNIX_CTX_SIZE").ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0);
        // 512 floor is just a sanity rail — anything smaller wouldn't even
        // fit a typical system prompt + a generation.
        let max_seq_len = env_ctx.unwrap_or(gguf_ctx).max(512);
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            let kv_mb = num_layers * max_seq_len * kv_dim * 4 * 2 / (1024*1024);
            eprintln!("[kv] max_seq_len = {} (gguf={}, env={:?}) — KV cache {} MB across {} layers",
                max_seq_len, gguf_ctx, env_ctx, kv_mb, num_layers);
            // Surface the suggestion whenever KV cache crosses ~250 MB on default
            // settings. The 1 GB OLMoE case sat under the old `gguf_ctx>4096`
            // guard and never got hinted at — fix that by hinting on raw KV size.
            if env_ctx.is_none() && kv_mb >= 256 {
                let suggested = (max_seq_len / 4).max(512);
                let new_mb = num_layers * suggested * kv_dim * 4 * 2 / (1024*1024);
                eprintln!("[kv] hint: pass `-c {}` to shrink KV cache from {} MB to {} MB",
                    suggested, kv_mb, new_mb);
            }
        }

        let embed_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let hidden_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let scratch = ctx.alloc_f32(hidden_dim.max(max_inter)).map_err(|e| InfernixError::BackendError(e))?;
        let logits_buf = ctx.alloc_f32(vocab).map_err(|e| InfernixError::BackendError(e))?;
        let q_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let k_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let v_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let gate_buf = ctx.alloc_f32(max_inter).map_err(|e| InfernixError::BackendError(e))?;
        let up_buf = ctx.alloc_f32(max_inter).map_err(|e| InfernixError::BackendError(e))?;
        // P2.2 batched n=2 spec-decode scratch. hidden_buf_t1 carries token 1
        // through the layers; scratch_n2 packs both tokens' FFN-norm inputs
        // and FFN-down outputs; gate_buf_n2 holds the fused gate+up output.
        let hidden_buf_t1 = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let scratch_n2 = ctx.alloc_f32(2 * hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let gate_buf_n2 = ctx.alloc_f32(2 * max_inter).map_err(|e| InfernixError::BackendError(e))?;
        // Q8_1 pre-quant activation scratch — 36 bytes per 32-weight block.
        // Sized for the LARGEST projection input (FFN intermediate ≥ hidden,
        // include MoE intermediate too). Rounded up to a multiple of 32 so
        // every GEMV path can use it without checking length.
        if !ctx.has_module("quantize_q8_1") {
            ctx.load_ptx("quantize_q8_1", infernix_tensor::cuda::QUANTIZE_Q8_1_KERNEL)
                .map_err(|e| InfernixError::BackendError(format!("quantize_q8_1 module: {e}")))?;
        }
        // Q4_K mmvq kernel — opt-in path (env INFERNIX_USE_MMVQ=1) for now.
        // Loaded unconditionally so the dispatch in gpu_gemv can flip cleanly.
        if !ctx.has_module("gemv_q4k_mmvq") {
            ctx.load_ptx("gemv_q4k_mmvq", infernix_tensor::cuda::GEMV_Q4K_MMVQ_KERNEL)
                .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq module: {e}")))?;
        }
        let q8_1_cols = ((hidden_dim.max(max_inter) + 31) / 32) * 32;
        let q8_1_row_bytes = (q8_1_cols / 32) * 36;
        // Allocate space for N=2 rows so the ncols_dst=2 mmvq path can pack 2
        // activations into the same buffer. Single-col mmvq uses only row 0.
        const MAX_DRAFT_N: usize = 2;
        let q8_1_bytes = q8_1_row_bytes * MAX_DRAFT_N;
        let q8_1_act_buf = std::cell::UnsafeCell::new(
            ctx.alloc_u8(q8_1_bytes).map_err(|e| InfernixError::BackendError(e))?
        );
        let pos_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        let argmax_out_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        // Two-pass argmax: ARGMAX_NPARTS partials (one {val,idx} per pass-1 block).
        let argmax_part_val = ctx.alloc_f32(ARGMAX_NPARTS).map_err(|e| InfernixError::BackendError(e))?;
        let argmax_part_idx = ctx.alloc_i32(ARGMAX_NPARTS).map_err(|e| InfernixError::BackendError(e))?;

        // MoE scratch (only when the model routes experts)
        let any_moe = layers.iter().any(|l| matches!(l.ffn, FfnKind::Moe(_)));
        let (moe_logits_buf, moe_ids_buf, moe_w_buf, moe_eout_buf, moe_acc_buf) = if any_moe {
            (
                Some(ctx.alloc_f32(n_expert).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_i32(n_expert_used).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(n_expert_used).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?),
            )
        } else {
            (None, None, None, None, None)
        };

        // Mamba2 recurrent state + scratch (only for SSM/hybrid models).
        // alloc_f32 zero-fills, so states start clean; forward(pos==0) re-zeros.
        let mut conv_state = Vec::new();
        let mut ssm_state = Vec::new();
        let any_mamba = layers.iter().any(|l| l.mamba.is_some());
        let (mamba_xin_buf, mamba_zx_buf, mamba_xc_buf, mamba_y_buf, mamba_o_buf) = if any_mamba {
            if !ctx.has_module("mamba") {
                ctx.load_ptx("mamba", infernix_tensor::cuda::MAMBA_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("mamba kernels: {e}")))?;
            }
            let (mut max_zx, mut max_xc, mut max_y) = (0usize, 0usize, 0usize);
            for l in &layers {
                if let Some(mb) = &l.mamba {
                    conv_state.push(ctx.alloc_f32(mb.conv_dim * (mb.d_conv - 1))
                        .map_err(|e| InfernixError::BackendError(e))?);
                    ssm_state.push(ctx.alloc_f32(mb.n_head * mb.head_dim * mb.d_state)
                        .map_err(|e| InfernixError::BackendError(e))?);
                    max_zx = max_zx.max(mb.d_in_proj);
                    max_xc = max_xc.max(mb.conv_dim);
                    max_y = max_y.max(mb.d_inner);
                } else {
                    // keep per-layer indexing aligned
                    conv_state.push(ctx.alloc_f32(1).map_err(|e| InfernixError::BackendError(e))?);
                    ssm_state.push(ctx.alloc_f32(1).map_err(|e| InfernixError::BackendError(e))?);
                }
            }
            (
                Some(ctx.alloc_f32(hidden_dim.max(max_inter)).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(max_zx).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(max_xc).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(max_y).map_err(|e| InfernixError::BackendError(e))?),
                Some(ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?),
            )
        } else {
            (None, None, None, None, None)
        };

        // KV cache — pick f32 (default, bit-for-bit baseline) vs f16 (2× shrink).
        // Toggle: `INFERNIX_KV_F16=1`. Both paths use the SAME forward graph
        // capture, just different store/attn kernels (see gpu_*_f16 helpers).
        let kv_f16 = std::env::var("INFERNIX_KV_F16").ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let cache_per_layer = max_seq_len * kv_dim;
        let mut k_cache: Vec<CudaSlice<f32>> = Vec::new();
        let mut v_cache: Vec<CudaSlice<f32>> = Vec::new();
        let mut k_cache_f16: Vec<CudaSlice<half::f16>> = Vec::new();
        let mut v_cache_f16: Vec<CudaSlice<half::f16>> = Vec::new();
        if kv_f16 {
            // Load the f16 kernel modules upfront so the dispatch sites don't
            // pay the load cost mid-decode.
            if !ctx.has_module("graph_cache_f16") {
                ctx.load_ptx("graph_cache_f16", infernix_tensor::cuda::GRAPH_STORE_CACHE_F16_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_cache_f16: {e}")))?;
            }
            if !ctx.has_module("fused_rope_store_f16") {
                ctx.load_ptx("fused_rope_store_f16", infernix_tensor::cuda::FUSED_ROPE_STORE_F16_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("fused_rope_store_f16: {e}")))?;
            }
            if !ctx.has_module("graph_attn_f16") {
                ctx.load_ptx("graph_attn_f16", infernix_tensor::cuda::GRAPH_ATTN_DECODE_F16_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_attn_f16: {e}")))?;
            }
            k_cache_f16.reserve(num_layers);
            v_cache_f16.reserve(num_layers);
            for _ in 0..num_layers {
                // alloc_zeros for half::f16 — uses cudarc's generic typed alloc.
                k_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(cache_per_layer)
                    .map_err(|e| InfernixError::BackendError(format!("kv_f16 alloc: {e}")))?);
                v_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(cache_per_layer)
                    .map_err(|e| InfernixError::BackendError(format!("kv_f16 alloc: {e}")))?);
            }
            if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
                let kv_mb = num_layers * cache_per_layer * 2 * 2 / (1024*1024);
                eprintln!("[kv] f16 KV cache enabled — {} MB across {} layers (50% smaller than f32)",
                    kv_mb, num_layers);
            }
        } else {
            k_cache.reserve(num_layers);
            v_cache.reserve(num_layers);
            for _ in 0..num_layers {
                k_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
                v_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
            }
        }

        // ── MITM: Total VRAM Budget ──
        let kv_vram = 2 * num_layers * cache_per_layer * 4; // 2 caches * layers * elements * f32
        let scratch_vram = (hidden_dim + hidden_dim + hidden_dim.max(max_inter) + vocab + hidden_dim + kv_dim + kv_dim + max_inter + max_inter + 1 + 1) * 4;
        let layer_norms_vram = num_layers * hidden_dim * 4 * 2; // attn_norm + ffn_norm per layer

        tracing::debug!("[VRAM] ════════════════════════════════════════");
        tracing::debug!("[VRAM] EMBEDDINGS (f16):    {:.1} MB", embed_vram as f64 / 1e6);
        tracing::debug!("[VRAM] LM HEAD (f16):       {:.1} MB{}", lm_head_vram as f64 / 1e6, if is_tied { " (tied)" } else { "" });
        tracing::debug!("[VRAM] Layer norms:         {:.1} MB", layer_norms_vram as f64 / 1e6);
        tracing::debug!("[VRAM] KV cache (f32):      {:.1} MB", kv_vram as f64 / 1e6);
        tracing::debug!("[VRAM] Scratch bufs:        {:.1} MB", scratch_vram as f64 / 1e6);
        tracing::debug!("[VRAM] ────────────────────────────────────");
        tracing::debug!("[VRAM] TOTAL (no weights):  {:.1} MB", (embed_vram + lm_head_vram + layer_norms_vram + kv_vram + scratch_vram) as f64 / 1e6);
        tracing::debug!("[VRAM] ════════════════════════════════════════");

        let (lm_head_q50, lm_head_blocks) = match lm_head_q50_buf {
            Some((buf, blocks)) => (Some(buf), blocks),
            None => (None, 0),
        };

        Ok(Self {
            ctx, embed_tokens, lm_head, lm_head_q50, lm_head_rows: vocab, lm_head_cols: hidden_dim, lm_head_blocks,
            norm, layers,
            embed_buf, hidden_buf, scratch, logits_buf, q_buf, k_buf, v_buf, gate_buf, up_buf,
            hidden_buf_t1, scratch_n2, gate_buf_n2,
            q8_1_act_buf,
            pos_buf, argmax_out_buf, argmax_part_val, argmax_part_idx,
            moe_logits_buf, moe_ids_buf, moe_w_buf, moe_eout_buf, moe_acc_buf,
            conv_state, ssm_state,
            mamba_xin_buf, mamba_zx_buf, mamba_xc_buf, mamba_y_buf, mamba_o_buf,
            k_cache, v_cache, k_cache_f16, v_cache_f16, kv_f16, kv_dim, max_seq_len,
            spec, total_tokens: 0, total_time_ms: 0.0,
            flags: EngineFlags::default(), debug: false,
            arch_variant,
            decode_graph: None, graph_captured: false,
        })
    }

    /// Load a quantized weight tensor with format detection and re-quantization if needed.
    fn load_quant(gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str) -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
        let fmt = detect_ffn_format(gguf, name);
        let bytes = gguf.tensor_bytes(name)?.to_vec();
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        let (rows, cols) = if shape.len() >= 2 { (shape[1], shape[0]) } else { (1, bytes.len()) };
        let n_elements = rows * cols;

        // DEBUG: force a tensor to full-f32 (no Q8 activation quant) to isolate
        // precision vs structural bugs. INFERNIX_F32_DOWN affects ffn_down.
        if std::env::var("INFERNIX_F32_DOWN").is_ok() && name.contains("blk.2.ffn_down") {
            let f32_data = Self::dequant_to_f32(&bytes, n_elements, fmt);
            let raw: Vec<u8> = f32_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dev = ctx.host_to_device_u8(&raw).map_err(|e| InfernixError::BackendError(e))?;
            return Ok((dev, rows, cols, 1, FfnFormat::F32));
        }
        let wpb = weights_per_block(fmt);
        // blocks PER ROW, not total — kernel uses row_off = row * blocks * block_size
        let blocks = if wpb > 0 { cols / wpb } else { 1 };

        // Check kernel compatibility.
        //
        // Only Q4_K has a native GPU kernel that reads K-quant 144-byte
        // blocks correctly. Q5_K (176 B), Q2_K (84 B), and Q3_K (110 B) have
        // DIFFERENT block layouts — feeding them to the Q4_K kernel produces
        // garbage outputs (this was the TinyLlama "给给给给" bug). Until
        // their native kernels land, route through the dequant→Q5_0 fallback.
        let compatible = match fmt {
            FfnFormat::Q4_K => cols % 256 == 0,
            FfnFormat::Q6_K => cols % 256 == 0, // native Q6_K path (dot_q6k)
            FfnFormat::Q8_0 => cols % 32 == 0,
            FfnFormat::Q5_0 => cols % 32 == 0,
            FfnFormat::F32 => true,
            // Re-quantize at load via dequant_to_f32 → quantize_f32_to_q5_0.
            FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K
            | FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 => false,
        };

        if !compatible {
            // Dequant straight to F32 — Q5_0 re-quant was losing 2 more bits
            // on top of an already-2-or-3-bit Q-quant and producing gibberish
            // on small models (TinyLlama 1.1B Q2_K_M). F32 storage doubles the
            // VRAM for these tensors but PRESERVES every bit recovered from
            // the dequant port we just did. The f32 GEMV path
            // (gemv_f32_base / gpu_gemv_f32) runs on them as-is.
            let f32_data = Self::dequant_to_f32(&bytes, n_elements, fmt);
            tracing::debug!("{}x{} {:?}→F32 dequantized ({} MB)", rows, cols, fmt, f32_data.len() * 4 / (1024*1024));
            let raw: Vec<u8> = f32_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dev = ctx.host_to_device_u8(&raw).map_err(|e| InfernixError::BackendError(e))?;
            Ok((dev, rows, cols, 1, FfnFormat::F32))
        } else {
            let dev = ctx.host_to_device_u8(&bytes).map_err(|e| InfernixError::BackendError(e))?;
            Ok((dev, rows, cols, blocks, fmt))
        }
    }

    /// Load a 3D expert-batched MoE tensor ([cols, rows, n_expert] in GGUF shape
    /// order) as one contiguous device buffer. Only 256-weight superblock formats
    /// (Q4_K/Q6_K — the bigrows kernel's formats) are supported; expert slabs are
    /// addressed at runtime via `expert_stride` from a device-side id buffer.
    fn load_quant_3d(gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str, n_expert: usize) -> Result<QWeight3D> {
        let fmt = detect_ffn_format(gguf, name);
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        if shape.len() != 3 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: expected 3D expert tensor, got shape {shape:?}"
            )));
        }
        let (cols, rows, ne) = (shape[0], shape[1], shape[2]);
        if ne != n_expert {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: expert dim {ne} != expert_count {n_expert}"
            )));
        }
        let block_bytes = match fmt {
            FfnFormat::Q4_K => 144usize,
            FfnFormat::Q6_K => 210usize,
            other => {
                return Err(InfernixError::ModelLoadError(format!(
                    "{name}: MoE expert format {other:?} not supported yet (need Q4_K/Q6_K)"
                )));
            }
        };
        if cols % 256 != 0 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: cols {cols} not a multiple of 256"
            )));
        }
        let blocks = cols / 256;
        let expert_stride = (rows * blocks * block_bytes) as u64;
        let bytes = gguf.tensor_bytes(name)?.to_vec();
        if expert_stride * n_expert as u64 != bytes.len() as u64 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: size {} != stride {expert_stride} x {n_expert} experts",
                bytes.len()
            )));
        }
        let buf = ctx.host_to_device_u8(&bytes).map_err(|e| InfernixError::BackendError(e))?;
        Ok(QWeight3D { buf, rows, cols, blocks, fmt, expert_stride })
    }

    // ═══════════════════════════════════════════════════════════
    // FORWARD PASS — SIMPLE SEQUENTIAL, NO GRAPH, NO STREAM SWAP
    // ═══════════════════════════════════════════════════════════

    /// Forward pass — simple sequential kernel launches on default stream.
    /// No graph capture, no stream swaps, no inline debug syncs.
    pub fn forward(&mut self, pos: usize) -> Result<()> {
        let fwd_start = std::time::Instant::now();

        // Upload pos to GPU
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;

        // New sequence → clear Mamba recurrent states (prefill always goes
        // through here; the decode graph never sees pos 0).
        if pos == 0 && !self.conv_state.is_empty() {
            for cs in self.conv_state.iter_mut() {
                self.ctx.stream.memset_zeros(cs)
                    .map_err(|e| InfernixError::BackendError(format!("memset conv_state: {e}")))?;
            }
            for ss in self.ssm_state.iter_mut() {
                self.ctx.stream.memset_zeros(ss)
                    .map_err(|e| InfernixError::BackendError(format!("memset ssm_state: {e}")))?;
            }
        }

        // Copy embed_buf to hidden_buf (caller must set embed_buf before calling)
        self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;
        // Gemma embed_scale (no-op when arch_variant.embed_scale == 1.0).
        let embed_scale = self.arch_variant.embed_scale;
        if embed_scale != 1.0 {
            let hidden_for_scale = &mut self.hidden_buf as *mut CudaSlice<f32>;
            unsafe { self.gpu_scale_inplace(&mut *hidden_for_scale, embed_scale)?; }
        }

        let ctx_ptr = &self.ctx as *const CudaContextWrapper;
        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let q_ptr = &mut self.q_buf as *mut CudaSlice<f32>;
        let k_ptr = &mut self.k_buf as *mut CudaSlice<f32>;
        let v_ptr = &mut self.v_buf as *mut CudaSlice<f32>;
        let gate_ptr = &mut self.gate_buf as *mut CudaSlice<f32>;
        let up_ptr = &mut self.up_buf as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let lm_head_ptr = &self.lm_head as *const CudaSlice<half::f16>;
        // F16 KV dispatch (same shape as forward_decode).
        let kv_f16 = self.kv_f16;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let moe_logits_ptr = self.moe_logits_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_ids_ptr = self.moe_ids_buf.as_mut().map(|b| b as *mut CudaSlice<i32>);
        let moe_w_ptr = self.moe_w_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_eout_ptr = self.moe_eout_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_acc_ptr = self.moe_acc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let conv_state_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_state_ptr = &mut self.ssm_state as *mut Vec<CudaSlice<f32>>;
        let mamba_xin_ptr = self.mamba_xin_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_zx_ptr = self.mamba_zx_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xc_ptr = self.mamba_xc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_y_ptr = self.mamba_y_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_o_ptr = self.mamba_o_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);

        let kv_dim = self.kv_dim;
        let head_dim = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let freq_base = self.spec.rope_theta;
        let hidden_dim = self.spec.hidden_size;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_start = std::time::Instant::now();
            unsafe {
                let hidden = &mut *hidden_ptr;
                let scratch = &mut *scratch_ptr;
                let q = &mut *q_ptr;
                let k = &mut *k_ptr;
                let v = &mut *v_ptr;
                let gate = &mut *gate_ptr;

                // ── ATTENTION BLOCK ──

                // [1] Pre-norm
                self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.attn_norm", layer_idx), pos);

                // [1b] Hybrid (falcon-h1): stash the norm output for the SSM
                // branch — attention overwrites scratch at [5].
                if layer.mamba.is_some() {
                    if let Some(xin) = mamba_xin_ptr {
                        self.ctx.stream.memcpy_dtod(&*scratch, &mut *xin)
                            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {e}")))?;
                    }
                }

                // [2 + 2b] QKV projections + biases — fused on the Q5_0 path
                // (Qwen2/2.5/3). Biases fold into the lane-0 store, so 4
                // launches collapse into 1 (saves 72 launches per token on
                // 24-layer Qwen-class models).
                if layer.q_fmt == FfnFormat::Q5_0 && layer.k_fmt == FfnFormat::Q5_0 && layer.v_fmt == FfnFormat::Q5_0
                   && layer.k_rows == layer.v_rows && layer.k_cols == layer.q_cols && layer.k_blocks == layer.v_blocks {
                    self.gpu_fused_qkv_bias(scratch, &layer.q_proj, &layer.k_proj, &layer.v_proj,
                                            q, k, v,
                                            layer.q_bias.as_ref(), layer.k_bias.as_ref(), layer.v_bias.as_ref(),
                                            layer.q_rows, layer.k_rows, layer.q_cols,
                                            layer.q_blocks, layer.k_blocks)?;
                    mitm_check!(ctx_ptr, q, &format!("layer{}.q_proj", layer_idx), pos);
                    mitm_check!(ctx_ptr, k, &format!("layer{}.k_proj", layer_idx), pos);
                    mitm_check!(ctx_ptr, v, &format!("layer{}.v_proj", layer_idx), pos);
                } else {
                    self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                    mitm_check!(ctx_ptr, q, &format!("layer{}.q_proj", layer_idx), pos);
                    self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                    mitm_check!(ctx_ptr, k, &format!("layer{}.k_proj", layer_idx), pos);
                    self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;
                    mitm_check!(ctx_ptr, v, &format!("layer{}.v_proj", layer_idx), pos);
                    // Bias adds remain separate on the non-Q5_0 path.
                    if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                    if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                    if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }
                }
                mitm_check!(ctx_ptr, q, &format!("layer{}.q_bias_added", layer_idx), pos);

                // [2c] QK-norm — dispatched on arch_variant.qk_norm_per_head:
                //   per-head (Qwen3/Qwen3-MoE): gamma is {head_dim}, broadcast
                //     across heads. n_heads slices each of head_dim are RMS-
                //     normalized independently. (src/models/qwen3.cpp:88, 97)
                //   full-vec  (OLMoE/Llama4-style): gamma is {n_embd}; whole
                //     Q (or K) vector normalized together. (src/models/olmoe.cpp:92)
                // rms_norm_f32 is in-place safe.
                let per_head = self.arch_variant.qk_norm_per_head;
                if let Some(ref qn) = layer.q_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(q_ptr as *const CudaSlice<f32>), qn, q,
                                                    num_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), qn, q)?;
                    }
                    mitm_check!(ctx_ptr, q, &format!("layer{}.q_norm", layer_idx), pos);
                }
                if let Some(ref kn) = layer.k_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(k_ptr as *const CudaSlice<f32>), kn, k,
                                                    num_kv_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(k_ptr as *const CudaSlice<f32>), kn, k)?;
                    }
                    mitm_check!(ctx_ptr, k, &format!("layer{}.k_norm", layer_idx), pos);
                }

                // [3] RoPE on Q (in-place)
                self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                mitm_check!(ctx_ptr, q, &format!("layer{}.rope_q", layer_idx), pos);

                // [4-5] KV store + [6] attention.
                //
                // F16 path uses the graph helpers (which read pos from
                // pos_buf — already set at the top of forward()). The math is
                // identical to the CPU-arg path; kv_len = pos+1 is computed
                // on-device.
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                let k_cache_f16 = &mut *k_cache_f16_ptr;
                let v_cache_f16 = &mut *v_cache_f16_ptr;
                if kv_f16 {
                    self.gpu_rope_and_store_f16(&mut k_cache_f16[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph_f16(&mut v_cache_f16[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph_f16(q,
                        &k_cache_f16[layer_idx], &v_cache_f16[layer_idx], scratch)?;
                } else {
                    self.gpu_rope_and_store(&mut k_cache[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    let offset = pos * kv_dim;
                    self.gpu_store_cache(&mut v_cache[layer_idx], v, offset, kv_dim)?;
                    let kv_len = pos + 1;
                    self.gpu_attn_decode(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, kv_len)?;
                }
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.attn_out", layer_idx), pos);

                // [6] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                mitm_check!(ctx_ptr, q, &format!("layer{}.o_proj", layer_idx), pos);

                // [6b] Mamba2 branch (falcon-h1): parallel to attention on the
                // same attn_norm output; outputs summed (attn_out += ssm_out).
                if let Some(mb) = &layer.mamba {
                    let (Some(xin), Some(zx), Some(xc), Some(yb), Some(ob)) =
                        (mamba_xin_ptr, mamba_zx_ptr, mamba_xc_ptr, mamba_y_ptr, mamba_o_ptr)
                    else {
                        return Err(InfernixError::BackendError("mamba buffers not allocated".into()));
                    };
                    let cs_vec: &mut Vec<CudaSlice<f32>> = &mut *conv_state_ptr;
                    let ss_vec: &mut Vec<CudaSlice<f32>> = &mut *ssm_state_ptr;
                    self.gpu_mamba2(mb, &*xin, &mut *zx, &mut *xc, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?;
                    self.gpu_add_into(q, &*ob)?;
                    mitm_check!(ctx_ptr, q, &format!("layer{}.attn_plus_ssm", layer_idx), pos);
                }

                // ── FFN BLOCK ──

                // [6c] Post-attn-norm — Gemma2/3 sandwich norm on the attn
                // output BEFORE it joins the residual.
                if let Some(ref pan) = layer.post_attn_norm {
                    self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), pan, q)?;
                    mitm_check!(ctx_ptr, q, &format!("layer{}.post_attn_norm", layer_idx), pos);
                }

                // [7] Fused residual + FFN norm
                self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;
                mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_residual", layer_idx), pos);
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.ffn_norm", layer_idx), pos);

                // [8] FFN: dense fused Gate+Up+SiLU*mul + Down, or MoE expert routing
                match &layer.ffn {
                    FfnKind::Dense(d) => {
                        let fused_result = self.gpu_fused_gate_up(
                            scratch, &d.gate.buf, &d.up.buf, gate,
                            d.gate.rows, d.gate.cols, d.gate.blocks,
                            d.gate.fmt, d.up.fmt,
                        );
                        if fused_result.is_ok() {
                            // Fused path: silu(gate·x) * (up·x) written to gate, then down GEMV
                            mitm_check!(ctx_ptr, gate, &format!("layer{}.fused_gate_up", layer_idx), pos);
                        } else {
                            // Fallback: separate gate + up + silu_mul (3 launches)
                            let up = &mut *up_ptr;
                            self.gpu_gemv(scratch, &d.gate.buf, gate, d.gate.rows, d.gate.cols, d.gate.blocks, d.gate.fmt)?;
                            mitm_check!(ctx_ptr, gate, &format!("layer{}.gate_proj", layer_idx), pos);
                            self.gpu_gemv(scratch, &d.up.buf, up, d.up.rows, d.up.cols, d.up.blocks, d.up.fmt)?;
                            mitm_check!(ctx_ptr, up, &format!("layer{}.up_proj", layer_idx), pos);
                            self.gpu_silu_mul(gate, up)?;
                            mitm_check!(ctx_ptr, gate, &format!("layer{}.silu_mul", layer_idx), pos);
                        }
                        if std::env::var("INFERNIX_DIM_PROBE").is_ok() {
                            let ctx: &CudaContextWrapper = &*ctx_ptr;
                            if let Ok(gv) = ctx.device_to_host(gate) {
                                let (mi, mv) = gv.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()).map(|(i, v)| (i, *v)).unwrap_or((0, 0.0));
                                eprintln!("  [GPU-PROBE] layer{} down_in argmax_col={} val={:.2}", layer_idx, mi, mv);
                            }
                        }
                        self.gpu_gemv(gate, &d.down.buf, scratch, d.down.rows, d.down.cols, d.down.blocks, d.down.fmt)?;
                        mitm_check!(ctx_ptr, scratch, &format!("layer{}.down_proj", layer_idx), pos);
                        // [9b] Gemma2/3 post-FFN-norm before residual.
                        if let Some(ref pfn) = layer.post_ffn_norm {
                            self.gpu_rms_norm_into(&*(scratch_ptr as *const CudaSlice<f32>), pfn, scratch)?;
                            mitm_check!(ctx_ptr, scratch, &format!("layer{}.post_ffn_norm", layer_idx), pos);
                        }
                        self.gpu_add_into(hidden, scratch)?;
                        mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                    }
                    FfnKind::Moe(m) => {
                        let up = &mut *up_ptr;
                        let (Some(lg), Some(ids), Some(w), Some(eo), Some(acc)) =
                            (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_eout_ptr, moe_acc_ptr)
                        else {
                            return Err(InfernixError::BackendError("MoE buffers not allocated".into()));
                        };
                        self.gpu_moe_ffn(m, scratch, gate, up,
                            &mut *lg, &mut *ids, &mut *w, &mut *eo, &mut *acc, hidden)?;
                        mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                    }
                }
                if std::env::var("INFERNIX_DIM_PROBE").is_ok() {
                    let ctx: &CudaContextWrapper = &*ctx_ptr;
                    if let Ok(hv) = ctx.device_to_host(hidden) {
                        eprintln!("  [GPU-PROBE] layer{} out d62={:.3} d490={:.3}", layer_idx, hv[62], hv[490]);
                    }
                }

                let layer_ms = layer_start.elapsed().as_secs_f64() * 1000.0;
                if DEBUG_TOKENS.load(Ordering::Relaxed) {
                    eprintln!("  [FWD] layer {}/{} done in {:.3}ms", layer_idx, self.layers.len(), layer_ms);
                }
            }
        }

        // Final norm + LM head
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            let logits = &mut *logits_ptr;
            let lm_head = &*lm_head_ptr;
            self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            mitm_check!(ctx_ptr, scratch, "final_norm", pos);
            let lm_start = std::time::Instant::now();
            self.gpu_lm_head(scratch, lm_head, logits, self.spec.vocab_size, self.spec.hidden_size)?;
            // Gemma2 final-logit softcap (tanh-based).
            if self.arch_variant.final_logit_softcap > 0.0 {
                self.gpu_softcap_inplace(logits, self.arch_variant.final_logit_softcap)?;
            }
            let lm_ms = lm_start.elapsed().as_secs_f64() * 1000.0;
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                eprintln!("  [FWD] LM head: {:.3}ms", lm_ms);
            }
            mitm_check!(ctx_ptr, logits, "logits", pos);
        }

        let fwd_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [FWD] pos={} total={:.3}ms", pos, fwd_ms);
        }

        Ok(())
    }

    // ═══════════════════════════════════════════════════════════
    // KERNEL LAUNCHES — SIMPLE, ONE FUNCTION EACH
    // ═══════════════════════════════════════════════════════════

    /// Q8_1 activation pre-quantize — port of llama.cpp `quantize_q8_1_cuda`.
    ///
    /// Reads `cols` f32 activations from `input`, writes `(cols/32) * 36` bytes
    /// into `self.q8_1_act_buf` (Q8_1 block format: 32 int8 + half2(d, sum)).
    /// Runs ONCE per FFN before the gate/up/down chain; replaces the per-block
    /// re-quantize logic that lived inside `gemv_bigrows_256_*`. Foundation
    /// of the full mmvq port (`gpu_gemv_q4k_mmvq` is the consumer).
    ///
    /// Takes `&self` and writes the shared scratch through a raw `*mut` —
    /// same raw-pointer borrow-checker dance the forward() loop already uses
    /// (k_cache / v_cache / mamba buffers). Lets mmvq dispatch happen inline
    /// inside `gpu_gemv` without touching the &mut self signature.
    ///
    /// Launch: block_dim = (32,1,1) (one warp per Q8_1 block);
    ///         grid_dim  = (cols/32, 1, 1).
    fn gpu_quantize_q8_1(&self, input: &CudaSlice<f32>, cols: usize) -> Result<()> {
        debug_assert!(cols % 32 == 0, "Q8_1 needs cols%%32==0, got {cols}");
        let module = self.ctx.get_module("quantize_q8_1")
            .ok_or_else(|| InfernixError::BackendError("quantize_q8_1 not loaded".into()))?;
        let func = module.load_function("quantize_q8_1_f32_blocks")
            .map_err(|e| InfernixError::BackendError(format!("quantize_q8_1_f32_blocks: {e}")))?;
        let n_blocks = (cols / 32) as u32;
        let cfg = LaunchConfig {
            grid_dim: (n_blocks, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the Q8_1 buffer is only written here and read by mmvq kernels
        // launched on the SAME stream; CUDA serializes within a stream, so no
        // overlap. UnsafeCell::get() is the canonical &self → *mut conversion.
        let buf = unsafe { &mut *self.q8_1_act_buf.get() };
        let vy_byte_offset: u64 = 0;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(input)
                .arg(buf)
                .arg(&(cols as i32))
                .arg(&vy_byte_offset)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("quantize_q8_1: {e}")))
    }

    /// Q8_1 pre-quantize into a SPECIFIC row slot of `self.q8_1_act_buf`.
    /// Used by ncols_dst=N mmvq paths to pack N activations into the shared
    /// scratch before a single weight-read GEMV pass.
    fn gpu_quantize_q8_1_into_row(&self, input: &CudaSlice<f32>, cols: usize,
                                   row_idx: usize) -> Result<()> {
        debug_assert!(cols % 32 == 0);
        let module = self.ctx.get_module("quantize_q8_1")
            .ok_or_else(|| InfernixError::BackendError("quantize_q8_1 not loaded".into()))?;
        let func = module.load_function("quantize_q8_1_f32_blocks")
            .map_err(|e| InfernixError::BackendError(format!("quantize_q8_1_f32_blocks: {e}")))?;
        let n_blocks = (cols / 32) as u32;
        let row_bytes = (cols / 32) * 36;
        let cfg = LaunchConfig {
            grid_dim: (n_blocks, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &mut *self.q8_1_act_buf.get() };
        let vy_byte_offset = (row_idx * row_bytes) as u64;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(input)
                .arg(buf)
                .arg(&(cols as i32))
                .arg(&vy_byte_offset)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("quantize_q8_1_into_row: {e}")))
    }

    /// Q5_0 mmvq GEMV — port of llama.cpp `mul_mat_vec_q<Q5_0, ncols_dst=1>`.
    /// Caller MUST have called `gpu_quantize_q8_1` first.
    /// Launch: grid=(rows,1,1), block=(32,4,1) = 128 threads (nwarps=4).
    fn gpu_gemv_q5_0_mmvq(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                          rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 32 == 0, "mmvq Q5_0 needs cols%%32==0, got {cols}");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q5_0_mmvq_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q5_0_mmvq_q8_1_f32: {e}")))?;
        let num_blocks = (cols / 32) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight).arg(buf).arg(output)
                .arg(&(rows as i32)).arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q5_0_mmvq: {e}")))
    }

    /// Q8_0 mmvq GEMV — port of llama.cpp `mul_mat_vec_q<Q8_0, ncols_dst=1>`.
    /// Caller MUST have called `gpu_quantize_q8_1` first.
    /// Launch: grid=(rows,1,1), block=(32,4,1) = 128 threads (nwarps=4).
    fn gpu_gemv_q8_0_mmvq(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                          rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 32 == 0, "mmvq Q8_0 needs cols%%32==0, got {cols}");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q8_0_mmvq_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q8_0_mmvq_q8_1_f32: {e}")))?;
        let num_blocks = (cols / 32) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight).arg(buf).arg(output)
                .arg(&(rows as i32)).arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q8_0_mmvq: {e}")))
    }

    /// Q6_K mmvq GEMV — port of llama.cpp `mul_mat_vec_q<Q6_K, ncols_dst=1>`.
    /// Caller MUST have called `gpu_quantize_q8_1` first.
    /// Launch: grid=(rows,1,1), block=(32,2,1) = 64 threads (nwarps=2).
    fn gpu_gemv_q6k_mmvq(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                         rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 256 == 0, "mmvq Q6_K needs cols%%256==0, got {cols}");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q6k_mmvq_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q6k_mmvq_q8_1_f32: {e}")))?;
        let num_blocks = (cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight).arg(buf).arg(output)
                .arg(&(rows as i32)).arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q6k_mmvq: {e}")))
    }

    /// Q4_K mmvq FUSED gate+up + SwiGLU — port of llama.cpp `mul_mat_vec_q`
    /// has_fusion=true (mmvq.cu:526-668). Reads the SAME Q8_1 activation buffer
    /// against gate_w and up_w; writes silu(gate·x)*(up·x) per row. Caller MUST
    /// have already called `gpu_quantize_q8_1` on the input.
    fn gpu_gemv_q4k_mmvq_gate_up(&self,
                                 gate_w: &CudaSlice<u8>, up_w: &CudaSlice<u8>,
                                 output: &mut CudaSlice<f32>,
                                 rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_gate_up_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_gate_up_silu_mul_f32: {e}")))?;
        let num_blocks = (cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(gate_w)
                .arg(up_w)
                .arg(buf)
                .arg(output)
                .arg(&(rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_gate_up: {e}")))
    }


    /// Q4_K mmvq FUSED gate+up + SwiGLU with **ncols_dst=2** — port of the
    /// has_fusion=true branch of `mul_mat_vec_q<Q4_K, ncols_dst=2>`
    /// (mmvq.cu:526-668 conceptually, instantiated for N=2). Reads ONE
    /// (gate_w, up_w) pair, writes silu(gate)*up for TWO packed activations.
    ///
    /// Output: `dst[0..rows)` = col 0 (token 0), `dst[rows..2*rows)` = col 1.
    ///
    /// Caller MUST have packed two activation rows into self.q8_1_act_buf at
    /// offsets 0 and `act_stride_bytes` via two calls to
    /// `gpu_quantize_q8_1_into_row(act, cols, 0)` and `... 1`.
    fn gpu_gemv_q4k_mmvq_n2_gate_up(&self,
                                    gate_w: &CudaSlice<u8>, up_w: &CudaSlice<u8>,
                                    output: &mut CudaSlice<f32>,
                                    rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_n2_gate_up_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_n2_gate_up_silu_mul_f32: {e}")))?;
        let num_blocks = (cols / 256) as i32;
        // Stride between the two packed Q8_1 activation rows.
        let act_stride_bytes: u64 = ((cols / 32) * 36) as u64;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(gate_w)
                .arg(up_w)
                .arg(buf)
                .arg(&act_stride_bytes)
                .arg(output)
                .arg(&(rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_n2_gate_up: {e}")))
    }

    /// Q4_K mmvq GEMV with **ncols_dst=2** — port of llama.cpp's multi-column
    /// `mul_mat_vec_q<Q4_K, ncols_dst=2>` (mmvq.cu:565-590). Reads ONE weight
    /// row, computes TWO partial sums against TWO pre-quantized Q8_1 activation
    /// rows packed in `self.q8_1_act_buf` with offset `act_stride_bytes`.
    ///
    /// This is the kernel-level foundation for **n=2 speculative decode** and
    /// **batched 2-token prefill** — both forms amortize the weight-DRAM read
    /// across two output tokens.
    ///
    /// Caller MUST have called `gpu_quantize_q8_1` TWICE (with different input
    /// rows and an offset into q8_1_act_buf) before this.
    fn gpu_gemv_q4k_mmvq_n2(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                             rows: usize, cols: usize,
                             act_stride_bytes: u64) -> Result<()> {
        debug_assert!(cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_n2_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_n2_q8_1_f32: {e}")))?;
        let num_blocks = (cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight)
                .arg(buf)
                .arg(&act_stride_bytes)
                .arg(output)
                .arg(&(rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_n2: {e}")))
    }

    /// Q4_K mmvq GEMV — port of llama.cpp `mul_mat_vec_q<Q4_K, ncols_dst=1>`
    /// (mmvq.cu) + `vec_dot_q4_K_q8_1` (vecdotq.cuh). Consumes the Q8_1
    /// pre-quantized activation written by `gpu_quantize_q8_1` — caller MUST
    /// have done that first.
    ///
    /// Inputs:
    ///   weight  : `rows × num_blocks × 144` byte device buffer (raw GGUF Q4_K).
    ///   output  : `rows`-length f32 buffer.
    ///   cols    : column count (must be a multiple of 256).
    ///
    /// Launch:  grid = (rows, 1, 1)   block = (32, 2, 1) = 64 threads.
    fn gpu_gemv_q4k_mmvq(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                         rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 256 == 0, "mmvq Q4_K needs cols%%256==0, got {cols}");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        // P3.1: opt-in nwarps=4 path. Ada has plenty of SMs that can host
        // 128-thread blocks; the extra warps hide dp4a latency vs nwarps=2.
        // Per llama.cpp's `calc_nwarps`, nwarps=4 is the generic non-Turing
        // default. Gate behind INFERNIX_MMVQ_NWARPS=4 until we confirm the
        // win measures positive in the bench.
        let use_nw4 = std::env::var("INFERNIX_MMVQ_NWARPS").as_deref() == Ok("4");
        let func_name = if use_nw4 { "gemv_q4k_mmvq_q8_1_f32_nw4" } else { "gemv_q4k_mmvq_q8_1_f32" };
        let func = module.load_function(func_name)
            .map_err(|e| InfernixError::BackendError(format!("{func_name}: {e}")))?;
        let num_blocks = (cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            // nwarps=2 → 64 threads; nwarps=4 → 128 threads. Both block_dim.y
            // values are kernel-side constexpr — picking the right kernel
            // entry point makes them consistent.
            block_dim: (32, if use_nw4 { 4 } else { 2 }, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: serialized on the CUDA stream w.r.t. the producer
        // `gpu_quantize_q8_1`. We only need a shared device view here.
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight)
                .arg(buf)
                .arg(output)
                .arg(&(rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq: {e}")))
    }

    /// Per-head RMSNorm into pre-allocated output. Used by **Qwen3 / Qwen3-MoE
    /// / Qwen3.5 / Qwen3.5-MoE** where `attn_q_norm` / `attn_k_norm` weights
    /// are shape `{n_embd_head_k}` (head_dim), broadcast across heads. Each
    /// head's slice of `input` is normalized independently with the same
    /// shared weight. Mirrors llama.cpp's `build_norm(Qcur, attn_q_norm, …)`
    /// in src/models/qwen3.cpp:88 where Qcur is shape (head_dim, n_head, …).
    ///
    /// Different from `gpu_rms_norm_into` which normalizes over the WHOLE
    /// hidden vector (used by OLMoE / Llama4 where the gamma weights are
    /// shape `{n_embd}`).
    fn gpu_rms_norm_per_head(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>,
                             output: &mut CudaSlice<f32>,
                             n_heads: usize, head_dim: usize) -> Result<()> {
        let eps = 1e-5f32;
        let module = self.ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (n_heads as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(n_heads as i32)).arg(&(head_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rms_norm_per_head: {}", e)))
    }

    /// RMSNorm into pre-allocated output.
    fn gpu_rms_norm_into(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let hidden = self.spec.hidden_size;
        let n = input.len() / hidden;
        let eps = 1e-5f32;
        let module = self.ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(n as i32)).arg(&(hidden as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rms_norm: {}", e)))
    }

    /// Format-aware quantized GEMV — unified kernel dispatch.
    /// Uses gemv_unified module with format_id parameter.
    fn gpu_gemv(&self, input: &CudaSlice<f32>, data: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                rows: usize, cols: usize, num_blocks: usize, fmt: FfnFormat) -> Result<()> {
        // mmvq fast-path — port of llama.cpp `mul_mat_vec_q<T, !fusion>`
        // (mmvq.cu + vecdotq.cuh). Pre-quantize the activation to Q8_1 once,
        // then run the format-specific kernel. Bit-identical output, measured
        // +14% on Falcon-H1 Q4_K. Extended to Q5_0 + Q6_K (P1.4).
        // DEFAULT; opt-out via INFERNIX_NO_MMVQ=1.
        if std::env::var("INFERNIX_NO_MMVQ").is_err() {
            match fmt {
                FfnFormat::Q4_K if cols % 256 == 0 => {
                    self.gpu_quantize_q8_1(input, cols)?;
                    return self.gpu_gemv_q4k_mmvq(data, output, rows, cols);
                }
                FfnFormat::Q5_0 if cols %  32 == 0 => {
                    self.gpu_quantize_q8_1(input, cols)?;
                    return self.gpu_gemv_q5_0_mmvq(data, output, rows, cols);
                }
                FfnFormat::Q8_0 if cols %  32 == 0 => {
                    self.gpu_quantize_q8_1(input, cols)?;
                    return self.gpu_gemv_q8_0_mmvq(data, output, rows, cols);
                }
                FfnFormat::Q6_K if cols % 256 == 0 => {
                    self.gpu_quantize_q8_1(input, cols)?;
                    return self.gpu_gemv_q6k_mmvq(data, output, rows, cols);
                }
                _ => {}
            }
        }

        // Map format to unified kernel format_id
        // 0=Q4_K, 1=Q5_0, 2=Q8_0, 3=Q6_K, 4=F32
        // Q5_K/Q2_K/Q3_K never reach here at runtime — load_quant re-quantizes
        // them to Q5_0 because the Q4_K kernel can't read their layouts.
        let (format_id, block_weights) = match fmt {
            FfnFormat::Q4_K => (0i32, 256usize),
            FfnFormat::Q5_0 => (1i32, 32usize),
            FfnFormat::Q8_0 => (2i32, 32usize),
            FfnFormat::Q6_K => (3i32, 256usize),
            FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K
            | FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 | FfnFormat::F32 => {
                // Fallback to f32 GEMV (data was dequantized at load time)
                return self.gpu_gemv_f32(input, data, output, rows, cols);
            },
        };

        let blocks_per_row = cols / block_weights;

        // Try unified kernel first, fall back to per-format kernels
        let unified_module = self.ctx.get_module("gemv_unified");

        if let Some(module) = unified_module {
            // Q4_K / Q6_K (256-weight blocks, cols % 256 == 0): many-rows-per-warp
            // kernel. Quantizes the activation ONCE to shared (per-256-block scale,
            // bit-identical to Path B) then streams output rows warp-independently so
            // hundreds of weight loads stay in flight — the same design that gets the
            // LM head to ~88% DRAM bandwidth. Replaces the old 1-row-per-block path
            // (down_proj was 36% of decode time at ~14% bandwidth).
            if format_id == 0 || format_id == 3 {
                let func = module.load_function("gemv_bigrows_256_f32")
                    .map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_f32: {}", e)))?;
                let num_warps = 8u32;
                // Balance SM coverage against rows-per-warp: target ~4 rows/warp for
                // memory-level parallelism, but keep ≥ ~2 blocks/SM (48 on the 4060's
                // 24 SMs) and never launch more blocks than there are warps of work.
                let target_rpw = 4u32;
                let max_grid = ((rows as u32 + num_warps - 1) / num_warps).max(1);
                let grid_x = ((rows as u32 + num_warps * target_rpw - 1) / (num_warps * target_rpw))
                    .max(48).min(max_grid);
                let smem = ((cols as u32 + 15) & !15) + (blocks_per_row as u32) * 4;
                let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                return unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(output).arg(input).arg(data)
                        .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                        .arg(&format_id)
                        .launch(cfg)
                }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_f32: {}", e)));
            }

            let func = module.load_function("gemv_unified_f32")
                .map_err(|e| InfernixError::BackendError(format!("gemv_unified_f32: {}", e)))?;

            // Launch config depends on format
            let (grid_x, block_x, smem) = match format_id {
                1 | 2 => {  // Q5_0, Q8_0: 8 rows per block, 256 threads
                    // Pre-quantization: s_input[cols] + s_q8[cols] + s_din[num_blocks]
                    // = cols*4 (float input) + cols*4 (int8 aligned) + blocks*4 (float din)
                    let smem_size = (cols as u32) * 8 + (blocks_per_row as u32) * 4;
                    (((rows as u32 + 7) / 8).max(1), 256u32, smem_size)
                },
                0 | 3 => {  // Q4_K, Q6_K: 1 row per block, 256 threads
                    let smem = if format_id == 3 {  // Q6_K needs shared Q8
                        ((cols + 255) & !255) as u32
                    } else {
                        0u32
                    };
                    (rows as u32, 256u32, smem)
                },
                _ => (rows as u32, 256u32, 0u32),
            };

            let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (block_x, 1, 1), shared_mem_bytes: smem };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(input).arg(data)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                    .arg(&format_id)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_unified_f32: {}", e)))
        } else {
            // Fallback to per-format kernels (legacy path)
            match fmt {
                FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => {
                    let module = self.ctx.get_module("gemv_q4k")
                        .ok_or_else(|| InfernixError::BackendError("gemv_q4k not loaded".into()))?;
                    let func = module.load_function("gemv_q4k_f32")
                        .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_f32: {}", e)))?;
                    let aligned_cols = ((cols + 3) & !3) as u32;
                    let smem = aligned_cols + blocks_per_row as u32 * 4 + 128;
                    let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                    unsafe {
                        self.ctx.stream.launch_builder(&func)
                            .arg(output).arg(input).arg(data)
                            .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                            .launch(cfg)
                    }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k: {}", e)))
                },
                FfnFormat::Q5_0 | FfnFormat::Q8_0 | FfnFormat::Q6_K => {
                    let (standalone, fallback, func_name) = match fmt {
                        FfnFormat::Q5_0 => ("gemv_q5_0", "gemv_quant", "gemv_q5_0_f32"),
                        FfnFormat::Q8_0 => ("gemv_q8_0", "gemv_quant", "gemv_q8_0_f32"),
                        FfnFormat::Q6_K => ("gemv_q6k", "gemv_quant", "gemv_q6k_f32"),
                        _ => unreachable!(),
                    };
                    let module = self.ctx.get_module(standalone)
                        .or_else(|| self.ctx.get_module(fallback))
                        .ok_or_else(|| InfernixError::BackendError(format!("no GEMV for {:?}", fmt)))?;
                    let func = module.load_function(func_name)
                        .map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))?;
                    let smem = match fmt {
                        FfnFormat::Q5_0 => (cols as u32) * 4,
                        FfnFormat::Q6_K => ((cols + 255) & !255) as u32,
                        _ => 0,
                    };
                    let (grid_x, block_x) = match fmt {
                        FfnFormat::Q5_0 => (((rows as u32 + 7) / 8).max(1), 256u32),
                        _ => (rows as u32, 256u32),
                    };
                    let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (block_x, 1, 1), shared_mem_bytes: smem };
                    unsafe {
                        self.ctx.stream.launch_builder(&func)
                            .arg(output).arg(input).arg(data)
                            .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                            .launch(cfg)
                    }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))
                },
                _ => unreachable!(),
            }
        }
    }

    /// f32 GEMV — 1 block per row.
    fn gpu_gemv_f32(&self, input: &CudaSlice<f32>, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                    rows: usize, cols: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_f32"))
            .ok_or_else(|| InfernixError::BackendError("gemv_f32 not loaded".into()))?;
        let func = module.load_function("gemv_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(rows as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_f32: {}", e)))
    }

    // ═══════════════════════════════════════════════════════════
    // MoE — llama.cpp build_moe_ffn semantics (OLMoE flavor)
    // ═══════════════════════════════════════════════════════════

    /// MoE FFN block: softmax over ALL expert logits → top-k (weights NOT
    /// renormalized, norm_w=false) → per expert SwiGLU → weighted sum into
    /// `hidden`. Every routing decision lives in device buffers, so the decode
    /// CUDA graph stays valid while experts change per token.
    #[allow(clippy::too_many_arguments)]
    fn gpu_moe_ffn(
        &self,
        m: &MoeFfn,
        x: &CudaSlice<f32>,            // ffn_norm output [hidden]
        gate: &mut CudaSlice<f32>,     // [n_ff] scratch
        up: &mut CudaSlice<f32>,       // [n_ff] scratch
        logits: &mut CudaSlice<f32>,   // [n_expert]
        ids: &mut CudaSlice<i32>,      // [n_expert_used]
        w: &mut CudaSlice<f32>,        // [n_expert_used]
        eout: &mut CudaSlice<f32>,     // [hidden] per-expert down output
        acc: &mut CudaSlice<f32>,      // [hidden] weighted expert sum
        hidden: &mut CudaSlice<f32>,   // residual accumulate target
    ) -> Result<()> {
        // [1] Router logits (f32 weights, n_expert rows)
        let gi_bytes: &CudaSlice<u8> =
            unsafe { &*(&m.gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>) };
        self.gpu_gemv_f32(x, gi_bytes, logits, m.n_expert, m.gate.cols)?;

        // [2] softmax + top-k → ids/weights, all on device
        self.gpu_moe_topk(logits, ids, w, m.n_expert, m.n_expert_used)?;

        // [3] Per selected expert: silu(gate_e·x) ⊙ (up_e·x) → down_e → w_k·(...)
        for kx in 0..m.n_expert_used {
            self.gpu_gemv_bigrows_id(x, &m.gate, gate, ids, kx)?;
            self.gpu_gemv_bigrows_id(x, &m.up, up, ids, kx)?;
            self.gpu_silu_mul(gate, up)?;
            self.gpu_gemv_bigrows_id(gate, &m.down, eout, ids, kx)?;
            self.gpu_moe_scale_accum(acc, eout, w, kx, m.down.rows)?;
        }

        // [4] residual add
        self.gpu_add_into(hidden, acc)?;
        Ok(())
    }

    /// Device-side router: probs = softmax(logits) over all experts, then top-k.
    /// `norm_w=1` re-normalizes the selected k weights to sum=1 (Mixtral/Qwen3-MoE/
    /// Llama4 flavor); `norm_w=0` keeps raw probs (OLMoE flavor). `weights_scale`
    /// is the final multiplicative factor (DeepSeek-style).
    fn gpu_moe_topk(&self, logits: &CudaSlice<f32>, ids: &mut CudaSlice<i32>, w: &mut CudaSlice<f32>,
                    n_expert: usize, k: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_unified")
            .ok_or_else(|| InfernixError::BackendError("gemv_unified not loaded".into()))?;
        let func = module.load_function("moe_topk_softmax_f32")
            .map_err(|e| InfernixError::BackendError(format!("moe_topk_softmax_f32: {}", e)))?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1), block_dim: (256, 1, 1),
            shared_mem_bytes: (n_expert * 4) as u32,
        };
        let norm_w: i32 = if self.arch_variant.moe_normalize_weights { 1 } else { 0 };
        let scale: f32 = self.arch_variant.moe_expert_weights_scale;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(logits).arg(ids).arg(w)
                .arg(&(n_expert as i32)).arg(&(k as i32))
                .arg(&norm_w).arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("moe_topk_softmax_f32: {}", e)))
    }

    /// Q4_K MoE mmvq — port of llama.cpp `mul_mat_vec_q` with `ids != nullptr`
    /// (mmvq.cu:510-512). Weight base = wt.buf + ids[k_idx] * expert_stride.
    /// Caller MUST have called `gpu_quantize_q8_1` on the input before this.
    fn gpu_gemv_q4k_mmvq_id(&self, wt: &QWeight3D, output: &mut CudaSlice<f32>,
                            ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        debug_assert!(matches!(wt.fmt, FfnFormat::Q4_K));
        debug_assert!(wt.cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_id_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_id_q8_1_f32: {e}")))?;
        let num_blocks = (wt.cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (wt.rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&wt.buf)
                .arg(buf)
                .arg(ids)
                .arg(&(k_idx as i32))
                .arg(&wt.expert_stride)
                .arg(output)
                .arg(&(wt.rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_id: {e}")))
    }

    /// Expert-indirect bigrows GEMV: weight slab chosen via ids[k_idx] on device.
    /// Same launch geometry as the dense bigrows path.
    fn gpu_gemv_bigrows_id(&self, input: &CudaSlice<f32>, wt: &QWeight3D, output: &mut CudaSlice<f32>,
                           ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        // MoE mmvq fast-path (Q4_K) — quantize activation to Q8_1 + call the
        // expert-indirect mmvq kernel. The quantize runs ONCE per gpu_gemv_id
        // call; for gate+up with the same input, the second call's quantize
        // is technically redundant but the cost is small vs the GEMV win.
        if std::env::var("INFERNIX_NO_MMVQ").is_err()
            && matches!(wt.fmt, FfnFormat::Q4_K)
            && wt.cols % 256 == 0
        {
            self.gpu_quantize_q8_1(input, wt.cols)?;
            return self.gpu_gemv_q4k_mmvq_id(wt, output, ids, k_idx);
        }

        let format_id: i32 = match wt.fmt {
            FfnFormat::Q4_K => 0,
            FfnFormat::Q6_K => 3,
            other => return Err(InfernixError::BackendError(format!(
                "gemv_bigrows_id: unsupported expert format {other:?}"))),
        };
        let module = self.ctx.get_module("gemv_unified")
            .ok_or_else(|| InfernixError::BackendError("gemv_unified not loaded".into()))?;
        let func = module.load_function("gemv_bigrows_256_id_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_id_f32: {}", e)))?;
        let num_warps = 8u32;
        let target_rpw = 4u32;
        let rows = wt.rows as u32;
        let max_grid = ((rows + num_warps - 1) / num_warps).max(1);
        let grid_x = ((rows + num_warps * target_rpw - 1) / (num_warps * target_rpw))
            .max(48).min(max_grid);
        let smem = ((wt.cols as u32 + 15) & !15) + (wt.blocks as u32) * 4;
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(&wt.buf)
                .arg(ids).arg(&(k_idx as i32)).arg(&wt.expert_stride)
                .arg(&(wt.rows as i32)).arg(&(wt.cols as i32)).arg(&(wt.blocks as i32))
                .arg(&format_id)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_id_f32: {}", e)))
    }

    /// acc[i] = (k_idx==0 ? 0 : acc[i]) + w[k_idx]·in[i] — weighted expert combine.
    fn gpu_moe_scale_accum(&self, acc: &mut CudaSlice<f32>, inp: &CudaSlice<f32>, w: &CudaSlice<f32>,
                           k_idx: usize, n: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_unified")
            .ok_or_else(|| InfernixError::BackendError("gemv_unified not loaded".into()))?;
        let func = module.load_function("moe_scale_accum_f32")
            .map_err(|e| InfernixError::BackendError(format!("moe_scale_accum_f32: {}", e)))?;
        let cfg = LaunchConfig {
            grid_dim: (((n as u32) + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(acc).arg(inp).arg(w)
                .arg(&(k_idx as i32)).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("moe_scale_accum_f32: {}", e)))
    }

    // ═══════════════════════════════════════════════════════════
    // Mamba2 — llama.cpp build_mamba2_layer (Falcon-H1 hybrid)
    // ═══════════════════════════════════════════════════════════

    /// One Mamba2 mixer step for a single token. `xin` is the attn_norm output;
    /// the projected SSM output lands in `out`. Conv & SSM states update in
    /// place; everything lives on device → CUDA-graph-safe.
    #[allow(clippy::too_many_arguments)]
    fn gpu_mamba2(
        &self,
        mb: &MambaWeights,
        xin: &CudaSlice<f32>,
        zx: &mut CudaSlice<f32>,
        xc: &mut CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        conv_state: &mut CudaSlice<f32>,
        ssm_state: &mut CudaSlice<f32>,
    ) -> Result<()> {
        // [1] in_proj: zxBCdt = ssm_in · x   (z | xBC | dt)
        self.gpu_gemv(xin, &mb.ssm_in.buf, zx, mb.ssm_in.rows, mb.ssm_in.cols, mb.ssm_in.blocks, mb.ssm_in.fmt)?;

        let module = self.ctx.get_module("mamba")
            .ok_or_else(|| InfernixError::BackendError("mamba module not loaded".into()))?;

        // [2] depthwise causal conv step + SiLU over the xBC slice
        {
            let func = module.load_function("ssm_conv_step_f32")
                .map_err(|e| InfernixError::BackendError(format!("ssm_conv_step_f32: {e}")))?;
            let cfg = LaunchConfig {
                grid_dim: (((mb.conv_dim as u32) + 255) / 256, 1, 1),
                block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *xc).arg(conv_state)
                    .arg(&*zx).arg(&(mb.d_inner as i32))
                    .arg(&mb.conv_w).arg(&mb.conv_b)
                    .arg(&(mb.conv_dim as i32)).arg(&(mb.d_conv as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("ssm_conv_step_f32: {e}")))?;
        }

        // [3] SSD scan step: state = state·dA + B·x·dt';  y = Σ state·C
        {
            let func = module.load_function("ssm_scan_step_f32")
                .map_err(|e| InfernixError::BackendError(format!("ssm_scan_step_f32: {e}")))?;
            let rows = (mb.n_head * mb.head_dim) as u32;
            let warps_per_block = 4u32; // 128 threads
            let grid = (rows + warps_per_block - 1) / warps_per_block;
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let dt_off = (mb.d_inner + mb.conv_dim) as i32;
            let b_off = mb.d_inner as i32;
            let c_off = (mb.d_inner + mb.n_group * mb.d_state) as i32;
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *y).arg(ssm_state)
                    .arg(&*xc).arg(&*zx).arg(&dt_off)
                    .arg(&mb.dt_b).arg(&mb.a)
                    .arg(&b_off).arg(&c_off)
                    .arg(&(mb.n_head as i32)).arg(&(mb.head_dim as i32))
                    .arg(&(mb.d_state as i32)).arg(&(mb.n_group as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("ssm_scan_step_f32: {e}")))?;
        }

        // [4] y = silu(z)·(y + D·x)
        {
            let func = module.load_function("mamba2_gate_f32")
                .map_err(|e| InfernixError::BackendError(format!("mamba2_gate_f32: {e}")))?;
            let cfg = LaunchConfig {
                grid_dim: (((mb.d_inner as u32) + 255) / 256, 1, 1),
                block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *y).arg(&*xc).arg(&*zx).arg(&mb.d)
                    .arg(&(mb.d_inner as i32)).arg(&(mb.head_dim as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("mamba2_gate_f32: {e}")))?;
        }

        // [5] optional grouped RMSNorm (n_group==1 → plain RMSNorm; in-place safe)
        if let Some(w) = &mb.ssm_norm {
            let y_ptr = y as *mut CudaSlice<f32>;
            unsafe { self.gpu_rms_norm_into(&*(y_ptr as *const CudaSlice<f32>), w, &mut *y_ptr)?; }
        }

        // [6] out_proj: out = ssm_out · y
        self.gpu_gemv(y, &mb.ssm_out.buf, out, mb.ssm_out.rows, mb.ssm_out.cols, mb.ssm_out.blocks, mb.ssm_out.fmt)?;
        Ok(())
    }

    /// LM head GEMV — persistent kernel: one block per SM, input stays in smem across ALL rows.
    /// This eliminates the block scheduling overhead for 151936 rows.
    fn gpu_lm_head(&self, input: &CudaSlice<f32>, weight: &CudaSlice<half::f16>, output: &mut CudaSlice<f32>,
                   rows: usize, cols: usize) -> Result<()> {
        // Prefer the Q5_0 LM head: 2.9× less DRAM than f16 (the LM head is the
        // single largest weight read per token). Same many-rows-per-block design
        // as gemv_f16_v3, but dp4a over Q5_0 with a once-per-block activation
        // quantize. Falls through to the f16 kernels if unavailable.
        if let Some(q50) = self.lm_head_q50.as_ref() {
            if let Some(module) = self.ctx.get_module("gemv_unified") {
                if let Ok(func) = module.load_function("gemv_q5_0_lmhead") {
                    let num_blocks = self.lm_head_blocks;            // cols/32
                    let smem = (cols as u32) * 4 + (num_blocks as u32) * 72;
                    let rows_per_block = 8u32 * 100u32;              // 8 warps × ROWS_PER_WARP
                    let nblocks = ((rows as u32 + rows_per_block - 1) / rows_per_block).max(1);
                    let cfg = LaunchConfig { grid_dim: (nblocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                    let output_raw = output as *mut CudaSlice<f32>;
                    let res = unsafe {
                        self.ctx.stream.launch_builder(&func)
                            .arg(&mut *output_raw).arg(input).arg(q50)
                            .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(num_blocks as i32))
                            .launch(cfg)
                    }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q5_0_lmhead: {}", e)));
                    if res.is_ok() { return res; }
                }
            }
        }
        // Try v3 kernel first (800 rows/block, 100 per warp, hides memory latency)
        if let Some(module) = self.ctx.get_module("lm_head_persistent") {
            if let Ok(func) = module.load_function("gemv_f16_v3") {
                let smem = (cols * 4) as u32; // f32: 4 bytes per element
                let nblocks = ((rows as u32 + 799) / 800).max(1);
                let cfg = LaunchConfig { grid_dim: (nblocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                let weight_bytes: &CudaSlice<u8> = unsafe { &*(weight as *const CudaSlice<half::f16> as *const CudaSlice<u8>) };
                let output_raw = output as *mut CudaSlice<f32>;
                let result = unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(&mut *output_raw).arg(input).arg(weight_bytes)
                        .arg(&(rows as i32)).arg(&(cols as i32))
                        .launch(cfg)
                }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("lm_head v3: {}", e)));
                if result.is_ok() { return result; }
            }
        }
        // Fallback: original f16 kernel
        let module = self.ctx.get_module("gemv_f16_v2")
            .ok_or_else(|| InfernixError::BackendError("gemv_f16_v2 not loaded".into()))?;
        let func = module.load_function("gemv_f16")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f16_v2: {}", e)))?;
        let smem = (cols * 4) as u32;
        let cfg = LaunchConfig { grid_dim: (((rows as u32 + 7) / 8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        let weight_bytes: &CudaSlice<u8> = unsafe { &*(weight as *const CudaSlice<half::f16> as *const CudaSlice<u8>) };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight_bytes)
                .arg(&(rows as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("lm_head f16: {}", e)))
    }

    /// RoPE in-place.
    fn gpu_rope(&self, data: &mut CudaSlice<f32>, num_heads: usize, head_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope")
            .ok_or_else(|| InfernixError::BackendError("rope not loaded".into()))?;
        let func = module.load_function("rope_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data).arg(&self.pos_buf)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope: {}", e)))
    }

    /// Fused RoPE + cache store — applies RoPE on src and writes directly to cache.
    /// Replaces `gpu_rope(k) + gpu_store_cache(k_cache, k)` (2 launches → 1).
    fn gpu_rope_and_store(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>,
                           num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("fused_rope_store")
            .ok_or_else(|| InfernixError::BackendError("fused_rope_store not loaded".into()))?;
        let func = module.load_function("rope_and_store_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf)
                .arg(&(num_kv_heads as i32)).arg(&(head_dim as i32)).arg(&(kv_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_and_store: {}", e)))
    }

    /// Phi3 longrope variant — per-channel frequency rescale.
    /// `freq_factors` is [head_dim/2] floats, one per rotation pair, loaded
    /// from `<arch>.rope_factors_long.weight` (or short variant — caller picks
    /// based on pos vs n_ctx_orig).
    fn gpu_rope_longrope(&self, data: &mut CudaSlice<f32>,
                          freq_factors: &CudaSlice<f32>,
                          num_heads: usize, head_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope_longrope")
            .ok_or_else(|| InfernixError::BackendError(
                "rope_longrope not loaded — model needs Phi3-style \
                 rope_factors. Set arch_variant.rope_long_factors and \
                 retry.".into()))?;
        let func = module.load_function("rope_longrope_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_longrope_f32: {e}")))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data).arg(&self.pos_buf).arg(freq_factors)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_longrope: {e}")))
    }

    /// Fused Phi3 longrope + K-cache store. Same idea as
    /// `gpu_rope_and_store` but threads the per-channel freq_factors.
    fn gpu_rope_longrope_and_store(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>,
                                     freq_factors: &CudaSlice<f32>,
                                     num_kv_heads: usize, head_dim: usize, kv_dim: usize,
                                     freq_base: f32) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope_longrope")
            .ok_or_else(|| InfernixError::BackendError(
                "rope_longrope not loaded — model needs Phi3-style \
                 rope_factors. Set arch_variant.rope_long_factors and \
                 retry.".into()))?;
        let func = module.load_function("rope_longrope_and_store_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_longrope_and_store: {e}")))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf).arg(freq_factors)
                .arg(&(num_kv_heads as i32)).arg(&(head_dim as i32)).arg(&(kv_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_longrope_and_store: {e}")))
    }

    /// Store to KV cache.
    fn gpu_store_cache(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, offset: usize, n: usize) -> Result<()> {
        let module = self.ctx.get_module("kv_cache")
            .ok_or_else(|| InfernixError::BackendError("kv_cache not loaded".into()))?;
        let func = module.load_function("store_to_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&(offset as i32)).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_to_cache: {}", e)))
    }

    /// Decode attention — flash attention for single-token decode.
    fn gpu_attn_decode(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                       output: &mut CudaSlice<f32>, kv_len: usize) -> Result<()> {
        let module = self.ctx.get_module("flash_attn")
            .ok_or_else(|| InfernixError::BackendError("flash_attn not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Flash-decoding shared layout (see flash_attn_decode_f32): Q + per-warp
        // {m,l} + per-warp O. 8 warps → (head_dim + 2*8 + 8*head_dim)*4 bytes.
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(&(kv_len as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("flash_attn_decode: {}", e)))
    }

    /// Fused residual + RMSNorm: hidden += o_proj_out; scratch = RMSNorm(hidden)
    fn gpu_fused_residual_rmsnorm(&self, hidden: &mut CudaSlice<f32>, residual: &CudaSlice<f32>,
                                    weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let module = self.ctx.get_module("fused_residual_norm")
            .ok_or_else(|| InfernixError::BackendError("fused_residual_norm not loaded".into()))?;
        let func = module.load_function("fused_residual_rmsnorm")
            .map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm: {}", e)))?;
        let hidden_dim = self.spec.hidden_size;
        let eps = 1e-5f32;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(hidden).arg(residual).arg(weight)
                .arg(&(hidden_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm: {}", e)))
    }

    /// Same as `gpu_fused_residual_rmsnorm`, but writes the RMSNorm output into
    /// `out_buf` starting at element offset `out_offset` (hidden_dim elements
    /// total). Used by the batched n=2 spec-decode FFN path to pack both tokens'
    /// FFN-norm outputs into a single 2×hidden scratch buffer before the
    /// quantize-once + gemv_n2 weight pass.
    fn gpu_fused_residual_rmsnorm_into_offset(&self, hidden: &mut CudaSlice<f32>, residual: &CudaSlice<f32>,
                                                weight: &CudaSlice<f32>, out_buf: &mut CudaSlice<f32>,
                                                out_offset: usize) -> Result<()> {
        let module = self.ctx.get_module("fused_residual_norm")
            .ok_or_else(|| InfernixError::BackendError("fused_residual_norm not loaded".into()))?;
        let func = module.load_function("fused_residual_rmsnorm")
            .map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm: {}", e)))?;
        let hidden_dim = self.spec.hidden_size;
        let eps = 1e-5f32;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // Sub-view of out_buf for the kernel's output pointer. CudaViewMut is
        // a valid kernel arg (cudarc::driver::DevicePtrMut).
        let mut out_view = out_buf.slice_mut(out_offset..out_offset + hidden_dim);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut out_view).arg(hidden).arg(residual).arg(weight)
                .arg(&(hidden_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm_offset: {}", e)))
    }

    /// Fused SiLU + mul in-place: gate = silu(gate) * up
    fn gpu_silu_mul(&self, gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>) -> Result<()> {
        let module = self.ctx.get_module("fused_silu_mul_mod")
            .ok_or_else(|| InfernixError::BackendError("fused_silu_mul_mod not loaded".into()))?;
        let func = module.load_function("fused_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("fused_silu_mul: {}", e)))?;
        let n = gate.len();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let gate_ptr = gate as *mut CudaSlice<f32>;
        let gate_const = gate as *const CudaSlice<f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *gate_ptr).arg(&*gate_const).arg(up).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_silu_mul: {}", e)))
    }

    /// In-place add: a += b
    fn gpu_add_into(&self, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<()> {
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))?;
        let n = a.len();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let a_ptr = a as *mut CudaSlice<f32>;
        let a_const = a as *const CudaSlice<f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *a_ptr).arg(&*a_const).arg(b).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))
    }

    /// In-place scale: buf[i] *= scale. Used for Gemma input embedding scale.
    fn gpu_scale_inplace(&self, buf: &mut CudaSlice<f32>, scale: f32) -> Result<()> {
        // Standalone-first then fall back to the giant `elementwise` module.
        // Demonstrates the kernel-resolver pattern: small modules win when
        // they compile, the big aggregate kicks in if a shard breaks.
        // `INFERNIX_FORCE_GIANT_KERNELS=1` skips the standalone for testing.
        let mod_name = self.ctx.try_load_kernel("scale_inplace_f32", &[
            ("elementwise_scale_inplace",
                infernix_tensor::cuda::ELEMENTWISE_SCALE_INPLACE_SHARD),
            ("elementwise",
                infernix_tensor::cuda::ELEMENTWISE_KERNEL),
        ]).map_err(InfernixError::BackendError)?;
        let module = self.ctx.get_module(&mod_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{mod_name} vanished after load")))?;
        let func = module.load_function("scale_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("scale_inplace_f32: {e}")))?;
        let n = buf.len();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(&scale).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("scale_inplace_f32: {e}")))
    }

    /// In-place softcap: buf[i] = tanh(buf[i] / cap) * cap. Used for Gemma2
    /// final logit softcap and attention logit softcap.
    fn gpu_softcap_inplace(&self, buf: &mut CudaSlice<f32>, cap: f32) -> Result<()> {
        let mod_name = self.ctx.try_load_kernel("softcap_inplace_f32", &[
            ("elementwise_softcap_inplace",
                infernix_tensor::cuda::ELEMENTWISE_SOFTCAP_INPLACE_SHARD),
            ("elementwise",
                infernix_tensor::cuda::ELEMENTWISE_KERNEL),
        ]).map_err(InfernixError::BackendError)?;
        let module = self.ctx.get_module(&mod_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{mod_name} vanished after load")))?;
        let func = module.load_function("softcap_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("softcap_inplace_f32: {e}")))?;
        let n = buf.len();
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(&cap).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("softcap_inplace_f32: {e}")))
    }

    /// Batched n=2 residual add. `src` holds [token0_hidden | token1_hidden]
    /// concatenated, length 2*n. Adds first half into `a0`, second half into
    /// `a1`. Single kernel launch replaces two `gpu_add_into` calls — pairs
    /// with the n=2 down-projection's interleaved output layout.
    fn gpu_add_into_split(&self, a0: &mut CudaSlice<f32>, a1: &mut CudaSlice<f32>,
                          src: &CudaSlice<f32>, n: usize) -> Result<()> {
        debug_assert_eq!(a0.len(), n, "a0 must be exactly n elements");
        debug_assert_eq!(a1.len(), n, "a1 must be exactly n elements");
        debug_assert!(src.len() >= 2 * n, "src must hold at least 2n elements");
        let mod_name = self.ctx.try_load_kernel("add_into_split_f32", &[
            ("elementwise_add_into_split",
                infernix_tensor::cuda::ELEMENTWISE_ADD_INTO_SPLIT_SHARD),
            ("elementwise",
                infernix_tensor::cuda::ELEMENTWISE_KERNEL),
        ]).map_err(InfernixError::BackendError)?;
        let module = self.ctx.get_module(&mod_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{mod_name} vanished after load")))?;
        let func = module.load_function("add_into_split_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_into_split_f32: {e}")))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(a0).arg(a1).arg(src).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_into_split_f32: {e}")))
    }

    /// Fused gate+up GEMV with inline SiLU*mul — single kernel replaces 3 launches.
    /// Uses unified kernel with format_id parameter.
    fn gpu_fused_gate_up(&self, input: &CudaSlice<f32>, gate_data: &CudaSlice<u8>, up_data: &CudaSlice<u8>,
                          output: &mut CudaSlice<f32>, rows: usize, cols: usize, num_blocks: usize,
                          gate_fmt: FfnFormat, up_fmt: FfnFormat) -> Result<()> {
        if std::env::var("INFERNIX_NO_FUSED_FFN").is_ok() {
            return Err(InfernixError::BackendError("fused ffn disabled".into()));
        }
        // mmvq fused gate+up fast-path — port of mmvq.cu has_fusion=true SwiGLU
        // path (lines 526-668). Pre-quantize activation to Q8_1 ONCE, single
        // kernel reads it against gate AND up + applies silu(gate)*up inline.
        // Replaces the bigrows fused gate+up — measured Falcon-H1 +53% graph.
        // DEFAULT for Q4_K/Q4_K; opt-out via INFERNIX_NO_MMVQ=1.
        if std::env::var("INFERNIX_NO_MMVQ").is_err()
            && cols % 256 == 0
            && matches!(gate_fmt, FfnFormat::Q4_K)
            && matches!(up_fmt,   FfnFormat::Q4_K)
        {
            self.gpu_quantize_q8_1(input, cols)?;
            return self.gpu_gemv_q4k_mmvq_gate_up(gate_data, up_data, output, rows, cols);
        }
        // Map format to unified kernel format_id
        let format_id = match (gate_fmt, up_fmt) {
            (FfnFormat::Q5_0, FfnFormat::Q5_0) => 1i32,
            (FfnFormat::Q4_K, FfnFormat::Q4_K) => 0i32,
            _ => {
                return Err(InfernixError::BackendError(format!(
                    "fused gate+up: unsupported format combo {:?}/{:?}", gate_fmt, up_fmt)));
            }
        };

        // Try unified kernel first
        let unified_module = self.ctx.get_module("gemv_unified");

        if let Some(module) = unified_module {
            // Q4_K / Q6_K: route through the fused-bigrows kernel — same persistent
            // grid + shared-Q8 activation design that gets gemv_bigrows_256_f32 to
            // its high BW, but emits silu(gate·x)*(up·x) per row so we get fusion
            // ON TOP of bigrows. Replaces the legacy 1-row-per-block Q4_K fused path
            // (gate_up was 41% of decode time at 28% peak DRAM).
            if format_id == 0 {
                let func = module.load_function("gemv_bigrows_256_gate_up_f32")
                    .map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_gate_up_f32: {}", e)))?;
                let num_warps = 8u32;
                let target_rpw = 4u32;
                let max_grid = ((rows as u32 + num_warps - 1) / num_warps).max(1);
                let grid_x = ((rows as u32 + num_warps * target_rpw - 1) / (num_warps * target_rpw))
                    .max(48).min(max_grid);
                let smem = ((cols as u32 + 15) & !15) + (num_blocks as u32) * 4;
                let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                return unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(output).arg(input).arg(gate_data).arg(up_data)
                        .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(num_blocks as i32))
                        .arg(&format_id)
                        .launch(cfg)
                }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_bigrows_256_gate_up_f32: {}", e)));
            }

            let func = module.load_function("gemv_fused_gate_up_unified_f32")
                .map_err(|e| InfernixError::BackendError(format!("gemv_fused_gate_up_unified_f32: {}", e)))?;

            let (grid_x, block_x, smem) = match format_id {
                1 => {  // Q5_0: 8 rows per block, 256 threads. Shared = staged input only.
                    (((rows as u32 + 7) / 8).max(1), 256u32, (cols as u32) * 4)
                },
                _ => (rows as u32, 256u32, 0u32),
            };

            let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (block_x, 1, 1), shared_mem_bytes: smem };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(input).arg(gate_data).arg(up_data)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(num_blocks as i32))
                    .arg(&format_id)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_fused_gate_up_unified: {}", e)))
        } else {
            // Fallback to per-format fused kernels
            let module_name = match (gate_fmt, up_fmt) {
                (FfnFormat::Q5_0, FfnFormat::Q5_0) => "gemv_fused_gate_up_q5_0",
                (FfnFormat::Q4_K, FfnFormat::Q4_K) => "gemv_fused_gate_up_q4k",
                _ => {
                    return Err(InfernixError::BackendError(format!(
                        "fused gate+up: unsupported format combo {:?}/{:?}", gate_fmt, up_fmt)));
                }
            };
            let func_name = module_name;
            let module = self.ctx.get_module(module_name)
                .ok_or_else(|| InfernixError::BackendError(format!("{} not loaded", module_name)))?;
            let func = module.load_function(func_name)
                .map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))?;
            let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(input).arg(gate_data).arg(up_data)
                    .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(num_blocks as i32))
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))
        }
    }

    /// Fused Q+K+V projection — single kernel launch for all three attention projections.
    /// Reads input ONCE from shared memory, processes Q, K, V rows in one grid.
    /// Saves 2 kernel launches per layer and keeps input in L2/SMEM.
    fn gpu_fused_qkv(&self, input: &CudaSlice<f32>,
                     q_data: &CudaSlice<u8>, k_data: &CudaSlice<u8>, v_data: &CudaSlice<u8>,
                     q_out: &mut CudaSlice<f32>, k_out: &mut CudaSlice<f32>, v_out: &mut CudaSlice<f32>,
                     q_rows: usize, kv_rows: usize, cols: usize,
                     q_blocks: usize, kv_blocks: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_fused_qkv_q5_0")
            .ok_or_else(|| InfernixError::BackendError("gemv_fused_qkv_q5_0 not loaded".into()))?;
        let func = module.load_function("gemv_fused_qkv_q5_0")
            .map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_q5_0: {}", e)))?;
        let total_rows = q_rows + 2 * kv_rows;
        let num_blocks = cols / 32;
        // smem: f32 input | int8 pre-quantized (align4) | f32 per-block scale
        let smem = ((cols * 4) + ((cols + 3) & !3) + num_blocks * 4) as u32;
        let grid = ((total_rows + 7) / 8) as u32;  // 8 rows per block
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(q_out).arg(k_out).arg(v_out)
                .arg(input)
                .arg(q_data).arg(k_data).arg(v_data)
                .arg(&(q_rows as i32)).arg(&(kv_rows as i32)).arg(&(cols as i32))
                .arg(&(q_blocks as i32)).arg(&(kv_blocks as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_q5_0: {}", e)))
    }

    /// Fused Q+K+V projection **with inline biases**. Saves 3 add_into launches
    /// per layer (Qwen2-family bias case). On 24-layer models that's 72 fewer
    /// kernel launches per decoded token — the dominant overhead on small
    /// models where each kernel's compute is too short to hide its dispatch.
    ///
    /// Bias buffers may be None; in that case we still launch the bias-aware
    /// kernel but pass `has_*=0` and a placeholder zero pointer. The compiled
    /// kernel takes the no-bias fast path inside (single branch on the host's
    /// has_bias flag), keeping the lane-0 store identical to the non-bias path.
    fn gpu_fused_qkv_bias(&self, input: &CudaSlice<f32>,
                          q_data: &CudaSlice<u8>, k_data: &CudaSlice<u8>, v_data: &CudaSlice<u8>,
                          q_out: &mut CudaSlice<f32>, k_out: &mut CudaSlice<f32>, v_out: &mut CudaSlice<f32>,
                          q_bias: Option<&CudaSlice<f32>>,
                          k_bias: Option<&CudaSlice<f32>>,
                          v_bias: Option<&CudaSlice<f32>>,
                          q_rows: usize, kv_rows: usize, cols: usize,
                          q_blocks: usize, kv_blocks: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_fused_qkv_q5_0")
            .ok_or_else(|| InfernixError::BackendError("gemv_fused_qkv_q5_0 not loaded".into()))?;
        let func = module.load_function("gemv_fused_qkv_q5_0_bias")
            .map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_q5_0_bias: {}", e)))?;
        let total_rows = q_rows + 2 * kv_rows;
        let num_blocks = cols / 32;
        let smem = ((cols * 4) + ((cols + 3) & !3) + num_blocks * 4) as u32;
        let grid = ((total_rows + 7) / 8) as u32;
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        // For "no bias" cases, the kernel needs a non-null pointer; the
        // `input` buffer works as a stand-in since `has_*=0` makes the kernel
        // skip reading it. We can't reuse q_out/k_out/v_out because they're
        // borrowed mutably below — and aliasing rules forbid handing the same
        // buffer in twice.
        let q_b_ptr = q_bias.unwrap_or(input);
        let k_b_ptr = k_bias.unwrap_or(input);
        let v_b_ptr = v_bias.unwrap_or(input);
        let has_q: i32 = if q_bias.is_some() { 1 } else { 0 };
        let has_k: i32 = if k_bias.is_some() { 1 } else { 0 };
        let has_v: i32 = if v_bias.is_some() { 1 } else { 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(q_out).arg(k_out).arg(v_out)
                .arg(input)
                .arg(q_data).arg(k_data).arg(v_data)
                .arg(q_b_ptr).arg(k_b_ptr).arg(v_b_ptr)
                .arg(&(q_rows as i32)).arg(&(kv_rows as i32)).arg(&(cols as i32))
                .arg(&(q_blocks as i32)).arg(&(kv_blocks as i32))
                .arg(&has_q).arg(&has_k).arg(&has_v)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_q5_0_bias: {}", e)))
    }

    /// Fused Q+K+V projection with mixed formats: Q5_0 for Q/K, Q8_0 for V.
    fn gpu_fused_qkv_mixed(&self, input: &CudaSlice<f32>,
                     q_data: &CudaSlice<u8>, k_data: &CudaSlice<u8>, v_data: &CudaSlice<u8>,
                     q_out: &mut CudaSlice<f32>, k_out: &mut CudaSlice<f32>, v_out: &mut CudaSlice<f32>,
                     q_rows: usize, kv_rows: usize, cols: usize,
                     q_blocks: usize, kv_blocks: usize, v_blocks: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_fused_qkv_mixed")
            .ok_or_else(|| InfernixError::BackendError("gemv_fused_qkv_mixed not loaded".into()))?;
        let func = module.load_function("gemv_fused_qkv_mixed")
            .map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_mixed: {}", e)))?;
        let total_rows = q_rows + 2 * kv_rows;
        let smem = (cols * 4) as u32;
        let cfg = LaunchConfig { grid_dim: (total_rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(q_out).arg(k_out).arg(v_out)
                .arg(input)
                .arg(q_data).arg(k_data).arg(v_data)
                .arg(&(q_rows as i32)).arg(&(kv_rows as i32)).arg(&(cols as i32))
                .arg(&(q_blocks as i32)).arg(&(kv_blocks as i32)).arg(&(v_blocks as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_fused_qkv_mixed: {}", e)))
    }

    /// GPU embedding lookup — writes into pre-allocated embed_buf.
    /// After this call, embed_buf contains the embedding for `token`.
    fn gpu_embedding_into(&self, token: u32, out: &mut CudaSlice<f32>, hidden_size: usize) -> Result<()> {
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise not loaded".into()))?;
        let func = module.load_function("copy_embedding")
            .map_err(|e| InfernixError::BackendError(format!("copy_embedding: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((hidden_size as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(out).arg(&self.embed_tokens).arg(&(token as i32)).arg(&(hidden_size as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("copy_embedding: {}", e)))
    }

    /// GPU argmax — downloads 1 i32 instead of 151K f32.
    /// Two-pass multi-block reduction (all 24 SMs) with a single-block fallback.
    pub fn gpu_argmax(&mut self) -> Result<u32> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_quant"))
            .ok_or_else(|| InfernixError::BackendError("no argmax module".into()))?;
        let vocab = self.spec.vocab_size;

        // Preferred: two-pass argmax_partial + argmax_final (saturates all SMs).
        if let (Ok(f_part), Ok(f_final)) =
            (module.load_function("argmax_partial"), module.load_function("argmax_final"))
        {
            let cfg1 = LaunchConfig { grid_dim: (ARGMAX_NPARTS as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                self.ctx.stream.launch_builder(&f_part)
                    .arg(&self.logits_buf)
                    .arg(&mut self.argmax_part_val)
                    .arg(&mut self.argmax_part_idx)
                    .arg(&(vocab as i32))
                    .launch(cfg1)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("argmax_partial: {}", e)))?;

            let cfg2 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                self.ctx.stream.launch_builder(&f_final)
                    .arg(&self.argmax_part_val)
                    .arg(&self.argmax_part_idx)
                    .arg(&mut self.argmax_out_buf)
                    .arg(&(ARGMAX_NPARTS as i32))
                    .launch(cfg2)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("argmax_final: {}", e)))?;

            let result = self.ctx.stream.clone_dtoh(&self.argmax_out_buf)
                .map_err(|e| InfernixError::BackendError(format!("argmax dtoh: {}", e)))?;
            return Ok(result[0] as u32);
        }

        // Fallback: single-block argmax_f32.
        let func = module.load_function("argmax_f32")
            .map_err(|e| InfernixError::BackendError(format!("argmax_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&self.logits_buf).arg(&mut self.argmax_out_buf).arg(&(vocab as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("argmax: {}", e)))?;
        let result = self.ctx.stream.clone_dtoh(&self.argmax_out_buf)
            .map_err(|e| InfernixError::BackendError(format!("argmax dtoh: {}", e)))?;
        Ok(result[0] as u32)
    }

    /// Sync GPU — force all queued kernels to complete.
    pub fn sync_gpu(&self) -> Result<()> {
        self.ctx.sync().map_err(|e| InfernixError::BackendError(e))
    }

    // ═══════════════════════════════════════════════════════════
    // CPU-SIDE HELPERS (load time only)
    // ═══════════════════════════════════════════════════════════

    fn f16_to_f32(h: u16) -> f32 {
        let sign = (h >> 15) & 1;
        let exp = (h >> 10) & 0x1F;
        let mant = h & 0x3FF;
        let f32_bits: u32 = if exp == 0 {
            if mant == 0 { (sign as u32) << 31 }
            else {
                let mut m = mant; let mut e = 1i32;
                while (m & 0x400) == 0 { m <<= 1; e -= 1; }
                m &= 0x3FF;
                (sign as u32) << 31 | ((e + 127 - 15) as u32) << 23 | (m as u32) << 13
            }
        } else if exp == 31 {
            (sign as u32) << 31 | 0x7F800000 | (mant as u32) << 13
        } else {
            (sign as u32) << 31 | ((exp as u32 + 127 - 15) << 23) | ((mant as u32) << 13)
        };
        f32::from_bits(f32_bits)
    }

    fn f32_to_f16_bytes(f: f32) -> [u8; 2] {
        let bits = f.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7FFFFF;
        let h: u16 = if exp < 113 {
            (sign | ((mant | 0x800000) >> (113 - exp)) >> 13) as u16
        } else if exp > 142 {
            (sign | 0x7C00) as u16
        } else {
            (sign | ((exp - 113) as u32) << 10 | mant >> 13) as u16
        };
        h.to_le_bytes()
    }

    fn dequant_to_f32(data: &[u8], n: usize, fmt: FfnFormat) -> Vec<f32> {
        // Helper: get_scale_min_k4 (port of ggml-quants.c:822-829). Decodes
        // the 12-byte packed scales/mins array used by Q4_K and Q5_K. `j`
        // ranges 0..7; returns the 6-bit scale and 6-bit min for that
        // sub-block.
        fn q5k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
            if j < 4 {
                (q[j] & 63, q[j + 4] & 63)
            } else {
                let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
                let m = (q[j + 4]  >> 4) | ((q[j    ] >> 6) << 4);
                (d, m)
            }
        }
        match fmt {
            FfnFormat::Q8_0 => {
                let nb = n / 32;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 34;
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
                    for i in 0..32 { out.push(d * data[off + 2 + i] as i8 as f32); }
                }
                out
            },
            FfnFormat::Q5_0 => {
                let nb = n / 32;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 22;
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
                    let qh = &data[off+2..off+6];
                    let qs = &data[off+6..off+22];
                    for i in 0..32 {
                        let q4 = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                        let hi = ((qh[i/8] >> (i%8)) & 1) as u32;
                        let q = (q4 as u32 | (hi << 4)) as f32 - 16.0;
                        out.push(d * q);
                    }
                }
                out
            },
            FfnFormat::Q6_K => {
                // Q6_K block layout (210 bytes per 256 weights) — verified against llama.cpp convert.cu
                //   ql[128] at off+0    — lower 4 bits
                //   qh[64]  at off+128  — upper 2 bits
                //   scales[16] at off+192 — int8 scales
                //   d (f16) at off+208  — super-block scale
                //
                // Weight layout: 2 halves (ip=0,1) x 4 groups (k=0..3) x 32 elements (j=0..31)
                //   k=0: ql[64*ip + 0..31] lo nibble, qh[32*ip + 0..31] bits[1:0]
                //   k=1: ql[64*ip + 32..63] lo nibble, qh[32*ip + 0..31] bits[3:2]
                //   k=2: ql[64*ip + 0..31] hi nibble, qh[32*ip + 0..31] bits[5:4]
                //   k=3: ql[64*ip + 32..63] hi nibble, qh[32*ip + 0..31] bits[7:6]
                let nb = n / 256;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 210;
                    let ql = &data[off..off+128];
                    let qh = &data[off+128..off+192];
                    let scales = &data[off+192..off+208];
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off+208], data[off+209]]));
                    for i in 0..256 {
                        let ip = i / 128;       // 0 or 1
                        let k = (i % 128) / 32; // 0..3
                        let j = i % 32;         // 0..31
                        let ql_idx = ip * 64 + (k % 2) * 32 + j;
                        let nibble = k / 2; // 0 for k=0,1; 1 for k=2,3
                        let lo = ((ql[ql_idx] >> (nibble * 4)) & 0x0F) as u32;
                        let qh_idx = ip * 32 + j;
                        let hi = ((qh[qh_idx] >> (k * 2)) & 0x03) as u32;
                        let q = (lo | (hi << 4)) as f32 - 32.0;
                        let sc_idx = ip * 8 + j / 16 + k * 2;
                        let sc = scales[sc_idx] as i8 as f32;
                        out.push(d * sc * q);
                    }
                }
                out
            },
            // ── Q2_K — port of dequantize_row_q2_K (ggml-quants.c:903-933) ──
            // Block: scales[16] @0 | qs[64] @16 | d(f16) @80 | dmin(f16) @82
            // 16 sub-blocks of 16 weights. Each `scales[is]` packs scale (low
            // nibble) + min (high nibble), both 4-bit unsigned.
            FfnFormat::Q2_K => {
                let nb = n / 256;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 84;
                    let d    = Self::f16_to_f32(u16::from_le_bytes([data[off+80], data[off+81]]));
                    let dmin = Self::f16_to_f32(u16::from_le_bytes([data[off+82], data[off+83]]));
                    let scales = &data[off..off+16];
                    let mut q = &data[off+16..off+80];   // 64 bytes of qs
                    let mut is: usize = 0;
                    for _n_ in (0..256).step_by(128) {
                        let mut shift = 0;
                        for _j in 0..4 {
                            let sc = scales[is]; is += 1;
                            let dl = d * (sc & 0xF) as f32;
                            let ml = dmin * (sc >> 4) as f32;
                            for l in 0..16 {
                                let v = ((q[l] >> shift) & 3) as f32;
                                out.push(dl * v - ml);
                            }
                            let sc = scales[is]; is += 1;
                            let dl = d * (sc & 0xF) as f32;
                            let ml = dmin * (sc >> 4) as f32;
                            for l in 0..16 {
                                let v = ((q[l+16] >> shift) & 3) as f32;
                                out.push(dl * v - ml);
                            }
                            shift += 2;
                        }
                        q = &q[32..];
                    }
                }
                out
            },
            // ── Q3_K — port of dequantize_row_q3_K (ggml-quants.c:1247-1295) ──
            // Block: hmask[32] @0 | qs[64] @32 | scales[12] @96 | d(f16) @108.
            // `scales[12]` is BIT-PACKED: a 12-byte buffer that decodes to 16
            // signed 6-bit scales via the kmask1/kmask2 reshuffle. Quant value
            // is 3-bit signed: 2 bits from qs + 1 high bit from hmask, then
            // subtract 4 to shift to signed range.
            FfnFormat::Q3_K => {
                let nb = n / 256;
                let mut out = Vec::with_capacity(n);
                let kmask1: u32 = 0x03030303;
                let kmask2: u32 = 0x0f0f0f0f;
                for b in 0..nb {
                    let off = b * 110;
                    let d_all = Self::f16_to_f32(u16::from_le_bytes([data[off+108], data[off+109]]));
                    let hmask = &data[off..off+32];
                    let mut q = &data[off+32..off+96];      // 64 bytes
                    let raw   = &data[off+96..off+108];     // 12-byte packed scales
                    // Decode scales: replicate the 6-bit shuffle from line 1265-1270.
                    let mut aux: [u32; 4] = [0; 4];
                    aux[0] = u32::from_le_bytes([raw[0], raw[1], raw[2],  raw[3]]);
                    aux[1] = u32::from_le_bytes([raw[4], raw[5], raw[6],  raw[7]]);
                    aux[2] = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
                    aux[3] = 0;
                    let tmp = aux[2];
                    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                    aux[0] = ( aux[0]       & kmask2) | (((tmp >> 0) & kmask1) << 4);
                    aux[1] = ( aux[1]       & kmask2) | (((tmp >> 2) & kmask1) << 4);
                    let mut scales = [0i8; 16];
                    for i in 0..4 {
                        let bs = aux[i].to_le_bytes();
                        for k in 0..4 { scales[i*4 + k] = bs[k] as i8; }
                    }
                    let mut m: u8 = 1;
                    let mut is: usize = 0;
                    for _n_ in (0..256).step_by(128) {
                        let mut shift = 0;
                        for _j in 0..4 {
                            let dl = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                            for l in 0..16 {
                                let lo = ((q[l] >> shift) & 3) as i32;
                                let hi = if (hmask[l] & m) != 0 { 0i32 } else { 4 };
                                out.push(dl * (lo - hi) as f32);
                            }
                            let dl = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                            for l in 0..16 {
                                let lo = ((q[l+16] >> shift) & 3) as i32;
                                let hi = if (hmask[l+16] & m) != 0 { 0i32 } else { 4 };
                                out.push(dl * (lo - hi) as f32);
                            }
                            shift += 2;
                            m <<= 1;
                        }
                        q = &q[32..];
                    }
                }
                out
            },
            // ── Q5_K — port of dequantize_row_q5_K (ggml-quants.c:1673-1697) ──
            // Block: d(f16) @0 | dmin(f16) @2 | scales[12] @4 | qh[32] @16 |
            // qs[128] @48. Scales/mins decoded via get_scale_min_k4 (same as
            // Q4_K). Quant value is 5-bit: 4 low bits from qs + 1 high bit
            // from qh.
            FfnFormat::Q5_K => {
                let nb = n / 256;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 176;
                    let d    = Self::f16_to_f32(u16::from_le_bytes([data[off],   data[off+1]]));
                    let dmin = Self::f16_to_f32(u16::from_le_bytes([data[off+2], data[off+3]]));
                    let scales = &data[off+4..off+16];
                    let qh     = &data[off+16..off+48];
                    let mut ql = &data[off+48..off+176];    // 128 bytes
                    let mut is: usize = 0;
                    let mut u1: u8 = 1;
                    let mut u2: u8 = 2;
                    for _j in (0..256).step_by(64) {
                        let (sc, m) = q5k_scale_min(is + 0, scales);
                        let d1 = d * sc as f32;
                        let m1 = dmin * m as f32;
                        let (sc, m) = q5k_scale_min(is + 1, scales);
                        let d2 = d * sc as f32;
                        let m2 = dmin * m as f32;
                        for l in 0..32 {
                            let bit = if qh[l] & u1 != 0 { 16 } else { 0 };
                            let v = ((ql[l] & 0x0F) as i32 + bit) as f32;
                            out.push(d1 * v - m1);
                        }
                        for l in 0..32 {
                            let bit = if qh[l] & u2 != 0 { 16 } else { 0 };
                            let v = ((ql[l] >> 4) as i32 + bit) as f32;
                            out.push(d2 * v - m2);
                        }
                        ql = &ql[32..];
                        is += 2;
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
                out
            },
            FfnFormat::Q4_K => {
                let nb = n / 256;
                let mut out = Vec::with_capacity(n);
                for b in 0..nb {
                    let off = b * 144;
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
                    let dmin = Self::f16_to_f32(u16::from_le_bytes([data[off+2], data[off+3]]));
                    let scales = &data[off+4..off+16];
                    let qs = &data[off+16..off+144];
                    let mut sc = [0u8; 8]; let mut mn = [0u8; 8];
                    for j in 0..8 {
                        if j < 4 { sc[j] = scales[j] & 63; mn[j] = scales[j+4] & 63; }
                        else { sc[j] = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4); mn[j] = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4); }
                    }
                    for i in 0..256 {
                        let ig = i / 32;
                        let lo = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                        out.push(d * sc[ig] as f32 * lo as f32 - dmin * mn[ig] as f32);
                    }
                }
                out
            },
            _ => vec![0.0f32; n],
        }
    }

    fn quantize_f32_to_q5_0(data: &[f32]) -> Vec<u8> {
        let n = data.len();
        let nb = n / 32;
        let mut out = vec![0u8; nb * 22];
        for b in 0..nb {
            let base = b * 32;
            let off = b * 22;
            let mut amax = 0.0f32;
            for i in 0..32 { let v = data[base+i].abs(); if v > amax { amax = v; } }
            let d = amax / 15.0f32;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let d_bytes = Self::f32_to_f16_bytes(d);
            out[off] = d_bytes[0]; out[off+1] = d_bytes[1];
            let mut qh = [0u8; 4]; let mut qs = [0u8; 16];
            // Canonical GGUF Q5_0 layout (matches dot_q50 / from_q5_0):
            //   value j (0..15)   -> qs[j] low nibble,  qh bit j
            //   value j+16        -> qs[j] high nibble, qh bit j+16
            for i in 0..32 {
                let q = ((data[base+i] * id).round() as i32 + 16).clamp(0, 31) as u32;
                if i < 16 {
                    qs[i] |= (q & 0x0F) as u8;
                } else {
                    qs[i - 16] |= ((q & 0x0F) as u8) << 4;
                }
                qh[i/8] |= (((q >> 4) & 1) as u8) << (i%8);
            }
            out[off+2..off+6].copy_from_slice(&qh);
            out[off+6..off+22].copy_from_slice(&qs);
        }
        out
    }

    // ═══════════════════════════════════════════════════════════
    // PUBLIC API — generate, forward_gpu, set_flags
    // ═══════════════════════════════════════════════════════════

    /// Set engine flags (call before inference to control optimization behavior).
    pub fn set_flags(&mut self, flags: EngineFlags) {
        self.flags = flags;
    }

    // ═══════════════════════════════════════════════════════════
    // CUDA GRAPH DECODE — capture decode forward, replay with 1 CPU call
    // ═══════════════════════════════════════════════════════════

    /// Graph-compatible attention decode — reads kv_len from GPU pos_buf.
    fn gpu_attn_decode_graph(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                              output: &mut CudaSlice<f32>) -> Result<()> {
        let module = self.ctx.get_module("graph_attn")
            .ok_or_else(|| InfernixError::BackendError("graph_attn not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("attn_decode_pos: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Flash-decoding shared layout: Q[head_dim] + per-warp {m,l} + per-warp
        // O[head_dim]. 8 warps per 256-thread block → (head_dim+2*8+8*head_dim)*4.
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(&self.pos_buf)  // kv_len read from GPU pos_buf
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("attn_decode_pos: {}", e)))
    }

    /// Gemma2 softcap-aware attention decode. Same online-softmax envelope
    /// as `gpu_attn_decode_graph`, plus the per-step `s = tanh(s/cap)*cap`
    /// bounding on the raw QK·scale logit. Dispatched when
    /// `arch_variant.attn_softcap > 0.0`. `softcap` is the per-model
    /// constant from `<arch>.attn_logit_softcapping` (e.g. 50.0 for
    /// Gemma2-27B).
    fn gpu_attn_decode_graph_softcap(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                                       output: &mut CudaSlice<f32>, softcap: f32) -> Result<()> {
        let module = self.ctx.get_module("graph_attn_softcap")
            .ok_or_else(|| InfernixError::BackendError(
                "graph_attn_softcap not loaded — model expected \
                 attn_logit_softcapping > 0 (Gemma2). Set \
                 arch_variant.attn_softcap and retry.".into()))?;
        let func = module.load_function("flash_attn_decode_pos_softcap_f32")
            .map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_softcap: {e}")))?;
        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(&self.pos_buf)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .arg(&softcap)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_softcap: {e}")))
    }

    /// Graph-compatible V cache store (f16). Same shape/dispatch as the f32
    /// version, just writes f16 cache via inline-PTX cvt.rn.f16.f32.
    fn gpu_store_cache_graph_f16(&self, cache: &mut CudaSlice<half::f16>, src: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("graph_cache_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_cache_f16 not loaded".into()))?;
        let func = module.load_function("store_to_cache_pos_f16")
            .map_err(|e| InfernixError::BackendError(format!("store_cache_pos_f16: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf).arg(&(self.kv_dim as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_cache_pos_f16: {}", e)))
    }

    /// Fused RoPE + f16 K-cache store. Same algorithm as
    /// `gpu_rope_and_store`; output cache is f16 (cvt.rn.f16.f32 inline).
    fn gpu_rope_and_store_f16(&self, cache: &mut CudaSlice<half::f16>, src: &CudaSlice<f32>,
                               num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("fused_rope_store_f16")
            .ok_or_else(|| InfernixError::BackendError("fused_rope_store_f16 not loaded".into()))?;
        let func = module.load_function("rope_and_store_cache_f16")
            .map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache_f16: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf)
                .arg(&(num_kv_heads as i32)).arg(&(head_dim as i32)).arg(&(kv_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_and_store_f16: {}", e)))
    }

    /// Flash-decode attention reading f16 KV cache. Inline dequant; the host
    /// kernel signature mirrors `gpu_attn_decode_graph` so the caller swaps
    /// only the cache pointer types.
    fn gpu_attn_decode_graph_f16(&self, q: &CudaSlice<f32>,
                                   k: &CudaSlice<half::f16>, v: &CudaSlice<half::f16>,
                                   output: &mut CudaSlice<f32>) -> Result<()> {
        let module = self.ctx.get_module("graph_attn_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_attn_f16 not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_pos_f16kv")
            .map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_f16kv: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(&self.pos_buf)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_f16kv: {}", e)))
    }

    /// Graph-compatible V cache store — offset computed from pos_buf on GPU.
    fn gpu_store_cache_graph(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("graph_cache")
            .ok_or_else(|| InfernixError::BackendError("graph_cache not loaded".into()))?;
        let func = module.load_function("store_to_cache_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("store_cache_pos: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf).arg(&(self.kv_dim as i32)).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_cache_pos: {}", e)))
    }

    /// Graph-compatible forward decode — no MITM, no timing, reads pos from GPU.
    pub fn forward_decode(&mut self) -> Result<()> {
        self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;
        // Gemma family: scale the input embedding by sqrt(n_embd).
        // (llama.cpp src/models/gemma2.cpp embed_scale.) Other arches set
        // embed_scale=1.0 in ArchVariant so this is a no-op.
        let embed_scale = self.arch_variant.embed_scale;
        if embed_scale != 1.0 {
            // Raw pointer dance avoids the self-borrow conflict the safe API
            // would create (gpu_scale_inplace borrows &self for ctx).
            let hidden_for_scale = &mut self.hidden_buf as *mut CudaSlice<f32>;
            unsafe { self.gpu_scale_inplace(&mut *hidden_for_scale, embed_scale)?; }
        }

        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let q_ptr = &mut self.q_buf as *mut CudaSlice<f32>;
        let k_ptr = &mut self.k_buf as *mut CudaSlice<f32>;
        let v_ptr = &mut self.v_buf as *mut CudaSlice<f32>;
        let gate_ptr = &mut self.gate_buf as *mut CudaSlice<f32>;
        let up_ptr = &mut self.up_buf as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let lm_head_ptr = &self.lm_head as *const CudaSlice<half::f16>;
        // KV cache dispatch — kv_f16 picks the f16 variant. Both Vecs exist
        // as fields; only the active side is populated.
        let kv_f16 = self.kv_f16;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let moe_logits_ptr = self.moe_logits_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_ids_ptr = self.moe_ids_buf.as_mut().map(|b| b as *mut CudaSlice<i32>);
        let moe_w_ptr = self.moe_w_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_eout_ptr = self.moe_eout_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_acc_ptr = self.moe_acc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let conv_state_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_state_ptr = &mut self.ssm_state as *mut Vec<CudaSlice<f32>>;
        let mamba_xin_ptr = self.mamba_xin_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_zx_ptr = self.mamba_zx_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xc_ptr = self.mamba_xc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_y_ptr = self.mamba_y_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_o_ptr = self.mamba_o_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);

        let kv_dim = self.kv_dim;
        let head_dim = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let freq_base = self.spec.rope_theta;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            unsafe {
                let hidden = &mut *hidden_ptr;
                let scratch = &mut *scratch_ptr;
                let q = &mut *q_ptr;
                let k = &mut *k_ptr;
                let v = &mut *v_ptr;
                let gate = &mut *gate_ptr;
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                let k_cache_f16 = &mut *k_cache_f16_ptr;
                let v_cache_f16 = &mut *v_cache_f16_ptr;

                // [1] Pre-norm
                self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;

                // [1b] Hybrid (falcon-h1): stash norm output for the SSM branch
                if layer.mamba.is_some() {
                    if let Some(xin) = mamba_xin_ptr {
                        self.ctx.stream.memcpy_dtod(&*scratch, &mut *xin)
                            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {e}")))?;
                    }
                }

                // [2 + 2b] QKV projections + biases — single launch on the
                // Q5_0 fast path (Qwen2/2.5/3 family). The bias variant of
                // gemv_fused_qkv_q5_0 folds the Qwen-style q/k/v biases into
                // the lane-0 store, so 4 launches collapse into 1 (saves 72
                // launches per token on a 24-layer model).
                if layer.q_fmt == FfnFormat::Q5_0 && layer.k_fmt == FfnFormat::Q5_0 && layer.v_fmt == FfnFormat::Q5_0
                   && layer.k_rows == layer.v_rows && layer.k_cols == layer.q_cols && layer.k_blocks == layer.v_blocks {
                    self.gpu_fused_qkv_bias(scratch, &layer.q_proj, &layer.k_proj, &layer.v_proj,
                                            q, k, v,
                                            layer.q_bias.as_ref(), layer.k_bias.as_ref(), layer.v_bias.as_ref(),
                                            layer.q_rows, layer.k_rows, layer.q_cols,
                                            layer.q_blocks, layer.k_blocks)?;
                } else {
                    self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                    self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                    self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;
                    // Bias adds remain separate on the non-Q5_0 path until
                    // those gemv kernels grow inline bias support.
                    if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                    if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                    if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }
                }

                // [2c] QK-norm — arch_variant.qk_norm_per_head dispatches:
                //   per-head: Qwen3 / Qwen3-MoE / Qwen3.5 family.
                //   full-vec: OLMoE / Llama4.
                let per_head = self.arch_variant.qk_norm_per_head;
                if let Some(ref qn) = layer.q_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(q_ptr as *const CudaSlice<f32>), qn, q,
                                                    num_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), qn, q)?;
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(k_ptr as *const CudaSlice<f32>), kn, k,
                                                    num_kv_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(k_ptr as *const CudaSlice<f32>), kn, k)?;
                    }
                }

                // [3] RoPE on Q
                self.gpu_rope(q, num_heads, head_dim, freq_base)?;

                // [4-6] KV store + attention — f16 or f32 path depending on
                // `kv_f16`. F16 path halves K and V DRAM bytes inside attn;
                // numerics use cvt.rn.f16.f32 on store, cvt.f32.f16 on read.
                let attn_softcap = self.arch_variant.attn_softcap;
                if kv_f16 {
                    self.gpu_rope_and_store_f16(&mut k_cache_f16[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph_f16(&mut v_cache_f16[layer_idx], v, kv_dim)?;
                    // f16 KV + softcap: not yet wired (would need a 4th
                    // attn kernel variant); fall back to non-softcap on
                    // the f16 path. Matters only for Gemma2 + INFERNIX_KV_F16.
                    self.gpu_attn_decode_graph_f16(q,
                        &k_cache_f16[layer_idx], &v_cache_f16[layer_idx], scratch)?;
                } else {
                    self.gpu_rope_and_store(&mut k_cache[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph(&mut v_cache[layer_idx], v, kv_dim)?;
                    if attn_softcap > 0.0 {
                        // Gemma2: tanh-bound attention logits at ±softcap
                        // before online softmax. Implements gemma2.cpp's
                        // ggml_scale + ggml_tanh + ggml_scale block inline.
                        self.gpu_attn_decode_graph_softcap(q,
                            &k_cache[layer_idx], &v_cache[layer_idx], scratch, attn_softcap)?;
                    } else {
                        self.gpu_attn_decode_graph(q,
                            &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;
                    }
                }

                // [7] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;

                // [7b] Post-attn-norm — Gemma2/3 sandwich norm on the attn
                // output BEFORE it joins the residual. In-place rms_norm via
                // const+mut alias trick (the kernel computes variance fully
                // before writing back).
                if let Some(ref pan) = layer.post_attn_norm {
                    self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), pan, q)?;
                }

                // [8] Fused residual + FFN norm
                self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;

                // [9] FFN: dense fused Gate+Up+SiLU*mul + Down, or MoE expert routing
                match &layer.ffn {
                    FfnKind::Dense(d) => {
                        let fused_result = self.gpu_fused_gate_up(
                            scratch, &d.gate.buf, &d.up.buf, gate,
                            d.gate.rows, d.gate.cols, d.gate.blocks,
                            d.gate.fmt, d.up.fmt,
                        );
                        if fused_result.is_err() {
                            let up = &mut *up_ptr;
                            self.gpu_gemv(scratch, &d.gate.buf, gate, d.gate.rows, d.gate.cols, d.gate.blocks, d.gate.fmt)?;
                            self.gpu_gemv(scratch, &d.up.buf, up, d.up.rows, d.up.cols, d.up.blocks, d.up.fmt)?;
                            self.gpu_silu_mul(gate, up)?;
                        }

                        // [10] Down projection + (optional Gemma post-FFN-norm) + residual
                        let scratch2 = &mut *scratch_ptr;
                        self.gpu_gemv(gate, &d.down.buf, scratch2, d.down.rows, d.down.cols, d.down.blocks, d.down.fmt)?;
                        if let Some(ref pfn) = layer.post_ffn_norm {
                            self.gpu_rms_norm_into(&*(scratch_ptr as *const CudaSlice<f32>), pfn, scratch2)?;
                        }
                        self.gpu_add_into(hidden, scratch2)?;
                    }
                    FfnKind::Moe(m) => {
                        let up = &mut *up_ptr;
                        let (Some(lg), Some(ids), Some(w), Some(eo), Some(acc)) =
                            (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_eout_ptr, moe_acc_ptr)
                        else {
                            return Err(InfernixError::BackendError("MoE buffers not allocated".into()));
                        };
                        self.gpu_moe_ffn(m, scratch, gate, up,
                            &mut *lg, &mut *ids, &mut *w, &mut *eo, &mut *acc, hidden)?;
                    }
                }
            }
        }

        // Final RMSNorm + LM head + (optional Gemma2 final-logit softcap)
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            self.gpu_lm_head(scratch, &*lm_head_ptr, &mut *logits_ptr, self.spec.vocab_size, self.spec.hidden_size)?;
            if self.arch_variant.final_logit_softcap > 0.0 {
                self.gpu_softcap_inplace(&mut *logits_ptr, self.arch_variant.final_logit_softcap)?;
            }
        }

        Ok(())
    }

    /// Check whether the model's dense-FFN layers are uniformly Q4_K with
    /// 256-aligned columns — the precondition for the batched n=2 FFN path.
    /// Mamba/SSM layers and MoE layers disqualify (different code paths).
    /// Computed in O(layers) once per call; cheap.
    fn n2_batched_eligible(&self) -> bool {
        for layer in &self.layers {
            // Mamba/hybrid: SSM state has no batched n2 path yet.
            if layer.mamba.is_some() { return false; }
            match &layer.ffn {
                FfnKind::Dense(d) => {
                    if !matches!(d.gate.fmt, FfnFormat::Q4_K) { return false; }
                    if !matches!(d.up.fmt,   FfnFormat::Q4_K) { return false; }
                    if !matches!(d.down.fmt, FfnFormat::Q4_K) { return false; }
                    if d.gate.cols % 256 != 0 { return false; }
                    if d.down.cols % 256 != 0 { return false; }
                }
                // MoE: per-token expert routing differs, no batched n2 path yet.
                FfnKind::Moe(_) => return false,
            }
        }
        true
    }

    /// **P2.2 — batched n=2 forward for speculative decode.**
    ///
    /// Same math as running `forward_decode` twice at positions `pos` and `pos+1`,
    /// but the FFN block (gate+up+silu*mul + down) reads each weight tile ONCE
    /// and computes against BOTH tokens' activations packed into the shared Q8_1
    /// scratch. Since decode is BW-bound (weights >> activations in DRAM bytes),
    /// this ~halves FFN weight traffic per token-pair → ~2× FFN tok/s when the
    /// draft is accepted.
    ///
    /// Token layout while in this method:
    ///   • `hidden_buf`    — token 0's running residual (caller writes embedding)
    ///   • `hidden_buf_t1` — token 1's running residual (caller writes embedding)
    /// Attention runs sequentially per token (small DRAM ratio, can't batch
    /// trivially with shared KV). FFN runs batched per layer.
    ///
    /// Output: writes `logits_buf` with token 0's logits at the end of the call;
    /// token 1's logits must be computed by the caller (it's a two-pass LM head
    /// on `hidden_buf` and `hidden_buf_t1`). The wrapper
    /// `embed_and_forward_decode_n2_batched` returns both.
    ///
    /// Eligibility: dense Q4_K layers only (see `n2_batched_eligible`). Caller
    /// must check before invoking; this method debug_asserts the same condition.
    pub fn forward_decode_n2_batched(&mut self, pos: usize) -> Result<()> {
        debug_assert!(self.n2_batched_eligible(),
            "forward_decode_n2_batched called on ineligible model — caller must check n2_batched_eligible()");

        // WP-05 bounds check — both pos and pos+1 must fit in the KV cache.
        if pos + 1 >= self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: pos+1={} >= max_seq_len={} \
                 (extend with INFERNIX_CTX_SIZE)",
                pos + 1, self.max_seq_len
            )));
        }

        let hidden_dim = self.spec.hidden_size;
        let kv_dim = self.kv_dim;
        let head_dim = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let freq_base = self.spec.rope_theta;

        // Raw pointers to side-step the &self + &mut self.field borrow rules.
        let hidden_t0_ptr  = &mut self.hidden_buf       as *mut CudaSlice<f32>;
        let hidden_t1_ptr  = &mut self.hidden_buf_t1    as *mut CudaSlice<f32>;
        let scratch_ptr    = &mut self.scratch          as *mut CudaSlice<f32>;
        let q_ptr          = &mut self.q_buf            as *mut CudaSlice<f32>;
        let k_ptr          = &mut self.k_buf            as *mut CudaSlice<f32>;
        let v_ptr          = &mut self.v_buf            as *mut CudaSlice<f32>;
        let scratch_n2_ptr = &mut self.scratch_n2       as *mut CudaSlice<f32>;
        let gate_n2_ptr    = &mut self.gate_buf_n2      as *mut CudaSlice<f32>;
        let logits_ptr     = &mut self.logits_buf       as *mut CudaSlice<f32>;
        let lm_head_ptr    = &self.lm_head              as *const CudaSlice<half::f16>;
        let kv_f16 = self.kv_f16;
        let k_cache_ptr     = &mut self.k_cache          as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr     = &mut self.v_cache          as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16      as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16      as *mut Vec<CudaSlice<half::f16>>;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            unsafe {
                let hidden_t0 = &mut *hidden_t0_ptr;
                let hidden_t1 = &mut *hidden_t1_ptr;
                let scratch   = &mut *scratch_ptr;
                let q         = &mut *q_ptr;
                let k         = &mut *k_ptr;
                let v         = &mut *v_ptr;
                let scratch_n2 = &mut *scratch_n2_ptr;
                let gate_n2    = &mut *gate_n2_ptr;
                let k_cache    = &mut *k_cache_ptr;
                let v_cache    = &mut *v_cache_ptr;
                let k_cache_f16 = &mut *k_cache_f16_ptr;
                let v_cache_f16 = &mut *v_cache_f16_ptr;

                // ═══ TOKEN 0 ATTENTION (pos) ═══════════════════════════════
                let pos0 = [pos as i32];
                self.ctx.memcpy_htod_i32(&pos0, &mut self.pos_buf)
                    .map_err(|e| InfernixError::BackendError(e))?;

                // [1] Pre-norm into single-token scratch
                self.gpu_rms_norm_into(hidden_t0, &layer.attn_norm, scratch)?;

                // [2] QKV
                self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;

                // [2b] QKV bias
                if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }

                // [2c] QK-norm (per-head or full-vec dispatched on arch_variant)
                let per_head = self.arch_variant.qk_norm_per_head;
                if let Some(ref qn) = layer.q_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(q_ptr as *const CudaSlice<f32>), qn, q, num_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), qn, q)?;
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(k_ptr as *const CudaSlice<f32>), kn, k, num_kv_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(k_ptr as *const CudaSlice<f32>), kn, k)?;
                    }
                }

                // [3] RoPE Q (reads pos_buf = pos)
                self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                // [4-6] KV store + attention — f16 dispatch.
                if kv_f16 {
                    self.gpu_rope_and_store_f16(&mut k_cache_f16[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph_f16(&mut v_cache_f16[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph_f16(q,
                        &k_cache_f16[layer_idx], &v_cache_f16[layer_idx], scratch)?;
                } else {
                    self.gpu_rope_and_store(&mut k_cache[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph(&mut v_cache[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;
                }
                // [7] O-proj — output back to q
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                // [8] Fused residual + FFN-norm → write into scratch_n2[0..hidden]
                self.gpu_fused_residual_rmsnorm_into_offset(hidden_t0, &*q, &layer.ffn_norm, scratch_n2, 0)?;

                // ═══ TOKEN 1 ATTENTION (pos+1) ═════════════════════════════
                let pos1 = [(pos + 1) as i32];
                self.ctx.memcpy_htod_i32(&pos1, &mut self.pos_buf)
                    .map_err(|e| InfernixError::BackendError(e))?;

                self.gpu_rms_norm_into(hidden_t1, &layer.attn_norm, scratch)?;

                self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;

                if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }

                if let Some(ref qn) = layer.q_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(q_ptr as *const CudaSlice<f32>), qn, q, num_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), qn, q)?;
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    if per_head {
                        self.gpu_rms_norm_per_head(&*(k_ptr as *const CudaSlice<f32>), kn, k, num_kv_heads, head_dim)?;
                    } else {
                        self.gpu_rms_norm_into(&*(k_ptr as *const CudaSlice<f32>), kn, k)?;
                    }
                }

                self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                if kv_f16 {
                    self.gpu_rope_and_store_f16(&mut k_cache_f16[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph_f16(&mut v_cache_f16[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph_f16(q,
                        &k_cache_f16[layer_idx], &v_cache_f16[layer_idx], scratch)?;
                } else {
                    self.gpu_rope_and_store(&mut k_cache[layer_idx], k,
                        num_kv_heads, head_dim, kv_dim, freq_base)?;
                    self.gpu_store_cache_graph(&mut v_cache[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;
                }
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                // FFN-norm output for token 1 → scratch_n2[hidden..2*hidden]
                self.gpu_fused_residual_rmsnorm_into_offset(hidden_t1, &*q, &layer.ffn_norm, scratch_n2, hidden_dim)?;

                // ═══ BATCHED FFN ═══════════════════════════════════════════
                // scratch_n2 now holds [t0_norm | t1_norm] (each `hidden_dim`).
                // We quantize the full 2*hidden f32 buffer to Q8_1 in ONE pass:
                // bytes [0..(hidden/32)*36) for token 0, bytes [(hidden/32)*36..)
                // for token 1 — which is exactly the layout the n=2 mmvq kernels
                // expect via the `act_stride_bytes` argument.
                match &layer.ffn {
                    FfnKind::Dense(d) => {
                        let inter = d.gate.rows;
                        debug_assert_eq!(d.gate.cols, hidden_dim);
                        debug_assert_eq!(d.down.cols, inter);
                        debug_assert_eq!(d.down.rows, hidden_dim);

                        // 1. Quantize both FFN-norm vectors into the shared Q8_1 scratch.
                        self.gpu_quantize_q8_1(&*scratch_n2, 2 * hidden_dim)?;
                        // 2. Single weight-DRAM pass: fused gate + up + silu*mul,
                        //    n=2 columns. Writes [t0_inter | t1_inter] to gate_n2.
                        self.gpu_gemv_q4k_mmvq_n2_gate_up(&d.gate.buf, &d.up.buf, gate_n2,
                                                          inter, hidden_dim)?;
                        // 3. Quantize the 2*inter gate_up outputs to Q8_1 for the down pass.
                        self.gpu_quantize_q8_1(&*gate_n2, 2 * inter)?;
                        // 4. Down GEMV n=2. Writes [t0_hidden | t1_hidden] to scratch_n2.
                        let act_stride_bytes = ((inter / 32) * 36) as u64;
                        self.gpu_gemv_q4k_mmvq_n2(&d.down.buf, scratch_n2, hidden_dim, inter,
                                                   act_stride_bytes)?;
                        // 5. Split residual add: one launch hits both running hiddens.
                        self.gpu_add_into_split(hidden_t0, hidden_t1, &*scratch_n2, hidden_dim)?;
                    }
                    FfnKind::Moe(_) => {
                        // Should be unreachable thanks to n2_batched_eligible.
                        return Err(InfernixError::BackendError(
                            "MoE in batched n2 forward — eligibility check failed".into()));
                    }
                }
            }
        }

        // Final norm + LM head for token 0 (caller downloads logits_buf first,
        // then asks for token 1 via `forward_decode_n2_batched_lm_head_t1`).
        unsafe {
            let hidden_t0 = &mut *hidden_t0_ptr;
            let scratch   = &mut *scratch_ptr;
            self.gpu_rms_norm_into(hidden_t0, &self.norm, scratch)?;
            self.gpu_lm_head(scratch, &*lm_head_ptr, &mut *logits_ptr,
                             self.spec.vocab_size, self.spec.hidden_size)?;
            if self.arch_variant.final_logit_softcap > 0.0 {
                self.gpu_softcap_inplace(&mut *logits_ptr, self.arch_variant.final_logit_softcap)?;
            }
        }
        Ok(())
    }

    /// Companion to `forward_decode_n2_batched`: runs the final norm + LM head
    /// for token 1 on `hidden_buf_t1` and writes the result to `logits_buf`.
    /// Split out so the wrapper can sync + download token 0's logits BEFORE
    /// clobbering `logits_buf` with token 1's.
    pub fn forward_decode_n2_batched_lm_head_t1(&mut self) -> Result<()> {
        let hidden_t1_ptr = &mut self.hidden_buf_t1 as *mut CudaSlice<f32>;
        let scratch_ptr   = &mut self.scratch       as *mut CudaSlice<f32>;
        let logits_ptr    = &mut self.logits_buf    as *mut CudaSlice<f32>;
        let lm_head_ptr   = &self.lm_head           as *const CudaSlice<half::f16>;
        unsafe {
            let hidden_t1 = &mut *hidden_t1_ptr;
            let scratch   = &mut *scratch_ptr;
            self.gpu_rms_norm_into(hidden_t1, &self.norm, scratch)?;
            self.gpu_lm_head(scratch, &*lm_head_ptr, &mut *logits_ptr,
                             self.spec.vocab_size, self.spec.hidden_size)?;
        }
        Ok(())
    }

    /// Capture CUDA graph for decode path on the MAIN compute stream.
    /// Uses RELAXED capture mode (llama.cpp pattern) — no separate stream needed.
    /// The graph captures forward_decode() kernels which all read pos from GPU pos_buf,
    /// making them graph-safe (pos changes between replays via H2D update before replay).
    pub fn capture_decode_graph(&mut self) -> Result<()> {
        if self.graph_captured { return Ok(()); }

        // CRITICAL: Sync stream before capture to ensure no pending work.
        // Without this, cuStreamBeginCapture returns Error 900 (UNJOINED)
        // because pending async operations create implicit stream dependencies.
        self.ctx.sync().map_err(|e| InfernixError::BackendError(e))?;

        // Capture on the MAIN stream — no separate stream swap needed.
        // RELAXED mode captures only ops on this stream, avoiding Error 900.
        let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);

        let self_ptr = self as *mut LlamaGpuModel;
        let graph = unsafe {
            CudaGraph::capture(stream_handle, || {
                let model = &mut *self_ptr;
                if let Err(e) = model.forward_decode() {
                    eprintln!("  [GRAPH] ERROR during capture: {}", e);
                }
            }).map_err(|e| InfernixError::BackendError(format!("graph capture: {}", e)))?
        };

        self.decode_graph = Some(graph);
        self.graph_captured = true;
        tracing::debug!("[GRAPH] CUDA graph captured on main stream (RELAXED mode)");
        Ok(())
    }

    /// Forward with CUDA graph replay. Falls back to forward_decode if graph not captured.
    /// Note: caller must upload pos to pos_buf before calling this.
    pub fn forward_with_graph(&mut self, pos: usize) -> Result<()> {
        // Upload pos to GPU (always needed, even for graph replay)
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;

        if let Some(ref graph) = self.decode_graph {
            // Replay graph — single CPU call for entire forward pass
            let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
            graph.replay(stream_handle)
                .map_err(|e| InfernixError::BackendError(format!("graph replay: {}", e)))?;
            Ok(())
        } else {
            // No graph yet — use graph-compatible forward_decode
            self.forward_decode()
        }
    }

    /// Forward pass for a single token — returns logits from GPU.
    pub fn forward_gpu(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden_dim = self.spec.hidden_size;
        let token = tokens[0];
        // Standalone call to avoid &self + &mut self.embed_buf conflict
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, hidden_dim)?;
        self.forward(tokens.len() - 1)?;
        self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(e))
    }

    /// Embed a token into embed_buf and run forward pass.
    pub fn embed_and_forward(&mut self, token: u32, pos: usize) -> Result<()> {
        // WP-05 + WP-07 guard — same as embed_and_forward_decode.
        if pos >= self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: pos={} >= max_seq_len={} \
                 (pass `-c N` ≥ {} to extend, or shorten the prompt)",
                pos, self.max_seq_len, pos + 1
            )));
        }
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;
        self.forward(pos)
    }

    /// Embed + forward_decode — clean path without graph, MITM, or timing overhead.
    /// Used by bench for steady-state decode measurement.
    pub fn embed_and_forward_decode(&mut self, token: u32, pos: usize) -> Result<()> {
        // WP-05 + WP-07 guard: writing past the KV cache buffer triggers
        // CUDA_ERROR_ILLEGAL_ADDRESS. max_seq_len is the allocated capacity per
        // layer (kv_dim × max_seq_len floats per layer); pos must be in range.
        if pos >= self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: pos={} >= max_seq_len={} \
                 (set INFERNIX_CTX_SIZE or pass `-c N` ≥ {} to extend)",
                pos, self.max_seq_len, pos + 1
            )));
        }
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;
        self.forward_decode()
    }

    /// Speculative-decode 2-token forward — returns logits for BOTH tokens.
    ///
    /// CURRENT IMPLEMENTATION (P2.2 step 1): sequential. Calls forward_decode
    /// twice back-to-back; KV cache at `pos` and `pos+1` is populated normally.
    /// This is the **API surface** for the spec-decode driver — it gives the
    /// caller `(logits_at_pos, logits_at_pos+1)` so it can compare the
    /// model's actual argmax-at-pos with the draft prediction.
    ///
    /// NEXT STEP (P2.2 step 2 — next turn): replace the FFN block with the
    /// batched n=2 kernels (`gpu_gemv_q4k_mmvq_n2_gate_up` + `gpu_gemv_q4k_mmvq_n2`
    /// for down). That's what actually amortizes weight reads across the 2
    /// tokens and breaks the BW ceiling toward 800 tok/s.
    ///
    /// CAVEAT — Mamba/SSM models: the recurrent state advances on both calls.
    /// If the driver rejects the speculation, the conv_state / ssm_state at
    /// pos+1 are NOT rolled back here (would need save/restore). Mamba2-style
    /// models need a guard in the driver; for plain attention (Llama/Qwen) the
    /// KV cache at pos+1 is overwritten naturally on the next forward call.
    pub fn embed_and_forward_decode_n2_seq(
        &mut self, t0: u32, t1: u32, pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // P2.2 fast path: if the model is uniformly dense Q4_K we run the
        // batched n=2 forward, which amortizes the FFN weight DRAM read across
        // both tokens (single pass over gate / up / down for the layer pair).
        // Falls back to the safe sequential path for MoE, Mamba/hybrid, and
        // non-Q4_K dense layers. Opt-out via INFERNIX_NO_N2_BATCH=1 for A/B.
        let use_batched = std::env::var("INFERNIX_NO_N2_BATCH").is_err()
            && self.n2_batched_eligible();
        if std::env::var("INFERNIX_N2_DEBUG").is_ok() {
            eprintln!("  [n2] pos={} eligible={} batched_taken={}",
                pos, self.n2_batched_eligible(), use_batched);
        }
        if use_batched {
            let hidden_dim = self.spec.hidden_size;
            // Embed token 0 → hidden_buf, token 1 → hidden_buf_t1.
            run_gpu_embedding(&self.ctx, &self.embed_tokens, t0, &mut self.hidden_buf, hidden_dim)?;
            run_gpu_embedding(&self.ctx, &self.embed_tokens, t1, &mut self.hidden_buf_t1, hidden_dim)?;
            self.forward_decode_n2_batched(pos)?;
            let logits0 = self.ctx.device_to_host(&self.logits_buf)
                .map_err(|e| InfernixError::BackendError(e))?;
            // Token 1 LM head reuses logits_buf — do AFTER download of token 0.
            self.forward_decode_n2_batched_lm_head_t1()?;
            let logits1 = self.ctx.device_to_host(&self.logits_buf)
                .map_err(|e| InfernixError::BackendError(e))?;
            return Ok((logits0, logits1));
        }

        // Fallback (sequential) — same forward path the default run-loop uses,
        // so greedy output is bit-identical to the no-spec baseline. (Using
        // forward_decode here produced "north of France" instead of the default
        // "south of France" — same model, different code path, different
        // argmax tie-breaks.)
        self.embed_and_forward(t0, pos)?;
        let logits0 = self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(e))?;
        self.embed_and_forward(t1, pos + 1)?;
        let logits1 = self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(e))?;
        Ok((logits0, logits1))
    }

    /// Roll the KV cache write-head back to `pos`. For non-recurrent models
    /// (plain transformer / GQA), the KV cache at any future position will be
    /// overwritten on the next forward_decode call there — no state to undo.
    /// For Mamba/SSM models the recurrent state would need save/restore here;
    /// flagged as a TODO once the spec-decode driver activates on those.
    pub fn rollback_to(&mut self, pos: usize) -> Result<()> {
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;
        Ok(())
    }

    /// Embed + forward with CUDA graph support.
    /// Flow: embed → upload pos → (warmup: forward_decode | capture | replay)
    /// Graph captures forward_decode() which reads pos from GPU pos_buf,
    /// so pos can change between replays via H2D update.
    pub fn embed_and_forward_graph(&mut self, token: u32, pos: usize) -> Result<()> {
        // WP-05 + WP-07 guard — graph path writes to KV cache too.
        if pos >= self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: pos={} >= max_seq_len={} \
                 (pass `-c N` ≥ {} to extend, or shorten the prompt)",
                pos, self.max_seq_len, pos + 1
            )));
        }
        // Step 1: Embed token into embed_buf
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;

        // Step 2: Upload pos to GPU pos_buf (always needed, NOT captured in graph)
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;

        // Step 3: Forward — use graph if captured, otherwise warmup + capture
        if self.graph_captured {
            // Graph captured — replay (single CPU call for entire forward pass)
            if let Some(ref graph) = self.decode_graph {
                let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
                graph.replay(stream_handle)
                    .map_err(|e| InfernixError::BackendError(format!("graph replay: {}", e)))?;
            }
        } else if pos >= 2 {
            // First steady-state token — capture the graph, then replay it ONCE.
            // cuStreamBeginCapture RECORDS kernels without executing them, so the
            // logits buffer is stale right after capture; without this replay the
            // capture-position token would be wrong in the live decode path.
            self.capture_decode_graph()?;
            if let Some(ref graph) = self.decode_graph {
                let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
                graph.replay(stream_handle)
                    .map_err(|e| InfernixError::BackendError(format!("graph replay (post-capture): {}", e)))?;
            }
        } else {
            // Warmup phase (pos 0,1) — run forward_decode directly (no capture)
            self.forward_decode()?;
        }
        Ok(())
    }

    /// Generate tokens — prefill + autoregressive decode.
    pub fn generate(&mut self, tokens: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        let start = std::time::Instant::now();
        let hidden_dim = self.spec.hidden_size;
        let mut all_tokens = tokens.to_vec();

        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [GEN] generate: input_tokens={} max_new={}", tokens.len(), max_new_tokens);
        }

        // Prefill: process all input tokens
        for (i, &tok) in tokens.iter().enumerate() {
            let t0 = std::time::Instant::now();
            run_gpu_embedding(&self.ctx, &self.embed_tokens, tok, &mut self.embed_buf, hidden_dim)?;
            self.forward(i)?;
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                let t_ms = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("  [GEN] prefill[{}/{}] tok={} {:.3}ms", i, tokens.len(), tok, t_ms);
            }
        }

        // First token from prefill logits
        // (gpu_argmax calls clone_dtoh which syncs the stream — no explicit sync needed)
        let first = self.gpu_argmax()?;
        all_tokens.push(first);
        self.total_tokens += 1;
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [GEN] first_generated_token={} (from prefill)", first);
        }
        if first == 2 {
            self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0;
            return Ok(all_tokens);
        }

        // Decode: embed + forward + sync + argmax for each new token
        // Uses CUDA Graphs: warmup on first 2 calls, then replay for remaining
        for pos in tokens.len()..tokens.len() + max_new_tokens {
            let t0 = std::time::Instant::now();
            let tok = *all_tokens.last().unwrap();
            self.embed_and_forward_graph(tok, pos)?;
            let next_token = self.gpu_argmax()?; // clone_dtoh in gpu_argmax syncs stream
            let t_ms = t0.elapsed().as_secs_f64() * 1000.0;
            all_tokens.push(next_token);
            self.total_tokens += 1;
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                eprintln!("  [GEN] decode[{}] pos={} tok={} {:.3}ms graph={}", pos - tokens.len(), pos, next_token, t_ms, self.graph_captured);
            }
            if next_token == 2 {
                if DEBUG_TOKENS.load(Ordering::Relaxed) {
                    eprintln!("  [GEN] EOS at pos={}", pos);
                }
                break;
            }
        }

        self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0;
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [GEN] done: {} tokens in {:.1}ms", all_tokens.len(), self.total_time_ms);
        }
        Ok(all_tokens)
    }

    /// Buffer validation — downloads a GPU buffer and checks for NaN/inf/zeros.
    /// Syncs GPU first so we see the actual kernel output.
    pub fn validate_buffer(&self, buf: &CudaSlice<f32>, label: &str, pos: usize) -> (bool, bool, bool, f32, f32, usize) {
        let data = match self.ctx.sync() {
            Ok(_) => self.ctx.device_to_host(buf).unwrap_or_default(),
            Err(e) => {
                eprintln!("  [VALIDATE] {} pos={} GPU sync FAILED: {}", label, pos, e);
                return (true, true, true, 0.0, 0.0, 0);
            }
        };
        let has_nan = data.iter().any(|v| v.is_nan());
        let has_inf = data.iter().any(|v| v.is_infinite());
        let max_val = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min_val = data.iter().cloned().filter(|v| !v.is_nan() && !v.is_infinite()).fold(f32::INFINITY, f32::min);
        let nonzero = data.iter().filter(|&&v| v != 0.0 && !v.is_nan() && !v.is_infinite()).count();
        let has_all_zero = nonzero == 0 && !has_nan && !has_inf;

        if has_nan || has_inf || has_all_zero || pos == 0 {
            eprintln!("  [VALIDATE] {} pos={} len={} nan={} inf={} zero={} max={:.4} min={:.4} nz={}",
                label, pos, data.len(), has_nan, has_inf, has_all_zero, max_val, min_val, nonzero);
        }
        (has_nan, has_inf, has_all_zero, max_val, min_val, nonzero)
    }
}
