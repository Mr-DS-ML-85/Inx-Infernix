//! Llama GPU forward pass — CLEAN REWRITE
//!
//! Design principles:
//! 1. Simple sequential forward: embed → norm → GEMV → RoPE → cache → attn → FFN → LM head
//! 2. ONE stream, no stream swaps, no graph capture
//! 3. No inline debug syncs that corrupt async pipeline
//! 4. Validation ONLY at entry/exit boundaries
//! 5. All buffers pre-allocated, zero alloc in hot path

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaSlice, CudaView, CudaViewMut, LaunchConfig, PushKernelArg};

#[cfg(feature = "cuda")]
use infernix_core::{ModelSpec, Result, InfernixError};
#[cfg(feature = "cuda")]
use infernix_model::GgufReader;

#[cfg(feature = "cuda")]
use infernix_tensor::cuda::{CudaContextWrapper, CudaGraph, load_standard_kernels_for_formats, QuantFormat};

#[cfg(feature = "cuda")]
use std::collections::HashMap;

#[cfg(feature = "cuda")]
use crate::flags::EngineFlags;

use std::sync::atomic::{AtomicBool, Ordering};

/// Pass-1 block count for the two-pass argmax. Over-subscribes the 24 SMs for
/// latency hiding; pass-2 reduces exactly this many partials in one block.
#[cfg(feature = "cuda")]
const ARGMAX_NPARTS: usize = 256;

/// Global MITM debug flag — enable via env var `INFERNIX_DEBUG_MITM=1` or `INFERNIX_DEBUG_TOKENS=1`
static DEBUG_MITM: AtomicBool = AtomicBool::new(false);
static DEBUG_MAMBA: AtomicBool = AtomicBool::new(false);
static DEBUG_TOKENS: AtomicBool = AtomicBool::new(false);

/// Env-gated CPU-MoE profiling accumulators (`INX_PROF=1`). Nanoseconds summed
/// across all layers of the current token; printed + reset per token. Zero cost
/// when profiling is off (the timing code is guarded by `PROF_ON`).
static PROF_ON: AtomicBool = AtomicBool::new(false);
use std::sync::atomic::AtomicU64;
static PROF_MOE_SYNC_NS: AtomicU64 = AtomicU64::new(0);  // sync + D2H of x/ids/w
static PROF_MOE_CPU_NS:  AtomicU64 = AtomicU64::new(0);  // rayon expert chains + accumulate
static PROF_MOE_H2D_NS:  AtomicU64 = AtomicU64::new(0);  // acc H2D + gpu_add launch
static PROF_MOE_GATE_NS: AtomicU64 = AtomicU64::new(0);  // gate GEMV (Q4_K)
static PROF_MOE_UP_NS:   AtomicU64 = AtomicU64::new(0);  // up GEMV (Q4_K)
static PROF_MOE_SWIG_NS: AtomicU64 = AtomicU64::new(0);  // swiglu + quantize
static PROF_MOE_DOWN_NS: AtomicU64 = AtomicU64::new(0);  // down GEMV (Q6_K)

fn init_debug_flags() {
    if std::env::var("INFERNIX_DEBUG_MITM").is_ok() {
        DEBUG_MITM.store(true, Ordering::Relaxed);
    }
    if std::env::var("INFERNIX_DEBUG_TOKENS").is_ok() {
        DEBUG_TOKENS.store(true, Ordering::Relaxed);
        if std::env::var("INFERNIX_DEBUG_MAMBA").is_ok() { DEBUG_MAMBA.store(true, Ordering::Relaxed); }
    }
}

// ═══════════════════════════════════════════════════════════
// MITM DEBUG MACRO — sync GPU, download buffer, check for NaN/inf/zeros
// Uses raw pointer to ctx to avoid borrow conflicts with in-place ops
// ═══════════════════════════════════════════════════════════
macro_rules! mitm_check {
    // Default arm: the buffer's full length is the op's logical length.
    ($ctx_ptr:expr, $buf:expr, $label:expr, $pos:expr) => {
        mitm_check!($ctx_ptr, $buf, $label, $pos, usize::MAX)
    };
    // Explicit-length arm. Shared scratch buffers are sized to the LARGEST op
    // (intermediate_size), so a hidden-dim op writes only the first
    // hidden_size elements and the tail is stale from a previous op. Analysing
    // the whole allocation then reports the stale tail as real data: RMS is
    // dragged toward zero (by sqrt(n_logical/n_alloc)) and absmax can pick up
    // a value this op never wrote. `compare_at` already dodges this by
    // truncating to the CPU reference length; the dump has no reference, so
    // the true length has to be passed in.
    ($ctx_ptr:expr, $buf:expr, $label:expr, $pos:expr, $n:expr) => {
        // Run when NaN-watch (DEBUG_MITM), correctness MITM, or the activation
        // magnitude dump is enabled.
        if DEBUG_MITM.load(Ordering::Relaxed) || crate::mitm::enabled()
            || crate::mitm::dump_enabled() {
            let ctx: &CudaContextWrapper = &*$ctx_ptr;
            match ctx.sync() {
                Ok(_) => {
                    match ctx.device_to_host($buf) {
                        Ok(data) => {
                            let data: &[f32] = &data[..$n.min(data.len())];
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
                            // Per-op activation magnitude profile. Runs before
                            // the oracle compare so the dump is still emitted
                            // for arches the CPU oracle does not implement.
                            crate::mitm::dump_at($label, &data, $pos);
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

// FfnFormat variants are GGUF file-format identifiers (Q4_K, Q5_0, IQ2_S, ...)
// named exactly as they appear in the GGUF spec + on HuggingFace. See the note
// on `QuantFormat` in infernix-tensor/src/cuda.rs — same reasoning.
#[allow(non_camel_case_types)]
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

/// Map [`FfnFormat`] to the small enum the CPU MoE module understands.
/// Errors for any format the AVX2 / scalar dot products haven't been ported
/// for yet (only Q4_K + Q6_K are supported in Session J).
#[cfg(feature = "cuda")]
fn host_fmt(f: FfnFormat) -> Result<crate::cpu_moe::CpuQuantFormat> {
    match f {
        FfnFormat::Q4_K => Ok(crate::cpu_moe::CpuQuantFormat::Q4K),
        FfnFormat::Q6_K => Ok(crate::cpu_moe::CpuQuantFormat::Q6K),
        other => Err(InfernixError::BackendError(format!(
            "CPU MoE: format {other:?} not yet supported (only Q4_K + Q6_K in Session J)"
        ))),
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

/// On-disk byte size of one quant block (the GGML `block_q*` struct size). Used
/// to split a fused row-major weight tensor by row without dequantizing — each
/// output row is a self-contained run of `blocks` of these. F32 = 4 bytes/elem.
fn ffn_block_bytes(fmt: FfnFormat) -> usize {
    match fmt {
        FfnFormat::Q4_K => 144,
        FfnFormat::Q5_K => 176,
        FfnFormat::Q6_K => 210,
        FfnFormat::Q2_K => 84,
        FfnFormat::Q3_K => 110,
        FfnFormat::Q8_0 => 34,
        FfnFormat::Q4_0 => 20,
        FfnFormat::Q4_1 => 24,
        FfnFormat::Q5_0 => 22,
        FfnFormat::Q5_1 => 24,
        FfnFormat::F32 => 4,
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

    // GPT-2-family affine LayerNorm biases (`*.norm.bias`). None on every
    // RMSNorm arch — the forward only reads them when
    // `ArchVariant::use_layer_norm` is set, so a stray tensor elsewhere can
    // never change existing behaviour.
    attn_norm_bias: Option<CudaSlice<f32>>,
    ffn_norm_bias: Option<CudaSlice<f32>>,

    // GPT-2 Linear biases. `q_bias`/`k_bias`/`v_bias` above already cover the
    // fused `attn_qkv.bias` (split at load); these are the rest of the block.
    o_proj_bias: Option<CudaSlice<f32>>,
    ffn_up_bias: Option<CudaSlice<f32>>,
    ffn_down_bias: Option<CudaSlice<f32>>,

    // Optional Mamba2 SSM mixer (Falcon-H1: runs PARALLEL to attention on the
    // same attn_norm output; outputs are summed before the shared residual).
    mamba: Option<MambaWeights>,

    // True on pure-SSM layers (mamba / mamba-base): NO attention or FFN — the
    // mixer chain is norm → ssm → residual-add → ffn_norm passthrough. The
    // attention/FFN projections above are 1-byte stubs and MUST NOT execute.
    ssm_only: bool,

    // FFN weights — dense SwiGLU or MoE expert bank
    ffn: FfnKind,
}

/// Mamba mixer variant (llama.cpp `build_mamba_layer` vs `build_mamba2_layer`).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq)]
enum MambaVariant {
    /// Mamba2/falcon-h1: z|xBC|dt in_proj, per-head dt, A=[n_head].
    Mamba2,
    /// Mamba1 (mamba/mamba-base): x|z in_proj, conv over x only, B/C via the
    /// ssm_x projection, dt via ssm_dt[dt_rank,d_inner], A/D per d_inner channel.
    Mamba1,
}

/// Mamba mixer weights (llama.cpp build_mamba_layer / build_mamba2_layer).
/// Mamba2 in_proj layout (d_in_proj = 2·d_inner + 2·n_group·d_state + n_head):
///   z = [0, d_inner) | xBC = [d_inner, d_inner+conv_dim) | dt = [.., +n_head)
/// Mamba2 conv layout (conv_dim = d_inner + 2·n_group·d_state):
///   x = [0, d_inner) | B = [d_inner, +n_group·d_state) | C = [.., +n_group·d_state)
/// Mamba1: in_proj is x|z, conv over x only, B/C/dt via ssm_x/ssm_dt projections.
#[cfg(feature = "cuda")]
struct MambaWeights {
    ssm_in: QWeight,            // M2: [d_in_proj rows × hidden]  M1: [2*d_inner rows × hidden]
    ssm_out: QWeight,           // [hidden rows × d_inner cols]
    conv_w: CudaSlice<f32>,     // [conv_dim × d_conv] channel-major
    conv_b: CudaSlice<f32>,     // [conv_dim] (zeros if absent in GGUF)
    dt_b: CudaSlice<f32>,       // M2: [n_head]  M1: [d_inner]
    a: CudaSlice<f32>,          // M2: [n_head]  M1: [d_inner*d_state] (raw, NOT -exp)
    d: CudaSlice<f32>,          // M2: [n_head]  M1: [d_inner]
    ssm_norm: Option<CudaSlice<f32>>, // [d_inner] grouped RMSNorm (n_group==1 only)
    // Mamba1-only tensors (None on Mamba2)
    ssm_x: Option<QWeight>,     // [d_inner rows × (dt_rank + 2*d_state) cols]
    ssm_dt: Option<QWeight>,    // [d_inner rows × dt_rank cols]
    variant: MambaVariant,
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
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct QWeight {
    buf: CudaSlice<u8>,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
}

/// **Qwen 3.5 / 3.5-MoE / 3-Next per-layer weights** (Gated DeltaNet hybrid).
/// Population matches `hparams.is_recr_per_layer[il]`:
///   - layer is recurrent → `LinearGdn` variant (linear-attn / Gated DeltaNet)
///   - else                → `Standard` variant (full softmax attn + Q+gate split)
///
/// MoE FFN tensors (router + shared expert) are present on every layer.
/// Routed-expert weights (`ffn_*_exps`) are NOT held here — they total 18.7 GB
/// per qwen35moe.cpp:99-100 and require `--n-cpu-moe` CPU offload.
///
/// Source: `llama.cpp/src/models/qwen35moe.cpp:57-107` (`load_block_trunk`).
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct Qwen35MoeLayer {
    /// Pre-attention RMSNorm. Source: qwen35moe.cpp:72.
    pub attn_norm: CudaSlice<f32>,
    /// Post-attention RMSNorm. Source: qwen35moe.cpp:73. Note the GGUF tensor
    /// name is `blk.{il}.post_attention_norm.weight` (NOT `attn_post_norm`).
    pub post_attention_norm: CudaSlice<f32>,
    /// Attention variant (linear-Gated-DeltaNet vs standard softmax).
    pub variant: Qwen35MoeAttnVariant,

    /// FFN sub-block — routed MoE (35B) or plain dense SwiGLU (9B).
    pub ffn: Qwen35Ffn,
}

/// The two FFN shapes this arch family ships with.
///
/// Both members read the same `post_attention_norm` output and both add their
/// result into the residual; only the middle differs. Modelling it as an enum
/// rather than `Option`-ing the five MoE fields keeps "dense has no router" a
/// compile-time fact instead of a runtime `unwrap` that would fire deep in the
/// per-token forward.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub enum Qwen35Ffn {
    /// Plain SwiGLU: `down(silu(gate.x) * up.x)`. Ornith-1.0-9B (n_ff=12288).
    /// All three live on the GPU — at 9B there is nothing to offload.
    Dense {
        gate: QWeight,
        up: QWeight,
        down: QWeight,
    },
    /// Routed top-k experts (host RAM) + a sigmoid-gated shared expert (GPU).
    /// Ornith-1.0-35B: 256 experts, top-8.
    Moe {
        /// Router projection for routed experts. Source: qwen35moe.cpp:98.
        ffn_gate_inp: CudaSlice<f32>,
        /// Shared expert scalar gate (sigmoid-gated). Source: qwen35moe.cpp:103.
        ffn_gate_inp_shexp: CudaSlice<f32>,
        /// Shared expert gate-projection. Source: qwen35moe.cpp:104.
        ffn_gate_shexp: QWeight,
        /// Shared expert up-projection. Source: qwen35moe.cpp:105.
        ffn_up_shexp: QWeight,
        /// Shared expert down-projection. Source: qwen35moe.cpp:106.
        ffn_down_shexp: QWeight,
    },
}

/// Variant: linear-attn (Gated DeltaNet) vs standard softmax attention.
/// The two layer types appear in alternating pattern per `full_attn_interval`
/// (default every 4th layer is `Standard`, the others are `LinearGdn`).
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub enum Qwen35MoeAttnVariant {
    /// Gated DeltaNet linear-attention layer (~75% of layers).
    /// Source: qwen35moe.cpp:86-95.
    LinearGdn {
        /// Combined QKV projection (output: key_dim*2 + value_dim).
        wqkv: QWeight,
        /// Z-gate projection (separate from wqkv per qwen35moe.cpp:87).
        wqkv_gate: QWeight,
        /// Depthwise causal conv1d kernel. Shape: [d_conv, conv_dim].
        ssm_conv1d: CudaSlice<f32>,
        /// dt bias (per V-head). Shape: [ssm_dt_rank].
        ssm_dt_bias: CudaSlice<f32>,
        /// A scalars (per V-head). LLM_TENSOR_SSM_A_NOSCAN. Shape: [ssm_dt_rank].
        ssm_a: CudaSlice<f32>,
        /// Beta projection. Shape: [n_embd, n_v_heads].
        ssm_beta: QWeight,
        /// Alpha projection. Shape: [n_embd, n_v_heads].
        ssm_alpha: QWeight,
        /// Per-head output RMSNorm. Shape: [head_v_dim].
        ssm_norm: CudaSlice<f32>,
        /// Output projection. Shape: [value_dim, n_embd].
        ssm_out: QWeight,
    },
    /// Standard softmax-attention layer (~25% of layers, every full_attn_interval).
    /// Source: qwen35moe.cpp:75-82.
    Standard {
        /// Q projection with 2× output (first half = Q, second half = gate).
        wq: QWeight,
        /// K projection. Output: head_dim * n_head_kv.
        wk: QWeight,
        /// V projection. Output: head_dim * n_head_kv.
        wv: QWeight,
        /// Output projection (after sigmoid-gated attn output).
        wo: QWeight,
        /// Per-head Q normalization. Shape: [head_dim].
        attn_q_norm: CudaSlice<f32>,
        /// Per-head K normalization. Shape: [head_dim].
        attn_k_norm: CudaSlice<f32>,
    },
}

#[cfg(feature = "cuda")]
impl Qwen35MoeData {
    /// Print the per-layer compute plan for a single layer index. Documents
    /// the exact kernel call sequence the forward path will use. Provides a
    /// human-readable dry-run for verification against qwen35moe.cpp source
    /// before live execution wiring lands.
    ///
    /// Each line is one kernel/op call. Comments cite the qwen35moe.cpp lines
    /// that informed the sequence.
    pub fn format_layer_plan(&self, il: usize) -> String {
        if il >= self.layers.len() {
            return format!("layer {il} out of range (have {} layers)", self.layers.len());
        }
        let layer = &self.layers[il];
        let mut out = String::new();
        match &layer.variant {
            Qwen35MoeAttnVariant::LinearGdn { .. } => {
                out.push_str(&format!("blk.{il} = LinearGdn (Gated DeltaNet linear-attn):\n"));
                out.push_str("  rms_norm_f32(input, attn_norm)            -> normed_in\n");
                out.push_str("  q4k_mmvq(normed_in, wqkv)                 -> qkv_mixed      [n_embd → key_dim*2+value_dim]\n");
                out.push_str("  q4k_mmvq(normed_in, wqkv_gate)            -> z              [n_embd → value_dim]\n");
                out.push_str("  q4k_mmvq(normed_in, ssm_beta)             -> beta_raw       [n_embd → n_v_heads]\n");
                out.push_str("  sigmoid_inplace(beta_raw)                 -> beta\n");
                out.push_str("  q4k_mmvq(normed_in, ssm_alpha)            -> alpha_raw      [n_embd → n_v_heads]\n");
                out.push_str("  add_inplace(alpha_raw, ssm_dt_bias)       -> alpha_biased   (qwen35moe.cpp:394)\n");
                out.push_str("  softplus_inplace(alpha_biased)            -> alpha_softplus (qwen35moe.cpp:395)\n");
                out.push_str("  mul_elementwise(alpha_softplus, ssm_a)    -> g (gate)       (qwen35moe.cpp:398)\n");
                out.push_str("  gdn_conv_step_qwen35_f32(qkv_mixed, ssm_conv1d, conv_state[il])\n");
                out.push_str("                                            -> conv_out      [conv_dim]\n");
                out.push_str("  silu_inplace(conv_out)                                    (delta-net-base.cpp:419-420)\n");
                out.push_str("  split conv_out                            -> q_view[key_dim], k_view[key_dim], v_view[value_dim]\n");
                out.push_str("  l2_norm_per_head_f32(q_view, head_dim, n_k_heads, eps)    (delta-net-base.cpp:453)\n");
                out.push_str("  l2_norm_per_head_f32(k_view, head_dim, n_k_heads, eps)    (delta-net-base.cpp:454)\n");
                out.push_str("  gdn_step_gda_qwen35_f32(ssm_state[il], gdn_out,\n");
                out.push_str("                          q_view, k_view, v_view, g, beta, scale)\n");
                out.push_str("                                            -> gdn_out      [value_dim]\n");
                out.push_str("  rms_norm_f32(gdn_out, ssm_norm, head_v_dim)\n");
                out.push_str("                                            -> normed_out\n");
                out.push_str("  fused_silu_mul_f32(z, normed_out)         -> gated_out    (qwen35moe.cpp:478, build_norm_gated)\n");
                out.push_str("  q4k_mmvq(gated_out, ssm_out)              -> proj_out     [value_dim → n_embd]\n");
                out.push_str("  add_residual(input, proj_out)             -> residual_attn (qwen35moe.cpp:204)\n");
                out.push_str("  rms_norm_f32(residual_attn, post_attention_norm)\n");
                out.push_str("                                            -> normed_ffn\n");
                out.push_str("  [MoE FFN: routed + shared — see ffn plan]\n");
            }
            Qwen35MoeAttnVariant::Standard { .. } => {
                out.push_str(&format!("blk.{il} = Standard (softmax attn + Q+gate split):\n"));
                out.push_str("  rms_norm_f32(input, attn_norm)            -> normed_in\n");
                out.push_str("  q6k_mmvq(normed_in, wq)                   -> q_full        [n_embd → head_dim*n_head*2] (qwen35moe.cpp:291)\n");
                out.push_str("  split q_full                              -> q_cur[head_dim*n_head], gate[head_dim*n_head]\n");
                out.push_str("                                                              (qwen35moe.cpp:294-318)\n");
                out.push_str("  rms_norm_per_head(q_cur, attn_q_norm)     -> q_normed      (qwen35moe.cpp:300)\n");
                out.push_str("  q4k_mmvq(normed_in, wk)                   -> k_cur         [n_embd → head_dim*n_head_kv]\n");
                out.push_str("  rms_norm_per_head(k_cur, attn_k_norm)     -> k_normed\n");
                out.push_str("  q4k_mmvq(normed_in, wv)                   -> v_cur         [n_embd → head_dim*n_head_kv]\n");
                out.push_str("  rope_multi_f32(q_normed, sections, is_imrope=true)         (qwen35moe.cpp:324)\n");
                out.push_str("  rope_multi_and_store_cache_f32(k_normed, kv_cache_k[il], sections, is_imrope=true)\n");
                out.push_str("                                                              (qwen35moe.cpp:330)\n");
                out.push_str("  store_to_cache_pos_f32(v_cur, kv_cache_v[il])\n");
                out.push_str("  flash_attn_decode_pos_f32(q_normed, kv_cache_k[il], kv_cache_v[il], kq_scale)\n");
                out.push_str("                                            -> attn         (qwen35moe.cpp:341-345)\n");
                out.push_str("  fused_sigmoid_mul_f32(attn, gate)         -> attn_gated   (qwen35moe.cpp:348-351)\n");
                out.push_str("  q4k_mmvq(attn_gated, wo)                  -> proj_out      [n_head*head_dim → n_embd]\n");
                out.push_str("  add_residual(input, proj_out)             -> residual_attn (qwen35moe.cpp:204)\n");
                out.push_str("  rms_norm_f32(residual_attn, post_attention_norm)\n");
                out.push_str("                                            -> normed_ffn\n");
                out.push_str("  [MoE FFN: routed + shared — see ffn plan]\n");
            }
        }
        out
    }

    /// MoE FFN compute plan — same for both linear and standard layers
    /// (every qwen35moe layer has MoE FFN per qwen35moe.cpp:494-548).
    pub fn format_ffn_plan(&self) -> String {
        let mut out = String::new();
        out.push_str("MoE FFN (per qwen35moe.cpp:494-548):\n");
        out.push_str("  ── Routed experts (top-k=8 of 256, CPU-offloaded via --n-cpu-moe) ──\n");
        out.push_str("  f32_gemv(normed_ffn, ffn_gate_inp)        -> router_logits [n_expert]\n");
        out.push_str("  moe_topk_softmax_f32(router_logits)       -> selected_ids[k], weights[k]\n");
        out.push_str("  for each selected expert e:\n");
        out.push_str("    (CPU)  ffn_e = build_ffn(normed_ffn, up_exps[e], gate_exps[e], down_exps[e], SILU)\n");
        out.push_str("    (DEV)  moe_scale_accum_f32(moe_acc, ffn_e, weights[e])\n");
        out.push_str("                                            -> moe_out\n");
        out.push_str("  ── Shared expert (always on GPU) ──\n");
        out.push_str("  q4k_mmvq_gate_up(normed_ffn, ffn_gate_shexp, ffn_up_shexp)\n");
        out.push_str("                                            -> gate_up_intermediate (fused SiLU·mul)\n");
        out.push_str("  q4k_mmvq(gate_up_intermediate, ffn_down_shexp)\n");
        out.push_str("                                            -> shexp_out\n");
        out.push_str("  f32_gemv(normed_ffn, ffn_gate_inp_shexp)  -> shexp_gate_raw [1] (qwen35moe.cpp:529)\n");
        out.push_str("  fused_sigmoid_mul_f32(shexp_out, shexp_gate_raw)\n");
        out.push_str("                                            -> shexp_gated  (qwen35moe.cpp:533-538)\n");
        out.push_str("  add_elementwise(moe_out, shexp_gated)     -> ffn_out      (qwen35moe.cpp:541)\n");
        out.push_str("  add_residual(residual_attn, ffn_out)      -> layer_out    (qwen35moe.cpp:219)\n");
        out
    }
}

/// All scalar dimensions for the qwen35moe forward path, resolved once at load
/// from GGUF metadata + the confirmed Ornith-1.0-35B inventory. Every field is
/// derived (no hardcoded magic) so other Qwen3.5/3-Next sizes load correctly.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub struct Qwen35Dims {
    pub n_embd: usize,        // 2048 — hidden width
    pub vocab: usize,         // 248320
    pub n_layer: usize,       // 40 trunk layers
    // ── Standard softmax-attn layers (every full_attn_interval-th) ──
    pub head_dim: usize,      // 256 (key_length == value_length)
    pub n_head: usize,        // 16
    pub n_head_kv: usize,     // 2  (GQA)
    pub kv_dim: usize,        // head_dim * n_head_kv = 512
    pub rope_dim: usize,      // 64  (partial rotary; sections sum*2)
    // ── Gated DeltaNet linear-attn layers ──
    pub conv_dim: usize,      // 8192 = key_dim*2 + value_dim
    pub d_conv: usize,        // 4
    pub key_dim: usize,       // 2048 = n_k_heads * head_k_dim
    pub value_dim: usize,     // 4096 = n_v_heads * head_v_dim (= ssm inner)
    pub n_k_heads: usize,     // 16  (== H_k in the GDN kernel)
    pub head_k_dim: usize,    // 128 (== S_v in the GDN kernel)
    pub n_v_heads: usize,     // 32  (== H_v in the GDN kernel)
    pub head_v_dim: usize,    // 128
    // ── FFN ──
    /// Dense FFN intermediate width (`feed_forward_length`). Non-zero only on
    /// the dense members of this family (e.g. Ornith-1.0-9B: 12288), where each
    /// layer carries plain `ffn_gate/ffn_up/ffn_down` instead of experts.
    pub n_ff: usize,
    pub n_ff_exp: usize,      // 512  routed-expert intermediate (MoE only)
    pub n_ff_shexp: usize,    // 512  shared-expert intermediate (MoE only)
    /// 0 = dense FFN. Non-zero = routed MoE (Ornith-1.0-35B: 256).
    pub n_expert: usize,
    pub n_expert_used: usize, // 8
    // ── Misc ──
    pub rms_eps: f32,
    pub rope_freq_base: f32,
}

/// One layer's routed-MoE experts, CPU-resident (host RAM) for `--n-cpu-moe`
/// offload. ~18.7 GB total across the 40 layers stays off the 8 GB GPU.
#[cfg(feature = "cuda")]
pub struct Qwen35RoutedExperts {
    pub gate: HostQWeight3D,   // [n_embd, n_ff_exp, n_expert]  Q4_K
    pub up:   HostQWeight3D,   // [n_embd, n_ff_exp, n_expert]  Q4_K
    pub down: HostQWeight3D,   // [n_ff_exp, n_embd, n_expert]  Q6_K
}

#[cfg(feature = "cuda")]
impl Qwen35Dims {
    /// Resolve every dimension from GGUF metadata.
    ///
    /// The key namespace is taken from `general.architecture`, NOT hardcoded.
    /// GGUF prefixes every hyperparameter with the architecture string, and
    /// this family ships under at least two of them — `qwen35moe` for the
    /// Ornith-1.0-35B MoE and `qwen35` for the dense 9B. Hardcoding one prefix
    /// made every lookup on the other model miss and silently fall through to
    /// the defaults below, so a 4096-wide 32-layer dense model was loaded as a
    /// 2048-wide 40-layer MoE: wrong on every dimension, and the first symptom
    /// was a missing-tensor error many steps removed from the cause.
    ///
    /// The fallbacks remain (a trimmed GGUF still loads) but they are now only
    /// reachable for a genuinely absent key, not for a namespace mismatch.
    pub fn from_gguf(gguf: &GgufReader) -> Self {
        let arch = gguf.architecture();
        let g = |k: &str, d: usize| gguf.get_usize(&format!("{arch}.{k}"))
            .filter(|&v| v > 0).unwrap_or(d);
        let n_embd      = g("embedding_length", 2048);
        let n_layer     = g("block_count", 40);
        let head_dim    = g("attention.key_length", 256);
        let n_head      = g("attention.head_count", 16);
        let n_head_kv   = g("attention.head_count_kv", 2);
        // Rotary dim: sum of the 4 IM-RoPE sections * 2 (pairs → dims), or the
        // explicit rope.dimension_count. Ornith: 64.
        let rope_dim    = g("rope.dimension_count", 64);
        // DeltaNet sizes — note llama.cpp reuses the SSM_* metadata slots.
        let d_conv      = g("ssm.conv_kernel", 4);
        let value_dim   = g("ssm.inner_size", 4096);
        let head_k_dim  = g("ssm.state_size", 128);   // == S_v
        let n_v_heads   = g("ssm.time_step_rank", 32); // == H_v
        let n_k_heads   = g("ssm.group_count", 16);    // == H_k
        let head_v_dim  = head_k_dim;                             // 128
        let key_dim     = n_k_heads * head_k_dim;                // 2048
        let conv_dim    = key_dim * 2 + value_dim;               // 8192
        let n_ff        = g("feed_forward_length", 0);
        let n_ff_exp    = g("expert_feed_forward_length", 0);
        let n_ff_shexp  = g("expert_shared_feed_forward_length", 0);
        // Absent expert_count means DENSE, so the default here must be 0 — a
        // non-zero default would send a dense model down the routed-MoE loader
        // looking for `ffn_gate_inp.weight` that does not exist.
        let n_expert    = g("expert_count", 0);
        let n_expert_used = g("expert_used_count", if n_expert > 0 { 8 } else { 0 });
        let rms_eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let rope_freq_base = gguf.get_f32(&format!("{arch}.rope.freq_base")).unwrap_or(1e7);
        Self {
            n_embd,
            vocab: gguf.vocab_size(),
            n_layer,
            head_dim, n_head, n_head_kv,
            kv_dim: head_dim * n_head_kv,
            rope_dim,
            conv_dim, d_conv, key_dim, value_dim,
            n_k_heads, head_k_dim, n_v_heads, head_v_dim,
            n_ff, n_ff_exp, n_ff_shexp, n_expert, n_expert_used,
            rms_eps, rope_freq_base,
        }
    }

    /// True when this model has plain per-layer `ffn_gate/up/down` rather than
    /// routed experts. Drives both the loader and the FFN sub-block of the
    /// forward.
    #[inline]
    pub fn is_dense_ffn(&self) -> bool { self.n_expert == 0 }
}

/// Cached `INX_DBG` flag. The env var is read exactly once (first call) and the
/// result memoized, so the per-token forward never pays a `std::env::var`
/// lookup on the hot path.
/// Whether to repack Q4_K CPU-MoE experts into the interleaved 8x8 layout at
/// load time (on by default). `INX_REPACK=0` disables it for A/B comparison.
#[inline]
fn cpu_moe_repack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INX_REPACK").map(|v| v != "0").unwrap_or(true))
}

#[inline]
fn dbg_embed() -> bool {
    static DBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DBG.get_or_init(|| std::env::var("INX_DBG").is_ok())
}

/// Whether CPU-MoE expert weights are referenced zero-copy from the mmap'd
/// GGUF (default, llama.cpp-style: clean OS-evictable pages, no 20 GB anonymous
/// RAM copy) or copied into owned RAM (`--no-mmap`). The CLI sets `INFERNIX_MMAP`
/// to "1"/"0" (`main.rs`); default to mmap-on when unset.
#[inline]
fn cpu_moe_mmap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INFERNIX_MMAP").map(|v| v != "0").unwrap_or(true))
}

/// Current `MemAvailable` (kernel's estimate of allocatable RAM without
/// swapping) in bytes, from `/proc/meminfo`. `None` if unreadable (non-Linux).
fn mem_available_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            // Format: "MemAvailable:   12345678 kB"
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Pre-flight guard for the `--no-mmap` path: refuse to allocate `need` bytes of
/// owned RAM if it would leave less than a safety margin of `MemAvailable`,
/// aborting cleanly instead of driving the whole system into swap-death. Because
/// `MemAvailable` shrinks as each expert tensor is copied in, this naturally
/// trips before the cumulative ~20 GB load exhausts memory. No-op where
/// `/proc/meminfo` is unavailable.
#[cfg(feature = "cuda")]
fn preflight_owned_alloc(need: usize, name: &str) -> Result<()> {
    const SAFETY_MARGIN: u64 = 1024 * 1024 * 1024; // 1 GiB headroom for OS/GPU/KV
    if let Some(avail) = mem_available_bytes() {
        if (need as u64).saturating_add(SAFETY_MARGIN) > avail {
            return Err(InfernixError::ModelLoadError(format!(
                "--no-mmap: refusing to copy {} ({:.2} GB) into RAM — only {:.2} GB available \
                 (need {:.2} GB incl. 1 GB safety margin). Drop --no-mmap to memory-map the \
                 weights instead (zero extra RAM), or free memory / reduce context.",
                name,
                need as f64 / 1e9,
                avail as f64 / 1e9,
                (need as f64 + SAFETY_MARGIN as f64) / 1e9,
            )));
        }
    }
    Ok(())
}

/// **Qwen 3.5 / 3.5-MoE / 3-Next loaded model data** (Gated DeltaNet hybrid).
/// Holds every weight required for inference. Routed-MoE experts live on the
/// host (`routed`); everything else is on the GPU.
#[cfg(feature = "cuda")]
pub struct Qwen35MoeData {
    /// Token embedding table (quantized) mirrored on HOST. Embedding lookup
    /// dequantizes a single row per token on the CPU then H2D-copies it (avoids
    /// a 286 MB VRAM duplicate of the table). Shape: [n_vocab, n_embd] row-major
    /// (one token = `tok_row_bytes` bytes = n_embd/256 quant blocks).
    pub tok_host: Vec<u8>,
    /// Token-embedding quant format (Q4_K on Ornith).
    pub tok_fmt: FfnFormat,
    /// Bytes per token-embedding row (n_embd elements in `tok_fmt`).
    pub tok_row_bytes: usize,
    /// Final output RMSNorm. Shape: [n_embd].
    pub output_norm: CudaSlice<f32>,
    /// LM head (quantized) on device. None = tied embeddings (dequant from tok).
    pub output_head: Option<QWeight>,
    /// Per-layer trunk weights (linear-attn + standard-attn interleaved).
    pub layers: Vec<Qwen35MoeLayer>,
    /// Per-layer routed experts on the host. Parallel to `layers` (empty until
    /// L1 routed-load runs). Each entry holds gate/up/down 3D slabs.
    pub routed: Vec<Qwen35RoutedExperts>,
    /// Resolved scalar dimensions for the forward path.
    pub dims: Qwen35Dims,
    /// Number of trunk layers (= main stack, excluding MTP heads).
    pub n_layer_trunk: usize,
    /// Number of MTP / NextN layers (0 = none, 1 = standard MTP head).
    pub n_layer_nextn: usize,
    /// Forward scratch + rope buffers. Populated by the real loader
    /// (`from_gguf_qwen35moe`); `None` for the diagnostic typed-load probe.
    pub scratch: Option<Box<Qwen35Scratch>>,
    /// Super-chunk buffers for batched prefill. Allocated on the first prefill
    /// rather than at load: a decode-only session never pays the 24 MB, and the
    /// width depends on the prompt, not on the model.
    pub super_buf: Option<Box<Qwen35Super>>,
}

/// Persistent per-forward scratch buffers for the qwen35moe path. Allocated
/// once at load (sizes derived from `Qwen35Dims`) and reused every token, so
/// the forward never allocates on the hot path. All `f32` device buffers.
#[cfg(feature = "cuda")]
pub struct Qwen35Scratch {
    /// IMRoPE section pair-counts [11,11,10,0] on device (i32).
    pub rope_sections: CudaSlice<i32>,
    /// 4-stream position buffer (text-only: all four equal `pos`).
    pub pos4: CudaSlice<i32>,
    pub s_normed: CudaSlice<f32>,       // [n_embd]   pre-attn / final norm out
    pub s_qkv: CudaSlice<f32>,          // [conv_dim] LinearGdn qkv-mixed
    pub s_z: CudaSlice<f32>,            // [value_dim] LinearGdn z-gate
    pub s_beta: CudaSlice<f32>,         // [n_v_heads]
    pub s_g: CudaSlice<f32>,            // [n_v_heads] gate (log-decay)
    pub s_xc: CudaSlice<f32>,           // [conv_dim] conv output (q|k|v)
    pub s_gdn_out: CudaSlice<f32>,      // [value_dim] GDN step output
    pub s_proj: CudaSlice<f32>,         // [n_embd]   attn output projection
    pub s_qg: CudaSlice<f32>,           // [head_dim*n_head*2] Standard Q+gate
    pub s_q: CudaSlice<f32>,            // [head_dim*n_head]   deinterleaved Q
    pub s_gate: CudaSlice<f32>,         // [head_dim*n_head]   deinterleaved gate
    pub s_k: CudaSlice<f32>,            // [kv_dim]
    pub s_v: CudaSlice<f32>,            // [kv_dim]
    pub s_attn: CudaSlice<f32>,         // [head_dim*n_head]   attn output
    pub s_normed_ffn: CudaSlice<f32>,   // [n_embd]   post-attn norm
    pub s_shexp: CudaSlice<f32>,        // [n_embd]   shared-expert output
    pub s_ff_gate: CudaSlice<f32>,      // [n_ff_shexp]
    pub s_ff_up: CudaSlice<f32>,        // [n_ff_shexp]
    pub s_scalar: CudaSlice<f32>,       // [1] shared-expert sigmoid gate logit
    /// Reusable HOST scratch for the embedding-row dequant, sized [n_embd].
    /// Avoids a fresh `Vec<f32>` allocation per token on the hot path: the
    /// embedding lookup dequantizes one token row in place into this buffer
    /// then H2D-copies it. Allocated once at load, reused every token.
    pub embed_host: Vec<f32>,
    /// N-token packed buffers for batched prefill. `None` when the model is not
    /// prefill-batch eligible.
    pub batch: Option<Box<Qwen35Batch>>,
}

/// Packed N-token activation buffers for the qwen35 batched prefill.
///
/// Layout throughout is column-major by token: `buf[c*dim .. (c+1)*dim]` is
/// token `c`. That is the layout `gemv_*_mmvq_ncols_f32` already produces and
/// consumes, so the batched projections need no repacking.
///
/// Why this exists: decode reads every layer weight to produce ONE token. On a
/// 5.6 GB model at 272 GB/s that is ~19 ms of pure weight traffic per token and
/// is the entire cost — prefill through the same path is therefore no faster
/// than decode, which is exactly what the benchmark measured (pp512 39.1 vs
/// tg128 38.8 tok/s). Reading each weight once for N tokens amortizes that
/// traffic N-fold.
#[cfg(feature = "cuda")]
pub struct Qwen35Batch {
    pub max_n: usize,
    /// Absolute positions of the columns, staged once per chunk.
    pub pos: CudaSlice<i32>,
    pub hidden: CudaSlice<f32>,   // [n × n_embd]  running residual stream
    pub norm:   CudaSlice<f32>,   // [n × n_embd]  pre-attn / pre-FFN norm out
    pub proj:   CudaSlice<f32>,   // [n × n_embd]  sub-block output projection
    /// GDN qkv-mixed [n × conv_dim], reused for Standard Q+gate [n × 2*n_head*head_dim].
    pub wide:   CudaSlice<f32>,
    /// GDN z-gate [n × value_dim], reused for Standard's gated attention output.
    pub zbuf:   CudaSlice<f32>,
    pub kbuf:   CudaSlice<f32>,   // [n × kv_dim]
    pub vbuf:   CudaSlice<f32>,   // [n × kv_dim]
    pub beta:   CudaSlice<f32>,   // [n × n_v_heads]
    pub gbuf:   CudaSlice<f32>,   // [n × n_v_heads]
    pub ff_gate: CudaSlice<f32>,  // [n × n_ff]
    pub ff_up:   CudaSlice<f32>,  // [n × n_ff]
}

/// Tokens per SUPER-chunk on the routed-MoE prefill path.
///
/// The GPU sub-blocks still run `PREFILL_MAX_N` columns at a time — that is
/// capped by `MMVQ_MAX_NCOLS` in the kernels and is not what this changes. What
/// the super-chunk buys is the routed expert FFN: it is the width over which
/// (token, slot) pairs get grouped by expert, and the expected number of
/// DISTINCT experts touched is `E * (1 - e^(-M*K/E))`, saturating at `E`. With
/// E=256 and K=8 that is already ~256 by M=256, so beyond that point the whole
/// expert set is read once per super-chunk regardless of width and the cost per
/// token keeps falling linearly in M.
///
/// 1024 is where the transient host scratch (`M*K` down-projection outputs,
/// ~67 MB at n_embd=2048) stops being free. The device cost is three
/// `M x n_embd` f32 buffers = 24 MB.
#[cfg(feature = "cuda")]
pub const PREFILL_SUPER_M: usize = 1024;

/// Super-chunk residual stream and staging for the routed-MoE prefill path.
///
/// `hidden` and `norm` hold ALL `m` columns of the chunk so the expert FFN can
/// see the whole chunk at once; the per-layer GPU work still reads and writes
/// them `PREFILL_MAX_N` columns at a time through `Qwen35Batch`. `ids`/`w`
/// collect every column's router decision so the host readback is one transfer
/// per layer instead of one per token.
#[cfg(feature = "cuda")]
pub struct Qwen35Super {
    pub max_m: usize,
    pub hidden: CudaSlice<f32>,  // [max_m × n_embd] running residual stream
    pub norm:   CudaSlice<f32>,  // [max_m × n_embd] post-attention norm
    pub acc:    CudaSlice<f32>,  // [max_m × n_embd] routed-expert accumulator
    pub ids:    CudaSlice<i32>,  // [max_m × n_expert_used]
    pub w:      CudaSlice<f32>,  // [max_m × n_expert_used]
    /// Host mirrors, reused across layers so a super-chunk allocates once.
    pub norm_host: Vec<f32>,
    pub ids_host:  Vec<i32>,
    pub w_host:    Vec<f32>,
    pub acc_host:  Vec<f32>,
}

/// Reusable host scratch for [`LlamaCudaEngine::cpu_moe_grouped`].
///
/// Held by the caller for the whole super-chunk: the largest buffer here is
/// `m * n_expert_used * n_embd` floats, and re-allocating that once per layer
/// would cost more than the sort it exists to support.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct MoeGroupScratch {
    x_q8k: Vec<u8>,
    counts: Vec<u32>,
    experts: Vec<u32>,
    offsets: Vec<u32>,
    act_idx: Vec<u32>,
    /// `pair_of[c*K + k]` = index of that (column, slot) in the sorted pair
    /// list. Inverting the sort is what keeps the final weighted sum in the
    /// original slot order, and so bit-identical to the per-token path.
    pair_of: Vec<u32>,
    ident: Vec<u32>,
    gate_all: Vec<f32>,
    up_all: Vec<f32>,
    g_q8k: Vec<u8>,
    down_all: Vec<f32>,
}

/// 3D expert-batched weight: n_expert slabs of [rows × cols] laid out
/// contiguously exactly as stored in the GGUF (slab e at byte e*expert_stride).
#[cfg(feature = "cuda")]
pub(crate) struct QWeight3D {
    buf: CudaSlice<u8>,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
    expert_stride: u64,
}

/// Per-call view over a weight slab for the `*_id` GEMV kernels: the REAL
/// device `buf` (launch arg, so stream-event bookkeeping is preserved) plus
/// metadata that may differ from the owning struct's — the expert cache pools
/// bytes at one max stride while each layer carries its own fmt/stride
/// (Ornith mixes Q4_K and Q6_K `down_proj` across layers).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct WtView<'a> {
    buf: &'a CudaSlice<u8>,
    rows: usize, cols: usize, blocks: usize,
    fmt: FfnFormat,
    expert_stride: u64,
}

#[cfg(feature = "cuda")]
impl<'a> WtView<'a> {
    fn of(wt: &'a QWeight3D) -> Self {
        Self { buf: &wt.buf, rows: wt.rows, cols: wt.cols, blocks: wt.blocks,
               fmt: wt.fmt, expert_stride: wt.expert_stride }
    }
}

/// MoE FFN (llama.cpp build_moe_ffn, OLMoE flavor: softmax over all experts →
/// top-k → weights NOT renormalized).
#[cfg(feature = "cuda")]
struct MoeFfn {
    gate_inp: CudaSlice<f32>,   // router [n_expert rows × hidden cols], f32
    n_expert: usize,
    n_expert_used: usize,
    gate: QWeight3D,
    up: QWeight3D,
    down: QWeight3D,
}

// ── CPU-resident MoE expert storage (Session I, T-49) ──────────────────────
// Two flag-driven layouts, matching what llama.cpp `-cmoe` and vLLM's
// `cpu_offload_params={"experts"}` produce respectively.

/// Host-side 3D expert-batched weight (raw GGUF bytes mirrored to RAM, same
/// layout as `QWeight3D`). `pinned` is set by Session K when we move this into
/// page-locked memory for fast async H2D copy during decode.
/// Backing store for host-resident quantized weights. Either an owned RAM copy
/// (`--no-mmap`, or after an in-place repack) or a zero-copy view into the
/// memory-mapped GGUF file (llama.cpp default: clean, OS-evictable pages, so a
/// 20 GB expert set never has to be resident in anonymous RAM all at once).
enum HostBacking {
    Owned(Vec<u8>),
    /// Keep the whole mmap alive; `off..off+len` (set on `HostBytes`) is the
    /// tensor payload within it.
    Mapped(std::sync::Arc<infernix_model::Mmap>),
}

/// A `Deref<[u8]>` byte span that is either owned or an mmap view. Existing code
/// that takes `&w.data` (coerces to `&[u8]`), `w.data.len()`, or `w.data[a..b]`
/// keeps working unchanged. Mutation (`as_mut_slice`) is only possible on the
/// owned variant. `memmap2::Mmap` and `Vec<u8>` are both `Send + Sync` and we
/// only ever read the bytes concurrently, so sharing across rayon workers is
/// sound.
struct HostBytes {
    backing: HostBacking,
    off: usize,
    len: usize,
}

impl HostBytes {
    #[inline]
    fn owned(v: Vec<u8>) -> Self {
        let len = v.len();
        HostBytes { backing: HostBacking::Owned(v), off: 0, len }
    }
    #[inline]
    fn mapped(m: std::sync::Arc<infernix_model::Mmap>, off: usize, len: usize) -> Self {
        HostBytes { backing: HostBacking::Mapped(m), off, len }
    }
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match &self.backing {
            HostBacking::Owned(v) => &v[self.off..self.off + self.len],
            HostBacking::Mapped(m) => &m[self.off..self.off + self.len],
        }
    }
    /// Mutable access — only the owned variant; mmap views are read-only.
    #[inline]
    fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        let (off, len) = (self.off, self.len);
        match &mut self.backing {
            HostBacking::Owned(v) => Some(&mut v[off..off + len]),
            HostBacking::Mapped(_) => None,
        }
    }
    #[inline]
    fn len(&self) -> usize { self.len }
}

impl std::ops::Deref for HostBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] { self.as_slice() }
}

pub(crate) struct HostQWeight3D {
    data: HostBytes,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
    expert_stride: u64,
    pinned: bool,
    /// True once `data` has been transformed into the interleaved 8x8 layout
    /// (`block_q4_Kx8`) for the fast repacked GEMV. Q6_K stays per-row for now.
    repacked: bool,
}

/// Host-side 2D quantized weight (one expert's slab, used in the per-expert
/// vLLM-style layout where each expert is materialized as a separate tensor).
pub(crate) struct HostQWeight2D {
    data: HostBytes,
    rows: usize, cols: usize, blocks: usize, fmt: FfnFormat,
    pinned: bool,
}

/// CPU MoE, fused layout — single 3D `[n_expert, rows, cols]` slab per role.
/// This is what `--cpu-moe-f` produces, and what GGUF files store natively
/// (`blk.N.ffn_{up,down,gate,gate_up}_exps`). Maps 1:1 to llama.cpp's
/// `LLM_FFN_EXPS_REGEX` `\\.ffn_(up|down|gate|gate_up)_(ch|)exps`.
#[cfg(feature = "cuda")]
struct MoeFfnCpuFused {
    gate_inp: CudaSlice<f32>,   // router stays on GPU (small, hot — no offload win)
    n_expert: usize,
    n_expert_used: usize,
    gate: HostQWeight3D,
    up:   HostQWeight3D,
    down: HostQWeight3D,
}

/// CPU MoE, per-expert layout — `Vec<2D>` of length `n_expert` per role.
/// This is the vLLM CPU-offload shape (`mlp.experts.E.{gate,up,down}_proj`),
/// produced by `--cpu-moe` when the source format is per-expert (HF safetensors)
/// OR on demand when the user wants per-expert compute dispatch on a GGUF.
#[cfg(feature = "cuda")]
struct MoeFfnCpuPerExpert {
    gate_inp: CudaSlice<f32>,
    n_expert: usize,
    n_expert_used: usize,
    gate: Vec<HostQWeight2D>,   // length == n_expert
    up:   Vec<HostQWeight2D>,
    down: Vec<HostQWeight2D>,
}

#[cfg(feature = "cuda")]
struct DenseFfn { gate: QWeight, up: QWeight, down: QWeight }

// ═════════════════════════════════════════════════════════════════════════
// GPU expert cache — VUGVA/FATE/ProMoE-style VRAM hot set for routed experts.
//
// Host-resident experts (`HostQWeight3D` slabs) cost ~18 ms/token of CPU GEMV
// plus stream syncs on Ornith. This keeps a hot subset promoted into contiguous
// VRAM slots so the MoE chain runs on-device: router+topk (GPU) → sync →
// ids D2H (32 B) → host slot resolve (O(1) map, miss = async H2D of just that
// expert's bundle) → slot table H2D → per-expert GEMVs read the pool through
// the UNMODIFIED device `*_id` kernels (they take a device slot table).
//
// ARCH-AGNOSTIC: keys are (host gate-slab base ptr, expert id) and the forward
// helper `gpu_moe_cached` takes plain `&HostQWeight3D` triples — any MoE
// storage (qwen35 `Qwen35RoutedExperts`, `MoeFfnCpuFused`, future GGUF arches)
// shares this one path. Enable with `INX_GPUEXPERT=1` (default off).
// ═════════════════════════════════════════════════════════════════════════

/// `INX_GPUEXPERT` gate. Read once.
#[cfg(feature = "cuda")]
fn gpu_expert_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(
        std::env::var("INX_GPUEXPERT").as_deref(),
        Ok("1") | Ok("on") | Ok("yes") | Ok("true")))
}

#[cfg(feature = "cuda")]
pub struct GpuExpertCache {
    /// Three contiguous VRAM pools; slot s of role r lives at byte s*stride.
    gate: QWeight3D,
    up: QWeight3D,
    down: QWeight3D,
    /// Device-side [k] → slot table consumed by the `*_id` GEMV kernels.
    /// Rewritten once per token after host-side slot resolution.
    slot_ids: CudaSlice<i32>,
    /// Host staging mirror of `slot_ids` (dual use: D2H target for raw ids at
    /// token start, H2D source for slots at token end). len = n_used.
    slot_host: Vec<i32>,
    n_slots: usize,
    n_used: usize,
    g_stride: usize,
    u_stride: usize,
    d_stride: usize,
    /// (gate slab base ptr, expert id) → resident slot. The ptr differs per
    /// layer (each layer owns its slab), so keys are layer-unique: one map
    /// serves every layer — FATE's O(1) key→slot lookup.
    resident: HashMap<(usize, u32), i32>,
    slot_key: Vec<Option<(usize, u32)>>,
    slot_epoch: Vec<u64>,
    epoch: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    promote_bytes: u64,
}

#[cfg(feature = "cuda")]
impl GpuExpertCache {
    /// Allocate the pools for one model. `Err` = CUDA allocation failure.
    /// Policy failures (budget too small, bad fmt) are the caller's to turn
    /// into "cache disabled → CPU-MoE fallback". `pool` = per-role slot pitch
    /// (max expert stride across layers — layers may mix Q4_K/Q6_K).
    fn new(
        ctx: &CudaContextWrapper,
        gate: &HostQWeight3D, up: &HostQWeight3D, down: &HostQWeight3D,
        pool: (usize, usize, usize),
        n_slots: usize, n_used: usize,
    ) -> Result<Self> {
        let (g, u, d) = pool;
        let slab = |stride: usize, role: &str| -> Result<CudaSlice<u8>> {
            ctx.alloc_u8(n_slots * stride)
                .map_err(|e| InfernixError::BackendError(format!("gpuxpert {role} slab: {e}")))
        };
        let slot_ids = ctx.alloc_i32(n_used)
            .map_err(|e| InfernixError::BackendError(format!("gpuxpert slot_ids: {e}")))?;
        Ok(Self {
            gate: QWeight3D { buf: slab(g, "gate")?, rows: gate.rows, cols: gate.cols,
                              blocks: gate.blocks, fmt: gate.fmt, expert_stride: gate.expert_stride },
            up:   QWeight3D { buf: slab(u, "up")?, rows: up.rows, cols: up.cols,
                              blocks: up.blocks, fmt: up.fmt, expert_stride: up.expert_stride },
            down: QWeight3D { buf: slab(d, "down")?, rows: down.rows, cols: down.cols,
                              blocks: down.blocks, fmt: down.fmt, expert_stride: down.expert_stride },
            slot_ids,
            slot_host: vec![0i32; n_used],
            n_slots, n_used, g_stride: g, u_stride: u, d_stride: d,
            resident: HashMap::new(),
            slot_key: vec![None; n_slots],
            slot_epoch: vec![0u64; n_slots],
            epoch: 0,
            hits: 0, misses: 0, evictions: 0, promote_bytes: 0,
        })
    }

    /// Resolve expert `e` to a VRAM slot. Hit → touch LRU and return. Miss →
    /// async H2D promote of its (gate, up, down) bundle (same stream as every
    /// GEMV → ordering is free), evicting the coldest slot when full.
    fn slot_for(
        &mut self,
        ctx: &CudaContextWrapper,
        key: (usize, u32),
        e: usize,
        gate: &HostQWeight3D, up: &HostQWeight3D, down: &HostQWeight3D,
    ) -> Result<i32> {
        if let Some(&s) = self.resident.get(&key) {
            self.hits += 1;
            self.epoch += 1;
            self.slot_epoch[s as usize] = self.epoch;
            return Ok(s);
        }
        self.misses += 1;
        let slot = match self.slot_key.iter().position(|k| k.is_none()) {
            Some(i) => i,
            None => { // full → coldest (LRU)
                let mut best = 0usize;
                for i in 1..self.n_slots {
                    if self.slot_epoch[i] < self.slot_epoch[best] { best = i; }
                }
                best
            }
        };
        if let Some(old) = self.slot_key[slot] {
            self.resident.remove(&old);
            self.evictions += 1;
        }
        // Layer strides may be smaller than the pool pitch (mixed quant):
        // promote only the real bytes at slot*pool_pitch.
        let (gl, ul, dl) = (gate.expert_stride as usize,
                            up.expert_stride as usize,
                            down.expert_stride as usize);
        let (gs, us, ds) = (self.g_stride, self.u_stride, self.d_stride);
        if gl > gs || ul > us || dl > ds {
            return Err(InfernixError::BackendError(format!(
                "gpuxpert: expert stride {gl}/{ul}/{dl} exceeds pool pitch {gs}/{us}/{ds}")));
        }
        {
            let mut dst = self.gate.buf.slice_mut(slot * gs..slot * gs + gl);
            ctx.memcpy_htod_u8_view(&gate.data[e * gl..(e + 1) * gl], &mut dst)
                .map_err(|e| InfernixError::BackendError(format!("gpuxpert promote gate: {e}")))?;
            let mut dst = self.up.buf.slice_mut(slot * us..slot * us + ul);
            ctx.memcpy_htod_u8_view(&up.data[e * ul..(e + 1) * ul], &mut dst)
                .map_err(|e| InfernixError::BackendError(format!("gpuxpert promote up: {e}")))?;
            let mut dst = self.down.buf.slice_mut(slot * ds..slot * ds + dl);
            ctx.memcpy_htod_u8_view(&down.data[e * dl..(e + 1) * dl], &mut dst)
                .map_err(|e| InfernixError::BackendError(format!("gpuxpert promote down: {e}")))?;
        }
        self.epoch += 1;
        self.slot_epoch[slot] = self.epoch;
        self.slot_key[slot] = Some(key);
        self.resident.insert(key, slot as i32);
        self.promote_bytes += (gl + ul + dl) as u64;
        Ok(slot as i32)
    }
}

#[cfg(feature = "cuda")]
impl Drop for GpuExpertCache {
    fn drop(&mut self) {
        if self.hits + self.misses == 0 { return; }
        let n = self.hits + self.misses;
        eprintln!(
            "[gpuxpert] {} slots ({:.0} MB pool) — access={} hit={:.1}% evict={} promoted={:.1} MB",
            self.n_slots,
            (self.n_slots * (self.g_stride + self.u_stride + self.d_stride)) as f64 / 1e6,
            n, 100.0 * self.hits as f64 / n as f64,
            self.evictions, self.promote_bytes as f64 / 1e6,
        );
    }
}

/// Budget-aware init, called from arch load paths AFTER weights + KV are
/// resident so `mem_get_info` reflects real free VRAM. Validates that every
/// layer's expert bundle has the same strides/fmt (one pool serves all) —
/// heterogeneous experts → `Ok(None)` + reason (forward keeps CPU-MoE).
#[cfg(feature = "cuda")]
fn maybe_init_gpu_expert_cache(
    ctx: &CudaContextWrapper,
    layers: &[(&HostQWeight3D, &HostQWeight3D, &HostQWeight3D)],
    n_used: usize,
) -> Result<Option<Box<GpuExpertCache>>> {
    if !gpu_expert_cache_enabled() { return Ok(None); }
    let (g0, u0, d0) = layers[0];
    // Per-role slot pitch = max expert stride across layers: layers may mix
    // quants (Ornith: down_proj Q6_K on some layers, Q4_K on others) — one
    // pool serves all, padded to the widest payload; per-layer fmt rides the
    // WtView at launch. Geometry (rows/cols) must be uniform — the kernels
    // launch one grid for all slots.
    let (mut g_pool, mut u_pool, mut d_pool) = (
        g0.expert_stride as usize, u0.expert_stride as usize, d0.expert_stride as usize);
    for (i, (g, u, d)) in layers.iter().enumerate() {
        if g.repacked || u.repacked || d.repacked {
            eprintln!("[gpuxpert] OFF: INX_REPACK layout is CPU-only (GPU kernels read GGUF order)");
            return Ok(None);
        }
        if !(matches!(g.fmt, FfnFormat::Q4_K | FfnFormat::Q6_K)
            && matches!(u.fmt, FfnFormat::Q4_K | FfnFormat::Q6_K)
            && matches!(d.fmt, FfnFormat::Q4_K | FfnFormat::Q6_K))
        {
            eprintln!("[gpuxpert] OFF: layer {i} unsupported expert quant g={:?} u={:?} d={:?}",
                      g.fmt, u.fmt, d.fmt);
            return Ok(None);
        }
        if g.rows != g0.rows || g.cols != g0.cols
            || u.rows != u0.rows || u.cols != u0.cols
            || d.rows != d0.rows || d.cols != d0.cols
        {
            eprintln!("[gpuxpert] OFF: layer {i} expert geometry differs from layer 0 \
                       (heterogeneous MoE dims not supported)");
            return Ok(None);
        }
        g_pool = g_pool.max(g.expert_stride as usize);
        u_pool = u_pool.max(u.expert_stride as usize);
        d_pool = d_pool.max(d.expert_stride as usize);
    }
    let (gate, up, down) = (g0, u0, d0);
    let bundle = (g_pool + u_pool + d_pool) as u64;
    let budget_mb = std::env::var("INX_GPUEXPERT_MB").ok()
        .and_then(|v| v.parse::<u64>().ok()).unwrap_or(4096);
    let (free, _total) = ctx.mem_get_info()
        .map_err(|e| InfernixError::BackendError(format!("gpuxpert vram query: {e}")))?;
    let budget = (budget_mb << 20).min((free as u64).saturating_sub(512 << 20));
    let n_slots = (budget / bundle.max(1)) as usize;
    if n_slots < n_used {
        eprintln!("[gpuxpert] OFF: {budget} B budget fits only {n_slots} slots < {n_used} needed");
        return Ok(None);
    }
    let c = GpuExpertCache::new(ctx, gate, up, down, (g_pool, u_pool, d_pool), n_slots, n_used)?;
    eprintln!(
        "[gpuxpert] ON — {n_slots} slots = {:.0} MB VRAM (bundle {:.2} MB/expert, budget {} MB, free {} MB, top-{n_used} routing)",
        (n_slots * bundle as usize) as f64 / 1e6,
        bundle as f64 / 1e6, budget_mb, free >> 20,
    );
    Ok(Some(Box::new(c)))
}

/// Columns the batched prefill path processes per forward call.
///
/// Hard-capped by `MMVQ_MAX_NCOLS` in the CUDA sources: `gemv_*_mmvq_ncols_f32`
/// accumulates into a `float tmp[MMVQ_MAX_NCOLS]` register array, so asking for
/// more columns than that silently drops them. Raising this requires raising
/// the kernel-side constant first (see research/ENGINE_PORT_REFERENCE.md, the
/// llama.cpp MMVQ section).
pub const PREFILL_MAX_N: usize = 8;

/// Columns per batched-prefill call, `INFERNIX_PREFILL_N` overriding the default.
///
/// Resolved once and cached: the buffers are sized for `PREFILL_MAX_N`, so a
/// value that changed mid-run could outgrow them. Clamped rather than rejected
/// because this is a tuning knob, not an API.
#[cfg(feature = "cuda")]
/// PagedAttention state (vLLM) for the live KV cache.
///
/// The KV allocation is unchanged in SIZE — it is reinterpreted as a pool of
/// `num_blocks` blocks of `block_size` positions — but a sequence no longer
/// owns a contiguous range of it. Instead it holds a block table mapping its
/// logical block index to a physical block id, and logical position `j` resolves
/// to `block_table[j / block_size] * block_size + (j % block_size)`.
///
/// Why this matters here: the engine currently reserves `max_seq_len * kv_dim`
/// per layer for ONE sequence and serializes every request behind a mutex, so N
/// concurrent users get 1/N throughput each. Contiguous KV is what makes that
/// unavoidable — a second sequence has nowhere to live. Paging is the
/// prerequisite for continuous batching, not an optimization of the single-
/// sequence path.
///
/// With the identity table `[0, 1, 2, ...]` the address map is exactly the
/// contiguous one, which is how this is verified: same prompt, same greedy
/// output, byte for byte.
#[cfg(feature = "cuda")]
pub struct PagedKv {
    /// Physical block id per logical block, for the single resident sequence.
    /// Device-side because the store and attention kernels index it directly —
    /// a host-side table would have to be uploaded per token and could not be
    /// captured in a CUDA graph.
    pub block_table: CudaSlice<i32>,
    /// Positions per block. Power of two so the kernels' `/` and `%` reduce to
    /// shift and mask.
    pub block_size: usize,
    /// Blocks in the pool. `num_blocks * block_size >= max_seq_len`.
    pub num_blocks: usize,
    /// Row stride of `block_table`. Sequence `s` owns
    /// `block_table[s * max_blocks_per_seq .. (s+1) * max_blocks_per_seq]`.
    /// With one resident sequence this is the whole pool.
    pub max_blocks_per_seq: usize,
    /// Host mirror of `block_table`, so growth can be pushed without a readback.
    pub table_host: Vec<i32>,
    /// Owner of the physical blocks: free list, ref counts, LRU, prefix cache.
    /// Bookkeeping only — the KV bytes live in device memory, so the allocator's
    /// host pools are not allocated (see `BlockAllocator::new`).
    pub allocator: crate::block_allocator::BlockAllocator,
    /// Logical→physical map for the one resident sequence. Multi-sequence
    /// batching replaces this with one table per sequence.
    pub table: crate::block_allocator::BlockTable,
    /// Per-slot logical→physical maps for batched decode. Slot `s` owns
    /// `block_table[s * max_blocks_per_seq ..]` on device. Empty until
    /// `paged_reserve_slots` runs.
    ///
    /// Kept beside `table` rather than replacing it so the single-sequence path
    /// (every current caller) is untouched while the batched path is proven.
    pub slots: Vec<crate::block_allocator::BlockTable>,
    /// Positions of the resident batch, one per slot. Device-side because the
    /// batched store and attention kernels index it by `blockIdx`.
    pub pos_batch: Option<CudaSlice<i32>>,
    /// One vocab-wide staging buffer for the per-column LM head.
    ///
    /// `gpu_lm_head` writes a whole `CudaSlice` and dispatches across several
    /// kernels with different shared-memory budgets; giving it a view would mean
    /// duplicating that whole function just to change one parameter type. One
    /// staging buffer plus a device-to-device copy per column is ~1 MB and a few
    /// microseconds, against a vocab-sized GEMV that dominates either way.
    pub logits_one: Option<CudaSlice<f32>>,
}

/// Whether `gemv_*_mmvq_ncols_f32` exists for this format AND the inner
/// dimension is a whole number of quant blocks.
///
/// Both halves matter. A missing kernel is a clean dispatch failure; an
/// unaligned `cols` is not — the kernel would read a partial final block and
/// return a slightly wrong dot product with no error anywhere.
#[cfg(feature = "cuda")]
#[inline]
fn ncols_capable(fmt: FfnFormat, cols: usize) -> bool {
    let blk = match fmt {
        FfnFormat::Q4_K | FfnFormat::Q6_K => 256,
        FfnFormat::Q5_0 | FfnFormat::Q8_0 => 32,
        _ => return false,
    };
    cols % blk == 0
}

pub fn prefill_width() -> usize {
    static WIDTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("INFERNIX_PREFILL_N").ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(PREFILL_MAX_N)
            .clamp(1, PREFILL_MAX_N)
    })
}

/// Print how far the batched prefill's final logits drift from the per-token
/// path's. Used by `INFERNIX_PREFILL_VERIFY=1` only.
///
/// The two paths are not expected to be bit-identical: they run different
/// kernels for the same math (per-token takes the fused QKV / fused gate-up /
/// fused down+residual fast paths, batched goes through `gemv_*_mmvq_ncols_f32`
/// uniformly), so activation re-quantization points and dp4a accumulation order
/// both differ. What matters is whether the drift is float noise or a bug, so
/// report absolute scale, relative scale, and whether the argmax still agrees.
#[cfg(feature = "cuda")]
fn report_logit_delta(reference: &[f32], batched: &[f32], n_tokens: usize, label: &str) {
    if reference.len() != batched.len() || reference.is_empty() {
        eprintln!("  [PREFILL-VERIFY] length mismatch: ref={} batched={}",
            reference.len(), batched.len());
        return;
    }
    let argmax = |v: &[f32]| -> usize {
        let mut best = 0usize;
        for (i, x) in v.iter().enumerate() {
            if *x > v[best] { best = i; }
            let _ = x;
        }
        best
    };
    let ref_top = argmax(reference);
    let bat_top = argmax(batched);

    let mut max_abs = 0.0f32;
    let mut max_abs_at = 0usize;
    let mut sum_sq = 0.0f64;
    let mut ref_absmax = 0.0f32;
    for (i, (&r, &b)) in reference.iter().zip(batched.iter()).enumerate() {
        let d = (r - b).abs();
        if d > max_abs { max_abs = d; max_abs_at = i; }
        sum_sq += (d as f64) * (d as f64);
        if r.abs() > ref_absmax { ref_absmax = r.abs(); }
    }
    let rms = (sum_sq / reference.len() as f64).sqrt();

    // Margin between the winner and the runner-up in the reference. A drift far
    // below this margin cannot flip the greedy choice at this step; a drift near
    // or above it means divergence is a matter of when, not if.
    let mut runner_up = f32::NEG_INFINITY;
    for (i, &r) in reference.iter().enumerate() {
        if i != ref_top && r > runner_up { runner_up = r; }
    }
    let margin = reference[ref_top] - runner_up;

    eprintln!(
        "  [PREFILL-VERIFY] {label}, {n_tokens} tokens, vocab {}: max|d|={max_abs:.6} (idx {max_abs_at}), \
         rms={rms:.6}, |a|max={ref_absmax:.4}, top1 a={ref_top} b={bat_top} ({}), \
         a top1-top2 margin={margin:.6}",
        reference.len(),
        if ref_top == bat_top { "agree" } else { "DIFFER" },
    );
}

/// Column-major N-token activation set for the batched prefill forward
/// (`forward_prefill_chunk`).
///
/// Layout contract — every buffer stores `PREFILL_MAX_N` columns of a fixed row
/// dimension `dim`, with token `c` occupying the contiguous range
/// `[c*dim, (c+1)*dim)`. That single choice makes three things line up:
///
///   1. `quantize_q8_1_f32_blocks` handed `n*dim` elements as ONE logical row
///      emits `n*dim/32` back-to-back 36-byte Q8_1 blocks — i.e. exactly `n`
///      quantized columns at a stride of `(dim/32)*36` bytes. No new kernel.
///   2. That stride is precisely the `act_stride_bytes` argument
///      `gpu_gemv_mmvq_ncols` forwards to the ncols GEMM kernels.
///   3. Those kernels write `output[c*rows + row]`, which is the same
///      column-major layout again — so the output of one projection is a legal
///      input to the next with zero repacking.
///
/// Elementwise ops (residual add, SiLU*mul) therefore cover all `n` columns in
/// ONE launch over `n*dim` elements. Only RMSNorm needs a per-row grid, and
/// only RoPE / KV-store / attention stay per-token (they are position-dependent
/// and read `pos` from device memory).
///
/// Allocated lazily by `ensure_prefill_batch` so models that never take the
/// batched path (MoE, hybrid-SSM, unsupported quant formats) pay no VRAM.
#[cfg(feature = "cuda")]
struct PrefillBatch {
    /// Columns the buffers are sized for (always `PREFILL_MAX_N`). Kept as a
    /// field so a short tail chunk can assert it fits.
    max_n: usize,
    hidden_dim: usize,
    /// `num_heads * head_dim` — rows of q_proj, and the attention output width.
    q_rows: usize,
    /// `num_kv_heads * head_dim` — rows of k_proj / v_proj.
    kv_rows: usize,
    /// Widest FFN intermediate across layers.
    inter: usize,

    /// Running residual stream. `max_n * hidden_dim`.
    hidden: CudaSlice<f32>,
    /// Pre-attention RMSNorm output (q/k/v projection input). `max_n * hidden_dim`.
    norm: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    /// Attention output = o_proj input. `max_n * q_rows`.
    attn: CudaSlice<f32>,
    /// o_proj output. `max_n * hidden_dim`.
    o: CudaSlice<f32>,
    /// Post-attention RMSNorm output (FFN input). `max_n * hidden_dim`.
    ffn: CudaSlice<f32>,
    /// gate_proj output, then silu(gate)*up in place. `max_n * inter`.
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    /// down_proj output. `max_n * hidden_dim`.
    down: CudaSlice<f32>,
    /// Absolute position of each column. Uploaded once per chunk; the per-token
    /// RoPE / cache-store / attention launches address column `c` with
    /// `pos.slice(c..c+1)`, so no per-token host-to-device round trip.
    pos: CudaSlice<i32>,
}

#[cfg(feature = "cuda")]
enum FfnKind {
    Dense(DenseFfn),
    Moe(MoeFfn),
    /// CPU MoE — fused 3D slab per role. Storage shippable in Session I;
    /// compute deferred to Session J (`gpu_moe_ffn_cpu_fused`).
    MoeCpuFused(MoeFfnCpuFused),
    /// CPU MoE — per-expert 2D tensors. Storage shippable in Session I;
    /// compute deferred to Session J (`gpu_moe_ffn_cpu_per_expert`).
    MoeCpuPerExpert(MoeFfnCpuPerExpert),
}

// ═══════════════════════════════════════════════════════════
// MODEL
// ═══════════════════════════════════════════════════════════

/// Recurrent-state snapshots taken during a speculative verify.
///
/// A hybrid model carries a Gated-DeltaNet recurrence that is mutated IN PLACE
/// per token. A rejected draft therefore corrupts state that the KV rollback
/// cannot touch — which is why speculative decoding was previously refused on
/// every recurrent arch. Snapshot slot `c` holds the conv+ssm state as it stood
/// after verify column `c`, so accepting `k` of `D` drafts restores exactly the
/// state that a non-speculative run would have reached.
///
/// Per layer the buffer is `depth * len` elements; slot `c` lives at
/// `c * len`. Only recurrent layers get real storage.
#[cfg(feature = "cuda")]
pub struct RecurrentSnapshot {
    pub depth: usize,
    pub conv: Vec<CudaSlice<f32>>,
    pub ssm: Vec<CudaSlice<f32>>,
    pub conv_len: Vec<usize>,
    pub ssm_len: Vec<usize>,
}

#[cfg(feature = "cuda")]
pub struct LlamaGpuModel {
    pub ctx: CudaContextWrapper,

    /// Speculative-verify state. `snap_depth > 0` puts the batched prefill into
    /// verify mode: it snapshots the recurrent state at each column boundary
    /// and emits logits for every column instead of only the last. Zero on
    /// every non-speculative path, so prefill pays nothing for this.
    verify_snap: Option<RecurrentSnapshot>,
    verify_snap_depth: usize,
    verify_all_logits: bool,
    /// `[m x vocab]` staging for the per-column LM head during verify.
    verify_logits: Option<CudaSlice<f32>>,

    /// Tokens the KV cache and recurrent state currently hold, in order.
    ///
    /// A chat turn's prompt is the previous turn's text plus a new message, so
    /// almost all of it is already resident. Without this the server re-prefills
    /// the whole conversation every request — measured on the 9B, a ~1200-token
    /// prompt costs 9.85 s against 1.71 s for a 9-token one, for the same reply.
    cache_tokens: Vec<u32>,
    /// Recurrent state as of the end of `cache_tokens`.
    ///
    /// KV alone is not enough to resume a hybrid arch: a Gated-DeltaNet layer's
    /// state is a function of every preceding token and cannot be reconstructed
    /// from a cache slice. One snapshot at the end of the resident prefix is
    /// what makes resumption legal, and is also why the reuse is all-or-nothing
    /// on recurrent models — there is no snapshot at an interior position.
    cache_snap: Option<RecurrentSnapshot>,
    /// Recurrent state at the end of the last PROMPT (before generation).
    cache_snap_prompt: Option<RecurrentSnapshot>,
    /// Length of the last prompt — the position `cache_snap_prompt` belongs to.
    cache_prompt_len: usize,
    /// Off switch for the prefix cache (`--no-prefix-cache`), for A/B only.
    pub prefix_cache_disabled: bool,

    // Global weights
    embed_tokens: CudaSlice<half::f16>,  // F16: 272MB vs 544MB f32
    lm_head: CudaSlice<half::f16>,      // F16: 272MB vs 544MB f32 (for tied: same buffer)
    lm_head_q50: Option<CudaSlice<u8>>, // Q5_0: 93.6MB — 2.9x less bandwidth than f16
    lm_head_rows: usize,
    lm_head_cols: usize,
    lm_head_blocks: usize,
    norm: CudaSlice<f32>,
    /// GPT-2 `output_norm.bias` — pairs with `norm` above. `Some` only when
    /// `ArchVariant::use_layer_norm`; the loader errors if the flag is set and
    /// the tensor is absent, so this can never silently degrade.
    output_norm_bias: Option<CudaSlice<f32>>,
    /// Absolute learned position embeddings (`position_embd`, HF `wpe`),
    /// `[max_seq_len x hidden]`, added to the hidden state right after the
    /// token embedding. `Some` only when `ArchVariant::use_abs_pos_embd`.
    pos_embd: Option<CudaSlice<f32>>,

    // Per-layer weights
    layers: Vec<LayerWeights>,

    // Pre-allocated scratch buffers (no alloc in forward loop)
    embed_buf: CudaSlice<f32>,
    hidden_buf: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
    pub logits_buf: CudaSlice<f32>,
    /// MTP (NextN) speculative drafter — Some when --spec-type draft-mtp and
    /// the GGUF carries blk.*.nextn.* weights (loaded post-construction).
    pub mtp: Option<crate::mtp::MtpProposer>,
    /// Live MTP drafting in the decode loop. ON by default now that the
    /// verify path settles recurrence + position via verify_commit (GDN
    /// snapshot restore + KV overwrite) — measured degenerate-output bug is
    /// fixed. Set INFERNIX_MTP_VERIFY=0 to disable.
    pub mtp_verify_enabled: bool,
    /// MTP acceptance counters (accepted / drafted tokens) for diagnostics.
    pub mtp_stats_accepted: u64,
    pub mtp_stats_drafted: u64,
    /// MTP prefill capture: (pos0, post-final-norm trunk hidden per prompt
    /// position). Filled by the prefill tail when an MTP drafter is loaded;
    /// `mtp_warm_after_prefill` replays it through the module so its KV cache
    /// covers the whole prompt — without this the drafter attends over one
    /// token and drafts are near-random once real context matters.
    pub mtp_warm_capture: Vec<f32>,
    pub mtp_warm_pos0: usize,
    /// Adaptive spec-decode gate (sglang-style): rolling acceptance over the
    /// last `MTP_GATE_WINDOW` rounds; drafting pauses when it drops below
    /// `MTP_GATE_MIN_ACC` so a weak/untrained nextn head can't turn the
    /// verify overhead into a 2x slowdown.
    pub mtp_gate_window: Vec<f64>,
    pub mtp_gate_paused: bool,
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
    /// Column-major N-token activation set for the batched prefill forward
    /// (`forward_prefill_chunk`). Allocated lazily on first use so models that
    /// never take the batched path (MoE, hybrid-SSM, unsupported quant formats)
    /// pay nothing. See `PrefillBatch`.
    prefill_batch: Option<PrefillBatch>,
    /// PagedAttention state. `None` = contiguous KV (the historical layout).
    /// See `PagedKv`.
    paged_kv: Option<PagedKv>,
    /// INT8 KV cache. Halves KV bytes against f16, which on a model whose
    /// context ceiling is set by a few attention layers is the difference
    /// between a context that fits and one that does not. Mutually exclusive
    /// with `kv_f16`; when set, `k_cache_q8`/`v_cache_q8` hold the quants and
    /// `k_scale_q8`/`v_scale_q8` one f16 per (slot, kv_head).
    kv_q8: bool,
    /// INT4 KV. Quarter of f16. Shares the per-(slot, kv_head) scale layout
    /// with int8; values are packed two per byte, so the quant buffer is
    /// `kv_dim/2` bytes per slot. Mutually exclusive with `kv_q8`/`kv_f16`.
    kv_q4: bool,
    k_cache_q4: Vec<CudaSlice<u8>>,
    v_cache_q4: Vec<CudaSlice<u8>>,
    k_cache_q8: Vec<CudaSlice<i8>>,
    v_cache_q8: Vec<CudaSlice<i8>>,
    k_scale_q8: Vec<CudaSlice<half::f16>>,
    v_scale_q8: Vec<CudaSlice<half::f16>>,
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
    /// GPU expert cache (`INX_GPUEXPERT=1`): VRAM-resident hot subset of the
    /// host-routed experts, shared by every MoE arch's forward through
    /// `gpu_moe_cached`. None = off → CPU-MoE fallback.
    gpu_expert_cache: Option<Box<GpuExpertCache>>,

    // Mamba2 recurrent state (per layer; empty Vecs for non-SSM models) + scratch
    conv_state: Vec<CudaSlice<f32>>,        // [conv_dim × (d_conv-1)] channel-major
    ssm_state: Vec<CudaSlice<f32>>,         // [n_head × head_dim × d_state]
    mamba_xin_buf: Option<CudaSlice<f32>>,  // scratch-sized copy of attn_norm out
    mamba_zx_buf: Option<CudaSlice<f32>>,   // [d_in_proj] in_proj output
    mamba_xc_buf: Option<CudaSlice<f32>>,   // [conv_dim] conv output (x|B|C)
    mamba_y_buf: Option<CudaSlice<f32>>,    // [d_inner] scan output
    mamba_o_buf: Option<CudaSlice<f32>>,    // [hidden] ssm_out projection
    mamba_xdb_buf: Option<CudaSlice<f32>>,  // M1: [dt_rank+2*d_state] ssm_x output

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

    /// Qwen3.5-MoE (Gated DeltaNet hybrid) weights + dims. `Some` only when the
    /// loaded model is qwen35moe — the forward path branches on this. Boxed to
    /// keep the common (None) case cheap in the struct footprint.
    pub qwen35moe: Option<Box<Qwen35MoeData>>,
    /// Current token id for the qwen35moe forward (embedding is dequantized
    /// from `Qwen35MoeData::tok_host` on the host, so the token — not a
    /// pre-embedded `embed_buf` — drives the forward). Set by the embed/forward
    /// entry points before dispatching into `forward_qwen35moe`.
    pub qwen_token: u32,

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
    /// MoE expert gating function: false = softmax (Mixtral/OLMoE/Qwen3-MoE),
    /// true = sigmoid (glm4-moe / cohere2moe / afmoe default per llama.cpp
    /// 2026-07-07 scan; DeepSeek-family, dots1, bailingmoe2, minimax-m2,
    /// grovemoe read the GGUF field and may be either — set from metadata
    /// key `<arch>.expert_gating_func` when present, or the arch default).
    /// Dispatch: `gpu_moe_topk` picks `moe_topk_sigmoid_f32` when true,
    /// `moe_topk_softmax_f32` otherwise. Same kernel signature so the launcher
    /// only swaps the function name.
    pub moe_gate_sigmoid: bool,
    /// Q/K RMSNorm shape. true = per-head dim (Qwen3/Qwen3-MoE — gamma is
    /// {n_embd_head_k}, broadcast across heads). false = full vec (OLMoE).
    pub qk_norm_per_head: bool,
    /// Apply Q/K norm AFTER RoPE (Llama4 use_kq_norm) instead of before (Qwen3).
    pub qk_norm_post_rope: bool,
    /// Llama-3-style per-channel RoPE long/short factors (rope_factors_long/short).
    pub rope_long_factors: bool,
    /// Multi-section / IM-RoPE (Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.5-MoE /
    /// Qwen3-Next / Kimi Linear). Reads `<arch>.rope.dimension_sections` from
    /// the GGUF (4 ints) and partitions the rotated dims into 4 streams.
    pub use_rope_multi: bool,
    /// Section dim counts (pair-indices per section) for multi-section RoPE.
    /// Only used when `use_rope_multi` is true. Default `[0; 4]`.
    pub rope_sections: [i32; 4],
    /// IM-RoPE (Qwen3 mod-3 interleaving) vs standard mRoPE (contiguous ranges).
    /// Only meaningful when `use_rope_multi` is true.
    pub rope_is_imrope: bool,
    /// Embedding output × sqrt(n_embd) at input (Gemma family).
    pub embed_scale: f32,
    /// Attention logit softcap (Gemma2). 0 = no cap.
    pub attn_softcap: f32,
    /// Final-logits softcap (Gemma2). 0 = no cap.
    pub final_logit_softcap: f32,
    /// Sliding-window attention size (>0 enables ISWA: Gemma2 alternates
    /// global/sliding layers; Gemma3 has explicit pattern). 0 = global only.
    pub sliding_window: usize,
    /// SWA pattern period from `<arch>.attention.sliding_window_pattern`.
    /// Semantics (llama.cpp set_swa_pattern): layer `il` is sliding-window
    /// iff `il % pattern < pattern - 1`; the last layer of each group is full
    /// attention. 0 = no pattern (every layer with a window is SWA).
    pub swa_pattern: u32,
    /// RoPE base for the SWA (local) layers — gemma3 dual-rope: global layers
    /// use `rope.freq_base` (1e6), local layers use `rope.freq_base_swa`
    /// (default 1e4). Only meaningful when sliding_window > 0.
    pub rope_freq_base_swa: f32,
    /// Sandwich norms (Gemma2/3): extra RMSNorm after attn block and after FFN block.
    pub use_post_attn_norm: bool,
    pub use_post_ffn_norm: bool,

    // ═══════════════════════════════════════════════════════════════════
    // GPT-2-family normalization / activation / positional encoding
    //
    // The block shape is Llama's; only these four behaviors differ. Each flag
    // is arch-agnostic — any arch that sets it reaches the matching kernel in
    // `infernix_tensor::cuda_gpt2` / `crate::gpt2_gpu`. GPT-2 is simply the
    // first arch that needs all of them.
    // ═══════════════════════════════════════════════════════════════════

    /// false = RMSNorm (Llama baseline: no mean subtraction, no bias).
    /// true = GPT-2 LayerNorm: `(x - mean) / sqrt(var + eps) * w + b`, with
    /// the affine bias coming from `*.norm.bias`. Dispatch:
    /// `gpt2_gpu::layernorm` instead of `gpu_rms_norm_into`.
    pub use_layer_norm: bool,
    /// FFN activation + shape. false = gated SwiGLU `silu(ffn_gate) * ffn_up`.
    /// true = GPT-2 `gelu(ffn_up)` — there is no `ffn_gate` tensor, so
    /// `DenseFfn::up` carries `ffn_up` and `DenseFfn::gate` is an unused stub.
    pub ffn_gelu: bool,
    /// Absolute learned position embeddings (`position_embd`, a.k.a. wpe),
    /// added to the hidden state immediately after the token embedding.
    pub use_abs_pos_embd: bool,
    /// Apply RoPE to Q/K. false = the arch positions with absolute embeddings
    /// instead, so both `gpu_rope` call sites must be skipped. true = baseline.
    pub use_rope: bool,
    /// Dequantize every 2D weight to F32 at load. Set for arches whose GGUF
    /// ships formats with no native GPU GEMV (IQ4_NL and friends) — those fall
    /// through `detect_ffn_format`'s `_ => F32` arm today and would upload raw
    /// quant bytes labelled F32. Correctness over footprint.
    pub force_f32_weights: bool,

    // ═══════════════════════════════════════════════════════════════════
    // Qwen 3.5 / 3.5-MoE / 3-Next / Kimi-Linear **Gated DeltaNet** hybrid
    // attention (Phase 9). Populated when arch is in {qwen35, qwen35moe,
    // qwen3next, kimi-linear, delta-net-base}.
    //
    // CRITICAL: This is **Gated DeltaNet linear attention** (Yang et al.),
    // **NOT state-space models** despite the SSM_*-prefixed field names
    // below. llama.cpp reuses the SSM_* GGUF metadata schema slots as
    // convenient storage for DeltaNet parameters. The kernels operate on
    // delta-rule + exponential gating + L2-norm-Q/K + causal-conv1d math,
    // not on Mamba's selective-scan SSM math.
    //
    // We keep the `ssm_*` field NAMES below to match the GGUF metadata
    // keys (so `gguf.get_*("...ssm.conv_kernel")` reads correctly), but
    // every kernel that consumes these is named `gdn_*` for clarity.
    // ═══════════════════════════════════════════════════════════════════

    /// MoE routed-expert FFN size. 0 = use `n_ff / n_expert_used` fallback.
    /// GGUF key: `<arch>.expert_feed_forward_length`. Ref qwen35moe.cpp:5.
    pub n_ff_exp: u32,
    /// MoE shared-expert FFN size. 0 = use `n_ff` fallback.
    /// GGUF key: `<arch>.expert_shared_feed_forward_length`. Ref qwen35moe.cpp:6.
    pub n_ff_shexp: u32,
    /// Attention output scale. 0.0 = use `1.0 / sqrt(head_dim)` default.
    /// Most arches leave this 0; Granite/Llama4 set non-zero.
    /// GGUF key: `<arch>.attention.scale`. Ref qwen35moe.cpp:341.
    pub f_attention_scale: f32,

    /// SSM 1D-conv kernel width (typically 4). GGUF: `<arch>.ssm.conv_kernel`.
    pub ssm_d_conv: u32,
    /// SSM inner dim. GGUF: `<arch>.ssm.inner_size`.
    pub ssm_d_inner: u32,
    /// SSM state dim (also = head_k_dim = head_v_dim for DeltaNet).
    /// GGUF: `<arch>.ssm.state_size`. Ref qwen35moe.cpp:14.
    pub ssm_d_state: u32,
    /// DeltaNet number of V heads. GGUF: `<arch>.ssm.time_step_rank`.
    /// Ref qwen35moe.cpp:67 (`n_v_heads = hparams.ssm_dt_rank`).
    pub ssm_dt_rank: u32,
    /// DeltaNet number of K heads (also = num_groups for hybrid SSM).
    /// GGUF: `<arch>.ssm.group_count`. Ref qwen35moe.cpp:66.
    pub ssm_n_group: u32,

    /// Number of extra MTP/NextN decoder blocks appended beyond the main
    /// stack. 0 = no MTP head. GGUF: `<arch>.nextn_predict_layers`.
    /// Ref qwen35moe.cpp:19.
    pub n_layer_nextn: u32,
    /// Interval at which a layer is FULL attention (not linear). Default 4
    /// (so layers 0,1,2 linear; layer 3 standard; …). GGUF:
    /// `<arch>.full_attention_interval`. Ref qwen35moe.cpp:25-29.
    pub full_attn_interval: u32,
    /// Per-layer is-recurrent (linear attention) mask. Populated either from
    /// the explicit GGUF array `<arch>.attention.recurrent_layers` OR
    /// computed from `full_attn_interval` (every `interval`-th layer is
    /// standard). Empty Vec = "all layers are standard attention" (i.e. the
    /// arch doesn't use hybrid linear-attn). Length matches the trunk layers
    /// (not counting MTP). Ref qwen35moe.cpp:22-30.
    pub is_recr_per_layer: Vec<bool>,
}

impl Default for ArchVariant {
    fn default() -> Self {
        Self {
            moe_normalize_weights: false,
            moe_expert_weights_scale: 1.0,
            moe_has_shared_experts: false,
            moe_gate_sigmoid: false,
            qk_norm_per_head: false,
            qk_norm_post_rope: false,
            rope_long_factors: false,
            use_rope_multi: false,
            rope_sections: [0; 4],
            rope_is_imrope: false,
            embed_scale: 1.0,
            attn_softcap: 0.0,
            final_logit_softcap: 0.0,
            sliding_window: 0,
            swa_pattern: 0,
            rope_freq_base_swa: 0.0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            f_attention_scale: 0.0,
            ssm_d_conv: 0,
            ssm_d_inner: 0,
            ssm_d_state: 0,
            ssm_dt_rank: 0,
            ssm_n_group: 0,
            n_layer_nextn: 0,
            full_attn_interval: 4,
            is_recr_per_layer: Vec::new(),
            use_post_attn_norm: false,
            use_post_ffn_norm: false,
            use_layer_norm: false,
            ffn_gelu: false,
            use_abs_pos_embd: false,
            use_rope: true,
            force_f32_weights: false,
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
            // qwen35 / qwen35moe / qwen3next: ADD multi-section IM-RoPE on top
            // (4-section interleaved positional encoding). Reads sections from
            // `<arch>.rope.dimension_sections` (4 ints) when present.
            "qwen3" | "qwen3moe" => {
                v.qk_norm_per_head = true;
                v.qk_norm_post_rope = false;
                if n_expert > 0 { v.moe_normalize_weights = true; }
            }
            "qwen35" | "qwen35moe" | "qwen3next" => {
                v.qk_norm_per_head = true;
                v.qk_norm_post_rope = false;
                if n_expert > 0 { v.moe_normalize_weights = true; }
                // Multi-section IM-RoPE
                v.use_rope_multi = true;
                v.rope_is_imrope = true;   // Qwen3-family uses mod-3 interleaving
                if let Some(sects) = gguf.get_array_i32(&format!("{}.rope.dimension_sections", arch)) {
                    for (i, &s) in sects.iter().take(4).enumerate() {
                        v.rope_sections[i] = s;
                    }
                }
                // MoE FFN sizing (Phase 9 DeltaNet hparams — populated for the
                // Session A→F roadmap; forward path lands later).
                v.n_ff_exp   = gguf.get_usize(&format!("{}.expert_feed_forward_length", arch))
                    .unwrap_or(0) as u32;
                v.n_ff_shexp = gguf.get_usize(&format!("{}.expert_shared_feed_forward_length", arch))
                    .unwrap_or(0) as u32;
                v.moe_expert_weights_scale =
                    gguf.get_f32(&format!("{}.expert_weights_scale", arch)).unwrap_or(1.0);
                v.moe_has_shared_experts = v.n_ff_shexp > 0;
                v.f_attention_scale =
                    gguf.get_f32(&format!("{}.attention.scale", arch)).unwrap_or(0.0);
                // SSM / Gated DeltaNet linear-attention dims (qwen35moe.cpp:12-16)
                v.ssm_d_conv  = gguf.get_usize(&format!("{}.ssm.conv_kernel",    arch)).unwrap_or(0) as u32;
                v.ssm_d_inner = gguf.get_usize(&format!("{}.ssm.inner_size",     arch)).unwrap_or(0) as u32;
                v.ssm_d_state = gguf.get_usize(&format!("{}.ssm.state_size",     arch)).unwrap_or(0) as u32;
                v.ssm_dt_rank = gguf.get_usize(&format!("{}.ssm.time_step_rank", arch)).unwrap_or(0) as u32;
                v.ssm_n_group = gguf.get_usize(&format!("{}.ssm.group_count",    arch)).unwrap_or(0) as u32;
                // NextN / MTP head count (qwen35moe.cpp:19)
                v.n_layer_nextn = gguf.get_usize(&format!("{}.nextn_predict_layers", arch))
                    .unwrap_or(0) as u32;
                // Per-layer recurrent mask: either explicit array in GGUF
                // (qwen35moe.cpp:24) or derived from full_attention_interval
                // (default 4 → every 4th layer is standard).
                v.full_attn_interval = gguf.get_usize(&format!("{}.full_attention_interval", arch))
                    .unwrap_or(4) as u32;
                let n_layer_total = gguf.get_usize(&format!("{}.block_count", arch))
                    .unwrap_or(0);
                let n_layer_trunk = n_layer_total.saturating_sub(v.n_layer_nextn as usize);
                if let Some(mask) = gguf.get_array_i32(&format!("{}.attention.recurrent_layers", arch)) {
                    v.is_recr_per_layer = mask.iter().take(n_layer_trunk)
                        .map(|&x| x != 0)
                        .collect();
                } else if v.full_attn_interval > 0 && n_layer_trunk > 0 {
                    // Per qwen35moe.cpp:27-29 — every `full_attn_interval`-th
                    // layer is standard attention; the rest are linear (recr).
                    v.is_recr_per_layer = (0..n_layer_trunk)
                        .map(|i| ((i + 1) as u32 % v.full_attn_interval) != 0)
                        .collect();
                }
            }
            // qwen2vl / qwen3vl / qwen3vlmoe: vision multi-section RoPE
            // (standard mRoPE, t/h/w/extra ranges, NOT mod-3 interleaved).
            "qwen2vl" | "qwen3vl" | "qwen3vlmoe" => {
                v.qk_norm_per_head = true;
                v.use_rope_multi = true;
                v.rope_is_imrope = false;  // standard mRoPE
                if let Some(sects) = gguf.get_array_i32(&format!("{}.rope.dimension_sections", arch)) {
                    for (i, &s) in sects.iter().take(4).enumerate() {
                        v.rope_sections[i] = s;
                    }
                }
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
                // gemma2.cpp: pattern defaults to 2 (every 2nd layer full attn)
                v.swa_pattern = gguf.get_usize(&format!("{}.attention.sliding_window_pattern", arch))
                    .unwrap_or(2) as u32;
                v.attn_softcap = gguf.get_f32(&format!("{}.attn_logit_softcapping", arch))
                    .unwrap_or(50.0);
                v.final_logit_softcap = gguf.get_f32(&format!("{}.final_logit_softcapping", arch))
                    .unwrap_or(30.0);
                v.qk_norm_per_head = true;  // gemma2.cpp:64-65 — norms are [n_embd_head_k]
                let hidden = gguf.get_usize(&format!("{}.embedding_length", arch)).unwrap_or(2304);
                v.embed_scale = (hidden as f32).sqrt();
            }
            "gemma3" | "gemma3n" | "gemma4" => {
                v.use_post_attn_norm = true;
                v.use_post_ffn_norm = true;
                v.sliding_window = gguf.get_usize(&format!("{}.attention.sliding_window", arch))
                    .unwrap_or(1024);
                // gemma3.cpp: pattern defaults to 6 (5 SWA + 1 full per group)
                v.swa_pattern = gguf.get_usize(&format!("{}.attention.sliding_window_pattern", arch))
                    .unwrap_or(6) as u32;
                v.qk_norm_per_head = true;  // gemma3.cpp:64-65 — norms are [n_embd_head_k]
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

            // ── GPT-2 ────────────────────────────────────────────────────
            // Llama-shaped block graph, but: LayerNorm (mean/var + bias),
            // non-gated tanh-GELU FFN, learned absolute position embeddings,
            // no RoPE. The four forward flags below plus `force_f32_weights`
            // (this model's IQ4_NL/Q3_K weights have no native GEMV) are the
            // whole delta — the shared loader and forward handle the rest.
            // Ref: llama.cpp src/models/gpt2.cpp.
            "gpt2" => {
                v.use_layer_norm = true;
                v.ffn_gelu = true;
                v.use_abs_pos_embd = true;
                v.use_rope = false;
                v.force_f32_weights = true;
            }

            // ═══════════════════════════════════════════════════════════
            // DENSE LLAMA-CLONES (~50 arches) — work today via defaults
            // ═══════════════════════════════════════════════════════════
            // These arches share llama-style transformer shape: pre-norm
            // residual + RoPE + GQA attention + SwiGLU FFN + final RMSNorm.
            // Differences from llama are absorbed via GGUF metadata:
            //   - rope_freq_base / rope_freq_scale (per-arch)
            //   - head_dim (per-arch)
            //   - sliding_window / softcap (per-arch, set below if present)
            //
            // Listed exhaustively so the unsupported-arch error doesn't fire
            // and so the [arch] coverage log reports them as supported.
            //
            // Each entry below is verified against
            // research/llamacpp_audit_2026-06-20.md §1 to have NO blocking
            // features (no MLA, no SSM, no RWKV, no MoE shared expert, no
            // multi-section RoPE, no chunked-SWA, no Q-with-gate-split, no
            // squared-ReLU). Arches with blockers are in the unsupported
            // match above.
            "qwen" | "qwen2" | "qwen2.5"
            | "mistral" | "mistral3" | "mistral4" | "mixtral"
            | "stablelm" | "stable"
            | "starcoder" | "starcoder2"
            | "phi2"
            | "minicpm" | "minimax-m2"
            | "orion" | "plamo"
            | "openelm" | "olmo" | "olmo2"
            | "internlm2" | "internlm3"
            // granite moved to its own arm below for `rope_long_factors`
            | "baichuan" | "bloom"
            | "gptneox" | "codeshell" | "deci"
            | "refact" | "xverse" | "mpt"
            | "exaone" | "exaone4"
            | "jais" | "jais2"
            | "command-r" | "cohere2"
            | "smollm3" | "smallthinker" | "seed-oss"
            | "arcee" | "maincoder" | "mellum" | "mimo2"
            | "nemotron"
            | "ernie4-5"
            | "falcon"                  // Falcon-1 dense (NOT falcon-h1)
            | "gemma"                   // Gemma v1 (NOT gemma2/3/4)
            | "chatglm"
            | "hunyuan-dense"
            | "bitnet"                  // BitNet uses Llama shape + special quant
                => { /* defaults are fine */ }

            // ═══════════════════════════════════════════════════════════
            // DENSE MOE-CLONES — Mixtral-style softmax→top-k→renormalize
            // ═══════════════════════════════════════════════════════════
            // Per audit §1 these have MoE FFN but otherwise Llama-shape.
            // `moe_normalize_weights = true` matches Mixtral routing.
            "arctic" | "bailingmoe" | "bailingmoe2"
            | "cohere2moe" | "dbrx" | "dots1"
            | "ernie4-5-moe" | "exaone-moe"
            // glm4-moe / glm4moe moved to their own arm below (sigmoid + sandwich + shared)
            // granite-moe moved to its own arm below for `rope_long_factors`
            | "grok"                    // Grok adds embed-scale + softcap; partial support
            | "grovemoe"
            | "hunyuan-moe"
            | "nemotron-h-moe"
            | "phimoe"                  // Phi-MoE adds SWA + longrope; partial support
            | "openai-moe"              // gpt-oss adds SWA + sinks; partial support
                => {
                v.moe_normalize_weights = true;
            }

            // ═══════════════════════════════════════════════════════════
            // GLM-4 family — sandwich norm (pre + post norm on attn + ffn)
            // ═══════════════════════════════════════════════════════════
            "glm4" => {
                v.use_post_attn_norm = true;
                v.use_post_ffn_norm = true;
            }
            // glm4-moe (GLM-4.5 / GLM-4.6): sandwich norm + sigmoid MoE gate +
            // shared expert + multi-section rope (text tower collapses to standard).
            // Per llama.cpp glm4-moe.cpp scan 2026-07-07:
            //   - `hparams.expert_gating_func` defaults to SIGMOID when unset
            //   - `expert_weights_norm` (hparam) drives our `moe_normalize_weights`
            //   - `expert_weights_scale` (hparam) drives our `moe_expert_weights_scale`
            //   - `rope.dimension_sections` present but text-only inference uses
            //     standard NEOX rope (last section is 0)
            "glm4-moe" | "glm4moe" => {
                v.use_post_attn_norm = true;
                v.use_post_ffn_norm = true;
                v.moe_gate_sigmoid = true;              // llama.cpp default; GGUF may override
                if n_expert > 0 {
                    v.moe_normalize_weights =
                        gguf.get_usize(&format!("{}.expert_weights_norm", arch))
                            .map(|x| x != 0).unwrap_or(true);
                    v.moe_expert_weights_scale =
                        gguf.get_f32(&format!("{}.expert_weights_scale", arch)).unwrap_or(1.0);
                }
                v.n_ff_shexp = gguf.get_usize(&format!("{}.expert_shared_feed_forward_length", arch))
                    .unwrap_or(0) as u32;
                v.moe_has_shared_experts = v.n_ff_shexp > 0;
            }

            // ── 2026-07-07 llama.cpp audit note ──
            // The MoE fallthrough family is already handled by the catch-all
            // arm above (line ~1244: arctic / bailingmoe / cohere2moe / dbrx /
            // dots1 / ernie4-5-moe / exaone-moe / glm4-moe / granite-moe /
            // grok / grovemoe / hunyuan-moe / phimoe / openai-moe / ...) which
            // sets `moe_normalize_weights = true`. That was already correct
            // for the ones that use softmax gating.
            //
            // What was MISSING and is now added elsewhere in this file:
            //  1. `f_attention_scale` hoisted OUT of the qwen35moe arm to run
            //     universally — fixes silent-wrong-output on llama4, granite,
            //     gemma family (see `attention_scale_or_default` below).
            //  2. Sigmoid-gate MoE arches (glm4-moe, cohere2moe, afmoe, +
            //     variable-gate: dots1, bailingmoe2, minimax-m2, grovemoe,
            //     exaone-moe, smallthinker) now REJECT cleanly in the
            //     `unsupported` match instead of silently softmax-ing.
            //  3. Grok's quad-scale (attn_out_scale + attn_softcap +
            //     router_softcap + logit_scale) rejected cleanly.
            //  4. gpt-oss / openai-moe (SWIGLU-OAI + SWA) rejected cleanly.
            //  5. dbrx (LayerNorm not RMSNorm) rejected cleanly.

            // granite/granite-moe: longrope + `f_attention_scale` per audit.
            // `f_attention_scale` is now loaded universally by the hoisted
            // metadata pass; here we flip the longrope kernel gate so the
            // longrope PTX module gets NVRTC-compiled at load.
            "granite" | "granite-moe" => {
                if n_expert > 0 { v.moe_normalize_weights = true; }
                v.rope_long_factors = true;
            }

            // ── Anything else falls to defaults. unsupported match above
            // already rejected the arches we KNOW don't work; this is the
            // safety net for arches added to llama.cpp after our audit.
            // Default ArchVariant is a Llama-clone, so unknown arches get
            // a best-effort try (may produce wrong output — user warned by
            // the [arch] log line).
            _ => {}
        }
        // ── Universal per-arch metadata load (runs for EVERY arch, not just the
        // ones with a match arm) ──
        //
        // llama.cpp scan (2026-07-07) found `f_attention_scale` referenced by 23
        // model files: llama, llama4, granite, granite-hybrid, granite-moe,
        // gemma2/3/3n/4/4-assistant, gemma-embedding, arcee, apertus, deepseek,
        // deci, falcon-h1, mistral3, nemotron-h, qwen35, qwen35moe, qwen3next,
        // seed-oss, smollm3. Previously we ONLY read `<arch>.attention.scale`
        // inside the qwen35moe branch, so llama4 / granite / gemma silently used
        // the `1/sqrt(head_dim)` fallback even when the GGUF supplied a custom
        // scale — direct silent-wrong-output cause on those arches. This hoisted
        // read makes the field observable for every arch; the attention kernel
        // sites use `attention_scale_or_default(head_dim)` which falls back to
        // `1/sqrt(head_dim)` when the field is 0.0 (unset).
        if v.f_attention_scale == 0.0 {
            v.f_attention_scale =
                gguf.get_f32(&format!("{}.attention.scale", arch)).unwrap_or(0.0);
        }
        // Universal SWA-pattern read. Any arch that ships a sliding window
        // (gemma2/3: pattern 6; cohere2: 4; openai-moe: 2; mistral-family
        // every-layer) gets windowed decode attention via `swa_per_layer`,
        // as long as the window itself is present.
        if v.sliding_window > 0 {
            if let Some(pat) = gguf.get_usize(&format!("{}.attention.sliding_window_pattern", arch)) {
                v.swa_pattern = pat as u32;
            }
            // gemma3 dual RoPE: local (SWA) layers use a smaller base.
            // llama.cpp gemma3.cpp:11 — LLM_KV_ROPE_FREQ_BASE_SWA.
            v.rope_freq_base_swa =
                gguf.get_f32(&format!("{}.rope.freq_base_swa", arch)).unwrap_or(1e4);
        }
        // Expert gating function — read universally.
        // llama.cpp `LLM_KV_EXPERT_GATING_FUNC` = 0 (softmax) or 1 (sigmoid).
        // The `moe_gate_sigmoid` flag may already be set true by an arch match
        // arm (glm4-moe / cohere2moe / afmoe default to sigmoid per audit).
        // When GGUF explicitly sets the field, honor it (metadata beats arch
        // default — matches llama.cpp read order).
        if let Some(gating) = gguf.get_usize(&format!("{}.expert_gating_func", arch)) {
            // GGUF value: 0=NONE, 1=SOFTMAX, 2=SIGMOID (per llama.cpp enum).
            v.moe_gate_sigmoid = gating == 2;
        }
        v
    }

    /// Effective attention softmax scale for the loaded model.
    /// Uses `<arch>.attention.scale` from GGUF metadata when set (non-zero) —
    /// llama.cpp `hparams.f_attention_scale` per the 2026-07-07 audit. Falls
    /// back to the standard `1/sqrt(head_dim)` when the GGUF doesn't override.
    #[inline]
    pub fn attention_scale_or_default(&self, head_dim: usize) -> f32 {
        if self.f_attention_scale > 0.0 {
            self.f_attention_scale
        } else {
            1.0f32 / (head_dim as f32).sqrt()
        }
    }

    /// qwen35moe / qwen3next tensor inventory validator. Walks the GGUF and
    /// reports per-layer linear-vs-standard classification and any missing /
    /// shape-mismatched tensors. Used by the [arch-probe] block to verify the
    /// inx hparam reading matches the actual on-disk tensor layout, before the
    /// GPU-load path lands.
    ///
    /// Returns a multi-line String report. Empty string = no anomalies.
    pub fn qwen35moe_inventory(&self, gguf: &infernix_model::GgufReader) -> String {
        let mut report = String::new();
        let n_layer_total = gguf.get_usize("qwen35moe.block_count")
            .or_else(|| gguf.get_usize("qwen3next.block_count"))
            .or_else(|| gguf.get_usize("qwen35.block_count"))
            .unwrap_or(0);
        let n_layer_trunk = n_layer_total.saturating_sub(self.n_layer_nextn as usize);

        // Derive expected shapes from hparams (verified against qwen35moe.cpp:60-94).
        let n_embd = gguf.get_usize("qwen35moe.embedding_length")
            .or_else(|| gguf.get_usize("qwen3next.embedding_length"))
            .or_else(|| gguf.get_usize("qwen35.embedding_length"))
            .unwrap_or(0);
        let head_k_dim = self.ssm_d_state as usize;
        let head_v_dim = self.ssm_d_state as usize;
        let n_k_heads  = self.ssm_n_group as usize;
        let n_v_heads  = self.ssm_dt_rank as usize;
        let key_dim    = head_k_dim * n_k_heads;
        let value_dim  = head_v_dim * n_v_heads;
        let conv_dim   = key_dim * 2 + value_dim;
        let n_ff_shexp = self.n_ff_shexp as usize;

        let mut n_linear = 0;
        let mut n_standard = 0;
        let mut anomalies: Vec<String> = Vec::new();

        // Per-category byte counters (sum of mmap'd payload sizes — confirms
        // the file's tensor table is self-consistent and each tensor's data
        // segment lies within the file).
        let mut bytes_attn_norms = 0usize;
        let mut bytes_attn_linear = 0usize;
        let mut bytes_attn_std = 0usize;
        let mut bytes_moe_routed = 0usize;
        let mut bytes_moe_shared = 0usize;
        let mut bytes_nextn = 0usize;
        let mut bytes_topembd = 0usize;

        let mut check = |name: &str, expect: &[usize], anomalies: &mut Vec<String>, bytes_bucket: &mut usize| {
            match gguf.tensors.get(name) {
                None => anomalies.push(format!("MISSING {name}")),
                Some(info) => {
                    // GGUF tensor.shape is stored in innermost-first order matching
                    // how it's printed by `inx inspect` — no reversal needed.
                    if !expect.is_empty() && info.shape != *expect {
                        anomalies.push(format!("{name} shape={:?} expected={expect:?}", info.shape));
                    }
                    // Dry-run the load path: call tensor_bytes to verify the
                    // mmap'd payload is reachable. We just count the size; the
                    // returned slice is dropped immediately.
                    match gguf.tensor_bytes(name) {
                        Ok(b) => *bytes_bucket += b.len(),
                        Err(e) => anomalies.push(format!("{name} unreadable: {e}")),
                    }
                }
            }
        };

        // Top-level tensors always present. For token_embd we only check the
        // first dim (n_embd) because vocab_size comes from the tokenizer not
        // from arch hparams.
        if let Some(info) = gguf.tensors.get("token_embd.weight") {
            if info.shape.first().copied() != Some(n_embd) {
                anomalies.push(format!(
                    "token_embd.weight shape[0]={:?} expected={n_embd}", info.shape.first()
                ));
            }
            match gguf.tensor_bytes("token_embd.weight") {
                Ok(b) => bytes_topembd = b.len(),
                Err(e) => anomalies.push(format!("token_embd.weight unreadable: {e}")),
            }
        } else {
            anomalies.push("MISSING token_embd.weight".to_string());
        }

        // Per-layer tensor checks
        for il in 0..n_layer_trunk {
            let is_recr = self.is_recr_per_layer.get(il).copied().unwrap_or(true);
            let p = format!("blk.{il}");
            check(&format!("{p}.attn_norm.weight"),      &[n_embd], &mut anomalies, &mut bytes_attn_norms);
            // LLM_TENSOR_ATTN_POST_NORM in llama-arch.cpp:383 maps to
            // "blk.%d.post_attention_norm" (NOT "attn_post_norm").
            check(&format!("{p}.post_attention_norm.weight"), &[n_embd], &mut anomalies, &mut bytes_attn_norms);

            if is_recr {
                n_linear += 1;
                // qwen35moe.cpp:86-94 — linear-attn (DeltaNet) tensors
                check(&format!("{p}.attn_qkv.weight"),    &[n_embd, key_dim * 2 + value_dim], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.attn_gate.weight"),   &[n_embd, value_dim], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_conv1d.weight"),  &[self.ssm_d_conv as usize, conv_dim], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_dt.bias"),        &[self.ssm_dt_rank as usize], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_a"),              &[self.ssm_dt_rank as usize], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_beta.weight"),    &[n_embd, n_v_heads], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_alpha.weight"),   &[n_embd, n_v_heads], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_norm.weight"),    &[head_v_dim], &mut anomalies, &mut bytes_attn_linear);
                check(&format!("{p}.ssm_out.weight"),     &[value_dim, n_embd], &mut anomalies, &mut bytes_attn_linear);
            } else {
                n_standard += 1;
                // qwen35moe.cpp:75-82 — standard-attn tensors
                // wq has 2× head output (Q + gate split)
                let n_head    = gguf.get_usize("qwen35moe.attention.head_count").unwrap_or(0);
                let n_head_kv = gguf.get_usize("qwen35moe.attention.head_count_kv").unwrap_or(0);
                let head_dim  = gguf.get_usize("qwen35moe.attention.key_length").unwrap_or(head_k_dim);
                check(&format!("{p}.attn_q.weight"),       &[n_embd, head_dim * n_head * 2], &mut anomalies, &mut bytes_attn_std);
                check(&format!("{p}.attn_k.weight"),       &[n_embd, head_dim * n_head_kv], &mut anomalies, &mut bytes_attn_std);
                check(&format!("{p}.attn_v.weight"),       &[n_embd, head_dim * n_head_kv], &mut anomalies, &mut bytes_attn_std);
                check(&format!("{p}.attn_output.weight"),  &[head_dim * n_head, n_embd], &mut anomalies, &mut bytes_attn_std);
                check(&format!("{p}.attn_q_norm.weight"),  &[head_dim], &mut anomalies, &mut bytes_attn_std);
                check(&format!("{p}.attn_k_norm.weight"),  &[head_dim], &mut anomalies, &mut bytes_attn_std);
            }

            // MoE routed experts (both linear-attn and standard-attn layers have these)
            // qwen35moe.cpp:98-100
            check(&format!("{p}.ffn_gate_inp.weight"),  &[], &mut anomalies, &mut bytes_moe_routed);
            check(&format!("{p}.ffn_down_exps.weight"), &[], &mut anomalies, &mut bytes_moe_routed);
            check(&format!("{p}.ffn_gate_exps.weight"), &[], &mut anomalies, &mut bytes_moe_routed);
            check(&format!("{p}.ffn_up_exps.weight"),   &[], &mut anomalies, &mut bytes_moe_routed);

            // Shared experts (qwen35moe.cpp:103-106). When n_ff_shexp > 0.
            if n_ff_shexp > 0 {
                check(&format!("{p}.ffn_gate_inp_shexp.weight"), &[n_embd], &mut anomalies, &mut bytes_moe_shared);
                check(&format!("{p}.ffn_gate_shexp.weight"),     &[n_embd, n_ff_shexp], &mut anomalies, &mut bytes_moe_shared);
                check(&format!("{p}.ffn_up_shexp.weight"),       &[n_embd, n_ff_shexp], &mut anomalies, &mut bytes_moe_shared);
                check(&format!("{p}.ffn_down_shexp.weight"),     &[n_ff_shexp, n_embd], &mut anomalies, &mut bytes_moe_shared);
            }
        }

        // MTP / NextN blocks
        let mut n_nextn = 0;
        for il in n_layer_trunk..n_layer_total {
            n_nextn += 1;
            let p = format!("blk.{il}");
            check(&format!("{p}.nextn.eh_proj.weight"),       &[2 * n_embd, n_embd], &mut anomalies, &mut bytes_nextn);
            check(&format!("{p}.nextn.enorm.weight"),         &[n_embd], &mut anomalies, &mut bytes_nextn);
            check(&format!("{p}.nextn.hnorm.weight"),         &[n_embd], &mut anomalies, &mut bytes_nextn);
            // shared_head_head, shared_head_norm, embed_tokens are TENSOR_NOT_REQUIRED
            // (qwen35moe.cpp:139-141); only check if present.
        }

        // Byte totals — confirms the on-disk size matches expectations and
        // gives the user a clear picture of what would land in VRAM.
        let total_bytes = bytes_topembd + bytes_attn_norms + bytes_attn_linear
            + bytes_attn_std + bytes_moe_routed + bytes_moe_shared + bytes_nextn;
        let mb = |b: usize| (b as f64) / (1024.0 * 1024.0);
        report.push_str(&format!(
            "n_layer_trunk={n_layer_trunk} linear={n_linear} standard={n_standard} mtp={n_nextn} \
             n_embd={n_embd} key_dim={key_dim} value_dim={value_dim} conv_dim={conv_dim}\n\
             [arch-probe-bytes] total={:.1} MB \
             (topembd={:.1} attn_norms={:.1} attn_linear={:.1} attn_std={:.1} \
              moe_routed={:.1} moe_shared={:.1} mtp={:.1})",
            mb(total_bytes), mb(bytes_topembd), mb(bytes_attn_norms),
            mb(bytes_attn_linear), mb(bytes_attn_std),
            mb(bytes_moe_routed), mb(bytes_moe_shared), mb(bytes_nextn),
        ));
        if !anomalies.is_empty() {
            report.push_str(&format!("\n[arch-probe] {} tensor anomalies:", anomalies.len()));
            for a in anomalies.iter().take(20) {
                report.push_str(&format!("\n  - {a}"));
            }
            if anomalies.len() > 20 {
                report.push_str(&format!("\n  ... +{} more", anomalies.len() - 20));
            }
        }
        report
    }

    /// qwen35moe GPU upload probe — actually allocates each tensor onto the
    /// GPU and drops it immediately. Validates the FULL upload path
    /// (mmap → CudaSlice<u8> → drop) without holding the model in VRAM.
    /// Scans one linear-attn layer (blk.0) + one standard-attn layer (blk.3)
    /// since the per-layer pattern is identical across all 40 layers.
    ///
    /// Called by [arch-probe-upload] when INFERNIX_QWEN35MOE_UPLOAD_PROBE=1.
    /// Returns (uploaded_bytes, peak_single_tensor_bytes, any error).
    #[cfg(feature = "cuda")]
    pub fn qwen35moe_upload_probe(
        &self,
        gguf: &infernix_model::GgufReader,
        ctx: &infernix_tensor::cuda::CudaContextWrapper,
    ) -> std::result::Result<(usize, usize), String> {
        let mut uploaded = 0usize;
        let mut peak = 0usize;
        let mut do_tensor = |name: &str| -> std::result::Result<(), String> {
            let bytes = gguf.tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
            // Allocate + upload + drop. This exercises the same path
            // load_quant uses (alloc + memcpy_htod) without leaving the
            // buffer around. Cuda OOM here = real load would OOM.
            let n = bytes.len();
            let _slice: cudarc::driver::safe::CudaSlice<u8> =
                ctx.stream.clone_htod(bytes)
                    .map_err(|e| format!("{name} clone_htod ({n} B): {e}"))?;
            // Force the stream to actually complete the upload so OOM surfaces NOW.
            ctx.sync().map_err(|e| format!("{name} stream sync: {e}"))?;
            drop(_slice);
            uploaded += n;
            peak = peak.max(n);
            Ok(())
        };

        // Probe one linear-attn layer (blk.0) — all 9 SSM tensors.
        // Per qwen35moe.cpp:86-94, every linear-attn layer has the same shape.
        for name in &[
            "blk.0.attn_norm.weight", "blk.0.post_attention_norm.weight",
            "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
            "blk.0.ssm_conv1d.weight", "blk.0.ssm_dt.bias",
            "blk.0.ssm_a", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
            "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight",
            // MoE routed (largest tensors — peak VRAM stressor)
            "blk.0.ffn_gate_inp.weight", "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
            // MoE shared expert
            "blk.0.ffn_gate_inp_shexp.weight",
            "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
            "blk.0.ffn_down_shexp.weight",
        ] {
            do_tensor(name)?;
        }

        // Probe one standard-attn layer. With full_attn_interval=4 the first
        // standard layer is blk.3 (so we use that). If layer 3 isn't standard
        // (different full_attn_interval), fall back to whatever is_recr says.
        let std_layer = self.is_recr_per_layer.iter()
            .position(|&recr| !recr)
            .unwrap_or(3);
        let p = format!("blk.{std_layer}");
        for name in &[
            format!("{p}.attn_norm.weight"), format!("{p}.post_attention_norm.weight"),
            format!("{p}.attn_q.weight"), format!("{p}.attn_k.weight"),
            format!("{p}.attn_v.weight"), format!("{p}.attn_output.weight"),
            format!("{p}.attn_q_norm.weight"), format!("{p}.attn_k_norm.weight"),
            format!("{p}.ffn_gate_inp.weight"), format!("{p}.ffn_down_exps.weight"),
            format!("{p}.ffn_gate_exps.weight"), format!("{p}.ffn_up_exps.weight"),
            format!("{p}.ffn_gate_inp_shexp.weight"),
            format!("{p}.ffn_gate_shexp.weight"), format!("{p}.ffn_up_shexp.weight"),
            format!("{p}.ffn_down_shexp.weight"),
        ] {
            do_tensor(name)?;
        }

        Ok((uploaded, peak))
    }

    /// **Qwen 3.5 partial-load probe — typed-struct variant.**
    ///
    /// Same as `qwen35moe_partial_load_probe` but returns the loaded weights
    /// in a typed `Qwen35MoeData` struct. This is the data layout that the
    /// eventual forward orchestration (Sessions F + permanent storage) will
    /// consume. Run via `INFERNIX_QWEN35MOE_TYPED_LOAD=1`.
    ///
    /// Layer-type discriminated via `Qwen35MoeLayer::Linear` / `Standard`,
    /// matching the `hparams.is_recr_per_layer[il]` mask.
    #[cfg(feature = "cuda")]
    pub fn qwen35moe_typed_load_probe(
        &self,
        gguf: &infernix_model::GgufReader,
        ctx: &infernix_tensor::cuda::CudaContextWrapper,
    ) -> std::result::Result<Qwen35MoeData, String> {
        // Helper closures reuse the gguf/ctx via captures; no aliasing issues
        // because they don't share mutable state (each returns owned slices).
        let load_q = |name: &str| -> std::result::Result<QWeight, String> {
            let (buf, rows, cols, blocks, fmt) =
                LlamaGpuModel::load_quant(gguf, ctx, name).map_err(|e| format!("{name}: {e}"))?;
            Ok(QWeight { buf, rows, cols, blocks, fmt })
        };
        let load_f = |name: &str| -> std::result::Result<cudarc::driver::safe::CudaSlice<f32>, String> {
            let b = gguf.tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
            let floats: Vec<f32> = b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            ctx.stream.clone_htod(&floats).map_err(|e| format!("{name} memcpy: {e}"))
        };

        // Top-level tensors. output_head is TENSOR_NOT_REQUIRED — falls back to
        // tied embedding (token_embd reused as output) when absent.
        let tok_host = gguf.tensor_bytes("token_embd.weight")
            .map_err(|e| format!("token_embd.weight: {e}"))?.to_vec();
        let tok_fmt  = detect_ffn_format(gguf, "token_embd.weight");
        let dims_probe = Qwen35Dims::from_gguf(gguf);
        let tok_row_bytes = if tok_host.is_empty() || dims_probe.vocab == 0 {
            0
        } else { tok_host.len() / dims_probe.vocab };
        let output_norm = load_f("output_norm.weight")?;
        let output_head: Option<QWeight> =
            if gguf.tensors.contains_key("output.weight") {
                Some(load_q("output.weight")?)
            } else { None };

        // Key namespace comes from the GGUF's own arch string — this family
        // ships as both `qwen35` (dense 9B) and `qwen35moe` (35B), and a
        // hardcoded prefix silently yields 0 layers on the other one.
        let n_layer_total = gguf.get_usize(&format!("{}.block_count", gguf.architecture()))
            .unwrap_or(0);
        let n_layer_trunk = n_layer_total.saturating_sub(self.n_layer_nextn as usize);
        let dense_ffn = Qwen35Dims::from_gguf(gguf).is_dense_ffn();

        let mut layers: Vec<Qwen35MoeLayer> = Vec::with_capacity(n_layer_trunk);
        for il in 0..n_layer_trunk {
            let is_recr = self.is_recr_per_layer.get(il).copied().unwrap_or(true);
            let p = format!("blk.{il}");

            // Norms — shared by both layer variants.
            let attn_norm           = load_f(&format!("{p}.attn_norm.weight"))?;
            let post_attention_norm = load_f(&format!("{p}.post_attention_norm.weight"))?;

            // FFN. Dense members carry gate/up/down; MoE members carry the
            // router + shared expert here and the routed-expert WEIGHTS are
            // skipped by this probe (they need --n-cpu-moe offload).
            let ffn = if dense_ffn {
                Qwen35Ffn::Dense {
                    gate: load_q(&format!("{p}.ffn_gate.weight"))?,
                    up:   load_q(&format!("{p}.ffn_up.weight"))?,
                    down: load_q(&format!("{p}.ffn_down.weight"))?,
                }
            } else {
                Qwen35Ffn::Moe {
                    ffn_gate_inp:       load_f(&format!("{p}.ffn_gate_inp.weight"))?,
                    ffn_gate_inp_shexp: load_f(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
                    ffn_gate_shexp:     load_q(&format!("{p}.ffn_gate_shexp.weight"))?,
                    ffn_up_shexp:       load_q(&format!("{p}.ffn_up_shexp.weight"))?,
                    ffn_down_shexp:     load_q(&format!("{p}.ffn_down_shexp.weight"))?,
                }
            };

            let variant = if is_recr {
                Qwen35MoeAttnVariant::LinearGdn {
                    wqkv:        load_q(&format!("{p}.attn_qkv.weight"))?,
                    wqkv_gate:   load_q(&format!("{p}.attn_gate.weight"))?,
                    ssm_conv1d:  load_f(&format!("{p}.ssm_conv1d.weight"))?,
                    ssm_dt_bias: load_f(&format!("{p}.ssm_dt.bias"))?,
                    ssm_a:       load_f(&format!("{p}.ssm_a"))?,
                    ssm_beta:    load_q(&format!("{p}.ssm_beta.weight"))?,
                    ssm_alpha:   load_q(&format!("{p}.ssm_alpha.weight"))?,
                    ssm_norm:    load_f(&format!("{p}.ssm_norm.weight"))?,
                    ssm_out:     load_q(&format!("{p}.ssm_out.weight"))?,
                }
            } else {
                Qwen35MoeAttnVariant::Standard {
                    wq:          load_q(&format!("{p}.attn_q.weight"))?,
                    wk:          load_q(&format!("{p}.attn_k.weight"))?,
                    wv:          load_q(&format!("{p}.attn_v.weight"))?,
                    wo:          load_q(&format!("{p}.attn_output.weight"))?,
                    attn_q_norm: load_f(&format!("{p}.attn_q_norm.weight"))?,
                    attn_k_norm: load_f(&format!("{p}.attn_k_norm.weight"))?,
                }
            };

            layers.push(Qwen35MoeLayer { attn_norm, post_attention_norm, variant, ffn });
        }

        ctx.sync().map_err(|e| format!("final sync: {e}"))?;
        Ok(Qwen35MoeData {
            tok_host,
            tok_fmt,
            tok_row_bytes,
            output_norm,
            output_head,
            layers,
            routed: Vec::new(),  // probe skips routed experts (CPU-MoE offload)
            dims: dims_probe,
            n_layer_trunk,
            n_layer_nextn: self.n_layer_nextn as usize,
            scratch: None,       // probe never runs forward
            super_buf: None,
        })
    }

    /// **Qwen 3.5 partial-load probe** — actually allocates GPU buffers for
    /// every qwen35moe weight EXCEPT the routed MoE experts (which need
    /// `--n-cpu-moe` to offload to CPU; not wired yet). Validates that the
    /// full non-routed-MoE storage path works on the user's hardware.
    ///
    /// On Qwopus 3.6 35B-A3B this should successfully allocate ~1 GB:
    ///   topembd=272 + norms=0.6 + attn_linear=604 + attn_std=148
    ///   + moe_shared=73 = ~1.1 GB
    /// (Routed MoE = 18.7 GB stays on disk for now.)
    ///
    /// Returns (bytes_uploaded, peak_block_bytes). Buffers are dropped when
    /// the returned vec goes out of scope, so this is a test only — for real
    /// loading, the buffers need to live in LayerWeights after the struct
    /// refactor lands. Triggered by `INFERNIX_QWEN35MOE_PARTIAL_LOAD=1`.
    #[cfg(feature = "cuda")]
    pub fn qwen35moe_partial_load_probe(
        &self,
        gguf: &infernix_model::GgufReader,
        ctx: &infernix_tensor::cuda::CudaContextWrapper,
    ) -> std::result::Result<(usize, usize, usize), String> {
        // Keep every allocated buffer alive in this Vec for the lifetime of
        // the function — verifies cumulative VRAM holds the lightweight tensor
        // set without OOM on consumer GPUs (4060 8 GB target).
        let mut held_quant: Vec<cudarc::driver::safe::CudaSlice<u8>> = Vec::new();
        let mut held_f32:   Vec<cudarc::driver::safe::CudaSlice<f32>> = Vec::new();
        let mut bytes = 0usize;
        let mut peak  = 0usize;

        // Collect all tensor names first (separated by quant vs f32 path),
        // then run the upload loop once. Avoids closure-aliasing borrows.
        let n_layer_total = gguf.get_usize("qwen35moe.block_count").unwrap_or(0);
        let n_layer_trunk = n_layer_total.saturating_sub(self.n_layer_nextn as usize);

        let mut quant_names: Vec<String> = Vec::new();
        let mut f32_names:   Vec<String> = Vec::new();

        // Top-level
        quant_names.push("token_embd.weight".to_string());
        f32_names.push("output_norm.weight".to_string());
        if gguf.tensors.contains_key("output.weight") {
            quant_names.push("output.weight".to_string());
        }

        // Per-layer trunk
        for il in 0..n_layer_trunk {
            let is_recr = self.is_recr_per_layer.get(il).copied().unwrap_or(true);
            let p = format!("blk.{il}");
            f32_names.push(format!("{p}.attn_norm.weight"));
            f32_names.push(format!("{p}.post_attention_norm.weight"));
            if is_recr {
                quant_names.push(format!("{p}.attn_qkv.weight"));
                quant_names.push(format!("{p}.attn_gate.weight"));
                f32_names.push(format!("{p}.ssm_conv1d.weight"));
                f32_names.push(format!("{p}.ssm_dt.bias"));
                f32_names.push(format!("{p}.ssm_a"));
                quant_names.push(format!("{p}.ssm_beta.weight"));
                quant_names.push(format!("{p}.ssm_alpha.weight"));
                f32_names.push(format!("{p}.ssm_norm.weight"));
                quant_names.push(format!("{p}.ssm_out.weight"));
            } else {
                quant_names.push(format!("{p}.attn_q.weight"));
                quant_names.push(format!("{p}.attn_k.weight"));
                quant_names.push(format!("{p}.attn_v.weight"));
                quant_names.push(format!("{p}.attn_output.weight"));
                f32_names.push(format!("{p}.attn_q_norm.weight"));
                f32_names.push(format!("{p}.attn_k_norm.weight"));
            }
            f32_names.push(format!("{p}.ffn_gate_inp.weight"));
            f32_names.push(format!("{p}.ffn_gate_inp_shexp.weight"));
            quant_names.push(format!("{p}.ffn_gate_shexp.weight"));
            quant_names.push(format!("{p}.ffn_up_shexp.weight"));
            quant_names.push(format!("{p}.ffn_down_shexp.weight"));
            // ROUTED MoE experts SKIPPED — 18.7 GB; needs --n-cpu-moe.
        }

        for name in &quant_names {
            let b = gguf.tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
            let n = b.len();
            let slice = ctx.stream.clone_htod(b)
                .map_err(|e| format!("{name} memcpy ({n} B): {e}"))?;
            held_quant.push(slice);
            bytes += n; peak = peak.max(n);
        }
        for name in &f32_names {
            let b = gguf.tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
            let n = b.len();
            let floats: Vec<f32> = b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let slice = ctx.stream.clone_htod(&floats)
                .map_err(|e| format!("{name} memcpy ({n} B): {e}"))?;
            held_f32.push(slice);
            bytes += n; peak = peak.max(n);
        }

        let total_held = held_quant.len() + held_f32.len();
        ctx.sync().map_err(|e| format!("final sync: {e}"))?;
        Ok((bytes, peak, total_held))
    }

    /// **Kernel correctness validation** for the Session B–E kernels.
    /// Runs known inputs through each kernel and asserts the math matches
    /// hand-computed expected output. Catches off-by-one indexing errors,
    /// wrong scale factors, and stride mismatches BEFORE we wire them into
    /// a real forward pass.
    ///
    /// Triggered by `INFERNIX_QWEN35_VALIDATE_KERNELS=1`. The kernels must
    /// already be loaded (force them via `INFERNIX_PROBE_QWEN35_GDN_CONV=1`).
    #[cfg(feature = "cuda")]
    pub fn validate_qwen35_kernels(
        ctx: &infernix_tensor::cuda::CudaContextWrapper,
    ) -> std::result::Result<Vec<String>, String> {
        use cudarc::driver::safe::{LaunchConfig, PushKernelArg};

        let mut results = Vec::new();

        // ───────────────────────────────────────────────────────────────
        // Test 1: l2_norm_per_head_f32
        // Input: x[0..d] = 3 for d in [0..4) (4-dim head), n_heads=1
        // Expected: x / sqrt(4*3² + eps) = 3 / sqrt(36) = 0.5
        // ───────────────────────────────────────────────────────────────
        {
            let head_dim = 4usize;
            let n_heads = 1usize;
            let eps = 1e-6f32;
            let host_in: Vec<f32> = vec![3.0; head_dim * n_heads];
            let mut x = ctx.stream.clone_htod(&host_in)
                .map_err(|e| format!("l2 alloc: {e}"))?;
            let module = ctx.get_module("l2_norm_per_head")
                .ok_or_else(|| "l2_norm_per_head not loaded — set INFERNIX_PROBE_QWEN35_GDN_CONV=1".to_string())?;
            let func = module.load_function("l2_norm_per_head_f32")
                .map_err(|e| format!("l2 fn: {e}"))?;
            let cfg = LaunchConfig {
                grid_dim: (n_heads as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut x)
                    .arg(&(head_dim as i32)).arg(&(n_heads as i32))
                    .arg(&eps)
                    .launch(cfg)
            }.map_err(|e| format!("l2 launch: {e}"))?;
            ctx.sync().map_err(|e| format!("l2 sync: {e}"))?;
            let out = ctx.device_to_host(&x).map_err(|e| format!("l2 dtoh: {e}"))?;
            // Expected: 3 / sqrt(36) = 0.5 for every element
            let expected = 0.5f32;
            let max_err = out.iter().map(|&v| (v - expected).abs()).fold(0.0f32, f32::max);
            if max_err < 1e-4 {
                results.push(format!("l2_norm_per_head: PASS (max_err={max_err:.2e})"));
            } else {
                results.push(format!(
                    "l2_norm_per_head: FAIL — out={out:?} expected=0.5  max_err={max_err:.2e}"
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 2: fused_sigmoid_mul_f32
        // Input: up=[2, 4], gate=[0, 0]
        // sigmoid(0) = 0.5
        // Expected: [2*0.5, 4*0.5] = [1.0, 2.0]
        // ───────────────────────────────────────────────────────────────
        {
            let n = 2usize;
            let host_up: Vec<f32>   = vec![2.0, 4.0];
            let host_gate: Vec<f32> = vec![0.0, 0.0];
            let up   = ctx.stream.clone_htod(&host_up).map_err(|e| format!("sig alloc up: {e}"))?;
            let gate = ctx.stream.clone_htod(&host_gate).map_err(|e| format!("sig alloc gate: {e}"))?;
            let mut out = ctx.alloc_f32(n).map_err(|e| format!("sig alloc out: {e}"))?;
            let module = ctx.get_module("fused_sigmoid_mul")
                .ok_or_else(|| "fused_sigmoid_mul not loaded".to_string())?;
            let func = module.load_function("fused_sigmoid_mul_f32")
                .map_err(|e| format!("sig fn: {e}"))?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut out).arg(&up).arg(&gate).arg(&(n as i32))
                    .launch(cfg)
            }.map_err(|e| format!("sig launch: {e}"))?;
            ctx.sync().map_err(|e| format!("sig sync: {e}"))?;
            let host_out = ctx.device_to_host(&out).map_err(|e| format!("sig dtoh: {e}"))?;
            let expected = [1.0f32, 2.0f32];
            let max_err = host_out.iter().zip(expected.iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if max_err < 1e-5 {
                results.push(format!("fused_sigmoid_mul: PASS (max_err={max_err:.2e})"));
            } else {
                results.push(format!(
                    "fused_sigmoid_mul: FAIL — out={host_out:?} expected={expected:?}  max_err={max_err:.2e}"
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 3: gdn_step_gda_qwen35_f32 — the BIG one
        //
        // Use minimum non-trivial sizes: S_v=4, H_v=2, H_k=1 (group=2).
        // Input:
        //   state = 0 (initial)
        //   q = 1 for all elements: [S_v=4, H_k=1]
        //   k = 1 for all elements: [S_v=4, H_k=1]
        //   v = 2 for all elements: [S_v=4, H_v=2]
        //   g = 0 → exp(0) = 1 → no decay
        //   beta = 0.5
        //   scale = 1/sqrt(4) = 0.5
        //
        // Hand math (each h, s2 pair):
        //   g_exp = 1
        //   Pass 1: state stays 0 (decay×0); sk = sum_s1(0 * 1) = 0
        //   d = (v[s2,h] - sk) * beta = (2 - 0) * 0.5 = 1
        //   Pass 2: state[s1,s2,h] = 0 + 1*1 = 1
        //           o = sum_s1(1 * (1*0.5)) = 4 * 0.5 = 2.0
        //
        // Expected: out[*] = 2.0 for every element, state[*] = 1.0
        // ───────────────────────────────────────────────────────────────
        {
            let s_v = 4usize; let h_v = 2usize; let h_k = 1usize;
            let state_n = s_v * s_v * h_v;
            let host_state: Vec<f32> = vec![0.0; state_n];
            let host_q: Vec<f32>     = vec![1.0; s_v * h_k];
            let host_k: Vec<f32>     = vec![1.0; s_v * h_k];
            let host_v: Vec<f32>     = vec![2.0; s_v * h_v];
            let host_g: Vec<f32>     = vec![0.0; h_v];
            let host_beta: Vec<f32>  = vec![0.5; h_v];

            let mut state = ctx.stream.clone_htod(&host_state).map_err(|e| format!("step state: {e}"))?;
            let q = ctx.stream.clone_htod(&host_q).map_err(|e| format!("step q: {e}"))?;
            let k = ctx.stream.clone_htod(&host_k).map_err(|e| format!("step k: {e}"))?;
            let v = ctx.stream.clone_htod(&host_v).map_err(|e| format!("step v: {e}"))?;
            let g = ctx.stream.clone_htod(&host_g).map_err(|e| format!("step g: {e}"))?;
            let beta = ctx.stream.clone_htod(&host_beta).map_err(|e| format!("step beta: {e}"))?;
            let mut out = ctx.alloc_f32(s_v * h_v).map_err(|e| format!("step out: {e}"))?;

            let module = ctx.get_module("gdn_step_qwen35")
                .ok_or_else(|| "gdn_step_qwen35 not loaded".to_string())?;
            let func = module.load_function("gdn_step_gda_qwen35_f32")
                .map_err(|e| format!("step fn: {e}"))?;
            let total = (s_v * h_v) as u32;
            let cfg = LaunchConfig {
                grid_dim: ((total + 255) / 256, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let scale: f32 = 1.0 / (s_v as f32).sqrt();
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut state).arg(&mut out)
                    .arg(&q).arg(&k).arg(&v).arg(&g).arg(&beta)
                    .arg(&scale)
                    .arg(&(s_v as i32)).arg(&(h_v as i32)).arg(&(h_k as i32))
                    .launch(cfg)
            }.map_err(|e| format!("step launch: {e}"))?;
            ctx.sync().map_err(|e| format!("step sync: {e}"))?;

            let host_out = ctx.device_to_host(&out).map_err(|e| format!("step out dtoh: {e}"))?;
            let host_state_after = ctx.device_to_host(&state).map_err(|e| format!("step state dtoh: {e}"))?;

            let exp_out = 2.0f32;   // S_v * 1 * scale = 4 * 0.5 = 2.0
            let exp_state = 1.0f32;
            let out_err = host_out.iter().map(|&v| (v - exp_out).abs()).fold(0.0f32, f32::max);
            let st_err  = host_state_after.iter().map(|&v| (v - exp_state).abs()).fold(0.0f32, f32::max);
            if out_err < 1e-4 && st_err < 1e-4 {
                results.push(format!(
                    "gdn_step_gda_qwen35: PASS (out_err={out_err:.2e}, state_err={st_err:.2e})"
                ));
            } else {
                results.push(format!(
                    "gdn_step_gda_qwen35: FAIL — out={host_out:?} expected={exp_out} \
                     state[0..8]={:?} expected={exp_state}  out_err={out_err:.2e} state_err={st_err:.2e}",
                    &host_state_after[..host_state_after.len().min(8)]
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 4: sigmoid_inplace_f32
        // Input: x = [0, 1, -1, 100]
        // Expected: [0.5, 0.7311, 0.2689, ≈1.0]
        // ───────────────────────────────────────────────────────────────
        {
            let host_in: Vec<f32> = vec![0.0, 1.0, -1.0, 100.0];
            let mut x = ctx.stream.clone_htod(&host_in)
                .map_err(|e| format!("sig alloc: {e}"))?;
            let module = ctx.get_module("qwen35_elementwise")
                .ok_or_else(|| "qwen35_elementwise not loaded".to_string())?;
            let func = module.load_function("sigmoid_inplace_f32")
                .map_err(|e| format!("sig_inp fn: {e}"))?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            let n = host_in.len() as i32;
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut x).arg(&n).launch(cfg)
            }.map_err(|e| format!("sig_inp launch: {e}"))?;
            ctx.sync().map_err(|e| format!("sig_inp sync: {e}"))?;
            let out = ctx.device_to_host(&x).map_err(|e| format!("sig_inp dtoh: {e}"))?;
            let expected = [0.5f32, 1.0/(1.0+(-1.0f32).exp()), 1.0/(1.0+(1.0f32).exp()), 1.0];
            let max_err = out.iter().zip(expected.iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if max_err < 1e-5 {
                results.push(format!("sigmoid_inplace: PASS (max_err={max_err:.2e})"));
            } else {
                results.push(format!(
                    "sigmoid_inplace: FAIL — out={out:?} expected={expected:?}  max_err={max_err:.2e}"
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 5: softplus_inplace_f32
        // Input: x = [0, 1, -1, 100]
        // softplus(0) = log(2) = 0.6931
        // softplus(1) = log(1 + e) = 1.3133
        // softplus(-1) = log(1 + 1/e) = 0.3133
        // softplus(100) → 100 (large-x shortcut)
        // ───────────────────────────────────────────────────────────────
        {
            let host_in: Vec<f32> = vec![0.0, 1.0, -1.0, 100.0];
            let mut x = ctx.stream.clone_htod(&host_in)
                .map_err(|e| format!("sp alloc: {e}"))?;
            let module = ctx.get_module("qwen35_elementwise")
                .ok_or_else(|| "qwen35_elementwise not loaded".to_string())?;
            let func = module.load_function("softplus_inplace_f32")
                .map_err(|e| format!("sp_inp fn: {e}"))?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            let n = host_in.len() as i32;
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut x).arg(&n).launch(cfg)
            }.map_err(|e| format!("sp_inp launch: {e}"))?;
            ctx.sync().map_err(|e| format!("sp_inp sync: {e}"))?;
            let out = ctx.device_to_host(&x).map_err(|e| format!("sp_inp dtoh: {e}"))?;
            let expected = [
                (1.0f32 + 0.0f32.exp()).ln(),  // log(2)
                (1.0f32 + 1.0f32.exp()).ln(),  // log(1+e)
                (1.0f32 + (-1.0f32).exp()).ln(),  // log(1+1/e)
                100.0f32,                       // large-x shortcut
            ];
            let max_err = out.iter().zip(expected.iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if max_err < 1e-5 {
                results.push(format!("softplus_inplace: PASS (max_err={max_err:.2e})"));
            } else {
                results.push(format!(
                    "softplus_inplace: FAIL — out={out:?} expected={expected:?}  max_err={max_err:.2e}"
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 6: add_bias_softplus_inplace_f32 (the FUSED variant)
        // Input: buf = [0, 1, -2], bias = [1, 0, 2]
        // After add: [1, 1, 0]; after softplus: [log(1+e), log(1+e), log(2)]
        // ───────────────────────────────────────────────────────────────
        {
            let host_buf: Vec<f32>  = vec![0.0, 1.0, -2.0];
            let host_bias: Vec<f32> = vec![1.0, 0.0, 2.0];
            let mut buf = ctx.stream.clone_htod(&host_buf)
                .map_err(|e| format!("absp alloc buf: {e}"))?;
            let bias = ctx.stream.clone_htod(&host_bias)
                .map_err(|e| format!("absp alloc bias: {e}"))?;
            let module = ctx.get_module("qwen35_elementwise")
                .ok_or_else(|| "qwen35_elementwise not loaded".to_string())?;
            let func = module.load_function("add_bias_softplus_inplace_f32")
                .map_err(|e| format!("absp fn: {e}"))?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            let n = host_buf.len() as i32;
            unsafe {
                ctx.stream.launch_builder(&func)
                    .arg(&mut buf).arg(&bias).arg(&n).launch(cfg)
            }.map_err(|e| format!("absp launch: {e}"))?;
            ctx.sync().map_err(|e| format!("absp sync: {e}"))?;
            let out = ctx.device_to_host(&buf).map_err(|e| format!("absp dtoh: {e}"))?;
            let logp1e: f32 = (1.0f32 + 1.0f32.exp()).ln();
            let log2:   f32 = 2.0f32.ln();
            let expected = [logp1e, logp1e, log2];
            let max_err = out.iter().zip(expected.iter())
                .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if max_err < 1e-5 {
                results.push(format!("add_bias_softplus_inplace: PASS (max_err={max_err:.2e})"));
            } else {
                results.push(format!(
                    "add_bias_softplus_inplace: FAIL — out={out:?} expected={expected:?}  max_err={max_err:.2e}"
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 7: ssm_conv_step_f32 + ssm_scan_step_f32 + mamba2_gate_f32 —
        // the Mamba2 decode chain (STABILITY.md falcon-h1 blocker).
        //
        // Reference math (ggml ssm_scan_f32_group semantics, mamba2 decode):
        //   dt' = softplus(dt_raw)   (passthrough > 20)
        //   dA  = exp(dt' * A[h])
        //   s[s] = s[s]*dA + B[s]*x_dt ;  y = Σ s[s]*C[s]
        //   y = silu(z) * (y + D[h]*x)
        //
        // Deterministic setup: n_head=2, head_dim=2, d_state=4, n_group=1.
        //   A[h] = -1 (h=0), -2 (h=1);  D = [1, 2]
        //   dt_bias = 0 → dt_raw = zx[dt_off + h] = 1 → dt' = softplus(1)
        //   state = 1 everywhere; B = 1; C = 1; x = 1
        //   → dA(h) = exp(-softplus(1)*A_h) ; s[s] = dA + 1*dt' ; y = 4*s
        //
        // Computes the host reference in f64 and compares element-wise.
        // ───────────────────────────────────────────────────────────────
        {
            let (n_head, head_dim, d_state, n_group) = (2usize, 2usize, 4usize, 1usize);
            let d_inner = n_head * head_dim;
            let conv_dim = d_inner + 2 * n_group * d_state;
            let d_conv = 3usize;
            let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;

            // The mamba module is arch-gated (hybrid-SSM models only). For the
            // kernel suite, compile it on demand so the test can run on any model.
            if !ctx.has_module("mamba") {
                ctx.load_ptx("mamba", infernix_tensor::cuda::MAMBA_KERNEL)
                    .map_err(|e| format!("mamba ptx: {e}"))?;
            }
            let module = ctx.get_module("mamba")
                .ok_or_else(|| "mamba not loaded — hybrid-SSM arch required".to_string())?;

            // in_proj output zx = [z | xBC | dt]; we inject conv inputs directly
            // so pick: z = 2.0, xBC = 1.0, dt_raw = 1.0
            let zx_h: Vec<f32> = {
                let mut v = vec![2.0f32; d_inner];                 // z
                v.extend(vec![1.0f32; conv_dim]);                  // xBC
                v.extend(vec![1.0f32; n_head]);                    // dt
                v
            };
            let zx = ctx.stream.clone_htod(&zx_h).map_err(|e| format!("mamba zx: {e}"))?;

            // conv: identity kernel taps (w[c][j] = j==0 ? 1 : 0 → xc = prev + x_new),
            // bias 0, state = [1] (single history slot for d_conv=3 → 2 slots; fill 1,1 →
            // xc = 1*1 + 1*0 + 1*x? — simplest: taps w = [0,0,1] → xc = x_new only).
            let conv_w_h: Vec<f32> = (0..conv_dim).flat_map(|_| vec![0.0f32, 0.0, 1.0]).collect();
            let conv_b_h = vec![0.0f32; conv_dim];
            let conv_w = ctx.stream.clone_htod(&conv_w_h).map_err(|e| format!("mamba w: {e}"))?;
            let conv_b = ctx.stream.clone_htod(&conv_b_h).map_err(|e| format!("mamba b: {e}"))?;
            let mut conv_state = ctx.stream.clone_htod(&vec![0f32; conv_dim * (d_conv - 1)])
                .map_err(|e| format!("mamba cs: {e}"))?;
            let mut xc = ctx.stream.clone_htod(&vec![0f32; conv_dim]).map_err(|e| format!("mamba xc: {e}"))?;

            let f_conv = module.load_function("ssm_conv_step_f32").map_err(|e| format!("conv fn: {e}"))?;
            let cfg1 = LaunchConfig { grid_dim: (((conv_dim as u32)+255)/256,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 };
            unsafe {
                ctx.stream.launch_builder(&f_conv)
                    .arg(&mut xc).arg(&mut conv_state)
                    .arg(&zx).arg(&(d_inner as i32))
                    .arg(&conv_w).arg(&conv_b)
                    .arg(&(conv_dim as i32)).arg(&(d_conv as i32))
                    .launch(cfg1)
            }.map_err(|e| format!("conv launch: {e}"))?;

            // scan inputs
            let a_h: Vec<f32> = vec![-1.0, -2.0];
            let dtb_h: Vec<f32> = vec![0.0, 0.0];
            let d_h: Vec<f32> = vec![1.0, 2.0];
            let a = ctx.stream.clone_htod(&a_h).map_err(|e| format!("mamba a: {e}"))?;
            let dtb = ctx.stream.clone_htod(&dtb_h).map_err(|e| format!("mamba dtb: {e}"))?;
            let d = ctx.stream.clone_htod(&d_h).map_err(|e| format!("mamba d: {e}"))?;
            let mut ssm_state = ctx.stream.clone_htod(&vec![1f32; d_inner * d_state])
                .map_err(|e| format!("mamba ss: {e}"))?;
            let mut y = ctx.stream.clone_htod(&vec![0f32; d_inner]).map_err(|e| format!("mamba y: {e}"))?;

            let dt_off = (d_inner + conv_dim) as i32;
            let b_off = d_inner as i32;
            let c_off = (d_inner + n_group * d_state) as i32;
            let f_scan = module.load_function("ssm_scan_step_f32").map_err(|e| format!("scan fn: {e}"))?;
            let rows = d_inner as u32;
            let grid = (rows + 3) / 4;
            let cfg2 = LaunchConfig { grid_dim: (grid,1,1), block_dim: (128,1,1), shared_mem_bytes: 0 };
            unsafe {
                ctx.stream.launch_builder(&f_scan)
                    .arg(&mut y).arg(&mut ssm_state)
                    .arg(&xc).arg(&zx).arg(&dt_off)
                    .arg(&dtb).arg(&a)
                    .arg(&b_off).arg(&c_off)
                    .arg(&(n_head as i32)).arg(&(head_dim as i32))
                    .arg(&(d_state as i32)).arg(&(n_group as i32))
                    .launch(cfg2)
            }.map_err(|e| format!("scan launch: {e}"))?;

            let f_gate = module.load_function("mamba2_gate_f32").map_err(|e| format!("gate fn: {e}"))?;
            let cfg3 = LaunchConfig { grid_dim: (((d_inner as u32)+255)/256,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 };
            unsafe {
                ctx.stream.launch_builder(&f_gate)
                    .arg(&mut y).arg(&xc).arg(&zx).arg(&d)
                    .arg(&(d_inner as i32)).arg(&(head_dim as i32))
                    .launch(cfg3)
            }.map_err(|e| format!("gate launch: {e}"))?;
            ctx.sync().map_err(|e| format!("mamba sync: {e}"))?;

            let y_out = ctx.device_to_host(&y).map_err(|e| format!("mamba dtoh: {e}"))?;
            let st_out = ctx.device_to_host(&ssm_state).map_err(|e| format!("mamba st dtoh: {e}"))?;

            // Host reference (f64). NOTE: ssm_conv_step_f32 applies bias + SiLU
            // internally (unlike the GDN conv kernel, where the caller does it),
            // so every conv output — x, B, AND C — is silu(1) here, not 1.0.
            let dt_sp: f64 = softplus_f64(1.0);
            let silu1 = 1.0f64 / (1.0 + (-1.0f64).exp());   // silu(1) = 0.7311
            let silu_z = 2.0f64 / (1.0 + (-2.0f64).exp());  // silu(z=2)
            let mut y_ref = vec![0f64; d_inner];
            let mut st_ref = vec![0f64; d_inner * d_state];
            for h in 0..n_head {
                let d_a = (dt_sp * a_h[h] as f64).exp();
                let x_dt = silu1 * dt_sp;
                for p in 0..head_dim {
                    let row = h * head_dim + p;
                    let mut sum = 0.0;
                    for s in 0..d_state {
                        let v = 1.0 * d_a + silu1 * x_dt;   // st*dA + B*x_dt
                        st_ref[row * d_state + s] = v;
                        sum += v * silu1;                   // Σ v*C
                    }
                    y_ref[row] = silu_z * (sum + (h as f64 + 1.0) * silu1); // silu(z)*(y + D*x)
                }
            }
            let y_err = y_out.iter().zip(y_ref.iter())
                .map(|(a, b)| (*a as f64 - *b).abs()).fold(0.0, f64::max);
            let st_err = st_out.iter().zip(st_ref.iter())
                .map(|(a, b)| (*a as f64 - *b).abs()).fold(0.0, f64::max);
            if y_err < 1e-4 && st_err < 1e-4 {
                results.push(format!(
                    "mamba2_decode_chain: PASS (y_err={y_err:.2e}, state_err={st_err:.2e})"
                ));
            } else {
                results.push(format!(
                    "mamba2_decode_chain: FAIL — y_err={y_err:.2e} state_err={st_err:.2e} y_out={y_out:?} y_ref={:?}",
                    y_ref.iter().map(|v| *v as f32).collect::<Vec<_>>()
                ));
            }
        }

        // ───────────────────────────────────────────────────────────────
        // Test 8: mamba1_scan_step_f32 + mamba1_gate_f32 — the Mamba1 decode
        // chain (mamba / mamba-base arches, 2026-09-20).
        //
        // Deterministic setup: d_inner=4, d_state=2, dt_rank=2, d_conv=4.
        //   dt_w[i][r] = 0.5;  dt_in = [1, 1] → dt_raw[i] = 1 + dt_bias[i]
        //   dt_bias = [0, 1, 0, 0] → dt' = [softplus(1), softplus(2), ...]
        //   A[i][s] = -(1 + i)  (per-channel decay);  D = [1, 2, 3, 4]
        //   state0[i][s] = 1; B = [1, 1]; C = [1, 1]; x = 1 (from xc)
        //   y = silu(z[i]) * (Σ_s s' * C + D[i] * x)
        // Host reference in f64.
        // ───────────────────────────────────────────────────────────────
        {
            let (h, s_n, r) = (4usize, 2usize, 2usize);
            let module = ctx.get_module("mamba")
                .ok_or_else(|| "mamba not loaded".to_string())?;

            // xdb = [dt_in | B | C] = [1, 1 | 1, 1 | 1, 1]
            let xdb = ctx.stream.clone_htod(&vec![1.0f32; r + 2 * s_n])
                .map_err(|e| format!("m1 xdb: {e}"))?;
            let dt_w_h: Vec<f32> = vec![0.5f32; h * r];
            let dtb_h: Vec<f32> = vec![0.0, 1.0, 0.0, 0.0];
            let a_h: Vec<f32> = (0..h).flat_map(|i| vec![-(1.0f32 + i as f32); s_n]).collect();
            let d_h: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
            let dt_w = ctx.stream.clone_htod(&dt_w_h).map_err(|e| format!("m1 dtw: {e}"))?;
            let dtb = ctx.stream.clone_htod(&dtb_h).map_err(|e| format!("m1 dtb: {e}"))?;
            let a = ctx.stream.clone_htod(&a_h).map_err(|e| format!("m1 a: {e}"))?;
            let d = ctx.stream.clone_htod(&d_h).map_err(|e| format!("m1 d: {e}"))?;
            let mut ssm_state = ctx.stream.clone_htod(&vec![1.0f32; h * s_n])
                .map_err(|e| format!("m1 ss: {e}"))?;
            let xc = ctx.stream.clone_htod(&vec![1.0f32; h]).map_err(|e| format!("m1 xc: {e}"))?;
            let mut y = ctx.stream.clone_htod(&vec![0.0f32; h]).map_err(|e| format!("m1 y: {e}"))?;

            let f_scan = module.load_function("mamba1_scan_step_f32")
                .map_err(|e| format!("m1 scan fn: {e}"))?;
            let grid = (h as u32 + 3) / 4;
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                ctx.stream.launch_builder(&f_scan)
                    .arg(&mut y).arg(&mut ssm_state)
                    .arg(&xc).arg(&xdb)
                    .arg(&dt_w).arg(&dtb).arg(&a)
                    .arg(&(h as i32)).arg(&(s_n as i32)).arg(&(r as i32))
                    .launch(cfg)
            }.map_err(|e| format!("m1 scan launch: {e}"))?;

            // gate: z = [0.5, 1.0, 2.0, 4.0] placed as zx second half
            let z_h: Vec<f32> = {
                let mut v = vec![0.0f32; h];   // x half (unused by gate)
                v.extend([0.5f32, 1.0, 2.0, 4.0]);
                v
            };
            let zx1 = ctx.stream.clone_htod(&z_h).map_err(|e| format!("m1 zx: {e}"))?;
            let f_gate = module.load_function("mamba1_gate_f32")
                .map_err(|e| format!("m1 gate fn: {e}"))?;
            let cfg3 = LaunchConfig { grid_dim: (((h as u32)+255)/256,1,1), block_dim: (256,1,1), shared_mem_bytes: 0 };
            unsafe {
                ctx.stream.launch_builder(&f_gate)
                    .arg(&mut y).arg(&xc).arg(&zx1).arg(&(h as i32))
                    .arg(&d).arg(&(h as i32))
                    .launch(cfg3)
            }.map_err(|e| format!("m1 gate launch: {e}"))?;
            ctx.sync().map_err(|e| format!("m1 sync: {e}"))?;

            // f64 host reference
            let mut y_ref = vec![0.0f64; h];
            let mut st_ref = vec![0.0f64; h * s_n];
            for i in 0..h {
                let dt_raw = 0.5f64 * (1.0 + 1.0) + dtb_h[i] as f64;
                let dt = if dt_raw <= 20.0 { (dt_raw.exp()).ln_1p() } else { dt_raw };
                let mut sum = 0.0f64;
                for s in 0..s_n {
                    let a = a_h[i * s_n + s] as f64;
                    let v = 1.0f64 * a.exp().powf(dt) /* exp(dt*A) */ + 1.0 * (1.0 * dt);
                    // exp(dt*A): A negative → use expf(dt*A) directly
                    let v2 = (dt * a).exp() + 1.0 * (1.0 * dt);
                    let _ = v;
                    st_ref[i * s_n + s] = v2;
                    sum += v2 * 1.0; // C = 1
                }
                let z = [0.5f64, 1.0, 2.0, 4.0][i];
                let silu = z / (1.0 + (-z).exp());
                y_ref[i] = silu * (sum + d_h[i] as f64 * 1.0);
            }
            let y_out = ctx.device_to_host(&y).map_err(|e| format!("m1 dtoh: {e}"))?;
            let st_out = ctx.device_to_host(&ssm_state).map_err(|e| format!("m1 st dtoh: {e}"))?;
            let y_err = y_out.iter().zip(&y_ref).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0f64, f64::max);
            let st_err = st_out.iter().zip(&st_ref).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0f64, f64::max);
            if y_err < 1e-5 && st_err < 1e-5 {
                results.push(format!(
                    "mamba1_decode_chain: PASS (y_err={y_err:.2e}, state_err={st_err:.2e})"
                ));
            } else {
                results.push(format!(
                    "mamba1_decode_chain: FAIL — y_err={y_err:.2e} state_err={st_err:.2e} y_out={y_out:?} y_ref={:?}",
                    y_ref.iter().map(|v| *v as f32).collect::<Vec<_>>()
                ));
            }
        }

        Ok(results)
    }


    /// Total count of llama.cpp arches inx classifies. Updated 2026-06-20.
    /// Source: research/llamacpp_audit_2026-06-20.md §1
    pub const N_ARCHES_LLAMACPP: usize = 134;
    /// Count of arches inx routes through a working forward path today.
    /// Recompute by manual audit; reported in [arch] coverage log line.
    pub const N_ARCHES_SUPPORTED: usize = 73;
    /// Count of arches recognized-but-rejected with clean error message.
    pub const N_ARCHES_REJECTED: usize = 61;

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

#[allow(dead_code)]
fn softplus_f64(x: f64) -> f64 { if x > 20.0 { x } else { (1.0 + x.exp()).ln() } }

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
    // Hard bounds guard: the kernel reads embed_table[token*hidden_size + idx].
    // A token id >= table rows (e.g. an out-of-vocab special/image token from a
    // chat template, or an unimplemented vision placeholder) walks off the buffer
    // and triggers CUDA_ERROR_ILLEGAL_ADDRESS, which poisons the whole context.
    // Fail cleanly here and name the offending token instead.
    let table_len = embed_tokens.len();
    let needed = (token as usize)
        .checked_add(1)
        .and_then(|t| t.checked_mul(hidden_size))
        .unwrap_or(usize::MAX);
    if needed > table_len {
        let rows = table_len / hidden_size.max(1);
        return Err(InfernixError::BackendError(format!(
            "embedding lookup out of range: token id {} >= embedding rows {} \
             (hidden_size={}, table_len={}). The prompt produced a token outside \
             the model vocabulary — likely an unsupported special/image placeholder.",
            token, rows, hidden_size, table_len
        )));
    }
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
    /// Allocated KV-cache capacity in positions (the hard upper bound on
    /// `pos` any forward call accepts). Callers cap generation length to this
    /// so an open-ended `-n -1` run stops cleanly instead of erroring out at
    /// the context wall mid-turn.
    pub fn max_seq_len(&self) -> usize { self.max_seq_len }

    /// Load a model, then apply the post-construction options that must reach
    /// EVERY architecture.
    ///
    /// The paging hook lives here rather than in the arch branches because
    /// `from_gguf_inner` returns `Ok(Self { .. })` from many different arch
    /// arms. Wiring it per branch means missing one — which is exactly what
    /// happened: it was attached only to the qwen35 arm, so
    /// `INFERNIX_PAGED_KV=1` silently did nothing on every dense model and an
    /// A/B against the contiguous path "passed" because both sides were running
    /// the same contiguous code.
    pub fn from_gguf(gguf: &GgufReader, device_ordinal: usize) -> Result<Self> {
        let mut m = Self::from_gguf_inner(gguf, device_ordinal)?;
        m.maybe_enable_paged_kv();
        Ok(m)
    }

    fn from_gguf_inner(gguf: &GgufReader, device_ordinal: usize) -> Result<Self> {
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

        // ── qwen35moe (Gated DeltaNet hybrid MoE) — dedicated load path ──
        // This arch's tensor layout (fused attn_qkv/attn_gate, ssm_* recurrent
        // weights, post_attention_norm, 3D MoE expert slabs) does NOT match the
        // generic LayerWeights loader below, which expects split attn_q/k/v +
        // ffn_norm and would crash with "Tensor not found: blk.0.ffn_norm".
        // Hand off to the typed constructor that loads Qwen35MoeData directly.
        //
        // ALL qwen3.5-family arches (dense qwen35, MoE qwen35moe, qwen3next,
        // kimi-linear, delta-net-base) share the SAME layer structure
        // (alternating LinearGdn + Standard attn, fused attn_qkv, ssm_* tensors,
        // post_attention_norm sandwich) so they all need the dedicated typed
        // constructor. The distinction is purely n_expert>0 vs n_expert==0
        // (dense). Fix 2026-07-20 — Ornith 9B (dense qwen35, no experts) was
        // being REJECTED at the "Phase 9 / DeltaNet" match arm below because
        // the special-case here only matched "qwen35moe". Dense qwen35 could
        // never load. Now every DeltaNet-family arch routes through the same
        // typed constructor which handles n_expert=0 gracefully (Qwen35MoeData
        // sets moe_logits_buf = None when there are no experts).
        if matches!(arch.as_str(),
            "qwen35" | "qwen35moe" | "qwen3next" | "kimi-linear" | "delta-net-base") {
            // Paging is applied by the `from_gguf` wrapper, for every arch.
            return Self::from_gguf_qwen35moe(gguf, ctx);
        }

        // ═══════════════════════════════════════════════════════════════════
        // ARCH DISPATCH — comprehensive coverage of llama.cpp's 134 arches
        // ═══════════════════════════════════════════════════════════════════
        // Source-of-truth: research/llamacpp_audit_2026-06-20.md §1 (per-arch
        // table) + llama.cpp/src/llama-arch.h (LLM_ARCH_* enum lines 13-147)
        // + llama.cpp/src/models/*.cpp (per-arch graph builders).
        //
        // Reject arches with structural differences our forward() does NOT yet
        // implement — gives the user a clean "blocked by X" error instead of
        // a cryptic "Tensor not found".
        //
        // CLASSIFICATION:
        //   ✅ Works today (in ArchVariant::from_arch dispatch below)
        //   ❌ Phase 9 — needs new forward path / kernel
        //   ❌ Phase 10 — needs multimodal projector
        let unsupported: Option<(&str, &str)> = match arch.as_str() {
            // ── Hybrid SSM (Mamba1/2/Jamba/Falcon-H1/etc.) ─────────────────
            // Need ssm-scan + ssm-conv kernels + recurrent KV cache.
            // STABILITY AUDIT (2026-06-22): Falcon-H1 0.5B loads, runs, but
            // produces incoherent output ("The sequence in one at Enumeration").
            // The SSM math in our Mamba2 forward path is incomplete. Adding
            // falcon-h1 to the rejection list until we port the full
            // ssm_scan algorithm — better a clean error than silent garbage.
            // Ref: src/models/{mamba, mamba2, mamba-base, jamba, falcon-h1,
            //   granite-hybrid, nemotron-h, plamo2, lfm2, lfm2moe}.cpp
            // falcon-h1 UN-REJECTED 2026-09-17: the Mamba2 decode chain
            // (ssm_conv_step + ssm_scan_step + mamba2_gate) is now numerically
            // validated against an exact host reference — kernel suite test 7
            // PASS (y_err=8e-7). The earlier "incoherent output" report
            // predated this validation and was likely misattributed.
            // falcon-h1 layout: z|xBC|dt in_proj, per-head dt, n_group=1,
            // parallel attn+ssm outputs summed — all matches gpu_mamba2.
            // mamba / mamba-base UN-REJECTED 2026-09-20: Mamba1 scan variant
            // implemented (ssm_x + ssm_dt second projection, per-channel A/D)
            // and pure-SSM layers load without attention/FFN tensors. granite-
            // hybrid / nemotron-h use Mamba2 mixers — pending the ssm_only
            // wiring for their attention+SSM layers (next).
            "jamba"
            | "plamo2" | "lfm2" | "lfm2moe"
                => Some(("Phase 9 / SSM",
                "hybrid SSM (jamba needs dt/B/C RMS norms; lfm2 uses shortconv+GLU blocks, not SSM) — pending.")),
            "granite-hybrid" | "nemotron-h"
                => Some(("Phase 9 / SSM",
                "hybrid SSM with Mamba2 mixers — ssm_only layers pending full wiring.")),
            "mamba2" => Some(("Phase 9 / SSM",
                "pure Mamba2 — recurrent-state cache sizing for n_seqs>1 not wired yet; falcon-h1 hybrid works today.")),

            // ── Gated DeltaNet family — SUPPORTED via the typed constructor ──
            // qwen35 (dense — Ornith 9B/31B, Qwen 3.6 27B), qwen35moe (Ornith
            // 35B/397B, Qwen 3.6 35B), qwen3next, kimi-linear, delta-net-base
            // are all routed to `from_gguf_qwen35moe` earlier (line ~2321),
            // which handles n_expert=0 for dense variants. Removed from the
            // rejection list 2026-07-20.
            //
            // Still-rejected: qwen3vlmoe (vision-language — needs vision tower
            // via family 12 mmproj path, which is unwired).
            "qwen3vlmoe"
                => Some(("Phase 10 / Multimodal",
                "qwen3-VL MoE — text tower is qwen35moe-compatible, but vision \
                 tower needs family 12 mmproj wiring (see ROADMAP §12f Cat C).")),

            // ── Multi-head Latent Attention (DeepSeek V2/V3 + GLM-DSA + PLM) ─
            // Need MLA kernel: latent KV compression + absorbed Q-projection.
            // Ref: src/models/{deepseek2, deepseek32, glm-dsa, minicpm3, plm}.cpp
            "deepseek2" | "deepseek3" | "deepseek32" | "glm-dsa" | "minicpm3" | "plm"
                => Some(("Phase 9 / MLA",
                "Multi-head Latent Attention (latent KV compression + absorbed Q/V projections) — separate kernel family")),

            // ── RWKV-family pure recurrent ─────────────────────────────────
            // Need wkv kernel + token-shift state. RWKV6 != RWKV7 (different
            // time-mix / channel-mix). arwkv7 = RWKV7 layers in Llama trunk.
            // Ref: src/models/{rwkv6, rwkv6-base, rwkv6qwen2, rwkv7, rwkv7-base,
            //   arwkv7}.cpp + ggml-cuda/wkv.cu (2 kernels: rwkv_wkv_f32, rwkv_wkv7_f32)
            "rwkv6" | "rwkv6-base" | "rwkv6qwen2"
            | "rwkv7" | "rwkv7-base" | "arwkv7"
                => Some(("Phase 9 / RWKV",
                "RWKV time-mix + channel-mix recurrent layers — needs wkv kernel + token-shift state path")),

            // ── BERT-family / encoders (no causal mask, pooled output) ─────
            // Use bidirectional attention. Need encoder forward path + pooling
            // (mean/cls/last/rank). Some have sentence-transformers dense_2/3.
            // Ref: src/models/{bert, modern-bert, nomic-bert, nomic-bert-moe,
            //   neo-bert, jina-bert-v2, jina-bert-v3, eurobert,
            //   gemma-embedding, llama-embed, pangu-embed}.cpp
            "bert" | "modern-bert" | "nomic-bert" | "nomic-bert-moe" | "neo-bert"
            | "jina-bert-v2" | "jina-bert-v3" | "eurobert"
            | "gemma-embedding" | "llama-embed" | "pangu-embed"
                => Some(("Phase 9 / Encoder",
                "encoder-only / embedding model — needs bidirectional attention + pooling layer")),

            // ── T5 / encoder-decoder ───────────────────────────────────────
            // Cross-attention + relative position bias buckets.
            "t5" | "t5encoder"
                => Some(("Phase 9 / EncDec",
                "T5-style encoder-decoder + relative-position-bias attention — separate graph topology")),

            // ── Diffusion (text + LLaDA / Dream / RND1) ────────────────────
            // Diffusion-step inference loop, not autoregressive.
            "dream" | "llada" | "llada-moe" | "rnd1"
                => Some(("Phase 11 / Diffusion",
                "diffusion text generation — out of scope until UAIA v1.1")),

            // ── Multimodal vision/audio/OCR ────────────────────────────────
            // CLIP / SigLIP / mmproj projector + image-token interleaving.
            // Out of scope until UAIA v0.3 multimodal layer.
            "qwen2vl" | "qwen3vl"
            | "deepseek2ocr" | "paddleocr"
            | "cogvlm" | "chameleon"
            | "hunyuan-vl"
                => Some(("Phase 10 / Multimodal",
                "multimodal vision/audio encoder + projector — UAIA v0.3 encoder layer (out of scope until then)")),

            // ── TTS / audio-output ─────────────────────────────────────────
            "wavtokenizer-dec" | "talkie"
                => Some(("Phase 11 / TTS",
                "text-to-speech audio output — needs vocoder + audio-out path")),

            // ── Speculative-decode draft heads ─────────────────────────────
            // Eagle3 is a draft architecture used WITH a target model.
            "eagle3"
                => Some(("Phase 9 / Spec",
                "Eagle3 speculative-decode draft head — used with a target model via --spec-draft-model")),

            // gemma3 2026-09-17: SWA infra + dual-rope + per-head q/k norm are
            // wired, but live output on gemma-3-1b is degenerate (op-level
            // divergence not yet bisected — needs an MTP-style numpy
            // crosscheck of the gemma3 block). Reject cleanly until then.
            "gemma3" | "gemma3n" | "gemma4" => Some(("Phase 9 / Validation",
                "gemma3 forward produces degenerate output — pending op-level \
                 validation against a reference (SWA/dual-rope infra is in place).")),

            // ── Special complex arches we can't yet route to defaults ──────
            // step35 has attn_gate + longrope + MoE + Q/K-norm + SWA + per-layer
            // swiglu clamps — too many divergences from the default forward.
            "step35" => Some(("Phase 9 / Complex",
                "step35 has attn-gate + longrope + MoE + Q/K-norm + SWA + per-layer SwiGLU clamps — needs dedicated graph builder")),
            // afmoe = AfricaMOE: SWA + attn_gate + MoE + embed_scale.
            "afmoe" => Some(("Phase 9 / Complex",
                "afmoe has SWA + attn-gate + MoE + embed-scale — needs dedicated graph builder")),
            // apertus uses squared-ReLU activation (LLM_FFN_RELU_SQR), not SiLU.
            "apertus" => Some(("Phase 9 / Activation",
                "apertus uses squared-ReLU FFN activation — needs LLM_FFN_RELU_SQR kernel path")),
            // gemma4-assistant: gemma4 variant for instruction-following.
            "gemma4-assistant" => Some(("Phase 9 / Complex",
                "gemma4-assistant has gemma4's softcap+SWA+Q/K-norm — needs gemma4 graph builder first")),

            // ── MoE arches with SIGMOID gate (llama.cpp 2026-07-07 audit) ──
            // llama.cpp `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` — the top-k
            // routing weights come from sigmoid, NOT softmax. inx's MoE
            // dispatcher hardcodes softmax at llama_cuda.rs:5640. Wrong gate
            // math on these arches produces subtly-wrong output (bad expert
            // ranking, wrong weight normalization).
            // Ref: glm4-moe.cpp, cohere2moe.cpp, afmoe.cpp all set default
            // gating_func=SIGMOID when hparam is unset. dots1, bailingmoe2,
            // minimax-m2, grovemoe, smallthinker, exaone-moe READ the field
            // and may be either — safest to reject until the sigmoid path
            // lands, then table-drive per model.
            // glm4-moe / glm4moe: NOW SUPPORTED via `moe_gate_sigmoid` flag and
            // the `moe_topk_sigmoid_f32` kernel (added 2026-07-07 session).
            // See ArchVariant::from_arch match arm above.
            "cohere2moe" => Some(("Phase 9 / MoE-Sigmoid",
                "cohere2moe: sigmoid expert gate + per-layer SWA interleave + LOGIT_SCALE. \
                 Needs sigmoid MoE gate AND per-layer SWA dispatch.")),
            "dots1" | "bailingmoe2" | "minimax-m2" | "grovemoe" => Some(("Phase 9 / MoE-GateVariable",
                "MoE with EXPERT_GATING_FUNC read from GGUF (may be sigmoid). \
                 inx routes all MoE through softmax today. Needs metadata-driven gate dispatch. \
                 grovemoe also has EXPERT_GROUP_SCALE (extra scale multiply after MoE output).")),
            "exaone-moe" => Some(("Phase 9 / MoE-SWA",
                "exaone-moe: per-layer SWA + SWA rope base + gate variable. Needs SWA-per-layer routing.")),
            "smallthinker" => Some(("Phase 9 / MoE-ReLU",
                "smallthinker: LLM_FFN_RELU MoE activation (not SiLU) + SWA. \
                 Needs relu_mul kernel in FFN expert path.")),

            // ── SWIGLU-OAI activation (gpt-oss / openai-moe) ──
            // llama.cpp LLM_FFN_SWIGLU_OAI_MOE — OpenAI's SwiGLU with per-expert
            // gate/up structure that differs from standard mixtral SwiGLU. Plus
            // per-layer SWA + separate rope_freq for SWA layers.
            "openai-moe" | "gpt-oss" => Some(("Phase 9 / MoE-SwigluOAI",
                "gpt-oss / openai-moe: SWIGLU-OAI expert FFN activation (variant SwiGLU) + \
                 per-layer SWA + separate rope_freq_swa. Needs OAI SwiGLU expert kernel and \
                 SWA-per-layer dispatch. Very hot model — worth an early Phase A entry.")),

            // ── SWA-per-layer + longrope combos ──
            "phimoe" => Some(("Phase 9 / MoE-SWA",
                "phimoe: MoE + per-layer SWA + longrope. Needs SWA-per-layer + longrope stacked.")),
            "mimo2" => Some(("Phase 9 / MoE-SWA",
                "mimo2: MoE + per-layer SWA. Needs SWA-per-layer dispatch.")),

            // ── Grok's four-scale attention (unique) ──
            // grok has: f_logit_scale=0.577, f_attn_out_scale=0.088,
            // f_attn_logit_softcapping=30, f_router_logit_softcapping=30.
            // The router softcap is applied INSIDE MoE routing — no other arch
            // has that. Reject cleanly.
            "grok" => Some(("Phase 9 / MoE-MultiScale",
                "grok: quad-scale attention (logit_scale + attn_out_scale + attn_softcap + \
                 router_softcap). Needs router-softcap inside MoE gate math and \
                 attn_out_scale in output projection. Unique — table row + kernel plumbing.")),

            // ── dbrx uses LayerNorm (not RMSNorm) ──
            "dbrx" => Some(("Phase 9 / NormKind",
                "dbrx uses classical LayerNorm (LLM_KV_ATTENTION_LAYERNORM_EPS = f_norm_eps), \
                 not RMSNorm. inx's forward always calls rms_norm. Needs a `norm_kind` flag + \
                 layer_norm_f32 kernel. Small addition — one kernel, one dispatch.")),

            _ => None,
        };
        if let Some((phase, reason)) = unsupported {
            // Run from_arch anyway and print what we DID learn from the GGUF —
            // useful for users to confirm the hparam-reading path is correct
            // before the forward path lands. Especially valuable for the
            // qwen35moe Session A workflow.
            let probe = ArchVariant::from_arch(&arch, gguf);
            if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
                eprintln!("[arch-probe] '{}' rejected ({}); inspected hparams: \
                    n_ff_exp={} n_ff_shexp={} ssm_d_state={} ssm_d_inner={} \
                    ssm_n_group={} ssm_dt_rank={} ssm_d_conv={} \
                    n_layer_nextn={} full_attn_interval={} is_recr_layers={} \
                    rope_sections={:?} rope_is_imrope={} \
                    f_attention_scale={:.4} expert_weights_scale={:.4}",
                    arch, phase,
                    probe.n_ff_exp, probe.n_ff_shexp,
                    probe.ssm_d_state, probe.ssm_d_inner,
                    probe.ssm_n_group, probe.ssm_dt_rank, probe.ssm_d_conv,
                    probe.n_layer_nextn, probe.full_attn_interval,
                    probe.is_recr_per_layer.iter().filter(|&&b| b).count(),
                    probe.rope_sections, probe.rope_is_imrope,
                    probe.f_attention_scale, probe.moe_expert_weights_scale);
                // For qwen3.5-family: also run the tensor-inventory validator
                // so the user sees whether the GGUF layout matches the formulas.
                if matches!(arch.as_str(), "qwen35" | "qwen35moe" | "qwen3next") {
                    let inventory = probe.qwen35moe_inventory(gguf);
                    eprintln!("[arch-probe-inventory] {inventory}");
                    // GPU upload smoke-test: set INFERNIX_QWEN35MOE_UPLOAD_PROBE=1
                    // to actually allocate each tensor on the GPU and drop it.
                    // Validates the load_quant memcpy path before the proper
                    // LayerWeights refactor lands.
                    if std::env::var("INFERNIX_QWEN35MOE_UPLOAD_PROBE").is_ok() {
                        match probe.qwen35moe_upload_probe(gguf, &ctx) {
                            Ok((bytes, peak)) => eprintln!(
                                "[arch-probe-upload] OK — uploaded+dropped {:.1} MB \
                                 (peak single tensor = {:.1} MB)",
                                bytes as f64 / (1024.0 * 1024.0),
                                peak as f64 / (1024.0 * 1024.0),
                            ),
                            Err(e) => eprintln!("[arch-probe-upload] FAILED: {e}"),
                        }
                    }
                    // PERSISTENT partial-load probe: set
                    // INFERNIX_QWEN35MOE_PARTIAL_LOAD=1 to keep every non-routed-
                    // MoE tensor on the GPU simultaneously. Validates that the
                    // ~1 GB lightweight tensor set fits on the user's hardware
                    // (critical for an eventual --n-cpu-moe path that offloads
                    // the 18.7 GB routed experts to CPU).
                    if std::env::var("INFERNIX_QWEN35MOE_PARTIAL_LOAD").is_ok() {
                        match probe.qwen35moe_partial_load_probe(gguf, &ctx) {
                            Ok((bytes, peak, n)) => eprintln!(
                                "[arch-probe-partial-load] OK — held {:.1} MB across {n} buffers \
                                 (peak single = {:.1} MB)",
                                bytes as f64 / (1024.0 * 1024.0),
                                peak as f64 / (1024.0 * 1024.0),
                            ),
                            Err(e) => eprintln!("[arch-probe-partial-load] FAILED: {e}"),
                        }
                    }
                    // TYPED partial-load probe: set INFERNIX_QWEN35MOE_TYPED_LOAD=1
                    // to construct a typed `Qwen35MoeData` struct holding every
                    // weight in its proper variant slot (LinearGdn vs Standard).
                    // This is the data layout the eventual forward orchestration
                    // (Session F + permanent storage) will consume.
                    if std::env::var("INFERNIX_QWEN35MOE_TYPED_LOAD").is_ok() {
                        match probe.qwen35moe_typed_load_probe(gguf, &ctx) {
                            Ok(data) => {
                                let n_linear = data.layers.iter()
                                    .filter(|l| matches!(l.variant,
                                        crate::llama_cuda::Qwen35MoeAttnVariant::LinearGdn { .. }))
                                    .count();
                                let n_std = data.layers.len() - n_linear;
                                eprintln!(
                                    "[arch-probe-typed-load] OK — Qwen35MoeData: \
                                     {} trunk layers ({} LinearGdn + {} Standard) + \
                                     {} MTP layers, tied_lm_head={}",
                                    data.n_layer_trunk, n_linear, n_std,
                                    data.n_layer_nextn,
                                    data.output_head.is_none(),
                                );
                                // Also dump the compute plan if requested. Shows
                                // exactly what kernel sequence each layer type runs.
                                if std::env::var("INFERNIX_QWEN35MOE_PLAN").is_ok() {
                                    // Find first LinearGdn + first Standard
                                    let first_linear = data.layers.iter()
                                        .position(|l| matches!(l.variant,
                                            crate::llama_cuda::Qwen35MoeAttnVariant::LinearGdn { .. }));
                                    let first_std = data.layers.iter()
                                        .position(|l| matches!(l.variant,
                                            crate::llama_cuda::Qwen35MoeAttnVariant::Standard { .. }));
                                    if let Some(il) = first_linear {
                                        eprintln!("─── Plan for first LinearGdn layer ───");
                                        eprintln!("{}", data.format_layer_plan(il));
                                    }
                                    if let Some(il) = first_std {
                                        eprintln!("─── Plan for first Standard layer ───");
                                        eprintln!("{}", data.format_layer_plan(il));
                                    }
                                    eprintln!("─── Plan for MoE FFN (shared by all layers) ───");
                                    eprintln!("{}", data.format_ffn_plan());
                                }
                            }
                            Err(e) => eprintln!("[arch-probe-typed-load] FAILED: {e}"),
                        }
                    }
                }
            }
            // STABILITY GATE: by default we error out on known-broken arches
            // (Falcon-H1, Mamba, DeepSeek-MLA, Qwen3.5-MoE, …) so users don't
            // get silent garbage output. Set INFERNIX_ALLOW_EXPERIMENTAL_ARCH=1
            // to bypass — useful when DEVELOPING the missing path, but the
            // output WILL be wrong until the arch port lands.
            if std::env::var("INFERNIX_ALLOW_EXPERIMENTAL_ARCH").is_ok() {
                eprintln!("[stability-gate] arch '{arch}' ({phase}) is EXPERIMENTAL: {reason}");
                eprintln!("[stability-gate] proceeding because INFERNIX_ALLOW_EXPERIMENTAL_ARCH=1 — output will be incorrect.");
            } else {
                return Err(InfernixError::BackendError(format!(
                    "arch '{arch}' not yet supported ({phase}): {reason}\n\
                     inx today: {sup}/{tot} of llama.cpp arches supported, {rej}/{tot} cleanly rejected.\n\
                     To bypass for development: set INFERNIX_ALLOW_EXPERIMENTAL_ARCH=1.\n\
                     Track in T-Arch (#5). Roadmap: research/qwen35moe_impl_plan.md.",
                    sup = ArchVariant::N_ARCHES_SUPPORTED,
                    rej = ArchVariant::N_ARCHES_REJECTED,
                    tot = ArchVariant::N_ARCHES_LLAMACPP,
                )));
            }
        }
        // Build per-arch behavior flags — mirrors llama.cpp's per-arch hparams +
        // build_arch_graph dispatch. One forward() handles all arches via this.
        let arch_variant = ArchVariant::from_arch(&arch, gguf);
        // One idempotent NVRTC pass, and ONLY for arches that actually need
        // these kernels — every other model pays nothing for their existence.
        if arch_variant.use_layer_norm || arch_variant.ffn_gelu || arch_variant.use_abs_pos_embd {
            crate::gpt2_gpu::ensure_loaded(&ctx)?;
        }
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
        // Multi-section / IM-RoPE: separate PTX module, only if the arch needs it.
        // Used by Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.5-MoE / Qwen3-Next /
        // Kimi Linear. Reference: ggml-cuda/rope.cu rope_multi template.
        //
        // INFERNIX_PROBE_ROPE_MULTI=1 force-loads on any arch — useful for
        // NVRTC smoke-testing the kernel source without a qwen35moe model.
        let force_rope_multi = std::env::var("INFERNIX_PROBE_ROPE_MULTI").is_ok();
        if arch_variant.use_rope_multi || force_rope_multi {
            if !ctx.has_module("rope_multi") {
                ctx.load_ptx("rope_multi",
                    infernix_tensor::cuda::ROPE_MULTI_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("rope_multi: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_rope_multi { "rope_multi (probed)" } else { "rope_multi" }
            );
        } else {
            arch_gated_skipped.push("rope_multi");
        }
        // Qwen 3.5 **Gated DeltaNet** conv step (NOT SSM): separate PTX module,
        // only when the model is qwen3.5-family (linear-attn layers). NOT
        // loaded for Falcon-H1 (which uses its own Mamba2 ssm_conv_step_f32
        // with bias + SiLU baked in — Mamba2 IS true state-space; qwen3.5 is
        // not, despite the SSM_*-named GGUF metadata slots).
        //
        // The use_rope_multi+rope_is_imrope combo identifies qwen3.5 (vs
        // qwen2-vl which has use_rope_multi but is_imrope=false — multimodal,
        // doesn't have linear-attn layers either way; the kernel is harmless
        // to NVRTC-compile but never called for non-DeltaNet models).
        //
        // INFERNIX_PROBE_QWEN35_GDN_CONV=1 force-loads for NVRTC smoke-testing.
        // The old INFERNIX_PROBE_QWEN35_SSM_CONV is kept as alias for back-compat.
        let force_qwen35_gdn = std::env::var("INFERNIX_PROBE_QWEN35_GDN_CONV").is_ok()
            || std::env::var("INFERNIX_PROBE_QWEN35_SSM_CONV").is_ok();
        let need_qwen35_gdn = arch_variant.use_rope_multi && arch_variant.rope_is_imrope;
        if need_qwen35_gdn || force_qwen35_gdn {
            if !ctx.has_module("gdn_conv_qwen35") {
                ctx.load_ptx("gdn_conv_qwen35",
                    infernix_tensor::cuda::GDN_CONV_QWEN35_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("gdn_conv_qwen35: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_qwen35_gdn { "gdn_conv_qwen35 (probed)" } else { "gdn_conv_qwen35" }
            );
            // Gated DeltaNet step kernel — loaded together with the conv kernel
            // since they form a pair (every linear-attn layer calls both).
            if !ctx.has_module("gdn_step_qwen35") {
                ctx.load_ptx("gdn_step_qwen35",
                    infernix_tensor::cuda::GDN_STEP_QWEN35_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("gdn_step_qwen35: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_qwen35_gdn { "gdn_step_qwen35 (probed)" } else { "gdn_step_qwen35" }
            );
            // Per-head L2 normalization — replaces softmax in Gated DeltaNet.
            // Called twice per linear-attn layer (once on Q, once on K).
            if !ctx.has_module("l2_norm_per_head") {
                ctx.load_ptx("l2_norm_per_head",
                    infernix_tensor::cuda::L2_NORM_PER_HEAD_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("l2_norm_per_head: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_qwen35_gdn { "l2_norm_per_head (probed)" } else { "l2_norm_per_head" }
            );
            // Sigmoid-gated multiply — used by the qwen3.5 standard-attn layers
            // (the non-DeltaNet ones, every 4th layer per full_attn_interval).
            // The wq projection outputs 2× the head dim; second half is gate,
            // attn output multiplied by sigmoid(gate) before wo. See
            // qwen35moe.cpp:348-351 (`attn = attn * sigmoid(gate)`).
            if !ctx.has_module("fused_sigmoid_mul") {
                ctx.load_ptx("fused_sigmoid_mul",
                    infernix_tensor::cuda::FUSED_SIGMOID_MUL_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("fused_sigmoid_mul: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_qwen35_gdn { "fused_sigmoid_mul (probed)" } else { "fused_sigmoid_mul" }
            );
            // Qwen 3.5 elementwise micro-kernels: sigmoid_inplace + softplus_inplace
            // + fused add_bias_softplus_inplace. Used inside the LinearGdn layer
            // dispatcher per qwen35moe.cpp:387-398.
            if !ctx.has_module("qwen35_elementwise") {
                ctx.load_ptx("qwen35_elementwise",
                    infernix_tensor::cuda::QWEN35_ELEMENTWISE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("qwen35_elementwise: {e}")))?;
            }
            arch_gated_loaded.push(
                if force_qwen35_gdn { "qwen35_elementwise (probed)" } else { "qwen35_elementwise" }
            );
        } else {
            arch_gated_skipped.push("gdn_conv_qwen35");
            arch_gated_skipped.push("gdn_step_qwen35");
            arch_gated_skipped.push("l2_norm_per_head");
            arch_gated_skipped.push("fused_sigmoid_mul");
            arch_gated_skipped.push("qwen35_elementwise");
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
        // Sandwich-norm family (glm4 / gemma2 / gemma3): the extra post-attention
        // and post-FFN RMSNorms reuse the shared `rms_norm` module (loaded in
        // KernelDispatch above), so there is no extra NVRTC compile — but the
        // requirement IS architecture-driven, so we surface it in the gated log
        // to make the arch→kernel mapping explicit and confirm the dependency is
        // satisfied before the forward relies on it.
        if arch_variant.use_post_attn_norm || arch_variant.use_post_ffn_norm {
            if !ctx.has_module("rms_norm") {
                return Err(InfernixError::BackendError(format!(
                    "{arch}: sandwich-norm arch needs the shared `rms_norm` module but it \
                     was not loaded by the format dispatch — cannot apply post-norms."
                )));
            }
            arch_gated_loaded.push("post_norm(shared rms_norm)");
        } else {
            arch_gated_skipped.push("post_norm(shared rms_norm)");
        }
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            eprintln!("[kernel] arch-gated for '{}': loaded={:?} skipped={:?}",
                arch, arch_gated_loaded, arch_gated_skipped);
        }

        // Optional: run numerical correctness validation on the GPU kernels
        // we just loaded (tests 1-8: GDN/Qwen3.5 chain, softplus variants,
        // Mamba2 conv+scan+gate, Mamba1 scan+gate). Catches off-by-one bugs
        // and wrong scale factors BEFORE we wire them into a real forward
        // pass. Arch-neutral: activate with INFERNIX_VALIDATE_KERNELS=1
        // (INFERNIX_QWEN35_VALIDATE_KERNELS kept as a legacy alias — the
        // suite is NOT qwen35-specific; tests 7-8 are the Mamba kernels).
        // Also needs the kernels loaded, i.e. set
        // INFERNIX_PROBE_QWEN35_GDN_CONV=1 on non-qwen3.5 arches.
        let validate_kernels = std::env::var("INFERNIX_VALIDATE_KERNELS").is_ok()
            || std::env::var("INFERNIX_QWEN35_VALIDATE_KERNELS").is_ok();
        if validate_kernels {
            match ArchVariant::validate_qwen35_kernels(&ctx) {
                Ok(rs) => {
                    eprintln!("[kernel-validate] running kernel correctness tests …");
                    let failed = rs.iter().filter(|r| r.contains("FAIL")).count();
                    let total = rs.len();
                    for r in &rs { eprintln!("  {r}"); }
                    eprintln!("[kernel-validate] {total_failed}/{total} tests passed",
                              total_failed = total - failed);
                }
                Err(e) => eprintln!("[kernel-validate] setup error: {e}"),
            }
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
        let block_count = gguf.get_usize(&format!("{}.block_count", arch))
            .or_else(|| gguf.get_usize("general.block_count"))
            .unwrap_or(32);
        // Multi-Token-Prediction (MTP / NextN) draft layers sit at the TAIL of the
        // block stack (e.g. GLM-4 / GLM-OCR: blk.{block_count-1} carries the
        // `nextn.*` head alongside a full attn+ffn). They are NOT part of the main
        // residual stream — running them as trunk layers corrupts the output. The
        // main forward uses only the trunk; the MTP layer is reserved for
        // `--spec-type draft-mtp` speculative decoding.
        let n_layer_nextn = gguf.get_usize(&format!("{}.nextn_predict_layers", arch)).unwrap_or(0);
        let num_layers = block_count.saturating_sub(n_layer_nextn);
        let hidden_dim = gguf.get_usize(&format!("{}.embedding_length", arch))
            .or_else(|| gguf.get_usize("general.embedding_length"))
            .unwrap_or(896);
        let intermediate_dim = gguf.get_usize(&format!("{}.feed_forward_length", arch))
            .or_else(|| gguf.get_usize("general.feed_forward_length"))
            .unwrap_or(4864);
        let num_heads = gguf.get_usize(&format!("{}.attention.head_count", arch))
            .or_else(|| gguf.get_usize("general.attention.head_count"))
            .unwrap_or(14);
        // `attention.head_count_kv` is OPTIONAL: llama.cpp defaults it to
        // `n_head` (llama-model.cpp:1308 "n_head_kv is optional, default to
        // n_head"), so an arch that declares no GQA/MQA keeps one KV head per
        // Q head. Defaulting to a literal 2 instead silently built kv_dim for
        // 2 heads on GPT-2 (which writes no key at all): the KV cache was
        // sized `2 * head_dim` while q/k/v were `num_heads * head_dim` wide,
        // so every store wrote only the first `2*head_dim` floats of a K row
        // and the flash-decode kernel routed 16 Q heads onto 2 KV heads —
        // garbage logits, on a cache that was too small to ever hold a full
        // layer's K. Default to the Q head count.
        let num_kv_heads = gguf.get_usize(&format!("{}.attention.head_count_kv", arch))
            .or_else(|| gguf.get_usize("general.attention.head_count_kv"))
            .unwrap_or(num_heads);
        // PORT (llama.cpp llama-model.cpp:hparams.n_embd_head_k loader):
        // `attention.key_length` is the AUTHORITATIVE head_dim source. Several
        // architectures — Falcon-H1, DeepSeek-V2/3 (MLA), Mistral with
        // overridden head_dim — have `n_head * key_length != n_embd`, so the
        // hidden/n_head fallback is WRONG and produces dimension-mismatched
        // QKV projections that scramble the hidden state into garbage tokens.
        // Verified bug: Falcon-H1 0.5B has hidden=1024, n_head=8, key_length=64
        // → real head_dim=64, fallback gave 128, attention math was operating
        // on wrong shape. The garbage output the user reported traces here.
        let head_dim = gguf.get_usize(&format!("{}.attention.key_length", arch))
            .or_else(|| gguf.get_usize("general.attention.key_length"))
            .unwrap_or_else(|| if num_heads > 0 { hidden_dim / num_heads } else { 64 });
        // Pure-SSM arches (mamba / mamba-base) carry NO attention metadata at
        // all: num_heads/num_kv_heads are 0, which would divide-by-zero here
        // and zero-size the KV cache. The attention path never executes on
        // ssm_only layers, so substitute benign unit dims purely for sizing.
        let (num_heads, num_kv_heads) = if num_heads == 0 || num_kv_heads == 0 {
            (num_heads.max(1), num_kv_heads.max(1))
        } else {
            (num_heads, num_kv_heads)
        };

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
        // Mamba1: time_step_rank IS dt_rank (llama.cpp mamba.cpp:7 maps the
        // same key to hparams.ssm_dt_rank). Mamba2/falcon-h1 uses it as n_head.
        let ssm_dt_rank = gguf.get_usize(&format!("{}.ssm.time_step_rank", arch)).unwrap_or(0);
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
            rms_norm_eps: gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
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
        // (dead `let mut total_weight_vram = embed_vram + lm_head_vram;` removed
        //  2026-07-07 — set once, never accumulated in the loop below, never
        //  read. The honest per-token DRAM ceiling is now computed inside the
        //  bench harness from the `QWeight` block bytes.)
        tracing::debug!("[VRAM] Embed: {:.1} MB (f16)", embed_vram as f64 / 1e6);
        tracing::debug!("[VRAM] LM head: {:.1} MB (f16{})", lm_head_vram as f64 / 1e6, if is_tied { ", tied=shared" } else { "" });

        let norm = match gguf.load_tensor_f32("output_norm.weight") {
            Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
            Err(_) => match gguf.load_tensor_f32("model.norm.weight") {
                Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
                Err(_) => ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?,
            }
        };

        // GPT-2 affine output norm — `output_norm.bias` rides with the weight.
        // Refusing to load beats emitting silently-wrong logits: without the
        // bias every logit is shifted by a constant the model was trained to
        // compensate for.
        let output_norm_bias = if arch_variant.use_layer_norm {
            let data = gguf.load_tensor_f32("output_norm.bias").map_err(|e| InfernixError::BackendError(
                format!("{arch}: declares LayerNorm but `output_norm.bias` is missing: {e}")))?;
            Some(ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?)
        } else { None };

        // ── Load per-layer weights ──
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("blk.{}", i);
            // Dequant every 2D weight to device F32 for arches whose GGUF ships
            // formats with no native GEMV (GPT-2's IQ4_NL). Read once here so
            // the q/k/v/o/ffn loads below all route through the same switch.
            let f32w = arch_variant.force_f32_weights;
            // Pure-SSM layer detection FIRST: mamba / mamba-base layers carry
            // only attn_norm — no attention projections, no ffn_norm.
            let ssm_only = gguf.tensors.contains_key(&format!("{}.ssm_in.weight", p))
                && !gguf.tensors.contains_key(&format!("{}.attn_q.weight", p));
            let attn_norm = {
                let data = gguf.load_tensor_f32(&format!("{}.attn_norm.weight", p))?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };
            let ffn_norm = if ssm_only {
                // Pure-SSM layers have no ffn_norm tensor; the forward skips it
                // entirely. Zeros keep the struct total and the integrity
                // guards below happy.
                ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?
            } else {
                // falcon-h1 stores this tensor WITHOUT the ".weight" suffix
                let with_w = format!("{}.ffn_norm.weight", p);
                let name = if gguf.tensors.contains_key(&with_w) { with_w } else { format!("{}.ffn_norm", p) };
                let data = gguf.load_tensor_f32(&name)?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };

            // Pure-SSM layers (mamba / mamba-base) have NO attention tensors —
            // `ssm_only` was detected above; attention projections become
            // 1-byte stubs that the forward never executes.
            // ── Fused QKV (GPT-2): one `attn_qkv` tensor = [q; k; v] by row ──
            // Dequantized on the HOST and sliced into three ordinary
            // `[hidden x hidden]` F32 weights, so every downstream fast path
            // (Q5_0 fuse, shared-act quant, mmvq) sees a normal split q/k/v
            // and needs no change at all. Row-major layout makes each output
            // row self-contained, so a row slice is exactly a separate tensor.
            let fused_qkv_name = format!("{}.attn_qkv.weight", p);
            let fused_qkv: Option<[(CudaSlice<u8>, usize, usize, usize, FfnFormat); 3]> =
                if !ssm_only && gguf.tensors.contains_key(&fused_qkv_name) {
                    let rows = gguf.tensors[&fused_qkv_name].shape[1];
                    if rows % 3 != 0 {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{fused_qkv_name}: {rows} rows, expected a [q; k; v] equal split")));
                    }
                    let third = rows / 3;
                    Some([
                        Self::load_f32_rows(gguf, &ctx, &fused_qkv_name, 0, third)?,
                        Self::load_f32_rows(gguf, &ctx, &fused_qkv_name, third, third)?,
                        Self::load_f32_rows(gguf, &ctx, &fused_qkv_name, 2 * third, third)?,
                    ])
                } else { None };
            let stub = || -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
                Ok((ctx.alloc_u8(1).map_err(InfernixError::BackendError)?, 0usize, 0usize, 0usize, FfnFormat::F32))
            };
            let ((q_proj, q_rows, q_cols, q_blocks, q_fmt),
                 (k_proj, k_rows, k_cols, k_blocks, k_fmt),
                 (v_proj, v_rows, v_cols, v_blocks, v_fmt)) = if ssm_only {
                (stub()?, stub()?, stub()?)
            } else if let Some([q, k, v]) = fused_qkv {
                (q, k, v)
            } else {
                (Self::load_weight(gguf, &ctx, &format!("{}.attn_q.weight", p), f32w)?,
                 Self::load_weight(gguf, &ctx, &format!("{}.attn_k.weight", p), f32w)?,
                 Self::load_weight(gguf, &ctx, &format!("{}.attn_v.weight", p), f32w)?)
            };
            let (o_proj, o_rows, o_cols, o_blocks, o_fmt) = if ssm_only {
                stub()?
            } else {
                Self::load_weight(gguf, &ctx, &format!("{}.attn_output.weight", p), f32w)?
            };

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
            // GPT-2 ships ONE `attn_qkv.bias`; split it into the three the
            // forward already knows how to add. Only entered when the tensor
            // exists, so no other arch reaches this code.
            let fused_qkv_bias_name = format!("{}.attn_qkv.bias", p);
            let qkv_bias: Option<[CudaSlice<f32>; 3]> = if gguf.tensors.contains_key(&fused_qkv_bias_name) {
                let total = gguf.load_tensor_f32(&fused_qkv_bias_name)?.len();
                if total % 3 != 0 {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{fused_qkv_bias_name}: {total} elems, expected a [q; k; v] split")));
                }
                let third = total / 3;
                Some([
                    Self::load_f32_slice(gguf, &ctx, &fused_qkv_bias_name, 0, third)?,
                    Self::load_f32_slice(gguf, &ctx, &fused_qkv_bias_name, third, third)?,
                    Self::load_f32_slice(gguf, &ctx, &fused_qkv_bias_name, 2 * third, third)?,
                ])
            } else { None };
            let (q_bias, k_bias, v_bias) = if let Some([q, k, v]) = qkv_bias {
                (Some(q), Some(k), Some(v))
            } else {
                (load_bias("attn_q.bias")?, load_bias("attn_k.bias")?, load_bias("attn_v.bias")?)
            };
            let q_norm = load_bias("attn_q_norm.weight")?;
            let k_norm = load_bias("attn_k_norm.weight")?;
            // Gemma2/3 sandwich norms — try both tensor-name conventions.
            // Gemma2 uses `post_attention_norm` / `post_ffw_norm`; Gemma3
            // moved to `attn_post_norm` / `ffn_post_norm`. We accept either.
            let post_attn_norm = load_bias("post_attention_norm.weight")
                .or_else(|_| load_bias("attn_post_norm.weight"))?;
            let post_ffn_norm = load_bias("post_ffw_norm.weight")
                .or_else(|_| load_bias("ffn_post_norm.weight"))?;

            // GPT-2 affine LayerNorm + Linear biases. Loaded only when the arch
            // declares LayerNorm, so no existing arch picks one up and changes
            // behaviour; and when it DOES declare them, a missing tensor is a
            // hard load error rather than a silently shifted logit.
            let affine = arch_variant.use_layer_norm || arch_variant.ffn_gelu;
            let attn_norm_bias = if affine { load_bias("attn_norm.bias")? } else { None };
            let ffn_norm_bias = if affine { load_bias("ffn_norm.bias")? } else { None };
            let o_proj_bias = if affine { load_bias("attn_output.bias")? } else { None };
            let ffn_up_bias = if affine { load_bias("ffn_up.bias")? } else { None };
            let ffn_down_bias = if affine { load_bias("ffn_down.bias")? } else { None };
            if arch_variant.use_layer_norm {
                for (what, have) in [("attn_norm.bias", attn_norm_bias.is_some()),
                                     ("ffn_norm.bias", ffn_norm_bias.is_some())] {
                    if !have {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{p}: {what} missing - an affine LayerNorm without its bias                              is silently wrong, refusing to load")));
                    }
                }
            }

            // Mamba mixer. Mamba1 (classic mamba: ssm_x + ssm_dt present) vs
            // Mamba2 (falcon-h1: no ssm_x, xBC/dt packed into in_proj).
            // Ref: llama.cpp src/models/mamba-base.cpp:9 (build_mamba_layer).
            let is_mamba1 = gguf.tensors.contains_key(&format!("{}.ssm_x.weight", p))
                && gguf.tensors.contains_key(&format!("{}.ssm_dt.weight", p));
            let mamba: Option<MambaWeights> = if is_mamba1 {
                // ── Mamba1 layout ────────────────────────────────────────
                // ssm_in [2*d_inner, hidden] (x | z) · conv over x only
                // (conv_dim = d_inner) · ssm_x [d_inner, dt_rank + 2*d_state]
                // · ssm_dt [d_inner, dt_rank] · dt_bias/A/D per d_inner channel.
                let conv_dim = ssm_d_inner;
                let d_in_proj = 2 * ssm_d_inner;
                let xdb_rows = ssm_dt_rank + 2 * ssm_d_state;
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_in.weight", p))?;
                if rows != d_in_proj {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{}.ssm_in rows {} != 2*d_inner {} (Mamba1 layout)", p, rows, d_in_proj)));
                }
                let ssm_in = QWeight { buf: b, rows, cols, blocks, fmt };
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_out.weight", p))?;
                let ssm_out = QWeight { buf: b, rows, cols, blocks, fmt };
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_x.weight", p))?;
                if rows != xdb_rows {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{}.ssm_x rows {} != dt_rank + 2*d_state = {}", p, rows, xdb_rows)));
                }
                let ssm_x = QWeight { buf: b, rows, cols, blocks, fmt };
                let (b, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ssm_dt.weight", p))?;
                if rows != ssm_d_inner || cols != ssm_dt_rank {
                    return Err(InfernixError::ModelLoadError(format!(
                        "{}.ssm_dt shape {}x{} != d_inner×dt_rank {}×{}", p, rows, cols, ssm_d_inner, ssm_dt_rank)));
                }
                let ssm_dt = QWeight { buf: b, rows, cols, blocks, fmt };
                let conv_w = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_conv1d.weight", p))?;
                    if data.len() != conv_dim * ssm_d_conv {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{}.ssm_conv1d.weight {} elems != d_inner*d_conv {}", p, data.len(), conv_dim * ssm_d_conv)));
                    }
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
                    if data.len() != ssm_d_inner {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{}.ssm_dt.bias {} != d_inner {}", p, data.len(), ssm_d_inner)));
                    }
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                // A: [d_state, d_inner] raw (per-channel decay). D: [d_inner].
                let a = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_a", p))?;
                    if data.len() != ssm_d_inner * ssm_d_state {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{}.ssm_a {} != d_inner*d_state {}", p, data.len(), ssm_d_inner * ssm_d_state)));
                    }
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                let d = {
                    let data = gguf.load_tensor_f32(&format!("{}.ssm_d", p))?;
                    if data.len() != ssm_d_inner {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{}.ssm_d {} != d_inner {}", p, data.len(), ssm_d_inner)));
                    }
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                // jamba/falconmamba apply RMS norms to dt/B/C — not supported yet.
                for extra in ["ssm_dt_norm", "ssm_b_norm", "ssm_c_norm"] {
                    let name = format!("{p}.{extra}.weight");
                    if gguf.tensors.contains_key(&name) {
                        return Err(InfernixError::ModelLoadError(format!(
                            "{p}: {extra} present — Mamba1 dt/B/C RMS norms (jamba/falconmamba) not supported yet")));
                    }
                }
                Some(MambaWeights {
                    ssm_in, ssm_out, conv_w, conv_b, dt_b, a, d, ssm_norm: None,
                    ssm_x: Some(ssm_x), ssm_dt: Some(ssm_dt),
                    variant: MambaVariant::Mamba1,
                    d_conv: ssm_d_conv,
                    d_inner: ssm_d_inner,
                    d_state: ssm_d_state,
                    n_head: ssm_d_inner,   // one "head" per channel; state sizing d_inner*d_state
                    head_dim: 1,
                    n_group: 1,
                    conv_dim,
                    d_in_proj,
                })
            } else if gguf.tensors.contains_key(&format!("{}.ssm_in.weight", p)) {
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
                    ssm_x: None, ssm_dt: None,
                    variant: MambaVariant::Mamba2,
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
            let ffn: FfnKind = if ssm_only {
                FfnKind::Dense(DenseFfn {
                    gate: QWeight { buf: ctx.alloc_u8(1).map_err(InfernixError::BackendError)?, rows: 0, cols: 0, blocks: 0, fmt: FfnFormat::F32 },
                    up:   QWeight { buf: ctx.alloc_u8(1).map_err(InfernixError::BackendError)?, rows: 0, cols: 0, blocks: 0, fmt: FfnFormat::F32 },
                    down: QWeight { buf: ctx.alloc_u8(1).map_err(InfernixError::BackendError)?, rows: 0, cols: 0, blocks: 0, fmt: FfnFormat::F32 },
                })
            } else if gguf.tensors.contains_key(&moe_gate_name) {
                if n_expert == 0 || n_expert_used == 0 {
                    return Err(InfernixError::ModelLoadError(format!(
                        "MoE tensors present but {arch}.expert_count/expert_used_count missing"
                    )));
                }
                let gate_inp = {
                    let data = gguf.load_tensor_f32(&format!("{}.ffn_gate_inp.weight", p))?;
                    ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
                };
                // ── CPU MoE placement decision (Session I, T-49) ──
                // Mirrors llama.cpp's `-cmoe / -ncmoe` semantic and vLLM's
                // `cpu_offload_params={"experts"}` semantic in one routing layer:
                //
                //   --cpu-moe-f      → FUSED layout on CPU (1 × 3D slab/role) —
                //                      same shape llama.cpp uses, no per-expert
                //                      decomposition. Best for fused kernels.
                //   --cpu-moe        → PER-EXPERT layout on CPU (Vec<2D>/role) —
                //                      same shape vLLM's CPUFusedMOE expects.
                //                      The loader slices the GGUF fused slab into
                //                      per-expert 2D tensors at load time so
                //                      non-fused source formats (HF safetensors)
                //                      get the identical struct.
                //   --n-cpu-moe N    → both flags above gated to first N layers.
                //
                // Either CPU env var present → this layer goes to CPU; otherwise
                // GPU as before. Layer index `i` is the loop var.
                let cpu_all   = std::env::var("INFERNIX_CPU_MOE").is_ok();
                let cpu_fused = std::env::var("INFERNIX_CPU_MOE_F").is_ok();
                let first_n: usize = std::env::var("INFERNIX_N_CPU_MOE")
                    .ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                let on_cpu = (cpu_all || cpu_fused) || (first_n > 0 && i < first_n);
                let want_fused = cpu_fused || (!cpu_all && first_n > 0);

                if on_cpu {
                    // Load 3D slabs to host RAM (no GPU upload).
                    let gate = Self::load_quant_3d_host(gguf, &moe_gate_name, n_expert)?;
                    let up   = Self::load_quant_3d_host(gguf, &format!("{}.ffn_up_exps.weight", p), n_expert)?;
                    let down = Self::load_quant_3d_host(gguf, &format!("{}.ffn_down_exps.weight", p), n_expert)?;
                    if down.rows != hidden_dim {
                        return Err(InfernixError::ModelLoadError(format!(
                            "MoE down_exps rows {} != hidden {}", down.rows, hidden_dim
                        )));
                    }
                    if want_fused {
                        FfnKind::MoeCpuFused(MoeFfnCpuFused {
                            gate_inp, n_expert, n_expert_used, gate, up, down,
                        })
                    } else {
                        // Per-expert layout — slice each 3D slab into n_expert 2D pieces.
                        let gate_pe = Self::slice_3d_to_per_expert(gate, n_expert);
                        let up_pe   = Self::slice_3d_to_per_expert(up,   n_expert);
                        let down_pe = Self::slice_3d_to_per_expert(down, n_expert);
                        FfnKind::MoeCpuPerExpert(MoeFfnCpuPerExpert {
                            gate_inp, n_expert, n_expert_used,
                            gate: gate_pe, up: up_pe, down: down_pe,
                        })
                    }
                } else {
                    let gate = Self::load_quant_3d(gguf, &ctx, &moe_gate_name, n_expert)?;
                    let up   = Self::load_quant_3d(gguf, &ctx, &format!("{}.ffn_up_exps.weight", p), n_expert)?;
                    let down = Self::load_quant_3d(gguf, &ctx, &format!("{}.ffn_down_exps.weight", p), n_expert)?;
                    if down.rows != hidden_dim {
                        return Err(InfernixError::ModelLoadError(format!(
                            "MoE down_exps rows {} != hidden {}", down.rows, hidden_dim
                        )));
                    }
                    FfnKind::Moe(MoeFfn { gate_inp, n_expert, n_expert_used, gate, up, down })
                }
            } else if arch_variant.ffn_gelu {
                // GPT-2 non-gated MLP: out = ffn_down . gelu(ffn_up . x).
                // There is NO `ffn_gate` tensor, so this arm must come BEFORE
                // the GLM-4 arm below, which would otherwise mistake the
                // absent gate for a fused [gate; up] `ffn_up` and split a
                // 64-row tensor into two 32-row halves.
                //
                // `gate` is a 1-byte rows=0 stub on purpose: cloning `ffn_up`
                // into it would let a SwiGLU path silently compute
                // silu(x)*x on this arch, which is the silent-garbage class
                // this loader refuses to create. Empty means any missed path
                // fails loudly instead.
                let (up_proj, up_rows, up_cols, up_blocks, up_fmt) =
                    Self::load_weight(gguf, &ctx, &format!("{}.ffn_up.weight", p), f32w)?;
                let (down_proj, down_rows, down_cols, down_blocks, down_fmt) =
                    Self::load_weight(gguf, &ctx, &format!("{}.ffn_down.weight", p), f32w)?;
                FfnKind::Dense(DenseFfn {
                    gate: QWeight { buf: ctx.alloc_u8(1).map_err(InfernixError::BackendError)?,
                                    rows: 0, cols: 0, blocks: 0, fmt: FfnFormat::F32 },
                    up:   QWeight { buf: up_proj,   rows: up_rows,   cols: up_cols,   blocks: up_blocks,   fmt: up_fmt },
                    down: QWeight { buf: down_proj, rows: down_rows, cols: down_cols, blocks: down_blocks, fmt: down_fmt },
                })
            } else if !gguf.tensors.contains_key(&format!("{}.ffn_gate.weight", p))
                && gguf.tensors.contains_key(&format!("{}.ffn_up.weight", p))
            {
                // GLM-4 / GLM-OCR fused-SwiGLU dense FFN: a single `ffn_up`
                // tensor of shape [n_embd, 2*n_ff] holds [gate; up] stacked by
                // row. There is no separate `ffn_gate`. Split it into two halves
                // so the standard DenseFfn forward (gate gemv, up gemv, silu*mul,
                // down) runs unchanged.
                let ((gate_proj, gate_rows, gate_cols, gate_blocks, gate_fmt),
                     (up_proj, up_rows, up_cols, up_blocks, up_fmt)) =
                    Self::load_quant_fused_gate_up(gguf, &ctx, &format!("{}.ffn_up.weight", p))?;
                let (down_proj, down_rows, down_cols, down_blocks, down_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_down.weight", p))?;
                FfnKind::Dense(DenseFfn {
                    gate: QWeight { buf: gate_proj, rows: gate_rows, cols: gate_cols, blocks: gate_blocks, fmt: gate_fmt },
                    up:   QWeight { buf: up_proj,   rows: up_rows,   cols: up_cols,   blocks: up_blocks,   fmt: up_fmt },
                    down: QWeight { buf: down_proj, rows: down_rows, cols: down_cols, blocks: down_blocks, fmt: down_fmt },
                })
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
                        "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | MoE-GPU {}x(gate={:?} up={:?} down={:?}) top{}",
                        layers.len(), q_fmt, k_fmt, v_fmt, o_fmt, m.n_expert, m.gate.fmt, m.up.fmt, m.down.fmt, m.n_expert_used
                    ),
                    FfnKind::MoeCpuFused(m) => eprintln!(
                        "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | MoE-CPU-fused {}x(gate={:?} up={:?} down={:?}) top{}",
                        layers.len(), q_fmt, k_fmt, v_fmt, o_fmt, m.n_expert, m.gate.fmt, m.up.fmt, m.down.fmt, m.n_expert_used
                    ),
                    FfnKind::MoeCpuPerExpert(m) => eprintln!(
                        "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | MoE-CPU-pe {}x(gate={:?} up={:?} down={:?}) top{}",
                        layers.len(), q_fmt, k_fmt, v_fmt, o_fmt,
                        m.n_expert,
                        m.gate.first().map(|w| w.fmt),
                        m.up.first().map(|w| w.fmt),
                        m.down.first().map(|w| w.fmt),
                        m.n_expert_used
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
                attn_norm_bias, ffn_norm_bias,
                o_proj_bias, ffn_up_bias, ffn_down_bias,
                mamba,
                ssm_only,
                ffn,
            });
        }

        // ── Sandwich-norm integrity guard ──
        // An arch that DECLARES sandwich norm (use_post_attn_norm / use_post_ffn_norm
        // — glm4, gemma2, gemma3) but whose post-norm tensor names don't match what
        // the loader looked for silently leaves `post_attn_norm`/`post_ffn_norm` as
        // `None`. The forward then skips the norm with no error and emits subtly
        // wrong tokens (the exact silent-wrong-output class this project forbids).
        // load_bias() already accepts both naming conventions
        // (post_attention_norm/attn_post_norm and post_ffw_norm/ffn_post_norm); this
        // one-shot check turns any FUTURE naming drift into a clean load-time error
        // instead of garbage generation. Costs one bool scan over the layer list.
        if arch_variant.use_post_attn_norm
            && layers.iter().any(|l| l.mamba.is_none() && l.post_attn_norm.is_none()) {
            return Err(InfernixError::ModelLoadError(format!(
                "{arch}: architecture requires post-attention (sandwich) norm but the \
                 tensor was not found on every layer — expected \
                 `blk.N.post_attention_norm.weight` or `blk.N.attn_post_norm.weight`. \
                 Running without it produces silently-wrong output; refusing to load."
            )));
        }
        if arch_variant.use_post_ffn_norm
            && layers.iter().any(|l| l.mamba.is_none() && l.post_ffn_norm.is_none()) {
            return Err(InfernixError::ModelLoadError(format!(
                "{arch}: architecture requires post-FFN (sandwich) norm but the tensor \
                 was not found on every layer — expected `blk.N.post_ffw_norm.weight` \
                 or `blk.N.ffn_post_norm.weight`. Running without it produces \
                 silently-wrong output; refusing to load."
            )));
        }

        // ── Pre-allocate scratch buffers ──
        // FFN width from the layers actually loaded (MoE expert n_ff can differ
        // from the metadata feed_forward_length).
        let max_inter = layers.iter().map(|l| match &l.ffn {
            FfnKind::Dense(d) => d.gate.rows.max(d.up.rows),
            FfnKind::Moe(m) => m.gate.rows.max(m.up.rows),
            FfnKind::MoeCpuFused(m) => m.gate.rows.max(m.up.rows),
            FfnKind::MoeCpuPerExpert(m) => m.gate.first().map(|w| w.rows).unwrap_or(0)
                .max(m.up.first().map(|w| w.rows).unwrap_or(0)),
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
        let mut max_seq_len = env_ctx.unwrap_or(gguf_ctx).max(512);

        // KV element size — must match the cache the alloc below actually picks.
        // Read ALL THREE flags here, before auto-fit, so the byte budget and the
        // buffers can never disagree (the original code planned against f16 bytes
        // then silently allocated int8, or in the dense case never read the
        // int8/int4 flags at all and always allocated f32).
        let env_on = |k: &str| std::env::var(k).ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mut kv_q8 = env_on("INFERNIX_KV_Q8");
        let mut kv_q4 = env_on("INFERNIX_KV_Q4");
        let mut kv_f16_planned = env_on("INFERNIX_KV_F16");
        if kv_q8 || kv_q4 { kv_f16_planned = false; }
        // The q8/q4 store + decode kernels read position from the device, but
        // have NO window and NO softcap argument — an SWA or Gemma2 model on
        // the quant path would attend the full context and silently emit wrong
        // tokens. Reject to f32 here, before we commit to a byte budget, so the
        // auto-fit line and the `[kv]` line both report what we actually build.
        if kv_q8 || kv_q4 {
            if kv_dim % 2 != 0 {
                kv_q8 = false; kv_q4 = false;
                eprintln!("[kv] int8/int4 KV needs an even kv_dim to pack int4 \
                    (got {kv_dim}) — falling back to the f32 cache");
            } else if arch_variant.sliding_window > 0 {
                kv_q8 = false; kv_q4 = false;
                eprintln!("[kv] sliding-window arch: int8/int4 KV disabled — \
                    windowed attention requires the f32 decode path");
            } else if arch_variant.attn_softcap > 0.0 {
                kv_q8 = false; kv_q4 = false;
                eprintln!("[kv] softcap arch (Gemma2): int8/int4 KV disabled — \
                    softcapped attention requires the f32 decode path");
            }
        }
        // Sliding-window arches: windowed attention needs the f32 decode
        // kernel's host-side kv_len argument. Force the f32 KV cache — the
        // f16 graph kernel computes kv_len on-device and has no window
        // argument, so it would silently attend the full context (wrong
        // output on every SWA layer past the window edge). Demoted here, not
        // at the alloc site, so `kv_name`/auto-fit report what we really build.
        if kv_f16_planned && arch_variant.sliding_window > 0 {
            kv_f16_planned = false;
            eprintln!("[kv] sliding-window arch: KV f16 disabled — \
                windowed attention requires the f32 decode path");
        }
        // Absolute-position arches (GPT-2): K is never rotated, so the fused
        // rope+store kernel can't be used. The plain f32 store can, so demote
        // rather than break — and say so instead of silently re-routing.
        if kv_f16_planned && !arch_variant.use_rope {
            kv_f16_planned = false;
            eprintln!("[kv] no-RoPE arch: KV f16 disabled — the f16 K store \
                fuses RoPE and this arch does not rotate K");
        }
        let kv_name = if kv_q4 { "int4" } else if kv_q8 { "int8" }
                      else if kv_f16_planned { "f16" } else { "f32" };
        let kv_byte = if kv_f16_planned { 2usize } else { 4usize };
        // Bytes per position across all layers, K+V. Quant adds one f16 scale
        // per kv_head per side (2 B × 2 sides = 4 B × n_head_kv) on top of the
        // packed quants — the same formula the qwen35moe budget uses, so both
        // loaders auto-fit against what the kernel really consumes.
        let bytes_per_pos = if kv_q4 {
            num_layers * (kv_dim + 4 * num_kv_heads)
        } else if kv_q8 {
            num_layers * (2 * kv_dim + 4 * num_kv_heads)
        } else {
            num_layers * kv_dim * 2 * kv_byte // K+V per layer
        };

        // ── Auto-fit: clamp the KV cache to what actually fits in VRAM ──
        // Models declare huge trained contexts (GLM-OCR: 131072) whose full KV
        // cache (8.6 GB f16) cannot coexist with weights on an 8 GB card. The
        // weights are already resident here, so query free VRAM and clamp the
        // context to the largest that fits with headroom — only ever DOWN, and
        // only when the user didn't pin an explicit `-c`. One driver call at
        // load; zero per-token cost.
        if env_ctx.is_none() && bytes_per_pos > 0 {
            if let Ok((free, total)) = ctx.mem_get_info() {
                // Headroom = total * (1 - INFERNIX_GPU_MEM_UTIL). Defaults to
                // the historical 768 MB floor so nothing regresses when the
                // user doesn't set the flag. Parity idea from vLLM's
                // `--gpu-memory-utilization`. Wired 2026-07-07 as task 65.
                let util: f32 = std::env::var("INFERNIX_GPU_MEM_UTIL")
                    .ok().and_then(|v| v.parse().ok())
                    .filter(|v: &f32| *v > 0.0 && *v <= 1.0).unwrap_or(0.0);
                let headroom = if util > 0.0 {
                    ((1.0 - util) as f64 * total as f64) as usize
                } else {
                    768 * 1024 * 1024
                };
                let usable = free.saturating_sub(headroom);
                let max_fit_pos = (usable / bytes_per_pos).max(512);
                if max_seq_len > max_fit_pos {
                    eprintln!(
                        "[kv] auto-fit: gguf ctx {} needs {:.2} GB KV ({}); free {:.2}/{:.2} GB \
                         — clamping to ctx={} ({:.2} GB KV). Pass `-c N` to override.",
                        max_seq_len,
                        (max_seq_len * bytes_per_pos) as f64 / 1e9,
                        kv_name,
                        free as f64 / 1e9, total as f64 / 1e9,
                        max_fit_pos,
                        (max_fit_pos * bytes_per_pos) as f64 / 1e9,
                    );
                    max_seq_len = max_fit_pos;
                }
            }
        }

        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            let kv_mb = max_seq_len * bytes_per_pos / (1024*1024);
            eprintln!("[kv] max_seq_len = {} (gguf={}, env={:?}) — KV cache {} MB across {} layers ({})",
                max_seq_len, gguf_ctx, env_ctx, kv_mb, num_layers, kv_name);
            // Surface the suggestion whenever KV cache crosses ~250 MB on default
            // settings. The 1 GB OLMoE case sat under the old `gguf_ctx>4096`
            // guard and never got hinted at — fix that by hinting on raw KV size.
            if env_ctx.is_none() && kv_mb >= 256 {
                let suggested = (max_seq_len / 4).max(512);
                let new_mb = suggested * bytes_per_pos / (1024*1024);
                eprintln!("[kv] hint: pass `-c {}` to shrink KV cache from {} MB to {} MB",
                    suggested, kv_mb, new_mb);
            }
        }

        // GPT-2 absolute learned position embeddings (HF `wpe`), added to the
        // hidden state immediately after the token embedding. The kernel
        // indexes `pos * hidden`, so a context longer than the table would be
        // an out-of-bounds read — fail here with the fix, not with garbage.
        let pos_embd = if arch_variant.use_abs_pos_embd {
            let data = gguf.load_tensor_f32("position_embd.weight")?;
            if data.len() < hidden_dim * max_seq_len {
                return Err(InfernixError::ModelLoadError(format!(
                    "{arch}: position_embd.weight covers {} positions but context is \
                     {max_seq_len} — pass `-c {}` or smaller",
                    data.len() / hidden_dim, data.len() / hidden_dim)));
            }
            Some(ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?)
        } else { None };

        let embed_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let hidden_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let scratch = ctx.alloc_f32(hidden_dim.max(max_inter)).map_err(|e| InfernixError::BackendError(e))?;
        let logits_buf = ctx.alloc_f32(vocab).map_err(|e| InfernixError::BackendError(e))?;
        // Q projection output is `num_heads * head_dim`, which is NOT always
        // equal to `hidden_dim`. GLM-4/GLM-OCR: n_head=16, key_length=128 →
        // q_dim=2048 while n_embd=1536. Sizing q_buf to hidden_dim overflows it
        // by 512 floats on every QKV gemv → OOB write that corrupts the adjacent
        // buffer (garbage output) or faults with CUDA_ERROR_ILLEGAL_ADDRESS once
        // the layout lands the overflow on an unmapped page. q_buf must hold the
        // WIDER of the Q projection (num_heads*head_dim) and the O projection
        // output (hidden_dim), since forward reuses it for both.
        let q_proj_dim = num_heads * head_dim;
        let q_buf = ctx.alloc_f32(q_proj_dim.max(hidden_dim)).map_err(|e| InfernixError::BackendError(e))?;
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

        // ══════════════════════════════════════════════════════════════════
        // Model-type classification — the third gate on kernel loading.
        //
        // Loading discipline has THREE independent axes:
        //   1. FORMAT   — which quant formats the tensors use (Q4_K, Q5_0, ...)
        //   2. ARCH     — which arch-specific paths the config declares
        //                 (mrope, sandwich norm, softcap, longrope, ...)
        //   3. MODEL-TYPE — WHAT COMPUTE SHAPE the loaded model actually is:
        //                   Dense / MoE / Hybrid-DeltaNet / Hybrid-SSM
        //
        // A single arch name (e.g. "qwen3", "qwen35moe", "llama") ships as
        // MULTIPLE model-types depending on params. Real examples:
        //   - Ornith: 9B dense, 31B dense, 35B MoE, 397B MoE — same family
        //   - Qwen 3.6: 27B dense, 35B MoE — same family
        // The arch match arm sets FLAGS; the MODEL determines which of those
        // flags actually cost VRAM or a kernel launch.
        //
        // Rule: any allocation that is O(model_hparam) — MoE scratch, SSM
        // recurrent state, DeltaNet kernels — must be gated by whether the
        // LOADED layers actually contain that FfnKind / mamba module, NOT by
        // the arch name. This block classifies the loaded layers once and
        // logs the classification so we can see it in bench output.
        let n_moe_layers = layers.iter().filter(|l| matches!(l.ffn,
            FfnKind::Moe(_) | FfnKind::MoeCpuFused(_) | FfnKind::MoeCpuPerExpert(_))).count();
        let n_ssm_layers = layers.iter().filter(|l| l.mamba.is_some()).count();
        let n_dense_layers = layers.len().saturating_sub(n_moe_layers + n_ssm_layers);
        let is_deltanet_arch = arch_variant.use_rope_multi && arch_variant.rope_is_imrope;
        let any_moe = n_moe_layers > 0;
        let model_type: &str = match (any_moe, n_ssm_layers > 0, is_deltanet_arch) {
            (false, false, false) => "Dense",
            (true,  false, false) => "MoE",
            (false, true,  false) => "Hybrid-SSM",
            (true,  true,  false) => "Hybrid-MoE-SSM",
            (false, _,     true ) => "Hybrid-DeltaNet",
            (true,  _,     true ) => "Hybrid-DeltaNet-MoE",
        };
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            eprintln!(
                "[model-type] {} (dense_layers={} moe_layers={} ssm_layers={} deltanet_arch={})",
                model_type, n_dense_layers, n_moe_layers, n_ssm_layers, is_deltanet_arch
            );
        }
        // Any allocation / kernel-load below MUST use the specific counter,
        // NOT the arch name. Enforced by the checks that follow.

        // ── Q4_K mmvq fast-path kernels: format-gated ──
        // `quantize_q8_1` and `gemv_q4k_mmvq` are only reachable via
        // `gpu_fused_gate_up` when BOTH gate/up formats are Q4_K (see
        // llama_cuda.rs ~line 7020) and via the mmvq QKV path when q/k/v are
        // Q4_K. A pure-Q8_0 model (GLM-OCR) or Q5_0-only model never hits
        // these paths, so the NVRTC compile of the two modules is pure waste
        // (each ~150-300 ms at load time). Gate on the actual detected
        // formats — `needed_formats` HashSet built at line ~2220 from every
        // tensor in the GGUF, plus the Q5_0 fallback expansion at ~line 2254.
        //
        // A Q4_K-only layer set is the common HF quant (K-quant Q4_K_M). A
        // model with any Q4_K tensor turns these back on. Q8_1 pre-quant is
        // exclusively an mmvq input, so it shares the same gate.
        let need_q4k_mmvq = needed_formats.contains(&QuantFormat::Q4_K);
        if need_q4k_mmvq {
            // Q8_1 pre-quant activation scratch — 36 bytes per 32-weight block.
            // Sized for the LARGEST projection input (FFN intermediate ≥ hidden,
            // include MoE intermediate too). Rounded up to a multiple of 32 so
            // every GEMV path can use it without checking length.
            if !ctx.has_module("quantize_q8_1") {
                ctx.load_ptx("quantize_q8_1", infernix_tensor::cuda::QUANTIZE_Q8_1_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("quantize_q8_1 module: {e}")))?;
            }
            // Q4_K mmvq kernel — the fast-path used when the model's FFN is Q4_K.
            // This module bundles BOTH the standard mmvq (dense QKV/FFN — every
            // model uses this on the Q4_K fast-path) AND the mmvq_id per-expert
            // variant (`gemv_q4k_mmvq_id_q8_1_f32`, only used when the model has
            // GPU-resident MoE layers). A pure-dense Q4_K model (Mistral 7B,
            // Llama 3.1 8B, Qwen 3.6 27B dense) still needs the mmvq — the
            // model-type gate only decides whether we WARN when the ID path is
            // dead code. If we ever split the two entry points into separate
            // modules the model-type flag switches from a warning to an actual
            // NVRTC-compile skip.
            if !ctx.has_module("gemv_q4k_mmvq") {
                ctx.load_ptx("gemv_q4k_mmvq", infernix_tensor::cuda::GEMV_Q4K_MMVQ_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq module: {e}")))?;
            }
            if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
                let id_note = if any_moe { "(mmvq + mmvq_id both live)" }
                              else { "(mmvq_id dead — dense-only model, split module to save compile)" };
                eprintln!("[kernel] Q4_K mmvq fast-path: enabled {}", id_note);
            }
        } else if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            eprintln!("[kernel] Q4_K mmvq fast-path: skipped (no Q4_K tensors — saves 2 NVRTC compiles)");
        }
        let q8_1_cols = ((hidden_dim.max(max_inter) + 31) / 32) * 32;
        let q8_1_row_bytes = (q8_1_cols / 32) * 36;
        // Widest consumer of this buffer wins. The spec-decode path packs 2
        // columns; batched prefill packs PREFILL_MAX_N. Deriving the size from
        // the constant means raising PREFILL_MAX_N cannot silently outgrow the
        // allocation — previously both this and the stub constructor hardcoded 8
        // in two separate places.
        let q8_1_bytes = q8_1_row_bytes * PREFILL_MAX_N.max(2);
        let q8_1_act_buf = std::cell::UnsafeCell::new(
            ctx.alloc_u8(q8_1_bytes).map_err(|e| InfernixError::BackendError(e))?
        );
        let pos_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        let argmax_out_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        // Two-pass argmax: ARGMAX_NPARTS partials (one {val,idx} per pass-1 block).
        let argmax_part_val = ctx.alloc_f32(ARGMAX_NPARTS).map_err(|e| InfernixError::BackendError(e))?;
        let argmax_part_idx = ctx.alloc_i32(ARGMAX_NPARTS).map_err(|e| InfernixError::BackendError(e))?;

        // MoE scratch (only when the model routes experts)
        // CPU-MoE variants still need router scratch (`gate_inp` GEMV target +
        // top-k ids/weights live on GPU even when expert weights are on host).
        // `any_moe` was computed above in the model-type classification block.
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
        let (mamba_xin_buf, mamba_zx_buf, mamba_xc_buf, mamba_y_buf, mamba_o_buf, mamba_xdb_buf) = if any_mamba {
            if !ctx.has_module("mamba") {
                ctx.load_ptx("mamba", infernix_tensor::cuda::MAMBA_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("mamba kernels: {e}")))?;
            }
            let (mut max_zx, mut max_xc, mut max_y, mut max_xdb) = (0usize, 0usize, 0usize, 0usize);
            for l in &layers {
                if let Some(mb) = &l.mamba {
                    conv_state.push(ctx.alloc_f32(mb.conv_dim * (mb.d_conv - 1))
                        .map_err(|e| InfernixError::BackendError(e))?);
                    ssm_state.push(ctx.alloc_f32(mb.n_head * mb.head_dim * mb.d_state)
                        .map_err(|e| InfernixError::BackendError(e))?);
                    max_zx = max_zx.max(mb.d_in_proj);
                    max_xc = max_xc.max(mb.conv_dim);
                    max_y = max_y.max(mb.d_inner);
                    max_xdb = max_xdb.max(mb.ssm_x.as_ref().map(|w| w.rows).unwrap_or(0));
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
                Some(ctx.alloc_f32(max_xdb.max(1)).map_err(|e| InfernixError::BackendError(e))?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        // KV cache — f32 (default, bit-for-bit baseline), f16 (2×), int8 (4×)
        // or int4 (8×). All three flags were resolved (and SWA/softcap-guarded)
        // before auto-fit so the byte budget and these buffers agree; quant
        // takes precedence over f16, which is why the earlier block forces
        // `kv_f16_planned = false` whenever Q8/Q4 is set.
        let kv_f16 = kv_f16_planned;
        let cache_per_layer = max_seq_len * kv_dim;
        let scales_per_layer = max_seq_len * num_kv_heads;
        let mut k_cache: Vec<CudaSlice<f32>> = Vec::new();
        let mut v_cache: Vec<CudaSlice<f32>> = Vec::new();
        let mut k_cache_f16: Vec<CudaSlice<half::f16>> = Vec::new();
        let mut v_cache_f16: Vec<CudaSlice<half::f16>> = Vec::new();
        let mut k_cache_q8: Vec<CudaSlice<i8>> = Vec::new();
        let mut v_cache_q8: Vec<CudaSlice<i8>> = Vec::new();
        let mut k_cache_q4: Vec<CudaSlice<u8>> = Vec::new();
        let mut v_cache_q4: Vec<CudaSlice<u8>> = Vec::new();
        let mut k_scale_q8: Vec<CudaSlice<half::f16>> = Vec::new();
        let mut v_scale_q8: Vec<CudaSlice<half::f16>> = Vec::new();
        if kv_q8 || kv_q4 {
            // int4 shares its module with int8 — both live in KV_Q8_KERNEL.
            // Loaded upfront so the dispatch sites don't pay the load cost
            // mid-decode (and so CUDA graph capture never sees a load).
            if !ctx.has_module("kv_q8") {
                ctx.load_ptx("kv_q8", infernix_tensor::cuda::KV_Q8_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("kv_q8: {e}")))?;
            }
            // The quant path stores RoPE'd K via a separate `gpu_rope` launch
            // (the f32/f16 stores fuse rope+store), so it needs the plain rope
            // module too.
            if !ctx.has_module("rope") {
                ctx.load_ptx("rope", infernix_tensor::cuda::ROPE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("rope: {e}")))?;
            }
            k_cache_q8.reserve(num_layers);
            v_cache_q8.reserve(num_layers);
            k_cache_q4.reserve(num_layers);
            v_cache_q4.reserve(num_layers);
            k_scale_q8.reserve(num_layers);
            v_scale_q8.reserve(num_layers);
            for _ in 0..num_layers {
                // The four quant vecs are all pushed every iteration so
                // per-layer indexing stays aligned; only the ACTIVE pair gets
                // a real allocation, the other pair gets 1-element stubs.
                // Allocating real buffers for both would silently double the
                // KV footprint — the exact thing this mode exists to shrink.
                if kv_q8 {
                    k_cache_q8.push(ctx.alloc_i8(cache_per_layer)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q8 alloc: {e}")))?);
                    v_cache_q8.push(ctx.alloc_i8(cache_per_layer)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q8 alloc: {e}")))?);
                    k_cache_q4.push(ctx.alloc_u8(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q4 stub: {e}")))?);
                    v_cache_q4.push(ctx.alloc_u8(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q4 stub: {e}")))?);
                } else {
                    if cache_per_layer % 2 != 0 { return Err(InfernixError::BackendError(
                        format!("int4 KV: kv_dim*max_seq_len must be even to pack (got {cache_per_layer})"))); }
                    k_cache_q4.push(ctx.alloc_u8(cache_per_layer / 2)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q4 alloc: {e}")))?);
                    v_cache_q4.push(ctx.alloc_u8(cache_per_layer / 2)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q4 alloc: {e}")))?);
                    k_cache_q8.push(ctx.alloc_i8(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q8 stub: {e}")))?);
                    v_cache_q8.push(ctx.alloc_i8(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_q8 stub: {e}")))?);
                }
                // One f16 scale per kv_head per position, per side — the
                // store kernel writes `(pos*n_kv + head)` and the attn kernel
                // reads it back to dequantize.
                k_scale_q8.push(ctx.alloc_f16(scales_per_layer)
                    .map_err(|e| InfernixError::BackendError(format!("kv scale alloc: {e}")))?);
                v_scale_q8.push(ctx.alloc_f16(scales_per_layer)
                    .map_err(|e| InfernixError::BackendError(format!("kv scale alloc: {e}")))?);
            }
            if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
                eprintln!("[kv] {} KV cache enabled — {} MB across {} layers ({}× smaller than f32)",
                    kv_name,
                    max_seq_len * bytes_per_pos / (1024*1024),
                    num_layers,
                    if kv_q4 { "8" } else { "4" });
            }
        } else if kv_f16 {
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
            // f32 cache still needs its fused kernel modules (RoPE+store,
            // device-side attn) — previously only the f16 branch preloaded
            // them, so a forced f32 fallback (SWA arches) died on first use.
            if !ctx.has_module("kv_cache") {
                ctx.load_ptx("kv_cache", infernix_tensor::cuda::KV_CACHE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("kv_cache: {e}")))?;
            }
            if !ctx.has_module("fused_rope_store") {
                ctx.load_ptx("fused_rope_store", infernix_tensor::cuda::FUSED_ROPE_STORE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("fused_rope_store: {e}")))?;
            }
            if !ctx.has_module("graph_cache_f32") {
                ctx.load_ptx("graph_cache", infernix_tensor::cuda::GRAPH_STORE_CACHE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_cache: {e}")))?;
            }
            if !ctx.has_module("graph_attn") {
                ctx.load_ptx("graph_attn", infernix_tensor::cuda::GRAPH_ATTN_DECODE_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_attn: {e}")))?;
            }
        }

        // ── MITM: Total VRAM Budget ──
        // bytes_per_pos already covers K+V across all layers in the dtype we
        // actually allocated (f32/f16/int8/int4 + quant scales), so the budget
        // line and the [kv] line can no longer disagree.
        let kv_vram = max_seq_len * bytes_per_pos;
        let scratch_vram = (hidden_dim + hidden_dim + hidden_dim.max(max_inter) + vocab + hidden_dim + kv_dim + kv_dim + max_inter + max_inter + 1 + 1) * 4;
        let layer_norms_vram = num_layers * hidden_dim * 4 * 2; // attn_norm + ffn_norm per layer

        tracing::debug!("[VRAM] ════════════════════════════════════════");
        tracing::debug!("[VRAM] EMBEDDINGS (f16):    {:.1} MB", embed_vram as f64 / 1e6);
        tracing::debug!("[VRAM] LM HEAD (f16):       {:.1} MB{}", lm_head_vram as f64 / 1e6, if is_tied { " (tied)" } else { "" });
        tracing::debug!("[VRAM] Layer norms:         {:.1} MB", layer_norms_vram as f64 / 1e6);
        tracing::debug!("[VRAM] KV cache ({}):   {:.1} MB", kv_name, kv_vram as f64 / 1e6);
        tracing::debug!("[VRAM] Scratch bufs:        {:.1} MB", scratch_vram as f64 / 1e6);
        tracing::debug!("[VRAM] ────────────────────────────────────");
        tracing::debug!("[VRAM] TOTAL (no weights):  {:.1} MB", (embed_vram + lm_head_vram + layer_norms_vram + kv_vram + scratch_vram) as f64 / 1e6);
        tracing::debug!("[VRAM] ════════════════════════════════════════");

        let (lm_head_q50, lm_head_blocks) = match lm_head_q50_buf {
            Some((buf, blocks)) => (Some(buf), blocks),
            None => (None, 0),
        };

        Ok(Self {
            verify_snap: None, verify_snap_depth: 0,
            verify_all_logits: false, verify_logits: None,
            cache_tokens: Vec::new(), cache_snap: None,
            cache_snap_prompt: None, cache_prompt_len: 0,
            prefix_cache_disabled: false,
            ctx, embed_tokens, lm_head, lm_head_q50, lm_head_rows: vocab, lm_head_cols: hidden_dim, lm_head_blocks,
            mtp: None,
            mtp_verify_enabled: std::env::var("INFERNIX_MTP_VERIFY").map(|v| v != "0").unwrap_or(true),
            mtp_stats_accepted: 0, mtp_stats_drafted: 0,
            mtp_warm_capture: Vec::new(), mtp_warm_pos0: 0,
            mtp_gate_window: Vec::new(), mtp_gate_paused: false,
            norm, output_norm_bias, pos_embd, layers,
            embed_buf, hidden_buf, scratch, logits_buf, q_buf, k_buf, v_buf, gate_buf, up_buf,
            hidden_buf_t1, scratch_n2, gate_buf_n2,
            prefill_batch: None,
            paged_kv: None,
            kv_q8, kv_q4, k_cache_q4, v_cache_q4,
            k_cache_q8, v_cache_q8,
            k_scale_q8, v_scale_q8,
            q8_1_act_buf,
            pos_buf, argmax_out_buf, argmax_part_val, argmax_part_idx,
            moe_logits_buf, moe_ids_buf, moe_w_buf, moe_eout_buf, moe_acc_buf,
            gpu_expert_cache: None,
            conv_state, ssm_state,
            mamba_xin_buf, mamba_zx_buf, mamba_xc_buf, mamba_y_buf, mamba_o_buf, mamba_xdb_buf,
            k_cache, v_cache, k_cache_f16, v_cache_f16, kv_f16, kv_dim, max_seq_len,
            spec, total_tokens: 0, total_time_ms: 0.0,
            flags: EngineFlags::default(), debug: false,
            arch_variant,
            qwen35moe: None,
            qwen_token: 0,
            decode_graph: None, graph_captured: false,
        })
    }

    /// **L1 — qwen35moe dedicated load path.** Builds a `LlamaGpuModel` whose
    /// `qwen35moe` field holds the full Gated-DeltaNet hybrid weight set:
    ///   - GPU: token_embd, output_norm, output head, per-layer attn (LinearGdn
    ///     or Standard), shared experts, router weights, norms.
    ///   - Host RAM: the 256 routed experts per layer (`--n-cpu-moe` offload,
    ///     ~18.7 GB) — never touches the 8 GB GPU.
    ///   - Recurrent state: conv_state + ssm_state per LinearGdn layer.
    ///   - KV cache: per Standard layer (LinearGdn layers get a 1-elem stub so
    ///     the per-layer index stays aligned).
    ///
    /// The generic `LayerWeights` slots are left empty/stub — the forward path
    /// branches on `self.qwen35moe.is_some()` and uses `Qwen35MoeData` directly.
    /// Validates by loading; no forward math here (that is L2-L4).
    #[cfg(feature = "cuda")]
    fn from_gguf_qwen35moe(gguf: &GgufReader, ctx: CudaContextWrapper) -> Result<Self> {
        let dims = Qwen35Dims::from_gguf(gguf);
        // Log tag reflecting what this model ACTUALLY is. Every line below used
        // a hardcoded "[qwen35moe]", so a dense 9B announced itself as MoE on
        // every load line — directly contradicting the `[model-type]` banner two
        // lines later that correctly says Dense.
        let mtag = if dims.is_dense_ffn() { "qwen35" } else { "qwen35moe" };
        // Pass the GGUF's own architecture string, not a literal. `from_arch`
        // builds every key as `{arch}.{name}`, so a hardcoded "qwen35moe" made
        // `block_count` miss on a `qwen35` model, leaving `is_recr_per_layer`
        // EMPTY — and the `.unwrap_or(true)` at each use then classified every
        // layer as recurrent, quietly skipping the standard-attention layers
        // this arch has every `full_attention_interval`-th block.
        let arch_variant = ArchVariant::from_arch(gguf.architecture(), gguf);
        let dense_ffn = dims.is_dense_ffn();
        let quiet = std::env::var("INFERNIX_KERNEL_QUIET").is_ok();
        if !quiet {
            eprint!("[qwen35] L1 load — arch={} n_embd={} vocab={} n_layer={} \
                     head_dim={} n_head={}/{}kv conv_dim={} value_dim={} key_dim={}",
                gguf.architecture(),
                dims.n_embd, dims.vocab, dims.n_layer, dims.head_dim, dims.n_head,
                dims.n_head_kv, dims.conv_dim, dims.value_dim, dims.key_dim);
            if dense_ffn {
                eprintln!(" ffn=dense n_ff={}", dims.n_ff);
            } else {
                eprintln!(" experts={}x top{} ff_exp={} ff_shexp={}",
                    dims.n_expert, dims.n_expert_used, dims.n_ff_exp, dims.n_ff_shexp);
            }
        }

        // ── Arch-gated kernels (mirror the from_gguf block we skipped) ──
        macro_rules! load_mod {
            ($name:expr, $src:expr) => {
                if !ctx.has_module($name) {
                    ctx.load_ptx($name, $src)
                        .map_err(|e| InfernixError::BackendError(format!("{}: {e}", $name)))?;
                }
            };
        }
        load_mod!("rope_multi", infernix_tensor::cuda::ROPE_MULTI_KERNEL);
        load_mod!("gdn_conv_qwen35", infernix_tensor::cuda::GDN_CONV_QWEN35_KERNEL);
        load_mod!("gdn_step_qwen35", infernix_tensor::cuda::GDN_STEP_QWEN35_KERNEL);
        load_mod!("l2_norm_per_head", infernix_tensor::cuda::L2_NORM_PER_HEAD_KERNEL);
        load_mod!("fused_sigmoid_mul", infernix_tensor::cuda::FUSED_SIGMOID_MUL_KERNEL);
        load_mod!("qwen35_elementwise", infernix_tensor::cuda::QWEN35_ELEMENTWISE_KERNEL);
        load_mod!("quantize_q8_1", infernix_tensor::cuda::QUANTIZE_Q8_1_KERNEL);
        load_mod!("gemv_q4k_mmvq", infernix_tensor::cuda::GEMV_Q4K_MMVQ_KERNEL);

        // ── Weight loaders (standalone — no `self`) ──
        // Quantized weights go through `load_quant`, which detects the GGUF
        // format, computes (rows, cols, blocks), and re-quantizes kernel-
        // incompatible layouts (Q5_K/Q2_K/...) to F32 so the GEMV path always
        // has valid bytes. Returns a fully-described `QWeight`.
        let load_q = |name: &str| -> Result<QWeight> {
            let (buf, rows, cols, blocks, fmt) = Self::load_quant(gguf, &ctx, name)?;
            Ok(QWeight { buf, rows, cols, blocks, fmt })
        };
        let load_f = |name: &str| -> Result<CudaSlice<f32>> {
            let b = gguf.tensor_bytes(name)
                .map_err(|e| InfernixError::ModelLoadError(format!("{name}: {e}")))?;
            let floats: Vec<f32> = b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            ctx.stream.clone_htod(&floats)
                .map_err(|e| InfernixError::BackendError(format!("{name} memcpy: {e}")))
        };

        // Token embedding stays on HOST (dequant one row per token at forward).
        let tok_host = gguf.tensor_bytes("token_embd.weight")
            .map_err(|e| InfernixError::ModelLoadError(format!("token_embd.weight: {e}")))?
            .to_vec();
        let tok_fmt = detect_ffn_format(gguf, "token_embd.weight");
        let tok_row_bytes = if dims.vocab > 0 { tok_host.len() / dims.vocab } else { 0 };
        let output_norm = load_f("output_norm.weight")?;
        let output_head = if gguf.tensors.contains_key("output.weight") {
            Some(load_q("output.weight")?)
        } else { None };

        let n_layer_nextn = arch_variant.n_layer_nextn as usize;
        let n_layer_trunk = dims.n_layer.saturating_sub(n_layer_nextn);

        let mut layers: Vec<Qwen35MoeLayer> = Vec::with_capacity(n_layer_trunk);
        let mut routed: Vec<Qwen35RoutedExperts> = Vec::with_capacity(n_layer_trunk);
        let mut host_bytes: usize = 0;
        for il in 0..n_layer_trunk {
            let is_recr = arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true);
            let p = format!("blk.{il}");

            let attn_norm           = load_f(&format!("{p}.attn_norm.weight"))?;
            let post_attention_norm = load_f(&format!("{p}.post_attention_norm.weight"))?;
            let ffn = if dense_ffn {
                Qwen35Ffn::Dense {
                    gate: load_q(&format!("{p}.ffn_gate.weight"))?,
                    up:   load_q(&format!("{p}.ffn_up.weight"))?,
                    down: load_q(&format!("{p}.ffn_down.weight"))?,
                }
            } else {
                Qwen35Ffn::Moe {
                    ffn_gate_inp:       load_f(&format!("{p}.ffn_gate_inp.weight"))?,
                    ffn_gate_inp_shexp: load_f(&format!("{p}.ffn_gate_inp_shexp.weight"))?,
                    ffn_gate_shexp:     load_q(&format!("{p}.ffn_gate_shexp.weight"))?,
                    ffn_up_shexp:       load_q(&format!("{p}.ffn_up_shexp.weight"))?,
                    ffn_down_shexp:     load_q(&format!("{p}.ffn_down_shexp.weight"))?,
                }
            };

            let variant = if is_recr {
                Qwen35MoeAttnVariant::LinearGdn {
                    wqkv:        load_q(&format!("{p}.attn_qkv.weight"))?,
                    wqkv_gate:   load_q(&format!("{p}.attn_gate.weight"))?,
                    ssm_conv1d:  load_f(&format!("{p}.ssm_conv1d.weight"))?,
                    ssm_dt_bias: load_f(&format!("{p}.ssm_dt.bias"))?,
                    ssm_a:       load_f(&format!("{p}.ssm_a"))?,
                    ssm_beta:    load_q(&format!("{p}.ssm_beta.weight"))?,
                    ssm_alpha:   load_q(&format!("{p}.ssm_alpha.weight"))?,
                    ssm_norm:    load_f(&format!("{p}.ssm_norm.weight"))?,
                    ssm_out:     load_q(&format!("{p}.ssm_out.weight"))?,
                }
            } else {
                Qwen35MoeAttnVariant::Standard {
                    wq:          load_q(&format!("{p}.attn_q.weight"))?,
                    wk:          load_q(&format!("{p}.attn_k.weight"))?,
                    wv:          load_q(&format!("{p}.attn_v.weight"))?,
                    wo:          load_q(&format!("{p}.attn_output.weight"))?,
                    attn_q_norm: load_f(&format!("{p}.attn_q_norm.weight"))?,
                    attn_k_norm: load_f(&format!("{p}.attn_k_norm.weight"))?,
                }
            };

            layers.push(Qwen35MoeLayer { attn_norm, post_attention_norm, variant, ffn });

            // Routed experts → host RAM (CPU-MoE). Dense models have none, and
            // `routed` stays empty — the forward's FFN branch never indexes it.
            if dense_ffn {
                if !quiet && (il % 8 == 0 || il == n_layer_trunk - 1) {
                    eprintln!("[qwen35] loaded layer {il}/{} ({}, dense FFN n_ff={})",
                        n_layer_trunk - 1,
                        if is_recr { "LinearGdn" } else { "Standard" }, dims.n_ff);
                }
                continue;
            }
            let mut gate = Self::load_quant_3d_host(gguf, &format!("{p}.ffn_gate_exps.weight"), dims.n_expert)?;
            let mut up   = Self::load_quant_3d_host(gguf, &format!("{p}.ffn_up_exps.weight"),   dims.n_expert)?;
            let down = Self::load_quant_3d_host(gguf, &format!("{p}.ffn_down_exps.weight"), dims.n_expert)?;
            // Repack Q4_K gate/up into the interleaved 8x8 layout (in place, same
            // size) for the ~2x faster grouped GEMV — the llama.cpp CPU lever.
            // INX_REPACK=0 keeps the per-row path for A/B comparison.
            // Repack needs to mutate the slab in place, so it only applies to
            // owned (`--no-mmap`) copies; mmap'd weights are read-only and stay
            // on the per-row GEMV path (the 8x8 repack gave no end-to-end gain
            // here anyway, so this costs nothing in the default mmap mode).
            if cpu_moe_repack_enabled() {
                for w in [&mut gate, &mut up] {
                    let is_q4k = matches!(w.fmt, FfnFormat::Q4_K);
                    let (rows_w, cols_w, stride_w) = (w.rows, w.cols, w.expert_stride as usize);
                    let ok = is_q4k && match w.data.as_mut_slice() {
                        Some(buf) => crate::cpu_moe::repack_q4k_slab_inplace(
                            buf, dims.n_expert, stride_w, rows_w, cols_w),
                        None => false, // mmap view: cannot repack in place
                    };
                    if ok { w.repacked = true; }
                }
            }
            host_bytes += gate.data.len() + up.data.len() + down.data.len();
            routed.push(Qwen35RoutedExperts { gate, up, down });

            if !quiet && (il % 8 == 0 || il == n_layer_trunk - 1) {
                eprintln!("[{mtag}]   loaded layer {il}/{} ({}) — routed RAM so far {:.2} GB",
                    n_layer_trunk - 1,
                    if is_recr { "LinearGdn" } else { "Standard" },
                    host_bytes as f64 / 1e9);
            }
        }
        ctx.sync().map_err(|e| InfernixError::BackendError(format!("load sync: {e}")))?;

        let mut data = Qwen35MoeData {
            tok_host, tok_fmt, tok_row_bytes,
            output_norm, output_head, layers, routed, dims,
            n_layer_trunk, n_layer_nextn,
            scratch: None,
            super_buf: None,
        };

        // ── Context length / KV sizing ──
        // `requested` is whatever the user asked for (-c) or the GGUF's declared
        // context. The real cap is how much KV fits in VRAM after weights are
        // resident — computed in the auto-fit block below, once kv_f16 is known.
        let gguf_ctx = gguf.context_length();
        let env_ctx  = std::env::var("INFERNIX_CTX_SIZE").ok()
            .and_then(|s| s.parse::<usize>().ok()).filter(|&v| v > 0);
        let ctx_explicit = env_ctx.is_some();
        let mut max_seq_len = env_ctx.unwrap_or(gguf_ctx).max(512);

        // ── Scratch + state buffers ──
        //
        // `big` sizes both the f32 `scratch` buffer AND (below) the Q8_1
        // activation buffer that `gpu_quantize_q8_1` writes into for the mmvq
        // fast paths. It MUST cover every projection's INPUT dimension that
        // reaches gpu_gemv on this arch — otherwise the Q8_1 pre-quant writes
        // past `q8_1_act_buf` and the next kernel launch surfaces
        // CUDA_ERROR_ILLEGAL_ADDRESS (typical bug B symptom).
        //
        // Historical miss (fixed 2026-07-07): `n_ff_shexp` (shared-expert
        // intermediate) and `n_ff_exp` (routed-expert intermediate) were NOT
        // in the max. The shared-expert DOWN projection takes an input of
        // width `n_ff_shexp`, and on Ornith-1.0-35B `n_ff_shexp` can exceed
        // `2 * n_head * head_dim` — so `gpu_quantize_q8_1(input, n_ff_shexp)`
        // overflowed a q8_1_act_buf sized for `2*n_head*head_dim` and
        // produced the reported serve-path illegal access on Ornith.
        // Model-type log for the qwen35moe dedicated path. Ornith-family and
        // Qwen 3.6 family both ship with dense AND MoE parameter variants under
        // the SAME arch name (Ornith 9B/31B dense, 35B/397B MoE; Qwen 3.6 27B
        // dense, 35B MoE). The dedicated constructor still runs the standard-
        // attn / DeltaNet / MoE split, but the MoE-scratch allocations further
        // down only kick in when `dims.n_expert > 0`. We log the classification
        // once so `[model-type]` shows up in bench for both loader paths.
        if std::env::var("INFERNIX_KERNEL_QUIET").is_err() {
            let mtype = if dims.n_expert > 0 { "Hybrid-DeltaNet-MoE" } else { "Hybrid-DeltaNet-Dense" };
            let n_recr = arch_variant.is_recr_per_layer.iter().filter(|&&b| b).count();
            // `full_attn_interval` reports the real value from ArchVariant. It
            // previously printed `n_expert.min(4)`, which happened to read "4"
            // on the 35B and so looked correct while carrying no information.
            eprintln!(
                "[model-type] {} (qwen35 path — n_expert={} n_expert_used={} \
                 full_attn_interval={} layers={}gdn/{}std)",
                mtype, dims.n_expert, dims.n_expert_used,
                arch_variant.full_attn_interval,
                n_recr, arch_variant.is_recr_per_layer.len() - n_recr
            );
        }
        let n_embd = dims.n_embd;
        let big = dims.conv_dim
            .max(n_embd)
            .max(dims.value_dim)
            .max(dims.n_head * dims.head_dim * 2)
            .max(dims.n_ff)
            .max(dims.n_ff_shexp)
            .max(dims.n_ff_exp);
        let embed_buf  = ctx.alloc_f32(n_embd).map_err(InfernixError::BackendError)?;
        let hidden_buf = ctx.alloc_f32(n_embd).map_err(InfernixError::BackendError)?;
        let scratch    = ctx.alloc_f32(big).map_err(InfernixError::BackendError)?;
        let logits_buf = ctx.alloc_f32(dims.vocab).map_err(InfernixError::BackendError)?;
        let q_buf      = ctx.alloc_f32(dims.n_head * dims.head_dim * 2).map_err(InfernixError::BackendError)?;
        let k_buf      = ctx.alloc_f32(dims.kv_dim.max(dims.key_dim)).map_err(InfernixError::BackendError)?;
        let v_buf      = ctx.alloc_f32(dims.kv_dim.max(dims.value_dim)).map_err(InfernixError::BackendError)?;
        let gate_buf   = ctx.alloc_f32(dims.n_ff_shexp.max(dims.n_ff).max(dims.value_dim)).map_err(InfernixError::BackendError)?;
        let up_buf     = ctx.alloc_f32(dims.n_ff_shexp.max(dims.n_ff).max(dims.value_dim)).map_err(InfernixError::BackendError)?;
        // Unused-in-qwen35moe spec-decode scratch — 1-elem stubs.
        let hidden_buf_t1 = ctx.alloc_f32(1).map_err(InfernixError::BackendError)?;
        let scratch_n2    = ctx.alloc_f32(1).map_err(InfernixError::BackendError)?;
        let gate_buf_n2   = ctx.alloc_f32(1).map_err(InfernixError::BackendError)?;

        let q8_1_cols = ((big + 31) / 32) * 32;
        let q8_1_bytes = (q8_1_cols / 32) * 36 * PREFILL_MAX_N.max(2); // batched-prefill mmvq columns
        let q8_1_act_buf = std::cell::UnsafeCell::new(
            ctx.alloc_u8(q8_1_bytes).map_err(InfernixError::BackendError)?
        );
        let pos_buf         = ctx.alloc_i32(1).map_err(InfernixError::BackendError)?;
        let argmax_out_buf  = ctx.alloc_i32(1).map_err(InfernixError::BackendError)?;
        let argmax_part_val = ctx.alloc_f32(ARGMAX_NPARTS).map_err(InfernixError::BackendError)?;
        let argmax_part_idx = ctx.alloc_i32(ARGMAX_NPARTS).map_err(InfernixError::BackendError)?;

        // MoE router scratch (expert weights are on host; only router + ids/weights on GPU).
        let moe_logits_buf = Some(ctx.alloc_f32(dims.n_expert).map_err(InfernixError::BackendError)?);
        let moe_ids_buf    = Some(ctx.alloc_i32(dims.n_expert_used).map_err(InfernixError::BackendError)?);
        let moe_w_buf      = Some(ctx.alloc_f32(dims.n_expert_used).map_err(InfernixError::BackendError)?);
        let moe_eout_buf   = Some(ctx.alloc_f32(n_embd).map_err(InfernixError::BackendError)?);
        let moe_acc_buf    = Some(ctx.alloc_f32(n_embd).map_err(InfernixError::BackendError)?);

        // ── Per-layer recurrent state (LinearGdn) + KV cache (Standard) ──
        // Only the 10 Standard (softmax-attn) layers hold a context-scaling KV
        // cache; the 30 LinearGdn layers carry a fixed-size recurrent state. At
        // full context (262144) f32 KV = 10.7 GB (OOM on 8 GB); f16 KV = 5.37 GB
        // (fits, ~6.7 GB headroom). Default to f16 (the run flag default), with
        // an f32 escape hatch via `--cache-type-k f32`. q4_0/q8_0 KV is not yet
        // wired for this arch, so a quant request also falls back to f16.
        let mut kv_f16 = {
            let f16_req = std::env::var("INFERNIX_KV_F16").ok()
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
            let quant_req = std::env::var("INFERNIX_KV_QUANT_K").is_ok()
                || std::env::var("INFERNIX_KV_QUANT_V").is_ok();
            f16_req || quant_req
        };
        // SWA models: the windowed attention path needs a host-side kv_len
        // argument, which only the f32 decode kernel has. Force the f32 KV
        // cache so sliding-window layers stay CORRECT (the f16/quant graph
        // kernels would silently attend the full context — wrong output).
        if kv_f16 && arch_variant.sliding_window > 0 {
            kv_f16 = false;
            eprintln!("[kv] sliding-window arch: KV quant/f16 disabled — \
                windowed attention requires the f32 decode path");
        }

        // ── Auto-fit: clamp the KV cache to what actually fits in VRAM ──
        // The GGUF declares context_length = 262144, but only the standard
        // (softmax-attn) layers hold a position-indexed KV cache, and on an 8 GB
        // card the full-context f16 cache (~5.4 GB) leaves no room. Rather than
        // OOM at the alloc loop (or silently truncate generation), query free
        // VRAM now (weights are already resident) and clamp max_seq_len to the
        // largest context that fits with a safety margin. One driver call at
        // load time — zero hot-path cost.
        let n_std_layers = (0..n_layer_trunk)
            .filter(|&il| !arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true))
            .count();
        // INT8 KV. Read here, before the budget is computed, because the budget
        // IS the point of it — planning against f16 bytes and then allocating
        // int8 would refuse contexts that fit perfectly well.
        let kv_q8 = std::env::var("INFERNIX_KV_Q8").as_deref() == Ok("1");
        // bytes per position = std layers x (K+V) x element size, plus, for
        // int8, one f16 scale per kv_head per side.
        let kv_q4 = std::env::var("INFERNIX_KV_Q4").as_deref() == Ok("1");
        let bytes_per_pos = if kv_q4 {
            n_std_layers.max(1) * (dims.kv_dim + 4 * dims.n_head_kv)
        } else if kv_q8 {
            n_std_layers.max(1) * (2 * dims.kv_dim + 4 * dims.n_head_kv)
        } else {
            let kv_byte = if kv_f16 { 2usize } else { 4usize };
            n_std_layers.max(1) * dims.kv_dim * 2 * kv_byte
        };
        if bytes_per_pos > 0 {
            match ctx.mem_get_info() {
                Ok((free, total)) => {
                    // Headroom for per-token scratch, f16 KV stubs, graph
                    // workspace, CUDA context growth, allocator slack.
                    //   INFERNIX_GPU_MEM_UTIL (0..1): headroom = (1-util)*total
                    //   unset: 768 MB floor (historical default).
                    // Same read used in the generic dense loader — added for
                    // qwen35moe here 2026-07-07.
                    let util: f32 = std::env::var("INFERNIX_GPU_MEM_UTIL")
                        .ok().and_then(|v| v.parse().ok())
                        .filter(|v: &f32| *v > 0.0 && *v <= 1.0).unwrap_or(0.0);
                    let headroom = if util > 0.0 {
                        ((1.0 - util) as f64 * total as f64) as usize
                    } else {
                        768 * 1024 * 1024
                    };
                    let usable = free.saturating_sub(headroom);
                    let max_fit_pos = (usable / bytes_per_pos).max(512);
                    if max_seq_len > max_fit_pos && !ctx_explicit {
                        // Auto-clamp ONLY when the user did NOT pin -c/-ctx-size.
                        // When the user gave an explicit -c we honor it and let
                        // the KV alloc OOM cleanly if VRAM truly can't hold it
                        // — better a loud error than silently generating with a
                        // different context than requested. Matches llama.cpp
                        // (`-c N` is a hard number, not a hint).
                        let kv_gb = (max_fit_pos * bytes_per_pos) as f64 / 1e9;
                        eprintln!(
                            "[{mtag}] auto-fit: requested ctx {} exceeds VRAM budget \
                             (free {:.2} GB / total {:.2} GB); clamping to ctx={} \
                             ({} std layers, {:.2} GB KV {})",
                            max_seq_len,
                            free as f64 / 1e9,
                            total as f64 / 1e9,
                            max_fit_pos,
                            n_std_layers,
                            kv_gb,
                            if kv_q4 { "int4" } else if kv_q8 { "int8" } else if kv_f16 { "f16" } else { "f32" },
                        );
                        max_seq_len = max_fit_pos;
                    } else if max_seq_len > max_fit_pos && ctx_explicit {
                        // Explicit -c that doesn't fit the auto-fit budget.
                        // Warn but do NOT clamp — user asked, user gets.
                        let need_gb = (max_seq_len * bytes_per_pos) as f64 / 1e9;
                        eprintln!(
                            "[{mtag}] auto-fit: -c {} needs {:.2} GB KV {} but only \
                             {:.2} GB of {:.2} GB is free AFTER the model weights \
                             ({:.2} GB already resident). Budget fits {} tokens. \
                             exceeds the safety budget — if it OOMs use -c {} or lower, \
                             or raise --gpu-memory-utilization.",
                            max_seq_len,
                            need_gb,
                            if kv_q4 { "int4" } else if kv_q8 { "int8" } else if kv_f16 { "f16" } else { "f32" },
                            free as f64 / 1e9,
                            total as f64 / 1e9,
                            total.saturating_sub(free) as f64 / 1e9,
                            max_fit_pos,
                            max_fit_pos,
                        );
                    } else {
                        let kv_gb = (max_seq_len * bytes_per_pos) as f64 / 1e9;
                        eprintln!(
                            "[{mtag}] auto-fit: ctx={}{} fits (free {:.2} GB, KV {:.2} GB {})",
                            max_seq_len,
                            if ctx_explicit { " (-c)" } else { " (gguf)" },
                            free as f64 / 1e9,
                            kv_gb,
                            if kv_q4 { "int4" } else if kv_q8 { "int8" } else if kv_f16 { "f16" } else { "f32" },
                        );
                    }
                }
                Err(e) => {
                    // Query failed — don't gamble on an OOM. Cap at a safe default
                    // when the user didn't pin an explicit -c; honor explicit -c.
                    eprintln!("[{mtag}] auto-fit: VRAM query failed ({e}); \
                               keeping requested ctx={max_seq_len}");
                }
            }
        }

        if kv_f16 {
            // Load the f16 store/decode kernel modules upfront (NVRTC), so the
            // per-token Standard-layer dispatch never pays the JIT cost.
            if !ctx.has_module("graph_cache_f16") {
                ctx.load_ptx("graph_cache_f16", infernix_tensor::cuda::GRAPH_STORE_CACHE_F16_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_cache_f16: {e}")))?;
            }
            if !ctx.has_module("graph_attn_f16") {
                ctx.load_ptx("graph_attn_f16", infernix_tensor::cuda::GRAPH_ATTN_DECODE_F16_KERNEL)
                    .map_err(|e| InfernixError::BackendError(format!("graph_attn_f16: {e}")))?;
            }
        }
        // int4 shares the module with int8 — both live in KV_Q8_KERNEL.
        if (kv_q8 || kv_q4) && !ctx.has_module("kv_q8") {
            ctx.load_ptx("kv_q8", infernix_tensor::cuda::KV_Q8_KERNEL)
                .map_err(|e| InfernixError::BackendError(format!("kv_q8: {e}")))?;
        }
        let conv_elems = dims.conv_dim * (dims.d_conv - 1);              // 8192*3
        let ssm_elems  = dims.head_k_dim * dims.head_k_dim * dims.n_v_heads; // 128*128*32
        let kv_per_layer = max_seq_len * dims.kv_dim;
        let kv_scales_per_layer = max_seq_len * dims.n_head_kv;
        let mut k_cache_q4: Vec<CudaSlice<u8>> = Vec::with_capacity(n_layer_trunk);
        let mut v_cache_q4: Vec<CudaSlice<u8>> = Vec::with_capacity(n_layer_trunk);
        let mut k_cache_q8: Vec<CudaSlice<i8>> = Vec::with_capacity(n_layer_trunk);
        let mut v_cache_q8: Vec<CudaSlice<i8>> = Vec::with_capacity(n_layer_trunk);
        let mut k_scale_q8: Vec<CudaSlice<half::f16>> = Vec::with_capacity(n_layer_trunk);
        let mut v_scale_q8: Vec<CudaSlice<half::f16>> = Vec::with_capacity(n_layer_trunk);
        let mut conv_state: Vec<CudaSlice<f32>> = Vec::with_capacity(n_layer_trunk);
        let mut ssm_state:  Vec<CudaSlice<f32>> = Vec::with_capacity(n_layer_trunk);
        let mut k_cache: Vec<CudaSlice<f32>> = Vec::with_capacity(n_layer_trunk);
        let mut v_cache: Vec<CudaSlice<f32>> = Vec::with_capacity(n_layer_trunk);
        let mut k_cache_f16: Vec<CudaSlice<half::f16>> = Vec::with_capacity(n_layer_trunk);
        let mut v_cache_f16: Vec<CudaSlice<half::f16>> = Vec::with_capacity(n_layer_trunk);
        for il in 0..n_layer_trunk {
            let is_recr = arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true);
            // INT8 KV allocation, parallel to the f16/f32 vecs so per-layer
            // indexing stays aligned. Recurrent layers get 1-element stubs for
            // the same reason the other two vecs do.
            {
                let live = !is_recr;
                let (q8_elems, s_elems) = if kv_q8 && live {
                    (kv_per_layer, kv_scales_per_layer)
                } else if kv_q4 && live { (1, kv_scales_per_layer) } else { (1, 1) };
                k_cache_q8.push(ctx.alloc_i8(q8_elems).map_err(InfernixError::BackendError)?);
                v_cache_q8.push(ctx.alloc_i8(q8_elems).map_err(InfernixError::BackendError)?);
                k_scale_q8.push(ctx.alloc_f16(s_elems).map_err(InfernixError::BackendError)?);
                v_scale_q8.push(ctx.alloc_f16(s_elems).map_err(InfernixError::BackendError)?);
                // Two values per byte.
                let q4_bytes = if kv_q4 && live { kv_per_layer / 2 } else { 1 };
                k_cache_q4.push(ctx.alloc_u8(q4_bytes).map_err(InfernixError::BackendError)?);
                v_cache_q4.push(ctx.alloc_u8(q4_bytes).map_err(InfernixError::BackendError)?);
            }
            if is_recr {
                conv_state.push(ctx.alloc_f32(conv_elems).map_err(InfernixError::BackendError)?);
                ssm_state.push(ctx.alloc_f32(ssm_elems).map_err(InfernixError::BackendError)?);
                // Recurrent layers carry no KV cache — keep 1-elem stubs in BOTH
                // vecs so per-layer indexing stays aligned for either path.
                k_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                v_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                k_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                    .map_err(|e| InfernixError::BackendError(format!("kv_f16 stub: {e}")))?);
                v_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                    .map_err(|e| InfernixError::BackendError(format!("kv_f16 stub: {e}")))?);
            } else {
                conv_state.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                ssm_state.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                if kv_q8 || kv_q4 {
                    // INT8/INT4 owns the cache for this layer; the f16 and f32 vecs
                    // get stubs. Allocating a real buffer in any of the other
                    // two here would silently double (or triple) the KV
                    // footprint — the exact thing this mode exists to shrink.
                    k_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                    v_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                    k_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv stub: {e}")))?);
                    v_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv stub: {e}")))?);
                } else if kv_f16 {
                    k_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                    v_cache.push(ctx.alloc_f32(1).map_err(InfernixError::BackendError)?);
                    k_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(kv_per_layer)
                        .map_err(|e| InfernixError::BackendError(format!("kv_f16 alloc: {e}")))?);
                    v_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(kv_per_layer)
                        .map_err(|e| InfernixError::BackendError(format!("kv_f16 alloc: {e}")))?);
                } else {
                    k_cache.push(ctx.alloc_f32(kv_per_layer).map_err(InfernixError::BackendError)?);
                    v_cache.push(ctx.alloc_f32(kv_per_layer).map_err(InfernixError::BackendError)?);
                    k_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_f16 stub: {e}")))?);
                    v_cache_f16.push(ctx.stream.alloc_zeros::<half::f16>(1)
                        .map_err(|e| InfernixError::BackendError(format!("kv_f16 stub: {e}")))?);
                }
            }
        }

        // Stub global weights — the qwen35moe forward never reads these (it uses
        // `Qwen35MoeData` instead). 1-elem f16/f32 keeps the struct valid.
        let embed_tokens = ctx.host_to_device_f16(&[half::f16::ZERO]).map_err(InfernixError::BackendError)?;
        let lm_head      = ctx.host_to_device_f16(&[half::f16::ZERO]).map_err(InfernixError::BackendError)?;
        let norm         = ctx.alloc_f32(1).map_err(InfernixError::BackendError)?;

        let spec = ModelSpec {
            architecture: "qwen35moe".to_string(),
            num_layers: n_layer_trunk,
            hidden_size: n_embd,
            intermediate_size: dims.n_ff_exp,
            num_heads: dims.n_head,
            num_kv_heads: dims.n_head_kv,
            head_dim: dims.head_dim,
            vocab_size: dims.vocab,
            context_length: gguf_ctx,
            rope_theta: dims.rope_freq_base,
            num_experts: dims.n_expert,
            num_active_experts: dims.n_expert_used,
            rms_norm_eps: dims.rms_eps,
            ..Default::default()
        };

        let n_std  = arch_variant.is_recr_per_layer.iter().filter(|&&b| !b).count();
        let n_lin  = n_layer_trunk - n_std;
        if !quiet {
            let recur_mb = (n_lin * (conv_elems + ssm_elems) * 4) as f64 / 1e6;
            // Report the size and dtype ACTUALLY allocated. This computed from
            // `kv_f16` alone, so with int8 on it printed the f16 figure under
            // the label "f16" for a cache that was neither — a wrong number
            // beside a wrong name. `bytes_per_pos` is the same quantity the
            // auto-fit budget used, so the two lines can no longer disagree.
            let kv_mb   = (max_seq_len * bytes_per_pos) as f64 / 1e6;
            let kv_name = if kv_q4 { "int4" } else if kv_q8 { "int8" } else if kv_f16 { "f16" } else { "f32" };
            eprintln!("[{mtag}] L1 OK — {} trunk layers ({} LinearGdn + {} Standard), \
                       routed RAM {:.2} GB, recurrent state {:.1} MB, KV cache {:.1} MB {} (ctx={})",
                n_layer_trunk, n_lin, n_std, host_bytes as f64 / 1e9, recur_mb, kv_mb,
                kv_name, max_seq_len);
        }

        // ── Forward scratch (Qwen35Scratch) ──
        {
            let af = |n: usize| ctx.alloc_f32(n).map_err(InfernixError::BackendError);
            let hd_h2 = dims.head_dim * dims.n_head * 2;
            let hd_h  = dims.head_dim * dims.n_head;
            let rope_sections = ctx.host_to_device_i32(&arch_variant.rope_sections)
                .map_err(InfernixError::BackendError)?;
            let pos4 = ctx.alloc_i32(4).map_err(InfernixError::BackendError)?;
            let qscratch = Qwen35Scratch {
                rope_sections, pos4,
                s_normed:     af(n_embd)?,
                s_qkv:        af(dims.conv_dim)?,
                s_z:          af(dims.value_dim)?,
                s_beta:       af(dims.n_v_heads)?,
                s_g:          af(dims.n_v_heads)?,
                s_xc:         af(dims.conv_dim)?,
                s_gdn_out:    af(dims.value_dim)?,
                s_proj:       af(n_embd)?,
                s_qg:         af(hd_h2)?,
                s_q:          af(hd_h)?,
                s_gate:       af(hd_h)?,
                s_k:          af(dims.kv_dim)?,
                s_v:          af(dims.kv_dim)?,
                s_attn:       af(hd_h)?,
                s_normed_ffn: af(n_embd)?,
                s_shexp:      af(n_embd)?,
                // Wide enough for whichever FFN this model has: the dense
                // gate/up write `n_ff` (9B: 12288), the shared expert writes
                // `n_ff_shexp` (35B: 512). Exactly one is non-zero.
                s_ff_gate:    af(dims.n_ff_shexp.max(dims.n_ff))?,
                s_ff_up:      af(dims.n_ff_shexp.max(dims.n_ff))?,
                s_scalar:     af(1)?,
                embed_host:   vec![0.0f32; n_embd],
                batch:        None,
            };
            data.scratch = Some(Box::new(qscratch));
        }

        // N-token prefill buffers. Only for dense-FFN members: the routed-MoE
        // FFN runs its experts on the host, so batching its projections would
        // amortize nothing. ~1.6 MB at N=8 on the 9B, allocated once.
        if dims.n_ff > 0 || dims.n_expert > 0 {
            let n = PREFILL_MAX_N;
            let af = |k: usize| ctx.alloc_f32(n * k).map_err(InfernixError::BackendError);
            let hd_h2 = dims.head_dim * dims.n_head * 2;
            let batch = Qwen35Batch {
                max_n: n,
                pos:     ctx.alloc_i32(n).map_err(InfernixError::BackendError)?,
                hidden:  af(n_embd)?,
                norm:    af(n_embd)?,
                proj:    af(n_embd)?,
                // Shared by the two attention variants — GDN writes conv_dim,
                // Standard writes the interleaved Q+gate. Size to the larger.
                wide:    af(dims.conv_dim.max(hd_h2))?,
                zbuf:    af(dims.value_dim.max(dims.head_dim * dims.n_head))?,
                kbuf:    af(dims.kv_dim)?,
                vbuf:    af(dims.kv_dim)?,
                beta:    af(dims.n_v_heads.max(1))?,
                gbuf:    af(dims.n_v_heads.max(1))?,
                ff_gate: af(dims.n_ff.max(dims.n_ff_shexp))?,
                ff_up:   af(dims.n_ff.max(dims.n_ff_shexp))?,
            };
            if let Some(ref mut sc) = data.scratch { sc.batch = Some(Box::new(batch)); }
        }

        // ── GPU expert cache (`INX_GPUEXPERT=1`) — AFTER weights + KV so the
        // free-VRAM query is real. None (disabled / policy miss) → forward
        // keeps the original CPU-MoE path, zero behavior change.
        let gpu_expert_cache = if data.routed.is_empty() {
            None
        } else {
            let triples: Vec<(&HostQWeight3D, &HostQWeight3D, &HostQWeight3D)> =
                data.routed.iter().map(|r| (&r.gate, &r.up, &r.down)).collect();
            maybe_init_gpu_expert_cache(&ctx, &triples, data.dims.n_expert_used)?
        };

        Ok(Self {
            verify_snap: None, verify_snap_depth: 0,
            verify_all_logits: false, verify_logits: None,
            cache_tokens: Vec::new(), cache_snap: None,
            cache_snap_prompt: None, cache_prompt_len: 0,
            prefix_cache_disabled: false,
            ctx,
            gpu_expert_cache,
            mtp: None,
            mtp_verify_enabled: std::env::var("INFERNIX_MTP_VERIFY").map(|v| v != "0").unwrap_or(true),
            mtp_stats_accepted: 0, mtp_stats_drafted: 0,
            mtp_warm_capture: Vec::new(), mtp_warm_pos0: 0,
            mtp_gate_window: Vec::new(), mtp_gate_paused: false,
            embed_tokens, lm_head, lm_head_q50: None,
            lm_head_rows: 0, lm_head_cols: 0, lm_head_blocks: 0,
            norm, output_norm_bias: None, pos_embd: None, layers: Vec::new(),
            embed_buf, hidden_buf, scratch, logits_buf, q_buf, k_buf, v_buf, gate_buf, up_buf,
            hidden_buf_t1, scratch_n2, gate_buf_n2,
            prefill_batch: None,
            paged_kv: None,
            kv_q8,
            kv_q4, k_cache_q4, v_cache_q4,
            k_cache_q8, v_cache_q8, k_scale_q8, v_scale_q8,
            q8_1_act_buf,
            pos_buf, argmax_out_buf, argmax_part_val, argmax_part_idx,
            moe_logits_buf, moe_ids_buf, moe_w_buf, moe_eout_buf, moe_acc_buf,
            conv_state, ssm_state,
            mamba_xin_buf: None, mamba_zx_buf: None, mamba_xc_buf: None,
            mamba_y_buf: None, mamba_o_buf: None, mamba_xdb_buf: None,
            k_cache, v_cache,
            k_cache_f16, v_cache_f16,
            kv_f16, kv_dim: dims.kv_dim, max_seq_len,
            spec, total_tokens: 0, total_time_ms: 0.0,
            flags: EngineFlags::default(), debug: false,
            arch_variant,
            qwen35moe: Some(Box::new(data)),
            qwen_token: 0,
            decode_graph: None, graph_captured: false,
        })
    }

    /// **qwen35moe forward** (Gated DeltaNet hybrid). One token at `pos`:
    /// host-dequant embedding → per-layer (LinearGdn | Standard) attn + MoE FFN
    /// → final norm → lm_head. Recurrent state (conv/ssm) and the standard-attn
    /// KV cache advance one step per call, so prefill calls this N times.
    ///
    /// Owns its own embedding (the token table is host-resident, dequantized one
    /// row per token), so the entry points set `self.qwen_token` and skip
    /// `run_gpu_embedding` before dispatching here through `forward`.
    #[cfg(feature = "cuda")]
    fn forward_qwen35moe(&mut self, pos: usize) -> Result<()> {
        // Paged bookkeeping MUST happen here too, not only in the public
        // `qwen35_prologue`.
        //
        // This is the per-token entry, and it is what PREFILL uses on any model
        // the batched chunker rejects — every routed-MoE member of the family.
        // Without this call prefill ran with an all-zero block table, so
        // slot(j) collapsed to `j % block_size`; decode then went through
        // `qwen35_prologue`, allocated a real block, and read from wherever that
        // block landed. The prompt's KV was silently abandoned.
        //
        // It hid because an identity allocation maps logical block 0 to physical
        // 0, making the zero-table and the real table agree by coincidence —
        // the same false pass as an identity block table, one level up. Only a
        // non-identity allocation on a model that takes the per-token prefill
        // path (Ornith-1.0-35B) exposes it.
        self.paged_prepare(pos)?;
        // Take the model data out so the borrow checker sees it as disjoint from
        // `self` (whose recurrent state vecs + gpu methods we also need). Always
        // put it back before returning, even on error.
        let mut data = match self.qwen35moe.take() {
            Some(d) => d,
            None => return Err(InfernixError::BackendError(
                "forward_qwen35moe: qwen35moe data missing".into())),
        };
        let r = self.qwen35_prologue_impl(pos, &mut data)
            .and_then(|_| self.forward_qwen35moe_impl(pos, &mut data));
        self.qwen35moe = Some(data);
        r
    }

    /// Paged-KV bookkeeping for a forward that will write position `pos`.
    ///
    /// Kept out of `qwen35_prologue_impl` because it needs `&mut self` while
    /// that function holds `&mut Qwen35MoeData`, and because it applies to every
    /// arch, not just this one.
    #[cfg(feature = "cuda")]
    fn paged_prepare(&mut self, pos: usize) -> Result<()> {
        if self.paged_kv.is_none() { return Ok(()); }
        // A forward at position 0 is a new sequence: hand the old blocks back
        // before asking for new ones, or a second request would leak the first
        // request's blocks and eventually exhaust the pool.
        if pos == 0 { self.paged_reset(); }
        self.paged_ensure_capacity(pos + 1)
    }

    /// Host-side preamble for one qwen35 step: everything that touches the CPU
    /// or branches on `pos` in Rust, hoisted out of the GPU body so the body can
    /// be captured into a CUDA graph.
    ///
    /// Three things live here and nowhere else:
    ///   1. the token-embedding row, dequantized on the host (the table is host
    ///      resident — at vocab 248320 x 4096 a GPU copy would cost most of the
    ///      free VRAM on an 8 GB card) and staged into `embed_buf`;
    ///   2. the position uploads (`pos_buf`, `pos4`), which every position
    ///      dependent kernel reads from device memory so that a captured graph
    ///      stays valid as `pos` advances;
    ///   3. the pos-0 recurrent-state reset, which is a host branch on `pos`.
    ///
    /// Mirrors the generic path, where `run_gpu_embedding` writes `embed_buf`
    /// before the graph and `forward_decode` opens with a device-to-device copy.
    #[cfg(feature = "cuda")]
    pub fn qwen35_prologue(&mut self, token: u32, pos: usize) -> Result<()> {
        self.qwen_token = token;
        self.paged_prepare(pos)?;
        let mut data = match self.qwen35moe.take() {
            Some(d) => d,
            None => return Err(InfernixError::BackendError(
                "qwen35_prologue: qwen35moe data missing".into())),
        };
        let r = self.qwen35_prologue_impl(pos, &mut data);
        self.qwen35moe = Some(data);
        r
    }

    #[cfg(feature = "cuda")]
    fn qwen35_prologue_impl(&mut self, pos: usize, data: &mut Qwen35MoeData) -> Result<()> {
        let dims = data.dims;
        let n_embd = dims.n_embd;
        let token = self.qwen_token as usize;

        // ── Embedding (host dequant of one token row → embed_buf) ──
        if data.tok_row_bytes == 0 || (token + 1) * data.tok_row_bytes > data.tok_host.len() {
            return Err(InfernixError::BackendError(format!(
                "qwen35moe embedding: token {token} out of range \
                 (row_bytes={}, table_bytes={})", data.tok_row_bytes, data.tok_host.len())));
        }
        let row = token * data.tok_row_bytes;
        // Dequant the single token-embedding row into the reused host scratch
        // (Qwen35Scratch::embed_host) so the per-token forward allocates nothing
        // here — important on the prefill hot path where this runs every token.
        {
            let sc = data.scratch.as_mut().ok_or_else(|| InfernixError::BackendError(
                "qwen35moe: scratch missing (embed)".into()))?;
            Self::dequant_to_f32_into(
                &data.tok_host[row..row + data.tok_row_bytes],
                &mut sc.embed_host, n_embd, data.tok_fmt);
            if dbg_embed() && pos == 0 {
                let e = &sc.embed_host; let n = e.len();
                let s: f64 = e.iter().map(|&v| v as f64).sum();
                eprintln!("  [DUMP3] embed(tok={}) [{:.4}, {:.4}, {:.4}, ..., {:.4}, {:.4}, {:.4}] sum={:.6} fmt={:?}",
                    token, e[0], e[1], e[2], e[n-3], e[n-2], e[n-1], s, data.tok_fmt);
            }
            self.ctx.memcpy_htod_f32(&sc.embed_host, &mut self.embed_buf)
                .map_err(|e| InfernixError::BackendError(format!("qwen35moe embed h2d: {e}")))?;
        }

        // ── pos (4-stream IM-RoPE position; text-only → all four equal) ──
        let pos4_host = [pos as i32; 4];
        {
            let sc = data.scratch.as_mut().ok_or_else(|| InfernixError::BackendError(
                "qwen35moe: scratch missing".into()))?;
            self.ctx.memcpy_htod_i32(&pos4_host, &mut sc.pos4)
                .map_err(|e| InfernixError::BackendError(format!("qwen35moe pos4 h2d: {e}")))?;
        }
        // Unconditional, both KV formats. It used to be gated on `kv_f16` because
        // only the f16 store/attention kernels read the position from the device;
        // the f32 pair took `pos` as a host-computed launch argument, which is
        // exactly what made the body uncapturable. Both now read `pos_buf`.
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(format!("qwen35moe pos h2d: {e}")))?;

        // ── New sequence → clear recurrent state (LinearGdn layers only) ──
        // A host branch on `pos`, so it cannot sit inside the captured body.
        // Capture only ever happens at pos >= 2, so the reset is never part of
        // the steady-state graph anyway.
        if pos == 0 {
            for il in 0..data.n_layer_trunk {
                let is_recr = self.arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true);
                if is_recr {
                    self.ctx.stream.memset_zeros(&mut self.conv_state[il])
                        .map_err(|e| InfernixError::BackendError(format!("memset conv_state: {e}")))?;
                    self.ctx.stream.memset_zeros(&mut self.ssm_state[il])
                        .map_err(|e| InfernixError::BackendError(format!("memset ssm_state: {e}")))?;
                }
            }
        }
        Ok(())
    }

    /// GPU-only body of one qwen35 step. Assumes `qwen35_prologue` already
    /// staged `embed_buf`, `pos_buf` and `pos4`. Safe to call inside a CUDA
    /// graph capture when `qwen35_graph_eligible()` says so.
    #[cfg(feature = "cuda")]
    fn forward_qwen35moe_body(&mut self, pos: usize) -> Result<()> {
        let mut data = match self.qwen35moe.take() {
            Some(d) => d,
            None => return Err(InfernixError::BackendError(
                "forward_qwen35moe_body: qwen35moe data missing".into())),
        };
        let r = self.forward_qwen35moe_impl(pos, &mut data);
        self.qwen35moe = Some(data);
        r
    }

    /// Whether the N-token batched prefill path can run on this model.
    ///
    /// Requires dense FFN (routed experts run on the host, so batching their
    /// projections amortizes nothing), the N-wide scratch, and every projection
    /// in a format the `gemv_*_mmvq_ncols_f32` family implements with a
    /// block-aligned inner dimension. MITM/dump force the per-token path: the
    /// observability hooks live in the single-token forward, and a batched pass
    /// folds many positions into one launch, which is not what a per-position
    /// dump is meant to show.
    #[cfg(feature = "cuda")]
    pub fn qwen35_prefill_eligible(&self) -> bool {
        self.qwen35_prefill_reject_reason().is_none()
    }

    /// First reason the batched prefill is unavailable, or `None`. Split out so
    /// "why is my prompt still slow" has a printable answer under
    /// `INFERNIX_DEBUG_TOKENS` instead of requiring a bisect.
    #[cfg(feature = "cuda")]
    fn qwen35_prefill_reject_reason(&self) -> Option<String> {
        let Some(ref d) = self.qwen35moe else { return Some("not a qwen35 model".into()) };
        if std::env::var("INFERNIX_NO_QWEN_PREFILL_BATCH").is_ok() {
            return Some("INFERNIX_NO_QWEN_PREFILL_BATCH set".into());
        }
        if crate::mitm::dump_enabled() || crate::mitm::enabled() {
            return Some("MITM/activation dump armed — per-token path is the observable one".into());
        }
        // Routed MoE is ALLOWED now. Only the expert FFN is host-resident; the
        // GDN and attention projections and the shared expert are on GPU and
        // amortize across the chunk like any dense model. Rejecting the whole
        // model because part of one sub-block cannot batch is what pinned 35B
        // prefill to decode speed.
        match d.scratch.as_ref() {
            None => return Some("scratch missing".into()),
            Some(sc) if sc.batch.is_none() => return Some("N-token batch scratch not allocated".into()),
            _ => {}
        }
        // Every weight the batched path pushes through `ncols_gemm` must have an
        // N-column kernel AND a block-aligned inner dimension. Checking here
        // rather than at the call site means a mismatch degrades to the
        // per-token path instead of erroring mid-prompt.
        let ok = |w: &QWeight| ncols_capable(w.fmt, w.cols);
        for (il, l) in d.layers.iter().enumerate() {
            let _ = il;
            match &l.variant {
                Qwen35MoeAttnVariant::LinearGdn {
                    wqkv, wqkv_gate, ssm_beta, ssm_alpha, ssm_out, ..
                } => {
                    if !(ok(wqkv) && ok(wqkv_gate) && ok(ssm_beta) && ok(ssm_alpha) && ok(ssm_out)) {
                        return Some("GDN projection format has no ncols kernel".into());
                    }
                }
                Qwen35MoeAttnVariant::Standard { wq, wk, wv, wo, .. } => {
                    if !(ok(wq) && ok(wk) && ok(wv) && ok(wo)) {
                        return Some("standard-attn projection format has no ncols kernel".into());
                    }
                }
            }
            match &l.ffn {
                Qwen35Ffn::Dense { gate, up, down } => {
                    if !(ok(gate) && ok(up) && ok(down)) {
                        return Some("dense FFN format has no ncols kernel".into());
                    }
                }
                // MoE FFN is handled per column inside the chunker.
                Qwen35Ffn::Moe { .. } => {}
            }
        }
        None
    }

    /// N-token batched prefill for qwen35.
    ///
    /// The split is between work whose cost is WEIGHT traffic and work whose
    /// cost is STATE traffic. Every projection is a weight read of tens of MB
    /// and is batched across all N columns, so the weight is fetched once per
    /// chunk instead of once per token. Everything sequential — the causal
    /// conv1d, the Gated-DeltaNet recurrence, RoPE, the KV store and attention —
    /// stays per-token, because each of those genuinely depends on the previous
    /// position and together they touch only kilobytes of state.
    ///
    /// The sequential sections reuse the single-token kernels verbatim by
    /// copying one column into the existing per-token scratch and the result
    /// back out. Those copies are 16-32 KB each, far below the tens of MB the
    /// batching saves, and the alternative — a view-taking variant of each of
    /// the twelve kernels involved — would be twelve new chances to get an
    /// index wrong on a path where wrong is silent.
    #[cfg(feature = "cuda")]
    fn forward_qwen35_prefill_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        let m = tokens.len();
        if m == 0 { return Ok(()); }
        if m > PREFILL_SUPER_M {
            return Err(InfernixError::BackendError(format!(
                "forward_qwen35_prefill_chunk: {m} tokens > PREFILL_SUPER_M {PREFILL_SUPER_M}")));
        }
        if pos0 + m > self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: pos={} >= max_seq_len={} (pass `-c N`)",
                pos0 + m - 1, self.max_seq_len)));
        }

        // The chunk writes positions pos0 .. pos0+m, so the blocks covering all
        // of them must exist before any layer stores K/V.
        if pos0 == 0 { self.paged_reset(); }
        self.paged_ensure_capacity(pos0 + m)?;

        let mut data = match self.qwen35moe.take() {
            Some(d) => d,
            None => return Err(InfernixError::BackendError(
                "forward_qwen35_prefill_chunk: qwen35moe data missing".into())),
        };
        let r = self.qwen35_super_alloc(m, &mut data)
            .and_then(|_| self.qwen35_prefill_chunk_impl(tokens, pos0, &mut data));
        self.qwen35moe = Some(data);
        r
    }

    /// Whether this model can run a batched speculative verify.
    ///
    /// Requires the qwen35 batched prefill (the N-column forward that reads each
    /// weight once — the entire reason a verify is cheaper than N decodes) and
    /// an `ncols`-capable LM head, without which the per-column logits would
    /// cost N sweeps of a ~570 MB tensor and hand the win back.
    #[cfg(feature = "cuda")]
    pub fn qwen35_verify_eligible(&self) -> bool {
        let Some(ref d) = self.qwen35moe else { return false };
        if !self.qwen35_prefill_eligible() { return false; }
        match d.output_head.as_ref() {
            Some(h) => ncols_capable(h.fmt, h.cols),
            None => false,
        }
    }

    /// Batched speculative verify: run `tokens` at `pos0..pos0+N` in ONE weight
    /// sweep and return the logits at every column.
    ///
    /// `tokens[0]` is the last accepted token and `tokens[1..]` are the drafts,
    /// so `logits[i]` is the model's distribution for the token that FOLLOWS
    /// `tokens[i]`. The caller compares `argmax(logits[i])` against
    /// `tokens[i+1]` to find the accepted prefix.
    ///
    /// Cost, measured on Ornith-9B (RTX 4060): an N-column sweep costs
    /// `20.6 + 5.4*N` ms against `26.0` ms for a single decode step, so N=4
    /// buys up to 4 tokens for 1.5x the time of one. That ratio is the whole
    /// mechanism by which speculation beats the per-token DRAM ceiling — the
    /// weights are read once regardless of N.
    ///
    /// On return the recurrent state and KV have advanced through ALL N columns.
    /// The caller MUST call `verify_commit` to settle them to the accepted
    /// prefix before the next step.
    #[cfg(feature = "cuda")]
    pub fn forward_qwen35_verify(&mut self, tokens: &[u32], pos0: usize)
        -> Result<Vec<Vec<f32>>> {
        let n = tokens.len();
        if n == 0 || n > PREFILL_MAX_N {
            return Err(InfernixError::BackendError(format!(
                "forward_qwen35_verify: {n} columns outside 1..={PREFILL_MAX_N}")));
        }
        let vocab = self.qwen35moe.as_ref()
            .and_then(|d| d.output_head.as_ref())
            .map(|h| h.rows)
            .ok_or_else(|| InfernixError::BackendError("verify: no lm_head".into()))?;

        // Snapshots for columns 0..n-1. Column n-1 needs none: if every draft is
        // accepted the live state is already the right one.
        self.verify_snap_alloc(n.saturating_sub(1).max(1))?;
        if self.verify_logits.as_ref().map(|b| b.len()).unwrap_or(0) < n * vocab {
            self.verify_logits = Some(self.ctx.alloc_f32(PREFILL_MAX_N * vocab)
                .map_err(InfernixError::BackendError)?);
        }

        self.verify_snap_depth = n.saturating_sub(1);
        self.verify_all_logits = true;
        // The sub-chunk width must cover the whole verify in ONE pass, otherwise
        // the columns would be split across sweeps and re-read the weights.
        let r = self.forward_qwen35_prefill_chunk(tokens, pos0);
        self.verify_snap_depth = 0;
        self.verify_all_logits = false;
        r?;

        let vbuf = self.verify_logits.as_ref().unwrap();
        let mut flat = vec![0f32; n * vocab];
        self.ctx.sync().map_err(|e| InfernixError::BackendError(format!("verify sync: {e}")))?;
        self.ctx.memcpy_dtoh_f32_view(&vbuf.slice(0..n * vocab), &mut flat)
            .map_err(|e| InfernixError::BackendError(format!("verify logits d2h: {e}")))?;
        Ok(flat.chunks(vocab).map(|c| c.to_vec()).collect())
    }

    /// Settle engine state to an accepted prefix of `n_accepted` DRAFT tokens
    /// after a verify of `n_cols` columns starting at `pos0`.
    ///
    /// Two things have to be undone when not every draft was accepted: the
    /// recurrence, which ran past the accepted prefix and cannot be rolled back
    /// arithmetically (hence the snapshots), and the position pointer, so the
    /// next write overwrites the rejected KV slots rather than appending after
    /// them. KV needs no scrubbing — the rejected slots are simply overwritten,
    /// and nothing reads past `pos`.
    #[cfg(feature = "cuda")]
    pub fn verify_commit(&mut self, pos0: usize, n_cols: usize, n_accepted: usize) -> Result<()> {
        debug_assert!(n_accepted < n_cols, "n_accepted counts DRAFTS, so < n_cols");
        if n_accepted + 1 < n_cols {
            // Slot k holds the state after column k, which is the state after
            // consuming the last ACCEPTED token.
            self.verify_snap_restore(n_accepted)?;
        }
        self.rollback_to(pos0 + n_accepted + 1)
    }

    /// Does this model carry recurrent state that a KV slice cannot reconstruct?
    ///
    /// Tested structurally — a real per-layer state buffer rather than a
    /// 1-element stub — so it stays right for any arch, including ones added
    /// later that forget to set `is_recr_per_layer`.
    #[cfg(feature = "cuda")]
    fn has_recurrent_state(&self) -> bool {
        self.conv_state.iter().any(|b| b.len() > 1)
            || self.ssm_state.iter().any(|b| b.len() > 1)
    }

    /// Save the recurrent state as the prefix cache's resume point.
    #[cfg(feature = "cuda")]
    fn cache_state_save(&mut self) -> Result<()> {
        if !self.has_recurrent_state() { return Ok(()); }
        if self.cache_snap.is_none() {
            let n_layer = self.conv_state.len();
            let mut conv = Vec::with_capacity(n_layer);
            let mut ssm  = Vec::with_capacity(n_layer);
            let mut conv_len = Vec::with_capacity(n_layer);
            let mut ssm_len  = Vec::with_capacity(n_layer);
            for il in 0..n_layer {
                let cl = self.conv_state[il].len();
                let sl = self.ssm_state[il].len();
                conv.push(self.ctx.alloc_f32(cl).map_err(InfernixError::BackendError)?);
                ssm.push(self.ctx.alloc_f32(sl).map_err(InfernixError::BackendError)?);
                conv_len.push(cl);
                ssm_len.push(sl);
            }
            self.cache_snap = Some(RecurrentSnapshot { depth: 1, conv, ssm, conv_len, ssm_len });
        }
        for il in 0..self.conv_state.len() {
            // SAFETY: the live state and the snapshot are disjoint allocations;
            // both copies go on the one stream that orders this work.
            let src_c = unsafe { &*(&self.conv_state[il] as *const CudaSlice<f32>) };
            let src_s = unsafe { &*(&self.ssm_state[il] as *const CudaSlice<f32>) };
            let snap = unsafe { &mut *(self.cache_snap.as_mut().unwrap() as *mut RecurrentSnapshot) };
            self.ctx.stream.memcpy_dtod(src_c, &mut snap.conv[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix cache conv save: {e}")))?;
            self.ctx.stream.memcpy_dtod(src_s, &mut snap.ssm[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix cache ssm save: {e}")))?;
        }
        Ok(())
    }

    /// Restore the recurrent state to the prefix cache's resume point.
    #[cfg(feature = "cuda")]
    fn cache_state_restore(&mut self) -> Result<()> {
        if !self.has_recurrent_state() { return Ok(()); }
        if self.cache_snap.is_none() {
            return Err(InfernixError::BackendError(
                "prefix cache: recurrent model has no state snapshot to resume from".into()));
        }
        for il in 0..self.conv_state.len() {
            let snap = unsafe { &*(self.cache_snap.as_ref().unwrap() as *const RecurrentSnapshot) };
            self.ctx.stream.memcpy_dtod(&snap.conv[il], &mut self.conv_state[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix cache conv restore: {e}")))?;
            self.ctx.stream.memcpy_dtod(&snap.ssm[il], &mut self.ssm_state[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix cache ssm restore: {e}")))?;
        }
        Ok(())
    }

    /// Save/restore the PROMPT-boundary checkpoint. Same mechanism as
    /// `cache_state_save`/`restore`, a second slot.
    #[cfg(feature = "cuda")]
    fn cache_state_save_prompt(&mut self) -> Result<()> {
        if !self.has_recurrent_state() { return Ok(()); }
        if self.cache_snap_prompt.is_none() {
            let n_layer = self.conv_state.len();
            let (mut conv, mut ssm) = (Vec::with_capacity(n_layer), Vec::with_capacity(n_layer));
            let (mut cl_v, mut sl_v) = (Vec::with_capacity(n_layer), Vec::with_capacity(n_layer));
            for il in 0..n_layer {
                let cl = self.conv_state[il].len();
                let sl = self.ssm_state[il].len();
                conv.push(self.ctx.alloc_f32(cl).map_err(InfernixError::BackendError)?);
                ssm.push(self.ctx.alloc_f32(sl).map_err(InfernixError::BackendError)?);
                cl_v.push(cl); sl_v.push(sl);
            }
            self.cache_snap_prompt = Some(RecurrentSnapshot {
                depth: 1, conv, ssm, conv_len: cl_v, ssm_len: sl_v });
        }
        for il in 0..self.conv_state.len() {
            // SAFETY: live state and snapshot are disjoint allocations, one stream.
            let src_c = unsafe { &*(&self.conv_state[il] as *const CudaSlice<f32>) };
            let src_s = unsafe { &*(&self.ssm_state[il] as *const CudaSlice<f32>) };
            let snap = unsafe { &mut *(self.cache_snap_prompt.as_mut().unwrap() as *mut RecurrentSnapshot) };
            self.ctx.stream.memcpy_dtod(src_c, &mut snap.conv[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix prompt conv save: {e}")))?;
            self.ctx.stream.memcpy_dtod(src_s, &mut snap.ssm[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix prompt ssm save: {e}")))?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cache_state_restore_prompt(&mut self) -> Result<()> {
        if !self.has_recurrent_state() { return Ok(()); }
        if self.cache_snap_prompt.is_none() {
            return Err(InfernixError::BackendError(
                "prefix cache: no prompt-boundary snapshot to resume from".into()));
        }
        for il in 0..self.conv_state.len() {
            let snap = unsafe { &*(self.cache_snap_prompt.as_ref().unwrap() as *const RecurrentSnapshot) };
            self.ctx.stream.memcpy_dtod(&snap.conv[il], &mut self.conv_state[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix prompt conv restore: {e}")))?;
            self.ctx.stream.memcpy_dtod(&snap.ssm[il], &mut self.ssm_state[il])
                .map_err(|e| InfernixError::BackendError(format!("prefix prompt ssm restore: {e}")))?;
        }
        Ok(())
    }

    /// Drop the prefix cache. Call whenever the KV pool is reset or resized
    /// under it, so a stale resume point can never be trusted.
    pub fn prefix_cache_clear(&mut self) {
        self.cache_tokens.clear();
        self.cache_prompt_len = 0;
    }

    /// Prefill `tokens`, reusing whatever prefix is already resident.
    ///
    /// Returns the number of tokens served from cache. Semantics are identical
    /// to `prefill_prompt(tokens, 0)`: on return the KV holds every position and
    /// `logits_buf` holds the LAST token's logits, so callers cannot tell the
    /// difference except in latency.
    ///
    /// Two constraints shape this.
    ///
    /// Reuse is capped at `tokens.len() - 1`. The caller draws its first token
    /// from the prefill logits, so at least one position must actually be
    /// computed; reusing the whole prompt would leave `logits_buf` holding the
    /// PREVIOUS request's distribution — a fluent wrong answer with no error
    /// anywhere, which is the failure mode worth designing against.
    ///
    /// On a recurrent arch the reuse is all-or-nothing against the resident
    /// prefix, because the state snapshot exists only at its end. A conversation
    /// extends its prompt, so that is exactly the case that matters; an edited
    /// history falls back to a full prefill, which is correct and no slower than
    /// today.
    pub fn prefill_prompt_cached(&mut self, tokens: &[u32]) -> Result<usize> {
        if tokens.is_empty() { return Ok(0); }
        let mut reuse = 0usize;
        let mut from_prompt_ckpt = false;
        if !self.prefix_cache_disabled && !self.cache_tokens.is_empty() {
            let lcp = self.cache_tokens.iter().zip(tokens.iter())
                .take_while(|(a, b)| a == b).count();
            let cap = tokens.len() - 1;
            reuse = if self.has_recurrent_state() {
                // Resumption is only legal AT a checkpoint, because that is the
                // only place a recurrent state snapshot exists. Two are kept:
                //
                //   gen_ckpt    end of the last generation (the whole resident
                //               sequence) — hit when the client echoes the reply
                //               back verbatim, i.e. a plain chat continuation
                //   prompt_ckpt end of the last PROMPT — hit when it does not
                //
                // The second one is what makes this work in practice. A
                // reasoning model returns `content` while the tokens that were
                // actually generated include the whole `<think>` block, so the
                // next turn's prompt does NOT extend the generated sequence and
                // `lcp` lands short of it. Without a prompt checkpoint that is a
                // total miss — measured: 921-token prompt, 48 generated, so the
                // resident was 968 while the next prompt was 938, and the strict
                // "lcp == resident length" rule reused nothing at all.
                let gen_ckpt = self.cache_tokens.len();
                let prompt_ckpt = self.cache_prompt_len;
                if lcp >= gen_ckpt {
                    gen_ckpt.min(cap)
                } else if prompt_ckpt > 0 && lcp >= prompt_ckpt {
                    from_prompt_ckpt = true;
                    prompt_ckpt.min(cap)
                } else { 0 }
            } else {
                lcp.min(cap)
            };
            // `min(cap)` can pull the resume point below its checkpoint, and a
            // recurrent state is only valid AT the checkpoint. Give up rather
            // than resume from a state that belongs to a later position.
            if self.has_recurrent_state() {
                let ckpt = if from_prompt_ckpt { self.cache_prompt_len } else { self.cache_tokens.len() };
                if reuse != ckpt { reuse = 0; }
            }
        }

        if reuse > 0 {
            if from_prompt_ckpt { self.cache_state_restore_prompt()?; }
            else { self.cache_state_restore()?; }
            self.rollback_to(reuse)?;
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                eprintln!("  [PREFIX] reused {reuse}/{} prompt tokens ({} to compute)",
                    tokens.len(), tokens.len() - reuse);
            }
            self.prefill_prompt(&tokens[reuse..], reuse)?;
        } else {
            if DEBUG_TOKENS.load(Ordering::Relaxed) && !self.cache_tokens.is_empty() {
                eprintln!("  [PREFIX] miss — full prefill of {} tokens", tokens.len());
            }
            // Fresh sequence from position 0: rewind pos AND zero recurrent
            // state (conv/ssm). Without this, any earlier generation (warmup,
            // previous request) leaves cumulative SSM state behind and the new
            // sequence starts mid-stream — the falcon-h1 incoherence bug.
            self.rollback_to(0)?;
            self.prefill_prompt(tokens, 0)?;
        }
        // Resident through the whole prompt now. Take the PROMPT checkpoint here,
        // before any generation runs — this is the resume point that survives a
        // client which does not echo the generated tokens back.
        self.cache_tokens.clear();
        self.cache_tokens.extend_from_slice(tokens);
        self.cache_prompt_len = tokens.len();
        self.cache_state_save()?;
        self.cache_state_save_prompt()?;
        Ok(reuse)
    }

    /// Record the full sequence (prompt + generated) as resident.
    ///
    /// The last element is excluded on purpose: a decode step at position `p`
    /// CONSUMES the token at index `p` and PRODUCES the one at `p+1`, so the
    /// final token has never been fed through a forward and no state reflects
    /// it. Including it would resume one position too far and silently drop a
    /// token of context.
    pub fn prefix_cache_commit(&mut self, all_tokens: &[u32]) -> Result<()> {
        if self.prefix_cache_disabled || all_tokens.len() < 2 { return Ok(()); }
        self.cache_tokens.clear();
        self.cache_tokens.extend_from_slice(&all_tokens[..all_tokens.len() - 1]);
        self.cache_state_save()
    }

    /// Allocate recurrent-state snapshot slots for a verify of `depth` columns.
    ///
    /// Sized from the live state buffers rather than from `Qwen35Dims`, so a
    /// model whose recurrent layers are laid out differently cannot silently get
    /// a short buffer. Non-recurrent layers get a 1-element stub to keep the
    /// per-layer indexing aligned, exactly like `conv_state`/`ssm_state`.
    #[cfg(feature = "cuda")]
    fn verify_snap_alloc(&mut self, depth: usize) -> Result<()> {
        if let Some(ref s) = self.verify_snap {
            if s.depth >= depth && s.conv.len() == self.conv_state.len() { return Ok(()); }
        }
        let n_layer = self.conv_state.len();
        let mut conv = Vec::with_capacity(n_layer);
        let mut ssm  = Vec::with_capacity(n_layer);
        let mut conv_len = Vec::with_capacity(n_layer);
        let mut ssm_len  = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let recr = self.arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true);
            let cl = if recr { self.conv_state[il].len() } else { 1 };
            let sl = if recr { self.ssm_state[il].len() } else { 1 };
            conv.push(self.ctx.alloc_f32(cl * depth).map_err(InfernixError::BackendError)?);
            ssm.push(self.ctx.alloc_f32(sl * depth).map_err(InfernixError::BackendError)?);
            conv_len.push(cl);
            ssm_len.push(sl);
        }
        self.verify_snap = Some(RecurrentSnapshot { depth, conv, ssm, conv_len, ssm_len });
        Ok(())
    }

    /// Save layer `il`'s recurrent state into snapshot slot `slot`.
    ///
    /// Called from inside the verify batch's per-column loop, right after that
    /// column's recurrent step, because the layer loop is the OUTER one: "the
    /// state after column c" only exists, per layer, at that moment.
    #[cfg(feature = "cuda")]
    fn verify_snap_save(&mut self, il: usize, slot: usize) -> Result<()> {
        if !self.arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true) { return Ok(()); }
        // SAFETY: `conv_state`/`ssm_state` and the snapshot buffers are disjoint
        // allocations; both copies go on the one stream that orders this work.
        let src_c = unsafe { &*(&self.conv_state[il] as *const CudaSlice<f32>) };
        let src_s = unsafe { &*(&self.ssm_state[il] as *const CudaSlice<f32>) };
        let snap = unsafe {
            match self.verify_snap.as_mut() {
                Some(s) => &mut *(s as *mut RecurrentSnapshot),
                None => return Ok(()),
            }
        };
        if slot >= snap.depth { return Ok(()); }
        let cl = snap.conv_len[il];
        let sl = snap.ssm_len[il];
        self.ctx.stream.memcpy_dtod(src_c, &mut snap.conv[il].slice_mut(slot * cl..(slot + 1) * cl))
            .map_err(|e| InfernixError::BackendError(format!("verify snap conv save: {e}")))?;
        self.ctx.stream.memcpy_dtod(src_s, &mut snap.ssm[il].slice_mut(slot * sl..(slot + 1) * sl))
            .map_err(|e| InfernixError::BackendError(format!("verify snap ssm save: {e}")))?;
        Ok(())
    }

    /// Restore every recurrent layer's state from snapshot slot `slot`.
    ///
    /// This is what makes speculative decoding legal on a hybrid arch. Accepting
    /// `k` of `D` drafts leaves the recurrence advanced by `D+1` columns; slot
    /// `k` holds exactly the state a non-speculative run would have reached, so
    /// restoring it makes the accepted prefix indistinguishable from a plain
    /// token-by-token decode.
    #[cfg(feature = "cuda")]
    fn verify_snap_restore(&mut self, slot: usize) -> Result<()> {
        let n_layer = self.conv_state.len();
        for il in 0..n_layer {
            if !self.arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true) { continue; }
            let snap = unsafe {
                match self.verify_snap.as_ref() {
                    Some(s) => &*(s as *const RecurrentSnapshot),
                    None => return Ok(()),
                }
            };
            if slot >= snap.depth { return Ok(()); }
            let cl = snap.conv_len[il];
            let sl = snap.ssm_len[il];
            self.ctx.stream.memcpy_dtod(
                &snap.conv[il].slice(slot * cl..(slot + 1) * cl), &mut self.conv_state[il])
                .map_err(|e| InfernixError::BackendError(format!("verify snap conv restore: {e}")))?;
            self.ctx.stream.memcpy_dtod(
                &snap.ssm[il].slice(slot * sl..(slot + 1) * sl), &mut self.ssm_state[il])
                .map_err(|e| InfernixError::BackendError(format!("verify snap ssm restore: {e}")))?;
        }
        Ok(())
    }

    /// Ensure the super-chunk buffers exist and cover `m` columns.
    ///
    /// Sized to the ACTUAL chunk width, not to `PREFILL_SUPER_M`. A dense qwen35
    /// never chunks wider than `PREFILL_MAX_N`, and on the 9B (n_embd 4096) the
    /// speculative full-width allocation would be 50 MB of VRAM plus 50 MB of
    /// host mirror that nothing ever reads. Growth only happens when a later
    /// prompt is longer, and `prefill_prompt` caps the step at `PREFILL_SUPER_M`,
    /// so this settles after at most one reallocation.
    #[cfg(feature = "cuda")]
    fn qwen35_super_alloc(&mut self, m: usize, data: &mut Qwen35MoeData) -> Result<()> {
        let n_embd = data.dims.n_embd;
        let n_used = data.dims.n_expert_used.max(1);
        if let Some(ref s) = data.super_buf {
            if s.max_m >= m { return Ok(()); }
        }
        let cap = m;
        let af = |k: usize| self.ctx.alloc_f32(k).map_err(InfernixError::BackendError);
        data.super_buf = Some(Box::new(Qwen35Super {
            max_m: cap,
            hidden: af(cap * n_embd)?,
            norm:   af(cap * n_embd)?,
            acc:    af(cap * n_embd)?,
            ids:    self.ctx.alloc_i32(cap * n_used).map_err(InfernixError::BackendError)?,
            w:      af(cap * n_used)?,
            norm_host: vec![0.0f32; cap * n_embd],
            ids_host:  vec![0i32; cap * n_used],
            w_host:    vec![0.0f32; cap * n_used],
            acc_host:  vec![0.0f32; cap * n_embd],
        }));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn qwen35_prefill_chunk_impl(&mut self, tokens: &[u32], pos0: usize,
                                 data: &mut Qwen35MoeData) -> Result<()> {
        let m = tokens.len();
        let width = prefill_width();
        let dims = data.dims;
        let n_embd = dims.n_embd;
        let eps = dims.rms_eps;
        let freq_base = dims.rope_freq_base;
        let n_layer_trunk = data.n_layer_trunk;
        let kv_f16 = self.kv_f16;
        let kv_q8 = self.kv_q8;
        let kv_q4 = self.kv_q4;
        let hd_h = dims.head_dim * dims.n_head;
        let hd_h2 = hd_h * 2;
        // Q8_1 packs 32 values into a 36-byte block (32 int8 + f16 scale + f16
        // sum). One column of a D-wide activation therefore occupies
        // (D/32)*36 bytes, which is the stride each ncols kernel walks.
        let qstride = |d: usize| ((d / 32) * 36) as u64;

        // Positions for the chunk, staged once. Every position-dependent kernel
        // below reads from device memory, never from a host-computed argument.
        let pos_all: Vec<i32> = (0..m).map(|i| (pos0 + i) as i32).collect();
        let pos4_all: Vec<i32> = (0..m).flat_map(|i| [(pos0 + i) as i32; 4]).collect();
        // Per-sub-chunk staging for `Qwen35Batch::pos`, which is `PREFILL_MAX_N`
        // wide and must be written whole.
        let mut pos_stage = [0i32; PREFILL_MAX_N];

        // ── Embeddings: dequant each token row on the host into its column ──
        // Written straight into the SUPER-chunk residual stream; the per-layer
        // GPU work pulls `width` columns at a time out of it.
        {
            let sup = data.super_buf.as_mut().ok_or_else(|| InfernixError::BackendError(
                "qwen35 prefill: super buffers missing".into()))?
                .as_mut() as *mut Qwen35Super;
            let sc = data.scratch.as_mut().ok_or_else(|| InfernixError::BackendError(
                "qwen35 prefill: scratch missing".into()))?;
            for (c, &tok) in tokens.iter().enumerate() {
                let t = tok as usize;
                if data.tok_row_bytes == 0 || (t + 1) * data.tok_row_bytes > data.tok_host.len() {
                    return Err(InfernixError::BackendError(format!(
                        "qwen35 prefill embedding: token {t} out of range")));
                }
                let row = t * data.tok_row_bytes;
                Self::dequant_to_f32_into(
                    &data.tok_host[row..row + data.tok_row_bytes],
                    &mut sc.embed_host, n_embd, data.tok_fmt);
                // Staged through `embed_buf` because `memcpy_htod_*` writes a
                // whole `CudaSlice`, not a view. The dtod that follows is 16 KB.
                self.ctx.memcpy_htod_f32(&sc.embed_host, &mut self.embed_buf)
                    .map_err(|e| InfernixError::BackendError(format!("qwen35 prefill embed h2d: {e}")))?;
                // SAFETY: `sup` points into `data`, disjoint from `sc`; every
                // copy below is on the one stream that orders all this work.
                let mut dst = unsafe { (*sup).hidden.slice_mut(c * n_embd..(c + 1) * n_embd) };
                self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut dst)
                    .map_err(|e| InfernixError::BackendError(format!("qwen35 prefill embed dtod: {e}")))?;
            }
        }

        // Pos-0 recurrent reset, before any layer touches the state.
        if pos0 == 0 {
            for il in 0..n_layer_trunk {
                if self.arch_variant.is_recr_per_layer.get(il).copied().unwrap_or(true) {
                    self.ctx.stream.memset_zeros(&mut self.conv_state[il])
                        .map_err(|e| InfernixError::BackendError(format!("memset conv_state: {e}")))?;
                    self.ctx.stream.memset_zeros(&mut self.ssm_state[il])
                        .map_err(|e| InfernixError::BackendError(format!("memset ssm_state: {e}")))?;
                }
            }
        }

        // Same raw-pointer aliasing discipline as the per-token forward: these
        // are disjoint fields, and every launch goes on the SAME stream, so
        // device-side ordering is what actually enforces correctness.
        let dptr = data as *mut Qwen35MoeData;
        let conv_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_ptr  = &mut self.ssm_state  as *mut Vec<CudaSlice<f32>>;
        let kc_ptr   = &mut self.k_cache    as *mut Vec<CudaSlice<f32>>;
        let vc_ptr   = &mut self.v_cache    as *mut Vec<CudaSlice<f32>>;
        let kc16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let vc16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let kq4_ptr  = &mut self.k_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let vq4_ptr  = &mut self.v_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let kq8_ptr  = &mut self.k_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let vq8_ptr  = &mut self.v_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let ks8_ptr  = &mut self.k_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let vs8_ptr  = &mut self.v_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let pos_buf_ptr = &mut self.pos_buf as *mut CudaSlice<i32>;
        // Scratch the routed-MoE router needs. Same disjoint-field discipline as
        // the single-token forward; every launch is on one stream. The expert
        // ACCUMULATOR is not among them any more: the grouped path accumulates
        // for the whole chunk at once and stages through `Qwen35Super::acc`.
        let moe_logits_ptr = self.moe_logits_buf.as_mut()
            .map(|b| b as *mut CudaSlice<f32>).unwrap_or(std::ptr::null_mut());
        let moe_ids_ptr = self.moe_ids_buf.as_mut()
            .map(|b| b as *mut CudaSlice<i32>).unwrap_or(std::ptr::null_mut());
        let moe_w_ptr = self.moe_w_buf.as_mut()
            .map(|b| b as *mut CudaSlice<f32>).unwrap_or(std::ptr::null_mut());
        // A routed-MoE model without these buffers would dereference null in the
        // expert arm below. Refuse here, where the message can say why.
        if !data.dims.is_dense_ffn()
            && (moe_logits_ptr.is_null() || moe_ids_ptr.is_null() || moe_w_ptr.is_null()) {
            return Err(InfernixError::BackendError(
                "qwen35 batched prefill: routed-MoE scratch buffers missing".into()));
        }
        // Host scratch for the grouped expert FFN, allocated once for the whole
        // super-chunk. Its largest buffer is `m * n_expert_used * n_embd` floats;
        // re-allocating that per layer would cost more than the sort it serves.
        let mut group_scratch = MoeGroupScratch::default();

        unsafe {
            let sc_ptr = (*dptr).scratch.as_mut()
                .ok_or_else(|| InfernixError::BackendError("qwen35 prefill: scratch missing".into()))?
                .as_mut() as *mut Qwen35Scratch;
            let b_ptr = (*sc_ptr).batch.as_mut()
                .ok_or_else(|| InfernixError::BackendError("qwen35 prefill: batch missing".into()))?
                .as_mut() as *mut Qwen35Batch;
            let sup_ptr = (*dptr).super_buf.as_mut()
                .ok_or_else(|| InfernixError::BackendError("qwen35 prefill: super missing".into()))?
                .as_mut() as *mut Qwen35Super;

            for il in 0..n_layer_trunk {
                // ── Sub-chunk loop ──
                // The GPU sub-blocks still run at most `PREFILL_MAX_N` columns
                // at a time: that is the register-array cap in the mmvq ncols
                // kernels, not a choice. The SUPER-chunk exists for the routed
                // expert FFN below, which is host code and has no such cap. So
                // the residual stream lives in `sup.hidden` for all `m` columns
                // and is paged through `b.hidden` `width` columns at a time —
                // two 64 KB copies per sub-chunk per layer, against the hundreds
                // of MB of expert weight the grouping saves.
                let mut s0 = 0usize;
                while s0 < m {
                    let n = (m - s0).min(width);
                    let sc = &mut *sc_ptr;
                    let b  = &mut *b_ptr;
                    let layer = &(&(*dptr).layers)[il];

                    // Page this sub-chunk's columns in and stage its positions.
                    self.ctx.stream.memcpy_dtod(
                        &(*(sup_ptr as *const Qwen35Super)).hidden
                            .slice(s0 * n_embd..(s0 + n) * n_embd),
                        &mut b.hidden.slice_mut(0..n * n_embd))
                        .map_err(|e| InfernixError::BackendError(
                            format!("prefill super hidden in: {e}")))?;
                    pos_stage.fill(0);
                    pos_stage[..n].copy_from_slice(&pos_all[s0..s0 + n]);
                    self.ctx.memcpy_htod_i32(&pos_stage, &mut b.pos)
                        .map_err(|e| InfernixError::BackendError(
                            format!("qwen35 prefill pos h2d: {e}")))?;

                    // ── [A] Pre-attention norm, all N columns in one launch ──
                    self.gpu_rms_norm_rows_v(
                        &(*(b_ptr as *const Qwen35Batch)).hidden.slice(0..n * n_embd),
                        &layer.attn_norm,
                        &mut b.norm.slice_mut(0..n * n_embd), n, n_embd)?;
                    // Quantize the N norm columns ONCE — every projection below
                    // reads this same Q8_1 scratch at stride qstride(n_embd).
                    self.gpu_quantize_q8_1(&(*(b_ptr as *const Qwen35Batch)).norm, n * n_embd)?;
                    let sh = qstride(n_embd);

                    match &layer.variant {
                        Qwen35MoeAttnVariant::LinearGdn {
                            wqkv, wqkv_gate, ssm_conv1d, ssm_dt_bias, ssm_a,
                            ssm_beta, ssm_alpha, ssm_norm, ssm_out,
                        } => {
                            // ── [B] Batched projections (the weight traffic) ──
                            self.ncols_gemm(&wqkv.buf, &mut b.wide, wqkv.rows, wqkv.cols,
                                            wqkv.fmt, n, sh, il, "gdn_qkv")?;
                            self.ncols_gemm(&wqkv_gate.buf, &mut b.zbuf, wqkv_gate.rows,
                                            wqkv_gate.cols, wqkv_gate.fmt, n, sh, il, "gdn_z")?;
                            self.ncols_gemm(&ssm_beta.buf, &mut b.beta, ssm_beta.rows,
                                            ssm_beta.cols, ssm_beta.fmt, n, sh, il, "ssm_beta")?;
                            self.ncols_gemm(&ssm_alpha.buf, &mut b.gbuf, ssm_alpha.rows,
                                            ssm_alpha.cols, ssm_alpha.fmt, n, sh, il, "ssm_alpha")?;

                            // ── [C0] Both gates for ALL columns in one launch ──
                            // sigmoid(beta) and softplus(alpha + dt_bias) * a are
                            // elementwise in the column, and dt_bias/ssm_a are
                            // per-head vectors every column shares. Doing this once
                            // per layer replaces five ops per token per layer.
                            let nv = dims.n_v_heads;
                            {
                                let b = &mut *b_ptr;
                                let gp = &mut b.gbuf as *mut CudaSlice<f32>;
                                self.gpu_gdn_gates_batch(&mut b.beta, &mut *gp,
                                    ssm_dt_bias, ssm_a, nv, n)?;
                            }

                            // ── [C] Sequential recurrence, one column at a time ──
                            // conv1d and the delta rule both carry state from t-1,
                            // so this cannot batch. It touches only the small state
                            // buffers, which is why leaving it serial is cheap.
                            let conv_state = &mut (&mut (*conv_ptr))[il];
                            let ssm_state  = &mut (&mut (*ssm_ptr))[il];
                            for c in 0..n {
                                let bc = &*(b_ptr as *const Qwen35Batch);
                                // qkv-mixed column → conv → silu → per-head L2
                                self.ctx.stream.memcpy_dtod(
                                    &bc.wide.slice(c * dims.conv_dim..(c + 1) * dims.conv_dim),
                                    &mut sc.s_qkv)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill qkv cp: {e}")))?;
                                self.gpu_gdn_conv_qwen35(&mut sc.s_xc, conv_state, &sc.s_qkv,
                                    ssm_conv1d, dims.conv_dim, dims.d_conv)?;
                                self.gpu_silu_inplace(&mut sc.s_xc, dims.conv_dim)?;
                                self.gpu_l2_norm_per_head(&mut sc.s_xc, 0,
                                    dims.head_k_dim, dims.n_k_heads, eps)?;
                                self.gpu_l2_norm_per_head(&mut sc.s_xc, dims.key_dim,
                                    dims.head_k_dim, dims.n_k_heads, eps)?;
                                // recurrent step + per-head output norm. The gates
                                // are read straight out of column `c` — no copy.
                                self.gpu_gdn_step_qwen35_v(ssm_state, &mut sc.s_gdn_out, &sc.s_xc,
                                    0, dims.key_dim, 2 * dims.key_dim,
                                    &bc.gbuf.slice(c * nv..(c + 1) * nv),
                                    &bc.beta.slice(c * nv..(c + 1) * nv),
                                    dims.head_k_dim, nv, dims.n_k_heads)?;
                                let gdn_in = &*(&sc.s_gdn_out as *const CudaSlice<f32>);
                                self.gpu_rms_norm_per_head(gdn_in, ssm_norm, &mut sc.s_gdn_out,
                                    nv, dims.head_v_dim)?;
                                // gated output silu(z) * normed, written back over
                                // the z column so the out-projection can batch it.
                                let vd = dims.value_dim;
                                self.ctx.stream.memcpy_dtod(
                                    &bc.zbuf.slice(c * vd..(c + 1) * vd), &mut sc.s_z)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill z cp: {e}")))?;
                                self.gpu_silu_mul(&mut sc.s_z, &sc.s_gdn_out)?;
                                self.ctx.stream.memcpy_dtod(
                                    &*(&sc.s_z as *const CudaSlice<f32>),
                                    &mut (&mut *b_ptr).zbuf.slice_mut(c * vd..(c + 1) * vd))
                                    .map_err(|e| InfernixError::BackendError(format!("prefill z wb: {e}")))?;
                                // Verify mode: the recurrence has just advanced
                                // past column `s0 + c`, so this is the only
                                // moment this layer's "state after that column"
                                // exists. Off (depth 0) on every normal prefill.
                                if self.verify_snap_depth > 0 && s0 + c < self.verify_snap_depth {
                                    self.verify_snap_save(il, s0 + c)?;
                                }
                            }

                            // ── [D] Batched output projection + residual ──
                            let b = &mut *b_ptr;
                            self.gpu_quantize_q8_1(&(*(b_ptr as *const Qwen35Batch)).zbuf,
                                                   n * dims.value_dim)?;
                            self.ncols_gemm(&ssm_out.buf, &mut b.proj, ssm_out.rows, ssm_out.cols,
                                            ssm_out.fmt, n, qstride(dims.value_dim), il, "ssm_out")?;
                        }
                        Qwen35MoeAttnVariant::Standard {
                            wq, wk, wv, wo, attn_q_norm, attn_k_norm,
                        } => {
                            // ── [B] Batched Q+gate, K, V ──
                            self.ncols_gemm(&wq.buf, &mut b.wide, wq.rows, wq.cols,
                                            wq.fmt, n, sh, il, "wq")?;
                            self.ncols_gemm(&wk.buf, &mut b.kbuf, wk.rows, wk.cols,
                                            wk.fmt, n, sh, il, "wk")?;
                            self.ncols_gemm(&wv.buf, &mut b.vbuf, wv.rows, wv.cols,
                                            wv.fmt, n, sh, il, "wv")?;

                            // ── [C] Per-token RoPE + KV store + causal attention ──
                            // Serial by necessity: column c must attend over columns
                            // 0..c, so its KV has to be resident first.
                            let kvd = dims.kv_dim;
                            for c in 0..n {
                                let bc = &*(b_ptr as *const Qwen35Batch);
                                // Per-column positions. Both buffers are read by the
                                // kernels from device memory.
                                let gc = s0 + c;
                                self.ctx.memcpy_htod_i32(&pos_all[gc..gc + 1], &mut *pos_buf_ptr)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill pos: {e}")))?;
                                self.ctx.memcpy_htod_i32(&pos4_all[gc * 4..(gc + 1) * 4], &mut sc.pos4)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill pos4: {e}")))?;

                                self.ctx.stream.memcpy_dtod(
                                    &bc.wide.slice(c * hd_h2..(c + 1) * hd_h2), &mut sc.s_qg)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill qg cp: {e}")))?;
                                self.gpu_qwen35_split_qg(&sc.s_qg, &mut sc.s_q, &mut sc.s_gate,
                                    dims.head_dim, dims.n_head)?;
                                let qin = &*(&sc.s_q as *const CudaSlice<f32>);
                                self.gpu_rms_norm_per_head(qin, attn_q_norm, &mut sc.s_q,
                                    dims.n_head, dims.head_dim)?;
                                self.ctx.stream.memcpy_dtod(
                                    &bc.kbuf.slice(c * kvd..(c + 1) * kvd), &mut sc.s_k)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill k cp: {e}")))?;
                                let kin = &*(&sc.s_k as *const CudaSlice<f32>);
                                self.gpu_rms_norm_per_head(kin, attn_k_norm, &mut sc.s_k,
                                    dims.n_head_kv, dims.head_dim)?;
                                self.ctx.stream.memcpy_dtod(
                                    &bc.vbuf.slice(c * kvd..(c + 1) * kvd), &mut sc.s_v)
                                    .map_err(|e| InfernixError::BackendError(format!("prefill v cp: {e}")))?;

                                self.gpu_rope_multi_partial(&mut sc.s_q,
                                    &*(&sc.pos4 as *const CudaSlice<i32>),
                                    &*(&sc.rope_sections as *const CudaSlice<i32>),
                                    dims.n_head, dims.head_dim, dims.rope_dim, freq_base, true)?;
                                self.gpu_rope_multi_partial(&mut sc.s_k,
                                    &*(&sc.pos4 as *const CudaSlice<i32>),
                                    &*(&sc.rope_sections as *const CudaSlice<i32>),
                                    dims.n_head_kv, dims.head_dim, dims.rope_dim, freq_base, true)?;

                                if kv_q4 {
                                    let kq = &mut (&mut (*kq4_ptr))[il];
                                    let vq = &mut (&mut (*vq4_ptr))[il];
                                    let ks = &mut (&mut (*ks8_ptr))[il];
                                    let vs = &mut (&mut (*vs8_ptr))[il];
                                    let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                                    self.gpu_store_cache_q4(kq, ks, &sc.s_k.as_view(), &pv)?;
                                    self.gpu_store_cache_q4(vq, vs, &sc.s_v.as_view(), &pv)?;
                                    self.gpu_attn_decode_q4(&sc.s_q.as_view(), kq, ks, vq, vs,
                                        &mut sc.s_attn.as_view_mut(), &pv)?;
                                } else if kv_q8 {
                                    let kq = &mut (&mut (*kq8_ptr))[il];
                                    let vq = &mut (&mut (*vq8_ptr))[il];
                                    let ks = &mut (&mut (*ks8_ptr))[il];
                                    let vs = &mut (&mut (*vs8_ptr))[il];
                                    let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                                    self.gpu_store_cache_q8(kq, ks, &sc.s_k.as_view(), &pv)?;
                                    self.gpu_store_cache_q8(vq, vs, &sc.s_v.as_view(), &pv)?;
                                    self.gpu_attn_decode_q8(&sc.s_q.as_view(), kq, ks, vq, vs,
                                        &mut sc.s_attn.as_view_mut(), &pv)?;
                                } else if kv_f16 {
                                    let kc = &mut (&mut (*kc16_ptr))[il];
                                    let vc = &mut (&mut (*vc16_ptr))[il];
                                    self.gpu_store_cache_graph_f16(kc, &sc.s_k, kvd)?;
                                    self.gpu_store_cache_graph_f16(vc, &sc.s_v, kvd)?;
                                    self.gpu_attn_decode_graph_f16(&sc.s_q, kc, vc, &mut sc.s_attn)?;
                                } else {
                                    let kc = &mut (&mut (*kc_ptr))[il];
                                    let vc = &mut (&mut (*vc_ptr))[il];
                                    self.gpu_store_cache_graph(kc, &sc.s_k, kvd)?;
                                    self.gpu_store_cache_graph(vc, &sc.s_v, kvd)?;
                                    self.gpu_attn_decode_graph(&sc.s_q, kc, vc, &mut sc.s_attn)?;
                                }
                                let attn_up = &*(&sc.s_attn as *const CudaSlice<f32>);
                                self.gpu_fused_sigmoid_mul(&mut sc.s_attn, attn_up, &sc.s_gate, hd_h)?;
                                self.ctx.stream.memcpy_dtod(
                                    &*(&sc.s_attn as *const CudaSlice<f32>),
                                    &mut (&mut *b_ptr).zbuf.slice_mut(c * hd_h..(c + 1) * hd_h))
                                    .map_err(|e| InfernixError::BackendError(format!("prefill attn wb: {e}")))?;
                            }

                            // ── [D] Batched output projection ──
                            let b = &mut *b_ptr;
                            self.gpu_quantize_q8_1(&(*(b_ptr as *const Qwen35Batch)).zbuf, n * hd_h)?;
                            self.ncols_gemm(&wo.buf, &mut b.proj, wo.rows, wo.cols,
                                            wo.fmt, n, qstride(hd_h), il, "wo")?;
                        }
                    }

                    // ── [E] Attention residual, all N columns in one launch ──
                    {
                        let b = &mut *b_ptr;
                        let src = (*(b_ptr as *const Qwen35Batch)).proj.slice(0..n * n_embd);
                        let mut dst = b.hidden.slice_mut(0..n * n_embd);
                        self.gpu_add_into_vv(&mut dst, &src, n * n_embd)?;
                    }

                    // ── [F] Dense FFN, fully batched ──
                    match &layer.ffn {
                        Qwen35Ffn::Dense { gate, up, down } => {
                            let b = &mut *b_ptr;
                            self.gpu_rms_norm_rows_v(
                                &(*(b_ptr as *const Qwen35Batch)).hidden.slice(0..n * n_embd),
                                &layer.post_attention_norm,
                                &mut b.norm.slice_mut(0..n * n_embd), n, n_embd)?;
                            self.gpu_quantize_q8_1(&(*(b_ptr as *const Qwen35Batch)).norm, n * n_embd)?;
                            self.ncols_gemm(&gate.buf, &mut b.ff_gate, gate.rows, gate.cols,
                                            gate.fmt, n, sh, il, "ffn_gate")?;
                            self.ncols_gemm(&up.buf, &mut b.ff_up, up.rows, up.cols,
                                            up.fmt, n, sh, il, "ffn_up")?;
                            // Elementwise over the whole packed region — the columns
                            // are contiguous and aligned, so this is ONE launch for
                            // all N tokens rather than N.
                            let nf = n * dims.n_ff;
                            self.gpu_silu_mul_n(&mut b.ff_gate,
                                                &*(&(*(b_ptr as *const Qwen35Batch)).ff_up
                                                   as *const CudaSlice<f32>), nf)?;
                            self.gpu_quantize_q8_1(&(*(b_ptr as *const Qwen35Batch)).ff_gate, nf)?;
                            self.ncols_gemm(&down.buf, &mut b.proj, down.rows, down.cols,
                                            down.fmt, n, qstride(dims.n_ff), il, "ffn_down")?;
                            let src = (*(b_ptr as *const Qwen35Batch)).proj.slice(0..n * n_embd);
                            let mut dst = b.hidden.slice_mut(0..n * n_embd);
                            self.gpu_add_into_vv(&mut dst, &src, n * n_embd)?;
                        }
                        Qwen35Ffn::Moe { .. } => {
                            // Routed MoE: only the POST-attention norm happens here.
                            // The expert FFN itself is deferred to the end of the
                            // layer, where it can see every column of the
                            // super-chunk at once and group them by expert.
                            //
                            // POST-attention norm, not the pre-attention one.
                            // `b.norm` still holds the PRE-attention norm from the
                            // top of the layer; the dense arm recomputes it and so
                            // must this one. Reusing the stale buffer fed the
                            // experts the wrong activations and produced fluent but
                            // DIFFERENT text — no error, no crash, just a divergent
                            // answer. That is the failure mode that hides.
                            let b = &mut *b_ptr;
                            self.gpu_rms_norm_rows_v(
                                &(*(b_ptr as *const Qwen35Batch)).hidden.slice(0..n * n_embd),
                                &layer.post_attention_norm,
                                &mut b.norm.slice_mut(0..n * n_embd), n, n_embd)?;
                            self.ctx.stream.memcpy_dtod(
                                &(*(b_ptr as *const Qwen35Batch)).norm.slice(0..n * n_embd),
                                &mut (*sup_ptr).norm
                                    .slice_mut(s0 * n_embd..(s0 + n) * n_embd))
                                .map_err(|e| InfernixError::BackendError(
                                    format!("prefill super norm out: {e}")))?;
                        }
                    }

                    // Page this sub-chunk's residual stream back out.
                    self.ctx.stream.memcpy_dtod(
                        &(*(b_ptr as *const Qwen35Batch)).hidden.slice(0..n * n_embd),
                        &mut (*sup_ptr).hidden
                            .slice_mut(s0 * n_embd..(s0 + n) * n_embd))
                        .map_err(|e| InfernixError::BackendError(
                            format!("prefill super hidden out: {e}")))?;
                    s0 += n;
                }

                // ── [G] Routed expert FFN, grouped over the whole super-chunk ──
                //
                // This is the step the per-token path cannot take. Each column
                // routes to its own top-8 of 256 experts, so per token the host
                // reads 8 expert slabs; over `m` tokens that is `8m` slab reads
                // of the same ~453 MB layer. Grouping the (column, slot) pairs by
                // expert bounds it at 256 — the whole expert set, read ONCE for
                // the chunk. Legal because within a layer every column's expert
                // FFN is independent given that layer's input; the recurrence and
                // the KV writes that are NOT independent stayed in the sub-chunk
                // loop above, in token order, untouched.
                if let Qwen35Ffn::Moe { ffn_gate_inp, ffn_gate_inp_shexp,
                                        ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp }
                        = &(&(*dptr).layers)[il].ffn {
                    let sc = &mut *sc_ptr;
                    let n_used = dims.n_expert_used;
                    let n_expert = dims.n_expert;

                    // [G1] Router + top-k per column, all staged on device. The
                    // gemv and the top-k for one column are ordered by the stream,
                    // so a single logits buffer is reused; only the RESULTS need
                    // per-column storage, and collecting them here turns `m`
                    // host round-trips into one.
                    for c in 0..m {
                        self.ctx.stream.memcpy_dtod(
                            &(*(sup_ptr as *const Qwen35Super)).norm
                                .slice(c * n_embd..(c + 1) * n_embd),
                            &mut sc.s_normed_ffn)
                            .map_err(|e| InfernixError::BackendError(
                                format!("prefill moe norm cp: {e}")))?;
                        let gi_bytes: &CudaSlice<u8> =
                            &*(ffn_gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>);
                        self.gpu_gemv_f32(&sc.s_normed_ffn, gi_bytes,
                            &mut *moe_logits_ptr, n_expert, n_embd)?;
                        self.gpu_moe_topk(&*(moe_logits_ptr as *const CudaSlice<f32>),
                            &mut *moe_ids_ptr, &mut *moe_w_ptr, n_expert, n_used)?;
                        self.ctx.stream.memcpy_dtod(
                            &*(moe_ids_ptr as *const CudaSlice<i32>),
                            &mut (*sup_ptr).ids.slice_mut(c * n_used..(c + 1) * n_used))
                            .map_err(|e| InfernixError::BackendError(
                                format!("prefill moe ids stage: {e}")))?;
                        self.ctx.stream.memcpy_dtod(
                            &*(moe_w_ptr as *const CudaSlice<f32>),
                            &mut (*sup_ptr).w.slice_mut(c * n_used..(c + 1) * n_used))
                            .map_err(|e| InfernixError::BackendError(
                                format!("prefill moe w stage: {e}")))?;
                    }

                    // [G2] One sync + three readbacks for the whole chunk, in
                    // place of `m` sync-and-read round trips.
                    self.ctx.sync().map_err(|e| InfernixError::BackendError(
                        format!("prefill moe sync-before-d2h: {e}")))?;
                    let sup = &mut *sup_ptr;
                    self.ctx.memcpy_dtoh_f32_view(
                        &(*(sup_ptr as *const Qwen35Super)).norm.slice(0..m * n_embd),
                        &mut sup.norm_host[..m * n_embd])
                        .map_err(|e| InfernixError::BackendError(
                            format!("prefill moe norm d2h: {e}")))?;
                    self.ctx.memcpy_dtoh_i32_view(
                        &(*(sup_ptr as *const Qwen35Super)).ids.slice(0..m * n_used),
                        &mut sup.ids_host[..m * n_used])
                        .map_err(|e| InfernixError::BackendError(
                            format!("prefill moe ids d2h: {e}")))?;
                    self.ctx.memcpy_dtoh_f32_view(
                        &(*(sup_ptr as *const Qwen35Super)).w.slice(0..m * n_used),
                        &mut sup.w_host[..m * n_used])
                        .map_err(|e| InfernixError::BackendError(
                            format!("prefill moe w d2h: {e}")))?;

                    // [G3] The grouped host GEMMs.
                    {
                        let sup = &mut *sup_ptr;
                        let (norm_host, ids_host, w_host, acc_host) = (
                            &sup.norm_host[..m * n_embd],
                            &sup.ids_host[..m * n_used],
                            &sup.w_host[..m * n_used],
                            &mut *(&mut sup.acc_host[..m * n_embd] as *mut [f32]),
                        );
                        self.cpu_moe_grouped(
                            &(&(*dptr).routed)[il], n_expert, n_used, m,
                            norm_host, ids_host, w_host, acc_host, &mut group_scratch)?;
                    }

                    // [G4] Push the accumulator back and add it to the residual
                    // stream. Routed BEFORE shared, exactly as the per-token path
                    // orders the two adds — f32 addition is not associative, and
                    // matching the order is what makes this bit-identical.
                    {
                        let sup = &mut *sup_ptr;
                        self.ctx.memcpy_htod_f32_view(
                            &sup.acc_host[..m * n_embd],
                            &mut sup.acc.slice_mut(0..m * n_embd))
                            .map_err(|e| InfernixError::BackendError(
                                format!("prefill moe acc h2d: {e}")))?;
                        self.gpu_add_into_vv(
                            &mut (*sup_ptr).hidden.slice_mut(0..m * n_embd),
                            &(*(sup_ptr as *const Qwen35Super)).acc.slice(0..m * n_embd),
                            m * n_embd)?;
                    }

                    // [G5] Shared expert, per column. Left per column because its
                    // whole weight set is ~2 MB and lives in L2 across the chunk,
                    // so there is no weight traffic to amortize — only launches,
                    // which is a separate problem from the one this step solves.
                    for c in 0..m {
                        self.ctx.stream.memcpy_dtod(
                            &(*(sup_ptr as *const Qwen35Super)).norm
                                .slice(c * n_embd..(c + 1) * n_embd),
                            &mut sc.s_normed_ffn)
                            .map_err(|e| InfernixError::BackendError(
                                format!("prefill shexp norm cp: {e}")))?;
                        self.gpu_gemv(&sc.s_normed_ffn, &ffn_gate_shexp.buf,
                            &mut sc.s_ff_gate, ffn_gate_shexp.rows,
                            ffn_gate_shexp.cols, ffn_gate_shexp.blocks,
                            ffn_gate_shexp.fmt)?;
                        self.gpu_gemv(&sc.s_normed_ffn, &ffn_up_shexp.buf,
                            &mut sc.s_ff_up, ffn_up_shexp.rows,
                            ffn_up_shexp.cols, ffn_up_shexp.blocks,
                            ffn_up_shexp.fmt)?;
                        self.gpu_silu_mul(&mut sc.s_ff_gate, &sc.s_ff_up)?;
                        self.gpu_gemv(&sc.s_ff_gate, &ffn_down_shexp.buf,
                            &mut sc.s_shexp, ffn_down_shexp.rows,
                            ffn_down_shexp.cols, ffn_down_shexp.blocks,
                            ffn_down_shexp.fmt)?;
                        let gi_u8: &CudaSlice<u8> = &*(ffn_gate_inp_shexp
                            as *const CudaSlice<f32> as *const CudaSlice<u8>);
                        self.gpu_gemv_f32(&sc.s_normed_ffn, gi_u8,
                                          &mut sc.s_scalar, 1, n_embd)?;
                        self.gpu_sigmoid_scale_inplace(&mut sc.s_shexp,
                            &*(&sc.s_scalar as *const CudaSlice<f32>),
                            ffn_down_shexp.rows)?;
                        self.gpu_add_into_vv(
                            &mut (*sup_ptr).hidden.slice_mut(c * n_embd..(c + 1) * n_embd),
                            &(*(&sc.s_shexp as *const CudaSlice<f32>)).as_view(),
                            n_embd)?;
                    }
                }
            }

            // ── Final norm + lm_head on the LAST column only ──
            // Prefill only needs logits for the final position; computing them
            // for every column would add M lm_head passes over a ~834 MB tensor
            // for output nothing reads. Once per SUPER-chunk rather than once per
            // 8 columns, which on a 1814-token prompt is 2 passes instead of 227.
            let sc = &mut *sc_ptr;
            let head = (*dptr).output_head.as_ref().ok_or_else(|| InfernixError::BackendError(
                "qwen35: output.weight (lm_head) missing".into()))?;
            if self.verify_all_logits {
                // Speculative verify needs logits at EVERY drafted position, not
                // just the last — that is what lets one weight sweep decide up to
                // `m` tokens. `ncols_gemm` reads the ~570 MB head ONCE for all m
                // columns; without it the verify would pay m head passes and give
                // most of the win straight back.
                let vbuf = self.verify_logits.as_mut().ok_or_else(|| InfernixError::BackendError(
                    "verify: logits buffer missing".into()))? as *mut CudaSlice<f32>;
                self.gpu_rms_norm_rows_v(
                    &(*(sup_ptr as *const Qwen35Super)).hidden.slice(0..m * n_embd),
                    &(*dptr).output_norm,
                    &mut (*sup_ptr).norm.slice_mut(0..m * n_embd), m, n_embd)?;
                self.gpu_quantize_q8_1(&(*(sup_ptr as *const Qwen35Super)).norm, m * n_embd)?;
                self.ncols_gemm(&head.buf, &mut *vbuf, head.rows, head.cols,
                                head.fmt, m, qstride(n_embd), 0, "lm_head_verify")?;
                // Keep `logits_buf` holding the LAST column, so callers that only
                // look there behave identically to the non-verify path.
                self.ctx.stream.memcpy_dtod(
                    &(*(vbuf as *const CudaSlice<f32>)).slice((m - 1) * head.rows..m * head.rows),
                    &mut (*logits_ptr).slice_mut(0..head.rows))
                    .map_err(|e| InfernixError::BackendError(format!("verify logits tail: {e}")))?;
            } else {
                let last = (*(sup_ptr as *const Qwen35Super)).hidden
                    .slice((m - 1) * n_embd..m * n_embd);
                self.gpu_rms_norm_rows_v(&last, &(*dptr).output_norm,
                    &mut sc.s_normed.as_view_mut(), 1, n_embd)?;
                self.gpu_gemv(&sc.s_normed, &head.buf, &mut *logits_ptr,
                    head.rows, head.cols, head.blocks, head.fmt)?;
            }

            // MTP warm capture: when an MTP drafter is loaded, snapshot the
            // trunk hidden for EVERY column of this chunk so the module's KV
            // cache can be warmed over the full prompt. The normed rows are
            // already in sup.norm-shaped scratch only for verify; here we
            // re-norm on the GPU into sup.norm (m rows) — one extra kernel,
            // and the host readback replaces a per-position GPU module replay.
            if self.mtp.is_some() {
                let hidden_all = (*(sup_ptr as *const Qwen35Super)).hidden
                    .slice(0..m * n_embd);
                let sup_mut = &mut *(sup_ptr as *mut Qwen35Super);
                self.gpu_rms_norm_rows_v(&hidden_all, &(*dptr).output_norm,
                    &mut sup_mut.norm.slice_mut(0..m * n_embd), m, n_embd)?;
                self.ctx.sync().map_err(|e| InfernixError::BackendError(format!("mtp warm sync: {e}")))?;
                let mut rows = vec![0f32; m * n_embd];
                self.ctx.memcpy_dtoh_f32_view(
                    &(*(sup_ptr as *const Qwen35Super)).norm.slice(0..m * n_embd), &mut rows)
                    .map_err(|e| InfernixError::BackendError(format!("mtp warm d2h: {e}")))?;
                self.mtp_warm_capture = rows;
                self.mtp_warm_pos0 = pos0;
            }

            // Leave `pos_buf` at the chunk's last position so a following
            // per-token decode step reads a consistent value.
            self.ctx.memcpy_htod_i32(&pos_all[m - 1..m], &mut *pos_buf_ptr)
                .map_err(|e| InfernixError::BackendError(format!("prefill pos restore: {e}")))?;
        }
        Ok(())
    }

    /// Whether this qwen35 model's forward body contains only device work, and
    /// so can be captured.
    ///
    /// Three disqualifiers, each a genuine host round-trip inside the layer loop
    /// rather than a conservative guess:
    ///   • routed MoE — the shared-expert scalar gate syncs and reads one float
    ///     back to compute a sigmoid on the CPU;
    ///   • CPU-MoE storage — expert GEMVs run on the host outright;
    ///   • MITM / activation dump / `INX_PROF` — all sync and download.
    /// `cuStreamSynchronize` inside a capture region raises
    /// CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (901), so these must be checked
    /// before capture, not discovered during it.
    #[cfg(feature = "cuda")]
    fn qwen35_graph_eligible(&self) -> bool {
        let Some(ref d) = self.qwen35moe else { return false };
        if !d.layers.iter().all(|l| matches!(l.ffn, Qwen35Ffn::Dense { .. })) { return false; }
        if !d.routed.is_empty() { return false; }
        if crate::mitm::dump_enabled() || crate::mitm::enabled() { return false; }
        if std::env::var("INX_PROF").is_ok() { return false; }
        if std::env::var("INFERNIX_NO_QWEN_GRAPH").is_ok() { return false; }
        true
    }

    #[cfg(feature = "cuda")]
    fn forward_qwen35moe_impl(&mut self, pos: usize, data: &mut Qwen35MoeData) -> Result<()> {
        let dims = data.dims;
        let n_embd = dims.n_embd;
        let eps = dims.rms_eps;
        let freq_base = dims.rope_freq_base;
        let n_layer_trunk = data.n_layer_trunk;

        // Env-gated per-token profiling (INX_PROF=1). Reset accumulators here,
        // print the CPU-MoE vs GPU breakdown after the layer loop.
        let prof = std::env::var("INX_PROF").is_ok();
        let t_tok = if prof {
            PROF_ON.store(true, Ordering::Relaxed);
            PROF_MOE_SYNC_NS.store(0, Ordering::Relaxed);
            PROF_MOE_CPU_NS.store(0, Ordering::Relaxed);
            PROF_MOE_H2D_NS.store(0, Ordering::Relaxed);
            PROF_MOE_GATE_NS.store(0, Ordering::Relaxed);
            PROF_MOE_UP_NS.store(0, Ordering::Relaxed);
            PROF_MOE_SWIG_NS.store(0, Ordering::Relaxed);
            PROF_MOE_DOWN_NS.store(0, Ordering::Relaxed);
            Some(std::time::Instant::now())
        } else { None };
        // ── Embedding staged by `qwen35_prologue_impl` → hidden_buf ──
        // Device-to-device, so the body opens with pure GPU work and stays
        // capturable. Same shape as the generic `forward_decode`.
        self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("qwen35moe embed dtod: {e}")))?;

        // ── Raw pointers: `self` state vecs + scratch + moe buffers ──
        // Disjoint-field access through raw deref lets us mutate these while
        // calling `&self` gpu methods (the established pattern from `forward`).
        let dptr = data as *mut Qwen35MoeData;
        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let conv_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_ptr  = &mut self.ssm_state  as *mut Vec<CudaSlice<f32>>;
        let kc_ptr   = &mut self.k_cache    as *mut Vec<CudaSlice<f32>>;
        let vc_ptr   = &mut self.v_cache    as *mut Vec<CudaSlice<f32>>;
        let kc16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let vc16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let kq4_ptr  = &mut self.k_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let vq4_ptr  = &mut self.v_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let kq8_ptr  = &mut self.k_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let vq8_ptr  = &mut self.v_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let ks8_ptr  = &mut self.k_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let vs8_ptr  = &mut self.v_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let kv_f16   = self.kv_f16;
        let kv_q8    = self.kv_q8;
        let kv_q4    = self.kv_q4;
        let moe_logits_ptr = self.moe_logits_buf.as_mut()
            .ok_or_else(|| InfernixError::BackendError("qwen35moe: moe_logits_buf missing".into()))?
            as *mut CudaSlice<f32>;
        let moe_ids_ptr = self.moe_ids_buf.as_mut()
            .ok_or_else(|| InfernixError::BackendError("qwen35moe: moe_ids_buf missing".into()))?
            as *mut CudaSlice<i32>;
        let moe_w_ptr = self.moe_w_buf.as_mut()
            .ok_or_else(|| InfernixError::BackendError("qwen35moe: moe_w_buf missing".into()))?
            as *mut CudaSlice<f32>;
        let moe_acc_ptr = self.moe_acc_buf.as_mut()
            .ok_or_else(|| InfernixError::BackendError("qwen35moe: moe_acc_buf missing".into()))?
            as *mut CudaSlice<f32>;
        // GPU expert cache branch (INX_GPUEXPERT): optional binds, same
        // raw-ptr pattern as above so the layer-loop borrows stay released.
        let moe_eout_ptr = self.moe_eout_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let gpu_cache_ptr = self.gpu_expert_cache.as_mut()
            .map(|b| b.as_mut() as *mut GpuExpertCache);

        unsafe {
            let sc_ptr = (*dptr).scratch.as_mut()
                .ok_or_else(|| InfernixError::BackendError("qwen35moe: scratch missing".into()))?
                .as_mut() as *mut Qwen35Scratch;

            let dbg = dbg_embed();
            // Hoisted once: every `qmitm` call site below is wrapped in this
            // test so that when MITM is off the per-op cost is a single
            // predictable bool branch and the `format!` label is never built.
            // Calling `qmitm` unconditionally would allocate a String per op
            // per token on the hot path just to throw it away.
            let mitm = crate::mitm::dump_enabled() || crate::mitm::enabled();
            for il in 0..n_layer_trunk {
                let sc = &mut *sc_ptr;
                let layer = &(&(*dptr).layers)[il];

                // ── ATTENTION SUB-BLOCK ──
                // cur = rms_norm(hidden, attn_norm); cur = attn(cur); hidden += cur
                match &layer.variant {
                    Qwen35MoeAttnVariant::LinearGdn {
                        wqkv, wqkv_gate, ssm_conv1d, ssm_dt_bias, ssm_a,
                        ssm_beta, ssm_alpha, ssm_norm, ssm_out,
                    } => {
                        let conv_state = &mut (&mut (*conv_ptr))[il];
                        let ssm_state  = &mut (&mut (*ssm_ptr))[il];

                        // [1] pre-attn norm
                        self.gpu_rms_norm_into(&*hidden_ptr, &layer.attn_norm, &mut sc.s_normed)?;
                        if mitm { self.qmitm(&format!("layer{}.attn_norm", il), &sc.s_normed, n_embd, pos); }
                        // [2] qkv-mixed + [3] z-gate projections
                        self.gpu_gemv(&sc.s_normed, &wqkv.buf, &mut sc.s_qkv,
                            wqkv.rows, wqkv.cols, wqkv.blocks, wqkv.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_qkv", il), &sc.s_qkv, wqkv.rows, pos); }
                        self.gpu_gemv(&sc.s_normed, &wqkv_gate.buf, &mut sc.s_z,
                            wqkv_gate.rows, wqkv_gate.cols, wqkv_gate.blocks, wqkv_gate.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_z", il), &sc.s_z, wqkv_gate.rows, pos); }
                        // [4] beta = sigmoid(ssm_beta . x)
                        self.gpu_gemv(&sc.s_normed, &ssm_beta.buf, &mut sc.s_beta,
                            ssm_beta.rows, ssm_beta.cols, ssm_beta.blocks, ssm_beta.fmt)?;
                        self.gpu_sigmoid_inplace(&mut sc.s_beta, dims.n_v_heads)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_beta", il), &sc.s_beta, dims.n_v_heads, pos); }
                        // [5] g = softplus(ssm_alpha.x + ssm_dt_bias) * ssm_a
                        //     (ssm_a already stores -exp(A_log) from conversion)
                        self.gpu_gemv(&sc.s_normed, &ssm_alpha.buf, &mut sc.s_g,
                            ssm_alpha.rows, ssm_alpha.cols, ssm_alpha.blocks, ssm_alpha.fmt)?;
                        self.gpu_add_bias_softplus_inplace(&mut sc.s_g, ssm_dt_bias, dims.n_v_heads)?;
                        self.gpu_mul_inplace(&mut sc.s_g, ssm_a, dims.n_v_heads)?;
                        // `g` is a decay rate fed to an exp() inside the step kernel,
                        // so a sign or scale error here is the classic silent
                        // qwen35 failure: finite output, wrong recurrence. Worth its
                        // own checkpoint rather than only observing it via s_gdn_out.
                        if mitm { self.qmitm(&format!("layer{}.gdn_g", il), &sc.s_g, dims.n_v_heads, pos); }
                        // [6] depthwise causal conv1d on qkv-mixed + [7] SiLU
                        self.gpu_gdn_conv_qwen35(&mut sc.s_xc, conv_state, &sc.s_qkv,
                            ssm_conv1d, dims.conv_dim, dims.d_conv)?;
                        self.gpu_silu_inplace(&mut sc.s_xc, dims.conv_dim)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_conv_silu", il), &sc.s_xc, dims.conv_dim, pos); }
                        // [8] per-head L2-norm on Q (offset 0) and K (offset key_dim)
                        self.gpu_l2_norm_per_head(&mut sc.s_xc, 0,
                            dims.head_k_dim, dims.n_k_heads, eps)?;
                        self.gpu_l2_norm_per_head(&mut sc.s_xc, dims.key_dim,
                            dims.head_k_dim, dims.n_k_heads, eps)?;
                        // Post-L2 the Q and K sections must each have unit norm per
                        // head, so this line's RMS is a hard expected value rather
                        // than a trend: 1/sqrt(head_k_dim) over those sections. A
                        // mis-sliced offset shows up here immediately.
                        if mitm { self.qmitm(&format!("layer{}.gdn_l2", il), &sc.s_xc, dims.conv_dim, pos); }
                        // [9] recurrent Gated DeltaNet step
                        //     q@0, k@key_dim, v@2*key_dim within the conv buffer
                        self.gpu_gdn_step_qwen35(ssm_state, &mut sc.s_gdn_out, &sc.s_xc,
                            0, dims.key_dim, 2 * dims.key_dim,
                            &sc.s_g, &sc.s_beta,
                            dims.head_k_dim, dims.n_v_heads, dims.n_k_heads)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_step", il), &sc.s_gdn_out,
                            dims.n_v_heads * dims.head_v_dim, pos); }
                        // [10] per-head output RMSNorm (in place via raw alias)
                        let gdn_in = &*(&sc.s_gdn_out as *const CudaSlice<f32>);
                        self.gpu_rms_norm_per_head(gdn_in, ssm_norm, &mut sc.s_gdn_out,
                            dims.n_v_heads, dims.head_v_dim)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_norm", il), &sc.s_gdn_out,
                            dims.n_v_heads * dims.head_v_dim, pos); }
                        // [11] gated output: s_z = silu(z) * normed_out
                        self.gpu_silu_mul(&mut sc.s_z, &sc.s_gdn_out)?;
                        if mitm { self.qmitm(&format!("layer{}.gdn_gated", il), &sc.s_z,
                            dims.n_v_heads * dims.head_v_dim, pos); }
                        // [12] output projection + [13] residual add
                        self.gpu_gemv(&sc.s_z, &ssm_out.buf, &mut sc.s_proj,
                            ssm_out.rows, ssm_out.cols, ssm_out.blocks, ssm_out.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.attn_out", il), &sc.s_proj, ssm_out.rows, pos); }
                        if dbg && il == 0 {
                            self.dump3(&sc.s_normed, "attn_norm-0");
                            self.dump3(&sc.s_qkv, "qkv_mixed-0");
                            self.dump3(&sc.s_xc, "conv+l2-0");
                            self.dump3(&sc.s_gdn_out, "gdn_normed-0(final_output)");
                            self.dump3(&sc.s_proj, "linear_attn_out-0");
                        }
                        self.gpu_add_into(&mut *hidden_ptr, &sc.s_proj)?;
                    }
                    Qwen35MoeAttnVariant::Standard {
                        wq, wk, wv, wo, attn_q_norm, attn_k_norm,
                    } => {
                        // [1] pre-attn norm
                        self.gpu_rms_norm_into(&*hidden_ptr, &layer.attn_norm, &mut sc.s_normed)?;
                        if mitm { self.qmitm(&format!("layer{}.attn_norm", il), &sc.s_normed, n_embd, pos); }
                        // [2] wq (2x head_dim: Q interleaved with gate) + [3] split
                        self.gpu_gemv(&sc.s_normed, &wq.buf, &mut sc.s_qg,
                            wq.rows, wq.cols, wq.blocks, wq.fmt)?;
                        self.gpu_qwen35_split_qg(&sc.s_qg, &mut sc.s_q, &mut sc.s_gate,
                            dims.head_dim, dims.n_head)?;
                        // The split is a pure de-interleave, so q and gate must carry
                        // the same scale as each other and as s_qg. Checking both
                        // halves separately is what distinguishes "wq is wrong" from
                        // "the interleave stride is wrong" — the latter leaves the
                        // combined buffer perfect and only the halves swapped/mixed.
                        if mitm {
                            self.qmitm(&format!("layer{}.q_split", il), &sc.s_q, dims.n_head * dims.head_dim, pos);
                            self.qmitm(&format!("layer{}.gate_split", il), &sc.s_gate, dims.n_head * dims.head_dim, pos);
                        }
                        // [4] per-head Q-norm (in place)
                        let qin = &*(&sc.s_q as *const CudaSlice<f32>);
                        self.gpu_rms_norm_per_head(qin, attn_q_norm, &mut sc.s_q,
                            dims.n_head, dims.head_dim)?;
                        if mitm { self.qmitm(&format!("layer{}.q_norm", il), &sc.s_q, dims.n_head * dims.head_dim, pos); }
                        // [5] wk + [6] per-head K-norm (in place)
                        self.gpu_gemv(&sc.s_normed, &wk.buf, &mut sc.s_k,
                            wk.rows, wk.cols, wk.blocks, wk.fmt)?;
                        let kin = &*(&sc.s_k as *const CudaSlice<f32>);
                        self.gpu_rms_norm_per_head(kin, attn_k_norm, &mut sc.s_k,
                            dims.n_head_kv, dims.head_dim)?;
                        if mitm { self.qmitm(&format!("layer{}.k_norm", il), &sc.s_k, dims.n_head_kv * dims.head_dim, pos); }
                        // [7] wv
                        self.gpu_gemv(&sc.s_normed, &wv.buf, &mut sc.s_v,
                            wv.rows, wv.cols, wv.blocks, wv.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.v_proj", il), &sc.s_v, dims.n_head_kv * dims.head_dim, pos); }
                        // [8-9] partial multi-section IM-RoPE on Q and K
                        self.gpu_rope_multi_partial(&mut sc.s_q, &*(&sc.pos4 as *const CudaSlice<i32>),
                            &*(&sc.rope_sections as *const CudaSlice<i32>),
                            dims.n_head, dims.head_dim, dims.rope_dim, freq_base, true)?;
                        self.gpu_rope_multi_partial(&mut sc.s_k, &*(&sc.pos4 as *const CudaSlice<i32>),
                            &*(&sc.rope_sections as *const CudaSlice<i32>),
                            dims.n_head_kv, dims.head_dim, dims.rope_dim, freq_base, true)?;
                        // RoPE is a per-pair rotation, so it must leave RMS and absmax
                        // essentially unchanged from the *_norm lines above. A drift
                        // here means the multi-section slicing is wrong — the failure
                        // mode this arch is most likely to hit, and one that stays
                        // finite and therefore invisible to the NaN/inf check.
                        if mitm {
                            self.qmitm(&format!("layer{}.rope_q", il), &sc.s_q, dims.n_head * dims.head_dim, pos);
                            self.qmitm(&format!("layer{}.rope_k", il), &sc.s_k, dims.n_head_kv * dims.head_dim, pos);
                        }
                        // [10-12] store K,V at pos then decode attention
                        // (kq_scale = 1/sqrt(head_dim)). f16 KV halves cache VRAM
                        // (10.7 GB→5.37 GB at 262K ctx) so full context fits 8 GB;
                        // the f16 kernels read offset/kv_len from pos_buf (set above).
                        if kv_q4 {
                            let kq = &mut (&mut (*kq4_ptr))[il];
                            let vq = &mut (&mut (*vq4_ptr))[il];
                            let ks = &mut (&mut (*ks8_ptr))[il];
                            let vs = &mut (&mut (*vs8_ptr))[il];
                            let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                            self.gpu_store_cache_q4(kq, ks, &sc.s_k.as_view(), &pv)?;
                            self.gpu_store_cache_q4(vq, vs, &sc.s_v.as_view(), &pv)?;
                            self.gpu_attn_decode_q4(&sc.s_q.as_view(), kq, ks, vq, vs,
                                &mut sc.s_attn.as_view_mut(), &pv)?;
                        } else if kv_q8 {
                            // INT8 KV: quants + one f16 scale per (slot, head).
                            let kq = &mut (&mut (*kq8_ptr))[il];
                            let vq = &mut (&mut (*vq8_ptr))[il];
                            let ks = &mut (&mut (*ks8_ptr))[il];
                            let vs = &mut (&mut (*vs8_ptr))[il];
                            let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                            self.gpu_store_cache_q8(kq, ks, &sc.s_k.as_view(), &pv)?;
                            self.gpu_store_cache_q8(vq, vs, &sc.s_v.as_view(), &pv)?;
                            self.gpu_attn_decode_q8(&sc.s_q.as_view(), kq, ks, vq, vs,
                                &mut sc.s_attn.as_view_mut(), &pv)?;
                        } else if kv_f16 {
                            let kc = &mut (&mut (*kc16_ptr))[il];
                            let vc = &mut (&mut (*vc16_ptr))[il];
                            // Paging is handled inside these wrappers.
                            self.gpu_store_cache_graph_f16(kc, &sc.s_k, dims.kv_dim)?;
                            self.gpu_store_cache_graph_f16(vc, &sc.s_v, dims.kv_dim)?;
                            self.gpu_attn_decode_graph_f16(&sc.s_q, kc, vc, &mut sc.s_attn)?;
                        } else {
                            let kc = &mut (&mut (*kc_ptr))[il];
                            let vc = &mut (&mut (*vc_ptr))[il];
                            // Pos-from-GPU variants, matching the f16 branch
                            // above. The previous pair took `pos * kv_dim` and
                            // `pos + 1` as host-computed launch arguments, which
                            // a CUDA graph would bake in at capture time — every
                            // replay would then write the same KV slot and
                            // attend over the same prefix length. Reading
                            // `pos_buf` on-device is what makes the body
                            // replayable at an advancing position.
                            self.gpu_store_cache_graph(kc, &sc.s_k, dims.kv_dim)?;
                            self.gpu_store_cache_graph(vc, &sc.s_v, dims.kv_dim)?;
                            self.gpu_attn_decode_graph(&sc.s_q, kc, vc, &mut sc.s_attn)?;
                        }
                        if dbg && il == 3 {
                            self.validate_buffer(&sc.s_attn, "std.s_attn(RAW)", pos);
                            if let Ok(d) = self.ctx.device_to_host(&sc.s_attn) {
                                let mut worst = (0usize, 0f32);
                                for (i, &v) in d.iter().enumerate() {
                                    if v.abs() > worst.1.abs() { worst = (i, v); }
                                }
                                eprintln!("  [std.attn RAW] worst idx={} (head={}) val={:e}; first8={:?}",
                                    worst.0, worst.0 / dims.head_dim, worst.1, &d[..8]);
                                eprintln!("  [std.attn RAW] head15 out[3840..3848]={:?}", &d[3840..3848]);
                                eprintln!("  [std.attn RAW] head15 out[4060..4076]={:?}", &d[4060..4076]);
                                eprintln!("  [std.attn RAW] head0  out[224..240]={:?}", &d[224..240]);
                            }
                            if let Ok(q) = self.ctx.device_to_host(&sc.s_q) {
                                eprintln!("  [std] s_q head15[3840..3848]={:?}", &q[3840..3848]);
                            }
                            if let Ok(kv) = self.ctx.device_to_host(&sc.s_k) {
                                eprintln!("  [std] s_k kv1[256..264]={:?}", &kv[256..264]);
                            }
                            if let Ok(vv) = self.ctx.device_to_host(&sc.s_v) {
                                eprintln!("  [std] s_v kv1[256..264]={:?}", &vv[256..264]);
                            }
                        }
                        if mitm { self.qmitm(&format!("layer{}.attn_raw", il), &sc.s_attn,
                            dims.n_head * dims.head_dim, pos); }
                        // [13] sigmoid-gated output: s_attn *= sigmoid(gate)
                        let attn_up = &*(&sc.s_attn as *const CudaSlice<f32>);
                        self.gpu_fused_sigmoid_mul(&mut sc.s_attn, attn_up, &sc.s_gate,
                            dims.head_dim * dims.n_head)?;
                        if mitm { self.qmitm(&format!("layer{}.attn_gated", il), &sc.s_attn,
                            dims.n_head * dims.head_dim, pos); }
                        // [14] output projection + [15] residual add
                        self.gpu_gemv(&sc.s_attn, &wo.buf, &mut sc.s_proj,
                            wo.rows, wo.cols, wo.blocks, wo.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.attn_out", il), &sc.s_proj, wo.rows, pos); }
                        if dbg && il == 3 {
                            self.validate_buffer(&sc.s_normed, "std.s_normed", pos);
                            self.validate_buffer(&sc.s_qg, "std.s_qg", pos);
                            self.validate_buffer(&sc.s_q, "std.s_q(norm+rope)", pos);
                            self.validate_buffer(&sc.s_k, "std.s_k(norm+rope)", pos);
                            self.validate_buffer(&sc.s_v, "std.s_v", pos);
                            self.validate_buffer(&sc.s_gate, "std.s_gate", pos);
                            self.validate_buffer(&sc.s_attn, "std.s_attn(gated)", pos);
                            self.validate_buffer(&sc.s_proj, "std.s_proj", pos);
                        }
                        self.gpu_add_into(&mut *hidden_ptr, &sc.s_proj)?;
                    }
                }

                // ── FFN SUB-BLOCK (every layer) ──
                if dbg && il == 0 { self.dump3(&*hidden_ptr, "attn_residual-0"); }
                if mitm { self.qmitm(&format!("layer{}.attn_residual", il), &*hidden_ptr, n_embd, pos); }
                // ffn_in = rms_norm(hidden, post_attention_norm)
                self.gpu_rms_norm_into(&*hidden_ptr, &layer.post_attention_norm,
                    &mut sc.s_normed_ffn)?;
                if dbg && il == 0 { self.dump3(&sc.s_normed_ffn, "attn_post_norm-0"); }
                if mitm { self.qmitm(&format!("layer{}.ffn_norm", il), &sc.s_normed_ffn, n_embd, pos); }

                match &layer.ffn {
                    // Dense SwiGLU: down(silu(gate.x) * up.x); hidden += ffn_out.
                    // Everything is GPU-resident, so this is three GEMVs and no
                    // host round-trip — the 9B has no expert slab to offload.
                    Qwen35Ffn::Dense { gate, up, down } => {
                        self.gpu_gemv(&sc.s_normed_ffn, &gate.buf, &mut sc.s_ff_gate,
                            gate.rows, gate.cols, gate.blocks, gate.fmt)?;
                        self.gpu_gemv(&sc.s_normed_ffn, &up.buf, &mut sc.s_ff_up,
                            up.rows, up.cols, up.blocks, up.fmt)?;
                        self.gpu_silu_mul(&mut sc.s_ff_gate, &sc.s_ff_up)?;
                        if mitm { self.qmitm(&format!("layer{}.silu_mul", il), &sc.s_ff_gate,
                            gate.rows, pos); }
                        self.gpu_gemv(&sc.s_ff_gate, &down.buf, &mut sc.s_shexp,
                            down.rows, down.cols, down.blocks, down.fmt)?;
                        if mitm { self.qmitm(&format!("layer{}.down_proj", il), &sc.s_shexp,
                            down.rows, pos); }
                        self.gpu_add_into(&mut *hidden_ptr, &sc.s_shexp)?;
                    }
                    Qwen35Ffn::Moe { ffn_gate_inp, ffn_gate_inp_shexp,
                                     ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp } => {
                        // Routed experts (top-8 of 256): GPU expert cache when
                        // INX_GPUEXPERT=1 promoted them into VRAM; else the
                        // original CPU-offload path — identical call either way.
                        let routed = &(&(*dptr).routed)[il];
                        if let (Some(cp), Some(eo)) = (gpu_cache_ptr, moe_eout_ptr) {
                            self.gpu_moe_cached(
                                &mut *cp, ffn_gate_inp,
                                &routed.gate, &routed.up, &routed.down,
                                dims.n_expert, dims.n_expert_used,
                                &sc.s_normed_ffn,
                                &mut *moe_logits_ptr, &mut *moe_ids_ptr, &mut *moe_w_ptr,
                                &mut sc.s_ff_gate, &mut sc.s_ff_up,
                                &mut *eo, &mut *moe_acc_ptr, &mut *hidden_ptr)?;
                        } else {
                        self.cpu_moe_qwen(
                            ffn_gate_inp, routed,
                            dims.n_expert, dims.n_expert_used,
                            &sc.s_normed_ffn,
                            &mut *moe_logits_ptr, &mut *moe_ids_ptr, &mut *moe_w_ptr,
                            &mut *moe_acc_ptr, &mut *hidden_ptr)?;
                        }
                        // The routed-expert result is accumulated straight into
                        // `hidden`, so there is no separate buffer to observe — the
                        // only way to see whether routing contributed anything sane
                        // is the residual's magnitude before vs after. Paired with
                        // `attn_residual` above, a dead router shows as two
                        // identical lines.
                        if mitm { self.qmitm(&format!("layer{}.moe_residual", il), &*hidden_ptr, n_embd, pos); }
                        // Shared expert: shexp = down(silu(gate.x) * up.x); scaled by
                        // sigmoid(ffn_gate_inp_shexp.x); hidden += shexp
                        self.gpu_gemv(&sc.s_normed_ffn, &ffn_gate_shexp.buf, &mut sc.s_ff_gate,
                            ffn_gate_shexp.rows, ffn_gate_shexp.cols,
                            ffn_gate_shexp.blocks, ffn_gate_shexp.fmt)?;
                        self.gpu_gemv(&sc.s_normed_ffn, &ffn_up_shexp.buf, &mut sc.s_ff_up,
                            ffn_up_shexp.rows, ffn_up_shexp.cols,
                            ffn_up_shexp.blocks, ffn_up_shexp.fmt)?;
                        self.gpu_silu_mul(&mut sc.s_ff_gate, &sc.s_ff_up)?;
                        self.gpu_gemv(&sc.s_ff_gate, &ffn_down_shexp.buf, &mut sc.s_shexp,
                            ffn_down_shexp.rows, ffn_down_shexp.cols,
                            ffn_down_shexp.blocks, ffn_down_shexp.fmt)?;
                        // scalar shared gate: sigmoid(ffn_gate_inp_shexp . x)
                        let gi_shexp_u8: &CudaSlice<u8> = &*(ffn_gate_inp_shexp
                            as *const CudaSlice<f32> as *const CudaSlice<u8>);
                        self.gpu_gemv_f32(&sc.s_normed_ffn, gi_shexp_u8, &mut sc.s_scalar, 1, n_embd)?;
                        if mitm { self.qmitm(&format!("layer{}.shexp", il), &sc.s_shexp,
                            ffn_down_shexp.rows, pos); }
                        // Sigmoid + scale on device. This used to sync the
                        // stream and read one float back to the host per layer
                        // per token — 40 full pipeline stalls per token on this
                        // model, which is what pinned prefill to decode speed.
                        self.gpu_sigmoid_scale_inplace(&mut sc.s_shexp, &sc.s_scalar,
                                                       ffn_down_shexp.rows)?;
                        self.gpu_add_into(&mut *hidden_ptr, &sc.s_shexp)?;
                    }
                }
                if dbg && il == 0 { self.dump3(&*hidden_ptr, "l_out-0"); }
                // End-of-layer residual. Read down the column of these across all
                // layers, this is the single most diagnostic series in the dump:
                // a healthy model grows it smoothly, and one layer stepping by an
                // order of magnitude localises the fault to that layer's block.
                if mitm { self.qmitm(&format!("layer{}.l_out", il), &*hidden_ptr, n_embd, pos); }
            }

            // ── Final norm + lm_head ──
            let sc = &mut *sc_ptr;
            self.gpu_rms_norm_into(&*hidden_ptr, &(*dptr).output_norm, &mut sc.s_normed)?;
            if mitm { self.qmitm("final_norm", &sc.s_normed, n_embd, pos); }
            let head = (*dptr).output_head.as_ref().ok_or_else(|| InfernixError::BackendError(
                "qwen35moe: output.weight (lm_head) missing — tied embeddings not yet supported".into()))?;
            self.gpu_gemv(&sc.s_normed, &head.buf, &mut *logits_ptr,
                head.rows, head.cols, head.blocks, head.fmt)?;
            if mitm { self.qmitm("logits", &*logits_ptr, head.rows, pos); }
        }
        if let Some(t_tok) = t_tok {
            // The lm_head GEMV above is async; sync so total reflects real work.
            let _ = self.ctx.sync();
            let tot   = t_tok.elapsed().as_nanos() as f64 / 1e6;
            let sync  = PROF_MOE_SYNC_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let cpu   = PROF_MOE_CPU_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let h2d   = PROF_MOE_H2D_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let moe   = sync + cpu + h2d;
            let other = tot - moe;
            let gate  = PROF_MOE_GATE_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let up    = PROF_MOE_UP_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let swig  = PROF_MOE_SWIG_NS.load(Ordering::Relaxed) as f64 / 1e6;
            let down  = PROF_MOE_DOWN_NS.load(Ordering::Relaxed) as f64 / 1e6;
            eprintln!("[prof tok={pos}] total={tot:.2}ms | moe={moe:.2}ms \
                       (sync+d2h={sync:.2} cpu_experts={cpu:.2} h2d+add={h2d:.2}) | \
                       gpu_attn+shexp+other={other:.2}ms");
            if gate + up + swig + down > 0.0 {
                eprintln!("           cpu_experts breakdown: gate={gate:.2} up={up:.2} swiglu={swig:.2} down={down:.2}");
            }
        }
        Ok(())
    }

    /// 2D weight as device F32, dequantizing whatever GGUF dtype it ships.
    ///
    /// Distinct from [`Self::load_quant`], which maps an unrecognized dtype to
    /// `FfnFormat::F32` through `detect_ffn_format`'s `_ =>` arm and then
    /// treats F32 as "already compatible" — uploading raw quant bytes while
    /// labelling them floats. GPT-2's IQ4_NL weights hit exactly that hole,
    /// so this arch dequantizes on the host (3M params ≈ 12 MB) instead of
    /// touching the shared loader every other model depends on.
    fn load_f32_weight(
        gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str,
    ) -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        if shape.len() < 2 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: expected a 2D tensor, got {shape:?}")));
        }
        let (cols, rows) = (shape[0], shape[1]);
        let data = gguf.load_tensor_f32(name)?;
        if data.len() != rows * cols {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: {} elems, shape {rows}x{cols} implies {}",
                data.len(), rows * cols)));
        }
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dev = ctx.host_to_device_u8(&raw).map_err(|e| InfernixError::BackendError(e))?;
        Ok((dev, rows, cols, 1, FfnFormat::F32))
    }

    /// [`Self::load_f32_weight`] keeping only `row_start .. row_start+row_count`.
    ///
    /// Splits a fused GGUF tensor (GPT-2's `attn_qkv` = `[q; k; v]` stacked by
    /// output row) on the HOST after dequant, so the device only ever sees
    /// three ordinary `[hidden x hidden]` F32 weights and every attention fast
    /// path continues to believe the model has split q/k/v. A row-major output
    /// row is self-contained, so a row slice is numerically identical to a
    /// separate tensor — no kernel, no transpose, no new launch site.
    fn load_f32_rows(
        gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str,
        row_start: usize, row_count: usize,
    ) -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        if shape.len() < 2 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: expected a 2D tensor, got {shape:?}")));
        }
        let (cols, rows) = (shape[0], shape[1]);
        if row_start.checked_add(row_count).map_or(true, |end| end > rows) {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: rows {row_start}..{} out of range for {rows}",
                row_start + row_count)));
        }
        let data = gguf.load_tensor_f32(name)?;
        let lo = row_start * cols;
        let hi = lo + row_count * cols;
        let raw: Vec<u8> = data[lo..hi].iter().flat_map(|v| v.to_le_bytes()).collect();
        let dev = ctx.host_to_device_u8(&raw).map_err(|e| InfernixError::BackendError(e))?;
        Ok((dev, row_count, cols, 1, FfnFormat::F32))
    }

    /// Element slice of a 1D f32 tensor (GPT-2's fused `attn_qkv.bias`).
    fn load_f32_slice(
        gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str,
        start: usize, len: usize,
    ) -> Result<CudaSlice<f32>> {
        let data = gguf.load_tensor_f32(name)?;
        if start.checked_add(len).map_or(true, |end| end > data.len()) {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: slice {start}..{} out of range for {}",
                start + len, data.len())));
        }
        let sliced = data[start..start + len].to_vec();
        ctx.host_to_device(&sliced).map_err(|e| InfernixError::BackendError(e))
    }

    /// Route a 2D weight through [`Self::load_f32_weight`] or [`Self::load_quant`].
    ///
    /// Single switch so every 2D load in the layer loop reads the same way and
    /// `force_f32_weights` can never be forgotten at one call site and applied
    /// at another (which would mix F32-labelled and quant-labelled tensors in
    /// one GEMV).
    fn load_weight(
        gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str, force_f32: bool,
    ) -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
        if force_f32 { Self::load_f32_weight(gguf, ctx, name) }
        else { Self::load_quant(gguf, ctx, name) }
    }

    /// Load a quantized weight tensor with format detection and re-quantization if needed.
    fn load_quant(gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str) -> Result<(CudaSlice<u8>, usize, usize, usize, FfnFormat)> {
        use infernix_core::DType;
        let raw_dtype = gguf.tensors.get(name).map(|t| t.dtype);
        let fmt = detect_ffn_format(gguf, name);
        let bytes = gguf.tensor_bytes(name)?.to_vec();
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        let (rows, cols) = if shape.len() >= 2 { (shape[1], shape[0]) } else { (1, bytes.len()) };
        let n_elements = rows * cols;

        // F16 / BF16 tensors: `detect_ffn_format` maps them to F32 (the `_ =>`
        // arm), which would upload RAW half-precision bytes and make every f32
        // kernel read misaligned garbage — ssm_dt (F16 in mamba-130m GGUF)
        // produced exactly this: a 147456-byte buffer indexed as 73728 f32s,
        // OOB past element 36864 → y[1118] = -16246 → NaN by layer 16.
        // Convert to F32 at load (correctness > the 2x footprint).
        if matches!(raw_dtype, Some(DType::F16) | Some(DType::Bf16)) {
            let f32_data: Vec<f32> = if raw_dtype == Some(DType::F16) {
                bytes.chunks_exact(2)
                    .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect()
            } else {
                bytes.chunks_exact(2)
                    .map(|c| {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        // BF16 → F32: shift mantissa into place (sign/ext bits align at top).
                        f32::from_bits((bits as u32) << 16)
                    })
                    .collect()
            };
            if f32_data.len() != n_elements {
                return Err(InfernixError::ModelLoadError(format!(
                    "{name}: {:?} has {} elems, shape implies {n_elements}", raw_dtype, f32_data.len())));
            }
            let raw: Vec<u8> = f32_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dev = ctx.host_to_device_u8(&raw).map_err(|e| InfernixError::BackendError(e))?;
            tracing::debug!("{name}: {:?} →F32 dequantized ({} MB)", raw_dtype, raw.len() / (1024 * 1024));
            return Ok((dev, rows, cols, 1, FfnFormat::F32));
        }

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

    /// Load a GLM-4-style FUSED gate+up FFN weight and split it into two separate
    /// (gate, up) device tensors.
    ///
    /// GLM-4 / GLM-OCR store a single `ffn_up.weight` of GGUF shape
    /// [n_embd, 2*n_ff]; the SwiGLU op consumes output rows [0, n_ff) as the silu
    /// "gate" and rows [n_ff, 2*n_ff) as the "up" projection. Because the tensor
    /// is row-major with quant blocks running along the input dim, every output
    /// row is a self-contained byte run — so splitting the WEIGHT by row is
    /// numerically identical to splitting the ACTIVATION output, and lets the
    /// existing separate-gate/up DenseFfn forward run unchanged with zero extra
    /// per-token cost. Returns (gate_tuple, up_tuple) in `load_quant` tuple form.
    fn load_quant_fused_gate_up(
        gguf: &GgufReader, ctx: &CudaContextWrapper, name: &str,
    ) -> Result<(
        (CudaSlice<u8>, usize, usize, usize, FfnFormat),
        (CudaSlice<u8>, usize, usize, usize, FfnFormat),
    )> {
        let fmt = detect_ffn_format(gguf, name);
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        let (rows, cols) = if shape.len() >= 2 {
            (shape[1], shape[0])
        } else {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: fused gate_up needs a 2D shape, got {shape:?}"
            )));
        };
        if rows % 2 != 0 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: fused gate_up row count {rows} is not even — not a [gate; up] tensor"
            )));
        }
        let half = rows / 2;
        let bytes = gguf.tensor_bytes(name)?;
        let wpb = weights_per_block(fmt);
        let blocks = if wpb > 0 { cols / wpb } else { 1 };

        // Mirror load_quant's native-kernel compatibility gate. Only formats with
        // a working GPU GEMV keep raw quant bytes; the rest dequant to F32.
        let compatible = match fmt {
            FfnFormat::Q4_K | FfnFormat::Q6_K => cols % 256 == 0,
            FfnFormat::Q8_0 | FfnFormat::Q5_0 => cols % 32 == 0,
            FfnFormat::F32 => true,
            _ => false,
        };

        if compatible {
            let row_bytes = blocks * ffn_block_bytes(fmt);
            let split = half * row_bytes;
            if bytes.len() != rows * row_bytes {
                return Err(InfernixError::ModelLoadError(format!(
                    "{name}: fused size {} != {rows} rows x {row_bytes} B/row ({fmt:?})",
                    bytes.len()
                )));
            }
            let gate_dev = ctx.host_to_device_u8(&bytes[..split]).map_err(InfernixError::BackendError)?;
            let up_dev   = ctx.host_to_device_u8(&bytes[split..]).map_err(InfernixError::BackendError)?;
            Ok((
                (gate_dev, half, cols, blocks, fmt),
                (up_dev,   half, cols, blocks, fmt),
            ))
        } else {
            // Dequant the whole tensor, then split by F32 rows (cols floats each).
            let n_elements = rows * cols;
            let f32_data = Self::dequant_to_f32(bytes, n_elements, fmt);
            let split = half * cols;
            let gate_raw: Vec<u8> = f32_data[..split].iter().flat_map(|v| v.to_le_bytes()).collect();
            let up_raw:   Vec<u8> = f32_data[split..].iter().flat_map(|v| v.to_le_bytes()).collect();
            let gate_dev = ctx.host_to_device_u8(&gate_raw).map_err(InfernixError::BackendError)?;
            let up_dev   = ctx.host_to_device_u8(&up_raw).map_err(InfernixError::BackendError)?;
            Ok((
                (gate_dev, half, cols, 1, FfnFormat::F32),
                (up_dev,   half, cols, 1, FfnFormat::F32),
            ))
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

    /// Host-side analog of [`load_quant_3d`] — reads the same 3D expert-batched
    /// tensor from GGUF and parks the bytes in `Vec<u8>` on host. Used by the
    /// `--cpu-moe` / `--cpu-moe-f` / `--n-cpu-moe` flag family (Session I).
    /// Session K will lift these into page-locked memory for fast async H2D.
    fn load_quant_3d_host(gguf: &GgufReader, name: &str, n_expert: usize) -> Result<HostQWeight3D> {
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
                    "{name}: CPU-MoE expert format {other:?} not supported yet (need Q4_K/Q6_K)"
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
        let (start, end) = gguf.tensor_range(name)?;
        let payload_len = end - start;
        if expert_stride * n_expert as u64 != payload_len as u64 {
            return Err(InfernixError::ModelLoadError(format!(
                "{name}: size {payload_len} != stride {expert_stride} x {n_expert} experts"
            )));
        }
        // Default (mmap on): reference the expert weights directly in the
        // memory-mapped GGUF — zero extra RAM, clean OS-evictable pages, exactly
        // like llama.cpp's default. `--no-mmap` copies into owned RAM (faster
        // steady-state access when it fits) behind a pre-flight MemAvailable
        // guard so it aborts cleanly instead of crashing the box into swap.
        // (Tried MADV_HUGEPAGE on the owned Vec 2026-06-22 — regressed OLMoE
        // because Vec heap isn't 2 MB-aligned; a hugepage win needs an aligned
        // mmap-backed allocator, tracked separately.)
        let data = if cpu_moe_mmap_enabled() {
            HostBytes::mapped(gguf.mmap_arc(), start, payload_len)
        } else {
            preflight_owned_alloc(payload_len, name)?;
            // `tensor_bytes_owned_release` copies to an owned Vec then MADV_DONTNEEDs
            // the page-aligned file range, dropping the clean cache pages so peak
            // footprint stays at ~one copy (llama.cpp `--no-mmap` parity) instead of
            // transiently holding both the file cache and the owned Vec.
            HostBytes::owned(gguf.tensor_bytes_owned_release(name)?)
        };
        Ok(HostQWeight3D {
            data, rows, cols, blocks, fmt, expert_stride,
            pinned: false,   // Session K will page-lock these
            repacked: false,
        })
    }

    /// Slice a fused 3D MoE slab `[n_expert, rows × cols-bytes]` into a Vec of
    /// per-expert 2D tensors (vLLM-style layout). Used by `--cpu-moe` when the
    /// user wants vLLM-style per-expert dispatch on a fused GGUF source.
    /// No allocation in the steady state — each slice is a `Vec<u8>` copy of
    /// the expert's contiguous slab, which lets Session K page-lock individual
    /// experts and Session J swap them in/out independently.
    fn slice_3d_to_per_expert(slab: HostQWeight3D, n_expert: usize) -> Vec<HostQWeight2D> {
        let stride = slab.expert_stride as usize;
        let HostQWeight3D { data, rows, cols, blocks, fmt, .. } = slab;
        // Preserve zero-copy for mmap'd slabs: each per-expert view shares the
        // same `Arc<Mmap>` and just narrows the byte range. Owned slabs are
        // copied per expert (lets Session K page-lock individual experts).
        match data.backing {
            HostBacking::Mapped(mmap) => {
                let base = data.off;
                (0..n_expert).map(|e| HostQWeight2D {
                    data: HostBytes::mapped(mmap.clone(), base + e * stride, stride),
                    rows, cols, blocks, fmt,
                    pinned: false,
                }).collect()
            }
            HostBacking::Owned(buf) => {
                (0..n_expert).map(|e| {
                    let start = e * stride;
                    HostQWeight2D {
                        data: HostBytes::owned(buf[start..start + stride].to_vec()),
                        rows, cols, blocks, fmt,
                        pinned: false,
                    }
                }).collect()
            }
        }
    }

    // ═══════════════════════════════════════════════════════════
    // FORWARD PASS — SIMPLE SEQUENTIAL, NO GRAPH, NO STREAM SWAP
    // ═══════════════════════════════════════════════════════════

    /// Forward pass — simple sequential kernel launches on default stream.
    /// No graph capture, no stream swaps, no inline debug syncs.
    pub fn forward(&mut self, pos: usize) -> Result<()> {
        // NEW-002: the paged store/attention kernels dispatch on `self.paged_kv`
        // internally, but the block-allocation bookkeeping (table growth, h2d
        // upload) was only wired on the qwen35 path. Every generic arch ran with
        // an all-zero device block table → all positions mapped to physical
        // block 0, KV aliased into one block. The per-token entry points for the
        // generic path are `forward` (prefill) and `embed_and_forward*` (decode);
        // doing it here covers both because they all land in `forward` or set
        // pos_buf + call `forward_decode` through these same guards.
        self.paged_prepare(pos)?;

        // qwen35moe (Gated DeltaNet hybrid) uses a dedicated forward path that
        // consumes `self.qwen35moe`. L1 (load) is wired; L2-L4 (the actual
        // forward math) are in progress. Until they land, return a clean error
        // rather than silently running the generic path on the empty `layers`.
        if self.qwen35moe.is_some() {
            return Self::forward_qwen35moe(self, pos);
        }
        // One-shot batched-GEMM self-check (diagnostic, opt-in). Runs against a
        // real loaded weight before any forward math so a failure is obvious.
        if pos == 0 && std::env::var("INX_VALIDATE_NCOLS").as_deref() == Ok("1") {
            let _ = self.validate_ncols_gemm();
        }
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
        // GPT-2 absolute position embeddings: `hidden = tok_embd + wpe[pos]`.
        // This arch is `RopeKind::None`, so positions enter here and nowhere
        // else — without it the block sees a positionless token stream and
        // every downstream logit is wrong from token 0.
        if self.arch_variant.use_abs_pos_embd {
            unsafe { self.gpt2_add_pos(&mut *hidden_ptr, pos)?; }
        }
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
        let kv_q8 = self.kv_q8;
        let kv_q4 = self.kv_q4;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let k_cache_q8_ptr = &mut self.k_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let v_cache_q8_ptr = &mut self.v_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let k_cache_q4_ptr = &mut self.k_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let v_cache_q4_ptr = &mut self.v_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let k_scale_q8_ptr = &mut self.k_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let v_scale_q8_ptr = &mut self.v_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let moe_logits_ptr = self.moe_logits_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_ids_ptr = self.moe_ids_buf.as_mut().map(|b| b as *mut CudaSlice<i32>);
        let moe_w_ptr = self.moe_w_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_eout_ptr = self.moe_eout_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_acc_ptr = self.moe_acc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let gpu_cache_ptr = self.gpu_expert_cache.as_mut()
            .map(|b| b.as_mut() as *mut GpuExpertCache);
        // SSM / Mamba2 scratch pointers — consumed by the mamba/hybrid branch
        // inside the layer loop (conv_step + ssm_step). Rustc's flow analysis
        // may flag them "unused" when the current model has no SSM layers,
        // but they're referenced in the branch below and must keep their real
        // names.
        let conv_state_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_state_ptr = &mut self.ssm_state as *mut Vec<CudaSlice<f32>>;
        let mamba_xin_ptr = self.mamba_xin_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_zx_ptr = self.mamba_zx_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xc_ptr = self.mamba_xc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_y_ptr = self.mamba_y_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_o_ptr = self.mamba_o_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xdb_ptr = self.mamba_xdb_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);

        let kv_dim = self.kv_dim;
        let head_dim = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let mut freq_base = self.spec.rope_theta;
        let hidden_dim = self.spec.hidden_size;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // gemma3 dual RoPE: local (SWA) layers rotate with the smaller
            // `freq_base_swa`; global (full-attn) layers keep the model base.
            if self.arch_variant.sliding_window > 0
                && self.swa_window_len(layer_idx, pos).is_some()
            {
                freq_base = self.arch_variant.rope_freq_base_swa;
            } else {
                freq_base = self.spec.rope_theta;
            }
            let layer_start = std::time::Instant::now();
            unsafe {
                let hidden = &mut *hidden_ptr;
                let scratch = &mut *scratch_ptr;
                let q = &mut *q_ptr;
                let k = &mut *k_ptr;
                let v = &mut *v_ptr;
                let gate = &mut *gate_ptr;

                // ── ATTENTION BLOCK ──

                // [1] Pre-norm — affine LayerNorm for the GPT-2 family,
                // RMSNorm for everything else (byte-identical to before).
                if self.arch_variant.use_layer_norm {
                    self.gpt2_ln(hidden, &layer.attn_norm, layer.attn_norm_bias.as_ref(), scratch)?;
                } else {
                    self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;
                }
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.attn_norm", layer_idx), pos, self.spec.hidden_size);

                // [1b] Hybrid (falcon-h1): stash the norm output for the SSM
                // branch — attention overwrites scratch at [5].
                if layer.mamba.is_some() {
                    if let Some(xin) = mamba_xin_ptr {
                        self.ctx.stream.memcpy_dtod(&*scratch, &mut *xin)
                            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {e}")))?;
                    }
                }

                // [1c] Pure-SSM layer (mamba / mamba-base): the mixer replaces
                // attention AND the FFN. Chain: norm → ssm → residual-add.
                // Reference: llama.cpp src/models/mamba-base.cpp — one norm per
                // block, no second norm, no MLP.
                if layer.ssm_only {
                    let mb = layer.mamba.as_ref().ok_or_else(|| InfernixError::BackendError(
                        "ssm_only layer without mamba weights (loader bug)".into()))?;
                    let (Some(xin), Some(zx), Some(xc), Some(xdb), Some(yb), Some(ob)) =
                        (mamba_xin_ptr, mamba_zx_ptr, mamba_xc_ptr, mamba_xdb_ptr, mamba_y_ptr, mamba_o_ptr)
                    else {
                        return Err(InfernixError::BackendError("mamba buffers not allocated".into()));
                    };
                    let cs_vec: &mut Vec<CudaSlice<f32>> = &mut *conv_state_ptr;
                    let ss_vec: &mut Vec<CudaSlice<f32>> = &mut *ssm_state_ptr;
                    match mb.variant {
                        MambaVariant::Mamba2 => self.gpu_mamba2(mb, &*xin, &mut *zx, &mut *xc, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                        MambaVariant::Mamba1 => self.gpu_mamba1(mb, &*xin, &mut *zx, &mut *xc, &mut *xdb, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                    };
                    // hidden += ssm_out — the residual. No FFN, no post norms.
                    self.gpu_add_into(hidden, &*ob)?;
                    if std::env::var("INFERNIX_DEBUG_MAMBA").is_ok() {
                        if let Ok(dbg_h) = self.ctx.device_to_host(hidden) {
                            eprintln!("[MDBG fwd] layer={layer_idx} pos={pos} hidden[:8]={:?} norm={:.4}", &dbg_h[..8], dbg_h.iter().map(|x|x*x).sum::<f32>().sqrt());
                        }
                    }
                    mitm_check!(ctx_ptr, hidden, &format!("layer{}.ssm_residual", layer_idx), pos);
                    continue;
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
                    // MITM: this kernel folds bias into the store, so these
                    // buffers are POST-bias. Comparing them against the CPU
                    // oracle's pre-bias `*_proj` refs reported a false DIVERGE
                    // on exactly the layers taking the optimized path (the
                    // cosine then "recovered" one op later at q_bias_added,
                    // which is the signature of a label mismatch rather than a
                    // real bug). Compare against the post-bias refs instead.
                    // (q is checked below at the shared `q_bias_added` site,
                    // which both paths reach.)
                    mitm_check!(ctx_ptr, k, &format!("layer{}.k_bias_added", layer_idx), pos);
                    mitm_check!(ctx_ptr, v, &format!("layer{}.v_bias_added", layer_idx), pos);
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
                    // Same post-bias checkpoints as the fused path, so both
                    // branches are observed at the same points and a profile
                    // taken on one is directly comparable to the other.
                    mitm_check!(ctx_ptr, k, &format!("layer{}.k_bias_added", layer_idx), pos);
                    mitm_check!(ctx_ptr, v, &format!("layer{}.v_bias_added", layer_idx), pos);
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

                // [3] RoPE on Q (in-place). Skipped on arches that learn
                // absolute positions instead — rotating here would rewrite the
                // projection into something the model was never trained on.
                if self.arch_variant.use_rope {
                    self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                    mitm_check!(ctx_ptr, q, &format!("layer{}.rope_q", layer_idx), pos);
                }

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
                if kv_q4 || kv_q8 {
                    // INT8/INT4 KV. Unlike the f32/f16 stores the quant stores
                    // do NOT fuse RoPE, so K must be rotated first — and V must
                    // not be. `gpu_rope` and both store/attn helpers read `pos`
                    // from `pos_buf` on-device (set at the top of forward()),
                    // so nothing here bakes in a fixed position. Sliding window
                    // and softcap were rejected to f32 at load time: the quant
                    // kernels carry neither argument, so reaching this branch
                    // with them set would silently do full, un-capped attention.
                    if self.arch_variant.use_rope {
                        self.gpu_rope(k, num_kv_heads, head_dim, freq_base)?;
                    }
                    let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                    if kv_q4 {
                        let kq = &mut (&mut (*k_cache_q4_ptr))[layer_idx];
                        let vq = &mut (&mut (*v_cache_q4_ptr))[layer_idx];
                        let ks = &mut (&mut (*k_scale_q8_ptr))[layer_idx];
                        let vs = &mut (&mut (*v_scale_q8_ptr))[layer_idx];
                        self.gpu_store_cache_q4(kq, ks, &k.as_view(), &pv)?;
                        self.gpu_store_cache_q4(vq, vs, &v.as_view(), &pv)?;
                        self.gpu_attn_decode_q4(&q.as_view(), kq, ks, vq, vs,
                            &mut scratch.as_view_mut(), &pv)?;
                    } else {
                        let kq = &mut (&mut (*k_cache_q8_ptr))[layer_idx];
                        let vq = &mut (&mut (*v_cache_q8_ptr))[layer_idx];
                        let ks = &mut (&mut (*k_scale_q8_ptr))[layer_idx];
                        let vs = &mut (&mut (*v_scale_q8_ptr))[layer_idx];
                        self.gpu_store_cache_q8(kq, ks, &k.as_view(), &pv)?;
                        self.gpu_store_cache_q8(vq, vs, &v.as_view(), &pv)?;
                        self.gpu_attn_decode_q8(&q.as_view(), kq, ks, vq, vs,
                            &mut scratch.as_view_mut(), &pv)?;
                    }
                } else if !self.arch_variant.use_rope {
                    // No-RoPE arch (GPT-2): K is stored unrotated. The plain
                    // f32 store fuses RoPE in one launch, so the two have to
                    // be split here — and because absolute-position arches had
                    // KV f16 demoted at load, this branch is the one they take.
                    let offset = pos * kv_dim;
                    self.gpu_store_cache(&mut k_cache[layer_idx], k, offset, kv_dim)?;
                    self.gpu_store_cache(&mut v_cache[layer_idx], v, offset, kv_dim)?;
                    let kv_len = pos + 1;
                    self.gpu_attn_decode(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, kv_len)?;
                } else if kv_f16 {
                    // SWA on the f16 graph path is not wired (the graph kernel
                    // computes kv_len on-device and has no window argument).
                    // Fail loudly — silent full attention on a SWA layer would
                    // produce wrong output, which is worse than a clean error.
                    if self.swa_window_len(layer_idx, pos).is_some() {
                        return Err(InfernixError::BackendError(format!(
                            "layer {layer_idx}: sliding-window attention (window={}) \
                             is not supported with KV f16 cache yet — unset INFERNIX_KV_F16",
                            self.arch_variant.sliding_window)));
                    }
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
                    // SWA: attend only the trailing window of the cache. The
                    // _w variant slices K/V to the window start and reports the
                    // full slab stride so the kernel indexes absolute rows.
                    if let Some(w) = self.swa_window_len(layer_idx, pos) {
                        let k_full = k_cache[layer_idx].slice(0..kv_len * kv_dim);
                        let v_full = v_cache[layer_idx].slice(0..kv_len * kv_dim);
                        self.gpu_attn_decode_w(q, &k_full, &v_full, scratch, w, kv_len)?;
                    } else {
                        self.gpu_attn_decode(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, kv_len)?;
                    }
                }
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.attn_out", layer_idx), pos, self.spec.hidden_size);

                // [6] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                mitm_check!(ctx_ptr, q, &format!("layer{}.o_proj", layer_idx), pos);
                // [6a] Linear bias on the attention output (GPT-2). `q` is the
                // residual here, so the bias must land BEFORE the add at [7].
                if let Some(ref ob) = layer.o_proj_bias { self.gpu_add_into(q, ob)?; }

                // [6b] Mamba2 branch (falcon-h1): parallel to attention on the
                // same attn_norm output; outputs summed (attn_out += ssm_out).
                if let Some(mb) = &layer.mamba {
                    let (Some(xin), Some(zx), Some(xc), Some(xdb), Some(yb), Some(ob)) =
                        (mamba_xin_ptr, mamba_zx_ptr, mamba_xc_ptr, mamba_xdb_ptr, mamba_y_ptr, mamba_o_ptr)
                    else {
                        return Err(InfernixError::BackendError("mamba buffers not allocated".into()));
                    };
                    let cs_vec: &mut Vec<CudaSlice<f32>> = &mut *conv_state_ptr;
                    let ss_vec: &mut Vec<CudaSlice<f32>> = &mut *ssm_state_ptr;
                    match mb.variant {
                        MambaVariant::Mamba2 => self.gpu_mamba2(mb, &*xin, &mut *zx, &mut *xc, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                        MambaVariant::Mamba1 => self.gpu_mamba1(mb, &*xin, &mut *zx, &mut *xc, &mut *xdb, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                    };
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

                // [7] Fused residual + FFN norm — affine LayerNorm for the
                // GPT-2 family, RMSNorm for everything else.
                if self.arch_variant.use_layer_norm {
                    self.gpt2_residual_ln(hidden, q, &layer.ffn_norm, layer.ffn_norm_bias.as_ref(), scratch)?;
                } else {
                    self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;
                }
                mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_residual", layer_idx), pos);
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.ffn_norm", layer_idx), pos, self.spec.hidden_size);

                // [8] FFN: dense fused Gate+Up+SiLU*mul + Down, or MoE expert routing
                match &layer.ffn {
                    FfnKind::Dense(d) if self.arch_variant.ffn_gelu => {
                        // GPT-2 non-gated MLP: out = ffn_down . gelu(ffn_up.x).
                        // No `ffn_gate`, no SiLU, no elementwise product — those
                        // belong to SwiGLU, which this arch was never trained
                        // with. `gate` holds the activation because the down
                        // GEMV reads it as its input.
                        self.gpu_gemv(scratch, &d.up.buf, gate, d.up.rows, d.up.cols, d.up.blocks, d.up.fmt)?;
                        mitm_check!(ctx_ptr, gate, &format!("layer{}.up_proj", layer_idx), pos);
                        if let Some(ref b) = layer.ffn_up_bias { self.gpu_add_into(gate, b)?; }
                        self.gpt2_gelu(gate, d.up.rows)?;
                        mitm_check!(ctx_ptr, gate, &format!("layer{}.gelu", layer_idx), pos);
                        // [9] Down projection. The fused residual-add kernel
                        // writes `hidden` directly, but GPT-2 has a bias on
                        // `ffn_down` that must land between the GEMV and the
                        // add — so take the fast path only when there is none.
                        let fused_down = layer.ffn_down_bias.is_none()
                            && layer.post_ffn_norm.is_none()
                            && self.gpu_gemv_residual_add(gate, &d.down.buf, hidden,
                                    d.down.rows, d.down.cols, d.down.fmt)?;
                        if !fused_down {
                            self.gpu_gemv(gate, &d.down.buf, scratch, d.down.rows, d.down.cols, d.down.blocks, d.down.fmt)?;
                            mitm_check!(ctx_ptr, scratch, &format!("layer{}.down_proj", layer_idx), pos, self.spec.hidden_size);
                            if let Some(ref b) = layer.ffn_down_bias { self.gpu_add_into(scratch, b)?; }
                            self.gpu_add_into(hidden, scratch)?;
                        }
                        mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                    }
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
                        // [9] Down projection. Fast path (P5): when the layer has
                        // no post-FFN norm (everything except Gemma2/3), fuse the
                        // residual add straight into `hidden` in a single launch
                        // instead of gemv→scratch + add_into — saves one launch and
                        // a full hidden-dim VRAM read+write. `hidden` already holds
                        // the running residual (set by the fused residual-rmsnorm at
                        // step [7]); grid=(rows,1,1) gives one writer per element so
                        // the `+=` is race-free. Auto-falls-back for formats without
                        // a _radd kernel (Q5_0/Q5_K/F32) or when post_ffn_norm exists.
                        let fused_down = layer.post_ffn_norm.is_none()
                            && self.gpu_gemv_residual_add(gate, &d.down.buf, hidden,
                                    d.down.rows, d.down.cols, d.down.fmt)?;
                        if !fused_down {
                            self.gpu_gemv(gate, &d.down.buf, scratch, d.down.rows, d.down.cols, d.down.blocks, d.down.fmt)?;
                            mitm_check!(ctx_ptr, scratch, &format!("layer{}.down_proj", layer_idx), pos, self.spec.hidden_size);
                            // [9b] Gemma2/3 post-FFN-norm before residual.
                            if let Some(ref pfn) = layer.post_ffn_norm {
                                self.gpu_rms_norm_into(&*(scratch_ptr as *const CudaSlice<f32>), pfn, scratch)?;
                                mitm_check!(ctx_ptr, scratch, &format!("layer{}.post_ffn_norm", layer_idx), pos, self.spec.hidden_size);
                            }
                            self.gpu_add_into(hidden, scratch)?;
                        }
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
                    FfnKind::MoeCpuFused(m) => {
                        // GPU expert cache (INX_GPUEXPERT): arch-agnostic — the
                        // same HostQWeight3D slabs resolve into VRAM slots, so
                        // any MoeCpuFused model rides this path when a cache is
                        // bound. Takes precedence over the experimental CPU path.
                        if let Some(cp) = gpu_cache_ptr {
                            let (Some(lg), Some(ids), Some(w), Some(eo), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_eout_ptr, moe_acc_ptr)
                            else {
                                return Err(InfernixError::BackendError("MoE buffers not allocated".into()));
                            };
                            let up = &mut *up_ptr;
                            self.gpu_moe_cached(&mut *cp, &m.gate_inp,
                                &m.gate, &m.up, &m.down,
                                m.n_expert, m.n_expert_used,
                                scratch, &mut *lg, &mut *ids, &mut *w,
                                gate, up, &mut *eo, &mut *acc, hidden)?;
                            mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                        } else if std::env::var("INFERNIX_CPU_MOE_COMPUTE").is_ok() {
                            let (Some(lg), Some(ids), Some(w), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_acc_ptr)
                            else {
                                return Err(InfernixError::BackendError("MoE buffers not allocated".into()));
                            };
                            self.cpu_moe_ffn_fused(m, scratch,
                                &mut *lg, &mut *ids, &mut *w, &mut *acc, hidden)?;
                            mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                        } else {
                            return Err(InfernixError::BackendError(format!(
                                "layer {layer_idx}: CPU-MoE compute is EXPERIMENTAL (Session J / task #50). \
                                 Block math is unit-test verified but the end-to-end \
                                 forward path degenerates after first token. \
                                 Set INFERNIX_CPU_MOE_COMPUTE=1 to opt in.")));
                        }
                    }
                    FfnKind::MoeCpuPerExpert(m) => {
                        if std::env::var("INFERNIX_CPU_MOE_COMPUTE").is_ok() {
                            let (Some(lg), Some(ids), Some(w), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_acc_ptr)
                            else {
                                return Err(InfernixError::BackendError("MoE buffers not allocated".into()));
                            };
                            self.cpu_moe_ffn_per_expert(m, scratch,
                                &mut *lg, &mut *ids, &mut *w, &mut *acc, hidden)?;
                            mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                        } else {
                            return Err(InfernixError::BackendError(format!(
                                "layer {layer_idx}: CPU-MoE per-expert compute EXPERIMENTAL. \
                                 Set INFERNIX_CPU_MOE_COMPUTE=1 to opt in.")));
                        }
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
            if self.arch_variant.use_layer_norm {
                self.gpt2_ln(hidden, &self.norm, self.output_norm_bias.as_ref(), scratch)?;
            } else {
                self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            }
            mitm_check!(ctx_ptr, scratch, "final_norm", pos, self.spec.hidden_size);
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
    // GPT-2-FAMILY PRIMITIVES (LayerNorm + bias, GELU, absolute positions)
    // ═══════════════════════════════════════════════════════════
    //
    // Thin wrappers over `gpt2_gpu` so every forward branch below is a single
    // line. Each one is reachable only through an `ArchVariant` flag, and the
    // same flags decided whether the kernels were compiled at model-load time
    // — so an arch that never sets them can never pay for or hit this code.

    /// HF `LayerNorm`: `(x - mean)/sqrt(var + eps) * weight + bias`.
    ///
    /// Deliberately not `gpu_rms_norm_into`, which subtracts no mean and
    /// applies no bias. Numerically a different op, so a different kernel.
    fn gpt2_ln(
        &self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>, out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        crate::gpt2_gpu::layernorm(
            &self.ctx, input, weight, bias, out, 1,
            self.spec.hidden_size, self.spec.rms_norm_eps)
    }

    /// `hidden += residual; out = LayerNorm(hidden)` — one launch.
    ///
    /// Carries the same in-place contract as `gpu_fused_residual_rmsnorm`, so
    /// the two are interchangeable at the FFN boundary.
    fn gpt2_residual_ln(
        &self, hidden: &mut CudaSlice<f32>, residual: &CudaSlice<f32>,
        weight: &CudaSlice<f32>, bias: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        crate::gpt2_gpu::residual_layernorm(
            &self.ctx, hidden, residual, weight, bias, out,
            self.spec.hidden_size, self.spec.rms_norm_eps)
    }

    /// In-place tanh-GELU (`GGML_FFN_GELU`), the activation of a non-gated
    /// GPT-2 MLP. Not `gpu_silu_mul` — that also folds in the elementwise
    /// product with the up-projection, which this arch does not have.
    fn gpt2_gelu(&self, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        crate::gpt2_gpu::gelu_inplace(&self.ctx, buf, n)
    }

    /// `hidden += wpe[pos]` — prefill, where `pos` is a Rust `usize`.
    /// No-op when the arch has no absolute position table.
    fn gpt2_add_pos(&self, hidden: &mut CudaSlice<f32>, pos: usize) -> Result<()> {
        let Some(wpe) = self.pos_embd.as_ref() else { return Ok(()); };
        crate::gpt2_gpu::pos_embd_add(
            &self.ctx, hidden, wpe, pos, self.spec.hidden_size)
    }

    /// Same add, with `pos` read from `pos_buf` so the launch stays legal
    /// inside a CUDA-graph capture (the decode path).
    fn gpt2_add_pos_graph(&self, hidden: &mut CudaSlice<f32>) -> Result<()> {
        let Some(wpe) = self.pos_embd.as_ref() else { return Ok(()); };
        crate::gpt2_gpu::pos_embd_add_device(
            &self.ctx, hidden, wpe, &self.pos_buf, self.spec.hidden_size)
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

    /// Can `fmt` at this `cols` be served by an mmvq kernel reading a Q8_1
    /// activation? Split out of `gpu_gemv` so callers that want to quantize
    /// ONCE for several projections can test eligibility up front.
    fn mmvq_eligible(&self, cols: usize, fmt: FfnFormat) -> bool {
        if std::env::var("INFERNIX_NO_MMVQ").is_ok() { return false; }
        match fmt {
            FfnFormat::Q4_K => cols % 256 == 0,
            FfnFormat::Q6_K => cols % 256 == 0,
            FfnFormat::Q5_0 => cols %  32 == 0,
            FfnFormat::Q8_0 => cols %  32 == 0,
            _ => false,
        }
    }

    /// mmvq dispatch with NO quantize. The caller guarantees
    /// `self.q8_1_act_buf` already holds the activation for this `cols`
    /// (row 0), and that `mmvq_eligible(cols, fmt)` returned true.
    fn gpu_gemv_mmvq_prequant(&self, data: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                              rows: usize, cols: usize, fmt: FfnFormat) -> Result<()> {
        match fmt {
            FfnFormat::Q4_K => self.gpu_gemv_q4k_mmvq(data, output, rows, cols),
            FfnFormat::Q6_K => self.gpu_gemv_q6k_mmvq(data, output, rows, cols),
            FfnFormat::Q5_0 => self.gpu_gemv_q5_0_mmvq(data, output, rows, cols),
            FfnFormat::Q8_0 => self.gpu_gemv_q8_0_mmvq(data, output, rows, cols),
            other => Err(InfernixError::BackendError(format!(
                "gpu_gemv_mmvq_prequant: {other:?} is not an mmvq format"))),
        }
    }

    /// Q/K/V read the SAME normed activation. When all three are mmvq formats
    /// over the same `cols`, quantize that activation to Q8_1 once and let all
    /// three projections read it, instead of re-quantizing identical bytes
    /// three times.
    ///
    /// This is what the layers that miss the fused-QKV kernel were doing: on
    /// Qwen2.5-0.5B q4_k_m half the layers store `attn_v` as Q8_0 while q/k are
    /// Q5_0, so the fused path declines and three `gpu_gemv` calls each issue
    /// their own quantize — 24 redundant launches per token on a 24-layer
    /// model, each about 1 us of pure launch floor.
    ///
    /// Bit-exact: the Q8_1 bytes are identical, and each projection runs the
    /// same kernel it ran before. Returns Ok(false) when any projection is not
    /// mmvq-eligible or the widths disagree, leaving the caller's per-gemv path
    /// untouched.
    #[allow(clippy::too_many_arguments)]
    fn gpu_qkv_shared_act(&self, input: &CudaSlice<f32>,
                          q_w: &CudaSlice<u8>, k_w: &CudaSlice<u8>, v_w: &CudaSlice<u8>,
                          q: &mut CudaSlice<f32>, k: &mut CudaSlice<f32>, v: &mut CudaSlice<f32>,
                          q_rows: usize, k_rows: usize, v_rows: usize,
                          q_cols: usize, k_cols: usize, v_cols: usize,
                          q_fmt: FfnFormat, k_fmt: FfnFormat, v_fmt: FfnFormat) -> Result<bool> {
        if q_cols != k_cols || q_cols != v_cols { return Ok(false); }
        if !self.mmvq_eligible(q_cols, q_fmt)
            || !self.mmvq_eligible(k_cols, k_fmt)
            || !self.mmvq_eligible(v_cols, v_fmt) { return Ok(false); }
        self.gpu_quantize_q8_1(input, q_cols)?;
        self.gpu_gemv_mmvq_prequant(q_w, q, q_rows, q_cols, q_fmt)?;
        self.gpu_gemv_mmvq_prequant(k_w, k, k_rows, k_cols, k_fmt)?;
        self.gpu_gemv_mmvq_prequant(v_w, v, v_rows, v_cols, v_fmt)?;
        Ok(true)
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

    /// Unified N-token batched GEMM dispatcher. Picks the right
    /// `gemv_*_mmvq_ncols_f32` kernel for `fmt`, reading the weight once and
    /// accumulating against `ncols` Q8_1 activation columns packed contiguously
    /// in `q8_1_act_buf` (stride `act_stride_bytes`). Output column-major:
    /// `output[c*rows + row]`. Returns Ok(false) if `fmt` has no batched kernel
    /// yet (caller should fall back to the per-column path).
    fn gpu_gemv_mmvq_ncols(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                           rows: usize, cols: usize, fmt: FfnFormat,
                           ncols: usize, act_stride_bytes: u64) -> Result<bool> {
        debug_assert!((1..=8).contains(&ncols), "ncols {ncols} out of 1..=8");
        let (fname, blocks_div, by) = match fmt {
            FfnFormat::Q4_K => ("gemv_q4k_mmvq_ncols_f32", 256, 2u32),
            FfnFormat::Q6_K => ("gemv_q6k_mmvq_ncols_f32", 256, 2u32),
            FfnFormat::Q5_0 => ("gemv_q5_0_mmvq_ncols_f32", 32, 4u32),
            FfnFormat::Q8_0 => ("gemv_q8_0_mmvq_ncols_f32", 32, 4u32),
            _ => return Ok(false),
        };
        debug_assert!(cols % blocks_div == 0, "{fname}: cols {cols} not %{blocks_div}");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function(fname)
            .map_err(|e| InfernixError::BackendError(format!("{fname}: {e}")))?;
        let num_blocks = (cols / blocks_div) as i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, by, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight).arg(buf).arg(&act_stride_bytes).arg(output)
                .arg(&(rows as i32)).arg(&num_blocks).arg(&(ncols as i32))
                .launch(cfg)
        }.map(|_| true).map_err(|e| InfernixError::BackendError(format!("{fname}: {e}")))
    }

    /// Q4_K mmvq FUSED gate+up + SwiGLU — port of llama.cpp `mul_mat_vec_q`
    /// has_fusion=true (mmvq.cu:526-668). Reads the SAME Q8_1 activation buffer
    /// against gate_w and up_w; writes silu(gate·x)*(up·x) per row. Caller MUST
    /// have already called `gpu_quantize_q8_1` on the input.
    ///
    /// T25 nrows-per-block bump: when the module exports
    /// `gemv_q4k_mmvq_gate_up_silu_mul_nrows2_f32`, prefer it. That kernel emits
    /// 2 output rows per CUDA block while reading the activation only once per
    /// kbx iteration — halves activation BW per output. Disable via
    /// `INFERNIX_NO_NROWS2=1` for A/B compares.
    fn gpu_gemv_q4k_mmvq_gate_up(&self,
                                 gate_w: &CudaSlice<u8>, up_w: &CudaSlice<u8>,
                                 output: &mut CudaSlice<f32>,
                                 rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let num_blocks = (cols / 256) as i32;
        let buf = unsafe { &*self.q8_1_act_buf.get() };

        // T25: prefer the nrows=2 kernel when (a) the giant kernel build
        // exported it and (b) the user didn't force the legacy path.
        // Falls through to the 1-row kernel on any error so a single bad
        // PTX compile never bricks decode.
        let want_nrows2 = std::env::var("INFERNIX_NO_NROWS2").is_err();
        if want_nrows2 {
            if let Ok(func) = module.load_function("gemv_q4k_mmvq_gate_up_silu_mul_nrows2_f32") {
                let grid_x = ((rows as u32) + 1) / 2;
                let cfg = LaunchConfig {
                    grid_dim: (grid_x.max(1), 1, 1),
                    block_dim: (32, 2, 1),
                    shared_mem_bytes: 0,
                };
                // Reborrow `output` so the fallback 1-row launch below can
                // still take ownership if this branch fails.
                let out_reborrow: &mut CudaSlice<f32> = &mut *output;
                let r = unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(gate_w)
                        .arg(up_w)
                        .arg(buf)
                        .arg(out_reborrow)
                        .arg(&(rows as i32))
                        .arg(&num_blocks)
                        .launch(cfg)
                };
                if r.is_ok() {
                    return Ok(());
                }
                // fall through to legacy 1-row path
            }
        }

        let func = module.load_function("gemv_q4k_mmvq_gate_up_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_gate_up_silu_mul_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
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

    /// Q5_0 mmvq FUSED gate+up + SwiGLU — Q5_0 instantiation of the mmvq
    /// has_fusion=true path (see `gpu_gemv_q4k_mmvq_gate_up` above). Caller
    /// MUST have already called `gpu_quantize_q8_1` on the input.
    ///
    /// Only the nrows=2 kernel exists for Q5_0 (no 1-row fallback): on any
    /// error the caller's own fallback — two dense mmvq launches + silu_mul,
    /// the measured 407 tok/s path — takes over, so a bad PTX compile costs
    /// throughput, never correctness.
    fn gpu_gemv_q5_0_mmvq_gate_up(&self,
                                  gate_w: &CudaSlice<u8>, up_w: &CudaSlice<u8>,
                                  output: &mut CudaSlice<f32>,
                                  rows: usize, cols: usize) -> Result<()> {
        debug_assert!(cols % 32 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q5_0_mmvq_gate_up_silu_mul_nrows2_f32")
            .map_err(|e| InfernixError::BackendError(
                format!("gemv_q5_0_mmvq_gate_up_silu_mul_nrows2_f32: {e}")))?;
        let num_blocks = (cols / 32) as i32;
        let grid_x = ((rows as u32) + 1) / 2;
        let cfg = LaunchConfig {
            grid_dim: (grid_x.max(1), 1, 1),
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
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q5_0_mmvq_gate_up: {e}")))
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

    /// N-token batched Q4_K GEMM (prefill primitive). Reads each weight block
    /// once and accumulates against `ncols` pre-quantized Q8_1 activation
    /// columns sitting contiguously in `q8_1_act_buf` (stride `act_stride_bytes`
    /// between columns). Output is column-major: `output[c*rows + row]`.
    ///
    /// `ncols` must be in 1..=MMVQ_MAX_NCOLS (8); the caller tiles longer
    /// prompts into chunks of 8. Weights read ~1x from DRAM regardless of ncols
    /// — that is the whole point vs. looping the single-column GEMV.
    fn gpu_gemv_q4k_mmvq_ncols(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                               rows: usize, cols: usize,
                               ncols: usize, act_stride_bytes: u64) -> Result<()> {
        debug_assert!(cols % 256 == 0);
        debug_assert!((1..=8).contains(&ncols), "ncols {ncols} out of 1..=8");
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_ncols_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_ncols_f32: {e}")))?;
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
                .arg(&(ncols as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_ncols: {e}")))
    }

    /// Self-check for the batched Q4_K GEMM (`gemv_q4k_mmvq_ncols_f32`).
    ///
    /// Strategy: build a deterministic activation vector, quantize N IDENTICAL
    /// copies of it into columns 0..N of the Q8_1 scratch, then run BOTH the
    /// trusted single-column GEMV (`gpu_gemv_q4k_mmvq`, reads column 0) and the
    /// batched N-column kernel. Because every column is the same activation,
    /// each batched output column MUST equal the single-column result. Any
    /// mismatch proves the weight-reuse generalization is wrong.
    ///
    /// Gated behind `INX_VALIDATE_NCOLS=1`; runs once against layer 0's q_proj
    /// when that weight is Q4_K, then returns. Pure diagnostic, zero hot-path
    /// cost when the env var is unset.
    pub fn validate_ncols_gemm(&self) -> Result<()> {
        const N: usize = 8;
        // Test every batched format that has a single-column reference. For each
        // we hunt the first matching weight across all layers' q/k/v/o + dense
        // FFN gate/up/down, then compare batched vs single-column.
        for want in [FfnFormat::Q4_K, FfnFormat::Q6_K, FfnFormat::Q5_0, FfnFormat::Q8_0] {
            let blocks_div = match want { FfnFormat::Q4_K | FfnFormat::Q6_K => 256, _ => 32 };
            // Find a candidate weight of this format with cols % blocks_div == 0.
            let mut found: Option<(&CudaSlice<u8>, usize, usize, &'static str, usize)> = None;
            'scan: for (li, l) in self.layers.iter().enumerate() {
                let mut cands: Vec<(&CudaSlice<u8>, usize, usize, FfnFormat, &'static str)> = vec![
                    (&l.q_proj, l.q_rows, l.q_cols, l.q_fmt, "q"),
                    (&l.k_proj, l.k_rows, l.k_cols, l.k_fmt, "k"),
                    (&l.v_proj, l.v_rows, l.v_cols, l.v_fmt, "v"),
                    (&l.o_proj, l.o_rows, l.o_cols, l.o_fmt, "o"),
                ];
                if let FfnKind::Dense(d) = &l.ffn {
                    cands.push((&d.gate.buf, d.gate.rows, d.gate.cols, d.gate.fmt, "gate"));
                    cands.push((&d.up.buf,   d.up.rows,   d.up.cols,   d.up.fmt,   "up"));
                    cands.push((&d.down.buf, d.down.rows, d.down.cols, d.down.fmt, "down"));
                }
                for (buf, r, c, f, tag) in cands {
                    if std::mem::discriminant(&f) == std::mem::discriminant(&want) && c % blocks_div == 0 {
                        found = Some((buf, r, c, tag, li));
                        break 'scan;
                    }
                }
            }
            let (weight, rows, cols, tag, li) = match found {
                Some(x) => x,
                None => { eprintln!("[validate_ncols] {want:?}: no weight found — skip"); continue; }
            };

            // Deterministic activation in [-1, 1], quantized into N identical columns.
            let host_in: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.013).sin()).collect();
            let input = self.ctx.stream.clone_htod(&host_in)
                .map_err(|e| InfernixError::BackendError(format!("validate_ncols upload: {e}")))?;
            for c in 0..N { self.gpu_quantize_q8_1_into_row(&input, cols, c)?; }

            // Trusted single-column reference (reads column 0).
            let mut out_ref = self.ctx.alloc_f32(rows).map_err(InfernixError::BackendError)?;
            match want {
                FfnFormat::Q4_K => self.gpu_gemv_q4k_mmvq(weight, &mut out_ref, rows, cols)?,
                FfnFormat::Q6_K => self.gpu_gemv_q6k_mmvq(weight, &mut out_ref, rows, cols)?,
                FfnFormat::Q5_0 => self.gpu_gemv_q5_0_mmvq(weight, &mut out_ref, rows, cols)?,
                FfnFormat::Q8_0 => self.gpu_gemv_q8_0_mmvq(weight, &mut out_ref, rows, cols)?,
                _ => unreachable!(),
            }

            // Batched N-column result via the unified dispatcher.
            let mut out_batch = self.ctx.alloc_f32(N * rows).map_err(InfernixError::BackendError)?;
            let act_stride_bytes = ((cols / 32) * 36) as u64;
            let did = self.gpu_gemv_mmvq_ncols(weight, &mut out_batch, rows, cols, want, N, act_stride_bytes)?;
            if !did { eprintln!("[validate_ncols] {want:?}: no batched kernel — skip"); continue; }

            self.ctx.sync().map_err(InfernixError::BackendError)?;
            let h_ref = self.ctx.device_to_host(&out_ref).map_err(InfernixError::BackendError)?;
            let h_batch = self.ctx.device_to_host(&out_batch).map_err(InfernixError::BackendError)?;

            let (mut max_abs, mut max_rel) = (0.0f32, 0.0f32);
            for c in 0..N {
                for r in 0..rows {
                    let (a, b) = (h_ref[r], h_batch[c * rows + r]);
                    let d = (a - b).abs();
                    if d > max_abs { max_abs = d; }
                    let rel = d / a.abs().max(1e-6);
                    if rel > max_rel { max_rel = rel; }
                }
            }
            eprintln!("[validate_ncols] layer{li}.{tag}_proj {want:?} rows={rows} cols={cols} N={N}  max_abs_diff={max_abs:.3e}  max_rel_diff={max_rel:.3e}  {}",
                      if max_abs < 1e-3 { "PASS" } else { "FAIL" });
        }
        Ok(())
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

    /// P5 — fused down_proj + residual: `output[row] += weight[row]·input`.
    ///
    /// Replaces the dense-FFN `gpu_gemv(down)→scratch` + `gpu_add_into(hidden,
    /// scratch)` pair with a single launch that accumulates straight into the
    /// residual buffer. Saves one kernel launch and a full hidden-dim VRAM
    /// read+write per layer (`add_f32` reads hidden + scratch, writes hidden).
    ///
    /// The caller MUST pass `output` already holding the running residual (it is
    /// read-modify-written), and the grid is `(rows,1,1)` so every output element
    /// has exactly one writer block — the `+=` is race-free without atomics.
    ///
    /// Returns `Ok(true)` when the fused kernel ran, `Ok(false)` when the format
    /// has no `_radd` kernel (caller falls back to the split gemv+add path).
    /// Bit-identical float ops to the split path — same dot product, only the
    /// final store changes from `=` to `+=`.
    // Fused down-proj + residual: `dst[row] += W·x` in one kernel instead of a
    // pure-store gemv followed by a separate add_f32. Correct (token-identical,
    // A/B verified against the split path AND against llama.cpp's build_ffn +
    // ggml_add residual structure).
    //
    // PERFORMANCE: neutral. A controlled, interleaved, same-thermal-window A/B on
    // Qwen2.5-0.5B Q4_K_M tg128 gave split=270.7 vs fused=272.5 tok/s graph_raw —
    // identical within one stddev (~0.2 ms on a 3.7 ms tok). (An earlier
    // non-interleaved reading suggested an 8% regression, but that was a GPU
    // clock/thermal artifact: the BW ceiling itself drifted 644->614 between the
    // two reads. Lesson: GPU A/B MUST be interleaved or clock drift swamps the
    // effect.) Why neutral and not a win: with CUDA graphs always-on for decode,
    // the separate add_f32 costs ZERO launch overhead (captured + replayed) and
    // is a tiny coalesced kernel, so the fusion has nothing to save; the `_radd`
    // tail `ld.global dst; add; st` roughly cancels the add_f32 it removes. This
    // is why llama.cpp keeps the gemv a pure-store kernel + separate ggml_add.
    //
    // It is OFF by default: no measurable win, adds 3 kernels of complexity, and
    // diverges from llama.cpp. Kept as an opt-in (INFERNIX_FUSED_DOWN=1) because
    // it is correct and could pay off on a higher-occupancy gemv where the tail
    // load is hidden.
    fn gpu_gemv_residual_add(&self, input: &CudaSlice<f32>, weight: &CudaSlice<u8>,
                             output: &mut CudaSlice<f32>, rows: usize, cols: usize,
                             fmt: FfnFormat) -> Result<bool> {
        if std::env::var("INFERNIX_NO_MMVQ").is_ok() { return Ok(false); }
        if std::env::var("INFERNIX_FUSED_DOWN").is_err() { return Ok(false); }
        let (kernel, blocks_per_row, block_dim) = match fmt {
            FfnFormat::Q4_K if cols % 256 == 0 =>
                ("gemv_q4k_mmvq_q8_1_f32_radd", cols / 256, (32u32, 2u32, 1u32)),
            FfnFormat::Q6_K if cols % 256 == 0 =>
                ("gemv_q6k_mmvq_q8_1_f32_radd", cols / 256, (32, 2, 1)),
            FfnFormat::Q8_0 if cols %  32 == 0 =>
                ("gemv_q8_0_mmvq_q8_1_f32_radd", cols /  32, (32, 4, 1)),
            _ => return Ok(false),
        };
        self.gpu_quantize_q8_1(input, cols)?;
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function(kernel)
            .map_err(|e| InfernixError::BackendError(format!("{kernel}: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim,
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(weight).arg(buf).arg(output)
                .arg(&(rows as i32)).arg(&(blocks_per_row as i32))
                .launch(cfg)
        }.map(|_| true).map_err(|e| InfernixError::BackendError(format!("{kernel}: {e}")))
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
        self.gpu_rms_norm_rows_v(&input.as_view(), weight, &mut output.as_view_mut(),
                                 n_heads, head_dim)
    }

    /// RMSNorm into pre-allocated output.
    fn gpu_rms_norm_into(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let hidden = self.spec.hidden_size;
        let n = input.len() / hidden;
        self.gpu_rms_norm_rows_v(&input.as_view(), weight, &mut output.as_view_mut(), n, hidden)
    }

    /// View-taking core of every RMSNorm launch: `n_rows` independent rows of
    /// `row_dim` elements, one CUDA block per row, `weight` broadcast across
    /// rows. Both the whole-buffer callers (`gpu_rms_norm_into`, which derives
    /// `n_rows` from the slice length) and the per-head caller
    /// (`gpu_rms_norm_per_head`, rows = heads) funnel through here, as does the
    /// N-token batched prefill path — which needs to norm ONE column of a packed
    /// `n * hidden` buffer and therefore cannot pass a whole `CudaSlice`.
    fn gpu_rms_norm_rows_v(&self, input: &CudaView<'_, f32>, weight: &CudaSlice<f32>,
                           output: &mut CudaViewMut<'_, f32>,
                           n_rows: usize, row_dim: usize) -> Result<()> {
        let eps = self.spec.rms_norm_eps;
        let module = self.ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (n_rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(n_rows as i32)).arg(&(row_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rms_norm: {}", e)))
    }

    /// Format-aware quantized GEMV — unified kernel dispatch.
    /// Uses gemv_unified module with format_id parameter.
    // `num_blocks` is retained in the signature for symmetry with the loader
    // and the batched (n=2 / n=8) sibling kernels — the single-token gemv path
    // derives it from `cols` inside every dispatch below, so it's unused here.
    fn gpu_gemv(&self, input: &CudaSlice<f32>, data: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                rows: usize, cols: usize, _num_blocks: usize, fmt: FfnFormat) -> Result<()> {
        // mmvq fast-path — port of llama.cpp `mul_mat_vec_q<T, !fusion>`
        // (mmvq.cu + vecdotq.cuh). Pre-quantize the activation to Q8_1 once,
        // then run the format-specific kernel. Bit-identical output, measured
        // +14% on Falcon-H1 Q4_K. Extended to Q5_0 + Q6_K (P1.4).
        // DEFAULT; opt-out via INFERNIX_NO_MMVQ=1.
        if self.mmvq_eligible(cols, fmt) {
            self.gpu_quantize_q8_1(input, cols)?;
            return self.gpu_gemv_mmvq_prequant(data, output, rows, cols, fmt);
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

    // ═══════════════════════════════════════════════════════════
    // CPU MoE compute (Session J, T-50)
    //
    // Mirrors `gpu_moe_ffn` but the expert GEMVs run on host with the
    // [`crate::cpu_moe`] AVX2 / scalar Q4_K / Q6_K dot products. The router
    // GEMV + topk + final residual add stay on GPU (small + hot).
    // Shared between `MoeFfnCpuFused` and `MoeFfnCpuPerExpert` via the
    // `cpu_moe_expert_bytes` helper that yields per-expert raw byte slices
    // for either storage layout.
    // ═══════════════════════════════════════════════════════════

    fn cpu_moe_ffn_fused(
        &self,
        m: &MoeFfnCpuFused,
        x: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        w: &mut CudaSlice<f32>,
        acc: &mut CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let hidden_dim = m.down.rows;
        let inter = m.gate.rows;
        let n_used = m.n_expert_used;

        // [1] Router GEMV + softmax+topk — both on GPU as in the all-GPU path.
        let gi_bytes: &CudaSlice<u8> =
            unsafe { &*(&m.gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>) };
        self.gpu_gemv_f32(x, gi_bytes, logits, m.n_expert, m.gate.cols)?;
        self.gpu_moe_topk(logits, ids, w, m.n_expert, n_used)?;

        // FIX (Session J integration bug #1, hypothesis CUDA stream race):
        // cudarc 0.19 with `disable_event_tracking()` (cuda.rs:35) issues
        // memcpy_dtoh asynchronously. Without an explicit sync the host reads
        // can race the upstream router/topk kernels — first decode worked
        // (stream had drained from prefill) but token 2+ saw stale or
        // partially-written buffers, producing zero activations and the PAD
        // degeneration. Block the host until every queued op on this stream
        // finishes before pulling x / ids / w to host.
        self.ctx.sync()
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe sync-before-d2h: {e}")))?;

        // [2] D2H: post-norm activation + top-k expert ids + routing weights.
        let x_host = self.ctx.device_to_host(x)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe x d2h: {e}")))?;
        let ids_host = {
            let mut tmp = vec![0i32; n_used];
            self.ctx.memcpy_dtoh_i32(&*ids, &mut tmp)
                .map_err(|e| InfernixError::BackendError(format!("cpu-moe ids d2h: {e}")))?;
            tmp
        };
        let w_host = self.ctx.device_to_host(w)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe w d2h: {e}")))?;

        // [3] Pre-quantize x once to Q8_K (re-used by gate + up GEMVs).
        let cols = m.gate.cols;
        debug_assert_eq!(cols, m.up.cols, "cpu-moe: gate.cols != up.cols");
        debug_assert_eq!(m.down.cols, inter, "cpu-moe: down.cols != gate.rows");
        let nb_x = cols / crate::cpu_moe::QK_K;
        let mut x_q8k = vec![0u8; nb_x * crate::cpu_moe::Q8_K_BYTES];
        crate::cpu_moe::quantize_row_q8_k(&x_host[..cols], &mut x_q8k);

        // [4] Per-expert parallel chain via rayon.
        //
        // Each rayon worker takes one expert and runs gate + up + SwiGLU +
        // Q8_K re-quantize + down GEMV → returns a full f32 down_out vector
        // of length hidden_dim. Then we accumulate weighted sums sequentially
        // on the main thread.
        //
        // For OLMoE (n_used=8, 16-thread CPU): 8 rayon tasks → ~2 experts
        // per thread, each doing ~2 ms of work. Compared to the previous
        // per-GEMV parallelism this halves the rayon task-spawn overhead
        // and improves cache locality (one thread touches one expert's
        // gate + up + down sequentially → reusable across L2).
        let gate_stride = m.gate.expert_stride as usize;
        let up_stride   = m.up.expert_stride   as usize;
        let down_stride = m.down.expert_stride as usize;
        let fmt_gate = host_fmt(m.gate.fmt)?;
        let fmt_up   = host_fmt(m.up.fmt)?;
        let fmt_down = host_fmt(m.down.fmt)?;

        // Pre-validate ids so the parallel section can't panic on OOB.
        for kx in 0..n_used {
            let e = ids_host[kx] as usize;
            if e >= m.n_expert {
                return Err(InfernixError::BackendError(format!(
                    "cpu-moe: expert id {e} out of range (n_expert={})", m.n_expert)));
            }
        }

        use rayon::prelude::*;
        let down_outs: Vec<Vec<f32>> = (0..n_used).into_par_iter().map(|kx| {
            let e = ids_host[kx] as usize;
            let gate_slab = &m.gate.data[e * gate_stride..(e + 1) * gate_stride];
            let up_slab   = &m.up.data  [e * up_stride  ..(e + 1) * up_stride];
            let down_slab = &m.down.data[e * down_stride..(e + 1) * down_stride];
            let mut down_out = vec![0f32; hidden_dim];
            crate::cpu_moe::cpu_expert_chain(
                fmt_gate, fmt_up, fmt_down,
                gate_slab, up_slab, down_slab,
                &x_q8k, cols, inter, hidden_dim,
                &mut down_out,
            );
            down_out
        }).collect();

        // Sequential weighted accumulation — cheap (8 × 2048 mul-adds).
        let mut acc_host = vec![0f32; hidden_dim];
        for kx in 0..n_used {
            let weight = w_host[kx];
            let down = &down_outs[kx];
            for i in 0..hidden_dim {
                let d = if down[i].is_finite() { down[i] } else { 0.0 };
                acc_host[i] += weight * d;
            }
        }

        // [5] H2D the accumulator + GPU residual add.
        //
        // NOTE: memcpy_htod + gpu_add_into are both queued on the same CUDA
        // stream. CUDA guarantees in-order execution within a stream, so we
        // DON'T need a sync between them — the add_into kernel will only
        // dispatch after the H2D completes. (We do need sync BEFORE the
        // next D2H read in the following layer's CPU MoE call, but that's
        // handled at the top of the next dispatcher invocation.)
        self.ctx.memcpy_htod_f32(&acc_host, acc)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe acc h2d: {e}")))?;
        self.gpu_add_into(hidden, acc)?;
        Ok(())
    }

    fn cpu_moe_ffn_per_expert(
        &self,
        m: &MoeFfnCpuPerExpert,
        x: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        w: &mut CudaSlice<f32>,
        acc: &mut CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        // Same algorithm as `cpu_moe_ffn_fused`, but expert byte slices come
        // from the Vec<HostQWeight2D> (vLLM layout) instead of the fused slab.
        let hidden_dim = m.down.first().map(|w| w.rows).unwrap_or(0);
        let inter      = m.gate.first().map(|w| w.rows).unwrap_or(0);
        let cols_in    = m.gate.first().map(|w| w.cols).unwrap_or(0);
        // Read once but currently unused by the per-expert path (the vLLM
        // layout carries `cols` inline per QWeight). Kept for parity with the
        // `cpu_moe_ffn_fused` twin above; underscore silences the lint.
        let _cols_inter = m.down.first().map(|w| w.cols).unwrap_or(0);
        let n_used = m.n_expert_used;

        let gi_bytes: &CudaSlice<u8> =
            unsafe { &*(&m.gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>) };
        self.gpu_gemv_f32(x, gi_bytes, logits, m.n_expert, cols_in)?;
        self.gpu_moe_topk(logits, ids, w, m.n_expert, n_used)?;

        // FIX (Session J integration bug #1): stream sync before D2H reads.
        // See `cpu_moe_ffn_fused` for the full rationale.
        self.ctx.sync()
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-pe sync-before-d2h: {e}")))?;

        let x_host = self.ctx.device_to_host(x)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-pe x d2h: {e}")))?;
        let ids_host = {
            let mut tmp = vec![0i32; n_used];
            self.ctx.memcpy_dtoh_i32(&*ids, &mut tmp)
                .map_err(|e| InfernixError::BackendError(format!("cpu-moe-pe ids d2h: {e}")))?;
            tmp
        };
        let w_host = self.ctx.device_to_host(w)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-pe w d2h: {e}")))?;

        let nb_x = cols_in / crate::cpu_moe::QK_K;
        let mut x_q8k = vec![0u8; nb_x * crate::cpu_moe::Q8_K_BYTES];
        crate::cpu_moe::quantize_row_q8_k(&x_host[..cols_in], &mut x_q8k);

        // Per-expert parallel chain via rayon (same shape as fused dispatcher).
        // Pre-validate ids and snapshot fmt up front so the par_iter closure
        // can be Send + Sync.
        for kx in 0..n_used {
            let e = ids_host[kx] as usize;
            if e >= m.n_expert {
                return Err(InfernixError::BackendError(format!(
                    "cpu-moe-pe: expert id {e} out of range (n_expert={})", m.n_expert)));
            }
        }
        let fmt_g0 = m.gate.first().map(|w| host_fmt(w.fmt)).transpose()?.unwrap_or(crate::cpu_moe::CpuQuantFormat::Q4K);
        let fmt_u0 = m.up.first().map(|w| host_fmt(w.fmt)).transpose()?.unwrap_or(crate::cpu_moe::CpuQuantFormat::Q4K);
        let fmt_d0 = m.down.first().map(|w| host_fmt(w.fmt)).transpose()?.unwrap_or(crate::cpu_moe::CpuQuantFormat::Q4K);

        use rayon::prelude::*;
        let down_outs: Vec<Vec<f32>> = (0..n_used).into_par_iter().map(|kx| {
            let e = ids_host[kx] as usize;
            let g_e = &m.gate[e];
            let u_e = &m.up[e];
            let d_e = &m.down[e];
            let mut down_out = vec![0f32; hidden_dim];
            crate::cpu_moe::cpu_expert_chain(
                fmt_g0, fmt_u0, fmt_d0,
                &g_e.data, &u_e.data, &d_e.data,
                &x_q8k, cols_in, inter, hidden_dim,
                &mut down_out,
            );
            down_out
        }).collect();

        let mut acc_host = vec![0f32; hidden_dim];
        for kx in 0..n_used {
            let weight = w_host[kx];
            let down = &down_outs[kx];
            for i in 0..hidden_dim {
                let d = if down[i].is_finite() { down[i] } else { 0.0 };
                acc_host[i] += weight * d;
            }
        }

        // memcpy_htod + gpu_add_into on the same stream are ordered — no sync needed.
        self.ctx.memcpy_htod_f32(&acc_host, acc)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-pe acc h2d: {e}")))?;
        self.gpu_add_into(hidden, acc)?;
        Ok(())
    }

    /// **Generic MoE forward with a GPU-resident expert cache** — works for
    /// ANY arch whose routed experts are `HostQWeight3D` gate/up/down slabs
    /// (qwen35 `Qwen35RoutedExperts`, `MoeFfnCpuFused`, future GGUF arches).
    /// The GPU counterpart of `cpu_moe_qwen`: router+topk stay on device;
    /// expert ids resolve to VRAM slots (miss = async H2D promote of that
    /// expert's bundle); the chain runs through the device `*_id` kernels
    /// with a device-resident slot table. No x/w D2H — one stream sync and a
    /// 32-byte ids pull per call, then pure on-device compute.
    #[allow(clippy::too_many_arguments)]
    fn gpu_moe_cached(
        &self,
        cache: &mut GpuExpertCache,
        gate_inp: &CudaSlice<f32>,
        gate: &HostQWeight3D,
        up: &HostQWeight3D,
        down: &HostQWeight3D,
        n_expert: usize,
        n_expert_used: usize,
        x: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        w: &mut CudaSlice<f32>,
        gate_sc: &mut CudaSlice<f32>,
        up_sc: &mut CudaSlice<f32>,
        eout: &mut CudaSlice<f32>,
        acc: &mut CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let hidden_dim = down.rows;
        let cols = gate.cols;
        let n_used = n_expert_used;
        debug_assert_eq!(n_used, cache.n_used, "gpuxpert: top-k mismatch vs init");
        debug_assert_eq!(cols, up.cols, "gpuxpert: gate.cols != up.cols");
        debug_assert_eq!(down.cols, gate.rows, "gpuxpert: down.cols != gate.rows");

        // [1] Router GEMV (f32) + softmax-topk on GPU — identical to cpu_moe_qwen.
        let gi_bytes: &CudaSlice<u8> =
            unsafe { &*(gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>) };
        self.gpu_gemv_f32(x, gi_bytes, logits, n_expert, cols)?;
        self.gpu_moe_topk(logits, ids, w, n_expert, n_used)?;

        // [2] One sync, then pull ONLY the top-k ids (n_used × 4 B). x and w
        // stay resident on the device — the CPU path pulled all three.
        let prof = PROF_ON.load(Ordering::Relaxed);
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        self.ctx.sync()
            .map_err(|e| InfernixError::BackendError(format!("gpuxpert sync: {e}")))?;
        self.ctx.memcpy_dtoh_i32(&*ids, &mut cache.slot_host)
            .map_err(|e| InfernixError::BackendError(format!("gpuxpert ids d2h: {e}")))?;
        if let Some(t0) = t0 {
            PROF_MOE_SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // [3] Host-side slot resolution: O(1) map hit, else async H2D promote
        // of just this expert's (gate, up, down) bundle into a free/coldest slot.
        let key_base = gate.data.as_ptr() as usize;
        for kx in 0..n_used {
            let e = cache.slot_host[kx];
            if e < 0 || e as usize >= n_expert {
                return Err(InfernixError::BackendError(format!(
                    "gpuxpert: expert id {e} out of range (n_expert={n_expert})")));
            }
            let slot = cache.slot_for(&self.ctx, (key_base, e as u32),
                                      e as usize, gate, up, down)?;
            cache.slot_host[kx] = slot;   // swap id → slot for the H2D below
        }
        self.ctx.memcpy_htod_i32(&cache.slot_host, &mut cache.slot_ids)
            .map_err(|e| InfernixError::BackendError(format!("gpuxpert slot h2d: {e}")))?;

        // [4] Per-call weight views: real pool buffers + THIS layer's
        // fmt/blocks (pool pitch may be padded past this layer's stride).
        let gview = WtView { buf: &cache.gate.buf, rows: gate.rows, cols: gate.cols,
                             blocks: gate.blocks, fmt: gate.fmt,
                             expert_stride: cache.g_stride as u64 };
        let uview = WtView { buf: &cache.up.buf, rows: up.rows, cols: up.cols,
                             blocks: up.blocks, fmt: up.fmt,
                             expert_stride: cache.u_stride as u64 };
        let dview = WtView { buf: &cache.down.buf, rows: down.rows, cols: down.cols,
                             blocks: down.blocks, fmt: down.fmt,
                             expert_stride: cache.d_stride as u64 };
        let mmvq_ok = matches!(gate.fmt, FfnFormat::Q4_K)
            && matches!(up.fmt, FfnFormat::Q4_K)
            && gate.cols % 256 == 0
            && std::env::var("INFERNIX_NO_MMVQ").is_err();
        if mmvq_ok { self.gpu_quantize_q8_1(x, cols)?; }

        // [5] Per-expert chain — mirrors gpu_moe_ffn, reading the VRAM pool
        // through the device slot table (slot_ids[kx] picks each slab).
        for kx in 0..n_used {
            if mmvq_ok {
                self.gpu_gemv_q4k_mmvq_w(&gview, gate_sc, &cache.slot_ids, kx)?;
                self.gpu_gemv_q4k_mmvq_w(&uview, up_sc, &cache.slot_ids, kx)?;
            } else {
                self.gpu_gemv_bigrows_w(x, &gview, gate_sc, &cache.slot_ids, kx)?;
                self.gpu_gemv_bigrows_w(x, &uview, up_sc, &cache.slot_ids, kx)?;
            }
            self.gpu_silu_mul(gate_sc, up_sc)?;
            self.gpu_gemv_bigrows_w(gate_sc, &dview, eout, &cache.slot_ids, kx)?;
            self.gpu_moe_scale_accum(acc, eout, w, kx, hidden_dim)?;
        }

        // [6] residual add
        self.gpu_add_into(hidden, acc)?;
        Ok(())
    }

    /// **qwen35moe routed-MoE** — same fused-slab CPU offload as
    /// `cpu_moe_ffn_fused`, but the router (`gate_inp`) and the three expert
    /// slabs (`routed.gate/up/down`) are passed separately because the
    /// `Qwen35RoutedExperts` layout is not a `MoeFfnCpuFused`. Router GEMV +
    /// softmax-topk on GPU, expert SwiGLU chains on the CPU via rayon, weighted
    /// accumulate, then `hidden += moe_out` on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn cpu_moe_qwen(
        &self,
        gate_inp: &CudaSlice<f32>,
        routed: &Qwen35RoutedExperts,
        n_expert: usize,
        n_expert_used: usize,
        x: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        w: &mut CudaSlice<f32>,
        acc: &mut CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let hidden_dim = routed.down.rows;   // n_embd
        let inter = routed.gate.rows;        // n_ff_exp
        let cols = routed.gate.cols;         // n_embd (router + expert input dim)
        let n_used = n_expert_used;

        // [1] Router GEMV (f32 weights) + softmax-topk — both on GPU.
        let gi_bytes: &CudaSlice<u8> =
            unsafe { &*(gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>) };
        self.gpu_gemv_f32(x, gi_bytes, logits, n_expert, cols)?;
        if std::env::var("INX_DBG").is_ok() {
            self.validate_buffer(x, "moe.x(normed_ffn)", 0);
            self.validate_buffer(logits, "moe.router_logits", 0);
            eprintln!("  [moe] n_expert={n_expert} n_used={n_used} cols={cols} inter={inter} hidden_dim={hidden_dim}");
        }
        self.gpu_moe_topk(logits, ids, w, n_expert, n_used)?;

        let prof = PROF_ON.load(Ordering::Relaxed);
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };

        // [2] Stream sync before host reads (see cpu_moe_ffn_fused rationale).
        self.ctx.sync()
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-qwen sync-before-d2h: {e}")))?;

        let x_host = self.ctx.device_to_host(x)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-qwen x d2h: {e}")))?;
        let ids_host = {
            let mut tmp = vec![0i32; n_used];
            self.ctx.memcpy_dtoh_i32(&*ids, &mut tmp)
                .map_err(|e| InfernixError::BackendError(format!("cpu-moe-qwen ids d2h: {e}")))?;
            tmp
        };
        let w_host = self.ctx.device_to_host(w)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-qwen w d2h: {e}")))?;
        let t1 = if prof {
            let t = std::time::Instant::now();
            PROF_MOE_SYNC_NS.fetch_add(t.duration_since(t0.unwrap()).as_nanos() as u64, Ordering::Relaxed);
            Some(t)
        } else { None };

        // [3] Quantize the activation once to Q8_K (shared by gate + up GEMVs).
        debug_assert_eq!(cols, routed.up.cols, "cpu-moe-qwen: gate.cols != up.cols");
        debug_assert_eq!(routed.down.cols, inter, "cpu-moe-qwen: down.cols != gate.rows");
        let nb_x = cols / crate::cpu_moe::QK_K;
        let mut x_q8k = vec![0u8; nb_x * crate::cpu_moe::Q8_K_BYTES];
        crate::cpu_moe::quantize_row_q8_k(&x_host[..cols], &mut x_q8k);

        // [4] Phase-based parallel MoE (flat across experts × rows).
        // The old per-expert `par_iter` × inner `par_chunks` nesting only
        // reached ~2 of 16 cores (measured: 80 ms/token CPU experts at ~1 core);
        // splitting each projection over the FLAT (slot, row) space saturates
        // all 16 threads with one balanced work queue. Math is bit-identical.
        let gate_stride = routed.gate.expert_stride as usize;
        let up_stride   = routed.up.expert_stride   as usize;
        let down_stride = routed.down.expert_stride as usize;
        let fmt_gate = host_fmt(routed.gate.fmt)?;
        let fmt_up   = host_fmt(routed.up.fmt)?;
        let fmt_down = host_fmt(routed.down.fmt)?;

        let mut experts = vec![0usize; n_used];
        for kx in 0..n_used {
            let e = ids_host[kx] as usize;
            if e >= n_expert {
                return Err(InfernixError::BackendError(format!(
                    "cpu-moe-qwen: expert id {e} out of range (n_expert={n_expert})")));
            }
            experts[kx] = e;
        }

        use rayon::prelude::*;
        if prof {
            use std::sync::atomic::AtomicBool as AB;
            static ONCE: AB = AB::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                eprintln!("[prof] rayon::current_num_threads()={} (n_used={})",
                    rayon::current_num_threads(), n_used);
            }
        }

        // Phase A: gate + up for all experts (shared activation x_q8k). Flat
        // (slot, row) decomposition over a single work queue saturates all
        // threads; math is bit-identical regardless of the dispatch backend.
        // The spin pool keeps worker threads HOT across the ~160 dispatches per
        // token (vs rayon parking between each), matching llama.cpp's threadpool.
        let use_pool = crate::cpu_moe::spinpool_enabled();
        let nb_g = inter / crate::cpu_moe::QK_K;
        let g_q8k_stride = nb_g * crate::cpu_moe::Q8_K_BYTES;
        let mut gate_all = vec![0f32; n_used * inter];
        let mut up_all   = vec![0f32; n_used * inter];
        let mut g_q8k_all = vec![0u8; n_used * g_q8k_stride];
        let mut down_all = vec![0f32; n_used * hidden_dim];
        if routed.gate.repacked || routed.up.repacked {
            // Fast path: interleaved 8x8 repacked Q4_K GEMV for gate/up. Down is
            // Q6_K and stays on the per-row AVX2 path. Same flat parallelism.
            let tg0 = if prof { Some(std::time::Instant::now()) } else { None };
            if routed.gate.repacked {
                crate::cpu_moe::cpu_gemv_multi_repacked_q4k(
                    &routed.gate.data, gate_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut gate_all);
            } else {
                crate::cpu_moe::cpu_gemv_multi(
                    fmt_gate, &routed.gate.data, gate_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut gate_all);
            }
            let tg1 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_GATE_NS.fetch_add(t.duration_since(tg0.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            if routed.up.repacked {
                crate::cpu_moe::cpu_gemv_multi_repacked_q4k(
                    &routed.up.data, up_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut up_all);
            } else {
                crate::cpu_moe::cpu_gemv_multi(
                    fmt_up, &routed.up.data, up_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut up_all);
            }
            let tg2 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_UP_NS.fetch_add(t.duration_since(tg1.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            gate_all.par_chunks_mut(inter)
                .zip(up_all.par_chunks(inter))
                .zip(g_q8k_all.par_chunks_mut(g_q8k_stride))
                .for_each(|((g, u), q)| {
                    crate::cpu_moe::fused_swiglu_quantize_q8_k(g, u, q);
                });
            let tg3 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_SWIG_NS.fetch_add(t.duration_since(tg2.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            crate::cpu_moe::cpu_gemv_multi(
                fmt_down, &routed.down.data, down_stride, &experts,
                &g_q8k_all, g_q8k_stride, inter, hidden_dim, &mut down_all);
            if prof {
                PROF_MOE_DOWN_NS.fetch_add(tg3.unwrap().elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        } else {
            // Phase timers run on every dispatch backend (repacked / spin-pool
            // / plain rayon) so `INX_PROF` always prints the gate/up/swiglu/down
            // split — the 18 ms CPU-expert bucket is opaque without them.
            let tg0 = if prof { Some(std::time::Instant::now()) } else { None };
            if use_pool {
                crate::cpu_moe::cpu_gemv_multi_pool(
                    fmt_gate, &routed.gate.data, gate_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut gate_all);
            } else {
                crate::cpu_moe::cpu_gemv_multi(
                    fmt_gate, &routed.gate.data, gate_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut gate_all);
            }
            let tg1 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_GATE_NS.fetch_add(t.duration_since(tg0.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            if use_pool {
                crate::cpu_moe::cpu_gemv_multi_pool(
                    fmt_up, &routed.up.data, up_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut up_all);
            } else {
                crate::cpu_moe::cpu_gemv_multi(
                    fmt_up, &routed.up.data, up_stride, &experts,
                    &x_q8k, 0, cols, inter, &mut up_all);
            }
            let tg2 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_UP_NS.fetch_add(t.duration_since(tg1.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            if use_pool {
                crate::cpu_moe::swiglu_quantize_all_pool(
                    &mut gate_all, &up_all, &mut g_q8k_all, n_used, inter, g_q8k_stride);
            } else {
                gate_all.par_chunks_mut(inter)
                    .zip(up_all.par_chunks(inter))
                    .zip(g_q8k_all.par_chunks_mut(g_q8k_stride))
                    .for_each(|((g, u), q)| {
                        crate::cpu_moe::fused_swiglu_quantize_q8_k(g, u, q);
                    });
            }
            let tg3 = if prof {
                let t = std::time::Instant::now();
                PROF_MOE_SWIG_NS.fetch_add(t.duration_since(tg2.unwrap()).as_nanos() as u64, Ordering::Relaxed);
                Some(t)
            } else { None };
            if use_pool {
                crate::cpu_moe::cpu_gemv_multi_pool(
                    fmt_down, &routed.down.data, down_stride, &experts,
                    &g_q8k_all, g_q8k_stride, inter, hidden_dim, &mut down_all);
            } else {
                crate::cpu_moe::cpu_gemv_multi(
                    fmt_down, &routed.down.data, down_stride, &experts,
                    &g_q8k_all, g_q8k_stride, inter, hidden_dim, &mut down_all);
            }
            if prof {
                PROF_MOE_DOWN_NS.fetch_add(tg3.unwrap().elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // Weighted accumulation (cheap: n_used x hidden_dim mul-adds).
        let mut acc_host = vec![0f32; hidden_dim];
        for kx in 0..n_used {
            let weight = w_host[kx];
            let down = &down_all[kx * hidden_dim..(kx + 1) * hidden_dim];
            for i in 0..hidden_dim {
                let d = if down[i].is_finite() { down[i] } else { 0.0 };
                acc_host[i] += weight * d;
            }
        }

        let t2 = if prof {
            let t = std::time::Instant::now();
            PROF_MOE_CPU_NS.fetch_add(t.duration_since(t1.unwrap()).as_nanos() as u64, Ordering::Relaxed);
            Some(t)
        } else { None };

        // [5] H2D the accumulator + GPU residual add (same-stream ordered).
        self.ctx.memcpy_htod_f32(&acc_host, acc)
            .map_err(|e| InfernixError::BackendError(format!("cpu-moe-qwen acc h2d: {e}")))?;
        self.gpu_add_into(hidden, acc)?;
        if let Some(t2) = t2 {
            PROF_MOE_H2D_NS.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Expert-grouped routed FFN for a whole prefill chunk.
    ///
    /// Same maths as `m` back-to-back `cpu_moe_qwen` calls, different visit
    /// order. The per-token path reads a full expert slab for each of the `m*K`
    /// (token, slot) pairs; this sorts those pairs by expert so each slab is
    /// read once for the chunk. On Ornith-35B a layer's routed weights are
    /// ~453 MB, so at `m=1024` this replaces 8192 slab reads with at most 256.
    ///
    /// Bit-identical, and deliberately so — that is what makes it verifiable.
    /// The three ingredients are unchanged: the Q8_K quantization is per column,
    /// the dot products are the same `dot_product` over the same (row,
    /// activation) pairs, and the final weighted sum is re-ordered back into the
    /// original slot order via `pair_of` before accumulating. Reordering the
    /// accumulation instead would have been simpler and would have cost the
    /// byte-for-byte check, which is the only cheap way to prove a reordering
    /// like this did not quietly change the answer.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn cpu_moe_grouped(
        &self,
        routed: &Qwen35RoutedExperts,
        n_expert: usize,
        n_used: usize,
        m: usize,
        x_host: &[f32],
        ids_host: &[i32],
        w_host: &[f32],
        acc_host: &mut [f32],
        gs: &mut MoeGroupScratch,
    ) -> Result<()> {
        use rayon::prelude::*;
        let hidden_dim = routed.down.rows;   // n_embd
        let inter = routed.gate.rows;        // n_ff_exp
        let cols = routed.gate.cols;         // n_embd
        let p = m * n_used;
        if p == 0 { return Ok(()); }
        debug_assert_eq!(x_host.len(), m * cols);
        debug_assert_eq!(ids_host.len(), p);
        debug_assert_eq!(w_host.len(), p);
        debug_assert_eq!(acc_host.len(), m * hidden_dim);

        // ── [1] Quantize every column once (shared by gate and up) ──
        let nb_x = cols / crate::cpu_moe::QK_K;
        let x_stride = nb_x * crate::cpu_moe::Q8_K_BYTES;
        gs.x_q8k.clear();
        gs.x_q8k.resize(m * x_stride, 0u8);
        gs.x_q8k.par_chunks_mut(x_stride).enumerate().for_each(|(c, out)| {
            crate::cpu_moe::quantize_row_q8_k(&x_host[c * cols..(c + 1) * cols], out);
        });

        // ── [2] Counting sort of the (column, slot) pairs by expert ──
        // `offsets[e]` is where expert e's pairs start; the pairs themselves are
        // written in (column, slot) order within a group, so the sort is stable
        // and reproducible run to run.
        gs.counts.clear();
        gs.counts.resize(n_expert + 1, 0u32);
        for &id in ids_host {
            let e = id as usize;
            if id < 0 || e >= n_expert {
                return Err(InfernixError::BackendError(format!(
                    "cpu-moe-grouped: expert id {id} out of range (n_expert={n_expert})")));
            }
            gs.counts[e + 1] += 1;
        }
        for e in 0..n_expert { gs.counts[e + 1] += gs.counts[e]; }
        gs.act_idx.clear();
        gs.act_idx.resize(p, 0u32);
        gs.pair_of.clear();
        gs.pair_of.resize(p, 0u32);
        {
            // `cursor` walks each group's range as pairs are placed.
            let mut cursor = gs.counts.clone();
            for c in 0..m {
                for k in 0..n_used {
                    let flat = c * n_used + k;
                    let e = ids_host[flat] as usize;
                    let j = cursor[e] as usize;
                    cursor[e] += 1;
                    gs.act_idx[j] = c as u32;
                    gs.pair_of[flat] = j as u32;
                }
            }
        }
        // Compact to the DISTINCT experts actually hit. Empty ranges contribute
        // nothing but would still cost a work item per row block.
        gs.experts.clear();
        gs.offsets.clear();
        for e in 0..n_expert {
            if gs.counts[e + 1] > gs.counts[e] {
                if gs.offsets.is_empty() { gs.offsets.push(gs.counts[e]); }
                gs.experts.push(e as u32);
                gs.offsets.push(gs.counts[e + 1]);
            }
        }
        if gs.experts.is_empty() { return Ok(()); }

        // ── [3] gate + up, grouped ──
        let gate_stride = routed.gate.expert_stride as usize;
        let up_stride   = routed.up.expert_stride   as usize;
        let down_stride = routed.down.expert_stride as usize;
        let fmt_gate = host_fmt(routed.gate.fmt)?;
        let fmt_up   = host_fmt(routed.up.fmt)?;
        let fmt_down = host_fmt(routed.down.fmt)?;

        gs.gate_all.clear(); gs.gate_all.resize(p * inter, 0.0);
        gs.up_all.clear();   gs.up_all.resize(p * inter, 0.0);
        if routed.gate.repacked {
            crate::cpu_moe::cpu_gemv_grouped_repacked_q4k(
                &routed.gate.data, gate_stride, &gs.experts, &gs.offsets, &gs.act_idx,
                &gs.x_q8k, x_stride, cols, inter, &mut gs.gate_all);
        } else {
            crate::cpu_moe::cpu_gemv_grouped(
                fmt_gate, &routed.gate.data, gate_stride, &gs.experts, &gs.offsets,
                &gs.act_idx, &gs.x_q8k, x_stride, cols, inter, &mut gs.gate_all);
        }
        if routed.up.repacked {
            crate::cpu_moe::cpu_gemv_grouped_repacked_q4k(
                &routed.up.data, up_stride, &gs.experts, &gs.offsets, &gs.act_idx,
                &gs.x_q8k, x_stride, cols, inter, &mut gs.up_all);
        } else {
            crate::cpu_moe::cpu_gemv_grouped(
                fmt_up, &routed.up.data, up_stride, &gs.experts, &gs.offsets,
                &gs.act_idx, &gs.x_q8k, x_stride, cols, inter, &mut gs.up_all);
        }

        // ── [4] SwiGLU + re-quantize, per pair ──
        let nb_g = inter / crate::cpu_moe::QK_K;
        let g_stride = nb_g * crate::cpu_moe::Q8_K_BYTES;
        gs.g_q8k.clear(); gs.g_q8k.resize(p * g_stride, 0u8);
        gs.gate_all.par_chunks_mut(inter)
            .zip(gs.up_all.par_chunks(inter))
            .zip(gs.g_q8k.par_chunks_mut(g_stride))
            .for_each(|((g, u), q)| {
                crate::cpu_moe::fused_swiglu_quantize_q8_k(g, u, q);
            });

        // ── [5] down, grouped. Each pair consumes its OWN SwiGLU output, so the
        // activation index is the identity over the already-sorted pair list. ──
        if gs.ident.len() != p {
            gs.ident.clear();
            gs.ident.extend(0..p as u32);
        }
        gs.down_all.clear(); gs.down_all.resize(p * hidden_dim, 0.0);
        crate::cpu_moe::cpu_gemv_grouped(
            fmt_down, &routed.down.data, down_stride, &gs.experts, &gs.offsets,
            &gs.ident, &gs.g_q8k, g_stride, inter, hidden_dim, &mut gs.down_all);

        // ── [6] Weighted sum, back in the ORIGINAL slot order per column ──
        let down_all = &gs.down_all;
        let pair_of = &gs.pair_of;
        acc_host.par_chunks_mut(hidden_dim).enumerate().for_each(|(c, acc)| {
            acc.fill(0.0);
            for k in 0..n_used {
                let flat = c * n_used + k;
                let weight = w_host[flat];
                let j = pair_of[flat] as usize;
                let down = &down_all[j * hidden_dim..(j + 1) * hidden_dim];
                for i in 0..hidden_dim {
                    let d = if down[i].is_finite() { down[i] } else { 0.0 };
                    acc[i] += weight * d;
                }
            }
        });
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
        // Sigmoid vs softmax gate — llama.cpp `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
        // glm4-moe / cohere2moe / afmoe / DeepSeek-family default to sigmoid;
        // Mixtral / OLMoE / Qwen3-MoE / Llama4 use softmax. Same block/grid,
        // same argument list — only the function name flips.
        let func_name = if self.arch_variant.moe_gate_sigmoid {
            "moe_topk_sigmoid_f32"
        } else {
            "moe_topk_softmax_f32"
        };
        let func = module.load_function(func_name)
            .map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))?;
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
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))
    }

    /// Q4_K MoE mmvq — port of llama.cpp `mul_mat_vec_q` with `ids != nullptr`
    /// (mmvq.cu:510-512). Weight base = wt.buf + ids[k_idx] * expert_stride.
    /// Caller MUST have called `gpu_quantize_q8_1` on the input before this.
    fn gpu_gemv_q4k_mmvq_id(&self, wt: &QWeight3D, output: &mut CudaSlice<f32>,
                            ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        self.gpu_gemv_q4k_mmvq_w(&WtView::of(wt), output, ids, k_idx)
    }

    /// `gpu_gemv_q4k_mmvq_id` from a `WtView` (expert-cache path: real pool
    /// `buf` + this layer's fmt).
    fn gpu_gemv_q4k_mmvq_w(&self, wv: &WtView<'_>, output: &mut CudaSlice<f32>,
                           ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        debug_assert!(matches!(wv.fmt, FfnFormat::Q4_K));
        debug_assert!(wv.cols % 256 == 0);
        let module = self.ctx.get_module("gemv_q4k_mmvq")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k_mmvq not loaded".into()))?;
        let func = module.load_function("gemv_q4k_mmvq_id_q8_1_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_id_q8_1_f32: {e}")))?;
        let num_blocks = (wv.cols / 256) as i32;
        let cfg = LaunchConfig {
            grid_dim: (wv.rows as u32, 1, 1),
            block_dim: (32, 2, 1),
            shared_mem_bytes: 0,
        };
        let buf = unsafe { &*self.q8_1_act_buf.get() };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(wv.buf)
                .arg(buf)
                .arg(ids)
                .arg(&(k_idx as i32))
                .arg(&wv.expert_stride)
                .arg(output)
                .arg(&(wv.rows as i32))
                .arg(&num_blocks)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gemv_q4k_mmvq_id: {e}")))
    }

    /// Expert-indirect bigrows GEMV: weight slab chosen via ids[k_idx] on device.
    /// Same launch geometry as the dense bigrows path.
    fn gpu_gemv_bigrows_id(&self, input: &CudaSlice<f32>, wt: &QWeight3D, output: &mut CudaSlice<f32>,
                           ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        self.gpu_gemv_bigrows_w(input, &WtView::of(wt), output, ids, k_idx)
    }

    /// `gpu_gemv_bigrows_id` from a `WtView` (expert-cache path).
    fn gpu_gemv_bigrows_w(&self, input: &CudaSlice<f32>, wv: &WtView<'_>,
                          output: &mut CudaSlice<f32>,
                          ids: &CudaSlice<i32>, k_idx: usize) -> Result<()> {
        // MoE mmvq fast-path (Q4_K) — quantize activation to Q8_1 + call the
        // expert-indirect mmvq kernel. The quantize runs ONCE per gpu_gemv_id
        // call; for gate+up with the same input, the second call's quantize
        // is technically redundant but the cost is small vs the GEMV win.
        if std::env::var("INFERNIX_NO_MMVQ").is_err()
            && matches!(wv.fmt, FfnFormat::Q4_K)
            && wv.cols % 256 == 0
        {
            self.gpu_quantize_q8_1(input, wv.cols)?;
            return self.gpu_gemv_q4k_mmvq_w(wv, output, ids, k_idx);
        }

        let format_id: i32 = match wv.fmt {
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
        let rows = wv.rows as u32;
        let max_grid = ((rows + num_warps - 1) / num_warps).max(1);
        let grid_x = ((rows + num_warps * target_rpw - 1) / (num_warps * target_rpw))
            .max(48).min(max_grid);
        let smem = ((wv.cols as u32 + 15) & !15) + (wv.blocks as u32) * 4;
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(wv.buf)
                .arg(ids).arg(&(k_idx as i32)).arg(&wv.expert_stride)
                .arg(&(wv.rows as i32)).arg(&(wv.cols as i32)).arg(&(wv.blocks as i32))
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

    /// Mamba1 selective-SSM step (mamba / mamba-base arches).
    ///
    /// Differs from Mamba2 (see gpu_mamba2): in_proj emits x|z (z second half),
    /// conv runs over x only (xbc_off=0), B/C come from the ssm_x projection of
    /// the conv output, dt needs a SECOND projection (ssm_dt[dt_rank,d_inner]
    /// + bias, softplus), and A/D are per d_inner channel. Reference:
    /// llama.cpp/src/models/mamba.cpp:64-79 (shapes) and
    /// ggml/src/ggml-cpu/ops.cpp ssm_scan (is_mamba2=false branch).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn gpu_mamba1(
        &self,
        mb: &MambaWeights,
        xin: &CudaSlice<f32>,
        zx: &mut CudaSlice<f32>,
        xc: &mut CudaSlice<f32>,
        xdb: &mut CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        conv_state: &mut CudaSlice<f32>,
        ssm_state: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let ssm_x = mb.ssm_x.as_ref()
            .ok_or_else(|| InfernixError::BackendError("Mamba1: missing ssm_x weights".into()))?;
        let ssm_dt = mb.ssm_dt.as_ref()
            .ok_or_else(|| InfernixError::BackendError("Mamba1: missing ssm_dt weights".into()))?;
        // The scan kernel reads dt weights as raw f32 — a quantized ssm_dt
        // would be silently misread, so refuse instead (correctness > speed).
        if ssm_dt.fmt != FfnFormat::F32 {
            return Err(InfernixError::BackendError(format!(
                "Mamba1: ssm_dt is {:?}, scan kernel requires F32", ssm_dt.fmt)));
        }
        // Dump the INCOMING recurrent state (before any kernel touches it)
        if std::env::var("INFERNIX_DEBUG_MAMBA").is_ok() {
            {
                let f32_of = |bytes: &[u8]| -> Vec<f32> {
                    bytes.chunks_exact(4).take(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect()
                };
                let dtb = self.ctx.device_to_host_u8(&ssm_dt.buf).unwrap_or_default();
                eprintln!("[M1DBG] ssm_dt.buf[:4 as f32]={:?} bytes={}", f32_of(&dtb), dtb.len());
            }
            if let Ok(v) = self.ctx.device_to_host(&*conv_state) {
                eprintln!("[M1DBG] conv_state-in[:12]={:?} len={}", &v[..12.min(v.len())], v.len());
            }
            if let Ok(v) = self.ctx.device_to_host(&*ssm_state) {
                eprintln!("[M1DBG] ssm_state-in[:12]={:?} len={}", &v[..12.min(v.len())], v.len());
            }
        }

        // [1] in_proj: zx = ssm_in · x   → [x (d_inner) | z (d_inner)]
        self.gpu_gemv(xin, &mb.ssm_in.buf, zx, mb.ssm_in.rows, mb.ssm_in.cols, mb.ssm_in.blocks, mb.ssm_in.fmt)?;

        let module = self.ctx.get_module("mamba")
            .ok_or_else(|| InfernixError::BackendError("mamba module not loaded".into()))?;

        // [2] depthwise causal conv + SiLU over the x slice (xbc_off=0)
        {
            let func = module.load_function("ssm_conv_step_f32")
                .map_err(|e| InfernixError::BackendError(format!("ssm_conv_step_f32: {e}")))?;
            let cfg = LaunchConfig {
                grid_dim: (((mb.d_inner as u32) + 255) / 256, 1, 1),
                block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *xc).arg(conv_state)
                    .arg(&*zx).arg(&0i32)   // Mamba1: x is the FIRST half (x|z)
                    .arg(&mb.conv_w).arg(&mb.conv_b)
                    .arg(&(mb.d_inner as i32)).arg(&(mb.d_conv as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("ssm_conv_step_f32: {e}")))?;
        }

        // [3] xdb = ssm_x · xc  → [dt (dt_rank) | B (d_state) | C (d_state)]
        self.gpu_gemv(xc, &ssm_x.buf, xdb, ssm_x.rows, ssm_x.cols, ssm_x.blocks, ssm_x.fmt)?;

        // [4] selective scan step: dt = ssm_dt·dt_in + bias (softplus in kernel);
        //     state = state·exp(dt·A) + B·x·dt;  y = Σ state·C   (per channel)
        {
            let func = module.load_function("mamba1_scan_step_f32")
                .map_err(|e| InfernixError::BackendError(format!("mamba1_scan_step_f32: {e}")))?;
            let rows = mb.d_inner as u32;
            let warps_per_block = 4u32; // 128 threads — one warp per channel
            let grid = (rows + warps_per_block - 1) / warps_per_block;
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *y).arg(ssm_state)
                    .arg(&*xc).arg(&*xdb)
                    .arg(&ssm_dt.buf).arg(&mb.dt_b).arg(&mb.a)
                    .arg(&(mb.d_inner as i32)).arg(&(mb.d_state as i32))
                    .arg(&(ssm_dt.cols as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("mamba1_scan_step_f32: {e}")))?;
        }

        // [5] y = silu(z)·(y + D·x) — z lives in the SECOND half of zx
        {
            let func = module.load_function("mamba1_gate_f32")
                .map_err(|e| InfernixError::BackendError(format!("mamba1_gate_f32: {e}")))?;
            let cfg = LaunchConfig {
                grid_dim: (((mb.d_inner as u32) + 255) / 256, 1, 1),
                block_dim: (256, 1, 1), shared_mem_bytes: 0,
            };
            unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(&mut *y).arg(&*xc).arg(&*zx).arg(&(mb.d_inner as i32))
                    .arg(&mb.d).arg(&(mb.d_inner as i32))
                    .launch(cfg)
            }.map_err(|e| InfernixError::BackendError(format!("mamba1_gate_f32: {e}")))?;
        }

        // [6] out_proj: out = ssm_out · y
        self.gpu_gemv(y, &mb.ssm_out.buf, out, mb.ssm_out.rows, mb.ssm_out.cols, mb.ssm_out.blocks, mb.ssm_out.fmt)?;
        // Mamba1 op-by-op debug (temporary — numpy crosscheck)
        if std::env::var("INFERNIX_DEBUG_MAMBA").is_ok() {
            let dmp = |nm: &str, b: &CudaSlice<f32>| {
                if let Ok(v) = self.ctx.device_to_host(b) {
                    let n: f32 = v.iter().take(16).map(|x| x * x).sum();
                    let full: f32 = v.iter().map(|x| x * x).sum();
                    let amax: f32 = v.iter().fold(0f32, |a, x| a.max(x.abs()));
                    let cnt = v.len();
                    eprintln!("[M1DBG] {nm}[:16]={:?} norm16={:.4} full_norm={:.4} absmax={:.4} len={}", &v[..16.min(v.len())], n.sqrt(), full.sqrt(), amax, cnt);
                }
            };
            eprintln!("[M1DBG] ssm_out rows={} cols={} blocks={} fmt={:?}",
                      mb.ssm_out.rows, mb.ssm_out.cols, mb.ssm_out.blocks, mb.ssm_out.fmt);
            eprintln!("[M1DBG] d_inner={} d_state={} d_conv={} dt_rank={}",
                      mb.d_inner, mb.d_state, mb.d_conv, ssm_dt.cols);
            {
                let stat = |nm: &str, b: &CudaSlice<f32>| {
                    if let Ok(v) = self.ctx.device_to_host(b) {
                        let (mut ai, mut av) = (0usize, 0f32);
                        for (i, x) in v.iter().enumerate() { if x.abs() > av { av = x.abs(); ai = i; } }
                        eprintln!("[M1DBG] {nm} len={} argmax={} absmax={:.5} val={:.5}", v.len(), ai, av, v[ai]);
                    }
                };
                stat("zx", zx); stat("xc", xc); stat("xdb", xdb); stat("y_pre_out", y);
                stat("D", &mb.d); stat("dt_b", &mb.dt_b); stat("A", &mb.a);
            }
            if let Ok(v) = self.ctx.device_to_host(&*xdb) {
                eprintln!("[M1DBG] xdb_full={:?}", &v[..80.min(v.len())]);
            }
            if let Ok(v) = self.ctx.device_to_host(&*zx) {
                let zoff = 1536usize;
                eprintln!("[M1DBG] z_full[:16]={:?} z[0..4]={:?}", &v[zoff..zoff+16.min(v.len()-zoff)], &v[zoff..zoff+4]);
            }
            if let Ok(v) = self.ctx.device_to_host(&*xc) {
                eprintln!("[M1DBG] xc_full[:16]={:?}", &v[..16.min(v.len())]);
            }
            dmp("y", y); dmp("out", out);

        }
        Ok(())
    }

    /// LM head GEMV — persistent kernel: one block per SM, input stays in smem across ALL rows.
    /// This eliminates the block scheduling overhead for 151936 rows.
    fn gpu_lm_head(&self, input: &CudaSlice<f32>, weight: &CudaSlice<half::f16>, output: &mut CudaSlice<f32>,
                   rows: usize, cols: usize) -> Result<()> {
        // Every kernel below stages the whole activation row in shared memory, so
        // each is only launchable while that staging fits the 48 KB per-block
        // default. Check the budget UP FRONT rather than launching and testing
        // the result: `launch()` surfaces synchronous config errors, but a kernel
        // that actually faults returns Ok here and only reports at the next sync.
        // So `if res.is_ok()` cannot be relied on to trigger a fallback — an
        // explicit precondition can. Without this, a model with hidden > 7864
        // silently fails the Q5_0 head (smem = cols*6.25) on every token.
        const LM_SMEM_LIMIT: u32 = 48 * 1024;

        // Prefer the Q5_0 LM head: 2.9× less DRAM than f16 (the LM head is the
        // single largest weight read per token). Same many-rows-per-block design
        // as gemv_f16_v3, but dp4a over Q5_0 with a once-per-block activation
        // quantize. Falls through to the f16 kernels if unavailable.
        let q50_smem = (cols as u32) * 4 + (self.lm_head_blocks as u32) * 72;
        if let Some(q50) = self.lm_head_q50.as_ref().filter(|_| q50_smem <= LM_SMEM_LIMIT) {
            if let Some(module) = self.ctx.get_module("gemv_unified") {
                if let Ok(func) = module.load_function("gemv_q5_0_lmhead") {
                    let num_blocks = self.lm_head_blocks;            // cols/32
                    let rows_per_block = 8u32 * 100u32;              // 8 warps × ROWS_PER_WARP
                    let nblocks = ((rows as u32 + rows_per_block - 1) / rows_per_block).max(1);
                    let cfg = LaunchConfig { grid_dim: (nblocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: q50_smem };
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

        // Everything past this point reads `rows * cols` f16 elements straight
        // out of `weight`. Some constructors (qwen35moe) deliberately install a
        // ONE-ELEMENT stub here because their forward uses a different head, so
        // reaching this code with such a buffer is a multi-hundred-MB
        // out-of-bounds read — garbage logits if it lands in mapped memory, an
        // illegal-address fault far from the real cause if it does not. Nothing
        // in the type system distinguishes a stub from a real tensor, so check
        // the length and fail loudly instead of producing silent nonsense.
        let need = rows * cols;
        if weight.len() < need {
            return Err(InfernixError::BackendError(format!(
                "lm_head f16 fallback needs {} elements ({}x{}) but the weight buffer holds {}. \
                 This architecture installs a stub lm_head and must not reach gpu_lm_head — \
                 its forward path is expected to use its own output head.",
                need, rows, cols, weight.len())));
        }
        if (cols * 4) as u32 > LM_SMEM_LIMIT {
            return Err(InfernixError::BackendError(format!(
                "lm_head f16 needs {} B of shared memory for a {}-wide activation row, \
                 over the {} B per-block limit.", cols * 4, cols, LM_SMEM_LIMIT)));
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
        self.gpu_rope_v(&mut data.as_view_mut(), &self.pos_buf.as_view(),
                        num_heads, head_dim, freq_base)
    }

    /// View-taking RoPE. `pos` is a 1-element device view holding the absolute
    /// token position — the single-token path passes `pos_buf`, the N-token
    /// batched prefill path passes column `c` of its packed position vector so
    /// all N tokens can be RoPE'd without an htod round-trip per token.
    fn gpu_rope_v(&self, data: &mut CudaViewMut<'_, f32>, pos: &CudaView<'_, i32>,
                  num_heads: usize, head_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope")
            .ok_or_else(|| InfernixError::BackendError("rope not loaded".into()))?;
        let func = module.load_function("rope_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data).arg(pos)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32)).arg(&freq_base)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope: {}", e)))
    }

    /// Fused RoPE + cache store — applies RoPE on src and writes directly to cache.
    /// Replaces `gpu_rope(k) + gpu_store_cache(k_cache, k)` (2 launches → 1).
    fn gpu_rope_and_store(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>,
                           num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        self.gpu_rope_and_store_v(cache, &src.as_view(), &self.pos_buf.as_view(),
                                  num_kv_heads, head_dim, kv_dim, freq_base)
    }

    /// View-taking fused RoPE + K-cache store (f32 cache). See `gpu_rope_v` for
    /// why `pos` is a view.
    fn gpu_rope_and_store_v(&self, cache: &mut CudaSlice<f32>, src: &CudaView<'_, f32>,
                            pos: &CudaView<'_, i32>,
                            num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("fused_rope_store")
            .ok_or_else(|| InfernixError::BackendError("fused_rope_store not loaded".into()))?;
        let func = module.load_function("rope_and_store_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos)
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

    /// Multi-section / IM-RoPE for Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.5-MoE /
    /// Qwen3-Next / Kimi Linear. `sections` is a [4]-element CudaSlice<i32>
    /// holding the section pair-counts; for pure text models, `pos_buf` should
    /// have all four entries equal to the token position.
    ///
    /// `is_imrope = 1` for Qwen3-family (mod-3 interleaved); `0` for standard
    /// mRoPE (contiguous ranges).
    ///
    /// Returns a clear error if the `rope_multi` module wasn't loaded for
    /// this model — set `arch_variant.use_rope_multi = true` and retry.
    /// In-place logistic sigmoid. Used at qwen35moe.cpp:387 — `beta = sigmoid(beta_raw)`.
    /// Buffer is read+written; size in elements.
    /// Both Gated-DeltaNet gates for `n` packed token columns in one launch.
    ///
    /// Replaces, per token per layer: two device-to-device copies plus
    /// `sigmoid_inplace`, `add_bias_softplus_inplace` and `mul_inplace`. On a
    /// 24-recurrent-layer model at N=8 that is 936 launches per chunk collapsed
    /// into 24.
    fn gpu_gdn_gates_batch(&self, beta: &mut CudaSlice<f32>, g: &mut CudaSlice<f32>,
                           dt_bias: &CudaSlice<f32>, ssm_a: &CudaSlice<f32>,
                           nv: usize, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded — qwen3.5-family arch needed.".into()))?;
        let func = module.load_function("gdn_gates_batch_f32")
            .map_err(|e| InfernixError::BackendError(format!("gdn_gates_batch_f32: {e}")))?;
        let total = (nv * n) as u32;
        let cfg = LaunchConfig {
            grid_dim: ((total + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let g_ptr = g as *mut CudaSlice<f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(beta).arg(&mut *g_ptr).arg(dt_bias).arg(ssm_a)
                .arg(&(nv as i32)).arg(&(total as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gdn_gates_batch: {e}")))
    }


    /// `buf *= sigmoid(gate[0])` with the gate left in device memory.
    ///
    /// Replaces a sync + 4-byte D2H + host sigmoid that ran once per MoE layer
    /// per token. Keeping the scalar on device is also what makes the routed-MoE
    /// forward capturable into a CUDA graph, since a stream sync inside a
    /// capture region raises CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED.
    #[cfg(feature = "cuda")]
    fn gpu_sigmoid_scale_inplace(&self, buf: &mut CudaSlice<f32>,
                                 gate: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError("qwen35_elementwise not loaded".into()))?;
        let func = module.load_function("sigmoid_scale_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("sigmoid_scale_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(gate).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("sigmoid_scale_inplace: {e}")))
    }

    fn gpu_sigmoid_inplace(&self, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded — qwen3.5-family arch needed.".into()
            ))?;
        let func = module.load_function("sigmoid_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("sigmoid_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("sigmoid_inplace: {e}")))
    }

    /// In-place softplus `log(1+exp(x))`. Used at qwen35moe.cpp:395 —
    /// `alpha_softplus = softplus(alpha + ssm_dt)`. For the standard pattern of
    /// "add bias then softplus" prefer the fused variant
    /// [`gpu_add_bias_softplus_inplace`] which does both in one launch.
    fn gpu_softplus_inplace(&self, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded.".into()
            ))?;
        let func = module.load_function("softplus_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("softplus_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("softplus_inplace: {e}")))
    }

    /// Fused bias-add + softplus, in place. Matches the qwen35moe.cpp:394-395
    /// pair so the LinearGdn dispatcher can call ONE kernel where llama.cpp
    /// has two ggml ops (`ggml_add` + `ggml_softplus`).
    fn gpu_add_bias_softplus_inplace(
        &self,
        buf: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded.".into()
            ))?;
        let func = module.load_function("add_bias_softplus_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_bias_softplus_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(bias).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_bias_softplus_inplace: {e}")))
    }

    /// Fused sigmoid-gated multiply: `output[i] = up[i] * sigmoid(gate[i])`.
    /// Used by Qwen 3.5 standard-attn layers per qwen35moe.cpp:348-351, where
    /// the attention output `attn` is gated by the second half of the wq
    /// projection (the Q+gate split). One launch per layer.
    fn gpu_fused_sigmoid_mul(
        &self,
        output: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("fused_sigmoid_mul")
            .ok_or_else(|| InfernixError::BackendError(
                "fused_sigmoid_mul not loaded — qwen3.5-family standard-attn layer needs it.".into()
            ))?;
        let func = module.load_function("fused_sigmoid_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("fused_sigmoid_mul_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(up).arg(gate).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_sigmoid_mul: {e}")))
    }

    /// Per-head L2 normalization. Used by Gated DeltaNet to L2-norm Q and K
    /// before the linear-attention step. One launch normalizes either Q or K
    /// in place; call twice per layer.
    ///
    /// Layout: x[head_dim, n_heads] row-major flat — `head_dim` elements
    /// per head, `n_heads` heads.
    /// Per-head L2-norm on the `[offset, offset + head_dim*n_heads)` sub-region
    /// of `x` (so Q and K can be normalized as views into the conv-output
    /// buffer without copying). `offset == 0` normalizes from the start.
    fn gpu_l2_norm_per_head(
        &self,
        x: &mut CudaSlice<f32>,
        offset: usize,
        head_dim: usize,
        n_heads: usize,
        eps: f32,
    ) -> Result<()> {
        let module = self.ctx.get_module("l2_norm_per_head")
            .ok_or_else(|| InfernixError::BackendError(
                "l2_norm_per_head not loaded — Gated DeltaNet kernels auto-load it.".into()
            ))?;
        let func = module.load_function("l2_norm_per_head_f32")
            .map_err(|e| InfernixError::BackendError(format!("l2_norm_per_head_f32: {e}")))?;
        let block = (head_dim.min(256).next_power_of_two().max(32)) as u32;
        let cfg = LaunchConfig {
            grid_dim: (n_heads as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut view = x.slice_mut(offset..offset + head_dim * n_heads);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut view)
                .arg(&(head_dim as i32)).arg(&(n_heads as i32))
                .arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("l2_norm_per_head: {e}")))
    }

    /// Qwen 3.5 **Gated DeltaNet** single-token step — consumes (q, k, v, g, beta)
    /// and updates the recurrent state in place, producing per-head linear-attn
    /// output. GDA variant (g per-head) which is what Qwen 3.5 / 3.5-MoE /
    /// 3-Next use. Kimi Linear's KDA variant (g per state-dim) is a future kernel.
    ///
    /// Caller is responsible for:
    ///   1. Conv1d preprocessing (gpu_gdn_conv_qwen35)
    ///   2. SiLU on the conv output
    ///   3. Splitting conv output into q/k/v slices
    ///   4. L2-norm on q and k (separate kernel — TODO add)
    ///   5. After: gated-norm output (RMSNorm(out) * silu(z)) + ssm_out projection
    /// `q`, `k`, `v` are contiguous sub-regions of the conv-output buffer `xc`
    /// (q at `q_off`, k at `k_off`, v at `v_off`), passed as views so no copy
    /// is needed. q/k each span `h_k*s_v`, v spans `h_v*s_v`.
    fn gpu_gdn_step_qwen35(
        &self,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        xc: &CudaSlice<f32>,
        q_off: usize, k_off: usize, v_off: usize,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        s_v: usize, h_v: usize, h_k: usize,
    ) -> Result<()> {
        self.gdn_step_inner(state, out, xc, q_off, k_off, v_off,
                            &g.as_view(), &beta.as_view(), s_v, h_v, h_k)
    }

    /// `gpu_gdn_step_qwen35` with the two gate vectors as views, so the batched
    /// prefill can point them at column `c` of the packed gate buffers instead
    /// of copying 2 x n_v_heads floats into per-token scratch first. Everything
    /// else is identical — the kernel reads `q/k/v` as views already.
    #[allow(clippy::too_many_arguments)]
    fn gpu_gdn_step_qwen35_v(
        &self,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        xc: &CudaSlice<f32>,
        q_off: usize, k_off: usize, v_off: usize,
        g: &CudaView<'_, f32>,
        beta: &CudaView<'_, f32>,
        s_v: usize, h_v: usize, h_k: usize,
    ) -> Result<()> {
        self.gdn_step_inner(state, out, xc, q_off, k_off, v_off, g, beta, s_v, h_v, h_k)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_inner(
        &self,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        xc: &CudaSlice<f32>,
        q_off: usize, k_off: usize, v_off: usize,
        g: &CudaView<'_, f32>,
        beta: &CudaView<'_, f32>,
        s_v: usize, h_v: usize, h_k: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("gdn_step_qwen35")
            .ok_or_else(|| InfernixError::BackendError(
                "gdn_step_qwen35 not loaded — qwen3.5 family arch needed.".into()
            ))?;
        let func = module.load_function("gdn_step_gda_qwen35_f32")
            .map_err(|e| InfernixError::BackendError(format!("gdn_step_gda_qwen35_f32: {e}")))?;
        let total = (s_v * h_v) as u32;
        let cfg = LaunchConfig {
            grid_dim: ((total + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let scale: f32 = 1.0 / (s_v as f32).sqrt();
        let q = xc.slice(q_off..q_off + h_k * s_v);
        let k = xc.slice(k_off..k_off + h_k * s_v);
        let v = xc.slice(v_off..v_off + h_v * s_v);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(state).arg(out)
                .arg(&q).arg(&k).arg(&v).arg(g).arg(beta)
                .arg(&scale)
                .arg(&(s_v as i32)).arg(&(h_v as i32)).arg(&(h_k as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gdn_step_qwen35: {e}")))
    }

    /// Qwen 3.5 **Gated DeltaNet** 1D-conv step (single-token autoregressive).
    /// NOT state-space models — Gated DeltaNet is a linear attention variant
    /// (Yang et al.). llama.cpp reuses `SSM_*`-named GGUF slots as storage so
    /// the metadata strings say `ssm.*` but the algorithm is DeltaNet.
    /// See research notes / kernel docstring in `infernix-tensor` for details.
    ///
    /// The state buffer is the same depthwise-conv-shaped `conv_state[il]`
    /// from `self.conv_state` (same shape as Falcon-H1's Mamba2 conv state);
    /// the kernel mutates it in place via channel-major shift-left + append.
    ///
    /// Returns clean error if the qwen35 GDN-conv module wasn't loaded —
    /// the arch-gated block only loads it for qwen3.5-family arches.
    fn gpu_gdn_conv_qwen35(
        &self,
        xc: &mut CudaSlice<f32>,
        conv_state: &mut CudaSlice<f32>,
        x_new: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        conv_dim: usize,
        d_conv: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("gdn_conv_qwen35")
            .ok_or_else(|| InfernixError::BackendError(
                "gdn_conv_qwen35 not loaded — set arch_variant.use_rope_multi=true \
                 && arch_variant.rope_is_imrope=true (qwen3.5-family auto-loads \
                 this when Gated DeltaNet kernels are needed).".into()
            ))?;
        let func = module.load_function("gdn_conv_step_qwen35_f32")
            .map_err(|e| InfernixError::BackendError(format!("gdn_conv_step_qwen35_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((conv_dim as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(xc).arg(conv_state).arg(x_new).arg(w)
                .arg(&(conv_dim as i32)).arg(&(d_conv as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("gdn_conv_qwen35: {e}")))
    }

    fn gpu_rope_multi(&self, data: &mut CudaSlice<f32>,
                      sections: &CudaSlice<i32>,
                      num_heads: usize, head_dim: usize,
                      freq_base: f32, is_imrope: bool) -> Result<()> {
        let total = num_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope_multi")
            .ok_or_else(|| InfernixError::BackendError(
                "rope_multi not loaded — model needs multi-section RoPE \
                 (Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3-Next / Kimi Linear). \
                 Set arch_variant.use_rope_multi=true and retry.".into()))?;
        let func = module.load_function("rope_multi_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_multi_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let is_imrope_i = if is_imrope { 1i32 } else { 0i32 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data).arg(&self.pos_buf).arg(sections)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32))
                .arg(&freq_base).arg(&is_imrope_i)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_multi: {e}")))
    }

    /// **Partial** multi-section RoPE (Qwen3.5 standard-attn). Only the first
    /// `n_rot` of each head's `head_dim` dims rotate; the rest pass through.
    /// Takes an explicit `pos` buffer (the qwen35moe scratch holds its own
    /// 4-stream `pos4`, since `self.pos_buf` is a 1-element buffer).
    fn gpu_rope_multi_partial(&self, data: &mut CudaSlice<f32>,
                              pos: &CudaSlice<i32>, sections: &CudaSlice<i32>,
                              num_heads: usize, head_dim: usize, n_rot: usize,
                              freq_base: f32, is_imrope: bool) -> Result<()> {
        let total = num_heads * (n_rot / 2);
        let module = self.ctx.get_module("rope_multi")
            .ok_or_else(|| InfernixError::BackendError(
                "rope_multi not loaded — qwen3.5-family partial rotary needs it.".into()))?;
        let func = module.load_function("rope_multi_partial_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_multi_partial_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let is_imrope_i = if is_imrope { 1i32 } else { 0i32 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data).arg(pos).arg(sections)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32)).arg(&(n_rot as i32))
                .arg(&freq_base).arg(&is_imrope_i)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_multi_partial: {e}")))
    }

    /// In-place SiLU `x*sigmoid(x)` over `n` elements (qwen35_elementwise module).
    fn gpu_silu_inplace(&self, buf: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded.".into()))?;
        let func = module.load_function("silu_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("silu_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("silu_inplace: {e}")))
    }

    /// Element-wise in-place multiply `buf[i] *= other[i]` (qwen35_elementwise).
    fn gpu_mul_inplace(&self, buf: &mut CudaSlice<f32>, other: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded.".into()))?;
        let func = module.load_function("mul_inplace_f32")
            .map_err(|e| InfernixError::BackendError(format!("mul_inplace_f32: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(buf).arg(other).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("mul_inplace: {e}")))
    }

    /// De-interleave the Qwen3.5 standard-attn fused Q+gate projection into two
    /// contiguous [head_dim, n_head] buffers (qwen35_elementwise module).
    fn gpu_qwen35_split_qg(&self, qg: &CudaSlice<f32>,
                           q: &mut CudaSlice<f32>, gate: &mut CudaSlice<f32>,
                           head_dim: usize, n_head: usize) -> Result<()> {
        let module = self.ctx.get_module("qwen35_elementwise")
            .ok_or_else(|| InfernixError::BackendError(
                "qwen35_elementwise not loaded.".into()))?;
        let func = module.load_function("qwen35_split_qg_f32")
            .map_err(|e| InfernixError::BackendError(format!("qwen35_split_qg_f32: {e}")))?;
        let total = head_dim * n_head;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(qg).arg(q).arg(gate)
                .arg(&(head_dim as i32)).arg(&(n_head as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("qwen35_split_qg: {e}")))
    }

    /// Multi-section RoPE fused with K-cache store. Same as
    /// `gpu_rope_multi` but writes the rotated K directly into the cache
    /// slot at `pos_buf[0] * kv_dim` (the text-stream position).
    fn gpu_rope_multi_and_store(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>,
                                sections: &CudaSlice<i32>,
                                num_kv_heads: usize, head_dim: usize, kv_dim: usize,
                                freq_base: f32, is_imrope: bool) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("rope_multi")
            .ok_or_else(|| InfernixError::BackendError(
                "rope_multi not loaded — set arch_variant.use_rope_multi=true.".into()))?;
        let func = module.load_function("rope_multi_and_store_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_multi_and_store: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let is_imrope_i = if is_imrope { 1i32 } else { 0i32 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf).arg(sections)
                .arg(&(num_kv_heads as i32)).arg(&(head_dim as i32)).arg(&(kv_dim as i32))
                .arg(&freq_base).arg(&is_imrope_i)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rope_multi_and_store: {e}")))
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
    /// Is this layer a sliding-window attention layer, and if so how many KV
    /// rows does it attend at `pos`? Returns `pos + 1` (full attention) for
    /// non-SWA layers or when the window has not filled yet. Pattern semantics
    /// match llama.cpp `set_swa_pattern`: layer `il` is SWA iff
    /// `il % pattern < pattern - 1` (pattern 0 ⇒ every layer is SWA).
    fn swa_window_len(&self, layer_idx: usize, pos: usize) -> Option<usize> {
        let w = self.arch_variant.sliding_window;
        if w == 0 { return None; }
        let pat = self.arch_variant.swa_pattern as usize;
        let is_swa = pat == 0 || (layer_idx % pat) < pat - 1;
        if !is_swa { return None; }
        let full = pos + 1;
        Some(full.min(w))
    }

    fn gpu_attn_decode(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                       output: &mut CudaSlice<f32>, kv_len: usize) -> Result<()> {
        let kvd = self.kv_dim;
        let k_view = k.slice(0..kv_len * kvd);
        let v_view = v.slice(0..kv_len * kvd);
        self.gpu_attn_decode_w(q, &k_view, &v_view, output, kv_len, kv_len)
    }

    /// SWA-aware decode attention: `kv_len` rows are attended starting at row
    /// `kv_stride - kv_len` of the cache slab (i.e. the TAIL of the window).
    /// Full-cache callers use kv_len == kv_stride. `k`/`v` must be pre-sliced
    /// to start at the window's first row.
    fn gpu_attn_decode_w(&self, q: &CudaSlice<f32>, k: &CudaView<'_, f32>, v: &CudaView<'_, f32>,
                       output: &mut CudaSlice<f32>, kv_len: usize, kv_stride: usize) -> Result<()> {
        let module = self.ctx.get_module("flash_attn")
            .ok_or_else(|| InfernixError::BackendError("flash_attn not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        // Flash-decoding shared layout (see flash_attn_decode_f32): Q + per-warp
        // {m,l} + per-warp O. 8 warps → (head_dim + 2*8 + 8*head_dim)*4 bytes.
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let kvd = self.kv_dim;
        let k_win = k.slice((kv_stride - kv_len) * kvd..kv_stride * kvd);
        let v_win = v.slice((kv_stride - kv_len) * kvd..kv_stride * kvd);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(&k_win).arg(&v_win)
                .arg(&(kv_len as i32))
                .arg(&(kv_stride as i32))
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

    /// Rows-batched `gpu_fused_residual_rmsnorm`: one block per row, so an
    /// `n_rows`-column prefill chunk costs ONE launch instead of `n_rows`.
    ///
    /// Requires the three row-varying buffers to be contiguous and column-major
    /// with stride `hidden_dim`, which is exactly how `PrefillBatch` lays them
    /// out. `weight` is shared across rows and is not offset.
    fn gpu_fused_residual_rmsnorm_rows(&self, hidden: &mut CudaViewMut<f32>,
                                       residual: &CudaView<f32>, weight: &CudaSlice<f32>,
                                       output: &mut CudaViewMut<f32>, n_rows: usize) -> Result<()> {
        let module = self.ctx.get_module("fused_residual_norm")
            .ok_or_else(|| InfernixError::BackendError("fused_residual_norm not loaded".into()))?;
        let func = module.load_function("fused_residual_rmsnorm_rows")
            .map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm_rows: {}", e)))?;
        let hidden_dim = self.spec.hidden_size;
        // Same hardcoded eps as the single-row kernel above. Keep them in lockstep:
        // a mismatch here would silently change prefill numerics only.
        let eps = 1e-5f32;
        let cfg = LaunchConfig { grid_dim: (n_rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(hidden).arg(residual).arg(weight)
                .arg(&(hidden_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm_rows: {}", e)))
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

    /// Fully view-taking fused residual-add + RMSNorm. `hidden += residual`
    /// in place, then `out = RMSNorm(hidden) * weight`. All three activation
    /// operands are views so the N-token batched prefill path can address
    /// column `c` of its packed `n * hidden_dim` buffers directly.
    fn gpu_fused_residual_rmsnorm_v(&self, hidden: &mut CudaViewMut<'_, f32>,
                                    residual: &CudaView<'_, f32>,
                                    weight: &CudaSlice<f32>,
                                    out: &mut CudaViewMut<'_, f32>,
                                    hidden_dim: usize) -> Result<()> {
        let module = self.ctx.get_module("fused_residual_norm")
            .ok_or_else(|| InfernixError::BackendError("fused_residual_norm not loaded".into()))?;
        let func = module.load_function("fused_residual_rmsnorm")
            .map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm: {}", e)))?;
        let eps = 1e-5f32;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(out).arg(hidden).arg(residual).arg(weight)
                .arg(&(hidden_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm_v: {}", e)))
    }

    /// Fused SiLU + mul in-place: gate = silu(gate) * up
    fn gpu_silu_mul(&self, gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>) -> Result<()> {
        let n = gate.len();
        self.gpu_silu_mul_n(gate, up, n)
    }

    /// `gate[0..n] = silu(gate[0..n]) * up[0..n]`. Explicit length so callers
    /// whose buffers are allocated for a worst-case dimension (the N-token
    /// batched prefill scratch is sized `MAX_N * max_inter`) can operate on the
    /// live `n_tokens * inter` prefix only.
    fn gpu_silu_mul_n(&self, gate: &mut CudaSlice<f32>, up: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("fused_silu_mul_mod")
            .ok_or_else(|| InfernixError::BackendError("fused_silu_mul_mod not loaded".into()))?;
        let func = module.load_function("fused_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("fused_silu_mul: {}", e)))?;
        debug_assert!(n <= gate.len() && n <= up.len());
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
        let n = a.len();
        self.gpu_add_into_v(&mut a.as_view_mut(), b, n)
    }

    /// Both-views in-place add: `a[0..n] += b[0..n]`.
    ///
    /// The qwen35 batched prefill needs this because BOTH operands are windows
    /// into packed N-token buffers — the residual stream and the sub-block
    /// output. Adding them as one launch over `n * n_embd` rather than N
    /// per-column launches is the whole point.
    fn gpu_add_into_vv(&self, a: &mut CudaViewMut<'_, f32>, b: &CudaView<'_, f32>,
                       n: usize) -> Result<()> {
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let a_ptr = a as *mut CudaViewMut<'_, f32>;
        let a_const = a as *const CudaViewMut<'_, f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *a_ptr).arg(&(*a_const).as_view()).arg(b).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))
    }

    /// View-taking in-place add: `a[0..n] += b[0..n]`. Used by the N-token
    /// batched prefill path to add a per-row bias vector into one column of a
    /// packed activation buffer without a device-to-device copy.
    fn gpu_add_into_v(&self, a: &mut CudaViewMut<'_, f32>, b: &CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let a_ptr = a as *mut CudaViewMut<'_, f32>;
        let a_const = a as *const CudaViewMut<'_, f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *a_ptr).arg(&(*a_const).as_view()).arg(b).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_f32: {}", e)))
    }

    /// Q/K/V bias adds in ONE launch instead of three.
    ///
    /// The three bias vectors total ~4.6 KB on Qwen2.5-0.5B, so each of the
    /// three `add_f32` launches they used to take was almost pure launch
    /// overhead. On the 12 layers per token that miss the fused-QKV kernel
    /// (q4_k_m stores `attn_v` as Q8_0 while q/k are Q5_0) that is 36
    /// `add_f32` launches per token, of which 24 are avoidable.
    ///
    /// Bit-exact: same per-element add, just a different grid.
    fn gpu_add_bias3(&self, q: &mut CudaSlice<f32>, bq: &CudaSlice<f32>,
                     k: &mut CudaSlice<f32>, bk: &CudaSlice<f32>,
                     v: &mut CudaSlice<f32>, bv: &CudaSlice<f32>) -> Result<()> {
        let mod_name = self.ctx.try_load_kernel("add_bias3_f32", &[
            ("add_bias3", infernix_tensor::cuda::ADD_BIAS3_KERNEL),
        ]).map_err(InfernixError::BackendError)?;
        let module = self.ctx.get_module(&mod_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{mod_name} vanished after load")))?;
        let func = module.load_function("add_bias3_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_bias3_f32: {e}")))?;
        let (nq, nk, nv) = (bq.len(), bk.len(), bv.len());
        let cfg = LaunchConfig::for_num_elems((nq + nk + nv) as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(q).arg(bq).arg(&(nq as i32))
                .arg(k).arg(bk).arg(&(nk as i32))
                .arg(v).arg(bv).arg(&(nv as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("add_bias3_f32: {e}")))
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

        // Q5_0 mmvq fused gate+up — the follow-up the decline below asked for.
        // Quantizes the activation ONCE and streams it ONCE against gate and
        // up (the unfused route did both twice: quantize_q8_1 ran 132×/token,
        // gemv_q5_0_mmvq 96×/token), and drops the silu_mul launch.
        // A/B: INFERNIX_NO_FUSED_Q5_0_MMVQ=1 re-enters the unfused decline.
        if std::env::var("INFERNIX_NO_MMVQ").is_err()
            && std::env::var("INFERNIX_NO_FUSED_Q5_0_MMVQ").is_err()
            && std::env::var("INFERNIX_FORCE_FUSED_Q5_0").is_err()
            && cols % 32 == 0
            && matches!(gate_fmt, FfnFormat::Q5_0)
            && matches!(up_fmt,   FfnFormat::Q5_0)
        {
            self.gpu_quantize_q8_1(input, cols)?;
            if self.gpu_gemv_q5_0_mmvq_gate_up(gate_data, up_data, output, rows, cols).is_ok() {
                return Ok(());
            }
            // Kernel missing/failed → fall through to the decline below,
            // which routes to the fast unfused path. Never the legacy kernel.
        }

        // Q5_0 gate/up without the mmvq kernel: DECLINE fusion. The caller's
        // fallback (two gpu_gemv calls + gpu_silu_mul) is dramatically faster
        // than the legacy fused kernel, so returning Err is a fast path, not
        // a degradation.
        //
        // Why: gemv_bigrows_256_gate_up_f32 only implements format_id 0
        // (Q4_K, 144 B/256w) and 3 (Q6_K, 210 B/256w). Q5_0 is 176 B/256w
        // with a scale every 32 weights, so it matches neither and fell
        // through to gemv_fused_gate_up_unified_f32 — the legacy
        // one-warp-per-row design. That kernel does not have enough weight
        // loads in flight to saturate DRAM, and the two launches fusion saves
        // are worth far less than the bandwidth it gives up. Unfusing lets
        // both projections use the already-efficient gemv_q5_0_mmvq_q8_1_f32.
        //
        // Measured, RTX 4060 / qwen2.5-0.5b-instruct-q4_k_m (Q5_0 gate+up),
        // tg128 graph_raw:  fused 278.9 tok/s  ->  unfused 414.5 tok/s (+49%).
        // nsys attributed 53.7% of all decode GPU time to the fused kernel, at
        // ~77 GB/s against the card's 272 GB/s peak (28%), while
        // gemv_q5_0_lmhead on the same run reached ~220 GB/s (81%).
        //
        // Set INFERNIX_FORCE_FUSED_Q5_0=1 to re-enter the legacy path for A/B.
        if matches!(gate_fmt, FfnFormat::Q5_0)
            && matches!(up_fmt, FfnFormat::Q5_0)
            && std::env::var("INFERNIX_FORCE_FUSED_Q5_0").is_err()
        {
            return Err(InfernixError::BackendError(
                "fused gate+up declined for Q5_0 (unfused mmvq is faster)".into()));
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
        let mut out = Vec::with_capacity(n);
        Self::dequant_to_f32_into(data, &mut out, n, fmt);
        out
    }

    /// In-place dequant into a caller-provided buffer. `out` is cleared then
    /// refilled with `n` f32 values. The hot embedding path reuses one buffer
    /// (Qwen35Scratch::embed_host) across tokens so the per-token forward makes
    /// zero allocations here. `dequant_to_f32` is a thin allocating wrapper for
    /// the load-time callers that want an owned Vec.
    fn dequant_to_f32_into(data: &[u8], out: &mut Vec<f32>, n: usize, fmt: FfnFormat) {
        out.clear();
        out.reserve(n);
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
                let nb = n / 32;                for b in 0..nb {
                    let off = b * 34;
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
                    for i in 0..32 { out.push(d * data[off + 2 + i] as i8 as f32); }
                }
            },
            FfnFormat::Q5_0 => {
                let nb = n / 32;                for b in 0..nb {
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
                let nb = n / 256;                for b in 0..nb {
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
            },
            // ── Q2_K — port of dequantize_row_q2_K (ggml-quants.c:903-933) ──
            // Block: scales[16] @0 | qs[64] @16 | d(f16) @80 | dmin(f16) @82
            // 16 sub-blocks of 16 weights. Each `scales[is]` packs scale (low
            // nibble) + min (high nibble), both 4-bit unsigned.
            FfnFormat::Q2_K => {
                let nb = n / 256;                for b in 0..nb {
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
            },
            // ── Q3_K — port of dequantize_row_q3_K (ggml-quants.c:1247-1295) ──
            // Block: hmask[32] @0 | qs[64] @32 | scales[12] @96 | d(f16) @108.
            // `scales[12]` is BIT-PACKED: a 12-byte buffer that decodes to 16
            // signed 6-bit scales via the kmask1/kmask2 reshuffle. Quant value
            // is 3-bit signed: 2 bits from qs + 1 high bit from hmask, then
            // subtract 4 to shift to signed range.
            FfnFormat::Q3_K => {
                let nb = n / 256;                let kmask1: u32 = 0x03030303;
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
            },
            // ── Q5_K — port of dequantize_row_q5_K (ggml-quants.c:1673-1697) ──
            // Block: d(f16) @0 | dmin(f16) @2 | scales[12] @4 | qh[32] @16 |
            // qs[128] @48. Scales/mins decoded via get_scale_min_k4 (same as
            // Q4_K). Quant value is 5-bit: 4 low bits from qs + 1 high bit
            // from qh.
            FfnFormat::Q5_K => {
                let nb = n / 256;                for b in 0..nb {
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
            },
            // ── Q4_K — port of dequantize_row_q4_K (ggml-quants.c:1573-1595) ──
            // Block: d(f16) @0 | dmin(f16) @2 | scales[12] @4 | qs[128] @16.
            // Scales/mins decoded via get_scale_min_k4 (q5k_scale_min helper).
            // WITHIN each 64-element subblock the first 32 outputs are the LOW
            // nibbles of qs bytes 0..31 (scale pair `is+0`), the next 32 are the
            // HIGH nibbles of those SAME 32 bytes (scale pair `is+1`); then qs
            // advances 32 bytes. The previous code interleaved low/high per byte
            // (out[2i]=qs[i]&0xF, out[2i+1]=qs[i]>>4) which permuted every value
            // within a block -- the source of the qwen35moe embedding scramble.
            FfnFormat::Q4_K => {
                let nb = n / 256;                for b in 0..nb {
                    let off = b * 144;
                    let d = Self::f16_to_f32(u16::from_le_bytes([data[off], data[off+1]]));
                    let dmin = Self::f16_to_f32(u16::from_le_bytes([data[off+2], data[off+3]]));
                    let scales = &data[off+4..off+16];
                    let mut qs = &data[off+16..off+144];    // 128 bytes
                    let mut is: usize = 0;
                    for _j in (0..256).step_by(64) {
                        let (sc, m) = q5k_scale_min(is + 0, scales);
                        let d1 = d * sc as f32; let m1 = dmin * m as f32;
                        let (sc, m) = q5k_scale_min(is + 1, scales);
                        let d2 = d * sc as f32; let m2 = dmin * m as f32;
                        for l in 0..32 { out.push(d1 * (qs[l] & 0x0F) as f32 - m1); }
                        for l in 0..32 { out.push(d2 * (qs[l] >> 4) as f32 - m2); }
                        qs = &qs[32..];
                        is += 2;
                    }
                }
            },
            _ => { out.resize(n, 0.0); },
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
        self.gpu_attn_decode_graph_v(&q.as_view(), k, v, &mut output.as_view_mut(),
                                     &self.pos_buf.as_view())
    }

    /// View-taking flash-decode attention (f32 KV cache). `q` and `output` are
    /// views so the N-token batched prefill path can point them at column `c` of
    /// its packed activation buffers; `pos` selects the query's absolute
    /// position, from which the kernel derives `kv_len = pos + 1` on-device.
    fn gpu_attn_decode_graph_v(&self, q: &CudaView<'_, f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                               output: &mut CudaViewMut<'_, f32>,
                               pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("graph_attn")
            .ok_or_else(|| InfernixError::BackendError("graph_attn not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("attn_decode_pos: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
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
                .arg(pos)  // kv_len read from GPU pos vector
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
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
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
        self.gpu_store_cache_graph_f16_v(cache, &src.as_view(), &self.pos_buf.as_view(), n)
    }

    /// View-taking f16 V-cache store. See `gpu_rope_v` for why `pos` is a view.
    fn gpu_store_cache_graph_f16_v(&self, cache: &mut CudaSlice<half::f16>, src: &CudaView<'_, f32>,
                                   pos: &CudaView<'_, i32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("graph_cache_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_cache_f16 not loaded".into()))?;
        let cfg = LaunchConfig { grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // Paging is decided HERE, once, rather than at each of the eight call
        // sites across the four forward paths. Branching per call site is how
        // one path silently keeps the contiguous map while the rest move.
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("store_to_cache_paged_f16")
                .map_err(|e| InfernixError::BackendError(format!("store_to_cache_paged_f16: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(cache).arg(src).arg(pos).arg(&pk.block_table)
                    .arg(&(self.kv_dim as i32)).arg(&(pk.block_size as i32))
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("store_to_cache_paged_f16: {e}")));
        }
        let func = module.load_function("store_to_cache_pos_f16")
            .map_err(|e| InfernixError::BackendError(format!("store_cache_pos_f16: {}", e)))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos).arg(&(self.kv_dim as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_cache_pos_f16: {}", e)))
    }

    /// Fused RoPE + f16 K-cache store. Same algorithm as
    /// `gpu_rope_and_store`; output cache is f16 (cvt.rn.f16.f32 inline).
    fn gpu_rope_and_store_f16(&self, cache: &mut CudaSlice<half::f16>, src: &CudaSlice<f32>,
                               num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        self.gpu_rope_and_store_f16_v(cache, &src.as_view(), &self.pos_buf.as_view(),
                                      num_kv_heads, head_dim, kv_dim, freq_base)
    }

    /// View-taking fused RoPE + f16 K-cache store.
    fn gpu_rope_and_store_f16_v(&self, cache: &mut CudaSlice<half::f16>, src: &CudaView<'_, f32>,
                                pos: &CudaView<'_, i32>,
                                num_kv_heads: usize, head_dim: usize, kv_dim: usize, freq_base: f32) -> Result<()> {
        let total = num_kv_heads * (head_dim / 2);
        let module = self.ctx.get_module("fused_rope_store_f16")
            .ok_or_else(|| InfernixError::BackendError("fused_rope_store_f16 not loaded".into()))?;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("rope_and_store_cache_paged_f16")
                .map_err(|e| InfernixError::BackendError(
                    format!("rope_and_store_cache_paged_f16: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(cache).arg(src).arg(pos).arg(&pk.block_table)
                    .arg(&(pk.block_size as i32))
                    .arg(&(num_kv_heads as i32)).arg(&(head_dim as i32))
                    .arg(&(kv_dim as i32)).arg(&freq_base)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("rope_and_store_paged_f16: {e}")));
        }
        let func = module.load_function("rope_and_store_cache_f16")
            .map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache_f16: {}", e)))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos)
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
        self.gpu_attn_decode_graph_f16_v(&q.as_view(), k, v, &mut output.as_view_mut(),
                                         &self.pos_buf.as_view())
    }

    /// View-taking flash-decode attention against an f16 KV cache.
    fn gpu_attn_decode_graph_f16_v(&self, q: &CudaView<'_, f32>,
                                   k: &CudaSlice<half::f16>, v: &CudaSlice<half::f16>,
                                   output: &mut CudaViewMut<'_, f32>,
                                   pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("graph_attn_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_attn_f16 not loaded".into()))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        // Single dispatch point for paging — see `gpu_store_cache_graph_f16_v`.
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("flash_attn_decode_paged_f16kv")
                .map_err(|e| InfernixError::BackendError(
                    format!("flash_attn_decode_paged_f16kv: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(q).arg(k).arg(v)
                    .arg(pos).arg(&pk.block_table)
                    .arg(&(pk.block_size as i32))
                    .arg(&(pk.max_blocks_per_seq as i32))
                    .arg(&(self.spec.num_heads as i32))
                    .arg(&(self.spec.num_kv_heads as i32))
                    .arg(&(head_dim as i32))
                    .arg(&scale)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("flash_attn_decode_paged_f16kv: {e}")));
        }
        // v2 (lane-parallel positions) by default: v1 serialized one online
        // softmax step per KV position per warp and profiled at 11 us median
        // for ~33 KB of reads — dependent-chain latency, not bandwidth.
        // Identical signature and smem layout, so only the name switches.
        // INFERNIX_NO_FA_V2=1 restores v1 for A/B.
        let want_v2 = std::env::var("INFERNIX_NO_FA_V2").is_err();
        let func = if want_v2 {
            module.load_function("flash_attn_decode_pos_f16kv_v2")
                .or_else(|_| module.load_function("flash_attn_decode_pos_f16kv"))
        } else {
            module.load_function("flash_attn_decode_pos_f16kv")
        }.map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_f16kv: {}", e)))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(pos)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("attn_decode_pos_f16kv: {}", e)))
    }

    /// Turn on PagedAttention for this model's KV cache.
    ///
    /// Reinterprets the existing per-layer allocation as a pool of
    /// `max_seq_len / block_size` blocks and installs the identity block table,
    /// which reproduces the contiguous address map exactly. That is deliberate:
    /// it makes the change verifiable (same greedy output, byte for byte)
    /// before any allocator starts handing out non-identity tables.
    ///
    /// Enabled by `INFERNIX_PAGED_KV=1`; `INFERNIX_PAGED_BLOCK=N` overrides the
    /// block size.
    #[cfg(feature = "cuda")]
    pub fn enable_paged_kv(&mut self, block_size: usize) -> Result<()> {
        // The f32 stores (`gpu_rope_and_store`, `gpu_store_cache_graph`) take
        // no block table, so contiguous-f32 + paged would map every sequence's
        // KV onto the same rows. The f16 graph stores and both quant
        // store/attn pairs all thread `pk.block_table` through, so those three
        // are the cache types paged KV can honestly back.
        if !self.kv_f16 && !self.kv_q8 && !self.kv_q4 {
            return Err(InfernixError::BackendError(
                "paged KV requires the f16 or int8/int4 KV cache \
                 (set INFERNIX_KV_F16=1, or pass --kv-type int8/int4)".into()));
        }
        if block_size == 0 || !block_size.is_power_of_two() {
            return Err(InfernixError::BackendError(format!(
                "paged KV block_size must be a non-zero power of two, got {block_size}")));
        }
        // The pool must round DOWN: the KV allocation is exactly max_seq_len
        // positions, so a block whose last slot lands past that would be an
        // out-of-bounds write, not a clean failure.
        let num_blocks = self.max_seq_len / block_size;
        if num_blocks == 0 {
            return Err(InfernixError::BackendError(format!(
                "paged KV: max_seq_len {} < block_size {block_size}", self.max_seq_len)));
        }
        // Rounding down loses the tail when the context is not a whole number of
        // blocks. Leaving max_seq_len alone would let a sequence run past the
        // last block and hit "OOM: need N blocks" at a position the user was
        // told was valid, so clamp the usable context to what the pool actually
        // covers and say so.
        let usable = num_blocks * block_size;
        if usable < self.max_seq_len {
            eprintln!("[paged-kv] context clamped {} -> {usable} (largest multiple of \
                       block size {block_size}); pass a block size that divides the \
                       context to avoid this", self.max_seq_len);
            self.max_seq_len = usable;
        }
        // Bookkeeping-only: the KV bytes are the existing device allocation, so
        // the allocator must NOT bring its host pools along.
        let mut allocator = crate::block_allocator::BlockAllocator::new(
            num_blocks, block_size, self.spec.num_layers,
            self.spec.num_kv_heads, self.spec.head_dim);

        // Verification mode. Blocks handed out in ascending order produce the
        // identity map, under which slot(j) == j — so a kernel that ignored the
        // block table entirely would still produce correct output. That is the
        // same class of false positive as testing RoPE at position 0. Draining
        // the free list and refilling it in reverse makes the allocator hand out
        // the highest block first, giving a map that is consistent but nowhere
        // equal to identity.
        if std::env::var("INFERNIX_PAGED_SHUFFLE").as_deref() == Ok("1") {
            let all = allocator.allocate(num_blocks, 0.0)
                .map_err(InfernixError::BackendError)?;
            let mut rev = all.clone();
            rev.reverse();
            allocator.free(&rev);
            eprintln!("[paged-kv] VERIFY: allocation order reversed — output must still match");
        }

        // The table starts EMPTY. Blocks are handed out on demand as the
        // sequence grows, which is the behaviour that lets several sequences
        // share one pool — a pre-filled identity table is just the contiguous
        // cache wearing an indirection.
        let table = crate::block_allocator::BlockTable::new(block_size);
        let table_host: Vec<i32> = vec![0; num_blocks];
        let block_table = self.ctx.host_to_device_i32(&table_host)
            .map_err(InfernixError::BackendError)?;
        self.paged_kv = Some(PagedKv {
            block_table, block_size, num_blocks,
            // One resident sequence, so its table row spans the whole pool.
            // Multi-sequence divides this among the batch slots.
            max_blocks_per_seq: num_blocks,
            table_host, allocator, table,
            slots: Vec::new(), pos_batch: None, logits_one: None,
        });
        Ok(())
    }

    /// Carve the block pool into `n_slots` independent sequence slots.
    ///
    /// Each slot gets its own `BlockTable` and its own row of the device block
    /// table, so slot `s` reads `block_table[s * max_blocks_per_seq ..]`. That
    /// row stride is what the batched kernels index by `blockIdx`, and it is the
    /// mechanism by which sequences of DIFFERENT lengths coexist in one launch.
    ///
    /// Splitting the pool evenly caps each sequence at `num_blocks / n_slots`
    /// blocks. That is a real ceiling and it is deliberate for a first cut: a
    /// shared free list with per-sequence tables of unequal length is what
    /// continuous batching eventually needs, but it also needs preemption to
    /// handle a sequence outgrowing its share, and shipping the growth path
    /// without the preemption path would fail at an unpredictable position
    /// rather than at a stated limit.
    #[cfg(feature = "cuda")]
    pub fn paged_reserve_slots(&mut self, n_slots: usize) -> Result<()> {
        if n_slots == 0 {
            return Err(InfernixError::BackendError("paged_reserve_slots: n_slots = 0".into()));
        }
        let Some(pk) = self.paged_kv.as_mut() else {
            return Err(InfernixError::BackendError(
                "paged_reserve_slots needs INFERNIX_PAGED_KV=1".into()));
        };
        // NEW-015: any captured decode graph holds raw pointers to the old
        // `block_table` / `logits_buf` device allocations. Reallocating them
        // below and replaying the graph would dereference freed memory.
        // Drop the graph; it re-captures lazily on the next decode.
        if self.graph_captured {
            self.decode_graph = None;
            self.graph_captured = false;
        }
        let per_seq = pk.num_blocks / n_slots;
        if per_seq == 0 {
            return Err(InfernixError::BackendError(format!(
                "paged_reserve_slots: {n_slots} slots over {} blocks leaves none per slot; \
                 raise -c or lower the batch size", pk.num_blocks)));
        }
        // Hand back anything the single-sequence path holds, so the pool is
        // fully available to the slots.
        if !pk.table.blocks.is_empty() {
            let b = std::mem::take(&mut pk.table.blocks);
            pk.allocator.free(&b);
        }
        // NEW-011: floor division strands `num_blocks % n_slots` blocks outside
        // the device table (sized n_slots*per_seq). They were unreachable, and a
        // slot growing past its share could fail at an arbitrary position. Clamp
        // the pool to the divisible portion and say so — every block left is
        // one the allocator can hand out and the table can address.
        let usable = per_seq * n_slots;
        if usable < pk.num_blocks {
            eprintln!("[paged-kv] slots: pool clamped {} -> {usable} blocks \
                       ({} slots x {per_seq}); {} unreachable tail dropped",
                pk.num_blocks, n_slots, pk.num_blocks - usable);
            pk.num_blocks = usable;
        }
        pk.max_blocks_per_seq = per_seq;
        pk.slots = (0..n_slots)
            .map(|_| crate::block_allocator::BlockTable::new(pk.block_size))
            .collect();
        pk.table_host = vec![0; n_slots * per_seq];
        pk.block_table = self.ctx.host_to_device_i32(&pk.table_host)
            .map_err(InfernixError::BackendError)?;
        pk.pos_batch = Some(self.ctx.alloc_i32(n_slots).map_err(InfernixError::BackendError)?);
        let v = self.spec.vocab_size;
        pk.logits_one = Some(self.ctx.alloc_f32(v).map_err(InfernixError::BackendError)?);
        // Logits for every slot, not just one. Widening the existing buffer
        // rather than adding a second one keeps the single-token paths working
        // unchanged — they read the first `vocab_size` entries either way.
        let vocab = self.spec.vocab_size;
        self.logits_buf = self.ctx.alloc_f32(n_slots * vocab)
            .map_err(InfernixError::BackendError)?;
        Ok(())
    }

    /// **Batched multi-sequence decode.** `S` independent sequences, one token
    /// each, through one pass of the layer stack.
    ///
    /// This is the step where paging stops being plumbing. A single-sequence
    /// decode pays the model's entire weight traffic (~4.2 GB on the 9B) to
    /// produce ONE token; batching S sequences pays it once for S tokens, so
    /// aggregate throughput scales with S until the GEMMs become compute bound.
    /// It is the same amortization the batched prefill already exploits — N
    /// columns through one weight read — with two differences: the columns
    /// belong to different sequences rather than consecutive positions, and
    /// every column needs logits rather than just the last.
    ///
    /// Column `c` IS slot `c`: the batched kernels derive their table row and
    /// their position from `blockIdx`, so the caller places sequence `c` in slot
    /// `c`. A scheduler assigns slots anyway, and any other mapping would need
    /// an indirection the kernels do not have.
    ///
    /// Requires paged KV with reserved slots — a contiguous cache has nowhere
    /// to put a second sequence, which is the whole reason this could not exist
    /// before.
    #[cfg(feature = "cuda")]
    pub fn forward_decode_batch(&mut self, tokens: &[u32], positions: &[usize]) -> Result<()> {
        let n = tokens.len();
        if n == 0 { return Ok(()); }
        if positions.len() != n {
            return Err(InfernixError::BackendError(format!(
                "forward_decode_batch: {n} tokens but {} positions", positions.len())));
        }
        if n > PREFILL_MAX_N {
            return Err(InfernixError::BackendError(format!(
                "forward_decode_batch: batch {n} > PREFILL_MAX_N {PREFILL_MAX_N}")));
        }
        if !self.kv_f16 {
            return Err(InfernixError::BackendError(
                "forward_decode_batch currently requires the f16 KV cache".into()));
        }
        // NEW-012: with INFERNIX_KV_Q8/Q4 the constructor installs 1-element
        // stub f16 caches; the batched kernels are f16-only, so a quantized
        // cache here would read/write the stub — crash or garbage.
        if self.kv_q8 || self.kv_q4 {
            return Err(InfernixError::BackendError(
                "forward_decode_batch is f16-KV only; unset INFERNIX_KV_Q8/Q4".into()));
        }
        match self.paged_kv.as_ref() {
            None => return Err(InfernixError::BackendError(
                "forward_decode_batch needs INFERNIX_PAGED_KV=1".into())),
            Some(pk) if pk.slots.len() < n => return Err(InfernixError::BackendError(format!(
                "forward_decode_batch: batch {n} > {} reserved slots (call paged_reserve_slots)",
                pk.slots.len()))),
            _ => {}
        }
        self.ensure_prefill_batch()?;
        // Each sequence must own blocks covering its new position before any
        // layer stores K/V for it.
        for (c, &p) in positions.iter().enumerate() { self.paged_slot_ensure(c, p + 1)?; }

        let hidden_dim = self.spec.hidden_size;
        let head_dim   = self.spec.head_dim;
        let num_heads  = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let kv_dim     = self.kv_dim;
        let freq_base  = self.spec.rope_theta;
        let q_rows     = num_heads * head_dim;
        let per_head_qk_norm = self.arch_variant.qk_norm_per_head;
        let vocab = self.spec.vocab_size;

        let mut pos_host = [0i32; PREFILL_MAX_N];
        for (i, &p) in positions.iter().enumerate() { pos_host[i] = p as i32; }

        let pb_ptr = self.prefill_batch.as_mut().unwrap() as *mut PrefillBatch;
        let ctx_ptr = &self.ctx as *const CudaContextWrapper;
        let embed_tbl_ptr = &self.embed_tokens as *const CudaSlice<half::f16>;
        let embed_buf_ptr = &mut self.embed_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let lm_head_ptr = &self.lm_head as *const CudaSlice<half::f16>;
        let k16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;

        unsafe {
            let pb = &mut *pb_ptr;
            let ctx = &*ctx_ptr;
            ctx.memcpy_htod_i32(&pos_host, &mut pb.pos).map_err(InfernixError::BackendError)?;
            for (c, &tok) in tokens.iter().enumerate() {
                run_gpu_embedding(ctx, &*embed_tbl_ptr, tok, &mut *embed_buf_ptr, hidden_dim)?;
                let mut dst = pb.hidden.slice_mut(c * hidden_dim..(c + 1) * hidden_dim);
                ctx.stream.memcpy_dtod(&*(embed_buf_ptr as *const CudaSlice<f32>), &mut dst)
                    .map_err(|e| InfernixError::BackendError(format!("batch embed dtod: {e}")))?;
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            unsafe {
                let pb = &mut *pb_ptr;

                // ── Projections: one weight read for all S columns ──
                self.gpu_rms_norm_rows_v(
                    &pb.hidden.slice(0..n * hidden_dim), &layer.attn_norm,
                    &mut pb.norm.slice_mut(0..n * hidden_dim), n, hidden_dim)?;
                self.gpu_quantize_q8_1(&pb.norm, n * hidden_dim)?;
                let stride_h = ((hidden_dim / 32) * 36) as u64;
                self.ncols_gemm(&layer.q_proj, &mut pb.q, layer.q_rows, layer.q_cols,
                                layer.q_fmt, n, stride_h, layer_idx, "q_proj")?;
                self.ncols_gemm(&layer.k_proj, &mut pb.k, layer.k_rows, layer.k_cols,
                                layer.k_fmt, n, stride_h, layer_idx, "k_proj")?;
                self.ncols_gemm(&layer.v_proj, &mut pb.v, layer.v_rows, layer.v_cols,
                                layer.v_fmt, n, stride_h, layer_idx, "v_proj")?;

                if let Some(ref qb) = layer.q_bias {
                    for c in 0..n {
                        let mut w = pb.q.slice_mut(c * q_rows..(c + 1) * q_rows);
                        self.gpu_add_into_v(&mut w, qb, q_rows)?;
                    }
                }
                if let Some(ref kb) = layer.k_bias {
                    for c in 0..n {
                        let mut w = pb.k.slice_mut(c * kv_dim..(c + 1) * kv_dim);
                        self.gpu_add_into_v(&mut w, kb, kv_dim)?;
                    }
                }
                if let Some(ref vb) = layer.v_bias {
                    for c in 0..n {
                        let mut w = pb.v.slice_mut(c * kv_dim..(c + 1) * kv_dim);
                        self.gpu_add_into_v(&mut w, vb, kv_dim)?;
                    }
                }
                if let Some(ref qn) = layer.q_norm {
                    let qp = &mut pb.q as *mut CudaSlice<f32>;
                    for c in 0..n {
                        let (lo, hi) = (c * q_rows, (c + 1) * q_rows);
                        let src = (*(qp as *const CudaSlice<f32>)).slice(lo..hi);
                        let mut dst = (*qp).slice_mut(lo..hi);
                        if per_head_qk_norm {
                            self.gpu_rms_norm_rows_v(&src, qn, &mut dst, num_heads, head_dim)?;
                        } else {
                            self.gpu_rms_norm_rows_v(&src, qn, &mut dst, 1, q_rows)?;
                        }
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    let kp = &mut pb.k as *mut CudaSlice<f32>;
                    for c in 0..n {
                        let (lo, hi) = (c * kv_dim, (c + 1) * kv_dim);
                        let src = (*(kp as *const CudaSlice<f32>)).slice(lo..hi);
                        let mut dst = (*kp).slice_mut(lo..hi);
                        if per_head_qk_norm {
                            self.gpu_rms_norm_rows_v(&src, kn, &mut dst, num_kv_heads, head_dim)?;
                        } else {
                            self.gpu_rms_norm_rows_v(&src, kn, &mut dst, 1, kv_dim)?;
                        }
                    }
                }

                // ── RoPE per column, then ONE store and ONE attention ──
                // RoPE has to be per column because each sequence sits at its
                // own absolute position. The store and the attention do not:
                // the batched kernels read pos_buf[s] and block_table row s
                // themselves, which is exactly what 2.2a verified. That turns
                // 3S launches per layer into 2S + 2.
                for c in 0..n {
                    let pos_v = pb.pos.slice(c..c + 1);
                    {
                        let mut qw = pb.q.slice_mut(c * q_rows..(c + 1) * q_rows);
                        self.gpu_rope_v(&mut qw, &pos_v, num_heads, head_dim, freq_base)?;
                    }
                    let mut kw = pb.k.slice_mut(c * kv_dim..(c + 1) * kv_dim);
                    self.gpu_rope_v(&mut kw, &pos_v, num_kv_heads, head_dim, freq_base)?;
                }
                let k16 = &mut *k16_ptr;
                let v16 = &mut *v16_ptr;
                self.gpu_store_cache_paged_batch_f16(&mut k16[layer_idx], &pb.k, kv_dim, &pb.pos, n)?;
                self.gpu_store_cache_paged_batch_f16(&mut v16[layer_idx], &pb.v, kv_dim, &pb.pos, n)?;
                self.gpu_attn_decode_paged_batch_f16(&pb.q, &k16[layer_idx], &v16[layer_idx],
                                                     &mut pb.attn, &pb.pos, n)?;

                // ── O-projection + FFN, all batched ──
                self.gpu_quantize_q8_1(&pb.attn, n * layer.o_cols)?;
                let stride_o = ((layer.o_cols / 32) * 36) as u64;
                self.ncols_gemm(&layer.o_proj, &mut pb.o, layer.o_rows, layer.o_cols,
                                layer.o_fmt, n, stride_o, layer_idx, "o_proj")?;
                {
                    let span = n * hidden_dim;
                    let mut hw = pb.hidden.slice_mut(0..span);
                    let ov = pb.o.slice(0..span);
                    let mut fw = pb.ffn.slice_mut(0..span);
                    self.gpu_fused_residual_rmsnorm_rows(&mut hw, &ov, &layer.ffn_norm, &mut fw, n)?;
                }
                let d = match &layer.ffn {
                    FfnKind::Dense(d) => d,
                    _ => return Err(InfernixError::BackendError(format!(
                        "layer {layer_idx}: non-dense FFN in batched decode"))),
                };
                let inter = d.gate.rows;
                self.gpu_quantize_q8_1(&pb.ffn, n * hidden_dim)?;
                let stride_g = ((d.gate.cols / 32) * 36) as u64;
                self.ncols_gemm(&d.gate.buf, &mut pb.gate, d.gate.rows, d.gate.cols,
                                d.gate.fmt, n, stride_g, layer_idx, "gate_proj")?;
                self.ncols_gemm(&d.up.buf, &mut pb.up, d.up.rows, d.up.cols,
                                d.up.fmt, n, stride_g, layer_idx, "up_proj")?;
                self.gpu_silu_mul_n(&mut pb.gate, &pb.up, n * inter)?;
                self.gpu_quantize_q8_1(&pb.gate, n * inter)?;
                let stride_d = ((d.down.cols / 32) * 36) as u64;
                self.ncols_gemm(&d.down.buf, &mut pb.down, d.down.rows, d.down.cols,
                                d.down.fmt, n, stride_d, layer_idx, "down_proj")?;
                let mut hw = pb.hidden.slice_mut(0..n * hidden_dim);
                self.gpu_add_into_v(&mut hw, &pb.down, n * hidden_dim)?;
            }
        }

        // Final norm + LM head for EVERY column. Unlike prefill, which discards
        // interior logits, each sequence here needs its own next-token
        // distribution. `logits_buf` is `n_slots * vocab` wide (see
        // paged_reserve_slots), so column c lands at c * vocab.
        let one_ptr = self.paged_kv.as_mut().and_then(|p| p.logits_one.as_mut())
            .ok_or_else(|| InfernixError::BackendError(
                "forward_decode_batch: logits staging buffer missing".into()))?
            as *mut CudaSlice<f32>;
        unsafe {
            let pb = &*pb_ptr;
            for c in 0..n {
                let scratch = &mut *scratch_ptr;
                self.gpu_rms_norm_rows_v(
                    &pb.hidden.slice(c * hidden_dim..(c + 1) * hidden_dim),
                    &self.norm, &mut scratch.as_view_mut(), 1, hidden_dim)?;
                self.gpu_lm_head(&*(scratch_ptr as *const CudaSlice<f32>), &*lm_head_ptr,
                                 &mut *one_ptr, vocab, hidden_dim)?;
                let mut out = (*logits_ptr).slice_mut(c * vocab..(c + 1) * vocab);
                self.ctx.stream.memcpy_dtod(&*(one_ptr as *const CudaSlice<f32>), &mut out)
                    .map_err(|e| InfernixError::BackendError(format!("batch logits dtod: {e}")))?;
            }
        }
        Ok(())
    }

    /// Self-check for batched multi-sequence decode (`INX_VALIDATE_BATCH=1`).
    ///
    /// Two DIFFERENT prompts of DIFFERENT lengths are decoded together, and each
    /// slot's logits are compared against decoding that same prompt alone.
    ///
    /// This is the property continuous batching lives or dies on: batching must
    /// not change any individual sequence's output. The failure it catches is
    /// cross-contamination — slot 0 reading slot 1's KV — which does not crash
    /// and does not look wrong in isolation, because each answer is still fluent.
    /// It only shows up as a user occasionally receiving a reply shaped by
    /// somebody else's conversation, which is the worst possible bug to find in
    /// production and the easiest to miss in a throughput benchmark.
    ///
    /// Sequences are given different lengths on purpose: equal lengths would let
    /// a kernel that ignored per-sequence `kv_len` pass.
    #[cfg(feature = "cuda")]
    pub fn validate_decode_batch(&mut self) -> Result<()> {
        if self.layers.is_empty() {
            return Err(InfernixError::BackendError(
                "validate_decode_batch: generic dense path only (this model owns its forward)".into()));
        }
        // Two prompts, deliberately unequal length and different content.
        let seq_a: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70];
        let seq_b: Vec<u32> = vec![11, 22, 33];
        self.paged_reserve_slots(2)?;

        // ── Reference: each sequence alone, in slot 0 ──
        let mut want: Vec<Vec<f32>> = Vec::new();
        for seq in [&seq_a, &seq_b] {
            self.paged_slot_free(0);
            for (i, &t) in seq.iter().enumerate() {
                self.forward_decode_batch(&[t], &[i])?;
            }
            self.ctx.sync().map_err(InfernixError::BackendError)?;
            want.push(self.batch_logits(0)?);
        }

        // ── Batched: both sequences together, one slot each ──
        self.paged_slot_free(0);
        self.paged_slot_free(1);
        let steps = seq_a.len().max(seq_b.len());
        let mut got: Vec<Vec<f32>> = vec![Vec::new(); 2];
        for i in 0..steps {
            // Both sequences advance together while both have tokens left; once
            // the short one is exhausted the batch narrows to the long one,
            // which is exactly the ragged case a real scheduler produces.
            if i < seq_b.len() {
                self.forward_decode_batch(&[seq_a[i], seq_b[i]], &[i, i])?;
                self.ctx.sync().map_err(InfernixError::BackendError)?;
                if i == seq_b.len() - 1 { got[1] = self.batch_logits(1)?; }
            } else {
                self.forward_decode_batch(&[seq_a[i]], &[i])?;
                self.ctx.sync().map_err(InfernixError::BackendError)?;
            }
            if i == seq_a.len() - 1 { got[0] = self.batch_logits(0)?; }
        }

        let mut worst = [0.0f32; 2];
        for s in 0..2 {
            if got[s].len() != want[s].len() {
                return Err(InfernixError::BackendError(format!(
                    "validate_decode_batch: slot {s} logits {} vs reference {}",
                    got[s].len(), want[s].len())));
            }
            for (a, b) in want[s].iter().zip(got[s].iter()) {
                worst[s] = worst[s].max((a - b).abs());
            }
        }
        // Batched and single-sequence run the SAME kernels over the same values,
        // so the only expected difference is float reassociation inside the
        // ncols GEMM. Anything past this is a real divergence, not noise.
        let tol = 5e-3f32;
        self.paged_slot_free(0);
        self.paged_slot_free(1);
        if worst[0] > tol || worst[1] > tol {
            return Err(InfernixError::BackendError(format!(
                "validate_decode_batch FAILED — max |batched - alone| = [{:.5}, {:.5}] > {tol}. \
                 Sequences of length {} and {} were batched together.",
                worst[0], worst[1], seq_a.len(), seq_b.len())));
        }
        eprintln!("[decode-batch] OK — 2 seqs (len {}, {}) batched vs alone: max err [{:.2e}, {:.2e}]",
            seq_a.len(), seq_b.len(), worst[0], worst[1]);
        Ok(())
    }

    /// Logits for slot `c` from the last `forward_decode_batch`.
    #[cfg(feature = "cuda")]
    pub fn batch_logits(&self, c: usize) -> Result<Vec<f32>> {
        let v = self.spec.vocab_size;
        let all = self.ctx.device_to_host(&self.logits_buf)
            .map_err(InfernixError::BackendError)?;
        if (c + 1) * v > all.len() {
            return Err(InfernixError::BackendError(format!(
                "batch_logits: slot {c} beyond a {}-slot logits buffer", all.len() / v.max(1))));
        }
        Ok(all[c * v..(c + 1) * v].to_vec())
    }

    /// Ensure slot `s` has blocks covering `[0, tokens)`, then push the whole
    /// device table. Mirrors `paged_ensure_capacity` for the batched path.
    #[cfg(feature = "cuda")]
    fn paged_slot_ensure(&mut self, s: usize, tokens: usize) -> Result<()> {
        let Some(pk) = self.paged_kv.as_mut() else { return Ok(()) };
        let per_seq = pk.max_blocks_per_seq;
        let bs = pk.block_size;
        let slot = pk.slots.get(s).ok_or_else(|| InfernixError::BackendError(
            format!("paged slot {s} out of range ({} reserved)", pk.slots.len())))?;
        let need = crate::block_allocator::BlockTable::blocks_needed_for(tokens, bs);
        if need <= slot.blocks.len() { return Ok(()); }
        if need > per_seq {
            return Err(InfernixError::BackendError(format!(
                "paged slot {s}: {tokens} tokens needs {need} blocks but each slot holds \
                 {per_seq} ({} positions). Lower the batch size or raise -c.", per_seq * bs)));
        }
        let extra = need - pk.slots[s].blocks.len();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let ids = pk.allocator.allocate(extra, now).map_err(|e| {
            InfernixError::BackendError(format!("paged slot {s}: {e}"))
        })?;
        pk.slots[s].blocks.extend(ids);
        pk.slots[s].num_tokens = tokens;
        for (i, &b) in pk.slots[s].blocks.iter().enumerate() {
            pk.table_host[s * per_seq + i] = b as i32;
        }
        self.ctx.memcpy_htod_i32(&pk.table_host, &mut pk.block_table)
            .map_err(|e| InfernixError::BackendError(format!("paged slot table h2d: {e}")))?;
        Ok(())
    }

    /// Release slot `s` back to the shared pool.
    #[cfg(feature = "cuda")]
    pub fn paged_slot_free(&mut self, s: usize) {
        if let Some(pk) = self.paged_kv.as_mut() {
            if let Some(t) = pk.slots.get_mut(s) {
                if !t.blocks.is_empty() {
                    let b = std::mem::take(&mut t.blocks);
                    pk.allocator.free(&b);
                }
                t.num_tokens = 0;
            }
        }
    }

    /// Blocks still free in the pool — for a scheduler's admission test.
    #[cfg(feature = "cuda")]
    pub fn paged_free_blocks(&self) -> usize {
        self.paged_kv.as_ref().map(|p| p.allocator.free_blocks()).unwrap_or(0)
    }

    /// Self-check for multi-slot block allocation (`INX_VALIDATE_PAGED=1`).
    ///
    /// Reserves three slots, grows them to DIFFERENT lengths, and asserts the
    /// property continuous batching depends on: no physical block is ever shared
    /// between two sequences. A duplicate here would not crash — it would make
    /// one sequence silently read another's KV, i.e. answer with a different
    /// user's context. That failure is invisible in throughput numbers and
    /// catastrophic in a served deployment, so it is worth asserting directly
    /// rather than inferring from output that happens to look fine.
    #[cfg(feature = "cuda")]
    pub fn validate_paged_slots(&mut self) -> Result<()> {
        if self.paged_kv.is_none() {
            return Err(InfernixError::BackendError(
                "validate_paged_slots needs INFERNIX_PAGED_KV=1".into()));
        }
        let (saved_mbps, bs, nblk) = {
            let pk = self.paged_kv.as_ref().unwrap();
            (pk.max_blocks_per_seq, pk.block_size, pk.num_blocks)
        };
        if nblk < 6 {
            return Err(InfernixError::BackendError(format!(
                "validate_paged_slots needs >= 6 blocks, pool has {nblk}")));
        }
        self.paged_reserve_slots(3)?;
        // Deliberately unequal: 1 block, 2 blocks, 1 block. Equal lengths would
        // not exercise the ragged case that motivates paging at all.
        let want = [bs, 2 * bs, bs / 2 + 1];
        for (s, &t) in want.iter().enumerate() { self.paged_slot_ensure(s, t)?; }

        let pk = self.paged_kv.as_ref().unwrap();
        let per_seq = pk.max_blocks_per_seq;
        let mut seen: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        let mut report = Vec::new();
        for (s, t) in pk.slots.iter().enumerate() {
            let need = crate::block_allocator::BlockTable::blocks_needed_for(want[s], bs);
            if t.blocks.len() != need {
                return Err(InfernixError::BackendError(format!(
                    "slot {s}: {} blocks for {} tokens, expected {need}",
                    t.blocks.len(), want[s])));
            }
            for (i, &b) in t.blocks.iter().enumerate() {
                if let Some(prev) = seen.insert(b as i32, s) {
                    return Err(InfernixError::BackendError(format!(
                        "block {b} handed to BOTH slot {prev} and slot {s} — sequences \
                         would read each other's KV")));
                }
                // The device row must mirror the host table exactly; a stale
                // row is how a correct allocator still produces wrong reads.
                let at = pk.table_host[s * per_seq + i];
                if at != b as i32 {
                    return Err(InfernixError::BackendError(format!(
                        "slot {s} entry {i}: table_host has {at}, allocator has {b}")));
                }
            }
            report.push(format!("s{s}={:?}", t.blocks));
        }
        eprintln!("[paged-slots] OK — 3 slots, {} blocks/slot, disjoint: {}",
            per_seq, report.join(" "));

        // Restore single-sequence layout so the check leaves no trace.
        for s in 0..3 { self.paged_slot_free(s); }
        let pk = self.paged_kv.as_mut().unwrap();
        pk.slots.clear();
        pk.pos_batch = None;
        pk.max_blocks_per_seq = saved_mbps;
        pk.table_host = vec![0; nblk];
        pk.block_table = self.ctx.host_to_device_i32(&pk.table_host)
            .map_err(InfernixError::BackendError)?;
        Ok(())
    }

    /// Make sure the resident sequence has physical blocks covering
    /// `[0, tokens)`, allocating from the pool and pushing the grown table to
    /// the device.
    ///
    /// Called once per forward from the prologue, never per layer. The upload
    /// only happens when the table actually GROWS — once every `block_size`
    /// tokens — so steady-state decode pays a comparison and nothing else.
    #[cfg(feature = "cuda")]
    fn paged_ensure_capacity(&mut self, tokens: usize) -> Result<()> {
        let Some(pk) = self.paged_kv.as_mut() else { return Ok(()) };
        let need = crate::block_allocator::BlockTable::blocks_needed_for(tokens, pk.block_size);
        if need <= pk.table.blocks.len() {
            pk.table.num_tokens = pk.table.num_tokens.max(tokens);
            return Ok(());
        }
        let extra = need - pk.table.blocks.len();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let ids = pk.allocator.allocate(extra, now).map_err(|e| {
            // Real OOM on the block pool. Say what ran out, not just "OOM".
            InfernixError::BackendError(format!(
                "paged KV: {e} (sequence needs {need} blocks of {} positions for {tokens} \
                 tokens; pool has {})", pk.block_size, pk.num_blocks))
        })?;
        pk.table.blocks.extend(ids);
        pk.table.num_tokens = tokens;
        for (i, &b) in pk.table.blocks.iter().enumerate() {
            pk.table_host[i] = b as i32;
        }
        // Full-width upload: the device buffer is num_blocks wide and
        // `memcpy_htod_i32` writes a whole CudaSlice. Entries past the table's
        // length are never read, because the kernels only index up to kv_len.
        self.ctx.memcpy_htod_i32(&pk.table_host, &mut pk.block_table)
            .map_err(|e| InfernixError::BackendError(format!("paged block table h2d: {e}")))?;
        Ok(())
    }

    /// Release the sequence's blocks back to the pool and start over. Called
    /// when a forward begins at position 0, i.e. a new sequence.
    #[cfg(feature = "cuda")]
    fn paged_reset(&mut self) {
        if let Some(pk) = self.paged_kv.as_mut() {
            if !pk.table.blocks.is_empty() {
                let blocks = std::mem::take(&mut pk.table.blocks);
                pk.allocator.free(&blocks);
            }
            pk.table.num_tokens = 0;
            pk.table.current_block_slots = 0;
        }
    }

    /// True when the paged KV path is active.
    #[inline]
    pub fn paged_kv_active(&self) -> bool { self.paged_kv.is_some() }

    /// `(layers, hidden)` of the model actually in memory, for logging.
    ///
    /// Arches with their own forward (qwen35 and family) leave `self.layers`
    /// empty and keep their dims in their own data, so a caller reading
    /// `self.layers.len()` would report 0 on exactly the models where the
    /// number is most worth seeing.
    pub fn dims_for_report(&self) -> (usize, usize) {
        #[cfg(feature = "cuda")]
        if let Some(ref d) = self.qwen35moe {
            return (d.n_layer_trunk, d.dims.n_embd);
        }
        if !self.layers.is_empty() {
            return (self.layers.len(), self.spec.hidden_size);
        }
        (self.spec.num_layers, self.spec.hidden_size)
    }

    /// Turn paging on if `INFERNIX_PAGED_KV=1`. A failure to enable is reported
    /// and then ignored: the contiguous path is still correct, and refusing to
    /// load a model because an opt-in experiment could not start would be worse
    /// than running without it.
    #[cfg(feature = "cuda")]
    fn maybe_enable_paged_kv(&mut self) {
        if std::env::var("INFERNIX_PAGED_KV").as_deref() != Ok("1") { return; }
        let block_size = std::env::var("INFERNIX_PAGED_BLOCK").ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        match self.enable_paged_kv(block_size) {
            Ok(()) => {
                let pk = self.paged_kv.as_ref().unwrap();
                eprintln!("[paged-kv] enabled — {} blocks x {} positions (ctx {})",
                    pk.num_blocks, pk.block_size, self.max_seq_len);
                if std::env::var("INX_VALIDATE_PAGED").as_deref() == Ok("1") {
                    if let Err(e) = self.validate_paged_batch() {
                        eprintln!("[paged-batch] {e}");
                    }
                    if let Err(e) = self.validate_paged_slots() {
                        eprintln!("[paged-slots] {e}");
                    }
                }
                if std::env::var("INX_VALIDATE_BATCH").as_deref() == Ok("1") {
                    if let Err(e) = self.validate_decode_batch() {
                        eprintln!("[decode-batch] {e}");
                    }
                }
            }
            Err(e) => eprintln!("[paged-kv] NOT enabled: {e}"),
        }
    }

    /// PagedAttention KV store. Same value written as the contiguous store; only
    /// the destination slot is resolved through the block table.
    #[cfg(feature = "cuda")]
    fn gpu_store_cache_paged_f16(&self, cache: &mut CudaSlice<half::f16>,
                                 src: &CudaSlice<f32>, n: usize) -> Result<()> {
        let pk = self.paged_kv.as_ref().ok_or_else(|| InfernixError::BackendError(
            "gpu_store_cache_paged_f16 called with paging off".into()))?;
        let module = self.ctx.get_module("graph_cache_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_cache_f16 not loaded".into()))?;
        let func = module.load_function("store_to_cache_paged_f16")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache_paged_f16: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(&self.pos_buf).arg(&pk.block_table)
                .arg(&(n as i32)).arg(&(pk.block_size as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("store_to_cache_paged_f16: {e}")))
    }

    /// PagedAttention decode. Shares its body with the contiguous kernel, so the
    /// only difference is the KV address map.
    #[cfg(feature = "cuda")]
    fn gpu_attn_decode_paged_f16(&self, q: &CudaSlice<f32>,
                                 k_pool: &CudaSlice<half::f16>, v_pool: &CudaSlice<half::f16>,
                                 output: &mut CudaSlice<f32>) -> Result<()> {
        let pk = self.paged_kv.as_ref().ok_or_else(|| InfernixError::BackendError(
            "gpu_attn_decode_paged_f16 called with paging off".into()))?;
        let module = self.ctx.get_module("graph_attn_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_attn_f16 not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_paged_f16kv")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_paged_f16kv: {e}")))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_pool).arg(v_pool)
                .arg(&self.pos_buf).arg(&pk.block_table)
                .arg(&(pk.block_size as i32))
                .arg(&(pk.max_blocks_per_seq as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("flash_attn_decode_paged_f16kv: {e}")))
    }

    /// Batched paged decode: `n_seq` sequences, one query token each, in one
    /// launch. Sequence `s` reads its own position from `pos_batch[s]` and its
    /// own row of the block table.
    ///
    /// The grid is `n_seq * num_heads` and the kernel derives
    /// `batch_idx = blockIdx.x / num_heads`, which is the mechanism that lets
    /// sequences at different lengths share one launch — the whole point of
    /// continuous batching. `q` and `output` are packed column-major by
    /// sequence, matching what the ncols GEMMs already produce.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    fn gpu_attn_decode_paged_batch_f16(&self, q: &CudaSlice<f32>,
                                       k_pool: &CudaSlice<half::f16>,
                                       v_pool: &CudaSlice<half::f16>,
                                       output: &mut CudaSlice<f32>,
                                       pos_batch: &CudaSlice<i32>,
                                       n_seq: usize) -> Result<()> {
        let pk = self.paged_kv.as_ref().ok_or_else(|| InfernixError::BackendError(
            "gpu_attn_decode_paged_batch_f16 called with paging off".into()))?;
        let module = self.ctx.get_module("graph_attn_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_attn_f16 not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_paged_f16kv")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_paged_f16kv: {e}")))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: ((n_seq * self.spec.num_heads) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_pool).arg(v_pool)
                .arg(pos_batch).arg(&pk.block_table)
                .arg(&(pk.block_size as i32))
                .arg(&(pk.max_blocks_per_seq as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("flash_attn_decode_paged_batch_f16: {e}")))
    }

    /// Self-check for the multi-sequence paged primitives (`INX_VALIDATE_PAGED=1`).
    ///
    /// Two sequences at DIFFERENT lengths, with DIFFERENT and non-contiguous
    /// block-table rows, are run through the batched store and the batched
    /// attention. Each result is compared against the already-verified
    /// single-sequence kernels.
    ///
    /// This exists because S=1 proves nothing about per-sequence indexing:
    /// `batch_idx` is 0 for every block, so a kernel that ignored the sequence
    /// dimension entirely would pass. Same class of false positive as an
    /// identity block table, and worth catching in one kernel rather than
    /// through 32 layers of a batched forward.
    #[cfg(feature = "cuda")]
    pub fn validate_paged_batch(&mut self) -> Result<()> {
        let Some(pk) = self.paged_kv.as_ref() else {
            return Err(InfernixError::BackendError(
                "INX_VALIDATE_PAGED needs INFERNIX_PAGED_KV=1".into()));
        };
        let (bs, kv_dim) = (pk.block_size, self.kv_dim);
        let n_heads = self.spec.num_heads;
        let head_dim = self.spec.head_dim;
        let hd_q = n_heads * head_dim;
        // Two rows of 2 blocks each. Row 1's blocks are deliberately BELOW
        // row 0's and in descending order, so neither row is the identity and
        // the rows are not adjacent — a kernel that dropped the row stride, or
        // reused row 0 for both, cannot pass.
        let mbps = 2usize;
        if pk.num_blocks < 4 {
            return Err(InfernixError::BackendError(format!(
                "validate_paged_batch needs >= 4 blocks, pool has {}", pk.num_blocks)));
        }
        let table: Vec<i32> = vec![3, 1,   2, 0];
        let len = [bs + 3usize, bs + 1usize];  // different lengths, both spanning 2 blocks
        let pos = [len[0] - 1, len[1] - 1];

        // Deterministic pool contents, addressed exactly as the kernels will.
        let pool_slots = pk.num_blocks * bs;
        let mut k_host = vec![half::f16::from_f32(0.0); pool_slots * kv_dim];
        let mut v_host = k_host.clone();
        let val = |s: usize, j: usize, d: usize| -> f32 {
            (((s * 7 + j * 3 + d) % 13) as f32 - 6.0) * 0.1
        };
        // Every position EXCEPT the last is staged from the host. The last one
        // is written by the batched store kernel below, so if that kernel picks
        // the wrong slot the host comparison at the end fails — the store and
        // the attention are checked by one assertion instead of needing an f16
        // readback path that does not exist.
        for s in 0..2 {
            for j in 0..len[s] - 1 {
                let slot = table[s * mbps + j / bs] as usize * bs + (j % bs);
                for d in 0..kv_dim {
                    k_host[slot * kv_dim + d] = half::f16::from_f32(val(s, j, d));
                    v_host[slot * kv_dim + d] = half::f16::from_f32(val(s, j, d) * 0.5);
                }
            }
        }
        let mut k_pool = self.ctx.host_to_device_f16(&k_host).map_err(InfernixError::BackendError)?;
        let mut v_pool = self.ctx.host_to_device_f16(&v_host).map_err(InfernixError::BackendError)?;

        // Query: two distinct columns, packed column-major by sequence.
        let mut q_host = vec![0.0f32; 2 * hd_q];
        for s in 0..2 {
            for d in 0..hd_q { q_host[s * hd_q + d] = ((s * 5 + d) % 11) as f32 * 0.05 - 0.25; }
        }
        let q_dev = { let mut b = self.ctx.alloc_f32(2 * hd_q).map_err(InfernixError::BackendError)?;
                      self.ctx.memcpy_htod_f32(&q_host, &mut b).map_err(InfernixError::BackendError)?; b };

        // Swap in the two-row table for the duration of the check.
        let saved_table = std::mem::replace(
            &mut self.paged_kv.as_mut().unwrap().block_table,
            self.ctx.host_to_device_i32(&table).map_err(InfernixError::BackendError)?);
        let saved_mbps = self.paged_kv.as_ref().unwrap().max_blocks_per_seq;
        self.paged_kv.as_mut().unwrap().max_blocks_per_seq = mbps;

        // Write the final position of BOTH sequences with the batched store, at
        // their two different positions, in one launch.
        let store_res = (|| -> Result<()> {
            let pos_batch = self.ctx.host_to_device_i32(&[pos[0] as i32, pos[1] as i32])
                .map_err(InfernixError::BackendError)?;
            let mut k_src = vec![0.0f32; 2 * kv_dim];
            let mut v_src = vec![0.0f32; 2 * kv_dim];
            for s in 0..2 {
                for d in 0..kv_dim {
                    k_src[s * kv_dim + d] = val(s, len[s] - 1, d);
                    v_src[s * kv_dim + d] = val(s, len[s] - 1, d) * 0.5;
                }
            }
            let mut kd = self.ctx.alloc_f32(2 * kv_dim).map_err(InfernixError::BackendError)?;
            let mut vd = self.ctx.alloc_f32(2 * kv_dim).map_err(InfernixError::BackendError)?;
            self.ctx.memcpy_htod_f32(&k_src, &mut kd).map_err(InfernixError::BackendError)?;
            self.ctx.memcpy_htod_f32(&v_src, &mut vd).map_err(InfernixError::BackendError)?;
            self.gpu_store_cache_paged_batch_f16(&mut k_pool, &kd, kv_dim, &pos_batch, 2)?;
            self.gpu_store_cache_paged_batch_f16(&mut v_pool, &vd, kv_dim, &pos_batch, 2)?;
            self.ctx.sync().map_err(InfernixError::BackendError)
        })();

        let run = |me: &Self| -> Result<(Vec<f32>, Vec<f32>)> {
            // Batched: both sequences, one launch, one position each.
            let pos_batch = me.ctx.host_to_device_i32(&[pos[0] as i32, pos[1] as i32])
                .map_err(InfernixError::BackendError)?;
            let mut out_b = me.ctx.alloc_f32(2 * hd_q).map_err(InfernixError::BackendError)?;
            me.gpu_attn_decode_paged_batch_f16(&q_dev, &k_pool, &v_pool, &mut out_b, &pos_batch, 2)?;
            me.ctx.sync().map_err(InfernixError::BackendError)?;
            let batched = me.ctx.device_to_host(&out_b).map_err(InfernixError::BackendError)?;

            // Reference: each sequence on its own, through the S=1 kernel, with
            // the block table pointed at that sequence's row.
            let mut single = vec![0.0f32; 2 * hd_q];
            for s in 0..2 {
                let row = me.ctx.host_to_device_i32(&table[s * mbps..(s + 1) * mbps])
                    .map_err(InfernixError::BackendError)?;
                let p1 = me.ctx.host_to_device_i32(&[pos[s] as i32])
                    .map_err(InfernixError::BackendError)?;
                let mut qs = me.ctx.alloc_f32(hd_q).map_err(InfernixError::BackendError)?;
                me.ctx.memcpy_htod_f32(&q_host[s * hd_q..(s + 1) * hd_q], &mut qs)
                    .map_err(InfernixError::BackendError)?;
                let mut o1 = me.ctx.alloc_f32(hd_q).map_err(InfernixError::BackendError)?;
                me.gpu_attn_decode_paged_batch_f16(&qs, &k_pool, &v_pool, &mut o1, &p1, 1)
                    .and_then(|_| { me.ctx.sync().map_err(InfernixError::BackendError) })?;
                let _ = &row;
                let got = me.ctx.device_to_host(&o1).map_err(InfernixError::BackendError)?;
                single[s * hd_q..(s + 1) * hd_q].copy_from_slice(&got[..hd_q]);
            }
            Ok((batched, single))
        };
        let res = store_res.and_then(|_| run(self));

        // Restore before propagating any error.
        self.paged_kv.as_mut().unwrap().block_table = saved_table;
        self.paged_kv.as_mut().unwrap().max_blocks_per_seq = saved_mbps;
        let (batched, _single) = res?;

        // Reference the batched result against a host recomputation of the same
        // attention. Comparing against another GPU kernel that shares the same
        // addressing could agree while both are wrong; the host version derives
        // slots independently from `table`.
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let n_kv = self.spec.num_kv_heads;
        let group = n_heads / n_kv.max(1);
        let mut worst = 0.0f32;
        for s in 0..2 {
            for h in 0..n_heads {
                let kvh = h / group;
                let mut scores = Vec::with_capacity(len[s]);
                for j in 0..len[s] {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_host[s * hd_q + h * head_dim + d] * val(s, j, kvh * head_dim + d);
                    }
                    scores.push(dot * scale);
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&x| (x - m).exp()).collect();
                let den: f32 = exps.iter().sum();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..len[s] {
                        acc += exps[j] * val(s, j, kvh * head_dim + d) * 0.5;
                    }
                    let want = acc / den;
                    let got = batched[s * hd_q + h * head_dim + d];
                    worst = worst.max((want - got).abs());
                }
            }
        }
        // f16 KV round-trip dominates the error budget: a value near 1.0 carries
        // ~5e-4 of representation error, and the softmax-weighted sum keeps that
        // scale rather than amplifying it.
        let tol = 2e-3f32;
        if worst > tol {
            return Err(InfernixError::BackendError(format!(
                "validate_paged_batch FAILED — max |batched - host| = {worst:.6} > {tol}. \
                 Two sequences at lengths {:?}, table rows {:?} / {:?}.",
                len, &table[0..mbps], &table[mbps..2 * mbps])));
        }
        eprintln!("[paged-batch] OK — 2 seqs (len {:?}, rows {:?}/{:?}) vs host: max err {worst:.2e}",
            len, &table[0..mbps], &table[mbps..2 * mbps]);
        Ok(())
    }


    /// INT4 KV store. Same per-(slot, kv_head) scale as int8; values packed two
    /// per byte, so the quant buffer is half the size again.
    #[cfg(feature = "cuda")]
    fn gpu_store_cache_q4(&self, quant: &mut CudaSlice<u8>, scale: &mut CudaSlice<half::f16>,
                          src: &CudaView<'_, f32>, pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("kv_q8")
            .ok_or_else(|| InfernixError::BackendError("kv_q8 module not loaded".into()))?;
        let n_kv = self.spec.num_kv_heads;
        let hd = self.spec.head_dim;
        let cfg = LaunchConfig {
            grid_dim: (n_kv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
        };
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("store_to_cache_q4_paged")
                .map_err(|e| InfernixError::BackendError(format!("store_to_cache_q4_paged: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(quant).arg(scale).arg(src).arg(pos)
                    .arg(&pk.block_table).arg(&(pk.block_size as i32))
                    .arg(&(n_kv as i32)).arg(&(hd as i32))
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("store_to_cache_q4_paged: {e}")));
        }
        let func = module.load_function("store_to_cache_q4")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache_q4: {e}")))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(quant).arg(scale).arg(src).arg(pos)
                .arg(&(n_kv as i32)).arg(&(hd as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_to_cache_q4: {e}")))
    }

    /// Flash decode over an INT4 KV cache.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn gpu_attn_decode_q4(&self, q: &CudaView<'_, f32>,
                          k_q: &CudaSlice<u8>, k_s: &CudaSlice<half::f16>,
                          v_q: &CudaSlice<u8>, v_s: &CudaSlice<half::f16>,
                          output: &mut CudaViewMut<'_, f32>,
                          pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("kv_q8")
            .ok_or_else(|| InfernixError::BackendError("kv_q8 module not loaded".into()))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1), shared_mem_bytes: smem,
        };
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("flash_attn_decode_q4kv_paged")
                .map_err(|e| InfernixError::BackendError(
                    format!("flash_attn_decode_q4kv_paged: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(q).arg(k_q).arg(k_s).arg(v_q).arg(v_s)
                    .arg(pos).arg(&pk.block_table)
                    .arg(&(pk.block_size as i32)).arg(&(pk.max_blocks_per_seq as i32))
                    .arg(&(self.spec.num_heads as i32))
                    .arg(&(self.spec.num_kv_heads as i32))
                    .arg(&(head_dim as i32)).arg(&scale)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("flash_attn_decode_q4kv_paged: {e}")));
        }
        let func = module.load_function("flash_attn_decode_q4kv")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_q4kv: {e}")))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_q).arg(k_s).arg(v_q).arg(v_s).arg(pos)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32)).arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("flash_attn_decode_q4kv: {e}")))
    }

    /// INT8 KV store for one position. Quantizes per (slot, kv_head): one f16
    /// scale covering that head's `head_dim` values, then symmetric int8.
    ///
    /// `pos` is a view so the batched-prefill column loop can point it at its
    /// own position, exactly as the f16 store does.
    #[cfg(feature = "cuda")]
    fn gpu_store_cache_q8(&self, quant: &mut CudaSlice<i8>, scale: &mut CudaSlice<half::f16>,
                          src: &CudaView<'_, f32>, pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("kv_q8")
            .ok_or_else(|| InfernixError::BackendError("kv_q8 not loaded".into()))?;
        let n_kv = self.spec.num_kv_heads;
        let hd = self.spec.head_dim;
        let cfg = LaunchConfig {
            grid_dim: (n_kv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0,
        };
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("store_to_cache_q8_paged")
                .map_err(|e| InfernixError::BackendError(format!("store_to_cache_q8_paged: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(quant).arg(scale).arg(src).arg(pos)
                    .arg(&pk.block_table).arg(&(pk.block_size as i32))
                    .arg(&(n_kv as i32)).arg(&(hd as i32))
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("store_to_cache_q8_paged: {e}")));
        }
        let func = module.load_function("store_to_cache_q8")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache_q8: {e}")))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(quant).arg(scale).arg(src).arg(pos)
                .arg(&(n_kv as i32)).arg(&(hd as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_to_cache_q8: {e}")))
    }

    /// Flash decode over an INT8 KV cache.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn gpu_attn_decode_q8(&self, q: &CudaView<'_, f32>,
                          k_q: &CudaSlice<i8>, k_s: &CudaSlice<half::f16>,
                          v_q: &CudaSlice<i8>, v_s: &CudaSlice<half::f16>,
                          output: &mut CudaViewMut<'_, f32>,
                          pos: &CudaView<'_, i32>) -> Result<()> {
        let module = self.ctx.get_module("kv_q8")
            .ok_or_else(|| InfernixError::BackendError("kv_q8 not loaded".into()))?;
        let head_dim = self.spec.head_dim;
        let scale = self.arch_variant.attention_scale_or_default(head_dim);
        let num_warps = 256u32 / 32;
        let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        if let Some(pk) = self.paged_kv.as_ref() {
            let func = module.load_function("flash_attn_decode_q8kv_paged")
                .map_err(|e| InfernixError::BackendError(
                    format!("flash_attn_decode_q8kv_paged: {e}")))?;
            return unsafe {
                self.ctx.stream.launch_builder(&func)
                    .arg(output).arg(q).arg(k_q).arg(k_s).arg(v_q).arg(v_s)
                    .arg(pos).arg(&pk.block_table)
                    .arg(&(pk.block_size as i32)).arg(&(pk.max_blocks_per_seq as i32))
                    .arg(&(self.spec.num_heads as i32))
                    .arg(&(self.spec.num_kv_heads as i32))
                    .arg(&(head_dim as i32)).arg(&scale)
                    .launch(cfg)
            }.map(|_| ()).map_err(|e| InfernixError::BackendError(
                format!("flash_attn_decode_q8kv_paged: {e}")));
        }
        let func = module.load_function("flash_attn_decode_q8kv")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_q8kv: {e}")))?;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_q).arg(k_s).arg(v_q).arg(v_s)
                .arg(pos)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32)).arg(&scale)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("flash_attn_decode_q8kv: {e}")))
    }

    /// Batched paged KV store: `n_seq` sequences, one new position each.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    fn gpu_store_cache_paged_batch_f16(&self, cache: &mut CudaSlice<half::f16>,
                                       src: &CudaSlice<f32>, n: usize,
                                       pos_batch: &CudaSlice<i32>,
                                       n_seq: usize) -> Result<()> {
        let pk = self.paged_kv.as_ref().ok_or_else(|| InfernixError::BackendError(
            "gpu_store_cache_paged_batch_f16 called with paging off".into()))?;
        let module = self.ctx.get_module("graph_cache_f16")
            .ok_or_else(|| InfernixError::BackendError("graph_cache_f16 not loaded".into()))?;
        let func = module.load_function("store_to_cache_paged_batch_f16")
            .map_err(|e| InfernixError::BackendError(
                format!("store_to_cache_paged_batch_f16: {e}")))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, n_seq as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos_batch).arg(&pk.block_table)
                .arg(&(n as i32)).arg(&(pk.block_size as i32))
                .arg(&(pk.max_blocks_per_seq as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(
            format!("store_to_cache_paged_batch_f16: {e}")))
    }

    /// Graph-compatible V cache store — offset computed from pos_buf on GPU.
    fn gpu_store_cache_graph(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.gpu_store_cache_graph_v(cache, &src.as_view(), &self.pos_buf.as_view(), n)
    }

    /// View-taking f32 V-cache store. See `gpu_rope_v` for why `pos` is a view.
    fn gpu_store_cache_graph_v(&self, cache: &mut CudaSlice<f32>, src: &CudaView<'_, f32>,
                               pos: &CudaView<'_, i32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("graph_cache")
            .ok_or_else(|| InfernixError::BackendError("graph_cache not loaded".into()))?;
        let func = module.load_function("store_to_cache_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("store_cache_pos: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: ((n as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos).arg(&(self.kv_dim as i32)).arg(&(n as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("store_cache_pos: {}", e)))
    }

    /// Graph-compatible forward decode — no MITM, no timing, reads pos from GPU.
    pub fn forward_decode(&mut self) -> Result<()> {
        // MITM: attribute this pass's launches. The caller re-labels the phase
        // to "decode-graph" around graph capture, since that single pass is the
        // one whose launch count equals the steady-state per-token budget.
        infernix_tensor::cuda::mitm_phase("decode-warmup");
        self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;
        // Host copy of the sequence position — only needed by SWA models whose
        // windowed attention takes kv_len as a host argument (4-byte D2H per
        // token; graph variants otherwise derive everything on-device).
        let pos_h = if self.arch_variant.sliding_window > 0 {
            let mut b = [0i32; 1];
            self.ctx.memcpy_dtoh_i32(&self.pos_buf, &mut b)
                .map_err(|e| InfernixError::BackendError(format!("pos D2H: {e}")))?;
            b[0].max(0) as usize
        } else { 0 };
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
        // Absolute position embeddings on the decode path. `pos` lives in
        // `pos_buf` (uploaded by the caller outside any capture), so this
        // launch is graph-replayable — unlike the host-`pos` variant in
        // `forward()`.
        if self.arch_variant.use_abs_pos_embd {
            unsafe { self.gpt2_add_pos_graph(&mut *hidden_ptr)?; }
        }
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
        let kv_q8 = self.kv_q8;
        let kv_q4 = self.kv_q4;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let k_cache_q8_ptr = &mut self.k_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let v_cache_q8_ptr = &mut self.v_cache_q8 as *mut Vec<CudaSlice<i8>>;
        let k_cache_q4_ptr = &mut self.k_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let v_cache_q4_ptr = &mut self.v_cache_q4 as *mut Vec<CudaSlice<u8>>;
        let k_scale_q8_ptr = &mut self.k_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let v_scale_q8_ptr = &mut self.v_scale_q8 as *mut Vec<CudaSlice<half::f16>>;
        let moe_logits_ptr = self.moe_logits_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_ids_ptr = self.moe_ids_buf.as_mut().map(|b| b as *mut CudaSlice<i32>);
        let moe_w_ptr = self.moe_w_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_eout_ptr = self.moe_eout_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let moe_acc_ptr = self.moe_acc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let gpu_cache_ptr = self.gpu_expert_cache.as_mut()
            .map(|b| b.as_mut() as *mut GpuExpertCache);
        // SSM / Mamba2 scratch pointers — consumed by the mamba/hybrid branch
        // inside the layer loop (conv_step + ssm_step). Rustc's flow analysis
        // may flag them "unused" when the current model has no SSM layers,
        // but they're referenced in the branch below and must keep their real
        // names.
        let conv_state_ptr = &mut self.conv_state as *mut Vec<CudaSlice<f32>>;
        let ssm_state_ptr = &mut self.ssm_state as *mut Vec<CudaSlice<f32>>;
        let mamba_xin_ptr = self.mamba_xin_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_zx_ptr = self.mamba_zx_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xc_ptr = self.mamba_xc_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_y_ptr = self.mamba_y_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_o_ptr = self.mamba_o_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);
        let mamba_xdb_ptr = self.mamba_xdb_buf.as_mut().map(|b| b as *mut CudaSlice<f32>);

        let kv_dim = self.kv_dim;
        let head_dim = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let mut freq_base = self.spec.rope_theta;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // gemma3 dual RoPE: local (SWA) layers rotate with the smaller
            // `freq_base_swa`; global (full-attn) layers keep the model base.
            if self.arch_variant.sliding_window > 0
                && self.swa_window_len(layer_idx, pos_h).is_some()
            {
                freq_base = self.arch_variant.rope_freq_base_swa;
            } else {
                freq_base = self.spec.rope_theta;
            }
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

                // [1] Pre-norm — affine LayerNorm for the GPT-2 family,
                // RMSNorm for everything else (byte-identical to before).
                if self.arch_variant.use_layer_norm {
                    self.gpt2_ln(hidden, &layer.attn_norm, layer.attn_norm_bias.as_ref(), scratch)?;
                } else {
                    self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;
                }

                // [1b] Hybrid (falcon-h1): stash norm output for the SSM branch
                if layer.mamba.is_some() {
                    if let Some(xin) = mamba_xin_ptr {
                        self.ctx.stream.memcpy_dtod(&*scratch, &mut *xin)
                            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {e}")))?;
                    }
                }

                // [1c] Pure-SSM layer (mamba / mamba-base): mixer replaces
                // attention AND the FFN. Chain: norm → ssm → residual-add.
                if layer.ssm_only {
                    let mb = layer.mamba.as_ref().ok_or_else(|| InfernixError::BackendError(
                        "ssm_only layer without mamba weights (loader bug)".into()))?;
                    let (Some(xin), Some(zx), Some(xc), Some(xdb), Some(yb), Some(ob)) =
                        (mamba_xin_ptr, mamba_zx_ptr, mamba_xc_ptr, mamba_xdb_ptr, mamba_y_ptr, mamba_o_ptr)
                    else {
                        return Err(InfernixError::BackendError("mamba buffers not allocated".into()));
                    };
                    let cs_vec: &mut Vec<CudaSlice<f32>> = &mut *conv_state_ptr;
                    let ss_vec: &mut Vec<CudaSlice<f32>> = &mut *ssm_state_ptr;
                    match mb.variant {
                        MambaVariant::Mamba2 => self.gpu_mamba2(mb, &*xin, &mut *zx, &mut *xc, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                        MambaVariant::Mamba1 => self.gpu_mamba1(mb, &*xin, &mut *zx, &mut *xc, &mut *xdb, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                    };
                    self.gpu_add_into(hidden, &*ob)?;
                    if std::env::var("INFERNIX_DEBUG_MAMBA").is_ok() {
                        if let Ok(dbg_h) = self.ctx.device_to_host(hidden) {
                            eprintln!("[MDBG fdec] layer={layer_idx} hidden[:8]={:?} norm={:.4}", &dbg_h[..8], dbg_h.iter().map(|x|x*x).sum::<f32>().sqrt());
                        }
                    }
                    continue;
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
                    // Q/K/V read the same normed activation. Quantize it to
                    // Q8_1 once for all three rather than once per projection
                    // — mixed-format layers (Q5_0 q/k + Q8_0 v in q4_k_m) land
                    // here and were paying three identical quantizes.
                    let shared = self.gpu_qkv_shared_act(
                        scratch, &layer.q_proj, &layer.k_proj, &layer.v_proj, q, k, v,
                        layer.q_rows, layer.k_rows, layer.v_rows,
                        layer.q_cols, layer.k_cols, layer.v_cols,
                        layer.q_fmt, layer.k_fmt, layer.v_fmt)?;
                    if !shared {
                        self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                        self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                        self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;
                    }
                    // These gemv kernels have no inline bias, so the bias is a
                    // separate pass. When all three are present (the common
                    // case: Qwen2 has q/k/v bias on every layer) do them in one
                    // launch — the three vectors together are only ~4.6 KB, so
                    // three launches were almost pure overhead.
                    match (&layer.q_bias, &layer.k_bias, &layer.v_bias) {
                        (Some(qb), Some(kb), Some(vb)) => {
                            self.gpu_add_bias3(q, qb, k, kb, v, vb)?;
                        }
                        (qb, kb, vb) => {
                            if let Some(qb) = qb { self.gpu_add_into(q, qb)?; }
                            if let Some(kb) = kb { self.gpu_add_into(k, kb)?; }
                            if let Some(vb) = vb { self.gpu_add_into(v, vb)?; }
                        }
                    }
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

                // [3] RoPE on Q — skipped where positions are absolute
                // instead of relative (see forward()).
                if self.arch_variant.use_rope {
                    self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                }

                // [4-6] KV store + attention — f16 or f32 path depending on
                // `kv_f16`. F16 path halves K and V DRAM bytes inside attn;
                // numerics use cvt.rn.f16.f32 on store, cvt.f32.f16 on read.
                let attn_softcap = self.arch_variant.attn_softcap;
                if kv_q4 || kv_q8 {
                    // INT8/INT4 KV — same contract as the forward() branch:
                    // rotate K ourselves (the quant store does not fuse it),
                    // leave V alone, read `pos` from pos_buf on-device so the
                    // body stays CUDA-graph replayable. Sliding window and
                    // softcap cannot reach here: both demote the cache to f32
                    // at load time, so `kv_q8`/`kv_q4` are false for them.
                    if self.arch_variant.use_rope {
                        self.gpu_rope(k, num_kv_heads, head_dim, freq_base)?;
                    }
                    let pv = (*(&self.pos_buf as *const CudaSlice<i32>)).as_view();
                    if kv_q4 {
                        let kq = &mut (&mut (*k_cache_q4_ptr))[layer_idx];
                        let vq = &mut (&mut (*v_cache_q4_ptr))[layer_idx];
                        let ks = &mut (&mut (*k_scale_q8_ptr))[layer_idx];
                        let vs = &mut (&mut (*v_scale_q8_ptr))[layer_idx];
                        self.gpu_store_cache_q4(kq, ks, &k.as_view(), &pv)?;
                        self.gpu_store_cache_q4(vq, vs, &v.as_view(), &pv)?;
                        self.gpu_attn_decode_q4(&q.as_view(), kq, ks, vq, vs,
                            &mut scratch.as_view_mut(), &pv)?;
                    } else {
                        let kq = &mut (&mut (*k_cache_q8_ptr))[layer_idx];
                        let vq = &mut (&mut (*v_cache_q8_ptr))[layer_idx];
                        let ks = &mut (&mut (*k_scale_q8_ptr))[layer_idx];
                        let vs = &mut (&mut (*v_scale_q8_ptr))[layer_idx];
                        self.gpu_store_cache_q8(kq, ks, &k.as_view(), &pv)?;
                        self.gpu_store_cache_q8(vq, vs, &v.as_view(), &pv)?;
                        self.gpu_attn_decode_q8(&q.as_view(), kq, ks, vq, vs,
                            &mut scratch.as_view_mut(), &pv)?;
                    }
                } else if !self.arch_variant.use_rope {
                    // No-RoPE arch (GPT-2): K goes in unrotated. Every store
                    // and the attention kernel here read the position from
                    // `pos_buf` on-device, so the whole branch stays inside the
                    // CUDA-graph capture.
                    self.gpu_store_cache_graph(&mut k_cache[layer_idx], k, kv_dim)?;
                    self.gpu_store_cache_graph(&mut v_cache[layer_idx], v, kv_dim)?;
                    self.gpu_attn_decode_graph(q,
                        &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;
                } else if kv_f16 {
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
                    } else if let Some(w) = self.swa_window_len(layer_idx, pos_h) {
                        // SWA on the f32 graph path: use the windowed kernel
                        // (kv_len from a host arg, unlike the graph variants
                        // which compute it on-device). pos_h is read from
                        // pos_buf once per token in the prologue (4-byte D2H).
                        let kv_len = pos_h + 1;
                        let k_full = k_cache[layer_idx].slice(0..kv_len * kv_dim);
                        let v_full = v_cache[layer_idx].slice(0..kv_len * kv_dim);
                        self.gpu_attn_decode_w(q, &k_full, &v_full, scratch, w, kv_len)?;
                    } else {
                        self.gpu_attn_decode_graph(q,
                            &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;
                    }
                }

                // [7] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                // [7b] Linear bias on the attention output (GPT-2) — before
                // it joins the residual at [8].
                if let Some(ref ob) = layer.o_proj_bias { self.gpu_add_into(q, ob)?; }

                // [7a] Mamba2 branch (falcon-h1 hybrid) — parallel to attention
                // on the same attn_norm output; outputs summed. NOTE: this call
                // was MISSING from forward_decode entirely (it only existed in
                // forward(), the prefill path), so decode dropped the SSM half
                // of every hybrid layer — output coherent for the first token
                // (prefill logits) then degenerate. Mirrors forward() [6b].
                if let Some(mb) = &layer.mamba {
                    let (Some(xin), Some(zx), Some(xc), Some(xdb), Some(yb), Some(ob)) =
                        (mamba_xin_ptr, mamba_zx_ptr, mamba_xc_ptr, mamba_xdb_ptr, mamba_y_ptr, mamba_o_ptr)
                    else {
                        return Err(InfernixError::BackendError("mamba buffers not allocated".into()));
                    };
                    let cs_vec: &mut Vec<CudaSlice<f32>> = &mut *conv_state_ptr;
                    let ss_vec: &mut Vec<CudaSlice<f32>> = &mut *ssm_state_ptr;
                    match mb.variant {
                        MambaVariant::Mamba2 => self.gpu_mamba2(mb, &*xin, &mut *zx, &mut *xc, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                        MambaVariant::Mamba1 => self.gpu_mamba1(mb, &*xin, &mut *zx, &mut *xc, &mut *xdb, &mut *yb, &mut *ob, &mut cs_vec[layer_idx], &mut ss_vec[layer_idx])?,
                    };
                    self.gpu_add_into(q, &*ob)?;
                }

                // [7b] Post-attn-norm — Gemma2/3 sandwich norm on the attn
                // output BEFORE it joins the residual. In-place rms_norm via
                // const+mut alias trick (the kernel computes variance fully
                // before writing back).
                if let Some(ref pan) = layer.post_attn_norm {
                    self.gpu_rms_norm_into(&*(q_ptr as *const CudaSlice<f32>), pan, q)?;
                }

                // [8] Fused residual + FFN norm — affine LayerNorm for the
                // GPT-2 family, RMSNorm for everything else.
                if self.arch_variant.use_layer_norm {
                    self.gpt2_residual_ln(hidden, q, &layer.ffn_norm, layer.ffn_norm_bias.as_ref(), scratch)?;
                } else {
                    self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;
                }

                // [9] FFN: dense fused Gate+Up+SiLU*mul + Down, or MoE expert routing
                match &layer.ffn {
                    FfnKind::Dense(d) if self.arch_variant.ffn_gelu => {
                        // GPT-2 non-gated MLP (see forward()): up GEMV → bias
                        // → GELU → down GEMV → bias → residual add. `gate`
                        // carries the activation between the two GEMVs.
                        self.gpu_gemv(scratch, &d.up.buf, gate, d.up.rows, d.up.cols, d.up.blocks, d.up.fmt)?;
                        if let Some(ref b) = layer.ffn_up_bias { self.gpu_add_into(gate, b)?; }
                        self.gpt2_gelu(gate, d.up.rows)?;

                        // [10] Down projection + bias + residual. Mirrors the
                        // existing dense arm rather than the fused residual
                        // add, because `ffn_down.bias` has to land between the
                        // GEMV and the accumulate.
                        let scratch2 = &mut *scratch_ptr;
                        self.gpu_gemv(gate, &d.down.buf, scratch2, d.down.rows, d.down.cols, d.down.blocks, d.down.fmt)?;
                        if let Some(ref b) = layer.ffn_down_bias { self.gpu_add_into(scratch2, b)?; }
                        self.gpu_add_into(hidden, scratch2)?;
                    }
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
                    FfnKind::MoeCpuFused(m) => {
                        // GPU expert cache (INX_GPUEXPERT) — same arch-agnostic
                        // cached path as `forward` above.
                        if let Some(cp) = gpu_cache_ptr {
                            let (Some(lg), Some(ids), Some(w), Some(eo), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_eout_ptr, moe_acc_ptr)
                            else { return Err(InfernixError::BackendError("MoE buffers not allocated".into())); };
                            let up = &mut *up_ptr;
                            self.gpu_moe_cached(&mut *cp, &m.gate_inp,
                                &m.gate, &m.up, &m.down,
                                m.n_expert, m.n_expert_used,
                                scratch, &mut *lg, &mut *ids, &mut *w,
                                gate, up, &mut *eo, &mut *acc, hidden)?;
                        } else if std::env::var("INFERNIX_CPU_MOE_COMPUTE").is_ok() {
                            let (Some(lg), Some(ids), Some(w), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_acc_ptr)
                            else { return Err(InfernixError::BackendError("MoE buffers not allocated".into())); };
                            self.cpu_moe_ffn_fused(m, scratch,
                                &mut *lg, &mut *ids, &mut *w, &mut *acc, hidden)?;
                        } else {
                            return Err(InfernixError::BackendError(
                                "CPU-MoE compute experimental — set INFERNIX_CPU_MOE_COMPUTE=1 to opt in".into()));
                        }
                    }
                    FfnKind::MoeCpuPerExpert(m) => {
                        if std::env::var("INFERNIX_CPU_MOE_COMPUTE").is_ok() {
                            let (Some(lg), Some(ids), Some(w), Some(acc)) =
                                (moe_logits_ptr, moe_ids_ptr, moe_w_ptr, moe_acc_ptr)
                            else { return Err(InfernixError::BackendError("MoE buffers not allocated".into())); };
                            self.cpu_moe_ffn_per_expert(m, scratch,
                                &mut *lg, &mut *ids, &mut *w, &mut *acc, hidden)?;
                        } else {
                            return Err(InfernixError::BackendError(
                                "CPU-MoE compute experimental — set INFERNIX_CPU_MOE_COMPUTE=1".into()));
                        }
                    }
                }
            }
        }

        // Final RMSNorm + LM head + (optional Gemma2 final-logit softcap)
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            if self.arch_variant.use_layer_norm {
                self.gpt2_ln(hidden, &self.norm, self.output_norm_bias.as_ref(), scratch)?;
            } else {
                self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            }
            self.gpu_lm_head(scratch, &*lm_head_ptr, &mut *logits_ptr, self.spec.vocab_size, self.spec.hidden_size)?;
            if self.arch_variant.final_logit_softcap > 0.0 {
                self.gpu_softcap_inplace(&mut *logits_ptr, self.arch_variant.final_logit_softcap)?;
            }
        }

        Ok(())
    }

    // ═══════════════════════════════════════════════════════════
    // BATCHED MULTI-TOKEN PREFILL  (T-PrefBatch, item 1)
    // ═══════════════════════════════════════════════════════════

    /// Widest FFN intermediate across all dense layers (0 if none).
    fn max_dense_inter(&self) -> usize {
        self.layers.iter().filter_map(|l| match &l.ffn {
            // `.max(d.up.rows)` — the GPT-2 arm has no gate tensor, so its
            // `gate` is a 0-row stub and reading `gate.rows` alone would
            // under-report the buffer the FFN actually needs.
            FfnKind::Dense(d) => Some(d.gate.rows.max(d.up.rows)),
            _ => None,
        }).max().unwrap_or(0)
    }

    /// Can this model run `forward_prefill_chunk`?
    ///
    /// The batched path re-implements the layer graph in column-major form and
    /// deliberately covers only the *plain* transformer shape. Anything that
    /// changes the graph — sandwich norms, SSM mixers, MoE routing, softcapped
    /// attention, multi-section or long-factor RoPE, sliding-window masking,
    /// Gemma's embedding scale — is rejected here and falls back to the
    /// per-token `forward`. Rejecting is always correct; running the batched
    /// path on an unsupported arch would be silently wrong output.
    fn prefill_batched_eligible(&self) -> bool {
        self.prefill_batch_reject_reason().is_none()
    }

    /// The FIRST reason the batched prefill path is unavailable, or `None` if it
    /// is available. Split out from `prefill_batched_eligible` so a fallback is
    /// diagnosable — "why is my prompt still slow" has one answer, printed under
    /// `INFERNIX_DEBUG_TOKENS`, instead of requiring a bisect through the screen.
    fn prefill_batch_reject_reason(&self) -> Option<String> {
        // Observability gate. The per-op MITM hooks live in `forward()`, which
        // the batched prefill chunker bypasses entirely — so with batching on,
        // arming the dump produces silence rather than data. Batched prefill is
        // also the wrong thing to inspect: it folds many positions into one
        // pass, and the dump reports a single position. Fall back to the
        // per-token path so every op is observable.
        if crate::mitm::dump_enabled() || crate::mitm::enabled() {
            return Some("MITM/activation dump armed — per-token path is the observable one".into());
        }
        // Same two structural guards as `n2_batched_eligible`: qwen35moe leaves
        // `self.layers` EMPTY and owns its own forward, and an empty `layers`
        // would otherwise fall through the loop below and report eligible.
        if self.qwen35moe.is_some() { return Some("qwen35moe owns its own forward".into()); }
        if self.layers.is_empty() { return Some("no generic layers".into()); }
        // GPT-2 family: affine LayerNorm + tanh-GELU + absolute positions.
        // The batched chunker re-implements the layer graph in column-major
        // form and hardcodes RMSNorm/SwiGLU/RoPE — running it here would be
        // silently wrong, so reject to the per-token `forward()`, which is
        // the path that actually branches on these flags.
        if self.arch_variant.use_layer_norm || self.arch_variant.ffn_gelu
            || !self.arch_variant.use_rope
        {
            return Some("GPT-2-style block (LayerNorm/GELU/absolute positions)".into());
        }
        // INT8/INT4 KV: `gpu_attn_decode_q8/q4` take a single 1-element `pos`
        // and have no per-column variant (the batched chunker rops/stores one
        // column at a time and would need a `_v` store/attn pair that the
        // quant kernels don't ship). Reject to the per-token `forward()`,
        // which IS wired for quant — rather than silently indexing the empty
        // f32 cache vecs this branch would otherwise reach.
        if self.kv_q8 || self.kv_q4 {
            return Some("int8/int4 KV — batched prefill not wired for quant cache".into());
        }
        // Recurrent state present => hybrid model, not handled here.
        if !self.conv_state.is_empty() || !self.ssm_state.is_empty() {
            return Some("recurrent (conv/ssm) state present".into());
        }

        let av = &self.arch_variant;
        if av.attn_softcap > 0.0 { return Some("attn_softcap".into()); }
        if av.final_logit_softcap > 0.0 { return Some("final_logit_softcap".into()); }
        if av.embed_scale != 1.0 { return Some("embed_scale != 1".into()); }
        if av.use_rope_multi { return Some("multi-section RoPE".into()); }
        if av.rope_long_factors { return Some("longrope factors".into()); }
        if av.qk_norm_post_rope { return Some("qk_norm_post_rope".into()); }
        if av.use_post_attn_norm || av.use_post_ffn_norm { return Some("sandwich norms".into()); }
        if av.sliding_window > 0 { return Some("sliding_window attention".into()); }

        let hidden = self.spec.hidden_size;
        let q_rows = self.spec.num_heads * self.spec.head_dim;
        let kv_rows = self.kv_dim;
        if hidden == 0 || hidden % 32 != 0 {
            return Some(format!("hidden_size {hidden} not a multiple of 32"));
        }
        if kv_rows != self.spec.num_kv_heads * self.spec.head_dim {
            return Some(format!("kv_dim {kv_rows} != num_kv_heads*head_dim"));
        }

        // Q8_1 scratch capacity in BYTES. The widest single quantize this path
        // issues is `PREFILL_MAX_N * cols` elements → `(that/32)*36` bytes.
        // The buffer was sized `MAX_DRAFT_N (=8) * roundup32(max(hidden,inter))`
        // at construction so this normally passes; check anyway rather than
        // trust two constants in different functions to stay in sync.
        let q8_1_cap = unsafe { (*self.q8_1_act_buf.get()).len() };

        for (li, layer) in self.layers.iter().enumerate() {
            if layer.mamba.is_some() { return Some(format!("layer {li}: mamba mixer")); }
            if layer.post_attn_norm.is_some() || layer.post_ffn_norm.is_some() {
                return Some(format!("layer {li}: post-norm weights"));
            }
            // Projection shapes must match the canonical dims the batch buffers
            // are cut from — a per-layer deviation would mis-stride every column.
            if layer.q_rows != q_rows || layer.o_cols != q_rows || layer.o_rows != hidden {
                return Some(format!(
                    "layer {li}: attn shape (q_rows={} o_cols={} o_rows={}) != (q={q_rows} q={q_rows} h={hidden})",
                    layer.q_rows, layer.o_cols, layer.o_rows));
            }
            if layer.k_rows != kv_rows || layer.v_rows != kv_rows {
                return Some(format!("layer {li}: k/v rows {}/{} != kv_dim {kv_rows}",
                    layer.k_rows, layer.v_rows));
            }
            if layer.q_cols != hidden || layer.k_cols != hidden || layer.v_cols != hidden {
                return Some(format!("layer {li}: qkv cols {}/{}/{} != hidden {hidden}",
                    layer.q_cols, layer.k_cols, layer.v_cols));
            }

            let d = match &layer.ffn {
                FfnKind::Dense(d) => d,
                // MoE (GPU or CPU-offloaded) routes per token; no batched form yet.
                _ => return Some(format!("layer {li}: MoE FFN")),
            };
            if d.gate.rows != d.up.rows || d.gate.cols != hidden || d.up.cols != hidden
                || d.down.cols != d.gate.rows || d.down.rows != hidden {
                return Some(format!("layer {li}: FFN shape mismatch"));
            }

            for (what, fmt, cols) in [
                ("q_proj", layer.q_fmt, layer.q_cols), ("k_proj", layer.k_fmt, layer.k_cols),
                ("v_proj", layer.v_fmt, layer.v_cols), ("o_proj", layer.o_fmt, layer.o_cols),
                ("gate", d.gate.fmt, d.gate.cols), ("up", d.up.fmt, d.up.cols),
                ("down", d.down.fmt, d.down.cols),
            ] {
                // Formats `gpu_gemv_mmvq_ncols` has an N-column kernel for, and
                // the block divisor each one requires of the K dimension.
                let blocks_div = match fmt {
                    FfnFormat::Q4_K | FfnFormat::Q6_K => 256,
                    FfnFormat::Q5_0 | FfnFormat::Q8_0 => 32,
                    _ => return Some(format!("layer {li} {what}: no ncols kernel for {fmt:?}")),
                };
                if cols == 0 || cols % blocks_div != 0 {
                    return Some(format!("layer {li} {what}: cols {cols} not a multiple of {blocks_div} ({fmt:?})"));
                }
                if (PREFILL_MAX_N * cols / 32) * 36 > q8_1_cap {
                    return Some(format!(
                        "layer {li} {what}: q8_1 scratch too small ({} bytes needed, {q8_1_cap} available)",
                        (PREFILL_MAX_N * cols / 32) * 36));
                }
            }
        }
        None
    }

    /// Allocate the column-major N-token scratch on first use. Idempotent.
    ///
    /// VRAM cost is `PREFILL_MAX_N * (6*hidden + 2*q_rows + 2*kv_rows + 2*inter)`
    /// floats — under 1 MB for a 24-layer 896-hidden model, and independent of
    /// layer count since the buffers are reused every layer.
    fn ensure_prefill_batch(&mut self) -> Result<()> {
        if self.prefill_batch.is_some() { return Ok(()); }
        let n = PREFILL_MAX_N;
        let hidden_dim = self.spec.hidden_size;
        let q_rows = self.spec.num_heads * self.spec.head_dim;
        let kv_rows = self.kv_dim;
        let inter = self.max_dense_inter();
        if inter == 0 {
            return Err(InfernixError::BackendError(
                "prefill batch: model has no dense FFN layer".into()));
        }
        let ctx = &self.ctx;
        let a = |len: usize| ctx.alloc_f32(len).map_err(InfernixError::BackendError);
        let pb = PrefillBatch {
            max_n: n, hidden_dim, q_rows, kv_rows, inter,
            hidden: a(n * hidden_dim)?,
            norm:   a(n * hidden_dim)?,
            q:      a(n * q_rows)?,
            k:      a(n * kv_rows)?,
            v:      a(n * kv_rows)?,
            attn:   a(n * q_rows)?,
            o:      a(n * hidden_dim)?,
            ffn:    a(n * hidden_dim)?,
            gate:   a(n * inter)?,
            up:     a(n * inter)?,
            down:   a(n * hidden_dim)?,
            pos:    ctx.alloc_i32(n).map_err(InfernixError::BackendError)?,
        };
        self.prefill_batch = Some(pb);
        Ok(())
    }

    /// **Batched multi-token prefill.** Same math as calling `forward(pos0+i)`
    /// once per token in `tokens`, but every weight-consuming projection reads
    /// its tile ONCE for all `n` columns instead of `n` times.
    ///
    /// Two independent wins, both real for prefill:
    ///   * DRAM — for pp512 on a 400 MB model this drops weight traffic from
    ///     512 x 400 MB to 64 x 400 MB.
    ///   * launch count — ~21 launches/layer/token becomes ~13 launches/layer
    ///     plus 3 per token for the position-dependent attention chain.
    ///
    /// Only the LAST column's logits are produced; prefill never samples from
    /// interior positions. K/V for every column IS written to the cache, in
    /// ascending position order, so token `c` attends to `0..=pos0+c` exactly as
    /// the per-token path does (the attention kernel derives `kv_len = pos+1`
    /// from device memory, and column `c`'s cache store precedes its attention).
    ///
    /// Precondition: `prefill_batched_eligible()`.
    fn forward_prefill_chunk(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        let n = tokens.len();
        if n == 0 { return Ok(()); }
        if n > PREFILL_MAX_N {
            return Err(InfernixError::BackendError(format!(
                "forward_prefill_chunk: {n} tokens > PREFILL_MAX_N {PREFILL_MAX_N}")));
        }
        // NEW-013: the qwen35 chunker checks this; the generic chunker did not.
        // An over-long prompt drove the paged/contiguous stores past the KV
        // allocation → device OOB write + sticky illegal-address, instead of a
        // clean error the server can turn into a 400.
        if pos0 + n > self.max_seq_len {
            return Err(InfernixError::BackendError(format!(
                "context length exceeded: prefill chunk [{pos0}, {}) past max_seq_len={} \
                 (pass `-c N` ≥ {} to extend, or shorten the prompt)",
                pos0 + n, self.max_seq_len, pos0 + n)));
        }
        // INT8/INT4 KV: this chunker only stores into the f32/f16 cache vecs —
        // with quant KV those are 1-element stubs, so reaching the store below
        // would read past the allocation instead of failing. The eligibility
        // gate is `prefill_batch_reject_reason`; this is the backstop for any
        // caller that skips it.
        if self.kv_q8 || self.kv_q4 {
            return Err(InfernixError::BackendError(
                "batched prefill is not wired for int8/int4 KV cache — \
                 caller must check prefill_batch_reject_reason() first".into()));
        }
        self.ensure_prefill_batch()?;

        let hidden_dim = self.spec.hidden_size;
        let head_dim = self.spec.head_dim;
        // The scratch was cut for one specific set of dims. If the model in
        // hand disagrees, every column would be sliced at the wrong stride and
        // the output would be quietly wrong — refuse instead.
        {
            let pb = self.prefill_batch.as_ref().unwrap();
            let want_q = self.spec.num_heads * head_dim;
            if pb.max_n < n || pb.hidden_dim != hidden_dim || pb.q_rows != want_q
                || pb.kv_rows != self.kv_dim || pb.inter < self.max_dense_inter() {
                return Err(InfernixError::BackendError(format!(
                    "prefill batch scratch shape mismatch: have (n<={}, hidden={}, q={}, kv={}, inter={}), \
                     need (n={}, hidden={}, q={}, kv={}, inter={})",
                    pb.max_n, pb.hidden_dim, pb.q_rows, pb.kv_rows, pb.inter,
                    n, hidden_dim, want_q, self.kv_dim, self.max_dense_inter())));
            }
        }
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let kv_dim = self.kv_dim;
        let freq_base = self.spec.rope_theta;
        let kv_f16 = self.kv_f16;
        let q_rows = num_heads * head_dim;
        let per_head_qk_norm = self.arch_variant.qk_norm_per_head;

        // Positions for the whole chunk, uploaded once. Always a full
        // PREFILL_MAX_N-wide copy so the htod length matches the allocation;
        // columns >= n are never read.
        let mut pos_host = [0i32; PREFILL_MAX_N];
        for i in 0..n { pos_host[i] = (pos0 + i) as i32; }

        // Same raw-pointer aliasing discipline the per-token `forward` uses:
        // `self.layers.iter()` holds a shared borrow of `self` for the whole
        // loop while the batch buffers and KV caches need `&mut`. All of these
        // are disjoint fields, and every launch below goes on the SAME stream,
        // so device-side ordering is what actually enforces correctness.
        let pb_ptr = self.prefill_batch.as_mut().unwrap() as *mut PrefillBatch;
        let ctx_ptr = &self.ctx as *const CudaContextWrapper;
        let embed_tbl_ptr = &self.embed_tokens as *const CudaSlice<half::f16>;
        let embed_buf_ptr = &mut self.embed_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let lm_head_ptr = &self.lm_head as *const CudaSlice<half::f16>;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let k_cache_f16_ptr = &mut self.k_cache_f16 as *mut Vec<CudaSlice<half::f16>>;
        let v_cache_f16_ptr = &mut self.v_cache_f16 as *mut Vec<CudaSlice<half::f16>>;

        unsafe {
            let pb = &mut *pb_ptr;
            let ctx = &*ctx_ptr;
            ctx.memcpy_htod_i32(&pos_host, &mut pb.pos).map_err(InfernixError::BackendError)?;

            // Embed each token into its column. `run_gpu_embedding` writes a
            // whole CudaSlice, so it lands in `embed_buf` and is copied into the
            // column — n small dtod copies per chunk, negligible next to the
            // ~1000 launches the layer stack issues.
            for (c, &tok) in tokens.iter().enumerate() {
                run_gpu_embedding(ctx, &*embed_tbl_ptr, tok, &mut *embed_buf_ptr, hidden_dim)?;
                let mut dst = pb.hidden.slice_mut(c * hidden_dim..(c + 1) * hidden_dim);
                ctx.stream.memcpy_dtod(&*(embed_buf_ptr as *const CudaSlice<f32>), &mut dst)
                    .map_err(|e| InfernixError::BackendError(format!("prefill embed dtod: {e}")))?;
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            unsafe {
                let pb = &mut *pb_ptr;

                // ── ATTENTION BLOCK ──

                // [1] Pre-norm, all n columns in ONE launch (grid = n rows).
                self.gpu_rms_norm_rows_v(
                    &pb.hidden.slice(0..n * hidden_dim), &layer.attn_norm,
                    &mut pb.norm.slice_mut(0..n * hidden_dim), n, hidden_dim)?;

                // [2] Quantize the n norm columns ONCE; all three projections
                // read the same Q8_1 scratch at stride (hidden/32)*36.
                self.gpu_quantize_q8_1(&pb.norm, n * hidden_dim)?;
                let stride_h = ((hidden_dim / 32) * 36) as u64;
                self.ncols_gemm(&layer.q_proj, &mut pb.q, layer.q_rows, layer.q_cols,
                                layer.q_fmt, n, stride_h, layer_idx, "q_proj")?;
                self.ncols_gemm(&layer.k_proj, &mut pb.k, layer.k_rows, layer.k_cols,
                                layer.k_fmt, n, stride_h, layer_idx, "k_proj")?;
                self.ncols_gemm(&layer.v_proj, &mut pb.v, layer.v_rows, layer.v_cols,
                                layer.v_fmt, n, stride_h, layer_idx, "v_proj")?;

                // [2b] QKV biases (Qwen2-style). Broadcast one row vector into
                // each column view — no copy, no repacking.
                if let Some(ref qb) = layer.q_bias {
                    for c in 0..n {
                        let mut w = pb.q.slice_mut(c * q_rows..(c + 1) * q_rows);
                        self.gpu_add_into_v(&mut w, qb, q_rows)?;
                    }
                }
                if let Some(ref kb) = layer.k_bias {
                    for c in 0..n {
                        let mut w = pb.k.slice_mut(c * kv_dim..(c + 1) * kv_dim);
                        self.gpu_add_into_v(&mut w, kb, kv_dim)?;
                    }
                }
                if let Some(ref vb) = layer.v_bias {
                    for c in 0..n {
                        let mut w = pb.v.slice_mut(c * kv_dim..(c + 1) * kv_dim);
                        self.gpu_add_into_v(&mut w, vb, kv_dim)?;
                    }
                }

                // [2c] QK-norm (Qwen3 per-head / OLMoE full-vec), before RoPE.
                // rms_norm_f32 is in-place safe, so input and output are the
                // same column view (aliased through a raw pointer since the
                // borrow checker cannot see the device-side serialization).
                if let Some(ref qn) = layer.q_norm {
                    let qp = &mut pb.q as *mut CudaSlice<f32>;
                    for c in 0..n {
                        let (lo, hi) = (c * q_rows, (c + 1) * q_rows);
                        let src = (*(qp as *const CudaSlice<f32>)).slice(lo..hi);
                        let mut dst = (*qp).slice_mut(lo..hi);
                        if per_head_qk_norm {
                            self.gpu_rms_norm_rows_v(&src, qn, &mut dst, num_heads, head_dim)?;
                        } else {
                            self.gpu_rms_norm_rows_v(&src, qn, &mut dst, 1, q_rows)?;
                        }
                    }
                }
                if let Some(ref kn) = layer.k_norm {
                    let kp = &mut pb.k as *mut CudaSlice<f32>;
                    for c in 0..n {
                        let (lo, hi) = (c * kv_dim, (c + 1) * kv_dim);
                        let src = (*(kp as *const CudaSlice<f32>)).slice(lo..hi);
                        let mut dst = (*kp).slice_mut(lo..hi);
                        if per_head_qk_norm {
                            self.gpu_rms_norm_rows_v(&src, kn, &mut dst, num_kv_heads, head_dim)?;
                        } else {
                            self.gpu_rms_norm_rows_v(&src, kn, &mut dst, 1, kv_dim)?;
                        }
                    }
                }

                // [3-6] Per-token RoPE + KV store + attention. These stay serial
                // because each depends on its own absolute position AND on every
                // earlier column already being in the cache (causality). Cost is
                // 3 launches per token per layer; the DRAM they touch is KV, not
                // weights, so batching them buys far less than the projections.
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                let k_cache_f16 = &mut *k_cache_f16_ptr;
                let v_cache_f16 = &mut *v_cache_f16_ptr;
                for c in 0..n {
                    let pos_v = pb.pos.slice(c..c + 1);
                    let (qlo, qhi) = (c * q_rows, (c + 1) * q_rows);
                    let (klo, khi) = (c * kv_dim, (c + 1) * kv_dim);
                    {
                        let mut qw = pb.q.slice_mut(qlo..qhi);
                        self.gpu_rope_v(&mut qw, &pos_v, num_heads, head_dim, freq_base)?;
                    }
                    let k_col = pb.k.slice(klo..khi);
                    let v_col = pb.v.slice(klo..khi);
                    let q_col = pb.q.slice(qlo..qhi);
                    let mut attn_w = pb.attn.slice_mut(qlo..qhi);
                    if kv_f16 {
                        self.gpu_rope_and_store_f16_v(&mut k_cache_f16[layer_idx], &k_col, &pos_v,
                                                      num_kv_heads, head_dim, kv_dim, freq_base)?;
                        self.gpu_store_cache_graph_f16_v(&mut v_cache_f16[layer_idx], &v_col, &pos_v, kv_dim)?;
                        self.gpu_attn_decode_graph_f16_v(&q_col, &k_cache_f16[layer_idx],
                                                         &v_cache_f16[layer_idx], &mut attn_w, &pos_v)?;
                    } else {
                        self.gpu_rope_and_store_v(&mut k_cache[layer_idx], &k_col, &pos_v,
                                                  num_kv_heads, head_dim, kv_dim, freq_base)?;
                        self.gpu_store_cache_graph_v(&mut v_cache[layer_idx], &v_col, &pos_v, kv_dim)?;
                        self.gpu_attn_decode_graph_v(&q_col, &k_cache[layer_idx],
                                                     &v_cache[layer_idx], &mut attn_w, &pos_v)?;
                    }
                }

                // [7] O-projection, batched again.
                self.gpu_quantize_q8_1(&pb.attn, n * layer.o_cols)?;
                let stride_o = ((layer.o_cols / 32) * 36) as u64;
                self.ncols_gemm(&layer.o_proj, &mut pb.o, layer.o_rows, layer.o_cols,
                                layer.o_fmt, n, stride_o, layer_idx, "o_proj")?;

                // ── FFN BLOCK ──

                // [8] hidden[c] += o[c]; ffn[c] = RMSNorm(hidden[c]) * w, all n
                // columns in ONE launch (block per row). The buffers are
                // contiguous column-major with stride hidden_dim, which is what
                // the _rows kernel indexes by blockIdx.x.
                {
                    let span = n * hidden_dim;
                    let mut hw = pb.hidden.slice_mut(0..span);
                    let ov = pb.o.slice(0..span);
                    let mut fw = pb.ffn.slice_mut(0..span);
                    self.gpu_fused_residual_rmsnorm_rows(&mut hw, &ov, &layer.ffn_norm, &mut fw, n)?;
                }

                let d = match &layer.ffn {
                    FfnKind::Dense(d) => d,
                    _ => return Err(InfernixError::BackendError(format!(
                        "layer {layer_idx}: non-dense FFN reached the batched prefill path \
                         (prefill_batched_eligible should have rejected this model)"))),
                };
                let inter = d.gate.rows;

                // [9] gate + up + silu*mul. One quantize feeds both GEMMs.
                self.gpu_quantize_q8_1(&pb.ffn, n * hidden_dim)?;
                let stride_g = ((d.gate.cols / 32) * 36) as u64;
                self.ncols_gemm(&d.gate.buf, &mut pb.gate, d.gate.rows, d.gate.cols,
                                d.gate.fmt, n, stride_g, layer_idx, "gate_proj")?;
                self.ncols_gemm(&d.up.buf, &mut pb.up, d.up.rows, d.up.cols,
                                d.up.fmt, n, stride_g, layer_idx, "up_proj")?;
                self.gpu_silu_mul_n(&mut pb.gate, &pb.up, n * inter)?;

                // [10] down projection + residual add, both over all n columns.
                self.gpu_quantize_q8_1(&pb.gate, n * inter)?;
                let stride_d = ((d.down.cols / 32) * 36) as u64;
                self.ncols_gemm(&d.down.buf, &mut pb.down, d.down.rows, d.down.cols,
                                d.down.fmt, n, stride_d, layer_idx, "down_proj")?;
                let mut hw = pb.hidden.slice_mut(0..n * hidden_dim);
                self.gpu_add_into_v(&mut hw, &pb.down, n * hidden_dim)?;
            }
        }

        // Final norm + LM head for the LAST column only. Prefill discards
        // interior logits, so running the vocab-sized GEMV n times would be pure
        // waste — this is the one place the batched path does LESS work rather
        // than the same work faster.
        unsafe {
            let pb = &*pb_ptr;
            let last = n - 1;
            let scratch = &mut *scratch_ptr;
            self.gpu_rms_norm_rows_v(
                &pb.hidden.slice(last * hidden_dim..(last + 1) * hidden_dim),
                &self.norm, &mut scratch.as_view_mut(), 1, hidden_dim)?;
            let logits = &mut *logits_ptr;
            self.gpu_lm_head(&*(scratch_ptr as *const CudaSlice<f32>), &*lm_head_ptr, logits,
                             self.spec.vocab_size, hidden_dim)?;
        }

        Ok(())
    }

    /// Is the batched prefill path live for this model right now?
    /// (`INFERNIX_NO_PREFILL_BATCH=1` forces it off for A/B comparison.)
    pub fn prefill_is_batched(&self) -> bool {
        if std::env::var("INFERNIX_NO_PREFILL_BATCH").is_ok() { return false; }
        // qwen35 has its own batched chunker — it owns a separate forward, and
        // 24 of its 32 layers are recurrent, so it could never share the generic
        // one. Reporting `false` here used to make the benchmark run 512
        // sequential decode steps and label them "prefill".
        if self.qwen35moe.is_some() { return self.qwen35_prefill_eligible(); }
        self.prefill_batched_eligible()
    }

    /// Run a full prompt prefill over positions `pos0 .. pos0+tokens.len()`.
    ///
    /// Dispatches to `forward_prefill_chunk` in `PREFILL_MAX_N`-token chunks
    /// when the model is eligible, and to the per-token `forward` otherwise.
    /// Either way `logits_buf` ends up holding the LAST token's logits and the
    /// KV cache holds every position, so callers are interchangeable.
    ///
    /// This is the single entry point every prefill site should use — the REPL,
    /// the server (`generate_sampled`) and the benchmark all previously
    /// open-coded the per-token loop, which meant a batched path wired into one
    /// of them silently did nothing for the other two.
    pub fn prefill_prompt(&mut self, tokens: &[u32], pos0: usize) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        // MITM: bucket prompt-processing launches separately from decode. Prefill
        // is one-shot per request, so its counts must not be averaged into the
        // per-token budget.
        infernix_tensor::cuda::mitm_phase("prefill");
        let hidden_dim = self.spec.hidden_size;
        let is_qwen35moe = self.qwen35moe.is_some();

        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            let why = if is_qwen35moe { self.qwen35_prefill_reject_reason() }
                      else { self.prefill_batch_reject_reason() };
            match why {
                None => eprintln!("  [PREFILL] batched, {} columns per call", prefill_width()),
                Some(why) => eprintln!("  [PREFILL] per-token — batched unavailable: {why}"),
            }
        }

        // qwen35 owns a separate forward and a separate chunker (24 of its 32
        // layers are recurrent), so it branches before the generic path.
        if is_qwen35moe {
            if tokens.len() >= 2 && self.qwen35_prefill_eligible() {
                // Super-chunk width on routed MoE, plain width on dense. The GPU
                // sub-blocks run `prefill_width()` columns either way; what the
                // wider outer chunk buys is the expert-grouped FFN, which only
                // exists on the MoE arm. A dense model would pay the paging
                // copies for nothing.
                let dense = self.qwen35moe.as_ref()
                    .map(|d| d.dims.is_dense_ffn()).unwrap_or(true);
                let step = if dense { prefill_width() } else { PREFILL_SUPER_M };
                let mut i = 0usize;
                while i < tokens.len() {
                    let end = (i + step).min(tokens.len());
                    self.forward_qwen35_prefill_chunk(&tokens[i..end], pos0 + i)?;
                    i = end;
                }
                self.mtp_warm_after_prefill(tokens, pos0);
                return Ok(());
            }
            for (i, &tok) in tokens.iter().enumerate() {
                self.qwen_token = tok;
                self.forward(pos0 + i)?;
            }
            return Ok(());
        }

        if tokens.len() >= 2 && self.prefill_is_batched() {
            // Diagnostic A/B: run BOTH paths over the same positions and report the
            // logit delta. The per-token pass goes first so the batched pass ends up
            // owning the KV cache (it overwrites every slot it reads, in order), which
            // leaves the model in exactly the state the fast path would have produced.
            // Off unless asked for; one env read per prompt, not per token.
            if std::env::var("INFERNIX_PREFILL_VERIFY").is_ok() {
                // `INFERNIX_PREFILL_N=1` narrows the batch to a single column. That
                // isolates the two candidate error sources: at N=1 the column-packing
                // and multi-column kernel indexing are inert, so whatever delta remains
                // is purely the kernel swap (fused QKV / fused gate-up / fused
                // down+residual vs uniform `gemv_*_mmvq_ncols_f32`). A delta that grows
                // with N would instead point at the packing.
                let width = prefill_width();
                for (i, &tok) in tokens.iter().enumerate() {
                    run_gpu_embedding(&self.ctx, &self.embed_tokens, tok, &mut self.embed_buf, hidden_dim)?;
                    self.forward(pos0 + i)?;
                }
                let reference = self.ctx.device_to_host(&self.logits_buf)
                    .map_err(InfernixError::BackendError)?;

                // Control run: the SAME per-token path, but with mmvq switched off so
                // every GEMV falls through to the unified `gemv_bigrows_256_f32` family.
                // Two independently written kernels for identical math, both believed
                // correct — so the delta between them is this model's noise floor for
                // "changed the kernel, not the math". Without this number, 0.4 on a
                // logit is unjudgeable; with it, it either sits inside the floor or
                // sticks out of it. `gpu_gemv` re-reads the var per call, so flipping
                // it here takes effect immediately.
                std::env::set_var("INFERNIX_NO_MMVQ", "1");
                for (i, &tok) in tokens.iter().enumerate() {
                    run_gpu_embedding(&self.ctx, &self.embed_tokens, tok, &mut self.embed_buf, hidden_dim)?;
                    self.forward(pos0 + i)?;
                }
                std::env::remove_var("INFERNIX_NO_MMVQ");
                let control = self.ctx.device_to_host(&self.logits_buf)
                    .map_err(InfernixError::BackendError)?;
                report_logit_delta(&reference, &control, tokens.len(), "CONTROL mmvq vs no-mmvq");

                let mut i = 0usize;
                while i < tokens.len() {
                    let end = (i + width).min(tokens.len());
                    self.forward_prefill_chunk(&tokens[i..end], pos0 + i)?;
                    i = end;
                }
                let batched = self.ctx.device_to_host(&self.logits_buf)
                    .map_err(InfernixError::BackendError)?;
                report_logit_delta(&reference, &batched, tokens.len(), &format!("mmvq vs batched N={width}"));
                report_logit_delta(&control, &batched, tokens.len(), &format!("no-mmvq vs batched N={width}"));
                return Ok(());
            }

            let width = prefill_width();
            let mut i = 0usize;
            while i < tokens.len() {
                let end = (i + width).min(tokens.len());
                self.forward_prefill_chunk(&tokens[i..end], pos0 + i)?;
                i = end;
            }
            return Ok(());
        }

        for (i, &tok) in tokens.iter().enumerate() {
            if is_qwen35moe {
                self.qwen_token = tok;
            } else {
                run_gpu_embedding(&self.ctx, &self.embed_tokens, tok, &mut self.embed_buf, hidden_dim)?;
            }
            self.forward(pos0 + i)?;
        }
        Ok(())
    }

    /// `gpu_gemv_mmvq_ncols` plus a named error when the format has no N-column
    /// kernel. Eligibility already screened the formats, so a `false` here means
    /// the screen and the dispatcher disagree — loud failure beats wrong output.
    #[allow(clippy::too_many_arguments)]
    fn ncols_gemm(&self, weight: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
                  rows: usize, cols: usize, fmt: FfnFormat, ncols: usize,
                  act_stride_bytes: u64, layer_idx: usize, what: &str) -> Result<()> {
        if self.gpu_gemv_mmvq_ncols(weight, output, rows, cols, fmt, ncols, act_stride_bytes)? {
            Ok(())
        } else {
            Err(InfernixError::BackendError(format!(
                "layer {layer_idx} {what}: no ncols mmvq kernel for {fmt:?}")))
        }
    }

    /// Check whether the model's dense-FFN layers are uniformly Q4_K with
    /// 256-aligned columns — the precondition for the batched n=2 FFN path.
    /// Mamba/SSM layers and MoE layers disqualify (different code paths).
    /// Computed in O(layers) once per call; cheap.
    fn n2_batched_eligible(&self) -> bool {
        // qwen35moe / Ornith / Qwen3.5-family route through `Qwen35MoeData`
        // and leave `self.layers` EMPTY (see the constructor at
        // llama_cuda.rs ~line 4115: `layers: Vec::new()`). Without this
        // early return the `for` loop body never runs and the function
        // falls through to `true`, which enables the n=2 batched path at
        // the caller. That path calls `run_gpu_embedding` against the
        // 1-element `embed_tokens` stub qwen35moe installs — token id > 1
        // overflows the buffer and the embedding-lookup bounds guard fires
        // with "embedding lookup out of range". Was the API-side "embedding
        // out of bounds" the user reported. Fix 2026-07-07.
        if self.qwen35moe.is_some() { return false; }
        // Empty layers vec would ALSO fall through — guard defensively for
        // any future arch that leaves `layers` empty like qwen35moe does.
        if self.layers.is_empty() { return false; }
        // GPT-2 family: affine LayerNorm + tanh-GELU + absolute positions.
        // The n2 recipe captures one SwiGLU/RMSNorm/RoPE sequence for every
        // layer; this arch computes all three differently, so it must run
        // two independent `forward_decode` calls instead.
        if self.arch_variant.use_layer_norm || self.arch_variant.ffn_gelu
            || !self.arch_variant.use_rope
        {
            return false;
        }
        // INT8/INT4 KV: the n2 attention uses `gpu_attn_decode_graph`, which
        // reads the f32 cache. Quant caches have no graph/n2 attn variant, so
        // letting this through would index the empty f32 Vec and panic (or
        // worse, read a 1-element stub). Fall back to two generic
        // `forward_decode` calls, which are wired for quant.
        if self.kv_q8 || self.kv_q4 { return false; }
        // NEW-010: the n=2 batched path bakes a single attention+RoPE+logits
        // recipe into its captured sequence. Any model with softcapped
        // attention, a final-logit softcap, embedding scaling (Gemma family),
        // sandwich norms, sliding-window attention, or longrope/multi-section
        // RoPE takes a different math path per layer — silently wrong logits
        // if we let it through. Fall back to the generic decode for those.
        let v = &self.arch_variant;
        if v.attn_softcap != 0.0
            || v.final_logit_softcap != 0.0
            || v.embed_scale != 1.0
            || v.use_post_attn_norm
            || v.use_post_ffn_norm
            || v.sliding_window != 0
            || v.rope_long_factors
            || v.rope_sections != [0; 4]
        {
            return false;
        }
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
                // CPU-resident variants also opt out (host marshaling per token).
                FfnKind::Moe(_) | FfnKind::MoeCpuFused(_) | FfnKind::MoeCpuPerExpert(_) => return false,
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

        // INT8/INT4 KV backstop — same class as forward_prefill_chunk's. The
        // attention here goes through gpu_attn_decode_graph, which reads the
        // f32 cache; with quant KV those Vecs are 1-element stubs.
        if self.kv_q8 || self.kv_q4 {
            return Err(InfernixError::BackendError(
                "n=2 batched decode is not wired for int8/int4 KV cache — \
                 caller must check n2_batched_eligible() first".into()));
        }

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
                    FfnKind::Moe(_) | FfnKind::MoeCpuFused(_) | FfnKind::MoeCpuPerExpert(_) => {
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

    /// Whether a CUDA graph is actually resident and being replayed.
    ///
    /// Distinct from `graph_captured`, which is also pinned true when capture is
    /// deliberately SKIPPED (CPU-MoE, routed MoE, observability modes) so the
    /// replay branch degrades to a no-op. Reporting `graph_captured` alone would
    /// claim graphs are active on models that are running the live forward every
    /// step — report this instead.
    #[inline]
    pub fn graph_active(&self) -> bool { self.decode_graph.is_some() }

    /// Capture CUDA graph for decode path on the MAIN compute stream.
    /// Uses RELAXED capture mode (llama.cpp pattern) — no separate stream needed.
    /// The graph captures forward_decode() kernels which all read pos from GPU pos_buf,
    /// making them graph-safe (pos changes between replays via H2D update before replay).
    pub fn capture_decode_graph(&mut self) -> Result<()> {
        if self.graph_captured { return Ok(()); }

        // Debug escape hatch: INFERNIX_NO_GRAPH=1 forces the live decode path
        // every step (used to bisect hybrid-SSM correctness vs graph capture).
        if std::env::var("INFERNIX_NO_GRAPH").is_ok() {
            self.graph_captured = true;
            self.decode_graph = None;
            return Ok(());
        }

        // Session J (T-50): if any layer's MoE storage is on CPU, the forward
        // path includes host D2H + AVX2 GEMV + H2D inside the captured region.
        // CUDA graphs cannot capture host work; cuStreamSynchronize inside
        // capture raises CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (901). Skip
        // capture and pin `graph_captured=true` so the replay branch above
        // becomes a no-op and the live forward runs every step instead.
        let any_cpu_moe = self.layers.iter().any(|l| matches!(l.ffn,
            FfnKind::MoeCpuFused(_) | FfnKind::MoeCpuPerExpert(_)));
        if any_cpu_moe {
            self.graph_captured = true;
            self.decode_graph = None;
            tracing::debug!("[GRAPH] skipped — CPU MoE active, host compute incompatible with capture");
            return Ok(());
        }

        // CRITICAL: Sync stream before capture to ensure no pending work.
        // Without this, cuStreamBeginCapture returns Error 900 (UNJOINED)
        // because pending async operations create implicit stream dependencies.
        self.ctx.sync().map_err(|e| InfernixError::BackendError(e))?;

        // Capture on the MAIN stream — no separate stream swap needed.
        // RELAXED mode captures only ops on this stream, avoiding Error 900.
        let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);

        // MITM: pin the phase across capture. Every kernel issued between
        // BeginCapture and EndCapture is exactly the set each replayed token
        // executes, so this phase's count IS the per-token kernel budget.
        // Pinning (rather than relabelling afterwards) keeps the pos 0/1
        // warmup passes in their own bucket.
        infernix_tensor::cuda::mitm_phase_pin("decode-graph");
        let self_ptr = self as *mut LlamaGpuModel;
        let graph = unsafe {
            CudaGraph::capture(stream_handle, || {
                let model = &mut *self_ptr;
                if let Err(e) = model.forward_decode() {
                    eprintln!("  [GRAPH] ERROR during capture: {}", e);
                }
            }).map_err(|e| InfernixError::BackendError(format!("graph capture: {}", e)))?
        };
        infernix_tensor::cuda::mitm_phase_unpin();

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
        // qwen35moe owns its embedding (host-dequant inside the forward); the
        // entry point just hands the token id over and dispatches.
        if self.qwen35moe.is_some() {
            self.qwen_token = token;
            self.forward(tokens.len() - 1)?;
            return self.ctx.device_to_host(&self.logits_buf)
                .map_err(|e| InfernixError::BackendError(e));
        }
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
        // qwen35moe: embedding is host-dequant inside the forward.
        if self.qwen35moe.is_some() {
            self.qwen_token = token;
            return self.forward(pos);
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
        // qwen35moe has no separate decode path (no CUDA graph); route through
        // the unified forward, which dispatches to forward_qwen35moe.
        if self.qwen35moe.is_some() {
            self.qwen_token = token;
            return self.forward(pos);
        }
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(format!("pos htod: {e}")))?;
        // Grow the paged block table for this position BEFORE the forward.
        // `forward()` covers prefill (it calls paged_prepare itself); this is
        // the decode entry, and without it a decode token that crosses a block
        // boundary reads a table entry the allocator never handed out. Host-side
        // bookkeeping + one h2d copy — cheap, and it must NOT live inside
        // `forward_decode`, which is captured into a CUDA graph.
        self.paged_prepare(pos)?;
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
        //
        // Defensive: also require `qwen35moe.is_none()` here — the eligibility
        // check now returns false for qwen35moe, but this second gate makes
        // the invariant local to the code that would OTHERWISE run the
        // unguarded `run_gpu_embedding` against the 1-elem embed_tokens stub.
        let use_batched = std::env::var("INFERNIX_NO_N2_BATCH").is_err()
            && self.qwen35moe.is_none()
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
        if pos == 0 && (!self.conv_state.is_empty() || !self.ssm_state.is_empty()) {
            // Recurrent state is CUMULATIVE — unlike the KV cache (idempotent
            // per-position stores), stepping the same position twice corrupts
            // the sequence permanently. Restarting a sequence from pos 0 must
            // therefore zero the conv/ssm states, not just rewind pos. This is
            // what made falcon-h1 output incoherent: the startup warmup ran a
            // generation at pos 0..3, and the first real request then prefilled
            // over an already-advanced state.
            for cs in self.conv_state.iter_mut() {
                if cs.len() > 1 {
                    self.ctx.stream.memset_zeros(cs).map_err(|e| InfernixError::BackendError(format!("{e}")))?;
                }
            }
            for ss in self.ssm_state.iter_mut() {
                if ss.len() > 1 {
                    self.ctx.stream.memset_zeros(ss).map_err(|e| InfernixError::BackendError(format!("{e}")))?;
                }
            }
        }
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
        // qwen35: the token embedding is a host dequant (the table is host
        // resident to save VRAM), so it runs in the prologue OUTSIDE the capture
        // region and the graph covers the layer stack only — exactly the split
        // the generic path below uses. This used to return early and skip
        // capture entirely, which left `graph_captured=false` on every model in
        // the family and made the benchmark's graph pass a duplicate of its
        // non-graph pass.
        if self.qwen35moe.is_some() {
            return self.embed_and_forward_graph_qwen35(token, pos);
        }
        // MITM: everything issued from here until forward_decode re-labels is
        // per-token work that lives OUTSIDE the captured graph (embedding
        // lookup, and later the sampler's argmax). Bucketing it separately is
        // what keeps the 'decode-graph' total equal to the true graph body.
        infernix_tensor::cuda::mitm_phase("decode-replay");

        // Step 1: Embed token into embed_buf
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;

        // Step 2: Upload pos to GPU pos_buf (always needed, NOT captured in graph)
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;

        // Step 2b: paged-KV block table. Must be OUTSIDE the capture region —
        // it is host bookkeeping plus one h2d copy — and must run before every
        // replay, because the replayed kernels index `block_table[pos/bs]` and
        // a decode token that crosses a block boundary needs a block the
        // allocator has not handed out yet.
        self.paged_prepare(pos)?;

        // Step 3: Forward — use graph if captured, otherwise warmup + capture
        if self.graph_captured {
            // Graph captured — replay (single CPU call for entire forward pass).
            // CPU-MoE models set graph_captured=true with decode_graph=None so
            // the replay branch is a no-op and we fall through to forward_decode().
            if let Some(ref graph) = self.decode_graph {
                let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
                graph.replay(stream_handle)
                    .map_err(|e| InfernixError::BackendError(format!("graph replay: {}", e)))?;
            } else {
                // No graph — run the live forward (CPU-MoE / host-compute path).
                self.forward_decode()?;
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

    /// qwen35 counterpart of `embed_and_forward_graph`.
    ///
    /// Same three-step shape as the generic path — stage the per-token inputs on
    /// the host, then capture or replay a graph over the pure-GPU remainder. The
    /// only structural difference is step 1: the embedding table lives in host
    /// RAM (at vocab 248320 x 4096 a device copy would consume most of the free
    /// VRAM on an 8 GB card), so one row is dequantized on the CPU into
    /// `embed_buf` instead of gathered by a kernel. Either way the graph body
    /// starts from `embed_buf` and never sees the token id.
    #[cfg(feature = "cuda")]
    fn embed_and_forward_graph_qwen35(&mut self, token: u32, pos: usize) -> Result<()> {
        infernix_tensor::cuda::mitm_phase("decode-replay");

        // Steps 1+2: embedding row, pos_buf, pos4, and the pos-0 state reset.
        // All host work, all outside any capture region.
        self.qwen35_prologue(token, pos)?;

        // Step 3: replay, capture, or run live.
        if self.graph_captured {
            if let Some(ref graph) = self.decode_graph {
                let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
                graph.replay(stream_handle)
                    .map_err(|e| InfernixError::BackendError(format!("qwen35 graph replay: {}", e)))?;
                return Ok(());
            }
            // Pinned true with no graph — the model was found ineligible at
            // capture time (routed MoE, CPU-MoE, or an observability mode).
            // Run the body live, every step.
            return self.forward_qwen35moe_body(pos);
        }
        if pos >= 2 {
            // First steady-state position. Capture, then replay once: capture
            // RECORDS without executing, so logits would otherwise be stale for
            // exactly this token.
            self.capture_qwen35_graph(pos)?;
            if let Some(ref graph) = self.decode_graph {
                let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
                graph.replay(stream_handle)
                    .map_err(|e| InfernixError::BackendError(
                        format!("qwen35 graph replay (post-capture): {}", e)))?;
                return Ok(());
            }
            return self.forward_qwen35moe_body(pos);
        }
        // Warmup (pos 0,1) — run live, no capture. Position 0 also carries the
        // recurrent-state reset, which must not be recorded.
        self.forward_qwen35moe_body(pos)
    }

    /// Capture the qwen35 GPU body into a CUDA graph on the main stream.
    ///
    /// `graph_captured` is pinned true in both outcomes. On the ineligible path
    /// `decode_graph` stays `None`, which turns the replay branch above into a
    /// fall-through to the live body — the same convention the generic
    /// `capture_decode_graph` uses for CPU-MoE models.
    #[cfg(feature = "cuda")]
    fn capture_qwen35_graph(&mut self, pos: usize) -> Result<()> {
        if self.graph_captured { return Ok(()); }

        if !self.qwen35_graph_eligible() {
            self.graph_captured = true;
            self.decode_graph = None;
            tracing::debug!("[GRAPH] qwen35 capture skipped — host work in forward body");
            return Ok(());
        }

        // Drain pending async work first. Without this `cuStreamBeginCapture`
        // returns error 900 (UNJOINED), because outstanding operations leave
        // implicit dependencies on the stream.
        self.ctx.sync().map_err(|e| InfernixError::BackendError(e))?;

        let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
        infernix_tensor::cuda::mitm_phase_pin("decode-graph");
        let self_ptr = self as *mut LlamaGpuModel;
        let captured = unsafe {
            CudaGraph::capture(stream_handle, || {
                let model = &mut *self_ptr;
                if let Err(e) = model.forward_qwen35moe_body(pos) {
                    eprintln!("  [GRAPH] qwen35 ERROR during capture: {}", e);
                }
            })
        };
        infernix_tensor::cuda::mitm_phase_unpin();

        match captured {
            Ok(graph) => {
                self.decode_graph = Some(graph);
                self.graph_captured = true;
                tracing::debug!("[GRAPH] qwen35 graph captured on main stream");
            }
            Err(e) => {
                // Capture failing is not fatal: the live body is still correct,
                // just slower. Pin the flag so we do not retry every token and
                // pay the sync each time.
                self.decode_graph = None;
                self.graph_captured = true;
                // Name the cause. The raw driver text is "CUDA 2", which tells
                // the user nothing; code 2 is CUDA_ERROR_OUT_OF_MEMORY, and by
                // far the most common way to hit it here is a large -c leaving
                // no room for the graph's own workspace. Say that.
                let s = e.to_string();
                let hint = if s.contains("CUDA 2") || s.to_lowercase().contains("out of memory") {
                    " — out of VRAM for the graph workspace; lower -c or free device memory"
                } else { "" };
                let free_gb = self.ctx.mem_get_info().ok()
                    .map(|(f, t)| format!(" (free {:.2} / {:.2} GB)", f as f64 / 1e9, t as f64 / 1e9))
                    .unwrap_or_default();
                tracing::warn!("[GRAPH] qwen35 capture failed ({e}){hint}{free_gb} \
                                — running the live forward every step (correct, ~launch-overhead slower)");
            }
        }
        Ok(())
    }

    /// Generate tokens — prefill + autoregressive decode.
    /// Wrapper that defaults to the legacy Llama-style EOS=2 stop check.
    /// Prefer `generate_with_eos` so the caller passes the model's real
    /// stop-token set (ChatML, Llama3, Gemma, etc.) — see
    /// `infernix_model::TokenizerWrapper::eos_token_ids()`.
    pub fn generate(&mut self, tokens: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        self.generate_with_eos(tokens, max_new_tokens, &[2])
    }

    /// Unsampled entry point — pure greedy argmax, no sampler, no grammar.
    /// Kept as a thin delegate so every existing caller keeps the exact
    /// on-device argmax path with zero added work.
    pub fn generate_with_eos(&mut self, tokens: &[u32], max_new_tokens: usize, eos_ids: &[u32]) -> Result<Vec<u32>> {
        self.generate_sampled(tokens, max_new_tokens, eos_ids, None, None)
    }

    /// Pick the next token from the logits currently in `self.logits_buf`.
    ///
    /// Fast path (no sampler, or a sampler that is provably argmax-equivalent,
    /// and no grammar): stays on the GPU via `gpu_argmax`, which downloads a
    /// single i32. Only when the outcome can actually differ do we pay the
    /// vocab-sized device-to-host copy. That keeps `inx run` and every greedy
    /// caller at exactly the cost they had before sampling existed.
    ///
    /// `grammar` is taken by `&mut Option<..>` rather than `Option<&mut ..>`
    /// so the loop can call this repeatedly: reborrowing an `Option<&mut dyn
    /// Trait>` is invariant in the trait object's lifetime, which would pin
    /// the first call's borrow for the whole function.
    fn pick_next_token(
        &mut self,
        previous: &[u32],
        sampler: Option<&crate::sampler::Sampler>,
        grammar: &mut Option<&mut dyn crate::grammar::GrammarBackend>,
    ) -> Result<u32> {
        let needs_host = grammar.is_some() || sampler.is_some_and(|s| !s.is_greedy());
        if !needs_host {
            let id = self.gpu_argmax()?;
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                // Context for a wrong argmax: is the logit vector garbage, or
                // is the winner just the wrong id on sane logits?
                if let Ok(l) = self.ctx.device_to_host(&self.logits_buf) {
                    let mut top: Vec<(usize, f32)> = l.iter().take(self.spec.vocab_size)
                        .enumerate().map(|(i, v)| (i, *v)).collect();
                    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    eprintln!("  [SAMPLE] gpu argmax={} top5={:?} norm={:.4}",
                        id, &top[..5.min(top.len())],
                        (l.iter().take(self.spec.vocab_size).map(|v| v * v).sum::<f32>()).sqrt());
                }
            }
            return Ok(id);
        }

        let mut logits = self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(format!("logits D2H: {}", e)))?;
        // logits_buf can be padded past vocab_size; sampling must never be
        // able to return an id the tokenizer cannot decode.
        logits.truncate(self.spec.vocab_size);
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, v)| (i, *v)).collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            eprintln!("  [SAMPLE] host top5={:?} norm={:.4}", &top[..5.min(top.len())],
                (logits.iter().map(|v| v * v).sum::<f32>()).sqrt());
        }

        // A grammar with no sampler still needs a sampler to carry the mask
        // into an argmax, so fall back to an explicit greedy one.
        let fallback;
        let s = match sampler {
            Some(s) => s,
            None => {
                fallback = crate::sampler::Sampler::from_params(
                    crate::sampler::SamplingParams::greedy(),
                );
                &fallback
            }
        };

        let id = match grammar.as_deref_mut() {
            Some(g) => {
                let id = s.sample_constrained(&mut logits, previous, Some(&mut *g)) as u32;
                // Advance the FSM by what was actually sampled, otherwise the
                // next mask is still the start-state mask.
                g.accept_token_id(id);
                id
            }
            None => s.sample_constrained(&mut logits, previous, None) as u32,
        };
        Ok(id)
    }

    /// Generate with optional sampling and optional grammar constraint.
    ///
    /// `sampler == None` means greedy; `grammar == None` means unconstrained.
    /// Both `None` is byte-for-byte the old `generate_with_eos` behaviour.
    pub fn generate_sampled(
        &mut self,
        tokens: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        sampler: Option<&crate::sampler::Sampler>,
        grammar: Option<&mut dyn crate::grammar::GrammarBackend>,
    ) -> Result<Vec<u32>> {
        self.generate_sampled_stop(tokens, max_new_tokens, eos_ids, sampler, grammar, &[], None)
    }

    /// `generate_sampled` plus OpenAI/llama.cpp `stop` SUBSTRINGS.
    ///
    /// Stop strings cannot be checked against token ids: a stop sequence is
    /// text, and its bytes routinely straddle a token boundary ("hello" may
    /// arrive as "hel" + "lo"). They have to be tested against the decoded
    /// suffix, which is why this needs the tokenizer.
    ///
    /// Until now `request.stop` was honoured only by the CPU Lite backend, so
    /// on the CUDA path — i.e. every real deployment — it was silently ignored
    /// and generation ran to `max_tokens`. Silently, because the response still
    /// looks well-formed; it is just longer than the caller asked for and
    /// contains the text they wanted to cut at.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_stop(
        &mut self,
        tokens: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
        sampler: Option<&crate::sampler::Sampler>,
        mut grammar: Option<&mut dyn crate::grammar::GrammarBackend>,
        stop: &[String],
        tokenizer: Option<&infernix_model::TokenizerWrapper>,
    ) -> Result<Vec<u32>> {
        let start = std::time::Instant::now();
        let hidden_dim = self.spec.hidden_size;
        let mut all_tokens = tokens.to_vec();

        // NEW-039 fix: `max_tokens: 0` must return zero completion tokens. The
        // first token used to be drawn from the prefill logits unconditionally,
        // so even a 0 budget produced one token (contract violation).
        if max_new_tokens == 0 {
            return Ok(all_tokens);
        }

        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [GEN] generate: input_tokens={} max_new={} ids={:?}", tokens.len(), max_new_tokens, tokens);
        }

        // Prefill: process all input tokens.
        //
        // qwen35moe / Ornith-family owns its embedding host-side (per-token
        // dequant from `qwen_token`) and stubs `self.embed_tokens` as a
        // 1-element buffer — calling `run_gpu_embedding` against that stub
        // OOBs the embedding table (caught by the bounds guard added earlier
        // this session). All the OTHER entry points (`embed_and_forward`,
        // `embed_and_forward_decode`, `embed_and_forward_graph`, `forward_gpu`)
        // already gate on `qwen35moe.is_some()` and short-circuit to
        // `self.forward(pos)` with `qwen_token` set. `generate_with_eos` was
        // missing that gate, so the SERVE path (which lands here through
        // `turbo::generate`) crashed on Ornith 35B while `inx run` (which
        // uses `embed_and_forward_graph` directly) succeeded. Fix 2026-07-07.
        // Batched multi-token prefill (T-PrefBatch) when the model is eligible,
        // per-token otherwise — `prefill_prompt` owns that decision so the
        // REPL, the server and the benchmark cannot drift apart.
        //
        // Prefix cache: a chat turn's prompt is the previous turn's text plus a
        // new message, so almost all of it is already resident. Restarting at
        // position 0 every request is what made a conversation get slower every
        // turn — measured on the 9B, a ~1200-token prompt cost 9.85 s against
        // 1.71 s for a 9-token one, for the same 64-token reply.
        let pf0 = std::time::Instant::now();
        let reused = self.prefill_prompt_cached(tokens)?;
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            let t_ms = pf0.elapsed().as_secs_f64() * 1000.0;
            let computed = tokens.len() - reused;
            eprintln!("  [GEN] prefill {} tokens in {:.3}ms ({} reused, {} computed, {:.3}ms/computed-tok)",
                tokens.len(), t_ms, reused, computed,
                t_ms / computed.max(1) as f64);
        }

        // First token from prefill logits.
        // (both the gpu_argmax and the host-sampling paths clone_dtoh, which
        // syncs the stream — no explicit sync needed)
        let first = self.pick_next_token(tokens, sampler, &mut grammar)?;
        all_tokens.push(first);
        self.total_tokens += 1;
        if DEBUG_TOKENS.load(Ordering::Relaxed) {
            eprintln!("  [GEN] first_generated_token={} (from prefill)", first);
        }
        if eos_ids.contains(&first) {
            self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0;
            return Ok(all_tokens);
        }

        // Stop-string state. Only the decoded TAIL needs checking, but a stop
        // sequence can straddle tokens, so we keep a window as long as the
        // longest stop string and slide it.
        let stop_active = !stop.is_empty() && tokenizer.is_some();
        let stop_window = stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut tail = String::new();
        let mut sdec = tokenizer.map(|t| t.stream_decoder());
        if stop_active {
            if let Some(d) = sdec.as_mut() { tail.push_str(&d.push(first)); }
        }

        // Decode loop. `max_new_tokens - 1` because the first token was already
        // drawn from the PREFILL logits above and pushed. Running the full count
        // here produced `max_tokens + 1` completion tokens on every response
        // that did not stop early — measured 8 -> 9, 32 -> 33, 2000 -> 2001 —
        // which breaks strict client-side token accounting and overruns budgets.
        let decode_steps = max_new_tokens.saturating_sub(1);
        let mut pos = tokens.len();
        let end_pos = tokens.len() + decode_steps;
        while pos < end_pos {
            let t0 = std::time::Instant::now();
            let tok = *all_tokens.last().unwrap();
            self.embed_and_forward_graph(tok, pos)?;
            // Penalties look at the whole sequence so far (prompt included),
            // windowed by the sampler's repeat_last_n — same as llama.cpp.
            let next_token = self.pick_next_token(&all_tokens, sampler, &mut grammar)?;
            let t_ms = t0.elapsed().as_secs_f64() * 1000.0;
            all_tokens.push(next_token);
            self.total_tokens += 1;
            pos += 1;
            // ── MTP (NextN) speculative step ──
            // Draft `k` tokens with the NextN module (trunk hidden state from
            // the step just executed + the accepted token's embedding), then
            // verify them with real target steps: each draft token is fed
            // through the trunk and its argmax must match the draft (greedy
            // lossless verification, SGLang-style). Mismatch → the corrective
            // target token is already in hand, so nothing is wasted.
            if self.mtp.is_some()
                && self.mtp_verify_enabled
                && !self.mtp_gate_paused
                && sampler.map(|s| s.is_greedy()).unwrap_or(true)
            {
                match self.mtp_speculative_step(&all_tokens, pos, eos_ids) {
                    Ok(Some(accepted_tokens)) if !accepted_tokens.is_empty() => {
                        let mut hit_eos = false;
                        for t in accepted_tokens {
                            if all_tokens.len() - 1 >= max_new_tokens + tokens.len() { break; }
                            // Stop-window decode for the pushed token (same
                            // bookkeeping the plain path does below).
                            if let Some(d) = sdec.as_mut() {
                                tail.push_str(&d.push(t));
                            }
                            if stop_active {
                                let hit = stop.iter().any(|s| tail.contains(s.as_str()));
                                if hit { break; }
                            }
                            all_tokens.push(t);
                            self.total_tokens += 1;
                            pos += 1;
                            if eos_ids.contains(&t) { hit_eos = true; break; }
                        }
                        if hit_eos { break; }
                        continue; // loop back: last pushed token gets forwarded next
                    }
                    Ok(_) => {}
                    Err(e) => tracing::warn!("MTP spec step failed: {e}"),
                }
            }
            if DEBUG_TOKENS.load(Ordering::Relaxed) {
                eprintln!("  [GEN] decode[{}] pos={} tok={} {:.3}ms graph={}", pos - tokens.len(), pos, next_token, t_ms, self.graph_captured);
            }
            if eos_ids.contains(&next_token) {
                if DEBUG_TOKENS.load(Ordering::Relaxed) {
                    eprintln!("  [GEN] EOS at pos={} (token={})", pos, next_token);
                }
                break;
            }
            // Stop substrings. Matching llama.cpp / OpenAI: the stop text is
            // NOT part of the completion, so the tokens that produced it are
            // trimmed off before returning.
            if stop_active {
                if let Some(d) = sdec.as_mut() { tail.push_str(&d.push(next_token)); }
                if let Some(hit) = stop.iter().find(|s| tail.contains(s.as_str())) {
                    if DEBUG_TOKENS.load(Ordering::Relaxed) {
                        eprintln!("  [GEN] stop string {hit:?} at pos={pos}");
                    }
                    // Drop the token that completed the stop sequence. Finer
                    // trimming would need a token->byte map the decoder does not
                    // expose; the caller re-decodes and truncates at the stop
                    // string anyway, and keeping it would leak the marker.
                    all_tokens.pop();
                    break;
                }
                // Keep only what a future stop string could still match.
                if tail.len() > stop_window * 2 {
                    let cut = tail.len() - stop_window;
                    // Never split a char boundary.
                    let cut = (0..=cut).rev().find(|&i| tail.is_char_boundary(i)).unwrap_or(0);
                    tail.drain(..cut);
                }
            }
        }

        // Publish the resident prefix for the NEXT request. A decode step at
        // position p consumes index p and produces index p+1, so the final token
        // has never been through a forward — hence `[..len-1]`. After a
        // stop-string trim this under-reports by one, which costs one token of
        // recompute and is the right direction to be wrong in.
        self.prefix_cache_commit(&all_tokens)?;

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

    /// Print first-3/last-3 values + sum, matching llama-eval-callback's format
    /// for direct numeric comparison against a reference dump.
    pub fn dump3(&self, buf: &CudaSlice<f32>, label: &str) {
        let _ = self.ctx.sync();
        let d = self.ctx.device_to_host(buf).unwrap_or_default();
        let n = d.len();
        if n < 6 { eprintln!("  [DUMP3] {} len={} {:?}", label, n, d); return; }
        let sum: f64 = d.iter().map(|&v| v as f64).sum();
        eprintln!("  [DUMP3] {} [{:.4}, {:.4}, {:.4}, ..., {:.4}, {:.4}, {:.4}] sum={:.6}",
            label, d[0], d[1], d[2], d[n-3], d[n-2], d[n-1], sum);
    }

    /// Per-op MITM observability for the qwen35moe forward.
    ///
    /// `forward_qwen35moe` is a separate function from `forward()`, so none of
    /// the 29 `mitm_check!` sites cover it — arming the dump on a qwen35 model
    /// would otherwise print nothing at all. That is the worst case for a debug
    /// tool: silence indistinguishable from "no problem found". This is the
    /// same contract as `mitm_check!` in a plain method, since the qwen35moe
    /// forward holds its buffers through raw pointers and cannot borrow `self`
    /// mutably around a macro.
    ///
    /// `n` is the op's LOGICAL length: the qwen35 scratch buffers are sized to
    /// the widest consumer, so a narrower op leaves a stale tail that would
    /// otherwise be reported as real data.
    #[inline]
    fn qmitm(&self, label: &str, buf: &CudaSlice<f32>, n: usize, pos: usize) {
        if !crate::mitm::dump_enabled() && !crate::mitm::enabled() { return; }
        if self.ctx.sync().is_err() { return; }
        let Ok(data) = self.ctx.device_to_host(buf) else { return };
        let k = n.min(data.len());
        crate::mitm::dump_at(label, &data[..k], pos);
        crate::mitm::compare_at(label, &data[..k], pos);
    }

    // ===================== MTP (NextN) speculative drafting =====================

    /// Load DeepSeek-style MTP (NextN) weights from a GGUF carrying
    /// `blk.{i}.nextn.*` tensors. Dims come from the tensors themselves —
    /// the NextN block can be a different width than the trunk (e.g. a
    /// 4096-wide dense head on a 2048-wide MoE trunk).
    /// Load a [rows, d] weight keeping only the first `rows` of the tensor's
    /// output rows (drops the gate half of qwen3.5's packed q+gate matrices).
    fn load_mtp_q_half(gguf: &infernix_model::GgufReader, names: &[String],
                       rows: usize, d: usize) -> Result<Vec<f32>> {
        for n in names {
            if gguf.tensor_exists(n) {
                let mut v = gguf.load_tensor_f32(n)?;
                let total_rows = v.len() / d;
                if total_rows < rows {
                    return Err(InfernixError::BackendError(format!(
                        "MTP: {n} has {total_rows} rows, expected >= {rows}")));
                }
                v.truncate(rows * d);
                return Ok(v);
            }
        }
        Err(InfernixError::BackendError(format!(
            "MTP: none of {names:?} present")))
    }

    pub fn load_mtp_from_gguf(&mut self, gguf: &infernix_model::GgufReader) -> Result<()> {
        let idx = (0..gguf.tensors.len())
            .find(|i| gguf.tensor_exists(&format!("blk.{i}.nextn.eh_proj.weight")))
            .ok_or_else(|| InfernixError::BackendError(
                "MTP: no blk.*.nextn.eh_proj.weight in GGUF".to_string()))?;
        let p = format!("blk.{idx}.nextn");

        let info = |name: &str| -> Result<infernix_model::gguf::TensorInfo> {
            gguf.tensors.get(name).cloned().ok_or_else(|| {
                InfernixError::BackendError(format!("MTP: missing tensor {name}"))
            })
        };
        // MTP module width = trunk hidden (enorm length) — the module output
        // feeds the shared lm_head, so it MUST match the trunk. This converter's
        // blk.40.attn_q is head-packed (rows = n_heads*head_dim > d), so
        // deriving d from eh_proj shape would give 4096 vs the trunk's 2048.
        let d = info(&format!("{p}.enorm.weight"))?.n_elements;
        let eh = info(&format!("{p}.eh_proj.weight"))?;
        if eh.n_elements != 2 * d * d {
            return Err(InfernixError::BackendError(format!(
                "MTP: eh_proj has {} elements, expected {} (2*{}*{}) — \
                 converter layout unsupported", eh.n_elements, 2*d*d, d, d)));
        }
        let eh_elems = eh.n_elements;

        let load = |name: &str, expect: usize| -> Result<Vec<f32>> {
            let i = info(name)?;
            if i.n_elements != expect {
                return Err(InfernixError::BackendError(format!(
                    "MTP: {name} has {} elements, expected {expect}", i.n_elements)));
            }
            gguf.load_tensor_f32(name)
        };
        // attn/ffn tensors: prefer nextn.* (correct for models whose nextn
        // block differs from the trunk); fall back to blk.{idx}.* (converters
        // that inline the nextn block).
        let tl = |names: &[String], expect: usize| -> Result<Vec<f32>> {
            for n in names {
                if gguf.tensor_exists(n) { return load(n, expect); }
            }
            Err(InfernixError::BackendError(format!(
                "MTP: none of {:?} present", names)))
        };
        let nx = |s: &str| format!("{p}.{s}");
        let blk = |s: &str| format!("blk.{idx}.{s}");

        // Attention dims from the block's own tensors (this converter keeps
        // attn/ffn under blk.{idx}.* and only enorm/hnorm/eh_proj under
        // nextn.*). FFN: no dense ffn_* exists in the MTP block — reuse the
        // trunk's shared expert (ffn_*_shexp), which is what the NextN block
        // computes in this conversion.
        // NOTE: TensorInfo.shape mirrors GGUF ne = [cols, rows] (column-major
        // convention), so shape[0] is the INPUT width here — derive the output
        // rows from n_elements / d instead.
        // True attention width from attn_output's input side (o: [d, attn_w]);
        // attn_q packs 2x that (q + gate).
        let n_attn = gguf.tensors.get(&nx("attn_output.weight"))
            .or_else(|| gguf.tensors.get(&blk("attn_output.weight")))
            .map(|t| t.n_elements / d).unwrap_or(d);
        let n_kv_dim = gguf.tensors.get(&nx("attn_k.weight"))
            .or_else(|| gguf.tensors.get(&blk("attn_k.weight")))
            .map(|t| t.n_elements / d).unwrap_or(d);
        let d_ffn = gguf.tensors.get(&nx("ffn_down.weight"))
            .or_else(|| gguf.tensors.get(&blk("ffn_down.weight")))
            .or_else(|| gguf.tensors.get(&blk("ffn_down_shexp.weight")))
            .map(|t| t.n_elements / d).unwrap_or(4 * d);

        let arch = gguf.architecture().to_string();
        let num_heads = gguf.get_usize(&format!("{arch}.attention.head_count"))
            .unwrap_or((n_attn / 64).max(1)).max(1);
        let head_dim = n_attn / num_heads;
        let rope_dim = gguf.get_usize(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim).min(head_dim);
        let rope_freq_base = gguf.get_f32(&format!("{arch}.rope.freq_base")).unwrap_or(10_000_000.0);
        // shared_head_norm: the final RMSNorm applied to h' BEFORE the shared
        // lm_head. Without it the LM head sees the module's raw residual and
        // argmax degenerates (measured: token 0 wins every draft).
        let shared_head_norm = tl(&[nx("shared_head_norm.weight"),
                                     blk("output_norm.weight")], d)?;

        let weights = crate::mtp::MtpWeights {
            enorm: load(&nx("enorm.weight"), d)?,
            hnorm: load(&nx("hnorm.weight"), d)?,
            eh_proj: load(&nx("eh_proj.weight"), eh_elems)?,
            // qwen3.5 standard-attn packs q+gate into attn_q (rows = 2*n_attn,
            // second half = sigmoid gate). The MTP drafter uses only the q half;
            // drafts are verified losslessly by the trunk anyway.
            w_q: Self::load_mtp_q_half(gguf, &[nx("attn_q.weight"), blk("attn_q.weight")], n_attn, d)?,
            w_k: tl(&[nx("attn_k.weight"), blk("attn_k.weight")], n_kv_dim * d)?,
            w_v: tl(&[nx("attn_v.weight"), blk("attn_v.weight")], n_kv_dim * d)?,
            w_o: tl(&[nx("attn_o.weight"), nx("attn_output.weight"),
                      blk("attn_o.weight"), blk("attn_output.weight")], d * n_attn)?,
            w_gate: tl(&[nx("ffn_gate.weight"), blk("ffn_gate.weight"),
                         blk("ffn_gate_shexp.weight")], d_ffn * d)?,
            w_up: tl(&[nx("ffn_up.weight"), blk("ffn_up.weight"),
                       blk("ffn_up_shexp.weight")], d_ffn * d)?,
            w_down: tl(&[nx("ffn_down.weight"), blk("ffn_down.weight"),
                         blk("ffn_down_shexp.weight")], d * d_ffn)?,
            // qwen3.5 packs q+gate interleaved in attn_q rows; keep BOTH halves
            // (the gate multiplies the attention output after w_o).
            w_q_gate: tl(&[nx("attn_q.weight"), blk("attn_q.weight")], 2 * n_attn * d)?,
            q_norm: tl(&[nx("attn_q_norm.weight"), blk("attn_q_norm.weight")], head_dim)?,
            k_norm: tl(&[nx("attn_k_norm.weight"), blk("attn_k_norm.weight")], head_dim)?,
            // Shared-expert scalar gate (sigmoid) — ffn_gate_inp_shexp is a
            // single-row projection producing the gate logit.
            shexp_gate: tl(&[nx("ffn_gate_inp_shexp.weight"), blk("ffn_gate_inp_shexp.weight")], d)?,
            shared_head_norm,
            input_layernorm: tl(&[nx("attn_norm.weight"), blk("attn_norm.weight")], d)?,
            post_attn_layernorm: tl(&[nx("ffn_norm.weight"), blk("ffn_norm.weight"),
                                      blk("post_attention_norm.weight")], d)?,
            head_dim,
            rope_dim,
            rope_freq_base,
            d_model: d,
            num_heads,
            n_kv_dim,
            n_q_dim: n_attn,
            d_ffn,
        };

        let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let depth = std::env::var("INFERNIX_MTP_DEPTH")
            .ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1).clamp(1, 4);

        let proposer = crate::mtp::MtpProposer::new(weights, eps, depth)?;
        tracing::info!("MTP (NextN) drafter loaded: blk.{idx} d={d} d_ffn={d_ffn} heads={num_heads} depth={depth}");
        self.mtp = Some(proposer);
        Ok(())
    }

    /// Run the shared LM head over one host hidden vector, return argmax id.
    fn mtp_lm_head_argmax(&mut self, h: &[f32]) -> Result<u32> {
        if h.len() != self.spec.hidden_size {
            return Err(InfernixError::BackendError(format!(
                "MTP: h' len {} != hidden {}", h.len(), self.spec.hidden_size)));
        }
        // qwen35moe installs a 1-element STUB in self.lm_head (lm_head_rows=0);
        // the real head is Qwen35MoeData::output_head (quantized, read through
        // the same gpu_gemv mmvq path the decode step uses). Routing the draft
        // head through the stub produced argmax-over-nothing = token 0 every
        // time — the "draft=0" degenerate-output bug.
        self.ctx.memcpy_htod_f32(h, &mut self.embed_buf)
            .map_err(|e| InfernixError::BackendError(format!("MTP: h' H2D: {e}")))?;
        // Raw-pointer escape (same pattern the forward paths use with dptr):
        // head.buf lives as long as self, and gpu_gemv's &self borrow on the
        // same struct is fine at runtime — the borrow checker just can't see it.
        let head_ptr: *const QWeight = {
            let d = self.qwen35moe.as_ref()
                .ok_or_else(|| InfernixError::BackendError(
                    "MTP: no output_head (tied embeddings unsupported)".into()))?;
            d.output_head.as_ref()
                .ok_or_else(|| InfernixError::BackendError(
                    "MTP: no output_head (tied embeddings unsupported)".into()))?
        };
        // Safety: self.qwen35moe is not mutated for the rest of this call.
        let head = unsafe { &*head_ptr };
        let (rows, cols, blocks, fmt) = (head.rows, head.cols, head.blocks, head.fmt);
        let head_buf: &CudaSlice<u8> = &head.buf;
        if self.logits_buf.len() < rows { return Err(InfernixError::BackendError(
            format!("MTP: logits_buf {} < vocab {rows}", self.logits_buf.len()))); }
        // Split-borrow escape for embed_buf (in) vs logits_buf (out): copy the
        // input via H2D into the buf the call reads, then take a raw pointer to
        // it so the mutable logits borrow doesn't overlap visibly.
        {
            let embed_ptr: *const CudaSlice<f32> = &self.embed_buf;
            let logits_ptr: *mut CudaSlice<f32> = &mut self.logits_buf;
            // Safety: distinct allocations; gpu_gemv reads *embed_ptr and
            // writes *logits_ptr with no aliasing.
            unsafe {
                (&*self as *const LlamaGpuModel as *mut LlamaGpuModel)
                    .as_ref().unwrap()
                    .gpu_gemv(&*embed_ptr, head_buf, &mut *logits_ptr, rows, cols, blocks, fmt)?;
            }
        }
        let vocab = rows;
        let logits = self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(format!("MTP: logits D2H: {e}")))?;
        Ok(logits.iter().take(vocab).enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32).unwrap_or(0))
    }

    /// Static wrapper so callers that hold split borrows of the head fields
    /// can dispatch without tripping E0502 (input and output are distinct
    /// scratch buffers but `&self.gpu_lm_head(...)` borrows all of self).
    fn gpu_lm_head_ref(ctx: &CudaContextWrapper, input: &CudaSlice<f32>,
                       weight: &CudaSlice<half::f16>, output: &mut CudaSlice<f32>,
                       rows: usize, cols: usize, _blocks: usize, _q50: Option<&CudaSlice<u8>>) -> Result<()> {
        // Minimal f16 GEMV identical in math to gpu_lm_head's f16 fallback.
        // The Q5_0 fast path lives on the &self method; MTP drafting runs at
        // most once per accepted draft, so the f16 path is plenty.
        // Same module/function set the main decode path uses (gpu_lm_head's
        // f16 fallback): gemv_f16_v2 module + gemv_f16, with shared-memory
        // staging sized cols*4. Picking the wrong module name silently breaks
        // every draft (named-symbol-not-found), so mirror the real dispatch.
        let module = ctx.get_module("gemv_f16_v2")
            .ok_or_else(|| InfernixError::BackendError("MTP: gemv_f16_v2 not loaded".into()))?;
        let func = module.load_function("gemv_f16")
            .map_err(|e| InfernixError::BackendError(format!("MTP: gemv_f16 load: {e}")))?;
        let smem = (cols * 4) as u32;
        let cfg = LaunchConfig { grid_dim: (((rows as u32 + 7) / 8).max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(rows as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("MTP: gemv launch: {e}")))
    }

    /// Static wrapper around gpu_rms_norm_into for split-borrow call sites.
    /// Mirrors gpu_rms_norm_into + gpu_rms_norm_rows_v's kernel dispatch but
    /// takes ctx + eps explicitly instead of &self.
    fn gpu_rms_norm_into_ref(ctx: &CudaContextWrapper, input: &CudaSlice<f32>,
                             weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>,
                             hidden: usize, eps: f32) -> Result<()> {
        let n_rows = input.len() / hidden;
        let module = ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32: {}", e)))?;
        let cfg = LaunchConfig { grid_dim: (n_rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(n_rows as i32)).arg(&(hidden as i32)).arg(&eps)
                .launch(cfg)
        }.map(|_| ()).map_err(|e| InfernixError::BackendError(format!("rms_norm: {}", e)))
    }

    /// One MTP speculative round: draft k tokens with the NextN module, then
    /// verify each by running a real trunk step and comparing argmax against
    /// the draft. Returns the accepted continuation tokens (excluding the
    /// anchor): accepted drafts in order, then the corrective target token at
    /// the first mismatch (or the last target token when everything matched).
    /// Empty result means drafting/verification produced nothing usable.
    fn mtp_speculative_step(
        &mut self,
        all_tokens: &[u32],
        pos: usize,
        eos_ids: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        if self.mtp.is_none() { return Ok(None); }
        let depth = self.mtp.as_ref().unwrap().depth.max(1);
        let hidden_size = self.spec.hidden_size;

        // ── 1. Trunk hidden state from the step just executed ──
        // Read the POST-final-norm hidden (scratch, what lm_head consumes) —
        // hidden_buf holds the PRE-norm residual, and enorm inside the module
        // is trained on the trunk's final-norm output. Feeding the pre-norm
        // residual silently degrades draft quality.
        // The CUDA-graph decode path leaves `scratch` untouched — hidden_buf
        // holds the PRE-final-norm residual. The MTP module consumes the trunk's
        // POST-final-norm hidden (what lm_head reads), so apply the final
        // RMSNorm ourselves before the D2H.
        {
            // Split borrows for the borrow checker: hidden_buf (in) and
            // scratch (out) are distinct allocations.
            let LlamaGpuModel { hidden_buf, norm, scratch, ctx, spec, .. } = self;
            Self::gpu_rms_norm_into_ref(ctx, hidden_buf, norm, scratch,
                                        spec.hidden_size, spec.rms_norm_eps)
                .map_err(|e| InfernixError::BackendError(format!("MTP: final norm: {e}")))?;
        }
        let h = self.ctx.device_to_host(&self.scratch)
            .map_err(|e| InfernixError::BackendError(format!("MTP: hidden D2H: {e}")))?;
        if h.len() < hidden_size {
            return Err(InfernixError::BackendError(format!(
                "MTP: hidden buf {} < hidden {}", h.len(), hidden_size)));
        }
        let h = h[..hidden_size].to_vec();

        // ── 2. Embedding lookup: GPU table row + D2H ──
        // The trunk's own embedding path (embed_tokens f16 table on GPU) is
        // the source of truth. Host-dequant of the quantized table produced
        // near-zero vectors for this converter's layout; reading through the
        // same GPU kernel the decode step uses cannot disagree with the trunk.
        self.qwen35moe.as_ref()
            .ok_or_else(|| InfernixError::BackendError("MTP: no qwen35moe data".into()))?;
        let mut emb_buf = self.ctx.alloc_f32(hidden_size)
            .map_err(InfernixError::BackendError)?;
        fn embed_lookup(model: &mut LlamaGpuModel, tok: u32,
                        _emb_buf: &mut CudaSlice<f32>, hidden_size: usize) -> Result<Vec<f32>> {
            // Host dequant of the quantized table row — IDENTICAL to what
            // qwen35_prologue does for the decode step itself (the GPU f16
            // table is a 1-element stub on this arch), so the drafter sees
            // exactly the embedding the trunk consumed.
            let data = model.qwen35moe.as_ref()
                .ok_or_else(|| InfernixError::BackendError("MTP: no qwen35moe data".into()))?;
            let t = tok as usize;
            let rb = data.tok_row_bytes;
            if rb == 0 || (t + 1) * rb > data.tok_host.len() {
                return Err(InfernixError::BackendError(format!(
                    "MTP: embedding row out of range (tok={t} row_bytes={rb} table={})",
                    data.tok_host.len())));
            }
            let row = t * rb;
            let mut out = Vec::new();
            LlamaGpuModel::dequant_to_f32_into(&data.tok_host[row..row + rb], &mut out, hidden_size, data.tok_fmt);
            Ok(out)
        }

        // ── 3. Draft k tokens (module + shared LM head on GPU) ──
        let anchor = *all_tokens.last().unwrap();
        let mut drafted: Vec<u32> = Vec::with_capacity(depth);
        let mut cur_hidden = h;
        let mut cur_tok = anchor;
        // Module cache mirrors the committed sequence, exactly like the
        // trunk KV and llama.cpp's persistent nextn cache: keep K/V for all
        // committed positions, truncate any speculative leftovers from the
        // previous round (rejected drafts), then attend over the full prefix.
        // A full reset made every draft attend over ONE token — drafts were
        // exact near pos 0 (warmup) and garbage once real context mattered.
        if let Some(m) = self.mtp.as_mut() {
            m.truncate_cache(pos.min(m.cache_len()));
        }
        for di in 0..depth {
            let emb = embed_lookup(self, cur_tok, &mut emb_buf, hidden_size)?;
            if self.mtp_stats_drafted < 1 && di == 0 {
                let cn: f32 = cur_hidden.iter().map(|v| v * v).sum::<f32>().sqrt();
                let en: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
                let d = self.qwen35moe.as_ref().unwrap();
                tracing::debug!("MTP dbg inputs: hidden_norm={cn:.3} emb_norm={en:.3} tok={cur_tok} row_bytes={} fmt={:?} host_len={}",
                    d.tok_row_bytes, d.tok_fmt, d.tok_host.len());
            }
            // Scope the module borrow so the LM-head dispatch (also &mut self)
            // can run inside the same iteration. The draft token produced at
            // this step sits at absolute position pos + di.
            let h_prime = {
                let mtp = self.mtp.as_mut().unwrap();
                mtp.module_forward_pub(&cur_hidden, &emb, pos + di)
            };
            if self.mtp_stats_drafted < 1 && di == 0 {
                let hn: f32 = h_prime.iter().map(|v| v * v).sum::<f32>().sqrt();
                let hmax = h_prime.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                tracing::debug!("MTP dbg h_prime: norm={hn:.3} absmax={hmax:.3}");
            }
            let h_normed = {
                let mtp = self.mtp.as_ref().unwrap();
                mtp.output_norm(&h_prime)
            };
            let tok = self.mtp_lm_head_argmax(&h_normed)?;
            drafted.push(tok);
            cur_hidden = h_prime;
            cur_tok = tok;
        }

        // ── 4. Batched verify — one weight sweep for all drafts ──
        // forward_qwen35_verify(tokens, pos0) runs tokens[0..n] as verify
        // columns: logits[i] is the target distribution for the token AFTER
        // tokens[i]. With tokens[0] = anchor and tokens[1..] = drafts, draft
        // d_i is accepted when argmax(logits[i]) == d_i. This is the sglang/
        // vLLM structure: verify columns are speculative writes; verify_commit
        // settles recurrence + position to the accepted prefix (snapshot
        // restore for the GDN layers, overwrite for KV).
        // tokens[0] = the just-sampled token t_{i+1}, which has NOT been
        // forwarded yet — it occupies position `pos`. (h from hidden_buf is
        // the trunk state at pos-1 after forwarding t_i.)
        let pos0 = pos;
        let mut tokens = Vec::with_capacity(drafted.len() + 1);
        tokens.push(anchor);
        tokens.extend_from_slice(&drafted);
        let logits_cols = match self.forward_qwen35_verify(&tokens, pos0) {
            Ok(v) => v,
            Err(e) => {
                // Verify failed — roll the position pointer back so the next
                // plain decode step reuses the anchor's slot, and skip drafting
                // this round (the anchor step's own state is still exact).
                self.rollback_to(pos)?;
                tracing::warn!("MTP verify failed: {e}");
                return Ok(None);
            }
        };

        let argmax = |row: &[f32]| -> u32 {
            row.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32).unwrap_or(0)
        };
        let mut n_accepted = 0usize;
        // One-shot diagnostics: compare draft vs target logits for the first
        // rounds (top-1 and margin) — removable once acceptance is healthy.
        if self.mtp_stats_drafted < 2 {
            for (i, &d_tok) in drafted.iter().enumerate() {
                let row = &logits_cols[i];
                let clen = self.mtp.as_ref().map(|m| m.cache_len()).unwrap_or(0);
                let best = argmax(row);
                let bv = row[best as usize];
                let dv = row.get(d_tok as usize).copied().unwrap_or(f32::NAN);
                tracing::debug!("MTP dbg col{i}: clen={} pos={pos0} draft={d_tok} target={best} target_logit={bv:.3} draft_logit={dv:.3} hnorm={:.3}", clen, cur_hidden.iter().map(|v| v*v).sum::<f32>().sqrt());
            }
        }
        for (i, &d_tok) in drafted.iter().enumerate() {
            if argmax(&logits_cols[i]) != d_tok { break; }
            n_accepted += 1;
            if eos_ids.contains(&d_tok) { break; }
        }
        tracing::debug!("MTP round: drafted={} accepted={}", drafted.len(), n_accepted);
        // Continuation: with a mismatch, the target's token for the next
        // position is argmax at the first rejected column (free corrective
        // token). With a full match, the last column's argmax is the next
        // real token. Either way the caller pushes these after the drafts.
        let mut out: Vec<u32> = drafted[..n_accepted].to_vec();
        out.push(argmax(&logits_cols[n_accepted]));

        // Settle recurrence + position to the accepted prefix: state after
        // consuming drafted[..n_accepted], i.e. after column n_accepted.
        self.verify_commit(pos0, drafted.len() + 1, n_accepted)?;

        self.mtp_stats_accepted += out.len() as u64;
        self.mtp_stats_drafted += drafted.len() as u64;
        // Adaptive gate: rolling acceptance over the last 32 rounds. When the
        // drafter contributes less than 0.35 accepted tokens per round on
        // average, pause it — at that rate the verify sweep costs more than
        // the accepted tokens return (measured 15 vs 31 tok/s on a weak head).
        const MTP_GATE_WINDOW: usize = 32;
        const MTP_GATE_MIN_ACC: f64 = 0.35;
        {
            const BONUS: f64 = 1.0; // the corrective token each round guarantees
            self.mtp_gate_window.push(out.len() as f64 - BONUS);
            if self.mtp_gate_window.len() > MTP_GATE_WINDOW {
                self.mtp_gate_window.remove(0);
            }
            if self.mtp_gate_window.len() == MTP_GATE_WINDOW {
                let acc = self.mtp_gate_window.iter().sum::<f64>() / MTP_GATE_WINDOW as f64;
                self.mtp_gate_paused = acc < MTP_GATE_MIN_ACC;
            }
        }
        Ok(Some(out))
    }

    /// MTP (NextN) speculative step for callers that drive their OWN decode
    /// loop — `inx run`'s REPL loop and `inx bench`'s decode passes cannot use
    /// `generate_sampled_stop`, because they own the sampler, the stop-string
    /// window and the streaming flush.
    ///
    /// Contract, identical to the call site inside `generate_sampled_stop`:
    /// the caller has just pushed `tokens.last()` WITHOUT forwarding it, and
    /// `pos` is the position that token occupies. On `Ok(Some(out))` the
    /// caller pushes every token of `out` and advances `pos` by `out.len()` —
    /// the KV and position state are already settled for that prefix. `out`
    /// always ends with a corrective token (the target's own next token), so
    /// a fully-rejected draft still yields one usable token. `Ok(None)` — no
    /// drafter loaded, adaptive gate paused, or verify failed — means "run the
    /// plain step"; the state is untouched in that case.
    ///
    /// Verification is argmax-based (greedy, lossless), so callers that
    /// sample must not call it — the same `is_greedy()` condition
    /// `generate_sampled_stop` applies itself.
    pub fn mtp_step(
        &mut self,
        tokens: &[u32],
        pos: usize,
        eos_ids: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        if self.mtp.is_none() || !self.mtp_verify_enabled || self.mtp_gate_paused {
            return Ok(None);
        }
        self.mtp_speculative_step(tokens, pos, eos_ids)
    }

    /// Whether a NextN drafter is resident (loaded via `load_mtp_from_gguf`).
    pub fn mtp_loaded(&self) -> bool {
        self.mtp.is_some()
    }

    /// `(drafted, accepted, rounds)` counters for the resident drafter, for
    /// the `[MTP]` summary lines `inx run` / `inx bench` print. `None` when
    /// no drafter is loaded (as opposed to "loaded but idle").
    pub fn mtp_counters(&self) -> Option<(u64, u64, u64)> {
        let m = self.mtp.as_ref()?;
        Some((self.mtp_stats_drafted, self.mtp_stats_accepted, m.stats.total_steps))
    }

    /// Warm the MTP module's KV cache over the prompt: replay every captured
    /// post-norm trunk hidden (positions pos0..pos0+m-1) through the module.
    /// The module then attends over the FULL context when drafting, matching
    /// how the NextN layer was trained — without this it attends over one
    /// token and acceptance collapses on real prompts.
    fn mtp_warm_after_prefill(&mut self, tokens: &[u32], pos0: usize) {
        if self.mtp.is_none() { return; }
        let cap = std::mem::take(&mut self.mtp_warm_capture);
        if cap.is_empty() { return; }
        let hidden_size = self.spec.hidden_size;
        let n = cap.len() / hidden_size;
        if n != tokens.len() {
            tracing::debug!("MTP warm: capture len {n} != prompt len {} — skipping", tokens.len());
            return;
        }
        let base = self.mtp_warm_pos0; // absolute position of capture row 0
        if let Some(m) = self.mtp.as_mut() {
            m.reset_cache();
        }
        // Rows [0..n-1] warm the cache; the last row's module output also
        // primes `h_prime` but the caller re-drafts anyway, so only the
        // cache side matters here.
        for i in 0..n {
            let h_row = cap[i * hidden_size..(i + 1) * hidden_size].to_vec();
            let emb = {
                // Same embedding source the drafter uses (tok_host dequant).
                let data = self.qwen35moe.as_ref().expect("qwen35moe present when mtp is");
                let t = tokens[i] as usize;
                let rb = data.tok_row_bytes;
                if rb == 0 || (t + 1) * rb > data.tok_host.len() { continue; }
                let row = t * rb;
                let mut out = Vec::new();
                LlamaGpuModel::dequant_to_f32_into(&data.tok_host[row..row + rb], &mut out, hidden_size, data.tok_fmt);
                out
            };
            let pos_i = base + i;
            let m = self.mtp.as_mut().unwrap();
            let _ = m.module_forward_pub(&h_row, &emb, pos_i);
        }
        tracing::info!("MTP module cache warmed over {n} prompt positions (pos0={base})");
    }
}