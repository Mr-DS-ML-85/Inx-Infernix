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

    // FFN weights (quantized raw bytes)
    gate_proj: CudaSlice<u8>, gate_rows: usize, gate_cols: usize, gate_blocks: usize, gate_fmt: FfnFormat,
    up_proj:   CudaSlice<u8>, up_rows: usize,   up_cols: usize,   up_blocks: usize,   up_fmt: FfnFormat,
    down_proj: CudaSlice<u8>, down_rows: usize,  down_cols: usize,  down_blocks: usize,  down_fmt: FfnFormat,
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
    pos_buf: CudaSlice<i32>,
    argmax_out_buf: CudaSlice<i32>,

    // KV cache: one buffer per layer
    k_cache: Vec<CudaSlice<f32>>,
    v_cache: Vec<CudaSlice<f32>>,
    kv_dim: usize,
    max_seq_len: usize,

    pub spec: ModelSpec,
    pub total_tokens: u64,
    pub total_time_ms: f64,
    pub flags: EngineFlags,
    pub debug: bool,

    // CUDA Graphs — capture decode forward pass, replay with single CPU call
    decode_graph: Option<CudaGraph>,
    pub graph_captured: bool,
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
        eprintln!("  Format detection:");
        for (fmt, count) in &format_counts {
            eprintln!("    {}: {} tensors", fmt, count);
        }
        load_standard_kernels_for_formats(&ctx, &needed_formats)
            .map_err(|e| InfernixError::BackendError(format!("Kernel load: {}", e)))?;

        // ── Read model metadata ──
        let arch = gguf.architecture().to_string();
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
            ..Default::default()
        };

        eprintln!("  [SPEC] arch={} layers={} hidden={} inter={} heads={} kv_heads={} head_dim={} vocab={} rope_theta={}",
            arch, num_layers, hidden_dim, intermediate_dim, num_heads, num_kv_heads, head_dim, vocab, rope_theta);
        for tn in ["token_embd.weight", "output.weight", "blk.0.ffn_down.weight", "blk.0.attn_v.weight"] {
            if let Some(t) = gguf.tensors.get(tn) {
                eprintln!("  [SPEC] {} dtype={:?} shape={:?}", tn, t.dtype, t.shape);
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
                eprintln!("  LM head Q5_0: {}x{}, {} blocks/row, {:.1} MB", vocab, hidden_dim, q50_blocks, q50_data.len() as f64 / 1e6);
                Some((buf, q50_blocks))
            } else {
                eprintln!("  LM head Q5_0: SKIP (could not load f32 data)");
                None
            }
        };

        eprintln!("  LM head: {}x{} f16{}", vocab, hidden_dim, if is_tied { " (tied)" } else { "" });

        // ── MITM: VRAM Budget Tracking ──
        let embed_vram = vocab * hidden_dim * 2;  // f16 = 2 bytes/element
        let lm_head_vram = if is_tied { 0 } else { vocab * hidden_dim * 2 };
        let mut total_weight_vram = embed_vram + lm_head_vram;
        eprintln!("  [VRAM] Embed: {:.1} MB (f16)", embed_vram as f64 / 1e6);
        eprintln!("  [VRAM] LM head: {:.1} MB (f16{})", lm_head_vram as f64 / 1e6, if is_tied { ", tied=shared" } else { "" });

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
                let data = gguf.load_tensor_f32(&format!("{}.ffn_norm.weight", p))?;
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

            let (gate_proj, gate_rows, gate_cols, gate_blocks, gate_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_gate.weight", p))?;
            let (up_proj, up_rows, up_cols, up_blocks, up_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_up.weight", p))?;
            let (down_proj, down_rows, down_cols, down_blocks, down_fmt) = Self::load_quant(gguf, &ctx, &format!("{}.ffn_down.weight", p))?;

            if crate::mitm::enabled() {
                eprintln!(
                    "  [FMT] layer{:02} q={:?} k={:?} v={:?} o={:?} | gate={:?} up={:?} down={:?}",
                    layers.len(), q_fmt, k_fmt, v_fmt, o_fmt, gate_fmt, up_fmt, down_fmt
                );
            }
            layers.push(LayerWeights {
                attn_norm, ffn_norm,
                q_proj, q_rows, q_cols, q_blocks, q_fmt,
                k_proj, k_rows, k_cols, k_blocks, k_fmt,
                v_proj, v_rows, v_cols, v_blocks, v_fmt,
                o_proj, o_rows, o_cols, o_blocks, o_fmt,
                q_bias, k_bias, v_bias,
                gate_proj, gate_rows, gate_cols, gate_blocks, gate_fmt,
                up_proj, up_rows, up_cols, up_blocks, up_fmt,
                down_proj, down_rows, down_cols, down_blocks, down_fmt,
            });
        }

        // ── Pre-allocate scratch buffers ──
        let max_inter = intermediate_dim;
        let max_seq_len = gguf.context_length().max(4096);

        let embed_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let hidden_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let scratch = ctx.alloc_f32(hidden_dim.max(max_inter)).map_err(|e| InfernixError::BackendError(e))?;
        let logits_buf = ctx.alloc_f32(vocab).map_err(|e| InfernixError::BackendError(e))?;
        let q_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let k_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let v_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let gate_buf = ctx.alloc_f32(max_inter).map_err(|e| InfernixError::BackendError(e))?;
        let up_buf = ctx.alloc_f32(max_inter).map_err(|e| InfernixError::BackendError(e))?;
        let pos_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        let argmax_out_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;

        // KV cache
        let cache_per_layer = max_seq_len * kv_dim;
        let mut k_cache = Vec::with_capacity(num_layers);
        let mut v_cache = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
            v_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
        }

        // ── MITM: Total VRAM Budget ──
        let kv_vram = 2 * num_layers * cache_per_layer * 4; // 2 caches * layers * elements * f32
        let scratch_vram = (hidden_dim + hidden_dim + hidden_dim.max(max_inter) + vocab + hidden_dim + kv_dim + kv_dim + max_inter + max_inter + 1 + 1) * 4;
        let layer_norms_vram = num_layers * hidden_dim * 4 * 2; // attn_norm + ffn_norm per layer

        eprintln!("  [VRAM] ════════════════════════════════════════");
        eprintln!("  [VRAM] EMBEDDINGS (f16):    {:.1} MB", embed_vram as f64 / 1e6);
        eprintln!("  [VRAM] LM HEAD (f16):       {:.1} MB{}", lm_head_vram as f64 / 1e6, if is_tied { " (tied)" } else { "" });
        eprintln!("  [VRAM] Layer norms:         {:.1} MB", layer_norms_vram as f64 / 1e6);
        eprintln!("  [VRAM] KV cache (f32):      {:.1} MB", kv_vram as f64 / 1e6);
        eprintln!("  [VRAM] Scratch bufs:        {:.1} MB", scratch_vram as f64 / 1e6);
        eprintln!("  [VRAM] ────────────────────────────────────");
        eprintln!("  [VRAM] TOTAL (no weights):  {:.1} MB", (embed_vram + lm_head_vram + layer_norms_vram + kv_vram + scratch_vram) as f64 / 1e6);
        eprintln!("  [VRAM] ════════════════════════════════════════");

        let (lm_head_q50, lm_head_blocks) = match lm_head_q50_buf {
            Some((buf, blocks)) => (Some(buf), blocks),
            None => (None, 0),
        };

        Ok(Self {
            ctx, embed_tokens, lm_head, lm_head_q50, lm_head_rows: vocab, lm_head_cols: hidden_dim, lm_head_blocks,
            norm, layers,
            embed_buf, hidden_buf, scratch, logits_buf, q_buf, k_buf, v_buf, gate_buf, up_buf,
            pos_buf, argmax_out_buf,
            k_cache, v_cache, kv_dim, max_seq_len,
            spec, total_tokens: 0, total_time_ms: 0.0,
            flags: EngineFlags::default(), debug: false,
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

        // Check kernel compatibility
        let compatible = match fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => cols % 256 == 0,
            FfnFormat::Q6_K => cols % 256 == 0, // native Q6_K path (dot_q6k)
            FfnFormat::Q8_0 => cols % 32 == 0,
            FfnFormat::Q5_0 => cols % 32 == 0,
            FfnFormat::F32 => true,
            FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 => false,
        };

        if !compatible {
            // Re-quantize to Q5_0 (fast register-only kernel)
            let f32_data = Self::dequant_to_f32(&bytes, n_elements, fmt);
            let q50_data = Self::quantize_f32_to_q5_0(&f32_data);
            let q50_blocks = cols / 32; // blocks per row, NOT total blocks
            eprintln!("    {}x{} {:?}→Q5_0 re-quantized", rows, cols, fmt);
            let dev = ctx.host_to_device_u8(&q50_data).map_err(|e| InfernixError::BackendError(e))?;
            Ok((dev, rows, cols, q50_blocks, FfnFormat::Q5_0))
        } else {
            let dev = ctx.host_to_device_u8(&bytes).map_err(|e| InfernixError::BackendError(e))?;
            Ok((dev, rows, cols, blocks, fmt))
        }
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

        // Copy embed_buf to hidden_buf (caller must set embed_buf before calling)
        self.ctx.stream.memcpy_dtod(&self.embed_buf, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;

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
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;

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

                // [2] QKV projections — fused if all Q5_0 (saves 2 launches/layer)
                if layer.q_fmt == FfnFormat::Q5_0 && layer.k_fmt == FfnFormat::Q5_0 && layer.v_fmt == FfnFormat::Q5_0
                   && layer.k_rows == layer.v_rows && layer.k_cols == layer.q_cols && layer.k_blocks == layer.v_blocks {
                    self.gpu_fused_qkv(scratch, &layer.q_proj, &layer.k_proj, &layer.v_proj,
                                       q, k, v, layer.q_rows, layer.k_rows, layer.q_cols,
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
                }

                // [2b] QKV bias (Qwen2-style). No-op for models without bias.
                if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }
                mitm_check!(ctx_ptr, q, &format!("layer{}.q_bias_added", layer_idx), pos);

                // [3] RoPE on Q (in-place)
                self.gpu_rope(q, num_heads, head_dim, freq_base)?;
                mitm_check!(ctx_ptr, q, &format!("layer{}.rope_q", layer_idx), pos);

                // [4] Fused RoPE K + store K to cache (1 launch instead of 2)
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                self.gpu_rope_and_store(&mut k_cache[layer_idx], k, num_kv_heads, head_dim, kv_dim, freq_base)?;

                // [5] Store V to cache (no RoPE for V)
                let offset = pos * kv_dim;
                self.gpu_store_cache(&mut v_cache[layer_idx], v, offset, kv_dim)?;

                // [5] Attention decode
                let kv_len = pos + 1;
                self.gpu_attn_decode(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, kv_len)?;
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.attn_out", layer_idx), pos);

                // [6] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;
                mitm_check!(ctx_ptr, q, &format!("layer{}.o_proj", layer_idx), pos);

                // ── FFN BLOCK ──

                // [7] Fused residual + FFN norm
                self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;
                mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_residual", layer_idx), pos);
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.ffn_norm", layer_idx), pos);

                // [8] Fused Gate+Up+SiLU*mul (1 launch) + Down + residual
                let fused_result = self.gpu_fused_gate_up(
                    scratch, &layer.gate_proj, &layer.up_proj, gate,
                    layer.gate_rows, layer.gate_cols, layer.gate_blocks,
                    layer.gate_fmt, layer.up_fmt,
                );
                if fused_result.is_ok() {
                    // Fused path: silu(gate·x) * (up·x) written to gate, then down GEMV
                    mitm_check!(ctx_ptr, gate, &format!("layer{}.fused_gate_up", layer_idx), pos);
                } else {
                    // Fallback: separate gate + up + silu_mul (3 launches)
                    let up = &mut *up_ptr;
                    self.gpu_gemv(scratch, &layer.gate_proj, gate, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt)?;
                    mitm_check!(ctx_ptr, gate, &format!("layer{}.gate_proj", layer_idx), pos);
                    self.gpu_gemv(scratch, &layer.up_proj, up, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt)?;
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
                self.gpu_gemv(gate, &layer.down_proj, scratch, layer.down_rows, layer.down_cols, layer.down_blocks, layer.down_fmt)?;
                mitm_check!(ctx_ptr, scratch, &format!("layer{}.down_proj", layer_idx), pos);
                self.gpu_add_into(hidden, scratch)?;
                mitm_check!(ctx_ptr, hidden, &format!("layer{}.ffn_out", layer_idx), pos);
                if std::env::var("INFERNIX_DIM_PROBE").is_ok() {
                    let ctx: &CudaContextWrapper = &*ctx_ptr;
                    if let Ok(hv) = ctx.device_to_host(hidden) {
                        eprintln!("  [GPU-PROBE] layer{} out d62={:.3} d490={:.3}", layer_idx, hv[62], hv[490]);
                    }
                }

                let layer_ms = layer_start.elapsed().as_secs_f64() * 1000.0;
                if DEBUG_TOKENS.load(Ordering::Relaxed) || pos == 0 {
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
            let lm_ms = lm_start.elapsed().as_secs_f64() * 1000.0;
            if DEBUG_TOKENS.load(Ordering::Relaxed) || pos == 0 {
                eprintln!("  [FWD] LM head: {:.3}ms", lm_ms);
            }
            mitm_check!(ctx_ptr, logits, "logits", pos);
        }

        let fwd_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        if DEBUG_TOKENS.load(Ordering::Relaxed) || pos <= 1 {
            eprintln!("  [FWD] pos={} total={:.3}ms", pos, fwd_ms);
        }

        Ok(())
    }

    // ═══════════════════════════════════════════════════════════
    // KERNEL LAUNCHES — SIMPLE, ONE FUNCTION EACH
    // ═══════════════════════════════════════════════════════════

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
        // Map format to unified kernel format_id
        // 0=Q4_K, 1=Q5_0, 2=Q8_0, 3=Q6_K, 4=F32
        let (format_id, block_weights) = match fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => (0i32, 256usize),
            FfnFormat::Q5_0 => (1i32, 32usize),
            FfnFormat::Q8_0 => (2i32, 32usize),
            FfnFormat::Q6_K => (3i32, 256usize),
            FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 | FfnFormat::F32 => {
                // Fallback to f32 GEMV (data was dequantized at load time)
                return self.gpu_gemv_f32(input, data, output, rows, cols);
            },
        };

        let blocks_per_row = cols / block_weights;

        // Try unified kernel first, fall back to per-format kernels
        let unified_module = self.ctx.get_module("gemv_unified");

        if let Some(module) = unified_module {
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

    /// LM head GEMV — persistent kernel: one block per SM, input stays in smem across ALL rows.
    /// This eliminates the block scheduling overhead for 151936 rows.
    fn gpu_lm_head(&self, input: &CudaSlice<f32>, weight: &CudaSlice<half::f16>, output: &mut CudaSlice<f32>,
                   rows: usize, cols: usize) -> Result<()> {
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
        let smem = (head_dim as u32 + 32) * 4;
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

    /// Fused gate+up GEMV with inline SiLU*mul — single kernel replaces 3 launches.
    /// Uses unified kernel with format_id parameter.
    fn gpu_fused_gate_up(&self, input: &CudaSlice<f32>, gate_data: &CudaSlice<u8>, up_data: &CudaSlice<u8>,
                          output: &mut CudaSlice<f32>, rows: usize, cols: usize, num_blocks: usize,
                          gate_fmt: FfnFormat, up_fmt: FfnFormat) -> Result<()> {
        if std::env::var("INFERNIX_NO_FUSED_FFN").is_ok() {
            return Err(InfernixError::BackendError("fused ffn disabled".into()));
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
            let func = module.load_function("gemv_fused_gate_up_unified_f32")
                .map_err(|e| InfernixError::BackendError(format!("gemv_fused_gate_up_unified_f32: {}", e)))?;

            let (grid_x, block_x, smem) = match format_id {
                1 => {  // Q5_0: 8 rows per block, 256 threads
                    (((rows as u32 + 7) / 8).max(1), 256u32, (cols as u32) * 4)
                },
                0 => {  // Q4_K: 1 row per block, 256 threads, chunks
                    (rows as u32, 256u32, 0u32)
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
    pub fn gpu_argmax(&mut self) -> Result<u32> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_quant"))
            .ok_or_else(|| InfernixError::BackendError("no argmax module".into()))?;
        let func = module.load_function("argmax_f32")
            .map_err(|e| InfernixError::BackendError(format!("argmax_f32: {}", e)))?;
        let vocab = self.spec.vocab_size;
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
        let smem = (head_dim as u32 + 32) * 4;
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

        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let q_ptr = &mut self.q_buf as *mut CudaSlice<f32>;
        let k_ptr = &mut self.k_buf as *mut CudaSlice<f32>;
        let v_ptr = &mut self.v_buf as *mut CudaSlice<f32>;
        let gate_ptr = &mut self.gate_buf as *mut CudaSlice<f32>;
        let up_ptr = &mut self.up_buf as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let lm_head_ptr = &self.lm_head as *const CudaSlice<half::f16>;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;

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

                // [1] Pre-norm
                self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;

                // [2] QKV projections — fused if all Q5_0
                if layer.q_fmt == FfnFormat::Q5_0 && layer.k_fmt == FfnFormat::Q5_0 && layer.v_fmt == FfnFormat::Q5_0
                   && layer.k_rows == layer.v_rows && layer.k_cols == layer.q_cols && layer.k_blocks == layer.v_blocks {
                    self.gpu_fused_qkv(scratch, &layer.q_proj, &layer.k_proj, &layer.v_proj,
                                       q, k, v, layer.q_rows, layer.k_rows, layer.q_cols,
                                       layer.q_blocks, layer.k_blocks)?;
                } else {
                    self.gpu_gemv(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                    self.gpu_gemv(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                    self.gpu_gemv(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;
                }

                // [2b] QKV bias (Qwen2-style). No-op for models without bias.
                if let Some(ref qb) = layer.q_bias { self.gpu_add_into(q, qb)?; }
                if let Some(ref kb) = layer.k_bias { self.gpu_add_into(k, kb)?; }
                if let Some(ref vb) = layer.v_bias { self.gpu_add_into(v, vb)?; }

                // [3] RoPE on Q
                self.gpu_rope(q, num_heads, head_dim, freq_base)?;

                // [4] Fused RoPE K + store K to cache
                self.gpu_rope_and_store(&mut k_cache[layer_idx], k, num_kv_heads, head_dim, kv_dim, freq_base)?;

                // [5] Store V to cache (graph-compatible: reads pos from pos_buf)
                self.gpu_store_cache_graph(&mut v_cache[layer_idx], v, kv_dim)?;

                // [6] Attention decode (graph-compatible: reads kv_len from pos_buf)
                self.gpu_attn_decode_graph(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch)?;

                // [7] O-projection
                self.gpu_gemv(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;

                // [8] Fused residual + FFN norm
                self.gpu_fused_residual_rmsnorm(hidden, q, &layer.ffn_norm, scratch)?;

                // [9] Fused Gate+Up+SiLU*mul
                let fused_result = self.gpu_fused_gate_up(
                    scratch, &layer.gate_proj, &layer.up_proj, gate,
                    layer.gate_rows, layer.gate_cols, layer.gate_blocks,
                    layer.gate_fmt, layer.up_fmt,
                );
                if fused_result.is_err() {
                    let up = &mut *up_ptr;
                    self.gpu_gemv(scratch, &layer.gate_proj, gate, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt)?;
                    self.gpu_gemv(scratch, &layer.up_proj, up, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt)?;
                    self.gpu_silu_mul(gate, up)?;
                }

                // [10] Down projection + residual
                let scratch2 = &mut *scratch_ptr;
                self.gpu_gemv(gate, &layer.down_proj, scratch2, layer.down_rows, layer.down_cols, layer.down_blocks, layer.down_fmt)?;
                self.gpu_add_into(hidden, scratch2)?;
            }
        }

        // Final RMSNorm + LM head
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            self.gpu_lm_head(scratch, &*lm_head_ptr, &mut *logits_ptr, self.spec.vocab_size, self.spec.hidden_size)?;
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
        eprintln!("  [GRAPH] CUDA graph captured on main stream (RELAXED mode)");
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
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;
        self.forward(pos)
    }

    /// Embed + forward_decode — clean path without graph, MITM, or timing overhead.
    /// Used by bench for steady-state decode measurement.
    pub fn embed_and_forward_decode(&mut self, token: u32, pos: usize) -> Result<()> {
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;
        run_gpu_embedding(&self.ctx, &self.embed_tokens, token, &mut self.embed_buf, self.spec.hidden_size)?;
        self.forward_decode()
    }

    /// Embed + forward with CUDA graph support.
    /// Flow: embed → upload pos → (warmup: forward_decode | capture | replay)
    /// Graph captures forward_decode() which reads pos from GPU pos_buf,
    /// so pos can change between replays via H2D update.
    pub fn embed_and_forward_graph(&mut self, token: u32, pos: usize) -> Result<()> {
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

        eprintln!("  [GEN] generate: input_tokens={} max_new={}", tokens.len(), max_new_tokens);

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
        eprintln!("  [GEN] first_generated_token={} (from prefill)", first);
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
            if DEBUG_TOKENS.load(Ordering::Relaxed) || pos < tokens.len() + 3 {
                eprintln!("  [GEN] decode[{}] pos={} tok={} {:.3}ms graph={}", pos - tokens.len(), pos, next_token, t_ms, self.graph_captured);
            }
            if next_token == 2 {
                eprintln!("  [GEN] EOS at pos={}", pos);
                break;
            }
        }

        self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0;
        eprintln!("  [GEN] done: {} tokens in {:.1}ms", all_tokens.len(), self.total_time_ms);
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
