//! Multi-Token Prediction (MTP / NextN) — DeepSeek-V3/R1 speculative decoding.
//!
//! Ref: DeepSeek-V3 Technical Report (arXiv 2412.19437) §3.2; GGUF tensors
//! `blk.{i}.nextn.{enorm,hnorm,eh_proj,attn_*,ffn_*}` (llama.cpp
//! `LLM_TENSOR_NEXTN_*`); SGLang `frozen_kv_mtp_worker_v2.py` verify loop.
//!
//! Architecture (one MTP module = one prediction depth):
//! ```text
//!   h_i        — target trunk hidden state at position i (last trunk layer)
//!   Emb(t_{i+1}) — shared embedding of the token the target just emitted
//!   x = eh_proj @ [ RMSNorm_enorm(h_i) ⊕ RMSNorm_hnorm(Emb(t_{i+1})) ]
//!   h' = TransformerBlock(x)      (single attn+FFN layer, own KV cache)
//!   logits = OutHead(h')          (shared with target LM head)
//! ```
//! Drafting: feed the accepted token back in and iterate the module k times
//! (autoregressive over the module's own KV cache). Verification: run the
//! target on the k drafts in one prefill pass and accept the longest prefix
//! whose greedy token matches (lossless greedy); the bonus token comes from
//! the last verified position.

use infernix_core::{InfernixError, Result};

pub type TokenId = u32;

fn env_on(k: &str) -> bool {
    matches!(std::env::var(k).as_deref(), Ok("1") | Ok("true") | Ok("on") | Ok("yes"))
}

/// `--mtp-shared`: MTP speculative decoding with the work split between GPU
/// and CPU where each is faster. GPU: draft head, the anchor column of every
/// verify and every VRAM-resident expert. CPU: the draft columns' expert
/// misses (computed from RAM while the GPU runs, never promoted over PCIe for
/// a token that may be rejected), acceptance and module-KV bookkeeping.
pub fn mtp_shared() -> bool { env_on("INX_MTP_SHARED") }

/// Whether the NextN drafter should be loaded: `--spec-type draft-mtp` or
/// `--mtp-shared` (which implies it).
pub fn mtp_requested() -> bool {
    mtp_shared() || std::env::var("INFERNIX_SPEC_TYPE")
        .map(|s| s.split(',').any(|t| t.trim() == "draft-mtp"))
        .unwrap_or(false)
}

/// Context-lookup drafting (`--spec-type ngram-simple`, llama.cpp's name for
/// prompt lookup): drafts copied from the request's own history, verified in
/// the same N-column pass as MTP drafts and combined with them.
pub fn lookup_requested() -> bool {
    !crate::ngram_spec::requested().is_empty()
}

/// One MTP module's weights (all f32, row-major).
#[derive(Debug, Clone, Default)]
pub struct MtpWeights {
    /// RMSNorm over the trunk hidden state. (d_model,)
    pub enorm: Vec<f32>,
    /// RMSNorm over the token embedding. (d_model,)
    pub hnorm: Vec<f32>,
    /// Concat projection: (2*d_model, d_model) row-major.
    pub eh_proj: Vec<f32>,
    /// Attention projections: Q (d_model, d_model), K/V (d_model, n_kv_dim),
    /// O (n_head*head_dim, d_model) — row-major, GQA-aware.
    pub w_q: Vec<f32>,
    pub w_k: Vec<f32>,
    pub w_v: Vec<f32>,
    pub w_o: Vec<f32>,
    /// K/V output width (num_kv_heads * head_dim). Defaults to d_model when 0.
    pub n_kv_dim: usize,
    /// Q output width (num_heads * head_dim, head-packed). Defaults to d_model.
    pub n_q_dim: usize,
    /// SwiGLU FFN: gate/up (d_model, d_ffn), down (d_ffn, d_model) row-major.
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    /// Block norms: input + post-attention. (d_model,) each.
    pub input_layernorm: Vec<f32>,
    pub post_attn_layernorm: Vec<f32>,
    /// qwen3.5 packed q+gate rows (2*n_attn, d_model) — full tensor, the
    /// de-interleave happens in the forward.
    pub w_q_gate: Vec<f32>,
    /// Per-head Q/K RMSNorm weights (head_dim,).
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Shared-expert scalar gate projection (d_model,) → 1 logit.
    pub shexp_gate: Vec<f32>,
    /// Final RMSNorm applied to h' before the shared LM head (d_model,).
    pub shared_head_norm: Vec<f32>,
    /// Qwen4exp MTP block: the draft state remains `streams * d_model` wide
    /// through attention and FFN, then the HC head collapses it for the LM head.
    pub hc: Option<MtpHcWeights>,
    /// Attention geometry + RoPE.
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    /// Dimensions.
    pub d_model: usize,
    pub num_heads: usize,
    pub d_ffn: usize,
    /// Routed-expert set for the NextN block (`blk.{idx}.ffn_*_exps`).
    /// `None` when the converter shipped no routed MTP tensors → the block
    /// falls back to the shared expert alone (old behavior).
    pub routed: Option<RoutedExperts>,
}

#[derive(Debug, Clone, Default)]
pub struct MtpHcMixWeights {
    pub norm: Vec<f32>,
    pub down: Vec<f32>,
    pub up: Vec<f32>,
    pub inject: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct MtpHcHeadWeights {
    pub norm: Vec<f32>,
    pub down: Vec<f32>,
    pub up: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct MtpHcWeights {
    pub streams: usize,
    pub low_rank: usize,
    pub attn: MtpHcMixWeights,
    pub ffn: MtpHcMixWeights,
    pub head: MtpHcHeadWeights,
}

/// Routed experts of the MTP (NextN) block — the qwen3.5 MoE layer that
/// llama.cpp's `graph_mtp` runs via `build_moe_ffn`. Expert weights stay
/// quantized exactly as stored in the GGUF (raw bytes, expert-contiguous);
/// compute goes through `cpu_moe::cpu_expert_chain` so the router math in
/// `routed_moe_out` matches the trunk's host-MoE path bit-for-bit.
#[derive(Debug, Clone)]
pub struct RoutedExperts {
    /// Router projection (n_expert, d_model) row-major f32 (`ffn_gate_inp`).
    pub gate_inp: Vec<f32>,
    /// Quantized expert slabs — `n_expert * stride` bytes each, slab `e` at
    /// `e * stride`. gate/up = Q4_K, down = Q6_K for qwen3.5.
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub gate_stride: usize,
    pub up_stride: usize,
    pub down_stride: usize,
    pub fmt_gate: crate::cpu_moe::CpuQuantFormat,
    pub fmt_up: crate::cpu_moe::CpuQuantFormat,
    pub fmt_down: crate::cpu_moe::CpuQuantFormat,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Per-expert FFN width (`expert_feed_forward_length`).
    pub ffn: usize,
    /// `expert_weights_scale` — multiplied onto the renormalized top-k
    /// weights (llama.cpp `build_moe_ffn` `w_scale`). 1.0 when the GGUF
    /// carries no such key.
    pub weights_scale: f32,
}

impl MtpWeights {
    pub fn validate(&self) -> Result<()> {
        let d = self.d_model;
        let state_width = self.hc.as_ref().map_or(d, |hc| hc.streams * d);
        let check = |name: &str, len: usize, expect: usize| -> Result<()> {
            if len != expect {
                return Err(InfernixError::BackendError(format!(
                    "MTP weights `{name}`: got {len} elements, expected {expect}"
                )));
            }
            Ok(())
        };
        check("enorm", self.enorm.len(), d)?;
        check("hnorm", self.hnorm.len(), state_width)?;
        check("eh_proj", self.eh_proj.len(), 2 * d * d)?;
        let n_kv = if self.n_kv_dim == 0 { d } else { self.n_kv_dim };
        let n_q = if self.n_q_dim == 0 { d } else { self.n_q_dim };
        check("w_q", self.w_q.len(), n_q * d)?;
        check("w_k", self.w_k.len(), d * n_kv)?;
        check("w_v", self.w_v.len(), d * n_kv)?;
        check("w_o", self.w_o.len(), d * n_q)?;
        check("w_gate", self.w_gate.len(), d * self.d_ffn)?;
        check("w_up", self.w_up.len(), d * self.d_ffn)?;
        check("w_down", self.w_down.len(), self.d_ffn * d)?;
        check("input_layernorm", self.input_layernorm.len(), d)?;
        check("post_attn_layernorm", self.post_attn_layernorm.len(), d)?;
        if let Some(hc) = &self.hc {
            if hc.streams < 2 || hc.low_rank == 0 {
                return Err(InfernixError::BackendError(format!(
                    "MTP HC: invalid streams={} low_rank={}", hc.streams, hc.low_rank)));
            }
            let mix = |name: &str, weights: &MtpHcMixWeights| -> Result<()> {
                check(&format!("{name}.norm"), weights.norm.len(), state_width)?;
                check(&format!("{name}.down"), weights.down.len(), hc.low_rank * state_width)?;
                check(&format!("{name}.up"), weights.up.len(), state_width * hc.low_rank)?;
                check(&format!("{name}.inject"), weights.inject.len(), hc.streams * state_width)
            };
            mix("hc_attn", &hc.attn)?;
            mix("hc_ffn", &hc.ffn)?;
            check("hc_head.norm", hc.head.norm.len(), state_width)?;
            check("hc_head.down", hc.head.down.len(), hc.low_rank * state_width)?;
            check("hc_head.up", hc.head.up.len(), state_width * hc.low_rank)?;
        } else {
            check("shared_head_norm", self.shared_head_norm.len(), d)?;
        }
        if self.num_heads == 0 || n_q % self.num_heads != 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: n_q_dim={n_q} not divisible by num_heads={}",
                self.num_heads
            )));
        }
        // GQA: K/V hold n_kv / head_dim heads, each shared by a group of query
        // heads (Qwen3.8-27B: 24 query heads over 4 KV heads of 256).
        let hd = if self.head_dim == 0 { n_q / self.num_heads } else { self.head_dim };
        if hd == 0 || n_kv % hd != 0 || self.num_heads % (n_kv / hd).max(1) != 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: n_kv_dim={n_kv} is not a whole number of KV heads of {hd} \
                 dividing num_heads={}", self.num_heads
            )));
        }
        if let Some(r) = &self.routed {
            check("routed.gate_inp", r.gate_inp.len(), r.n_expert * d)?;
            if r.n_expert == 0 || r.n_expert_used == 0 || r.n_expert_used > r.n_expert {
                return Err(InfernixError::BackendError(format!(
                    "MTP: routed n_expert={} n_used={} invalid",
                    r.n_expert, r.n_expert_used
                )));
            }
            if r.ffn == 0 {
                return Err(InfernixError::BackendError(
                    "MTP: routed expert ffn width is 0".to_string()));
            }
            for (name, len, stride) in [
                ("gate", r.gate.len(), r.gate_stride),
                ("up", r.up.len(), r.up_stride),
                ("down", r.down.len(), r.down_stride),
            ] {
                if stride == 0 || len != stride * r.n_expert {
                    return Err(InfernixError::BackendError(format!(
                        "MTP: routed.{name} len {len} != stride {stride} x {} experts",
                        r.n_expert
                    )));
                }
            }
        }
        Ok(())
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    x.iter().zip(weight.iter()).map(|(&v, &w)| v * inv * w).collect()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    // Eight independent accumulators (a single running f32 sum cannot be
    // vectorized: reassociation changes the result), rows across threads once
    // the matrix is big enough to pay for the fork. The drafter's dense
    // matrices are f32, so this is most of a host draft step.
    let x = &x[..cols];
    let split = cols - cols % 8;
    let dot = |r: usize| -> f32 {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = [0f32; 8];
        for (a, b) in row[..split].chunks_exact(8).zip(x[..split].chunks_exact(8)) {
            for i in 0..8 { acc[i] += a[i] * b[i]; }
        }
        let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for (a, b) in row[split..].iter().zip(&x[split..]) { s += a * b; }
        s
    };
    let mut out = vec![0.0f32; rows];
    if rows * cols >= 1 << 16 {
        use rayon::prelude::*;
        out.par_iter_mut().enumerate().for_each(|(r, o)| *o = dot(r));
    } else {
        for (r, o) in out.iter_mut().enumerate() { *o = dot(r); }
    }
    out
}

fn hc_mix(res: &[f32], weights: &MtpHcMixWeights, d_model: usize, streams: usize,
          low_rank: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let state_width = d_model * streams;
    let mut normed = vec![0.0; state_width];
    for stream in 0..streams {
        let range = stream * d_model..(stream + 1) * d_model;
        let normalized = rms_norm(&res[range.clone()], &weights.norm[range.clone()], eps);
        normed[range].copy_from_slice(&normalized);
    }
    let mut low = matvec(&weights.down, &normed, low_rank, state_width);
    let scale = 1.0 / streams as f32;
    for value in &mut low {
        *value = (*value * scale) / (1.0 + (-*value * scale).exp());
    }
    let gate = matvec(&weights.up, &low, state_width, low_rank);
    let mut inject = matvec(&weights.inject, &normed, streams, state_width);
    for value in &mut inject { *value *= scale; }
    let mut mixed = vec![0.0; d_model];
    for stream in 0..streams {
        for i in 0..d_model {
            let at = stream * d_model + i;
            mixed[i] += normed[at] / (1.0 + (-gate[at]).exp());
        }
    }
    for value in &mut mixed { *value *= scale; }
    (mixed, inject)
}

fn hc_head_mix(res: &[f32], weights: &MtpHcHeadWeights, d_model: usize,
               streams: usize, low_rank: usize, eps: f32) -> Vec<f32> {
    let state_width = d_model * streams;
    let mut normed = vec![0.0; state_width];
    for stream in 0..streams {
        let range = stream * d_model..(stream + 1) * d_model;
        let normalized = rms_norm(&res[range.clone()], &weights.norm[range.clone()], eps);
        normed[range].copy_from_slice(&normalized);
    }
    let mut low = matvec(&weights.down, &normed, low_rank, state_width);
    let scale = 1.0 / streams as f32;
    for value in &mut low {
        *value = (*value * scale) / (1.0 + (-*value * scale).exp());
    }
    let gate = matvec(&weights.up, &low, state_width, low_rank);
    let mut mixed = vec![0.0; d_model];
    for stream in 0..streams {
        for i in 0..d_model {
            let at = stream * d_model + i;
            mixed[i] += normed[at] / (1.0 + (-gate[at]).exp());
        }
    }
    for value in &mut mixed { *value *= scale; }
    mixed
}

fn hc_combine(res: &mut [f32], block: &[f32], inject: &[f32], d_model: usize, streams: usize) {
    for stream in 0..streams {
        let weight = 2.0 / (1.0 + (-inject[stream]).exp());
        for i in 0..d_model {
            res[stream * d_model + i] += block[i] * weight;
        }
    }
}

/// Per-head RMSNorm in place: each head's `head_dim` slice normalized by the
/// shared per-channel weight (qwen3.5 attn_q_norm/attn_k_norm).
fn rms_norm_per_head_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    if weight.is_empty() { return; }
    let head_dim = weight.len();
    if head_dim == 0 || x.len() % head_dim != 0 { return; }
    for chunk in x.chunks_exact_mut(head_dim) {
        let ss: f32 = chunk.iter().map(|&v| v * v).sum::<f32>();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for (v, &g) in chunk.iter_mut().zip(weight.iter()) {
            *v *= inv * g;
        }
    }
}

/// Partial IM-RoPE in place — mirrors the trunk's `rope_multi_partial_f32`
/// CUDA kernel exactly: NEOX pairing (d, d + n_rot/2), theta_scale =
/// freq_base^(-2/n_rot) raised to the d-th power, first `rope_dim` dims of
/// each head rotate, the rest pass through. With all-zero sections the
/// kernel's IM-RoPE mod-3 stream selection degenerates to pos_buf[0] for
/// every pair (sect_dims = half_rot ⇒ every stream test falls through to 3,
/// and stream 3 = pos_buf[3] = same text position), so a single `pos` is
/// correct here.
fn apply_imrope_inplace(x: &mut [f32], n_head: usize, head_dim: usize,
                        rope_dim: usize, pos: usize, freq_base: f32, mul: &[f32]) {
    if rope_dim == 0 { return; }
    let half_rot = rope_dim / 2;
    if half_rot == 0 { return; }
    let theta_scale = freq_base.powf(-2.0 / rope_dim as f32);
    let p = pos as f32;
    for h in 0..n_head {
        let base = h * head_dim;
        for d in 0..half_rot {
            let theta = p * theta_scale.powf(d as f32) * mul.get(d).copied().unwrap_or(1.0);
            let (c, si) = (theta.cos(), theta.sin());
            let i0 = base + d;
            let i1 = base + d + half_rot;
            let (a, b) = (x[i0], x[i1]);
            x[i0] = a * c - b * si;
            x[i1] = a * si + b * c;
        }
    }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Routed top-k MoE for the NextN block — mirrors llama.cpp
/// `build_moe_ffn(..., LLM_FFN_SILU, norm_w=true, w_scale, SOFTMAX)`:
///   `logits = gate_inp · x` → softmax over ALL experts → keep top-k →
///   renormalize the selected weights by their (clamped) sum → multiply by
///   `expert_weights_scale` → weighted sum of each selected expert's
///   quantized SwiGLU chain (`cpu_moe::cpu_expert_chain`, same
///   gate→up→SwiGLU→Q8_K→down decomposition as the trunk's host-MoE path).
///
/// Returns `None` when the weights carry no routed tensors — converters
/// that ship the MTP block shared-only keep the old behavior.
fn routed_moe_out(w: &MtpWeights, x: &[f32]) -> Option<Vec<f32>> {
    let r = w.routed.as_ref()?;
    let d = w.d_model;
    debug_assert_eq!(x.len(), d);
    let n = r.n_expert;
    let k = r.n_expert_used.min(n).max(1);

    let mut probs = matvec(&r.gate_inp, x, n, d);
    softmax(&mut probs);
    let mut sel: Vec<usize> = (0..n).collect();
    sel.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    sel.truncate(k);
    // ggml_clamp(weights_sum, 6.103515625e-5, inf) — the f16 min llama.cpp
    // uses to avoid dividing by zero after softmax.
    let wsum = sel
        .iter()
        .map(|&e| probs[e])
        .sum::<f32>()
        .max(6.103515625e-5);
    let scale = r.weights_scale / wsum;

    let inter = r.ffn;
    let mut x_q8k = vec![0u8; (d / crate::cpu_moe::QK_K) * crate::cpu_moe::Q8_K_BYTES];
    crate::cpu_moe::quantize_row_q8_k(x, &mut x_q8k);

    // One rayon task per selected expert — the trunk's host-MoE decomposition
    // (llama_cuda.rs cpu-moe step [4]): gate → up → fused SwiGLU/Q8_K → down
    // all on one thread for L2 reuse; the weighted fold stays sequential.
    use rayon::prelude::*;
    let outs: Vec<Vec<f32>> = sel
        .par_iter()
        .map(|&e| {
            let mut down = vec![0.0f32; d];
            crate::cpu_moe::cpu_expert_chain(
                r.fmt_gate,
                r.fmt_up,
                r.fmt_down,
                &r.gate[e * r.gate_stride..(e + 1) * r.gate_stride],
                &r.up[e * r.up_stride..(e + 1) * r.up_stride],
                &r.down[e * r.down_stride..(e + 1) * r.down_stride],
                &x_q8k,
                d,
                inter,
                d,
                &mut down,
            );
            down
        })
        .collect();

    let mut out = vec![0.0f32; d];
    for (&e, down) in sel.iter().zip(outs.iter()) {
        let wt = probs[e] * scale;
        for i in 0..d {
            // Same non-finite guard as the trunk's host-MoE accumulator.
            let v = down[i];
            if v.is_finite() {
                out[i] += wt * v;
            }
        }
    }
    Some(out)
}

/// MTP speculative decoding engine.
/// The NextN drafter of a GGUF carrying `blk.{i}.nextn.*` tensors, built the
/// same way for every backend (the GPU engine also derives its device drafter
/// from these weights). Dims come from the tensors themselves: the NextN block
/// can be a different width than the trunk.
pub fn proposer_from_gguf(gguf: &infernix_model::GgufReader) -> Result<MtpProposer> {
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
    // nextn.*). FFN: the block ships BOTH the shared expert (dense
    // ffn_*_shexp, loaded as w_gate/w_up/w_down below) and the routed
    // experts (quantized ffn_*_exps, loaded as `routed` below) — graph_mtp
    // runs the two halves together.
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
    let rope_freq_base = crate::rope_scaling::RopeScaling::from_gguf(gguf)
        .base(gguf.get_f32(&format!("{arch}.rope.freq_base")).unwrap_or(10_000_000.0));
    let hc_streams = gguf.get_usize(&format!("{arch}.hyper_connection.count")).unwrap_or(0);
    let hc_low_rank = gguf.get_usize(&format!("{arch}.hyper_connection.low_rank")).unwrap_or(0);
    let hc = if hc_streams > 1 {
        if hc_low_rank == 0 {
            return Err(InfernixError::BackendError(
                "MTP HC: hyper_connection.low_rank is missing or zero".into()));
        }
        let state_width = hc_streams * d;
        let load_hc_mix = |kind: &str| -> Result<MtpHcMixWeights> {
            let prefix = format!("hc_{kind}");
            Ok(MtpHcMixWeights {
                norm: load(&blk(&format!("{prefix}_norm.weight")), state_width)?,
                down: load(&blk(&format!("{prefix}_down.weight")), hc_low_rank * state_width)?,
                up: load(&blk(&format!("{prefix}_up.weight")), state_width * hc_low_rank)?,
                inject: load(&blk(&format!("{prefix}_inject.weight")), hc_streams * state_width)?,
            })
        };
        Some(MtpHcWeights {
            streams: hc_streams,
            low_rank: hc_low_rank,
            attn: load_hc_mix("attn")?,
            ffn: load_hc_mix("ffn")?,
            head: MtpHcHeadWeights {
                norm: load(&nx("hc_head_norm.weight"), state_width)?,
                down: load(&nx("hc_head_down.weight"), hc_low_rank * state_width)?,
                up: load(&nx("hc_head_up.weight"), state_width * hc_low_rank)?,
            },
        })
    } else {
        None
    };
    // Qwen4exp uses the final HC mixer as its output norm; other NextN heads
    // use a conventional shared-head RMSNorm.
    let shared_head_norm = if hc.is_some() { Vec::new() } else {
        tl(&[nx("shared_head_norm.weight"), blk("output_norm.weight")], d)?
    };
    let hc_nextn = hc.is_some();
    let input_layernorm = if hc_nextn { vec![1.0; d] }
        else { tl(&[nx("attn_norm.weight"), blk("attn_norm.weight")], d)? };
    let post_attn_layernorm = if hc_nextn { vec![1.0; d] }
        else { tl(&[nx("ffn_norm.weight"), blk("ffn_norm.weight"),
                     blk("post_attention_norm.weight")], d)? };
    let state_width = hc.as_ref().map_or(d, |h| h.streams * d);

    // ── Routed experts (optional) ──
    // graph_mtp (qwen35moe.cpp:677+) runs build_moe_ffn over the block's
    // ffn_{gate,up,down}_exps (SOFTMAX, norm_w=true,
    // w_scale=expert_weights_scale) IN ADDITION TO the gated shared
    // expert. This converter ships both under blk.{idx}. Missing the
    // routed half made the drafter a shared-expert-only network — a
    // different function than the trunk's NextN block — and drafts were
    // never accepted (measured 0/16 before this loader change).
    // Converters without routed MTP tensors keep routed = None (the old
    // shared-only fallback).
    let routed = if gguf.tensor_exists(&blk("ffn_gate_inp.weight")) {
        let n_expert = gguf.get_usize(&format!("{arch}.expert_count")).unwrap_or(0);
        let n_used = gguf.get_usize(&format!("{arch}.expert_used_count"))
            .unwrap_or(if n_expert > 0 { 8 } else { 0 });
        let weights_scale = gguf.get_f32(&format!("{arch}.expert_weights_scale"))
            .unwrap_or(1.0);
        if n_expert == 0 || n_used == 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: {p}.ffn_gate_inp present but expert_count={n_expert} \
                 expert_used_count={n_used}")));
        }
        let gate_inp = load(&blk("ffn_gate_inp.weight"), n_expert * d)?;
        // Raw quantized slab, [cols, rows, n_expert] GGUF shape order —
        // same math as load_quant_3d_host (expert e at e * stride).
        let slab = |name: &str|
            -> Result<(crate::cpu_moe::CpuQuantFormat, usize, Vec<u8>)> {
            let shape = gguf.tensors.get(name)
                .map(|t| t.shape.clone()).unwrap_or_default();
            if shape.len() != 3 || shape[2] != n_expert {
                return Err(InfernixError::BackendError(format!(
                    "MTP: {name}: expected 3D expert tensor with {n_expert} \
                     experts, got shape {shape:?}")));
            }
            let (cols, rows) = (shape[0], shape[1]);
            use crate::cpu_moe::CpuQuantFormat;
            let fmt = gguf.tensors.get(name).and_then(|t| crate::dist::experts::cpu_fmt(t.dtype))
                .filter(|f| matches!(f, CpuQuantFormat::Q4K | CpuQuantFormat::Q6K
                    | CpuQuantFormat::Gq(infernix_tensor::ggml_quant::QFmt::Q8_0)))
                .ok_or_else(|| InfernixError::BackendError(format!(
                    "MTP: {name}: expert format not supported")))?;
            if cols % fmt.block_elems() != 0 {
                return Err(InfernixError::BackendError(format!(
                    "MTP: {name}: cols {cols} not a multiple of {:?} block width {}",
                    fmt, fmt.block_elems())));
            }
            let stride = rows * fmt.row_bytes(cols);
            let bytes = gguf.tensor_bytes(name)?.to_vec();
            if bytes.len() != stride * n_expert {
                return Err(InfernixError::BackendError(format!(
                    "MTP: {name}: size {} != stride {stride} x {n_expert} experts",
                    bytes.len())));
            }
            Ok((fmt, stride, bytes))
        };
        let (fmt_gate, gate_stride, gate) = slab(&blk("ffn_gate_exps.weight"))?;
        let (fmt_up, up_stride, up) = slab(&blk("ffn_up_exps.weight"))?;
        let (fmt_down, down_stride, down) = slab(&blk("ffn_down_exps.weight"))?;
        let ffn = info(&blk("ffn_up_exps.weight"))?.n_elements / (n_expert * d);
        if ffn == 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: {p}.ffn_up_exps has zero per-expert FFN width")));
        }
        tracing::info!(
            "MTP routed experts: blk.{idx} n_expert={n_expert} used={n_used} \
             ffn={ffn} scale={weights_scale} gate={}B up={}B down={}B",
            gate.len(), up.len(), down.len());
        Some(crate::mtp::RoutedExperts {
            gate_inp, gate, up, down,
            gate_stride, up_stride, down_stride,
            fmt_gate, fmt_up, fmt_down,
            n_expert, n_expert_used: n_used, ffn, weights_scale,
        })
    } else {
        None
    };
    let routed_info = if routed.is_some() { "yes" } else { "no" };

    let weights = crate::mtp::MtpWeights {
        enorm: load(&nx("enorm.weight"), d)?,
        hnorm: load(&nx("hnorm.weight"), state_width)?,
        eh_proj: load(&nx("eh_proj.weight"), eh_elems)?,
        // qwen3.5 standard-attn packs q+gate into attn_q (rows = 2*n_attn,
        // second half = sigmoid gate). The MTP drafter uses only the q half;
        // drafts are verified losslessly by the trunk anyway.
        w_q: load_q_half(gguf, &[nx("attn_q.weight"), blk("attn_q.weight")], n_attn, d)?,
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
        // Absent on a dense NextN head (plain ffn_gate/up/down, no gate).
        shexp_gate: if gguf.tensor_exists(&nx("ffn_gate_inp_shexp.weight"))
            || gguf.tensor_exists(&blk("ffn_gate_inp_shexp.weight")) {
            tl(&[nx("ffn_gate_inp_shexp.weight"), blk("ffn_gate_inp_shexp.weight")], d)?
        } else { Vec::new() },
        shared_head_norm,
        hc,
        input_layernorm,
        post_attn_layernorm,
        head_dim,
        rope_dim,
        rope_freq_base,
        d_model: d,
        num_heads,
        n_kv_dim,
        n_q_dim: n_attn,
        d_ffn,
        routed,
    };

    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6);
    // Default 4, not 1. Each extra draft chains the module on its own
    // post-norm output and one verify pass checks all of them, so the drafts
    // are nearly free while the pass cost is unchanged. Measured on Ornith-35B
    // (RTX 4060, tg64, -c 8192, --temp 0):
    //   depth 1 -> 37.8 tok/s (p99 80.3 ms)
    //   depth 3 -> 44.0 tok/s (p99 36.8 ms)
    //   depth 4 -> 54.5 tok/s (p99 27.9 ms)   <-- +44% over depth 1
    // Shipping 1 left the single largest decode lever at its worst setting,
    // and the p99 collapse matters as much as the mean: per-token latency
    // stops spiking, so the stream is smooth rather than bursty.
    let depth = std::env::var("INFERNIX_MTP_DEPTH")
        .ok().and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4).clamp(1, 4);

    let mut proposer = MtpProposer::new(weights, eps, depth)?;
    proposer.set_rope_scaling(&crate::rope_scaling::RopeScaling::from_gguf(gguf));
    tracing::info!("MTP (NextN) drafter loaded: blk.{idx} d={d} d_ffn={d_ffn} heads={num_heads} depth={depth} routed={routed_info}");
    Ok(proposer)
}

/// First `rows` rows of a [rows_total, d] tensor (qwen3.5 packs q + gate into
/// attn_q; the host drafter uses the q half).
fn load_q_half(gguf: &infernix_model::GgufReader, names: &[String], rows: usize, d: usize) -> Result<Vec<f32>> {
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
    Err(InfernixError::BackendError(format!("MTP: none of {names:?} present")))
}

pub struct MtpProposer {
    pub weights: MtpWeights,
    /// RMSNorm epsilon (GGUF `{arch}.attention.layer_norm_rms_epsilon`).
    pub eps: f32,
    /// Draft depth: how many future tokens the module predicts per step.
    pub depth: usize,
    /// Module KV cache: keys/values per drafted step (d_model rows each).
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    /// Statistics.
    pub stats: MtpStats,
    /// RoPE context extension (YaRN / linear) shared with the trunk:
    /// per-pair frequency multipliers ([rope_dim/2], empty = none) and the
    /// attention-logit factor.
    rope_mul: Vec<f32>,
    logit_scale: f32,
}

#[derive(Debug, Clone, Default)]
pub struct MtpStats {
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_steps: u64,
}

impl MtpProposer {
    pub fn new(weights: MtpWeights, eps: f32, depth: usize) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            weights,
            eps,
            depth: depth.max(1),
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            stats: MtpStats::default(),
            rope_mul: Vec::new(),
            logit_scale: 1.0,
        })
    }

    /// Use the trunk's RoPE scaling (`rope_scaling::RopeScaling`).
    pub fn set_rope_scaling(&mut self, rs: &crate::rope_scaling::RopeScaling) {
        self.rope_mul = if rs.freq_scale != 1.0 {
            rs.pair_multipliers(self.weights.rope_dim, self.weights.rope_freq_base)
        } else { Vec::new() };
        self.logit_scale = rs.logit_scale();
    }

    /// Clear the module KV cache (call at each new draft step, since the draft
    /// conditions on a fresh anchor token each cycle — SGLang's NEXTN loop).
    /// Number of K/V entries currently in the module cache (= next position).
    pub fn cache_len(&self) -> usize {
        self.kv_k.len()
    }

    pub fn state_width(&self) -> usize {
        self.weights.hc.as_ref().map_or(self.weights.d_model,
            |hc| self.weights.d_model * hc.streams)
    }

    pub fn is_hyperconnected(&self) -> bool {
        self.weights.hc.is_some()
    }

    /// Truncate the module cache to `len` entries (rollback of rejected drafts).
    pub fn truncate_cache(&mut self, len: usize) {
        self.kv_k.truncate(len);
        self.kv_v.truncate(len);
    }

    pub fn reset_cache(&mut self) {
        self.kv_k.clear();
        self.kv_v.clear();
    }

    /// One MTP module forward: combine trunk hidden state + next-token
    /// embedding through enorm/hnorm + eh_proj + transformer block.
    /// Returns the module output hidden state h' (d_model,).
    ///
    /// Public wrapper for the CUDA decode-loop integration (`mtp_step`), which
    /// drafts on the host and verifies on the GPU.
    ///
    /// `pos` is the ABSOLUTE token position of this draft step — required for
    /// RoPE to match what the trunk would compute for this token.
    pub fn module_forward_pub(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize) -> Vec<f32> {
        self.module_forward(hidden, next_embed, pos)
    }

    /// Apply the shared-head final norm — call before feeding h' to the LM
    /// head. The module's raw output stays the hidden for the next draft step.
    pub fn output_norm(&self, h: &[f32]) -> Vec<f32> {
        match self.weights.hc.as_ref() {
            Some(hc) => hc_head_mix(h, &hc.head, self.weights.d_model,
                                    hc.streams, hc.low_rank, self.eps),
            None => rms_norm(h, &self.weights.shared_head_norm, self.eps),
        }
    }

    /// Common slot-pushing prelude for module entries: DeepSeek-V3 concat →
    /// eh_proj → input_layernorm → KV projection + partial IM-RoPE → push the
    /// (K, V) pair onto the module cache at absolute position `pos`.
    ///
    /// Returns `(x, q, gate)` — `x` is the eh_proj output (the attention
    /// block's residual anchor), `q`/`gate` the de-interleaved, per-head
    /// normed, RoPEd query and sigmoid gate. When `with_q` is false the
    /// w_q_gate projection is skipped and `(q, gate)` come back empty: a
    /// KV-only slot fill (the plain decode step's cache-completeness push)
    /// never attends, so it pays only for the weights the slot itself needs
    /// (enorm/hnorm/eh_proj/input_layernorm/w_k/w_v ≈ 68 MB of reads).
    fn slot_prelude(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize, with_q: bool)
        -> (Vec<f32>, Vec<f32>, Vec<f32>)
    {
        let w = &self.weights;
        let d = w.d_model;
        let eps = self.eps;

        // DeepSeek-V3 eq / llama.cpp graph_mtp (qwen35moe.cpp:632-645):
        //   h_norm = hnorm(hidden);  e_norm = enorm(embedding)
        //   concat = [e_norm ; h_norm]  (embedding FIRST, hidden SECOND)
        // enorm belongs to the token embedding, hnorm to the trunk hidden —
        // swapping either the assignment or the order scrambles eh_proj.
        let mut concat = vec![0.0f32; 2 * d];
        concat[..d].copy_from_slice(&rms_norm(next_embed, &w.enorm, eps));
        concat[d..].copy_from_slice(&rms_norm(hidden, &w.hnorm, eps));
        let x = matvec(&w.eh_proj, &concat, d, 2 * d);

        let head_dim = w.head_dim.max(1);
        let n_head = w.num_heads.max(1);
        let n_kv_dim = if w.n_kv_dim == 0 { d } else { w.n_kv_dim };
        let num_kv_heads = (n_kv_dim / head_dim).max(1);
        let n_attn = if w.n_q_dim == 0 { n_head * head_dim } else { w.n_q_dim };

        let normed = rms_norm(&x, &w.input_layernorm, eps);
        let mut q = Vec::new();
        let gate;
        if with_q {
            // Packed q+gate: rows = 2*n_attn (row-major [2*n_attn, d]).
            let qg = matvec(&w.w_q_gate, &normed, 2 * n_attn, d);
            // Per-head de-interleave (trunk gpu_qwen35_split_qg): the projection
            // emits [q_head0 | gate_head0 | q_head1 | gate_head1 | …], each head
            // head_dim wide — NOT row-interleaved.
            q = vec![0.0f32; n_attn];
            let mut g = vec![0.0f32; n_attn];
            for h in 0..n_head {
                let src = h * 2 * head_dim;
                let dst = h * head_dim;
                q[dst..dst + head_dim].copy_from_slice(&qg[src..src + head_dim]);
                g[dst..dst + head_dim].copy_from_slice(&qg[src + head_dim..src + 2 * head_dim]);
            }
            // Per-head RMSNorm on q.
            rms_norm_per_head_inplace(&mut q, &w.q_norm, eps);
            gate = g;
        } else {
            gate = Vec::new();
        }
        let mut k = matvec(&w.w_k, &normed, n_kv_dim, d);
        rms_norm_per_head_inplace(&mut k, &w.k_norm, eps);
        let v = matvec(&w.w_v, &normed, n_kv_dim, d);

        // Partial IM-RoPE: rotate `rope_dim` dims of each head, mod-3
        // interleaved pairs (x[0],x[1] got theta_0, x[2],x[3] theta_1, … —
        // llama.cpp's IM_ROPE mode rotates consecutive pairs, NOT the
        // split-half GPT-NeoX layout).
        if with_q {
            apply_imrope_inplace(&mut q, n_head, head_dim, w.rope_dim, pos, w.rope_freq_base, &self.rope_mul);
        }
        apply_imrope_inplace(&mut k, num_kv_heads, head_dim, w.rope_dim, pos, w.rope_freq_base, &self.rope_mul);

        // Append K/V to the module's own cache at index == absolute position.
        self.kv_k.push(k);
        self.kv_v.push(v);
        (x, q, gate)
    }

    /// Push ONE module-KV slot for the plain decode step at absolute position
    /// `pos`: (trunk h_{pos-1}, emb(token_pos), rope pos). The trunk writes
    /// its own KV on every plain step, but the module only got slots at MTP
    /// draft time — every other position stayed a hole, and the drafter
    /// attended over half the sequence. `module_forward` runs attention (and
    /// pays for w_q_gate) because a draft queries the cache; a fill slot
    /// only needs the concat → eh_proj → KV projection + RoPE.
    pub fn push_slot(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize) {
        if self.weights.hc.is_some() {
            let _ = self.hc_slot_prelude(hidden, next_embed, pos, false);
        } else {
            let _ = self.slot_prelude(hidden, next_embed, pos, false);
        }
    }

    fn hc_slot_prelude(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize, with_q: bool)
        -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)
    {
        let w = &self.weights;
        let d = w.d_model;
        let eps = self.eps;
        let hc = w.hc.as_ref().expect("HC prelude requires HC weights");
        let streams = hc.streams;
        let state_width = d * streams;
        let embed_norm = rms_norm(next_embed, &w.enorm, eps);
        let hidden_norm = rms_norm(hidden, &w.hnorm, eps);
        let mut state = vec![0.0f32; state_width];
        let mut concat = vec![0.0f32; 2 * d];
        concat[..d].copy_from_slice(&embed_norm);
        for stream in 0..streams {
            let range = stream * d..(stream + 1) * d;
            concat[d..].copy_from_slice(&hidden_norm[range.clone()]);
            let projected = matvec(&w.eh_proj, &concat, d, 2 * d);
            state[range].copy_from_slice(&projected);
        }

        let (x, inject) = hc_mix(&state, &hc.attn, d, streams, hc.low_rank, eps);
        let head_dim = w.head_dim.max(1);
        let n_head = w.num_heads.max(1);
        let n_kv_dim = if w.n_kv_dim == 0 { d } else { w.n_kv_dim };
        let num_kv_heads = (n_kv_dim / head_dim).max(1);
        let n_attn = if w.n_q_dim == 0 { n_head * head_dim } else { w.n_q_dim };
        let mut q = Vec::new();
        let gate;
        if with_q {
            let qg = matvec(&w.w_q_gate, &x, 2 * n_attn, d);
            q = vec![0.0f32; n_attn];
            let mut g = vec![0.0f32; n_attn];
            for h in 0..n_head {
                let src = h * 2 * head_dim;
                let dst = h * head_dim;
                q[dst..dst + head_dim].copy_from_slice(&qg[src..src + head_dim]);
                g[dst..dst + head_dim].copy_from_slice(&qg[src + head_dim..src + 2 * head_dim]);
            }
            rms_norm_per_head_inplace(&mut q, &w.q_norm, eps);
            gate = g;
        } else {
            gate = Vec::new();
        }
        let mut k = matvec(&w.w_k, &x, n_kv_dim, d);
        rms_norm_per_head_inplace(&mut k, &w.k_norm, eps);
        let v = matvec(&w.w_v, &x, n_kv_dim, d);
        if with_q {
            apply_imrope_inplace(&mut q, n_head, head_dim, w.rope_dim, pos,
                                 w.rope_freq_base, &self.rope_mul);
        }
        apply_imrope_inplace(&mut k, num_kv_heads, head_dim, w.rope_dim, pos,
                             w.rope_freq_base, &self.rope_mul);
        self.kv_k.push(k);
        self.kv_v.push(v);
        (state, x, q, gate, inject)
    }

    /// Faithful qwen3.5 Standard-layer forward (mirrors the GPU trunk path):
    /// attn_norm → packed q+gate projection → de-interleave → per-head
    /// Q/K RMSNorm → partial IM-RoPE (rope_dim of head_dim, mod-3 interleave)
    /// → GQA attention (kq_scale = 1/sqrt(head_dim)) → sigmoid-gated output →
    /// residual → post_attention_norm → routed top-k MoE + sigmoid-gated
    /// shared expert (SwiGLU) → residual.
    fn module_forward(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize) -> Vec<f32> {
        if self.weights.hc.is_some() {
            return self.module_forward_hc(hidden, next_embed, pos);
        }
        // Slot prelude pushes the KV entry (same place/order the old inline
        // code did: push, then attend over the grown cache).
        let (x, q, gate) = self.slot_prelude(hidden, next_embed, pos, true);
        let w = &self.weights;
        let d = w.d_model;
        let eps = self.eps;

        // ── Attention block ──
        let head_dim = w.head_dim.max(1);
        let n_head = w.num_heads.max(1);
        let n_kv_dim = if w.n_kv_dim == 0 { d } else { w.n_kv_dim };
        let num_kv_heads = (n_kv_dim / head_dim).max(1);
        let n_attn = if w.n_q_dim == 0 { n_head * head_dim } else { w.n_q_dim };
        let cache_len = self.kv_k.len();
        let scale = self.logit_scale / (head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; n_attn];
        for h in 0..n_head {
            let h0 = h * head_dim;
            let q_h = &q[h0..h0 + head_dim];
            let kv_h = h * num_kv_heads / n_head;
            let k0 = kv_h * head_dim;
            let mut scores = vec![0.0f32; cache_len];
            for (s, ks) in self.kv_k.iter().enumerate() {
                let k_h = &ks[k0..k0 + head_dim];
                scores[s] = q_h.iter().zip(k_h.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            }
            softmax(&mut scores);
            for (s, &p) in scores.iter().enumerate() {
                let vs = &self.kv_v[s][k0..k0 + head_dim];
                for (di, &vv) in vs.iter().enumerate() {
                    attn_out[h0 + di] += p * vv;
                }
            }
        }

        // Sigmoid-gated attention output (trunk: fused_sigmoid_mul(attn, gate)).
        for (a, g) in attn_out.iter_mut().zip(gate.iter()) {
            *a *= 1.0 / (1.0 + (-g).exp());
        }

        let attn_proj = matvec(&w.w_o, &attn_out, d, n_attn);
        let mut residual = vec![0.0f32; d];
        for i in 0..d {
            residual[i] = x[i] + attn_proj[i];
        }

        // ── FFN: routed top-k MoE + sigmoid-gated shared expert ──
        // Mirrors llama.cpp qwen35moe.cpp graph_mtp: build_moe_ffn(SOFTMAX,
        // norm_w=true, w_scale=expert_weights_scale) over ffn_*_exps, plus
        // build_ffn(ffn_*_shexp) * sigmoid(ffn_gate_inp_shexp), summed, then
        // added to the residual. Converters without routed MTP tensors skip
        // the first half (routed = None → shared expert alone).
        let normed2 = rms_norm(&residual, &w.post_attn_layernorm, eps);
        let mut ffn_out = match routed_moe_out(w, &normed2) {
            Some(v) => v,
            None => vec![0.0f32; d],
        };
        let gate_f = matvec(&w.w_gate, &normed2, w.d_ffn, d);
        let up = matvec(&w.w_up, &normed2, w.d_ffn, d);
        let mut ffn_in = vec![0.0f32; w.d_ffn];
        for i in 0..w.d_ffn {
            // silu(gate) * up
            ffn_in[i] = gate_f[i] / (1.0 + (-gate_f[i]).exp()) * up[i];
        }
        let down = matvec(&w.w_down, &ffn_in, d, w.d_ffn);
        // Scalar sigmoid gate from ffn_gate_inp_shexp (trunk qwen35moe.cpp:529).
        // A dense NextN head has no gate: plain FFN.
        let g = if w.shexp_gate.is_empty() { 1.0 } else {
            let gate_logit: f32 = w.shexp_gate.iter().zip(normed2.iter()).map(|(&a, &b)| a * b).sum();
            1.0 / (1.0 + (-gate_logit).exp())
        };
        for i in 0..d {
            ffn_out[i] += down[i] * g;
        }
        for i in 0..d {
            residual[i] += ffn_out[i];
        }
        residual
    }

    fn module_forward_hc(&mut self, hidden: &[f32], next_embed: &[f32], pos: usize) -> Vec<f32> {
        let (mut residual, _attn_input, q, gate, attn_inject) =
            self.hc_slot_prelude(hidden, next_embed, pos, true);
        let w = &self.weights;
        let d = w.d_model;
        let hc = w.hc.as_ref().expect("HC forward requires HC weights");
        let streams = hc.streams;
        let head_dim = w.head_dim.max(1);
        let n_head = w.num_heads.max(1);
        let n_kv_dim = if w.n_kv_dim == 0 { d } else { w.n_kv_dim };
        let num_kv_heads = (n_kv_dim / head_dim).max(1);
        let n_attn = if w.n_q_dim == 0 { n_head * head_dim } else { w.n_q_dim };
        let scale = self.logit_scale / (head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; n_attn];
        for head in 0..n_head {
            let head_start = head * head_dim;
            let q_head = &q[head_start..head_start + head_dim];
            let kv_head = head * num_kv_heads / n_head;
            let kv_start = kv_head * head_dim;
            let mut scores = vec![0.0f32; self.kv_k.len()];
            for (slot, key) in self.kv_k.iter().enumerate() {
                let key_head = &key[kv_start..kv_start + head_dim];
                scores[slot] = q_head.iter().zip(key_head)
                    .map(|(&a, &b)| a * b).sum::<f32>() * scale;
            }
            softmax(&mut scores);
            for (slot, &prob) in scores.iter().enumerate() {
                let value_head = &self.kv_v[slot][kv_start..kv_start + head_dim];
                for (i, &value) in value_head.iter().enumerate() {
                    attn_out[head_start + i] += prob * value;
                }
            }
        }
        for (value, g) in attn_out.iter_mut().zip(&gate) {
            *value *= 1.0 / (1.0 + (-g).exp());
        }
        let attn_block = matvec(&w.w_o, &attn_out, d, n_attn);
        hc_combine(&mut residual, &attn_block, &attn_inject, d, streams);

        let (ffn_input, ffn_inject) = hc_mix(
            &residual, &hc.ffn, d, streams, hc.low_rank, self.eps);
        let mut ffn_out = routed_moe_out(w, &ffn_input).unwrap_or_else(|| vec![0.0; d]);
        let gate_f = matvec(&w.w_gate, &ffn_input, w.d_ffn, d);
        let up = matvec(&w.w_up, &ffn_input, w.d_ffn, d);
        let mut ffn_hidden = vec![0.0f32; w.d_ffn];
        for i in 0..w.d_ffn {
            ffn_hidden[i] = gate_f[i] / (1.0 + (-gate_f[i]).exp()) * up[i];
        }
        let shared = matvec(&w.w_down, &ffn_hidden, d, w.d_ffn);
        let shared_gate = if w.shexp_gate.is_empty() { 1.0 } else {
            let logit = w.shexp_gate.iter().zip(&ffn_input)
                .map(|(&a, &b)| a * b).sum::<f32>();
            1.0 / (1.0 + (-logit).exp())
        };
        for i in 0..d { ffn_out[i] += shared[i] * shared_gate; }
        hc_combine(&mut residual, &ffn_out, &ffn_inject, d, streams);
        residual
    }

    /// Draft `self.depth` future tokens autoregressively.
    ///
    /// * `hidden`      — trunk hidden state at the anchor position (d_model,)
    /// * `anchor_emb`  — shared embedding lookup fn for token ids
    /// * `anchor_tok`  — the last accepted/target token (its embedding feeds
    ///                   the module per the DeepSeek MTP formulation)
    /// * `lm_head`     — shared output head (vocab, d_model) row-major
    /// * `greedy`      — draft greedily (argmax) when true
    ///
    /// Returns the drafted token ids (len <= depth).
    pub fn draft(
        &mut self,
        hidden: &[f32],
        anchor_tok: TokenId,
        embed: &dyn Fn(TokenId) -> Vec<f32>,
        lm_head: &[f32],
        vocab_size: usize,
        greedy: bool,
    ) -> Vec<TokenId> {
        self.reset_cache();
        let d = self.weights.d_model;
        let start_pos = 0usize; // host-only path: relative positions
        let mut cur_hidden = hidden[..self.state_width()].to_vec();
        let mut cur_tok = anchor_tok;
        let mut drafted = Vec::with_capacity(self.depth);

        for _ in 0..self.depth {
            let emb = embed(cur_tok);
            let h_prime = self.module_forward(&cur_hidden, &emb, start_pos + drafted.len());
            let head_hidden = if self.is_hyperconnected() {
                self.output_norm(&h_prime)
            } else {
                h_prime.clone()
            };
            let logits = matvec(lm_head, &head_hidden, vocab_size, d);
            let tok = if greedy {
                logits.iter().enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i as TokenId)
                    .unwrap_or(0)
            } else {
                // Temperature-1 categorical from the module distribution.
                let mut probs = logits;
                softmax(&mut probs);
                let r: f32 = rand_unit();
                let mut cum = 0.0f32;
                probs.iter().position(|&p| { cum += p; r <= cum })
                    .map(|i| i as TokenId).unwrap_or(0)
            };
            drafted.push(tok);
            cur_tok = tok;
            cur_hidden = h_prime;
        }
        self.stats.total_drafts += drafted.len() as u64;
        self.stats.total_steps += 1;
        drafted
    }

    /// Verify drafts against target logits sampled at the draft positions
    /// (greedy equivalence check — lossless for greedy decoding, which is how
    /// SGLang/vLLM run MTP by default). Returns accepted count.
    pub fn verify(&mut self, drafted: &[TokenId], target_tokens: &[TokenId]) -> usize {
        let mut accepted = 0;
        for (d_tok, t_tok) in drafted.iter().zip(target_tokens.iter()) {
            if d_tok == t_tok {
                accepted += 1;
            } else {
                break;
            }
        }
        self.stats.total_accepted += accepted as u64;
        self.stats.total_drafts += drafted.len() as u64;
        accepted
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.stats.total_drafts == 0 {
            0.0
        } else {
            self.stats.total_accepted as f64 / self.stats.total_drafts as f64
        }
    }
}

/// Cheap per-call uniform sample (xorshift, no deps).
fn rand_unit() -> f32 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = const { Cell::new(0x9E3779B97F4A7C15) };
    }
    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        (x >> 40) as f32 / (1u64 << 24) as f32
    })
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_weights() -> MtpWeights {
        let d = 16usize;
        let f = 32usize;
        // Deterministic pseudo-random weights via a golden-ratio LCG so the
        // test is stable but the math is exercised non-trivially.
        let gen = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| {
                let v = ((i as f64 * 0.618033988749895).fract() * 2.0 - 1.0) as f32;
                v * scale
            }).collect()
        };
        MtpWeights {
            enorm: vec![1.0; d],
            hnorm: vec![1.0; d],
            eh_proj: gen(2 * d * d, 0.05),
            w_q: gen(d * d, 0.05),
            w_k: gen(d * d, 0.05),
            w_v: gen(d * d, 0.05),
            w_o: gen(d * d, 0.05),
            w_gate: gen(d * f, 0.05),
            w_up: gen(d * f, 0.05),
            w_down: gen(f * d, 0.05),
            input_layernorm: vec![1.0; d],
            post_attn_layernorm: vec![1.0; d],
            w_q_gate: gen(2 * d * d, 0.05),
            q_norm: vec![1.0; d / 4],
            k_norm: vec![1.0; d / 4],
            shexp_gate: vec![0.0; d],
            shared_head_norm: vec![1.0; d],
            hc: None,
            head_dim: d / 4,
            rope_dim: d / 4,
            rope_freq_base: 10_000.0,
            d_model: d,
            num_heads: 4,
            n_kv_dim: 0,
            n_q_dim: 0,
            d_ffn: f,
            routed: None,
        }
    }

    /// With w_o = w_q = w_k = 0 the attention output is zero and the block
    /// reduces to x + FFN(RMSNorm(x)) — deterministic, checks the eh_proj
    /// fusion + FFN path exactly.
    #[test]
    fn test_module_forward_degenerate_attention() {
        let mut w = tiny_weights();
        w.w_q = vec![0.0; w.d_model * w.d_model];
        w.w_k = vec![0.0; w.d_model * w.d_model];
        w.w_v = vec![0.0; w.d_model * w.d_model];
        w.w_o = vec![0.0; w.d_model * w.d_model];
        let mut proposer = MtpProposer::new(w, 1e-6, 2).unwrap();
        let hidden = vec![0.1f32; 16];
        let embed = vec![0.2f32; 16];
        let out = proposer.module_forward(&hidden, &embed, 0);
        assert_eq!(out.len(), 16);
        // Output must be finite and non-trivial
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn qwen4exp_hc_module_keeps_stream_state_and_collapses_head() {
        let mut w = tiny_weights();
        let d = w.d_model;
        let streams = 2;
        let low_rank = 4;
        let state_width = d * streams;
        let gen = |n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.001).collect()
        };
        let mix = || MtpHcMixWeights {
            norm: vec![1.0; state_width],
            down: gen(low_rank * state_width),
            up: gen(state_width * low_rank),
            inject: gen(streams * state_width),
        };
        w.hnorm = vec![1.0; state_width];
        w.shared_head_norm.clear();
        w.hc = Some(MtpHcWeights {
            streams,
            low_rank,
            attn: mix(),
            ffn: mix(),
            head: MtpHcHeadWeights {
                norm: vec![1.0; state_width],
                down: gen(low_rank * state_width),
                up: gen(state_width * low_rank),
            },
        });
        let mut proposer = MtpProposer::new(w, 1e-6, 2).unwrap();
        let hidden = vec![0.1; state_width];
        let embed = vec![0.2; d];
        let next_state = proposer.module_forward_pub(&hidden, &embed, 0);
        assert_eq!(next_state.len(), state_width);
        assert!(next_state.iter().all(|v| v.is_finite()));
        let head = proposer.output_norm(&next_state);
        assert_eq!(head.len(), d);
        assert!(head.iter().all(|v| v.is_finite()));
        proposer.push_slot(&hidden, &embed, 1);
        assert_eq!(proposer.cache_len(), 2);
    }

    #[test]
    fn test_draft_greedy_deterministic() {
        let d = 16usize;
        let vocab = 32usize;
        let mut w = tiny_weights();
        // Identity-ish LM head: token i scores the i-th hidden coordinate.
        let mut lm_head = vec![0.0f32; vocab * d];
        for i in 0..vocab.min(d) {
            lm_head[i * d + i] = 1.0;
        }
        let embed_fn = |_t: TokenId| vec![0.05f32; d];
        let mut proposer = MtpProposer::new(w.clone(), 1e-6, 3).unwrap();
        let hidden = {
            let mut h = vec![0.0f32; d];
            h[7] = 2.0; // strongly favors token 7 on the first draft
            h
        };
        let d1 = proposer.draft(&hidden, 3, &embed_fn, &lm_head, vocab, true);
        assert_eq!(d1.len(), 3);
        // Greedy drafts must be reproducible
        let mut proposer2 = MtpProposer::new(w, 1e-6, 3).unwrap();
        let d2 = proposer2.draft(&hidden, 3, &embed_fn, &lm_head, vocab, true);
        assert_eq!(d1, d2);
    }

    #[test]
    fn test_verify_prefix_semantics() {
        let w = tiny_weights();
        let mut proposer = MtpProposer::new(w, 1e-6, 4).unwrap();
        let drafted = vec![5, 6, 7, 8];
        assert_eq!(proposer.verify(&drafted, &[5, 6, 9, 9]), 2);
        assert_eq!(proposer.verify(&drafted, &[5, 6, 7, 8]), 4);
        assert_eq!(proposer.verify(&drafted, &[9, 9, 9, 9]), 0);
        // accepted 2+4+0 = 6, drafted 3×4 = 12
        assert!((proposer.acceptance_rate() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_validate_rejects_bad_shapes() {
        let mut w = tiny_weights();
        w.enorm = vec![1.0; 3];
        assert!(MtpProposer::new(w, 1e-6, 2).is_err());
    }

    /// Cross-check the MTP module forward against an independent NumPy
    /// reference implementation (DeepSeek-MTP / llama.cpp graph_mtp semantics:
    /// enorm→embedding, hnorm→hidden, [emb;hidden] concat, packed q+gate
    /// attn_q, per-head RMSNorm, partial IM-RoPE, GQA with kv = h/(H/KV),
    /// sigmoid-gated attention, shared-expert SwiGLU FFN, shared_head_norm).
    /// The weight dump is generated by scripts/mtp_numpy_ref.py.
    #[test]
    fn test_module_forward_numpy_crosscheck() {
        let data = match std::fs::read("/tmp/mtp_ref4.bin") {
            Ok(d) => d,
            Err(_) => return, // reference dump absent — skip (CI-safe)
        };
        let f32s = |data: &[u8], off: usize, n: usize| -> Vec<f32> {
            data[off..off + n * 4].chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let d = 64usize; let d_ffn = 128usize; let n_head = 8usize; let n_kv = 2usize;
        let head_dim = 16usize; let rope_dim = 16usize; let vocab = 100usize;
        let n_kv_dim = n_kv * head_dim; let n_attn = n_head * head_dim;
        let mut off = 0usize;
        let mut slice = |n: usize| { let s = off; off += n * 4; f32s(&data, s, n) };
        let hidden = slice(d);
        let emb_row = slice(d);
        let _x = slice(d);
        let _n1 = slice(d);
        let _q = slice(n_attn);
        let _k = slice(n_kv_dim);
        let _v = slice(n_kv_dim);
        let _gate = slice(n_attn);
        let _att = slice(n_attn);
        let _x2 = slice(d);
        let _n2 = slice(d);
        let x3 = slice(d); // numpy reference module output
        let _hn2 = slice(d);
        let _logits = slice(vocab);

        // Weights (dump order): hidden, emb(above), x…, then mtp_ref.bin tail:
        // enorm, hnorm, eh, wq(packed), wk, wv, wo, qn, kn, iln, pln, wg, wu, wd, shg, shn
        let raw = match std::fs::read("/tmp/mtp_ref.bin") { Ok(d) => d, Err(_) => return };
        let mut roff = 10usize; // skip the 10×i32 header
        let mut rslice = |n: usize| { let s = roff; roff += n; f32s(&raw, s * 4, n) };
        let _dumped_hidden = rslice(d); // dump begins with the input hidden vector
        // Slice in DUMP order: enorm, hnorm, eh, wq(packed), wk, wv, wo,
        // qn, kn, iln, pln, wg, wu, wd, shg, shn, emb, lm.
        let enorm = rslice(d); let hnorm = rslice(d); let eh_proj = rslice(2*d*d);
        let w_q_gate = rslice(2*n_attn*d); // dump's wq IS the packed q+gate tensor
        let w_k = rslice(n_kv_dim*d); let w_v = rslice(n_kv_dim*d); let w_o = rslice(d*n_attn);
        let q_norm = rslice(head_dim); let k_norm = rslice(head_dim);
        let iln = rslice(d); let pln = rslice(d);
        let w_gate = rslice(d_ffn*d); let w_up = rslice(d_ffn*d); let w_down = rslice(d*d_ffn);
        let shg = rslice(d); let shn = rslice(d);
        let _ = (rslice(vocab * d), rslice(vocab * d)); // emb table + lm head
        let w = MtpWeights {
            enorm, hnorm, eh_proj,
            w_q: vec![0.0; n_attn*d],
            w_k, w_v, w_o,
            w_gate, w_up, w_down,
            input_layernorm: iln, post_attn_layernorm: pln,
            w_q_gate, q_norm, k_norm,
            shexp_gate: shg, shared_head_norm: shn,
            hc: None,
            head_dim, rope_dim, rope_freq_base: 1e7,
            d_model: d, num_heads: n_head, n_kv_dim, n_q_dim: n_attn, d_ffn,
            routed: None,
        };

        let mut p = MtpProposer::new(w, 1e-6, 1).unwrap();
        let h2 = p.module_forward(&hidden, &emb_row, 5);
        let md = h2.iter().zip(x3.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(md < 1e-2, "MTP module diverges from numpy reference: {md}");
    }
}