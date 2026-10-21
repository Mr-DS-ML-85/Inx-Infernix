//! Llama model forward pass — from-scratch implementation.
//!
//! Loads weights from GGUF, runs the full transformer:
//! RMSNorm → Attention → RMSNorm → FFN (SiLU gated)
//! Supports GQA (grouped query attention), RoPE, and paged KV cache.

use infernix_core::{ModelSpec, Result};
use infernix_model::GgufReader;
use infernix_tensor::ops;
use infernix_tensor::cpu::CpuStorage;

use crate::cpu_moe::{self, CpuQuantFormat, QK_K, Q8_K_BYTES};

/// A weight matrix `[n out rows x k in cols]` (GGUF order): dequantized f32,
/// or kept in its GGUF block format and multiplied against Q8_K activations by
/// the host MoE kernels. Distributed stages keep the quantized form, so a
/// phone holds a Q4_K layer in ~1/7 of the f32 memory.
enum Mat {
    F32(Vec<f32>),
    Q { fmt: CpuQuantFormat, rows: usize, cols: usize, data: Vec<u8> },
}

impl Mat {
    /// `a [m x k] @ Wᵀ` -> `[m x n]`.
    fn mm(&self, a: &[f32], m: usize, k: usize, n: usize) -> CpuStorage {
        match self {
            Mat::F32(w) => ops::matmul_transb(a, w, m, k, n),
            Mat::Q { fmt, rows, cols, data } => {
                debug_assert!(*cols == k && *rows == n);
                let mut out = vec![0f32; m * n];
                let mut xq = vec![0u8; (cols / QK_K) * Q8_K_BYTES];
                for i in 0..m {
                    cpu_moe::quantize_row_q8_k(&a[i * k..(i + 1) * k], &mut xq);
                    cpu_moe::cpu_gemv(*fmt, data, &xq, *cols, *rows, &mut out[i * n..(i + 1) * n]);
                }
                CpuStorage::from_vec(out)
            }
        }
    }

    fn bytes(&self) -> usize {
        match self { Mat::F32(w) => w.len() * 4, Mat::Q { data, .. } => data.len() }
    }
}

/// Load `name` quantized when asked and the format/shape allow it (2D,
/// columns a multiple of 256, a block format the CPU kernels decode), else f32.
fn load_mat(gguf: &GgufReader, name: &str, quant: bool) -> Result<Mat> {
    if quant {
        if let Some(info) = gguf.tensors.get(name) {
            if info.shape.len() == 2 && info.shape[0] % QK_K == 0 {
                if let Some(fmt) = crate::dist::experts::cpu_fmt(info.dtype) {
                    let data = gguf.tensor_bytes(name)?.to_vec();
                    return Ok(Mat::Q { fmt, rows: info.shape[1], cols: info.shape[0], data });
                }
            }
        }
    }
    Ok(Mat::F32(gguf.load_tensor_f32(name)?))
}

/// A single transformer layer's weights.
struct LayerWeights {
    // Attention
    q_proj: Mat,      // (hidden, hidden)
    k_proj: Mat,      // (hidden, num_kv_heads * head_dim)
    v_proj: Mat,
    o_proj: Mat,      // (hidden, hidden)
    attn_norm: Vec<f32>,   // (hidden,)
    // Optional Qwen2-style biases (None for Llama/Mistral).
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,

    // FFN
    gate_proj: Mat,   // (hidden, intermediate)
    up_proj: Mat,
    down_proj: Mat,   // (intermediate, hidden)
    ffn_norm: Vec<f32>,    // (hidden,)
}

/// Per-layer KV cache for incremental generation.
struct KvLayerCache {
    k: Vec<f32>,  // (num_kv_heads * head_dim) accumulated over sequence
    v: Vec<f32>,
}

/// Full Llama model with all weights loaded into memory.
pub struct LlamaModel {
    // Embedding / output
    embed_tokens: Vec<f32>,     // (vocab_size, hidden)
    lm_head: Mat,               // (vocab_size, hidden) — often tied to embed
    norm: Vec<f32>,             // (hidden,)

    layers: Vec<LayerWeights>,

    pub spec: ModelSpec,

    // KV cache for incremental generation
    kv_cache: Vec<KvLayerCache>,
    kv_seq_len: usize,
    /// Global index of `layers[0]`: a distributed stage holds only the layer
    /// range `[layer_lo, layer_lo + layers.len())` of the model.
    pub layer_lo: usize,
}

impl LlamaModel {
    /// Bytes of weights this model (or stage) holds.
    pub fn weight_bytes(&self) -> usize {
        self.embed_tokens.len() * 4 + self.norm.len() * 4 + self.lm_head.bytes()
            + self.layers.iter().map(|l| l.q_proj.bytes() + l.k_proj.bytes() + l.v_proj.bytes()
                + l.o_proj.bytes() + l.gate_proj.bytes() + l.up_proj.bytes() + l.down_proj.bytes()).sum::<usize>()
    }
}

impl LlamaModel {
    /// Load a Llama model from a GGUF file.
    pub fn from_gguf(gguf: &GgufReader) -> Result<Self> {
        Self::from_gguf_range(gguf, 0, usize::MAX, true, true, false)
    }

    /// Number of transformer blocks in a GGUF, without loading anything.
    pub fn gguf_layer_count(gguf: &GgufReader) -> usize {
        let arch = gguf.architecture();
        gguf.get_usize(&format!("{arch}.block_count"))
            .or_else(|| gguf.get_usize(&format!("{arch}.n_layer")))
            .unwrap_or(32)
    }

    /// Load only blocks `[lo, hi)` (clamped to the model), plus the token
    /// embedding when `with_embed` and the final norm + LM head when
    /// `with_head`. A distributed pipeline stage keeps just its own share of
    /// the weights in memory.
    /// `quant` keeps the projections in their GGUF block format (see `Mat`).
    pub fn from_gguf_range(gguf: &GgufReader, lo: usize, hi: usize,
                           with_embed: bool, with_head: bool, quant: bool) -> Result<Self> {
        let arch = gguf.architecture();

        // Read model dimensions from metadata
        let num_layers = gguf.get_usize(&format!("{arch}.block_count"))
            .or_else(|| gguf.get_usize(&format!("{arch}.n_layer")))
            .unwrap_or(32);
        let num_heads = gguf.get_usize(&format!("{arch}.attention.head_count"))
            .unwrap_or(32);
        let num_kv_heads = gguf.get_usize(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_heads);
        let hidden_size = gguf.get_usize(&format!("{arch}.embedding_length"))
            .unwrap_or(4096);
        let intermediate_size = gguf.get_usize(&format!("{arch}.feed_forward_length"))
            .unwrap_or(11008);
        let head_dim = hidden_size / num_heads;
        let vocab_size = gguf.vocab_size();
        let context_length = gguf.context_length();
        let rms_norm_eps = gguf.metadata.get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rope_theta = gguf.metadata.get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.as_f32())
            .unwrap_or(10000.0);

        tracing::info!(
            "Loading Llama: {num_layers} layers, {num_heads} heads, {num_kv_heads} KV heads, \
             {hidden_size} hidden, {intermediate_size} intermediate, {vocab_size} vocab"
        );

        let load_embed = || gguf.load_tensor_f32(&format!("{arch}.token_embd.weight"))
            .or_else(|_| gguf.load_tensor_f32("token_embd.weight"));
        // Load embedding — try with arch prefix first, then without
        let embed_tokens = if with_embed { load_embed()? } else { Vec::new() };

        // Load final norm
        let norm = if with_head {
            gguf.load_tensor_f32(&format!("{arch}.output_norm.weight"))
                .or_else(|_| gguf.load_tensor_f32("output_norm.weight"))?
        } else { Vec::new() };

        // Load lm_head (may be tied to embedding)
        let lm_head = if !with_head { Mat::F32(Vec::new()) } else {
            let head_name = [format!("{arch}.output.weight"), "output.weight".to_string()]
                .into_iter().find(|n| gguf.tensor_exists(n));
            match head_name {
                Some(n) => load_mat(gguf, &n, quant)?,
                None if with_embed => Mat::F32(embed_tokens.clone()),
                None => Mat::F32(load_embed()?),
            }
        };

        // Detect prefix: some models use "arch.blk.N." others use just "blk.N."
        let test_name = format!("{arch}.blk.0.attn_q.weight");
        let use_arch_prefix = gguf.tensor_exists(&test_name);
        let layer_prefix = if use_arch_prefix {
            format!("{arch}.blk")
        } else {
            "blk".to_string()
        };

        tracing::info!("Tensor prefix: {}", if use_arch_prefix { arch } else { "none" });

        // Load layers
        let (lo, hi) = (lo.min(num_layers), hi.min(num_layers));
        let mut layers = Vec::with_capacity(hi.saturating_sub(lo));
        for i in lo..hi {
            let prefix = format!("{layer_prefix}.{i}");

            let q_proj = load_mat(gguf, &format!("{prefix}.attn_q.weight"), quant)?;
            let k_proj = load_mat(gguf, &format!("{prefix}.attn_k.weight"), quant)?;
            let v_proj = load_mat(gguf, &format!("{prefix}.attn_v.weight"), quant)?;
            let o_proj = load_mat(gguf, &format!("{prefix}.attn_output.weight"), quant)?;
            let attn_norm = gguf.load_tensor_f32(&format!("{prefix}.attn_norm.weight"))?;

            let gate_proj = load_mat(gguf, &format!("{prefix}.ffn_gate.weight"), quant)?;
            let up_proj = load_mat(gguf, &format!("{prefix}.ffn_up.weight"), quant)?;
            let down_proj = load_mat(gguf, &format!("{prefix}.ffn_down.weight"), quant)?;
            let ffn_norm = gguf.load_tensor_f32(&format!("{prefix}.ffn_norm.weight"))?;

            let q_bias = gguf.load_tensor_f32(&format!("{prefix}.attn_q.bias")).ok();
            let k_bias = gguf.load_tensor_f32(&format!("{prefix}.attn_k.bias")).ok();
            let v_bias = gguf.load_tensor_f32(&format!("{prefix}.attn_v.bias")).ok();

            layers.push(LayerWeights {
                q_proj, k_proj, v_proj, o_proj, attn_norm,
                q_bias, k_bias, v_bias,
                gate_proj, up_proj, down_proj, ffn_norm,
            });
        }

        let spec = ModelSpec {
            model_id: arch.to_string(),
            architecture: arch.to_string(),
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            intermediate_size,
            vocab_size,
            context_length,
            rms_norm_eps,
            rope_theta,
            eos_token_id: gguf.eos_token_id(),
            ..Default::default()
        };

        // Initialize empty KV cache for each layer
        let kv_cache: Vec<KvLayerCache> = (0..layers.len()).map(|_| KvLayerCache {
            k: Vec::new(),
            v: Vec::new(),
        }).collect();

        Ok(Self { embed_tokens, lm_head, norm, layers, spec, kv_cache, kv_seq_len: 0, layer_lo: lo })
    }

    /// Forward pass: given token IDs, return logits for the last position.
    /// This is the full autoregressive prefill + decode in one call.
    /// Uses checked arithmetic to prevent capacity overflow on large models.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
        let seq_len = token_ids.len();

        // Check for overflow before allocation
        let _hidden_size = seq_len.checked_mul(hidden)
            .expect("Forward pass overflow: seq_len * hidden_size exceeds usize::MAX");
        let _vocab_size = seq_len.checked_mul(self.spec.vocab_size)
            .expect("Forward pass overflow: seq_len * vocab_size exceeds usize::MAX");
        let num_kv_heads = self.spec.num_kv_heads;
        let head_dim = self.spec.head_dim;
        let seq_len = token_ids.len();
        let _head_ratio = num_heads / num_kv_heads;

        // Embedding lookup
        let mut h = vec![0.0f32; seq_len * hidden];
        for (pos, &tok) in token_ids.iter().enumerate() {
            let tok_idx = tok as usize;
            if tok_idx < self.spec.vocab_size {
                let src = &self.embed_tokens[tok_idx * hidden..(tok_idx + 1) * hidden];
                h[pos * hidden..(pos + 1) * hidden].copy_from_slice(src);
            }
        }

        // MITM correctness capture: store each op's LAST-position slice under a
        // label matching the GPU `mitm_check!` labels. The GPU path then compares
        // its buffers against these refs to localize the first divergent kernel.
        let kv_dim = num_kv_heads * head_dim;
        let inter = self.spec.intermediate_size;
        let cap = |label: &str, buf: &[f32], width: usize| {
            if crate::mitm::enabled() {
                crate::mitm::capture(label, &buf[(seq_len - 1) * width..seq_len * width]);
            }
        };

        // Process through transformer layers
        for (_li, layer) in self.layers.iter().enumerate() {
            // RMSNorm before attention
            let normed = ops::rms_norm(&h, &layer.attn_norm, self.spec.rms_norm_eps);
            let normed = normed.as_slice();
            cap(&format!("layer{}.attn_norm", _li), normed, hidden);

            let trace_on = std::env::var("INFERNIX_CPU_TRACE").is_ok();
            if trace_on {
                // Look only at the LAST position's hidden vector.
                let last = &h[(seq_len-1)*hidden..seq_len*hidden];
                eprintln!("  [CPU-TRACE] layer{} in  d62={:.3} d490={:.3}", _li, last[62], last[490]);
            }
            let dbg = trace_on && _li == 2;
            macro_rules! stat { ($lbl:expr, $s:expr) => { if dbg {
                let mn = $s.iter().cloned().fold(f32::INFINITY, f32::min);
                let mx = $s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                eprintln!("  [CPU-TRACE] L0 {} min={:.4} max={:.4} n={}", $lbl, mn, mx, $s.len());
            }}; }
            stat!("embed_in", (&h as &[f32]));
            stat!("attn_norm", normed);

            // Q, K, V projections
            // GGUF weights are stored as [out_features, in_features], need transposed matmul
            // C = A @ B^T where B is [out, in], so we do matmul_transb
            let q = layer.q_proj.mm(normed, seq_len, hidden, hidden);
            let k = layer.k_proj.mm(normed, seq_len, hidden, num_kv_heads * head_dim);
            let v = layer.v_proj.mm(normed, seq_len, hidden, num_kv_heads * head_dim);

            let mut q_data = q.as_slice().to_vec();
            let mut k_data = k.as_slice().to_vec();
            let mut v_data = v.as_slice().to_vec();
            cap(&format!("layer{}.q_proj", _li), &q_data, hidden);
            cap(&format!("layer{}.k_proj", _li), &k_data, kv_dim);
            cap(&format!("layer{}.v_proj", _li), &v_data, kv_dim);

            // Apply Qwen2-style QKV bias (broadcast over sequence positions).
            let no_bias = std::env::var("INFERNIX_NO_BIAS").is_ok();
            if dbg { if let Some(qb) = &layer.q_bias {
                let mx = qb.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mn = qb.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("  [CPU-TRACE] q_bias min={:.4} max={:.4} first={:?}", mn, mx, &qb[..4]);
            }}
            let add_bias = |buf: &mut [f32], bias: &Option<Vec<f32>>, width: usize| {
                if no_bias { return; }
                if let Some(bv) = bias {
                    for row in buf.chunks_mut(width) {
                        for (x, b) in row.iter_mut().zip(bv.iter()) { *x += *b; }
                    }
                }
            };
            stat!("q_proj_prebias", q.as_slice());
            stat!("k_proj_prebias", k.as_slice());
            stat!("v_proj_prebias", v.as_slice());
            add_bias(&mut q_data, &layer.q_bias, hidden);
            add_bias(&mut k_data, &layer.k_bias, num_kv_heads * head_dim);
            add_bias(&mut v_data, &layer.v_bias, num_kv_heads * head_dim);
            stat!("q_postbias", (&q_data as &[f32]));
            stat!("v_postbias", (&v_data as &[f32]));
            cap(&format!("layer{}.q_bias_added", _li), &q_data, hidden);
            // Post-bias K/V refs. The GPU fused-QKV kernel folds the bias into
            // its lane-0 store, so on fused layers its k/v buffers are already
            // post-bias and have no matching pre-bias ref. Without these two
            // captures a wrong k or v lane in that hand-written kernel stays
            // invisible until it shows up mixed into `attn_out`, which is too
            // late to localize.
            cap(&format!("layer{}.k_bias_added", _li), &k_data, num_kv_heads * head_dim);
            cap(&format!("layer{}.v_bias_added", _li), &v_data, num_kv_heads * head_dim);

            // Apply RoPE to each position
            for pos in 0..seq_len {
                let q_start = pos * hidden;
                let k_start = pos * num_kv_heads * head_dim;
                ops::rope_inplace(&mut q_data[q_start..q_start + hidden], head_dim, pos, self.spec.rope_theta);
                ops::rope_inplace(&mut k_data[k_start..k_start + num_kv_heads * head_dim], head_dim, pos, self.spec.rope_theta);
            }
            cap(&format!("layer{}.rope_q", _li), &q_data, hidden);

            // Scaled dot-product attention
            let attn_out = ops::scaled_dot_product_attention(
                &q_data, &k_data, &v_data,
                1, num_heads, num_kv_heads, seq_len, seq_len, head_dim,
            );

            stat!("attn_out", attn_out.as_slice());
            cap(&format!("layer{}.attn_out", _li), attn_out.as_slice(), hidden);

            // Output projection (GGUF weights are [out, in])
            let attn_proj = layer.o_proj.mm(attn_out.as_slice(), seq_len, hidden, hidden);
            stat!("o_proj", attn_proj.as_slice());
            cap(&format!("layer{}.o_proj", _li), attn_proj.as_slice(), hidden);

            // Residual connection
            let h_attn = ops::add(&h, attn_proj.as_slice());
            let h_attn_vec = h_attn.as_slice().to_vec();
            cap(&format!("layer{}.ffn_residual", _li), &h_attn_vec, hidden);

            // RMSNorm before FFN
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, self.spec.rms_norm_eps);
            let normed2 = normed2.as_slice();
            cap(&format!("layer{}.ffn_norm", _li), normed2, hidden);

            // FFN: SiLU gated (GGUF weights are [out, in])
            let gate = layer.gate_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let up = layer.up_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            stat!("gate", gate.as_slice());
            stat!("gated(silu*up)", gated.as_slice());
            cap(&format!("layer{}.gate_proj", _li), gate.as_slice(), inter);
            cap(&format!("layer{}.up_proj", _li), up.as_slice(), inter);
            // GPU writes silu(gate)*up into one buffer; match both possible labels.
            cap(&format!("layer{}.fused_gate_up", _li), gated.as_slice(), inter);
            cap(&format!("layer{}.silu_mul", _li), gated.as_slice(), inter);
            if dbg {
                let g = gated.as_slice();
                let (mi, mv) = g.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()).map(|(i, v)| (i, *v)).unwrap_or((0, 0.0));
                eprintln!("  [CPU-TRACE] down_in argmax_col={} val={:.2}", mi, mv);
            }
            let ffn_out = layer.down_proj.mm(gated.as_slice(), seq_len, self.spec.intermediate_size, hidden);
            stat!("ffn_norm", normed2);
            stat!("ffn_out", ffn_out.as_slice());
            cap(&format!("layer{}.down_proj", _li), ffn_out.as_slice(), hidden);

            // Residual
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
            stat!("layer_out", (&h as &[f32]));
            cap(&format!("layer{}.ffn_out", _li), &h, hidden);
        }

        // Final RMSNorm
        let h_normed = ops::rms_norm(&h, &self.norm, self.spec.rms_norm_eps);
        cap("final_norm", h_normed.as_slice(), hidden);
        if std::env::var("INFERNIX_CPU_TRACE").is_ok() {
            let hn = h_normed.as_slice();
            let last = &hn[(seq_len-1)*hidden..seq_len*hidden];
            let mx = last.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mn = last.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!("  [CPU-TRACE] final_norm(last) min={:.3} max={:.3}", mn, mx);
        }

        // Get logits for the last token only (GGUF lm_head is [vocab, hidden])
        let last_hidden = &h_normed.as_slice()[(seq_len - 1) * hidden..seq_len * hidden];
        let logits = self.lm_head.mm(last_hidden, 1, hidden, self.spec.vocab_size);

        if crate::mitm::enabled() { crate::mitm::capture("logits", logits.as_slice()); }
        logits.as_slice().to_vec()
    }

    /// Incremental forward pass with KV cache.
    /// During prefill: processes all tokens, stores K/V in cache.
    /// During decode: processes only the new token, appends K/V to cache.
    /// Returns logits for the last token only.
    pub fn forward_incremental(&mut self, token_ids: &[u32], is_prefill: bool) -> Vec<f32> {
        let start_pos = if is_prefill { 0 } else { self.kv_seq_len };
        let h = self.embed(token_ids);
        let h = self.run_layers(h, start_pos, token_ids.len());
        self.head_logits(&h, token_ids.len())
    }

    /// Token embedding rows for `token_ids`, `[n x hidden]`.
    pub fn embed(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let mut h = vec![0.0f32; token_ids.len() * hidden];
        for (i, &tok) in token_ids.iter().enumerate() {
            let tok_idx = tok as usize;
            if tok_idx < self.spec.vocab_size && (tok_idx + 1) * hidden <= self.embed_tokens.len() {
                let src = &self.embed_tokens[tok_idx * hidden..(tok_idx + 1) * hidden];
                h[i * hidden..(i + 1) * hidden].copy_from_slice(src);
            }
        }
        h
    }

    /// Run this model's layers (all of them, or a distributed stage's range)
    /// over `seq_len` hidden rows that occupy positions `start_pos..`. The KV
    /// cache is first cut back to `start_pos`, so a caller can re-run from any
    /// earlier position (a new prompt, a prefix reuse, a rejected draft).
    pub fn run_layers(&mut self, mut h: Vec<f32>, start_pos: usize, seq_len: usize) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let head_dim = self.spec.head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let add_bias = |buf: &mut [f32], bias: &Option<Vec<f32>>, width: usize| {
            if let Some(bv) = bias {
                for row in buf.chunks_mut(width) {
                    for (x, b) in row.iter_mut().zip(bv.iter()) { *x += *b; }
                }
            }
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // RMSNorm before attention
            let normed = ops::rms_norm(&h, &layer.attn_norm, self.spec.rms_norm_eps);
            let normed = normed.as_slice();

            // Q, K, V projections (only for new tokens)
            let q = layer.q_proj.mm(normed, seq_len, hidden, hidden);
            let k = layer.k_proj.mm(normed, seq_len, hidden, kv_dim);
            let v = layer.v_proj.mm(normed, seq_len, hidden, kv_dim);

            let mut q_data = q.as_slice().to_vec();
            let mut k_data = k.as_slice().to_vec();
            let mut v_data = v.as_slice().to_vec();
            add_bias(&mut q_data, &layer.q_bias, hidden);
            add_bias(&mut k_data, &layer.k_bias, kv_dim);
            add_bias(&mut v_data, &layer.v_bias, kv_dim);

            // Apply RoPE to each position
            for i in 0..seq_len {
                let pos = start_pos + i;
                let q_start = i * hidden;
                let k_start = i * kv_dim;
                ops::rope_inplace(&mut q_data[q_start..q_start + hidden], head_dim, pos, self.spec.rope_theta);
                ops::rope_inplace(&mut k_data[k_start..k_start + kv_dim], head_dim, pos, self.spec.rope_theta);
            }

            // Store K/V in cache (cut back to start_pos first)
            let cache = &mut self.kv_cache[layer_idx];
            cache.k.truncate(start_pos * kv_dim);
            cache.v.truncate(start_pos * kv_dim);
            cache.k.extend_from_slice(&k_data);
            cache.v.extend_from_slice(&v_data);

            // Attention: Q attends to all cached K/V
            let total_len = start_pos + seq_len;
            // (batch 1, seq_q = the new rows, seq_k = cached + new; the causal
            // mask offsets by seq_k - seq_q). The old incremental forward passed
            // these as (batch = seq_len, seq_q = total, seq_k = seq_len), which
            // indexed past Q for any prompt longer than one token.
            let attn_out = ops::scaled_dot_product_attention(
                &q_data, &cache.k, &cache.v,
                1, num_heads, num_kv_heads, seq_len, total_len, head_dim,
            );

            // Output projection
            let attn_proj = layer.o_proj.mm(attn_out.as_slice(), seq_len, hidden, hidden);

            // Residual connection
            let h_attn = ops::add(&h, attn_proj.as_slice());
            let h_attn_vec = h_attn.as_slice().to_vec();

            // RMSNorm before FFN
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, self.spec.rms_norm_eps);
            let normed2 = normed2.as_slice();

            // FFN: SiLU gated
            let gate = layer.gate_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let up = layer.up_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            let ffn_out = layer.down_proj.mm(gated.as_slice(), seq_len, self.spec.intermediate_size, hidden);

            // Residual
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
        }

        // Update sequence length
        self.kv_seq_len = start_pos + seq_len;
        h
    }

    /// Final RMSNorm + LM head on the last of `seq_len` hidden rows.
    pub fn head_logits(&self, h: &[f32], seq_len: usize) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let h_normed = ops::rms_norm(h, &self.norm, self.spec.rms_norm_eps);
        let last_hidden = &h_normed.as_slice()[(seq_len - 1) * hidden..seq_len * hidden];
        let logits = self.lm_head.mm(last_hidden, 1, hidden, self.spec.vocab_size);
        logits.as_slice().to_vec()
    }

    /// Generate tokens with KV cache — incremental forward pass.
    /// Processes prompt tokens first (prefill), then generates one token at a time
    /// using the cached K/V from previous tokens.
    pub fn generate(&mut self, prompt_ids: &[u32], max_new_tokens: usize) -> Vec<u32> {
        let vocab_size = self.spec.vocab_size;

        // Prefill: process all prompt tokens at once, populate KV cache
        let prefill_logits = self.forward_incremental(prompt_ids, true);

        // Initialize output with prompt IDs
        let mut all_ids = prompt_ids.to_vec();

        // Sample first token from prefill logits
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in prefill_logits.iter().take(vocab_size).enumerate() {
            if val > best_val {
                best_val = val;
                best_id = i as u32;
            }
        }
        all_ids.push(best_id);

        // Generate remaining tokens one at a time using incremental forward
        for _ in 1..max_new_tokens {
            // Decode: process only the new token
            let logits = self.forward_incremental(&[best_id], false);

            let mut best_id_new = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in logits.iter().take(vocab_size).enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id_new = i as u32;
                }
            }

            // Check for EOS token
            if best_id_new == self.spec.eos_token_id {
                break;
            }

            best_id = best_id_new;
            all_ids.push(best_id);
        }

        all_ids
    }
}
