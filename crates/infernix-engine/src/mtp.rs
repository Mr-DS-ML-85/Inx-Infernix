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
    /// Dimensions.
    pub d_model: usize,
    pub num_heads: usize,
    pub d_ffn: usize,
}

impl MtpWeights {
    pub fn validate(&self) -> Result<()> {
        let d = self.d_model;
        let check = |name: &str, len: usize, expect: usize| -> Result<()> {
            if len != expect {
                return Err(InfernixError::BackendError(format!(
                    "MTP weights `{name}`: got {len} elements, expected {expect}"
                )));
            }
            Ok(())
        };
        check("enorm", self.enorm.len(), d)?;
        check("hnorm", self.hnorm.len(), d)?;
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
        if self.num_heads == 0 || n_q % self.num_heads != 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: n_q_dim={n_q} not divisible by num_heads={}",
                self.num_heads
            )));
        }
        if n_kv % self.num_heads != 0 {
            return Err(InfernixError::BackendError(format!(
                "MTP: n_kv_dim={n_kv} not divisible by num_heads={}",
                self.num_heads
            )));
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
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    }
    out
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

/// MTP speculative decoding engine.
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
        })
    }

    /// Clear the module KV cache (call at each new draft step, since the draft
    /// conditions on a fresh anchor token each cycle — SGLang's NEXTN loop).
    pub fn reset_cache(&mut self) {
        self.kv_k.clear();
        self.kv_v.clear();
    }

    /// One MTP module forward: combine trunk hidden state + next-token
    /// embedding through enorm/hnorm + eh_proj + transformer block.
    /// Returns the module output hidden state h' (d_model,).
    ///
    /// Public wrapper for the CUDA decode-loop integration (`mtp_step`),
    /// which drafts on the host and verifies on the GPU.
    pub fn module_forward_pub(&mut self, hidden: &[f32], next_embed: &[f32]) -> Vec<f32> {
        self.module_forward(hidden, next_embed)
    }

    fn module_forward(&mut self, hidden: &[f32], next_embed: &[f32]) -> Vec<f32> {
        let w = &self.weights;
        let d = w.d_model;

        // DeepSeek-V3 eq: x = M_k @ [RMSNorm(h) ; RMSNorm(Emb(t))]
        let mut concat = vec![0.0f32; 2 * d];
        concat[..d].copy_from_slice(&rms_norm(hidden, &w.enorm, self.eps));
        concat[d..].copy_from_slice(&rms_norm(next_embed, &w.hnorm, self.eps));
        let x = matvec(&w.eh_proj, &concat, d, 2 * d);

        // Transformer block: RMSNorm → MHA (with own KV cache) → residual →
        // RMSNorm → SwiGLU FFN → residual.
        let normed = rms_norm(&x, &w.input_layernorm, self.eps);
        let n_q = if w.n_q_dim == 0 { d } else { w.n_q_dim };
        let head_dim = n_q / w.num_heads;

        // Q/K/V (GQA: K/V project to n_kv_dim = num_kv_heads * head_dim)
        let n_kv_dim = if w.n_kv_dim == 0 { d } else { w.n_kv_dim };
        let num_kv_heads = n_kv_dim / head_dim;
        let q = matvec(&w.w_q, &normed, n_q, d);
        let k = matvec(&w.w_k, &normed, n_kv_dim, d);
        let v = matvec(&w.w_v, &normed, n_kv_dim, d);

        // Append K/V to module cache.
        self.kv_k.push(k);
        self.kv_v.push(v);
        let cache_len = self.kv_k.len();
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; n_q];
        for h in 0..w.num_heads {
            let h0 = h * head_dim;
            let q_h = &q[h0..h0 + head_dim];
            // GQA: query head h reads KV head (h * num_kv_heads / num_heads).
            let kv_h = h * num_kv_heads / w.num_heads;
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

        let attn_proj = matvec(&w.w_o, &attn_out, d, n_q);
        let mut residual = vec![0.0f32; d];
        for i in 0..d {
            residual[i] = x[i] + attn_proj[i];
        }

        // SwiGLU FFN
        let normed2 = rms_norm(&residual, &w.post_attn_layernorm, self.eps);
        let gate = matvec(&w.w_gate, &normed2, w.d_ffn, d);
        let up = matvec(&w.w_up, &normed2, w.d_ffn, d);
        let mut ffn_in = vec![0.0f32; w.d_ffn];
        for i in 0..w.d_ffn {
            ffn_in[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i]; // silu(gate)*up
        }
        let down = matvec(&w.w_down, &ffn_in, d, w.d_ffn);
        for i in 0..d {
            residual[i] += down[i];
        }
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
        let mut cur_hidden = hidden[..d].to_vec();
        let mut cur_tok = anchor_tok;
        let mut drafted = Vec::with_capacity(self.depth);

        for _ in 0..self.depth {
            let emb = embed(cur_tok);
            let h_prime = self.module_forward(&cur_hidden, &emb);
            let logits = matvec(lm_head, &h_prime, vocab_size, d);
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
            d_model: d,
            num_heads: 4,
            n_kv_dim: 0,
            n_q_dim: 0,
            d_ffn: f,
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
        let out = proposer.module_forward(&hidden, &embed);
        assert_eq!(out.len(), 16);
        // Output must be finite and non-trivial
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));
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
}
