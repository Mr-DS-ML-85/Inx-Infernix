//! MLA (Multi-head Latent Attention) — DeepSeek-V2/V3 (ACL 2025).
//!
//! Compresses KV cache into a low-rank latent vector c_KV.
//! Instead of caching full K and V (2 * d_h * H * N), caches a single
//! compressed vector c_KV (d_c * N), decompressing on-the-fly for attention.
//!
//! Key components:
//! 1. Down-projection:  c_KV = W_DKV @ x         (d_model -> d_c)
//! 2. Up-projection:    K = W_UK @ c_KV, V = W_UV @ c_KV
//! 3. RoPE split:       K = [K_content; RoPE(K_rope)]
//! 4. Matrix absorption (decode): absorb W_UK into W_Q -> MQA-style attention
//! 5. MHA2MLA retrofit: joint SVD on pre-trained K/V weights for existing models

/// MLA configuration — dimensions and hyperparameters.
#[derive(Debug, Clone)]
pub struct MlaConfig {
    /// Model hidden dimension (d_model).
    pub d_model: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Number of KV heads (for GQA; if MLA native, typically 1 after absorption).
    pub num_kv_heads: usize,
    /// Head dimension (d_h = d_model / num_heads).
    pub head_dim: usize,
    /// Compressed KV dimension (d_c). Default 512 for 7B models, 512 for DeepSeek-V2.
    pub d_c: usize,
    /// RoPE dimension (d_rope). Default 64 for DeepSeek-V2.
    pub d_rope: usize,
    /// Content dimension (d_content = head_dim - d_rope).
    /// K_content occupies the non-RoPE part of the key.
    pub d_content: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Whether to use matrix absorption for decode (highly recommended).
    pub use_absorption: bool,
}

impl MlaConfig {
    /// Create config for DeepSeek-V2 style MLA.
    pub fn deepseek_v2(d_model: usize, num_heads: usize, num_kv_heads: usize) -> Self {
        let head_dim = d_model / num_heads;
        let d_rope = 64;
        Self {
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            d_c: 512,
            d_rope,
            d_content: head_dim - d_rope,
            num_layers: 60, // DeepSeek-V2 has 60 layers
            use_absorption: true,
        }
    }

    /// Create config for MHA2MLA retrofit on Llama/Qwen style models.
    /// d_c_ratio controls compression: 0.25 means d_c = d_model/4.
    pub fn mha2mla(
        d_model: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_layers: usize,
        d_c_ratio: f64,
        d_rope: usize,
    ) -> Self {
        let d_c = ((d_model as f64 * d_c_ratio) as usize).max(64);
        Self {
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            d_c,
            d_rope,
            d_content: head_dim - d_rope,
            num_layers,
            use_absorption: true,
        }
    }
}

/// Per-layer MLA projection weights.
///
/// Layout (DeepSeek-V2 native):
///   W_DKV:  (d_c, d_model)     — down-projection, compress KV
///   W_UK:   (d_model, d_c)     — up-project to K
///   W_UV:   (d_model, d_c)     — up-project to V
///   W_QR:   (d_rope, d_model)  — RoPE part of Q
///   W_KR:   (d_rope, d_c)      — RoPE part of K (projected from c_KV)
///
/// For absorbed attention (decode optimization):
///   W_Q_absorbed: (num_heads * head_dim, d_c) = W_Q @ W_UK
///   This turns attention into MQA-style: compute Q' from c_KV directly.
#[derive(Debug, Clone)]
pub struct MlaLayerWeights {
    /// Down-projection: c_KV = W_DKV @ x. Shape: (d_c, d_model), row-major.
    pub w_dkv: Vec<f32>,
    /// Up-projection for K: K_content = W_UK @ c_KV. Shape: (d_model, d_c), row-major.
    pub w_uk: Vec<f32>,
    /// Up-projection for V: V = W_UV @ c_KV. Shape: (d_model, d_c), row-major.
    pub w_uv: Vec<f32>,
    /// RoPE query projection: Q_rope = W_QR @ x. Shape: (num_heads * d_rope, d_model).
    pub w_qr: Vec<f32>,
    /// RoPE key projection: K_rope = W_KR @ c_KV. Shape: (num_kv_heads * d_rope, d_c).
    pub w_kr: Vec<f32>,
    /// Output projection: O = W_O @ attn_out. Shape: (d_model, d_model).
    pub w_o: Vec<f32>,
    /// Absorbed Q weights for decode: Q' = W_Q_absorbed @ c_KV.
    /// Shape: (num_heads * head_dim, d_c). Computed from W_Q @ W_UK.
    /// Only populated when use_absorption=true.
    pub w_q_absorbed: Option<Vec<f32>>,
}

/// MLA-aware KV cache.
///
/// Stores compressed c_KV instead of full K and V.
/// Memory: d_c * num_tokens * num_layers * sizeof(f32)
/// vs standard: 2 * d_h * num_kv_heads * num_tokens * num_layers * sizeof(f32)
///
/// Compression ratio: (2 * d_h * num_kv_heads) / d_c
/// For DeepSeek-V2: (2 * 128 * 128) / 512 = 64x for KV heads, ~12.5x overall
/// For MHA2MLA retrofit: ~4-8x depending on d_c choice.
#[derive(Debug)]
pub struct MlaKvCache {
    /// Compressed KV cache per layer.
    /// Each layer stores: Vec<f32> of shape (num_tokens, d_c), row-major.
    /// tokens are appended sequentially.
    c_kv: Vec<Vec<f32>>,
    /// RoPE key cache per layer (small, d_rope per token per head).
    /// Shape: (num_tokens, num_kv_heads * d_rope), row-major.
    k_rope: Vec<Vec<f32>>,
    /// Number of tokens currently cached per layer.
    num_tokens: Vec<usize>,
    /// Compressed dimension.
    d_c: usize,
    /// RoPE dimension.
    d_rope: usize,
    /// Number of KV heads (for RoPE key cache).
    num_kv_heads: usize,
    /// Number of layers.
    num_layers: usize,
}

impl MlaKvCache {
    pub fn new(d_c: usize, d_rope: usize, num_kv_heads: usize, num_layers: usize) -> Self {
        Self {
            c_kv: vec![Vec::new(); num_layers],
            k_rope: vec![Vec::new(); num_layers],
            num_tokens: vec![0; num_layers],
            d_c,
            d_rope,
            num_kv_heads,
            num_layers,
        }
    }

    /// Append a compressed KV vector for a token at a layer.
    /// c_k: (d_c,) — the compressed KV representation.
    /// k_rope_token: (num_kv_heads * d_rope,) — the RoPE key component.
    pub fn append(&mut self, layer: usize, c_k: &[f32], k_rope_token: &[f32]) {
        debug_assert!(layer < self.num_layers);
        debug_assert_eq!(c_k.len(), self.d_c);
        debug_assert_eq!(k_rope_token.len(), self.num_kv_heads * self.d_rope);

        self.c_kv[layer].extend_from_slice(c_k);
        self.k_rope[layer].extend_from_slice(k_rope_token);
        self.num_tokens[layer] += 1;
    }

    /// Get the full compressed KV cache for a layer.
    /// Returns (c_kv_flat, k_rope_flat, num_tokens).
    /// c_kv_flat shape: (num_tokens, d_c)
    /// k_rope_flat shape: (num_tokens, num_kv_heads * d_rope)
    pub fn get_layer(&self, layer: usize) -> (&[f32], &[f32], usize) {
        debug_assert!(layer < self.num_layers);
        (
            &self.c_kv[layer],
            &self.k_rope[layer],
            self.num_tokens[layer],
        )
    }

    /// Get compressed KV for a single token at a layer.
    pub fn get_token(&self, layer: usize, token_idx: usize) -> (&[f32], &[f32]) {
        debug_assert!(layer < self.num_layers);
        debug_assert!(token_idx < self.num_tokens[layer]);

        let c_start = token_idx * self.d_c;
        let c_end = c_start + self.d_c;
        let r_start = token_idx * self.num_kv_heads * self.d_rope;
        let r_end = r_start + self.num_kv_heads * self.d_rope;

        (&self.c_kv[layer][c_start..c_end], &self.k_rope[layer][r_start..r_end])
    }

    /// Number of tokens cached at a layer.
    pub fn len(&self, layer: usize) -> usize {
        self.num_tokens[layer]
    }

    /// Clear all cached data.
    pub fn clear(&mut self) {
        for layer in 0..self.num_layers {
            self.c_kv[layer].clear();
            self.k_rope[layer].clear();
            self.num_tokens[layer] = 0;
        }
    }

    /// Memory usage in bytes.
    pub fn memory_bytes(&self) -> usize {
        let c_kv_bytes: usize = self.c_kv.iter().map(|v| v.len() * 4).sum();
        let k_rope_bytes: usize = self.k_rope.iter().map(|v| v.len() * 4).sum();
        c_kv_bytes + k_rope_bytes
    }

    /// Compare memory to standard KV cache (2 * d_h * num_kv_heads per token per layer).
    pub fn compression_vs_standard(&self, head_dim: usize) -> f64 {
        let standard_per_token = 2 * head_dim * self.num_kv_heads; // K + V
        let mla_per_token = self.d_c + self.num_kv_heads * self.d_rope; // c_KV + K_rope
        standard_per_token as f64 / mla_per_token as f64
    }
}

/// MLA attention module.
///
/// Implements the full MLA forward pass:
/// - Prefill: full attention with decompressed K, V
/// - Decode (with absorption): MQA-style attention on compressed c_KV
pub struct MlaAttention {
    /// Configuration.
    pub config: MlaConfig,
    /// Per-layer weights.
    pub layers: Vec<MlaLayerWeights>,
}

impl MlaAttention {
    /// Create a new MLA attention module with random-initialized weights (for testing).
    pub fn new(config: MlaConfig) -> Self {
        let layers = (0..config.num_layers)
            .map(|_| MlaLayerWeights::new(&config))
            .collect();
        Self { config, layers }
    }

    /// Create MLA from pre-loaded weights.
    pub fn from_weights(config: MlaConfig, layers: Vec<MlaLayerWeights>) -> Self {
        Self { config, layers }
    }

    // ─── Prefill path (full attention) ───────────────────────────────

    /// Prefill: compute attention for all tokens at once.
    ///
    /// Input: x (num_tokens, d_model)
    /// Output: (num_tokens, d_model)
    ///
    /// Steps:
    /// 1. c_KV = W_DKV @ x^T            — compress to latent
    /// 2. K_content = W_UK @ c_KV        — decompress K
    /// 3. V = W_UV @ c_KV                — decompress V
    /// 4. Q_content = W_Q @ x            — standard Q projection (from model weights)
    /// 5. Q_rope = W_QR @ x              — RoPE part of Q
    /// 6. K_rope = W_KR @ c_KV           — RoPE part of K
    /// 7. Apply RoPE to Q_rope, K_rope
    /// 8. K = [K_content; K_rope]        — concatenate
    /// 9. Q = [Q_content; Q_rope]
    /// 10. Standard multi-head attention
    /// 11. O = W_O @ attn_out
    ///
    /// Returns output + updated KV cache.
    pub fn prefill(
        &self,
        layer_idx: usize,
        x: &[f32],              // (num_tokens, d_model)
        w_q: &[f32],            // (d_model, num_heads * head_dim) — from model
        num_tokens: usize,
        kv_cache: &mut MlaKvCache,
        positions: &[usize],    // position for each token (for RoPE)
    ) -> Vec<f32> {
        let cfg = &self.config;
        let weights = &self.layers[layer_idx];

        debug_assert_eq!(x.len(), num_tokens * cfg.d_model);

        // Step 1: c_KV = x @ W_DKV^T
        // W_DKV is (d_c, d_model), so x @ W_DKV^T = (num_tokens, d_c)
        let c_kv = matmul_abt(x, &weights.w_dkv, num_tokens, cfg.d_model, cfg.d_c);

        // Step 2: K_content = c_KV @ W_UK^T
        // W_UK is (d_model, d_c), so c_KV @ W_UK^T = (num_tokens, d_model)
        // But we only need the content part (excluding RoPE dims)
        let k_full = matmul_abt(&c_kv, &weights.w_uk, num_tokens, cfg.d_c, cfg.d_model);

        // Step 3: V = c_KV @ W_UV^T
        let v_full = matmul_abt(&c_kv, &weights.w_uv, num_tokens, cfg.d_c, cfg.d_model);

        // Step 4: Q from model weights (standard projection)
        // x @ W_Q^T = (num_tokens, num_heads * head_dim)
        let q_full = matmul_abt(x, w_q, num_tokens, cfg.d_model, cfg.num_heads * cfg.head_dim);

        // Step 5: Q_rope = x @ W_QR^T
        let q_rope = matmul_abt(x, &weights.w_qr, num_tokens, cfg.d_model, cfg.num_heads * cfg.d_rope);

        // Step 6: K_rope = c_KV @ W_KR^T
        let k_rope = matmul_abt(&c_kv, &weights.w_kr, num_tokens, cfg.d_c, cfg.num_kv_heads * cfg.d_rope);

        // Cache compressed KV for future decode steps
        for t in 0..num_tokens {
            let c_start = t * cfg.d_c;
            let c_end = c_start + cfg.d_c;
            let r_start = t * cfg.num_kv_heads * cfg.d_rope;
            let r_end = r_start + cfg.num_kv_heads * cfg.d_rope;
            kv_cache.append(layer_idx, &c_kv[c_start..c_end], &k_rope[r_start..r_end]);
        }

        // Steps 7-10: Build full Q, K, apply RoPE, compute attention
        let mut output = vec![0.0f32; num_tokens * cfg.d_model];

        for t in 0..num_tokens {
            let pos = positions[t];

            // Build Q = [Q_content; Q_rope] per head, apply RoPE to Q_rope
            // Build K = [K_content; K_rope] per head, apply RoPE to K_rope
            let mut q_heads = vec![0.0f32; cfg.num_heads * cfg.head_dim];
            let mut k_heads = vec![0.0f32; cfg.num_kv_heads * cfg.head_dim];
            let mut v_heads = vec![0.0f32; cfg.num_kv_heads * cfg.head_dim];

            for h in 0..cfg.num_heads {
                let q_offset = t * cfg.num_heads * cfg.head_dim + h * cfg.head_dim;
                // Q_content (first d_content dims)
                q_heads[h * cfg.head_dim..h * cfg.head_dim + cfg.d_content]
                    .copy_from_slice(&q_full[q_offset..q_offset + cfg.d_content]);
                // Q_rope (last d_rope dims) — apply RoPE
                let q_rope_offset = t * cfg.num_heads * cfg.d_rope + h * cfg.d_rope;
                let mut rope_part = vec![0.0f32; cfg.d_rope];
                rope_part.copy_from_slice(&q_rope[q_rope_offset..q_rope_offset + cfg.d_rope]);
                apply_rope_inplace(&mut rope_part, pos, cfg.d_rope);
                q_heads[h * cfg.head_dim + cfg.d_content..(h + 1) * cfg.head_dim]
                    .copy_from_slice(&rope_part);
            }

            // K: for GQA, map kv_heads to heads
            for kv_h in 0..cfg.num_kv_heads {
                let kv_base = t * cfg.d_model; // k_full is (num_tokens, d_model) — interleaved heads
                // K_content: extract from k_full for this head
                // k_full layout: (num_tokens, num_kv_heads, head_dim) flattened
                // But we computed k_full as (num_tokens, d_model) where d_model = num_kv_heads * head_dim
                // So offset = t * d_model + kv_h * head_dim
                let k_content_offset = kv_base + kv_h * cfg.head_dim;
                k_heads[kv_h * cfg.head_dim..kv_h * cfg.head_dim + cfg.d_content]
                    .copy_from_slice(&k_full[k_content_offset..k_content_offset + cfg.d_content]);

                // K_rope: apply RoPE
                let k_rope_offset = t * cfg.num_kv_heads * cfg.d_rope + kv_h * cfg.d_rope;
                let mut rope_part = vec![0.0f32; cfg.d_rope];
                rope_part.copy_from_slice(&k_rope[k_rope_offset..k_rope_offset + cfg.d_rope]);
                apply_rope_inplace(&mut rope_part, pos, cfg.d_rope);
                k_heads[kv_h * cfg.head_dim + cfg.d_content..(kv_h + 1) * cfg.head_dim]
                    .copy_from_slice(&rope_part);

                // V: extract from v_full
                let v_offset = kv_base + kv_h * cfg.head_dim;
                v_heads[kv_h * cfg.head_dim..(kv_h + 1) * cfg.head_dim]
                    .copy_from_slice(&v_full[v_offset..v_offset + cfg.head_dim]);
            }

            // Compute attention for this token against all cached tokens
            // NEW-016: causal mask. The cache holds every token appended so far
            // (including this prefill's own earlier tokens), and cached slot s IS
            // position s, so query at `pos` may attend to slots 0..=pos only.
            // Without this, prefill token t saw the future tokens of the same
            // prompt — every prefill output was wrong.
            let total_cached = (positions[t] + 1).min(kv_cache.len(layer_idx));
            let mut attn_out = vec![0.0f32; cfg.num_heads * cfg.head_dim];

            for h in 0..cfg.num_heads {
                let kv_h = h * cfg.num_kv_heads / cfg.num_heads; // GQA mapping
                let q_head = &q_heads[h * cfg.head_dim..(h + 1) * cfg.head_dim];

                // Compute attention scores
                let mut scores = vec![0.0f32; total_cached];
                for s in 0..total_cached {
                    let (cached_c, cached_r) = kv_cache.get_token(layer_idx, s);
                    // Decompress K content for this token
                    let k_decomp = matmul_abt(cached_c, &weights.w_uk, 1, cfg.d_c, cfg.d_model);

                    // Build K with RoPE applied at the cached position
                    // cached_r is already k_rope = W_KR @ c_KV, shape (num_kv_heads * d_rope,)
                    let mut k_with_rope = vec![0.0f32; cfg.head_dim];
                    k_with_rope[..cfg.d_content]
                        .copy_from_slice(&k_decomp[kv_h * cfg.head_dim..kv_h * cfg.head_dim + cfg.d_content]);
                    let mut rope_part = vec![0.0f32; cfg.d_rope];
                    rope_part.copy_from_slice(&cached_r[kv_h * cfg.d_rope..(kv_h + 1) * cfg.d_rope]);
                    apply_rope_inplace(&mut rope_part, s, cfg.d_rope);
                    k_with_rope[cfg.d_content..].copy_from_slice(&rope_part);

                    // Dot product
                    scores[s] = dot_product(q_head, &k_with_rope) / (cfg.head_dim as f32).sqrt();
                }

                // Softmax
                softmax_inplace(&mut scores);

                // Weighted sum of V
                for s in 0..total_cached {
                    let (cached_c, _cached_r) = kv_cache.get_token(layer_idx, s);
                    let v_decomp = matmul_abt(cached_c, &weights.w_uv, 1, cfg.d_c, cfg.d_model);

                    for d in 0..cfg.head_dim {
                        attn_out[h * cfg.head_dim + d] += scores[s] * v_decomp[kv_h * cfg.head_dim + d];
                    }
                }
            }

            // Output projection: O = W_O @ attn_out
            // weights.w_o is (d_model, d_model), row-major
            let o_start = t * cfg.d_model;
            for i in 0..cfg.d_model {
                let mut sum = 0.0;
                for j in 0..cfg.d_model {
                    sum += weights.w_o[i * cfg.d_model + j] * attn_out[j];
                }
                output[o_start + i] = sum;
            }
        }

        output
    }

    // ─── Decode path (single token, with absorption) ─────────────────

    /// Decode: process a single new token using absorbed attention.
    ///
    /// With absorption, instead of decompressing K and V for all cached tokens,
    /// we pre-compute Q' = W_Q @ W_UK, then attention becomes:
    ///   score = Q' @ c_KV^T (MQA-style, single "KV head" of dimension d_c)
    /// This avoids decompressing K/V for every cached token.
    ///
    /// Input: x (1, d_model) — the new token's hidden state
    /// Output: (1, d_model) — attention output
    pub fn decode_absorbed(
        &self,
        layer_idx: usize,
        x: &[f32],              // (d_model,) — single token
        w_q: &[f32],            // (d_model, num_heads * head_dim)
        kv_cache: &MlaKvCache,
        position: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let weights = &self.layers[layer_idx];

        debug_assert_eq!(x.len(), cfg.d_model);

        // Step 1: c_KV = W_DKV @ x  -> (d_c,)
        // (computed in `decode()` before `append`; decode_absorbed no longer
        // uses it after NEW-017 — the absorbed score reads x directly)
        let _c_kv = matmul_mv(&weights.w_dkv, x, cfg.d_c, cfg.d_model);

        // Step 2: Q_rope = W_QR @ x -> (num_heads * d_rope,)
        // Note: K_rope is computed by the caller (decode()) and cached there.
        let q_rope = matmul_mv(&weights.w_qr, x, cfg.num_heads * cfg.d_rope, cfg.d_model);

        // Step 4: Build Q_content using absorbed weights
        // Q_content_h = W_Q_absorbed_h @ c_KV for each head
        // This is the key absorption: instead of Q = W_Q @ x, then score = Q @ K^T,
        // we compute Q' = W_Q^T @ W_UK, then score = (Q'^T @ x) @ c_KV
        let total_cached = (position + 1).min(kv_cache.len(layer_idx)); // NEW-016: causal

        let mut output = vec![0.0f32; cfg.d_model];

        for h in 0..cfg.num_heads {
            // Q_content for this head from absorbed weights.
            // NEW-017: Q' must be applied to **x** (the new token's hidden
            // state), not to c_KV. The absorbed identity is
            //   score_s = (W_Q x)_h · (W_UK_h c_s)
            //           = (Q'_h^T x) · c_s,  Q'_h = W_Q_h^T @ W_UK_h  (d_model, d_c)
            // so the per-token quantity is Q'_h^T @ x; feeding c_KV of the new
            // token computed a score with no dependence on the query at all.
            // NEW-018/019: the buffer is per-head, laid out (d_model, d_c), and
            // built from the same (heads_dim, d_model) w_q layout prefill uses.
            let q_abs_offset = h * cfg.d_model * cfg.d_c;
            let q_content = if let Some(ref w_q_abs) = weights.w_q_absorbed {
                // q_content[c] = sum_j x[j] * Q'_h[j, c]
                let mut q = vec![0.0f32; cfg.d_c];
                for c in 0..cfg.d_c {
                    let mut sum = 0.0;
                    for j in 0..cfg.d_model {
                        sum += x[j] * w_q_abs[q_abs_offset + j * cfg.d_c + c];
                    }
                    q[c] = sum;
                }
                q
            } else {
                // Fallback: use standard Q projection (less efficient)
                let q_full = matmul_mv(w_q, x, cfg.num_heads * cfg.head_dim, cfg.d_model);
                q_full[h * cfg.head_dim..(h + 1) * cfg.head_dim].to_vec()
            };

            // Build full Q = [Q_content; Q_rope_h] with RoPE on Q_rope.
            // Non-absorbed fallback: q_content came from w_q, length head_dim.
            let mut q_full_head = vec![0.0f32; cfg.head_dim];
            q_full_head[..cfg.d_content].copy_from_slice(&q_content[..cfg.d_content.min(q_content.len())]);
            let mut q_rope_h = vec![0.0f32; cfg.d_rope];
            q_rope_h.copy_from_slice(&q_rope[h * cfg.d_rope..(h + 1) * cfg.d_rope]);
            apply_rope_inplace(&mut q_rope_h, position, cfg.d_rope);
            q_full_head[cfg.d_content..].copy_from_slice(&q_rope_h);

            // Compute attention scores against all cached c_KV entries
            let mut scores = vec![0.0f32; total_cached];

            if cfg.use_absorption && weights.w_q_absorbed.is_some() {
                // Absorbed path: score = (Q'_h^T x) · c_s / sqrt(d_h)
                // MQA-style: one shared "KV head" of dimension d_c, no K
                // decompression. q_content is length d_c and cached_c is d_c.
                for s in 0..total_cached {
                    let (cached_c, cached_r) = kv_cache.get_token(layer_idx, s);

                    let mut score = dot_product(&q_content, cached_c);

                    // RoPE score
                    let kv_h = h * cfg.num_kv_heads / cfg.num_heads;
                    let mut k_rope_s = vec![0.0f32; cfg.d_rope];
                    k_rope_s.copy_from_slice(&cached_r[kv_h * cfg.d_rope..(kv_h + 1) * cfg.d_rope]);
                    apply_rope_inplace(&mut k_rope_s, s, cfg.d_rope);
                    score += dot_product(&q_rope_h, &k_rope_s);

                    scores[s] = score / (cfg.head_dim as f32).sqrt();
                }
            } else {
                // Standard path: decompress K fully
                let kv_h = h * cfg.num_kv_heads / cfg.num_heads;
                for s in 0..total_cached {
                    let (cached_c, cached_r) = kv_cache.get_token(layer_idx, s);
                    let k_full = matmul_mv(&weights.w_uk, cached_c, cfg.d_model, cfg.d_c);

                    let mut k_with_rope = vec![0.0f32; cfg.head_dim];
                    k_with_rope[..cfg.d_content]
                        .copy_from_slice(&k_full[kv_h * cfg.head_dim..kv_h * cfg.head_dim + cfg.d_content]);
                    let mut k_rope_s = vec![0.0f32; cfg.d_rope];
                    k_rope_s.copy_from_slice(&cached_r[kv_h * cfg.d_rope..(kv_h + 1) * cfg.d_rope]);
                    apply_rope_inplace(&mut k_rope_s, s, cfg.d_rope);
                    k_with_rope[cfg.d_content..].copy_from_slice(&k_rope_s);

                    scores[s] = dot_product(&q_full_head, &k_with_rope) / (cfg.head_dim as f32).sqrt();
                }
            }

            // Softmax
            softmax_inplace(&mut scores);

            // Weighted sum of V (decompress on the fly)
            let mut attn_h = vec![0.0f32; cfg.head_dim];
            let kv_h = h * cfg.num_kv_heads / cfg.num_heads;
            for s in 0..total_cached {
                let (cached_c, _cached_r) = kv_cache.get_token(layer_idx, s);
                let v_decomp = matmul_mv(&weights.w_uv, cached_c, cfg.d_model, cfg.d_c);
                for d in 0..cfg.head_dim {
                    attn_h[d] += scores[s] * v_decomp[kv_h * cfg.head_dim + d];
                }
            }

            // Accumulate output (will apply W_O after)
            for d in 0..cfg.head_dim {
                output[h * cfg.head_dim + d] = attn_h[d];
            }
        }

        // Output projection: output = W_O @ attn_out
        let mut final_out = vec![0.0f32; cfg.d_model];
        for i in 0..cfg.d_model {
            let mut sum = 0.0;
            for j in 0..cfg.d_model {
                sum += weights.w_o[i * cfg.d_model + j] * output[j];
            }
            final_out[i] = sum;
        }

        final_out
    }

    /// Decode wrapper: computes attention and updates the cache.
    pub fn decode(
        &self,
        layer_idx: usize,
        x: &[f32],
        w_q: &[f32],
        kv_cache: &mut MlaKvCache,
        position: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let weights = &self.layers[layer_idx];

        // Compute c_KV and K_rope for caching
        let c_kv = matmul_mv(&weights.w_dkv, x, cfg.d_c, cfg.d_model);
        let k_rope = matmul_mv(&weights.w_kr, &c_kv, cfg.num_kv_heads * cfg.d_rope, cfg.d_c);
        kv_cache.append(layer_idx, &c_kv, &k_rope);

        // Run absorbed attention
        self.decode_absorbed(layer_idx, x, w_q, kv_cache, position)
    }

    /// Pre-compute absorbed Q weights: W_Q_absorbed = W_Q^T @ W_UK for each head.
    ///
    /// This is done once at model load time. After absorption:
    ///   Q_content_h = W_Q_absorbed_h @ c_KV
    /// instead of:
    ///   Q_h = W_Q_h @ x, then score = Q_h @ K_h^T
    ///
    /// The absorption eliminates the need to decompress K for each cached token
    /// during decode (only c_KV is needed).
    ///
    /// w_q: (d_model, num_heads * head_dim) row-major.
    pub fn precompute_absorbed_weights(&mut self, w_q: &[f32]) {
        let cfg = &self.config;
        let heads_dim = cfg.head_dim;

        // W_Q is (d_model, num_heads * head_dim) row-major
        // W_UK is (d_model, d_c) row-major
        // W_Q_absorbed = W_Q^T @ W_UK has shape (num_heads * head_dim, d_c)
        //
        // W_Q^T[i, j] = W_Q[j, i] = w_q[j * heads_dim + i]
        // (W_Q^T @ W_UK)[out, c] = sum_j W_Q^T[out, j] * W_UK[j, c]
        //                         = sum_j w_q[j * heads_dim + out] * w_uk[j * d_c + c]

        // Compute absorbed weights for all layers, then store.
        //
        // NEW-018/019: absorption is PER HEAD and uses the SAME w_q layout as
        // prefill — w_q is (d_model, num_heads * head_dim) row-major, so head h's
        // block is w_q[.., h*head_dim .. (h+1)*head_dim] and
        //   Q'_h = W_Q_h^T @ W_UK_h   (d_model, d_c)
        // with W_UK_h = w_uk[h*head_dim .. (h+1)*head_dim] rows (d_c-wide).
        // The old code applied one whole-layer W_Q to every layer's full W_UK:
        // every layer but one got another layer's absorbed weights, and the
        // shapes only agreed when d_model == head_dim.
        let heads_dim = cfg.head_dim;
        let mut all_absorbed: Vec<Vec<f32>> = Vec::with_capacity(cfg.num_layers);

        for layer_idx in 0..cfg.num_layers {
            let weights = &self.layers[layer_idx];
            let mut w_q_absorbed = vec![0.0f32; cfg.num_heads * heads_dim * cfg.d_c];

            for h in 0..cfg.num_heads {
                let q_col0 = h * heads_dim;
                let uk_row0 = h * heads_dim;
                // (W_Q_h^T @ W_UK_h)[j, c] = sum_d w_q[j, q_col0+d] * w_uk[uk_row0+d, c]
                for j in 0..cfg.d_model {
                    for c in 0..cfg.d_c {
                        let mut sum = 0.0;
                        for d in 0..heads_dim {
                            sum += w_q[j * heads_dim + q_col0 + d]
                                * weights.w_uk[(uk_row0 + d) * cfg.d_c + c];
                        }
                        let out = (h * cfg.d_model + j) * cfg.d_c + c;
                        w_q_absorbed[out] = sum;
                    }
                }
            }
            all_absorbed.push(w_q_absorbed);
        }

        // Store absorbed weights into layers
        for (layer_idx, absorbed) in all_absorbed.into_iter().enumerate() {
            self.layers[layer_idx].w_q_absorbed = Some(absorbed);
        }
    }

    /// Get statistics about the MLA cache and weights.
    pub fn stats(&self, kv_cache: &MlaKvCache) -> MlaStats {
        let cfg = &self.config;
        let total_cached: usize = kv_cache.num_tokens.iter().sum();

        let weights_bytes: usize = cfg.num_layers * (
            cfg.d_c * cfg.d_model * 4          // W_DKV
            + cfg.d_model * cfg.d_c * 4 * 2    // W_UK + W_UV
            + cfg.num_heads * cfg.d_rope * cfg.d_model * 4  // W_QR
            + cfg.d_rope * cfg.d_c * 4          // W_KR
            + cfg.d_model * cfg.d_model * 4     // W_O
        );

        let absorbed_bytes = if cfg.use_absorption {
            cfg.num_layers * cfg.num_heads * cfg.head_dim * cfg.d_c * 4
        } else {
            0
        };

        MlaStats {
            d_c: cfg.d_c,
            d_rope: cfg.d_rope,
            total_cached_tokens: total_cached,
            cache_bytes: kv_cache.memory_bytes(),
            weights_bytes: weights_bytes + absorbed_bytes,
            compression_ratio: kv_cache.compression_vs_standard(cfg.head_dim),
        }
    }
}

/// MLA statistics.
#[derive(Debug, Clone)]
pub struct MlaStats {
    pub d_c: usize,
    pub d_rope: usize,
    pub total_cached_tokens: usize,
    pub cache_bytes: usize,
    pub weights_bytes: usize,
    pub compression_ratio: f64,
}

// ─── MHA2MLA Retrofit ───────────────────────────────────────────────────

/// MHA2MLA retrofit converter.
///
/// Converts existing Llama/Qwen K/V projection weights to MLA format
/// using joint SVD decomposition:
///   [W_K; W_V] ≈ U @ V^T
///   W_DKV = V^T (down-projection)
///   [W_UK; W_UV] = U (up-projection)
///
/// Then applies partial RoPE: split K into content and RoPE components,
/// removing RoPE from low-contribution dimensions.
pub struct Mha2MlaConverter;

impl Mha2MlaConverter {
    /// Convert existing K/V weights to MLA format.
    ///
    /// w_k: (d_model, num_kv_heads * head_dim) — original K projection
    /// w_v: (d_model, num_kv_heads * head_dim) — original V projection
    /// w_o: (num_heads * head_dim, d_model) — original output projection (pass-through)
    ///
    /// Returns MLA layer weights with down/up projections.
    pub fn convert(
        w_k: &[f32],
        w_v: &[f32],
        w_o: &[f32],
        d_model: usize,
        num_kv_heads: usize,
        head_dim: usize,
        _d_c: usize,
        d_rope: usize,
        rank: usize,  // SVD rank (<= d_c)
    ) -> MlaLayerWeights {
        let kv_dim = num_kv_heads * head_dim;
        debug_assert_eq!(w_k.len(), d_model * kv_dim);
        debug_assert_eq!(w_v.len(), d_model * kv_dim);

        // Step 1: Form joint weight matrix [W_K; W_V] of shape (2 * kv_dim, d_model)
        // Actually we want: (d_model, 2 * kv_dim) to match the SVD formulation
        // where x @ [W_K W_V]^T = [K; V]
        //
        // Joint matrix J = [W_K^T; W_V^T] of shape (2 * kv_dim, d_model)
        // J^T = [W_K, W_V] of shape (d_model, 2 * kv_dim)
        //
        // SVD: J = U @ Sigma @ V^T
        // where U: (2*kv_dim, rank), Sigma: (rank,), V^T: (rank, d_model)
        //
        // W_DKV = V^T -> (rank, d_model)  [down-projection]
        // [W_UK; W_UV] = U @ Sigma -> (2*kv_dim, rank)  [up-projection]

        // Build joint matrix (d_model, 2 * kv_dim) in row-major
        let joint_cols = 2 * kv_dim;
        let mut joint = vec![0.0f32; d_model * joint_cols];
        for i in 0..d_model {
            for j in 0..kv_dim {
                joint[i * joint_cols + j] = w_k[i * kv_dim + j];            // W_K part
                joint[i * joint_cols + kv_dim + j] = w_v[i * kv_dim + j];   // W_V part
            }
        }

        // Compute SVD (truncated to rank)
        let (u, sigma, vt) = svd_truncated(&joint, d_model, joint_cols, rank);

        // Extract W_DKV = V^T -> (rank, d_model)
        let w_dkv = vt; // already (rank, d_model)

        // Extract [W_UK; W_UV] = U @ diag(Sigma) -> (2*kv_dim, rank)
        let mut w_uk_uv = vec![0.0f32; joint_cols * rank];
        for i in 0..joint_cols {
            for j in 0..rank {
                w_uk_uv[i * rank + j] = u[i * rank + j] * sigma[j];
            }
        }

        // Split W_UK and W_UV
        let mut w_uk = vec![0.0f32; kv_dim * rank];
        let mut w_uv = vec![0.0f32; kv_dim * rank];
        for i in 0..kv_dim {
            for j in 0..rank {
                w_uk[i * rank + j] = w_uk_uv[i * rank + j];
                w_uv[i * rank + j] = w_uk_uv[(kv_dim + i) * rank + j];
            }
        }

        // Transpose W_UK to (d_model, d_c) layout — actually for MHA2MLA,
        // W_UK should map d_c -> kv_dim. Let's keep it as (kv_dim, rank)
        // and the forward pass handles the mapping.

        // Create RoPE projections (initialized to identity-like for the RoPE dims)
        let _d_content = head_dim - d_rope;
        let w_qr = random_projection(num_kv_heads * d_rope, d_model, 0.01);
        let w_kr = random_projection(num_kv_heads * d_rope, rank, 0.01);

        MlaLayerWeights {
            w_dkv,
            w_uk,
            w_uv,
            w_qr,
            w_kr,
            w_o: w_o.to_vec(),  // Pass-through from original model
            w_q_absorbed: None,
        }
    }

    /// Compute the reconstruction error of the SVD approximation.
    pub fn reconstruction_error(
        w_k: &[f32],
        _w_v: &[f32],
        w_dkv: &[f32],
        w_uk: &[f32],
        _w_uv: &[f32],
        d_model: usize,
        kv_dim: usize,
        rank: usize,
    ) -> f64 {
        // Reconstruct: K_approx = w_uk @ w_dkv (in the right layout)
        // Compare with original W_K
        let mut total_error = 0.0;
        let mut total_norm = 0.0;

        for i in 0..d_model {
            for j in 0..kv_dim {
                let original_k = w_k[i * kv_dim + j];
                // Reconstructed: sum_r w_uk[j * rank + r] * w_dkv[r * d_model + i]
                let mut recon_k = 0.0;
                for r in 0..rank {
                    recon_k += w_uk[j * rank + r] * w_dkv[r * d_model + i];
                }
                let diff = original_k - recon_k;
                total_error += diff * diff;
                total_norm += original_k * original_k;
            }
        }

        (total_error / total_norm.max(1e-10)).sqrt() as f64
    }
}

// ─── Linear algebra helpers ─────────────────────────────────────────────

/// Matrix multiply: C = A @ B^T
/// A: (m, k), B: (n, k) -> C: (m, n)
/// Tiled for L1 cache (32x32 tile = 4KB) with iterator dot product for autovectorization.
fn matmul_abt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut c = vec![0.0f32; m * n];
    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            for l0 in (0..k).step_by(TILE) {
                let l_end = (l0 + TILE).min(k);
                for i in i0..i_end {
                    let a_row = &a[i * k..i * k + k];
                    for j in j0..j_end {
                        let b_row = &b[j * k..j * k + k];
                        let sum: f32 = a_row[l0..l_end].iter()
                            .zip(b_row[l0..l_end].iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        c[i * n + j] += sum;
                    }
                }
            }
        }
    }
    c
}

/// Matrix-vector multiply: y = A @ x (row-major A)
/// A: (m, n) row-major, x: (n,) -> y: (m,)
/// Uses iterator dot product for autovectorization.
fn matmul_mv(a: &[f32], x: &[f32], m: usize, n: usize) -> Vec<f32> {
    debug_assert_eq!(a.len(), m * n);
    debug_assert_eq!(x.len(), n);
    let mut y = vec![0.0f32; m];
    for i in 0..m {
        let row = &a[i * n..(i + 1) * n];
        y[i] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    y
}

/// Dot product of two slices.
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Apply RoPE (Rotary Position Embedding) in-place to a slice.
/// Uses the standard RoPE formula with theta = 10000.
fn apply_rope_inplace(x: &mut [f32], position: usize, d: usize) {
    let theta = 10000.0f32;
    for i in 0..d / 2 {
        let freq = 1.0 / theta.powf(2.0 * i as f32 / d as f32);
        let angle = position as f32 * freq;
        let (sin, cos) = angle.sin_cos();

        let x0 = x[2 * i];
        let x1 = x[2 * i + 1];
        x[2 * i] = x0 * cos - x1 * sin;
        x[2 * i + 1] = x0 * sin + x1 * cos;
    }
}

/// In-place softmax.
fn softmax_inplace(x: &mut [f32]) {
    let max_val = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Truncated SVD using the power iteration method.
/// For a matrix A (m, n), computes A ≈ U @ diag(Sigma) @ V^T
/// with rank `rank`.
///
/// This is a simplified SVD sufficient for MHA2MLA retrofit.
/// For production, use a proper LAPACK binding.
fn svd_truncated(a: &[f32], m: usize, n: usize, rank: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let k = rank.min(m.min(n));

    // Power iteration for top-k singular vectors
    let mut u = vec![0.0f32; n * k];   // (n, k) — right singular vectors
    let mut sigma = vec![0.0f32; k];
    let mut vt = vec![0.0f32; k * m];  // (k, m) — left singular vectors transposed

    // Initialize with random vectors
    let mut rng_state = 42u64;
    for j in 0..k {
        for i in 0..n {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            u[i * k + j] = ((rng_state >> 33) as f32 / (1u64 << 33) as f32) * 2.0 - 1.0;
        }
    }

    // Power iteration: 10 iterations
    for _iter in 0..10 {
        for j in 0..k {
            // u_j = A^T @ (A @ u_j)
            // Step 1: v = A @ u_j -> (m,)
            // Extract column j from u (stride k)
            let u_col: Vec<f32> = (0..n).map(|i| u[i * k + j]).collect();
            let mut v = matmul_mv(a, &u_col, m, n);

            // Orthogonalize against previous vectors
            for prev in 0..j {
                let coeff: f32 = v.iter().zip(vt[prev * m..prev * m + m].iter()).map(|(a, b)| a * b).sum();
                for i in 0..m {
                    v[i] -= coeff * vt[prev * m + i];
                }
            }

            // Normalize
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-10 {
                for val in v.iter_mut() {
                    *val /= norm;
                }
            }

            // Step 2: u_j = A^T @ v -> (n,)
            // A^T @ v: for each row i, sum over l: a[l * n + i] * v[l]
            let mut u_new = vec![0.0f32; n];
            for l in 0..m {
                let vl = v[l];
                let a_row = &a[l * n..(l + 1) * n];
                for i in 0..n {
                    u_new[i] += a_row[i] * vl;
                }
            }

            // Orthogonalize against previous u vectors
            for prev in 0..j {
                let coeff: f32 = (0..n).map(|i| u_new[i] * u[i * k + prev]).sum();
                for i in 0..n {
                    u_new[i] -= coeff * u[i * k + prev];
                }
            }

            // Normalize
            let norm = dot_product(&u_new, &u_new).sqrt();
            if norm > 1e-10 {
                for val in u_new.iter_mut() {
                    *val /= norm;
                }
            }

            // Store
            sigma[j] = norm;
            for i in 0..n {
                u[i * k + j] = u_new[i];
            }
            for i in 0..m {
                vt[j * m + i] = v[i];
            }
        }
    }

    // Final sigma computation: sigma_j = ||A @ u_j||
    for j in 0..k {
        let mut v = vec![0.0f32; m];
        for i in 0..m {
            let mut sum = 0.0;
            for l in 0..n {
                sum += a[i * n + l] * u[l * k + j];
            }
            v[i] = sum;
        }
        sigma[j] = dot_product(&v, &v).sqrt();
        if sigma[j] > 1e-10 {
            for i in 0..m {
                vt[j * m + i] = v[i] / sigma[j];
            }
        }
    }

    (u, sigma, vt)
}

/// Generate a random projection matrix with given scale.
fn random_projection(rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    let mut rng_state = 12345u64;
    (0..rows * cols)
        .map(|_| {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng_state >> 33) as f32 / (1u64 << 33) as f32) * 2.0 - 1.0
        })
        .map(|x| x * scale)
        .collect()
}

impl MlaLayerWeights {
    fn new(config: &MlaConfig) -> Self {
        let scale = (1.0 / config.d_model as f32).sqrt();
        Self {
            w_dkv: random_projection(config.d_c, config.d_model, scale),
            w_uk: random_projection(config.d_model, config.d_c, scale),
            w_uv: random_projection(config.d_model, config.d_c, scale),
            w_qr: random_projection(config.num_heads * config.d_rope, config.d_model, scale),
            w_kr: random_projection(config.num_kv_heads * config.d_rope, config.d_c, scale),
            w_o: random_projection(config.d_model, config.d_model, scale),
            w_q_absorbed: None,
        }
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mla_config_deepseek_v2() {
        // DeepSeek-V2: d_model=5120, num_heads=128, head_dim=128
        // But deepseek_v2() computes head_dim = d_model/num_heads = 40
        // So use parameters that give a valid head_dim > d_rope
        let cfg = MlaConfig::deepseek_v2(5120, 40, 40); // head_dim = 128
        assert_eq!(cfg.d_c, 512);
        assert_eq!(cfg.d_rope, 64);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.d_content, 64); // 128 - 64
    }

    #[test]
    fn test_mla_config_mha2mla() {
        let cfg = MlaConfig::mha2mla(2048, 32, 8, 64, 24, 0.25, 64);
        assert_eq!(cfg.d_c, 512); // 2048 * 0.25
        assert_eq!(cfg.d_rope, 64);
        assert_eq!(cfg.d_content, 0); // 64 - 64 = 0
    }

    #[test]
    fn test_mla_kv_cache() {
        let mut cache = MlaKvCache::new(128, 64, 8, 2);

        // Append tokens
        let c1 = vec![1.0f32; 128];
        let r1 = vec![0.5f32; 8 * 64];
        cache.append(0, &c1, &r1);

        let c2 = vec![2.0f32; 128];
        let r2 = vec![0.3f32; 8 * 64];
        cache.append(0, &c2, &r2);

        assert_eq!(cache.len(0), 2);
        assert_eq!(cache.len(1), 0);

        // Get token
        let (c, r) = cache.get_token(0, 0);
        assert_eq!(c.len(), 128);
        assert_eq!(c[0], 1.0);
        assert_eq!(r.len(), 8 * 64);

        // Memory
        let mem = cache.memory_bytes();
        assert!(mem > 0);

        // Compression ratio
        let ratio = cache.compression_vs_standard(64);
        assert!(ratio > 1.0); // Should compress
    }

    #[test]
    fn test_rope() {
        let mut x = vec![1.0f32, 0.0f32, 0.5f32, 0.5f32];
        apply_rope_inplace(&mut x, 0, 4);
        // At position 0, cos(0)=1, sin(0)=0, so no change
        assert!((x[0] - 1.0).abs() < 1e-6);
        assert!((x[1] - 0.0).abs() < 1e-6);

        let mut x2 = vec![1.0f32, 0.0f32, 0.5f32, 0.5f32];
        apply_rope_inplace(&mut x2, 1, 4);
        // At position 1, should be rotated
        assert!((x2[0] - 1.0).abs() > 0.001); // cos(freq) != 1
    }

    #[test]
    fn test_softmax() {
        let mut x = vec![1.0, 2.0, 3.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(x[2] > x[1]); // 3 > 2
        assert!(x[1] > x[0]); // 2 > 1
    }

    #[test]
    fn test_matmul_abt() {
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]]
        // A @ B^T = [[1*5+2*6, 1*7+2*8],[3*5+4*6, 3*7+4*8]]
        //         = [[17, 23], [39, 53]]
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];
        let c = matmul_abt(&a, &b, 2, 2, 2);
        assert!((c[0] - 17.0).abs() < 1e-6);
        assert!((c[1] - 23.0).abs() < 1e-6);
        assert!((c[2] - 39.0).abs() < 1e-6);
        assert!((c[3] - 53.0).abs() < 1e-6);
    }

    #[test]
    fn test_mla_attention_prefill() {
        let cfg = MlaConfig {
            d_model: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            d_c: 32,
            d_rope: 8,
            d_content: 8, // head_dim - d_rope
            num_layers: 2,
            use_absorption: true,
        };

        let attn = MlaAttention::new(cfg.clone());
        let mut kv_cache = MlaKvCache::new(cfg.d_c, cfg.d_rope, cfg.num_kv_heads, cfg.num_layers);

        // Simulate 2 tokens
        let x = vec![0.1f32; 2 * cfg.d_model];
        let w_q = random_projection(cfg.d_model, cfg.num_heads * cfg.head_dim, 0.1);
        let positions = vec![0, 1];

        let output = attn.prefill(0, &x, &w_q, 2, &mut kv_cache, &positions);
        assert_eq!(output.len(), 2 * cfg.d_model);
        assert!(kv_cache.len(0) == 2);
    }

    #[test]
    fn test_mla_attention_decode() {
        let cfg = MlaConfig {
            d_model: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            d_c: 32,
            d_rope: 8,
            d_content: 8,
            num_layers: 2,
            use_absorption: true,
        };

        let attn = MlaAttention::new(cfg.clone());
        let mut kv_cache = MlaKvCache::new(cfg.d_c, cfg.d_rope, cfg.num_kv_heads, cfg.num_layers);
        let w_q = random_projection(cfg.d_model, cfg.num_heads * cfg.head_dim, 0.1);

        // Prefill 3 tokens
        let x_prefill = vec![0.1f32; 3 * cfg.d_model];
        let positions = vec![0, 1, 2];
        let _ = attn.prefill(0, &x_prefill, &w_q, 3, &mut kv_cache, &positions);

        // Decode 1 token
        let x_decode = vec![0.2f32; cfg.d_model];
        let output = attn.decode(0, &x_decode, &w_q, &mut kv_cache, 3);
        assert_eq!(output.len(), cfg.d_model);
        assert_eq!(kv_cache.len(0), 4); // 3 + 1
    }

    #[test]
    fn test_svd_basic() {
        // Simple 3x2 matrix
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (u, sigma, vt) = svd_truncated(&a, 3, 2, 2);

        // Check dimensions
        assert_eq!(u.len(), 2 * 2); // (n, k) = (2, 2)
        assert_eq!(sigma.len(), 2);
        assert_eq!(vt.len(), 2 * 3); // (k, m) = (2, 3)

        // Singular values should be positive and sorted
        assert!(sigma[0] >= sigma[1]);
        assert!(sigma[0] > 0.0);
    }

    #[test]
    fn test_mha2mla_converter() {
        let d_model = 32;
        let num_kv_heads = 2;
        let head_dim = 8;
        let kv_dim = num_kv_heads * head_dim; // 16
        let d_c = 8;
        let d_rope = 4;
        let rank = 8;

        // Random K/V/O weights
        let w_k = random_projection(d_model, kv_dim, 0.1);
        let w_v = random_projection(d_model, kv_dim, 0.1);
        let w_o = random_projection(d_model, d_model, 0.1);

        let mla_weights = Mha2MlaConverter::convert(
            &w_k, &w_v, &w_o,
            d_model, num_kv_heads, head_dim,
            d_c, d_rope, rank,
        );

        // Check shapes
        assert_eq!(mla_weights.w_dkv.len(), rank * d_model);
        assert_eq!(mla_weights.w_uk.len(), kv_dim * rank);
        assert_eq!(mla_weights.w_uv.len(), kv_dim * rank);
    }

    #[test]
    fn test_mla_stats() {
        let cfg = MlaConfig {
            d_model: 64,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            d_c: 32,
            d_rope: 8,
            d_content: 8,
            num_layers: 2,
            use_absorption: true,
        };

        let attn = MlaAttention::new(cfg.clone());
        let kv_cache = MlaKvCache::new(cfg.d_c, cfg.d_rope, cfg.num_kv_heads, cfg.num_layers);

        let stats = attn.stats(&kv_cache);
        assert_eq!(stats.d_c, 32);
        assert_eq!(stats.d_rope, 8);
        assert!(stats.compression_ratio > 1.0);
    }
}
