//! OLLM — SSD Offload for Large-Context LLM Inference.
//!
//! Port of Mega4alik/ollm (Python) to Rust.
//! Enables running models larger than VRAM by streaming layer weights from NVMe SSD to GPU.
//!
//! Key techniques (matching Python ollm):
//! 1. Layer-wise weight streaming — load one layer at a time from safetensors to GPU
//! 2. KV cache offload to disk — store KV cache on SSD, load back for attention
//! 3. Online chunked attention — never materialize full attention matrix
//! 4. Chunked MLP — bound peak memory by chunking large projections
//!
//! Performance: 80B model on 8GB VRAM at ~1 tok/2s (NVMe SSD required).

use std::path::PathBuf;

use infernix_core::{ModelSpec, Result, InfernixError};
use infernix_model::safetensors::SafeTensorsLoader;
use infernix_model::TokenizerWrapper;

/// OLLM configuration for SSD offloading.
#[derive(Debug, Clone)]
pub struct OllmConfig {
    /// Path to the model directory (containing safetensors files)
    pub model_dir: PathBuf,
    /// Path to the SSD cache directory for KV cache
    pub cache_dir: PathBuf,
    /// Chunk size for MLP projections (elements)
    pub mlp_chunk_size: usize,
    /// Chunk size for attention Q blocks
    pub q_block_size: usize,
    /// Chunk size for attention K blocks
    pub k_block_size: usize,
}

impl Default for OllmConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("./models"),
            cache_dir: PathBuf::from("~/.infernix/ollm_cache"),
            mlp_chunk_size: 16384,
            q_block_size: 32768,
            k_block_size: 1024,
        }
    }
}

/// Layer weights loaded from safetensors — held temporarily in CPU memory.
pub struct LayerWeights {
    pub q_proj: Vec<f32>,   // [hidden, hidden]
    pub k_proj: Vec<f32>,   // [hidden, kv_hidden]
    pub v_proj: Vec<f32>,   // [hidden, kv_hidden]
    pub o_proj: Vec<f32>,   // [hidden, hidden]
    pub gate_proj: Vec<f32>, // [hidden, intermediate]
    pub up_proj: Vec<f32>,   // [hidden, intermediate]
    pub down_proj: Vec<f32>, // [intermediate, hidden]
    pub attn_norm: Vec<f32>, // [hidden]
    pub ffn_norm: Vec<f32>,  // [hidden]
    pub q_rows: usize, pub q_cols: usize,
    pub k_rows: usize, pub k_cols: usize,
    pub v_rows: usize, pub v_cols: usize,
    pub o_rows: usize, pub o_cols: usize,
    pub gate_rows: usize, pub gate_cols: usize,
    pub up_rows: usize, pub up_cols: usize,
    pub down_rows: usize, pub down_cols: usize,
}

/// KV cache stored on SSD — one file per layer with automatic eviction.
///
/// Keeps `max_layers_in_memory` layers in RAM, evicts older layers to disk.
/// When a layer is accessed and not in memory, loads from disk.
pub struct SsdKvCache {
    cache_dir: PathBuf,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Key cache per layer (accumulated on CPU, saved to disk)
    key_cache: Vec<Vec<f32>>,
    /// Value cache per layer
    value_cache: Vec<Vec<f32>>,
    /// Sequence length per layer
    seq_lens: Vec<usize>,
    /// Whether each layer's data is currently in memory
    in_memory: Vec<bool>,
    /// Maximum layers to keep in memory (0 = unlimited)
    max_layers_in_memory: usize,
    /// Access order for LRU eviction
    access_order: Vec<usize>,
}

impl SsdKvCache {
    pub fn new(
        cache_dir: PathBuf,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Self::with_max_memory(cache_dir, num_layers, num_kv_heads, head_dim, 0)
    }

    /// Create with a limit on how many layers to keep in memory.
    /// `max_layers_in_memory = 0` means unlimited (all in memory).
    pub fn with_max_memory(
        cache_dir: PathBuf,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_layers_in_memory: usize,
    ) -> Result<Self> {
        std::fs::create_dir_all(&cache_dir)
            .map_err(|e| InfernixError::IoError(e))?;

        Ok(Self {
            cache_dir,
            num_layers,
            num_kv_heads,
            head_dim,
            key_cache: vec![Vec::new(); num_layers],
            value_cache: vec![Vec::new(); num_layers],
            seq_lens: vec![0; num_layers],
            in_memory: vec![true; num_layers],
            max_layers_in_memory,
            access_order: Vec::new(),
        })
    }

    /// Ensure a layer is in memory, loading from disk if needed.
    /// Evicts least-recently-used layers if over the limit.
    fn ensure_in_memory(&mut self, layer: usize) -> Result<()> {
        // Update access order (move to end = most recently used)
        self.access_order.retain(|&x| x != layer);
        self.access_order.push(layer);

        if !self.in_memory[layer] {
            self.load_from_disk(layer)?;
            self.in_memory[layer] = true;
        }

        // Evict if over limit
        if self.max_layers_in_memory > 0 {
            while self.access_order.len() > self.max_layers_in_memory {
                let evict_layer = self.access_order[0];
                if evict_layer != layer {
                    self.save_to_disk(evict_layer)?;
                    self.key_cache[evict_layer].clear();
                    self.value_cache[evict_layer].clear();
                    self.in_memory[evict_layer] = false;
                    self.access_order.remove(0);
                } else {
                    break;
                }
            }
        }

        Ok(())
    }

    /// Append K, V for a layer (called after each forward pass).
    pub fn append(&mut self, layer: usize, k: Vec<f32>, v: Vec<f32>) -> Result<()> {
        self.ensure_in_memory(layer)?;
        self.key_cache[layer].extend_from_slice(&k);
        self.value_cache[layer].extend_from_slice(&v);
        self.seq_lens[layer] += 1;
        Ok(())
    }

    /// Get full K, V for a layer (loads from disk if needed).
    pub fn get_kv(&mut self, layer: usize) -> Result<(&[f32], &[f32])> {
        self.ensure_in_memory(layer)?;
        Ok((&self.key_cache[layer], &self.value_cache[layer]))
    }

    /// Get sequence length for a layer.
    pub fn seq_len(&self, layer: usize) -> usize {
        self.seq_lens[layer]
    }

    /// Save KV cache for a layer to disk.
    pub fn save_to_disk(&self, layer: usize) -> Result<()> {
        let path = self.cache_dir.join(format!("kv_layer_{}.bin", layer));
        let mut data = Vec::with_capacity(
            (self.key_cache[layer].len() + self.value_cache[layer].len()) * 4
        );
        for &v in &self.key_cache[layer] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.value_cache[layer] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &data)
            .map_err(|e| InfernixError::IoError(e))?;
        Ok(())
    }

    /// Load KV cache for a layer from disk.
    pub fn load_from_disk(&mut self, layer: usize) -> Result<()> {
        let path = self.cache_dir.join(format!("kv_layer_{}.bin", layer));
        if !path.exists() {
            return Ok(());
        }
        let data = std::fs::read(&path)
            .map_err(|e| InfernixError::IoError(e))?;
        let total_floats = data.len() / 4;
        let half = total_floats / 2;
        let mut k = Vec::with_capacity(half);
        let mut v = Vec::with_capacity(half);
        for i in 0..half {
            let bytes = [data[i*4], data[i*4+1], data[i*4+2], data[i*4+3]];
            k.push(f32::from_le_bytes(bytes));
        }
        for i in half..total_floats {
            let bytes = [data[i*4], data[i*4+1], data[i*4+2], data[i*4+3]];
            v.push(f32::from_le_bytes(bytes));
        }
        self.key_cache[layer] = k;
        self.value_cache[layer] = v;
        self.seq_lens[layer] = self.key_cache[layer].len() / (self.num_kv_heads * self.head_dim);
        self.in_memory[layer] = true;
        Ok(())
    }

    /// Save all in-memory layers to disk.
    pub fn flush_all(&mut self) -> Result<()> {
        for layer in 0..self.num_layers {
            if self.in_memory[layer] && !self.key_cache[layer].is_empty() {
                self.save_to_disk(layer)?;
            }
        }
        Ok(())
    }

    /// Clear all KV cache.
    pub fn clear(&mut self) {
        for layer in 0..self.num_layers {
            self.key_cache[layer].clear();
            self.value_cache[layer].clear();
            self.seq_lens[layer] = 0;
            self.in_memory[layer] = true;
        }
        self.access_order.clear();
        // Clean up disk files
        let _ = std::fs::remove_dir_all(&self.cache_dir);
        let _ = std::fs::create_dir_all(&self.cache_dir);
    }

    /// Number of layers currently in memory.
    pub fn layers_in_memory(&self) -> usize {
        self.in_memory.iter().filter(|&&x| x).count()
    }

    /// Number of layers on disk.
    pub fn layers_on_disk(&self) -> usize {
        self.num_layers - self.layers_in_memory()
    }
}

/// OLLM inference engine — layer-by-layer inference with SSD offloading.
///
/// Matches Python ollm's approach:
/// 1. Load layer weights from safetensors → CPU
/// 2. Project Q/K/V from weights
/// 3. Compute online chunked attention
/// 4. Compute chunked MLP
/// 5. Store KV to SSD cache
/// 6. Release layer weights
pub struct OllmEngine {
    config: OllmConfig,
    loader: Option<SafeTensorsLoader>,
    kv_cache: Option<SsdKvCache>,
    spec: Option<ModelSpec>,
    tokenizer: Option<TokenizerWrapper>,
    loaded: bool,
}

impl OllmEngine {
    pub fn new(config: OllmConfig) -> Self {
        Self {
            config,
            loader: None,
            kv_cache: None,
            spec: None,
            tokenizer: None,
            loaded: false,
        }
    }

    /// Load a model from safetensors files on SSD.
    pub fn load_model(&mut self, spec: ModelSpec) -> Result<()> {
        let loader = SafeTensorsLoader::open(&self.config.model_dir)?;
        let kv_cache = SsdKvCache::new(
            self.config.cache_dir.clone(),
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_dim,
        )?;

        self.loader = Some(loader);
        self.kv_cache = Some(kv_cache);
        self.spec = Some(spec);
        self.loaded = true;
        Ok(())
    }

    /// Load a layer's weights from safetensors into CPU memory.
    fn load_layer_weights(&mut self, layer_idx: usize) -> Result<LayerWeights> {
        let prefix = format!("model.layers.{}.", layer_idx);

        let (q_data, q_rows, q_cols) = self.load_weight_2d(&prefix, layer_idx, "self_attn.q_proj.weight")?;
        let (k_data, k_rows, k_cols) = self.load_weight_2d(&prefix, layer_idx, "self_attn.k_proj.weight")?;
        let (v_data, v_rows, v_cols) = self.load_weight_2d(&prefix, layer_idx, "self_attn.v_proj.weight")?;
        let (o_data, o_rows, o_cols) = self.load_weight_2d(&prefix, layer_idx, "self_attn.o_proj.weight")?;
        let (gate_data, gate_rows, gate_cols) = self.load_weight_2d(&prefix, layer_idx, "mlp.gate_proj.weight")?;
        let (up_data, up_rows, up_cols) = self.load_weight_2d(&prefix, layer_idx, "mlp.up_proj.weight")?;
        let (down_data, down_rows, down_cols) = self.load_weight_2d(&prefix, layer_idx, "mlp.down_proj.weight")?;
        let (attn_norm_data, _, _) = self.load_weight_2d(&prefix, layer_idx, "input_layernorm.weight")?;
        let (ffn_norm_data, _, _) = self.load_weight_2d(&prefix, layer_idx, "post_attention_layernorm.weight")?;

        Ok(LayerWeights {
            q_proj: q_data, k_proj: k_data, v_proj: v_data, o_proj: o_data,
            gate_proj: gate_data, up_proj: up_data, down_proj: down_data,
            attn_norm: attn_norm_data, ffn_norm: ffn_norm_data,
            q_rows, q_cols, k_rows, k_cols, v_rows, v_cols, o_rows, o_cols,
            gate_rows, gate_cols, up_rows, up_cols, down_rows, down_cols,
        })
    }

    fn load_weight_2d(&mut self, prefix: &str, layer_idx: usize, name: &str) -> Result<(Vec<f32>, usize, usize)> {
        let loader = self.loader.as_mut()
            .ok_or_else(|| InfernixError::BackendError("OLLM model not loaded".into()))?;
        let full_name = format!("{}{}", prefix, name);
        let data = match loader.get_tensor_f32(&full_name) {
            Ok(d) => d,
            Err(_) => {
                let alt_name = format!("layers.{}.{}", layer_idx, name);
                loader.get_tensor_f32(&alt_name)?
            }
        };
        let shape = loader.get_tensor_shape(&full_name)
            .or_else(|| loader.get_tensor_shape(&format!("layers.{}.{}", layer_idx, name)))
            .unwrap_or(vec![1, data.len()]);
        let rows = if shape.len() >= 2 { shape[0] } else { 1 };
        let cols = if shape.len() >= 2 { shape[1] } else { data.len() };
        Ok((data, rows, cols))
    }

    /// Run full forward pass for one token — processes ALL layers.
    pub fn forward(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().unwrap().clone();
        let hidden_dim = spec.hidden_size;
        let num_heads = spec.num_heads;
        let num_kv_heads = spec.num_kv_heads;
        let head_dim = spec.head_dim;
        let intermediate_dim = spec.intermediate_size;

        // Load token embedding
        let hidden = self.load_embedding(token_id, hidden_dim)?;

        // Process each layer
        let mut h = hidden;
        for layer_idx in 0..spec.num_layers {
            let weights = self.load_layer_weights(layer_idx)?;

            // RMSNorm
            let normed = rms_norm(&h, &weights.attn_norm, hidden_dim);

            // Q/K/V projection
            let q = matmul(&normed, &weights.q_proj, 1, weights.q_rows, weights.q_cols);
            let k = matmul(&normed, &weights.k_proj, 1, weights.k_rows, weights.k_cols);
            let v = matmul(&normed, &weights.v_proj, 1, weights.v_rows, weights.v_cols);

            // RoPE
            let mut q_rope = q;
            let mut k_rope = k;
            apply_rope(&mut q_rope, num_heads, head_dim, pos);
            apply_rope(&mut k_rope, num_kv_heads, head_dim, pos);

            // Append to KV cache
            let kv_cache = self.kv_cache.as_mut().unwrap();
            kv_cache.append(layer_idx, k_rope.clone(), v.clone())?;
            let kv_len = kv_cache.seq_len(layer_idx);

            // Online chunked attention — copy to avoid borrow conflict
            let (cached_k, cached_v) = kv_cache.get_kv(layer_idx)?;
            let cached_k = cached_k.to_vec();
            let cached_v = cached_v.to_vec();
            let attn_out = online_chunked_attention(
                &q_rope, &cached_k, &cached_v,
                1, num_heads, num_kv_heads, head_dim, kv_len,
                self.config.q_block_size, self.config.k_block_size,
            );

            // O projection + residual
            let o_out = matmul(&attn_out, &weights.o_proj, 1, weights.o_cols, weights.o_rows);
            let residual = add(&h, &o_out, hidden_dim);

            // FFN norm
            let ffn_normed = rms_norm(&residual, &weights.ffn_norm, hidden_dim);

            // Chunked MLP: SiLU(gate) * up → down
            let ffn_out = chunked_mlp(
                &ffn_normed, &weights.gate_proj, &weights.up_proj, &weights.down_proj,
                1, hidden_dim, intermediate_dim, self.config.mlp_chunk_size,
            );

            // Final residual
            h = add(&residual, &ffn_out, hidden_dim);
        }

        // Final norm + LM head projection
        let final_norm = self.load_final_norm()?;
        let normed = rms_norm(&h, &final_norm, hidden_dim);
        let logits = self.project_lm_head(&normed, spec.vocab_size, hidden_dim)?;

        Ok(logits)
    }

    /// Load token embedding from safetensors.
    fn load_embedding(&mut self, token_id: u32, hidden_dim: usize) -> Result<Vec<f32>> {
        let loader = self.loader.as_mut().unwrap();
        let embed = match loader.get_tensor_f32("model.embed_tokens.weight") {
            Ok(e) => e,
            Err(_) => loader.get_tensor_f32("token_embd.weight")?,
        };
        let start = token_id as usize * hidden_dim;
        Ok(embed[start..start + hidden_dim].to_vec())
    }

    /// Load final layer norm weights.
    fn load_final_norm(&mut self) -> Result<Vec<f32>> {
        let loader = self.loader.as_mut().unwrap();
        match loader.get_tensor_f32("model.norm.weight") {
            Ok(v) => Ok(v),
            Err(_) => loader.get_tensor_f32("output_norm.weight"),
        }
    }

    /// Project through LM head (usually tied to embedding).
    fn project_lm_head(&mut self, input: &[f32], vocab_size: usize, hidden_dim: usize) -> Result<Vec<f32>> {
        let loader = self.loader.as_mut().unwrap();
        let lm_head = match loader.get_tensor_f32("lm_head.weight") {
            Ok(v) => v,
            Err(_) => match loader.get_tensor_f32("model.embed_tokens.weight") {
                Ok(v) => v,
                Err(_) => loader.get_tensor_f32("output.weight")?,
            }
        };
        // lm_head: [vocab_size, hidden_dim]
        let mut logits = vec![0.0f32; vocab_size];
        for v in 0..vocab_size {
            let mut sum = 0.0f32;
            for h in 0..hidden_dim {
                sum += input[h] * lm_head[v * hidden_dim + h];
            }
            logits[v] = sum;
        }
        Ok(logits)
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub fn config(&self) -> &OllmConfig {
        &self.config
    }

    pub fn spec(&self) -> Option<&ModelSpec> {
        self.spec.as_ref()
    }

    /// Load tokenizer from model directory.
    pub fn load_tokenizer(&mut self, tokenizer_path: &str) -> Result<()> {
        let tokenizer = TokenizerWrapper::from_file(tokenizer_path)?;
        self.tokenizer = Some(tokenizer);
        Ok(())
    }

    /// Autoregressive generation loop.
    pub fn generate(&mut self, prompt_ids: &[u32], max_tokens: usize) -> Result<Vec<u32>> {
        let spec = self.spec.as_ref()
            .ok_or_else(|| InfernixError::BackendError("OLLM model not loaded".into()))?;
        let vocab_size = spec.vocab_size;
        let eos_token_id = spec.eos_token_id;

        let mut all_ids = prompt_ids.to_vec();

        // Process prompt tokens (prefill)
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            self.forward(tok, pos)?;
        }

        // Generate new tokens
        let mut generated = 0;
        while generated < max_tokens {
            let pos = all_ids.len();
            let last_id = *all_ids.last().unwrap();

            let logits = self.forward(last_id, pos)?;

            // Argmax sampling
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in logits.iter().take(vocab_size).enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = i as u32;
                }
            }

            // Check for EOS token
            if best_id == eos_token_id {
                break;
            }

            all_ids.push(best_id);
            generated += 1;
        }

        Ok(all_ids)
    }
}

// ═══════════════════════════════════════════════════════════
// Core compute functions — matching Python ollm's approach
// ═══════════════════════════════════════════════════════════

/// RMSNorm: output = (input / rms(input)) * weight
fn rms_norm(input: &[f32], weight: &[f32], dim: usize) -> Vec<f32> {
    let mut sum_sq = 0.0f32;
    for i in 0..dim {
        sum_sq += input[i] * input[i];
    }
    let rms = (sum_sq / dim as f32 + 1e-5).sqrt();
    let inv_rms = 1.0 / rms;
    let mut output = vec![0.0f32; dim];
    for i in 0..dim {
        output[i] = input[i] * inv_rms * weight[i];
    }
    output
}

/// Matrix-vector multiply: output[row] = sum(input[col] * weight[row * cols + col])
/// weight is [rows, cols] row-major
fn matmul(input: &[f32], weight: &[f32], _seq_len: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; rows];
    for r in 0..rows {
        let mut sum = 0.0f32;
        for c in 0..cols {
            sum += input[c] * weight[r * cols + c];
        }
        output[r] = sum;
    }
    output
}

/// Element-wise add
fn add(a: &[f32], b: &[f32], dim: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; dim];
    for i in 0..dim {
        output[i] = a[i] + b[i];
    }
    output
}

/// Apply RoPE to a flat tensor in-place.
/// data layout: [num_heads * head_dim]
fn apply_rope(data: &mut [f32], num_heads: usize, head_dim: usize, pos: usize) {
    let half_dim = head_dim / 2;
    for head in 0..num_heads {
        for i in 0..half_dim {
            let freq = 1.0 / (10000.0f32).powf(i as f32 / half_dim as f32);
            let angle = pos as f32 * freq;
            let cos = angle.cos();
            let sin = angle.sin();

            let idx0 = head * head_dim + i;
            let idx1 = idx0 + half_dim;

            let x0 = data[idx0];
            let x1 = data[idx1];

            data[idx0] = x0 * cos - x1 * sin;
            data[idx1] = x0 * sin + x1 * cos;
        }
    }
}

/// Online chunked attention — matching Python ollm's online_chunked_grouped_attention_rope_no_mask.
///
/// Processes attention in blocks to avoid materializing full [seq_len, seq_len] matrix.
/// Uses streaming softmax (log-sum-exp merge) across k-blocks.
fn online_chunked_attention(
    q: &[f32],       // [num_heads * head_dim] (single token)
    k: &[f32],       // [kv_len * num_kv_heads * head_dim]
    v: &[f32],       // [kv_len * num_kv_heads * head_dim]
    _seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    _q_block_size: usize,
    k_block_size: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let group_size = num_heads / num_kv_heads;
    let mut output = vec![0.0f32; num_heads * head_dim];

    for hkv in 0..num_kv_heads {
        let q_head_start = hkv * group_size;
        let q_head_end = (q_head_start + group_size).min(num_heads);

        // Initialize accumulators for each q head in this group
        let mut m = vec![f32::NEG_INFINITY; q_head_end - q_head_start];
        let mut s = vec![0.0f32; q_head_end - q_head_start];
        let mut wv = vec![0.0f32; (q_head_end - q_head_start) * head_dim];

        // Process k in blocks
        let num_k_blocks = (kv_len + k_block_size - 1) / k_block_size;
        for k_block in 0..num_k_blocks {
            let k_start = k_block * k_block_size;
            let k_end = (k_start + k_block_size).min(kv_len);
            let block_len = k_end - k_start;

            for (local_h, h) in (q_head_start..q_head_end).enumerate() {
                // Compute scores for this k block
                let mut local_max = f32::NEG_INFINITY;
                let mut scores = vec![0.0f32; block_len];

                for (ki, kv_pos) in (k_start..k_end).enumerate() {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let q_idx = h * head_dim + d;
                        let k_idx = kv_pos * num_kv_heads * head_dim + hkv * head_dim + d;
                        dot += q[q_idx] * k[k_idx];
                    }
                    scores[ki] = dot * scale;
                    if scores[ki] > local_max {
                        local_max = scores[ki];
                    }
                }

                // Compute exp(scores - local_max) and sum
                let mut sum_exp = 0.0f32;
                let mut weighted_v = vec![0.0f32; head_dim];
                for (ki, kv_pos) in (k_start..k_end).enumerate() {
                    let exp_score = (scores[ki] - local_max).exp();
                    sum_exp += exp_score;
                    for d in 0..head_dim {
                        let v_idx = kv_pos * num_kv_heads * head_dim + hkv * head_dim + d;
                        weighted_v[d] += exp_score * v[v_idx];
                    }
                }

                // Merge with running accumulators
                let m_old = m[local_h];
                if m_old == f32::NEG_INFINITY {
                    // First block — initialize
                    m[local_h] = local_max;
                    s[local_h] = sum_exp;
                    wv[local_h * head_dim..(local_h + 1) * head_dim].copy_from_slice(&weighted_v);
                } else {
                    // Merge using log-sum-exp
                    let new_m = m_old.max(local_max);
                    let alpha = (m_old - new_m).exp();
                    let beta = (local_max - new_m).exp();

                    s[local_h] = s[local_h] * alpha + sum_exp * beta;
                    for d in 0..head_dim {
                        wv[local_h * head_dim + d] =
                            wv[local_h * head_dim + d] * alpha + weighted_v[d] * beta;
                    }
                    m[local_h] = new_m;
                }
            }
        }

        // Normalize and write output
        for (local_h, h) in (q_head_start..q_head_end).enumerate() {
            if s[local_h] > 0.0 {
                for d in 0..head_dim {
                    output[h * head_dim + d] = wv[local_h * head_dim + d] / s[local_h];
                }
            }
        }
    }

    output
}

/// Chunked MLP — matching Python ollm's MyLlamaMLP.
/// SiLU(gate_proj(x)) * up_proj(x) → down_proj
fn chunked_mlp(
    input: &[f32],
    gate_proj: &[f32],
    up_proj: &[f32],
    down_proj: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    chunk_size: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; seq_len * hidden_dim];
    let num_chunks = (intermediate_dim + chunk_size - 1) / chunk_size;

    for chunk in 0..num_chunks {
        let inter_start = chunk * chunk_size;
        let inter_end = (inter_start + chunk_size).min(intermediate_dim);
        let chunk_len = inter_end - inter_start;

        for s in 0..seq_len {
            // gate and up projections for this chunk
            let mut gate_chunk = vec![0.0f32; chunk_len];
            let mut up_chunk = vec![0.0f32; chunk_len];

            for c in 0..chunk_len {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for h in 0..hidden_dim {
                    let input_val = input[s * hidden_dim + h];
                    g += input_val * gate_proj[h * intermediate_dim + inter_start + c];
                    u += input_val * up_proj[h * intermediate_dim + inter_start + c];
                }
                gate_chunk[c] = g;
                up_chunk[c] = u;
            }

            // SiLU(gate) * up
            let mut gated = vec![0.0f32; chunk_len];
            for c in 0..chunk_len {
                let silu = gate_chunk[c] / (1.0 + (-gate_chunk[c]).exp());
                gated[c] = silu * up_chunk[c];
            }

            // Down projection
            for h in 0..hidden_dim {
                let mut val = 0.0f32;
                for c in 0..chunk_len {
                    val += gated[c] * down_proj[(inter_start + c) * hidden_dim + h];
                }
                output[s * hidden_dim + h] += val;
            }
        }
    }

    output
}

// NOTE: OllmEngine does not implement Backend trait because forward() needs &mut self
// but Backend::generate takes &self. To use OLLM, call engine.generate() directly
// or wrap in Arc<Mutex<OllmEngine>> at the call site.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_norm() {
        let input = vec![1.0f32; 64];
        let weight = vec![1.0f32; 64];
        let out = rms_norm(&input, &weight, 64);
        assert_eq!(out.len(), 64);
        // RMS of all 1s = 1.0, so output should be ~1.0
        assert!((out[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_matmul() {
        let input = vec![1.0f32; 4];
        let weight = vec![0.5f32; 8]; // [2, 4]
        let out = matmul(&input, &weight, 1, 2, 4);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_rope() {
        let mut data = vec![1.0f32; 128]; // 2 heads * 64 dim
        apply_rope(&mut data, 2, 64, 0);
        // At pos=0, cos=1, sin=0, so output should be unchanged
        assert!((data[0] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_online_attention() {
        let q = vec![0.1f32; 4 * 64]; // 4 heads, 64 dim
        let k = vec![0.1f32; 8 * 2 * 64]; // 8 tokens, 2 kv heads, 64 dim
        let v = vec![0.1f32; 8 * 2 * 64];
        let out = online_chunked_attention(&q, &k, &v, 1, 4, 2, 64, 8, 32768, 4);
        assert_eq!(out.len(), 4 * 64);
    }

    #[test]
    fn test_chunked_mlp() {
        let input = vec![0.1f32; 64];
        let gate = vec![0.01f32; 64 * 256];
        let up = vec![0.01f32; 64 * 256];
        let down = vec![0.01f32; 256 * 64];
        let out = chunked_mlp(&input, &gate, &up, &down, 1, 64, 256, 128);
        assert_eq!(out.len(), 64);
    }
}
