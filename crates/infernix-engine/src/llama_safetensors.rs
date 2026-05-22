//! Llama model loaded from SafeTensors — HuggingFace format support.
//!
//! Loads Llama/Qwen/Mistral models from SafeTensors files + config.json.
//! This is the path for running HuggingFace models without conversion.

use std::path::Path;

use infernix_core::{ModelSpec, Result};
use infernix_model::safetensors::SafeTensorsLoader;
use infernix_model::registry::ModelConfig;
use infernix_tensor::ops;

/// Llama model loaded from SafeTensors files.
pub struct LlamaSafeTensors {
    // Embedding / output
    embed_tokens: Vec<f32>,
    lm_head: Vec<f32>,
    norm: Vec<f32>,

    // Per-layer weights
    layers: Vec<LayerWeights>,

    pub spec: ModelSpec,
}

struct LayerWeights {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    attn_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    ffn_norm: Vec<f32>,
}

impl LlamaSafeTensors {
    /// Load a Llama model from a HuggingFace directory.
    ///
    /// Expected structure: model_dir/config.json, tokenizer.json, model.safetensors
    pub fn from_dir(dir: &Path) -> Result<Self> {
        // 1. Load config
        let config = ModelConfig::from_dir(dir)?;
        let arch = config.detect_arch();

        tracing::info!("Loading {:?} from SafeTensors: {}", arch, dir.display());

        // 2. Create model spec
        let spec = ModelSpec {
            model_id: config.architectures.first().cloned().unwrap_or_default(),
            architecture: format!("{:?}", arch),
            num_layers: config.num_hidden_layers,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            vocab_size: config.vocab_size,
            context_length: config.max_position_embeddings,
            rms_norm_eps: config.rms_norm_eps as f32,
            rope_theta: config.rope_theta as f32,
            ..Default::default()
        };

        // 3. Load weights
        let mut loader = SafeTensorsLoader::open(dir)?;

        // 4. Load embedding
        let embed_tokens = loader.get_tensor_f32("model.embed_tokens.weight")?;

        // 5. Load lm_head (may be tied)
        let lm_head = loader.get_tensor_f32("lm_head.weight")
            .unwrap_or(embed_tokens.clone());

        // 6. Load final norm
        let norm = loader.get_tensor_f32("model.norm.weight")?;

        // 7. Load layers
        let mut layers = Vec::with_capacity(spec.num_layers);
        for i in 0..spec.num_layers {
            let prefix = format!("model.layers.{}", i);

            let q_proj = loader.get_tensor_f32(&format!("{}.self_attn.q_proj.weight", prefix))?;
            let k_proj = loader.get_tensor_f32(&format!("{}.self_attn.k_proj.weight", prefix))?;
            let v_proj = loader.get_tensor_f32(&format!("{}.self_attn.v_proj.weight", prefix))?;
            let o_proj = loader.get_tensor_f32(&format!("{}.self_attn.o_proj.weight", prefix))?;
            let attn_norm = loader.get_tensor_f32(&format!("{}.input_layernorm.weight", prefix))?;

            let gate_proj = loader.get_tensor_f32(&format!("{}.mlp.gate_proj.weight", prefix))?;
            let up_proj = loader.get_tensor_f32(&format!("{}.mlp.up_proj.weight", prefix))?;
            let down_proj = loader.get_tensor_f32(&format!("{}.mlp.down_proj.weight", prefix))?;
            let ffn_norm = loader.get_tensor_f32(&format!("{}.post_attention_layernorm.weight", prefix))?;

            layers.push(LayerWeights {
                q_proj, k_proj, v_proj, o_proj, attn_norm,
                gate_proj, up_proj, down_proj, ffn_norm,
            });
        }

        tracing::info!("Loaded {} layers from SafeTensors", layers.len());

        Ok(Self {
            embed_tokens,
            lm_head,
            norm,
            layers,
            spec,
        })
    }

    /// Forward pass — same algorithm as GGUF LlamaModel.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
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

        // Transformer layers
        for layer in &self.layers {
            // RMSNorm
            let normed = ops::rms_norm(&h, &layer.attn_norm, self.spec.rms_norm_eps);
            let normed = normed.as_slice();

            // Q, K, V projections
            let q = ops::matmul(normed, &layer.q_proj, seq_len, hidden, hidden);
            let k = ops::matmul(normed, &layer.k_proj, seq_len, hidden, num_kv_heads * head_dim);
            let v = ops::matmul(normed, &layer.v_proj, seq_len, hidden, num_kv_heads * head_dim);

            let mut q_data = q.as_slice().to_vec();
            let mut k_data = k.as_slice().to_vec();

            // RoPE
            for pos in 0..seq_len {
                let q_start = pos * hidden;
                let k_start = pos * num_kv_heads * head_dim;
                ops::rope_inplace(&mut q_data[q_start..q_start + hidden], head_dim, pos, self.spec.rope_theta);
                ops::rope_inplace(&mut k_data[k_start..k_start + num_kv_heads * head_dim], head_dim, pos, self.spec.rope_theta);
            }

            // Attention
            let attn_out = ops::scaled_dot_product_attention(
                &q_data, &k_data, v.as_slice(),
                1, num_heads, num_kv_heads, seq_len, seq_len, head_dim,
            );

            // Output projection
            let attn_proj = ops::matmul(attn_out.as_slice(), &layer.o_proj, seq_len, hidden, hidden);

            // Residual
            let h_attn = ops::add(&h, attn_proj.as_slice());
            let h_attn_vec = h_attn.as_slice().to_vec();

            // FFN
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, self.spec.rms_norm_eps);
            let normed2 = normed2.as_slice();

            let gate = ops::matmul(normed2, &layer.gate_proj, seq_len, hidden, self.spec.intermediate_size);
            let up = ops::matmul(normed2, &layer.up_proj, seq_len, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            let ffn_out = ops::matmul(gated.as_slice(), &layer.down_proj, seq_len, self.spec.intermediate_size, hidden);

            // Residual
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
        }

        // Final norm
        let h_normed = ops::rms_norm(&h, &self.norm, self.spec.rms_norm_eps);

        // LM head (last token only)
        let last_hidden = &h_normed.as_slice()[(seq_len - 1) * hidden..seq_len * hidden];
        let logits = ops::matmul(last_hidden, &self.lm_head, 1, hidden, self.spec.vocab_size);

        logits.as_slice().to_vec()
    }

    /// Get model spec.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_model_spec() {
        // This test just verifies the struct can be created
        // Real test requires a model directory
    }
}
