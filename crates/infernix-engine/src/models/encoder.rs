//! Encoder-only model forward passes — BERT, RoBERTa, DeBERTa, ColBERT.
//!
//! All encoder models share the same core architecture:
//! - Token + position embeddings
//! - N transformer encoder layers (self-attention + FFN)
//! - Pooling (CLS token, mean, or max)
//!
//! ColBERT adds: token-level late-interaction embeddings with MaxSim scoring.

use infernix_tensor::nn_ops::{silu, gelu, relu, tanh_activation, layer_norm, embedding, linear, residual_block};
use infernix_tensor::ops::scaled_dot_product_attention;

/// Encoder model configuration.
#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub hidden_dropout: f32,
    pub attention_dropout: f32,
    pub hidden_act: Activation,
    pub pad_token_id: u32,
    pub type_vocab_size: usize,
    pub pooler_type: PoolerType,
}

#[derive(Debug, Clone, Copy)]
pub enum Activation {
    GELU,
    ReLU,
    SiLU,
    Swish,
}

#[derive(Debug, Clone, Copy)]
pub enum PoolerType {
    CLS,       // Use [CLS] token
    Mean,      // Mean pooling over all tokens
    Max,       // Max pooling over all tokens
    LastToken, // Use last non-padding token
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: 30522,
            hidden_size: 768,
            num_layers: 12,
            num_heads: 12,
            intermediate_size: 3072,
            max_position_embeddings: 512,
            layer_norm_eps: 1e-12,
            hidden_dropout: 0.1,
            attention_dropout: 0.1,
            hidden_act: Activation::GELU,
            pad_token_id: 0,
            type_vocab_size: 2,
            pooler_type: PoolerType::CLS,
        }
    }
}

/// Encoder weights loaded from SafeTensors/GGUF.
pub struct EncoderWeights {
    // Embeddings
    pub word_embeddings: Vec<f32>,      // [vocab_size, hidden_size]
    pub position_embeddings: Vec<f32>,  // [max_pos, hidden_size]
    pub token_type_embeddings: Vec<f32>, // [type_vocab, hidden_size]
    pub embed_layer_norm_weight: Vec<f32>,
    pub embed_layer_norm_bias: Vec<f32>,

    // Per-layer weights
    pub layers: Vec<EncoderLayerWeights>,

    // Pooler
    pub pooler_dense_weight: Vec<f32>,
    pub pooler_dense_bias: Vec<f32>,
}

pub struct EncoderLayerWeights {
    pub self_attn_q_weight: Vec<f32>,
    pub self_attn_q_bias: Vec<f32>,
    pub self_attn_k_weight: Vec<f32>,
    pub self_attn_k_bias: Vec<f32>,
    pub self_attn_v_weight: Vec<f32>,
    pub self_attn_v_bias: Vec<f32>,
    pub self_attn_o_weight: Vec<f32>,
    pub self_attn_o_bias: Vec<f32>,
    pub self_attn_layer_norm_weight: Vec<f32>,
    pub self_attn_layer_norm_bias: Vec<f32>,
    pub ffn_intermediate_weight: Vec<f32>,
    pub ffn_intermediate_bias: Vec<f32>,
    pub ffn_output_weight: Vec<f32>,
    pub ffn_output_bias: Vec<f32>,
    pub ffn_layer_norm_weight: Vec<f32>,
    pub ffn_layer_norm_bias: Vec<f32>,
}

/// Encoder forward pass output.
pub struct EncoderOutput {
    /// Last hidden state: [batch, seq_len, hidden_size]
    pub last_hidden_state: Vec<f32>,
    /// Pooled output: [batch, hidden_size] (CLS token or mean pooling)
    pub pooled_output: Vec<f32>,
    /// All hidden states (if requested): [num_layers+1, batch, seq_len, hidden_size]
    pub all_hidden_states: Option<Vec<Vec<f32>>>,
}

/// Run encoder forward pass (BERT, RoBERTa, DeBERTa).
///
/// `token_ids`: [batch, seq_len] — input token IDs
/// `attention_mask`: [batch, seq_len] — 1 for real tokens, 0 for padding
/// `token_type_ids`: [batch, seq_len] — segment IDs (0/1)
pub fn encoder_forward(
    config: &EncoderConfig,
    weights: &EncoderWeights,
    token_ids: &[u32],
    attention_mask: &[f32],
    token_type_ids: &[u32],
    batch: usize,
    seq_len: usize,
) -> EncoderOutput {
    let hidden = config.hidden_size;

    // 1. Embeddings
    let word_embeds = embedding(token_ids, &weights.word_embeddings, config.vocab_size, hidden);
    let pos_ids: Vec<u32> = (0..seq_len as u32).collect();
    let pos_embeds = embedding(&pos_ids, &weights.position_embeddings, config.max_position_embeddings, hidden);
    let type_embeds = embedding(token_type_ids, &weights.token_type_embeddings, config.type_vocab_size, hidden);

    // Sum embeddings
    let mut hidden_state = vec![0.0f32; batch * seq_len * hidden];
    for i in 0..batch * seq_len * hidden {
        hidden_state[i] = word_embeds[i] + pos_embeds[i] + type_embeds[i];
    }

    // Layer norm after embeddings
    hidden_state = layer_norm(
        &hidden_state,
        &weights.embed_layer_norm_weight,
        &weights.embed_layer_norm_bias,
        hidden,
        config.layer_norm_eps,
    );

    // 2. Transformer layers
    for layer in &weights.layers {
        let residual = hidden_state.clone();

        // Self-attention
        let q = linear(&hidden_state, hidden, &layer.self_attn_q_weight, hidden, &layer.self_attn_q_bias);
        let k = linear(&hidden_state, hidden, &layer.self_attn_k_weight, hidden, &layer.self_attn_k_bias);
        let v = linear(&hidden_state, hidden, &layer.self_attn_v_weight, hidden, &layer.self_attn_v_bias);

        // Scaled dot-product attention with GQA. Ref: ops.rs signature —
        // (batch, num_heads, num_kv_heads, seq_q, seq_k, head_dim). Was swapped.
        let attn_out = scaled_dot_product_attention(
            &q, &k, &v, batch, config.num_heads, config.num_heads, seq_len, seq_len, hidden / config.num_heads,
        ).to_vec();

        // Output projection
        let attn_out = linear(&attn_out, hidden, &layer.self_attn_o_weight, hidden, &layer.self_attn_o_bias);

        // Residual + LayerNorm
        let mut x = residual_block(&attn_out, &residual);
        x = layer_norm(&x, &layer.self_attn_layer_norm_weight, &layer.self_attn_layer_norm_bias, hidden, config.layer_norm_eps);

        // FFN
        let residual = x.clone();
        let intermediate = linear(&x, hidden, &layer.ffn_intermediate_weight, config.intermediate_size, &layer.ffn_intermediate_bias);
        let activated = match config.hidden_act {
            Activation::GELU => gelu(&intermediate),
            Activation::ReLU => relu(&intermediate),
            Activation::SiLU | Activation::Swish => silu(&intermediate),
        };
        let ffn_out = linear(&activated, config.intermediate_size, &layer.ffn_output_weight, hidden, &layer.ffn_output_bias);

        // Residual + LayerNorm
        hidden_state = residual_block(&ffn_out, &residual);
        hidden_state = layer_norm(&hidden_state, &layer.ffn_layer_norm_weight, &layer.ffn_layer_norm_bias, hidden, config.layer_norm_eps);
    }

    // 3. Pooling
    let pooled_output = match config.pooler_type {
        PoolerType::CLS => {
            // Extract [CLS] token (first token)
            (0..batch).map(|b| {
                hidden_state[b * seq_len * hidden..(b * seq_len + 1) * hidden].to_vec()
            }).collect::<Vec<Vec<f32>>>().concat()
        }
        PoolerType::Mean => {
            // Mean pool over non-padding tokens
            (0..batch).map(|b| {
                let mut pooled = vec![0.0f32; hidden];
                let mut count = 0.0;
                for s in 0..seq_len {
                    if attention_mask[b * seq_len + s] > 0.5 {
                        for h in 0..hidden {
                            pooled[h] += hidden_state[b * seq_len * hidden + s * hidden + h];
                        }
                        count += 1.0;
                    }
                }
                if count > 0.0 {
                    for h in 0..hidden { pooled[h] /= count; }
                }
                pooled
            }).collect::<Vec<Vec<f32>>>().concat()
        }
        PoolerType::Max => {
            (0..batch).map(|b| {
                let mut pooled = vec![f32::NEG_INFINITY; hidden];
                for s in 0..seq_len {
                    if attention_mask[b * seq_len + s] > 0.5 {
                        for h in 0..hidden {
                            let val = hidden_state[b * seq_len * hidden + s * hidden + h];
                            pooled[h] = pooled[h].max(val);
                        }
                    }
                }
                pooled
            }).collect::<Vec<Vec<f32>>>().concat()
        }
        PoolerType::LastToken => {
            (0..batch).map(|b| {
                let mut last = seq_len - 1;
                for s in (0..seq_len).rev() {
                    if attention_mask[b * seq_len + s] > 0.5 {
                        last = s;
                        break;
                    }
                }
                hidden_state[b * seq_len * hidden + last * hidden..b * seq_len * hidden + (last + 1) * hidden].to_vec()
            }).collect::<Vec<Vec<f32>>>().concat()
        }
    };

    // Apply pooler dense + tanh (BERT-style)
    let pooled_output = linear(&pooled_output, hidden, &weights.pooler_dense_weight, hidden, &weights.pooler_dense_bias);
    let pooled_output = tanh_activation(&pooled_output);

    EncoderOutput {
        last_hidden_state: hidden_state,
        pooled_output,
        all_hidden_states: None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// ColBERT — Late-Interaction Retrieval Model
// ═══════════════════════════════════════════════════════════════════════════════

/// ColBERT configuration.
#[derive(Debug, Clone)]
pub struct ColBERTConfig {
    pub encoder: EncoderConfig,
    /// Embedding dimension for late interaction (usually smaller than hidden_size)
    pub embedding_dim: usize,
    /// Whether to use linear projection before late interaction
    pub use_projection: bool,
    /// Query max length
    pub query_maxlen: usize,
    /// Document max length
    pub doc_maxlen: usize,
    /// Mask padding tokens
    pub mask_punctuation: bool,
}

impl Default for ColBERTConfig {
    fn default() -> Self {
        Self {
            encoder: EncoderConfig::default(),
            embedding_dim: 128,
            use_projection: true,
            query_maxlen: 32,
            doc_maxlen: 256,
            mask_punctuation: true,
        }
    }
}

/// ColBERT weights.
pub struct ColBERTWeights {
    pub encoder: EncoderWeights,
    /// Linear projection: [hidden_size, embedding_dim]
    pub linear_weight: Vec<f32>,
    pub linear_bias: Vec<f32>,
}

/// ColBERT output — token-level embeddings for late interaction.
pub struct ColBERTOutput {
    /// Token embeddings: [batch, seq_len, embedding_dim]
    pub token_embeddings: Vec<f32>,
    /// Mask: [batch, seq_len] — 1 for real tokens, 0 for padding
    pub mask: Vec<f32>,
}

/// ColBERT forward pass — produces token-level embeddings for MaxSim scoring.
///
/// ColBERT encodes queries and documents independently, then uses
/// MaxSim (max cosine similarity) between query and document token embeddings
/// for retrieval scoring.
pub fn colbert_forward(
    config: &ColBERTConfig,
    weights: &ColBERTWeights,
    token_ids: &[u32],
    attention_mask: &[f32],
    batch: usize,
    seq_len: usize,
) -> ColBERTOutput {
    let hidden = config.encoder.hidden_size;
    let embed_dim = config.embedding_dim;

    // 1. Run encoder
    let encoder_out = encoder_forward(
        &config.encoder,
        &weights.encoder,
        token_ids,
        attention_mask,
        &vec![0u32; batch * seq_len],
        batch,
        seq_len,
    );

    // 2. Project to embedding dimension
    let token_embeddings = if config.use_projection {
        linear(&encoder_out.last_hidden_state, hidden, &weights.linear_weight, embed_dim, &weights.linear_bias)
    } else {
        encoder_out.last_hidden_state
    };

    // 3. L2 normalize (for cosine similarity)
    let token_embeddings = l2_normalize(&token_embeddings, embed_dim);

    ColBERTOutput {
        token_embeddings,
        mask: attention_mask.to_vec(),
    }
}

/// MaxSim scoring — compute ColBERT relevance score between query and document.
///
/// `query_embeddings`: [1, query_len, embed_dim]
/// `doc_embeddings`: [1, doc_len, embed_dim]
/// Returns: relevance score (sum of max cosine similarities per query token)
pub fn colbert_maxsim(
    query_embeddings: &[f32],
    query_len: usize,
    doc_embeddings: &[f32],
    doc_len: usize,
    embed_dim: usize,
) -> f32 {
    let mut total_score = 0.0f32;

    for q in 0..query_len {
        let mut max_sim = f32::NEG_INFINITY;

        for d in 0..doc_len {
            // Cosine similarity (already L2 normalized)
            let mut dot = 0.0f32;
            for e in 0..embed_dim {
                dot += query_embeddings[q * embed_dim + e] * doc_embeddings[d * embed_dim + e];
            }
            max_sim = max_sim.max(dot);
        }

        total_score += max_sim;
    }

    total_score
}

/// Batch ColBERT scoring — score multiple documents against one query.
pub fn colbert_score_batch(
    query_embeddings: &[f32],
    query_len: usize,
    doc_embeddings: &[f32],  // concatenated: [num_docs * doc_len * embed_dim]
    doc_len: usize,
    num_docs: usize,
    embed_dim: usize,
) -> Vec<f32> {
    (0..num_docs).map(|doc_idx| {
        let doc_start = doc_idx * doc_len * embed_dim;
        let doc_end = doc_start + doc_len * embed_dim;
        colbert_maxsim(
            query_embeddings, query_len,
            &doc_embeddings[doc_start..doc_end], doc_len,
            embed_dim,
        )
    }).collect()
}

/// L2 normalize along the last dimension.
fn l2_normalize(input: &[f32], dim: usize) -> Vec<f32> {
    let numel = input.len();
    let num_groups = numel / dim;
    let mut output = vec![0.0f32; numel];

    for g in 0..num_groups {
        let offset = g * dim;
        let norm: f32 = input[offset..offset + dim].iter().map(|&x| x * x).sum::<f32>().sqrt();
        let inv_norm = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
        for i in 0..dim {
            output[offset + i] = input[offset + i] * inv_norm;
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l2_normalize() {
        let input = vec![3.0, 4.0, 0.0, 0.0];
        let out = l2_normalize(&input, 2);
        assert!((out[0] - 0.6).abs() < 1e-6);
        assert!((out[1] - 0.8).abs() < 1e-6);
        assert!((out[2] - 0.0).abs() < 1e-6);
        assert!((out[3] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_colbert_maxsim() {
        // Query: 2 tokens, 4-dim embeddings
        let query = vec![
            1.0, 0.0, 0.0, 0.0,  // token 0: points right
            0.0, 1.0, 0.0, 0.0,  // token 1: points up
        ];
        // Doc: 3 tokens
        let doc = vec![
            1.0, 0.0, 0.0, 0.0,  // token 0: matches query token 0
            0.0, 0.0, 1.0, 0.0,  // token 1: orthogonal to both
            0.0, 1.0, 0.0, 0.0,  // token 2: matches query token 1
        ];
        let score = colbert_maxsim(&query, 2, &doc, 3, 4);
        // Query token 0: max sim = 1.0 (with doc token 0)
        // Query token 1: max sim = 1.0 (with doc token 2)
        // Total = 2.0
        assert!((score - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_encoder_config_default() {
        let config = EncoderConfig::default();
        assert_eq!(config.hidden_size, 768);
        assert_eq!(config.num_layers, 12);
        assert_eq!(config.num_heads, 12);
    }
}
