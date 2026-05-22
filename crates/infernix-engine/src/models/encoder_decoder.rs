//! Encoder-decoder model forward passes — T5, BART, Marian, MBart.
//!
//! Architecture:
//! - Encoder: bidirectional self-attention (same as BERT)
//! - Decoder: causal self-attention + cross-attention to encoder output
//! - T5 uses relative position bias instead of absolute position embeddings
//! - BART uses absolute position embeddings + causal decoder mask

use infernix_tensor::nn_ops::{rms_norm, silu, embedding, linear, residual_block, gelu, cross_attention};
use infernix_tensor::ops::{argmax, scaled_dot_product_attention};

// Helper to convert CpuStorage to Vec<f32>
fn sdpa_to_vec(q: &[f32], k: &[f32], v: &[f32], batch: usize, seq_q: usize, seq_k: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize) -> Vec<f32> {
    scaled_dot_product_attention(q, k, v, batch, num_heads, num_kv_heads, seq_q, seq_k, head_dim).to_vec()
}

/// Encoder-decoder config.
#[derive(Debug, Clone)]
pub struct EncoderDecoderConfig {
    // Encoder
    pub enc_vocab_size: usize,
    pub enc_hidden_size: usize,
    pub enc_num_layers: usize,
    pub enc_num_heads: usize,
    pub enc_intermediate_size: usize,
    pub enc_max_positions: usize,

    // Decoder
    pub dec_vocab_size: usize,
    pub dec_hidden_size: usize,
    pub dec_num_layers: usize,
    pub dec_num_heads: usize,
    pub dec_intermediate_size: usize,
    pub dec_max_positions: usize,

    // Shared
    pub d_model: usize,
    pub num_heads: usize,
    pub layer_norm_eps: f32,
    pub is_t5: bool,  // T5 uses relative position bias, BART uses absolute
    pub relative_attention_num_buckets: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl Default for EncoderDecoderConfig {
    fn default() -> Self {
        Self {
            enc_vocab_size: 32128,
            enc_hidden_size: 512,
            enc_num_layers: 6,
            enc_num_heads: 8,
            enc_intermediate_size: 2048,
            enc_max_positions: 512,
            dec_vocab_size: 32128,
            dec_hidden_size: 512,
            dec_num_layers: 6,
            dec_num_heads: 8,
            dec_intermediate_size: 2048,
            dec_max_positions: 512,
            d_model: 512,
            num_heads: 8,
            layer_norm_eps: 1e-6,
            is_t5: true,
            relative_attention_num_buckets: 32,
            decoder_start_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }
}

/// Encoder-decoder layer weights.
pub struct EncDecLayerWeights {
    // Self-attention
    pub self_attn_q_weight: Vec<f32>,
    pub self_attn_k_weight: Vec<f32>,
    pub self_attn_v_weight: Vec<f32>,
    pub self_attn_o_weight: Vec<f32>,
    pub self_attn_layer_norm_weight: Vec<f32>,

    // Cross-attention (decoder only)
    pub cross_attn_q_weight: Option<Vec<f32>>,
    pub cross_attn_k_weight: Option<Vec<f32>>,
    pub cross_attn_v_weight: Option<Vec<f32>>,
    pub cross_attn_o_weight: Option<Vec<f32>>,
    pub cross_attn_layer_norm_weight: Option<Vec<f32>>,

    // FFN
    pub ffn_gate_weight: Option<Vec<f32>>,  // T5 uses gated FFN
    pub ffn_up_weight: Vec<f32>,
    pub ffn_down_weight: Vec<f32>,
    pub ffn_layer_norm_weight: Vec<f32>,
}

/// Encoder-decoder weights.
pub struct EncoderDecoderWeights {
    // Shared embeddings
    pub shared_embeddings: Vec<f32>,  // [vocab_size, d_model]

    // Encoder
    pub enc_layers: Vec<EncDecLayerWeights>,
    pub enc_final_layer_norm_weight: Vec<f32>,

    // Decoder
    pub dec_layers: Vec<EncDecLayerWeights>,
    pub dec_final_layer_norm_weight: Vec<f32>,

    // Relative position bias (T5)
    pub relative_attention_bias: Option<Vec<f32>>,  // [num_buckets, num_heads]
}

/// Encoder-decoder output.
pub struct EncoderDecoderOutput {
    /// Decoder hidden states: [batch, dec_len, d_model]
    pub last_hidden_state: Vec<f32>,
    /// Encoder hidden states: [batch, enc_len, d_model]
    pub encoder_last_hidden_state: Vec<f32>,
    /// Logits: [batch, dec_len, vocab_size]
    pub logits: Vec<f32>,
}

/// Run encoder forward pass.
pub fn encdec_encoder_forward(
    config: &EncoderDecoderConfig,
    weights: &EncoderDecoderWeights,
    input_ids: &[u32],
    _attention_mask: &[f32],
    batch: usize,
    seq_len: usize,
) -> Vec<f32> {
    let d = config.d_model;

    // Token embeddings
    let mut hidden = embedding(input_ids, &weights.shared_embeddings, config.enc_vocab_size, d);

    // Encoder layers
    for layer in &weights.enc_layers {
        let residual = hidden.clone();

        // Self-attention
        let q = linear(&hidden, d, &layer.self_attn_q_weight, d, &[]);
        let k = linear(&hidden, d, &layer.self_attn_k_weight, d, &[]);
        let v = linear(&hidden, d, &layer.self_attn_v_weight, d, &[]);
        let attn = sdpa_to_vec(&q, &k, &v, batch, seq_len, seq_len, config.num_heads, config.num_heads, d / config.num_heads);
        let attn = linear(&attn, d, &layer.self_attn_o_weight, d, &[]);
        hidden = rms_norm(&residual_block(&attn, &residual), &layer.self_attn_layer_norm_weight, d, config.layer_norm_eps);

        // FFN (T5 uses gated FFN)
        let residual = hidden.clone();
        let ffn_out = if let Some(ref gate_w) = layer.ffn_gate_weight {
            // Gated FFN: SiLU(gate * up) -> down
            let gate = linear(&hidden, d, gate_w, config.enc_intermediate_size, &[]);
            let up = linear(&hidden, d, &layer.ffn_up_weight, config.enc_intermediate_size, &[]);
            let gated: Vec<f32> = silu(&gate).iter().zip(up.iter()).map(|(&g, &u)| g * u).collect();
            linear(&gated, config.enc_intermediate_size, &layer.ffn_down_weight, d, &[])
        } else {
            // Standard FFN
            let intermediate = gelu(&linear(&hidden, d, &layer.ffn_up_weight, config.enc_intermediate_size, &[]));
            linear(&intermediate, config.enc_intermediate_size, &layer.ffn_down_weight, d, &[])
        };
        hidden = rms_norm(&residual_block(&ffn_out, &residual), &layer.ffn_layer_norm_weight, d, config.layer_norm_eps);
    }

    // Final layer norm
    rms_norm(&hidden, &weights.enc_final_layer_norm_weight, d, config.layer_norm_eps)
}

/// Run decoder forward pass (autoregressive with cross-attention).
pub fn encdec_decoder_forward(
    config: &EncoderDecoderConfig,
    weights: &EncoderDecoderWeights,
    decoder_ids: &[u32],
    encoder_hidden: &[f32],
    _decoder_mask: &[f32],
    _encoder_mask: &[f32],
    batch: usize,
    dec_len: usize,
    enc_len: usize,
) -> Vec<f32> {
    let d = config.d_model;

    // Token embeddings
    let mut hidden = embedding(decoder_ids, &weights.shared_embeddings, config.dec_vocab_size, d);

    // Decoder layers
    for layer in &weights.dec_layers {
        let residual = hidden.clone();

        // Causal self-attention
        let q = linear(&hidden, d, &layer.self_attn_q_weight, d, &[]);
        let k = linear(&hidden, d, &layer.self_attn_k_weight, d, &[]);
        let v = linear(&hidden, d, &layer.self_attn_v_weight, d, &[]);
        // Use SDPA (handles causal masking internally)
        let attn = sdpa_to_vec(&q, &k, &v, batch, dec_len, dec_len, config.num_heads, config.num_heads, d / config.num_heads);
        let attn = linear(&attn, d, &layer.self_attn_o_weight, d, &[]);
        hidden = rms_norm(&residual_block(&attn, &residual), &layer.self_attn_layer_norm_weight, d, config.layer_norm_eps);

        // Cross-attention (decoder attends to encoder)
        if let (Some(ref cq), Some(ref ck), Some(ref cv), Some(ref co), Some(ref cn)) = (
            &layer.cross_attn_q_weight, &layer.cross_attn_k_weight,
            &layer.cross_attn_v_weight, &layer.cross_attn_o_weight,
            &layer.cross_attn_layer_norm_weight,
        ) {
            let residual = hidden.clone();
            let q = linear(&hidden, d, cq, d, &[]);
            let k = linear(&encoder_hidden, d, ck, d, &[]);
            let v = linear(&encoder_hidden, d, cv, d, &[]);
            let attn = cross_attention(&q, &k, &v, batch, dec_len, enc_len, d, config.num_heads);
            let attn = linear(&attn, d, co, d, &[]);
            hidden = rms_norm(&residual_block(&attn, &residual), cn, d, config.layer_norm_eps);
        }

        // FFN
        let residual = hidden.clone();
        let ffn_out = if let Some(ref gate_w) = layer.ffn_gate_weight {
            let gate = linear(&hidden, d, gate_w, config.dec_intermediate_size, &[]);
            let up = linear(&hidden, d, &layer.ffn_up_weight, config.dec_intermediate_size, &[]);
            let gated: Vec<f32> = silu(&gate).iter().zip(up.iter()).map(|(&g, &u)| g * u).collect();
            linear(&gated, config.dec_intermediate_size, &layer.ffn_down_weight, d, &[])
        } else {
            let intermediate = gelu(&linear(&hidden, d, &layer.ffn_up_weight, config.dec_intermediate_size, &[]));
            linear(&intermediate, config.dec_intermediate_size, &layer.ffn_down_weight, d, &[])
        };
        hidden = rms_norm(&residual_block(&ffn_out, &residual), &layer.ffn_layer_norm_weight, d, config.layer_norm_eps);
    }

    // Final layer norm
    rms_norm(&hidden, &weights.dec_final_layer_norm_weight, d, config.layer_norm_eps)
}

/// Full encoder-decoder forward pass.
pub fn encdec_forward(
    config: &EncoderDecoderConfig,
    weights: &EncoderDecoderWeights,
    input_ids: &[u32],
    decoder_ids: &[u32],
    encoder_mask: &[f32],
    decoder_mask: &[f32],
    batch: usize,
    enc_len: usize,
    dec_len: usize,
) -> EncoderDecoderOutput {
    // 1. Encode
    let encoder_hidden = encdec_encoder_forward(config, weights, input_ids, encoder_mask, batch, enc_len);

    // 2. Decode
    let decoder_hidden = encdec_decoder_forward(
        config, weights, decoder_ids, &encoder_hidden,
        decoder_mask, encoder_mask, batch, dec_len, enc_len,
    );

    // 3. Project to vocab (tied embeddings in T5/BART)
    let logits = linear(&decoder_hidden, config.d_model, &weights.shared_embeddings, config.dec_vocab_size, &[]);

    EncoderDecoderOutput {
        last_hidden_state: decoder_hidden,
        encoder_last_hidden_state: encoder_hidden,
        logits,
    }
}

/// Generate with encoder-decoder (greedy decoding).
pub fn encdec_generate(
    config: &EncoderDecoderConfig,
    weights: &EncoderDecoderWeights,
    input_ids: &[u32],
    encoder_mask: &[f32],
    batch: usize,
    enc_len: usize,
    max_new_tokens: usize,
) -> Vec<u32> {
    let encoder_hidden = encdec_encoder_forward(config, weights, input_ids, encoder_mask, batch, enc_len);

    let mut generated = vec![config.decoder_start_token_id];
    let d = config.d_model;

    for _ in 0..max_new_tokens {
        let dec_ids = &generated;
        let dec_len = dec_ids.len();

        let decoder_hidden = encdec_decoder_forward(
            config, weights, dec_ids, &encoder_hidden,
            &vec![1.0f32; batch * dec_len], encoder_mask,
            batch, dec_len, enc_len,
        );

        // Get logits for last token
        let last_logits = &decoder_hidden[(dec_len - 1) * d..dec_len * d];
        let logits = linear(last_logits, d, &weights.shared_embeddings, config.dec_vocab_size, &[]);

        // Greedy
        let next_token = argmax(&logits);
        generated.push(next_token as u32);

        if next_token as u32 == config.eos_token_id {
            break;
        }
    }

    generated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encdec_config_default() {
        let config = EncoderDecoderConfig::default();
        assert_eq!(config.d_model, 512);
        assert_eq!(config.enc_num_layers, 6);
        assert_eq!(config.dec_num_layers, 6);
        assert!(config.is_t5);
    }
}
