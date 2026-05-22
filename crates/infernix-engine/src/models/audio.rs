#![allow(ambiguous_glob_imports)]
//! Audio model forward passes — Whisper, MusicGen, audio feature extraction.
//!
//! Whisper architecture:
//! - Audio encoder: Conv1d layers + transformer encoder
//! - Text decoder: transformer decoder with cross-attention
//! - Mel spectrogram input: [batch, n_mels, time]
//!
//! Flash Attention works on both encoder and decoder.

use infernix_tensor::nn_ops::*;
use infernix_tensor::ops::*;

fn sdpa_to_vec(q: &[f32], k: &[f32], v: &[f32], batch: usize, seq_q: usize, seq_k: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize) -> Vec<f32> {
    scaled_dot_product_attention(q, k, v, batch, num_heads, num_kv_heads, seq_q, seq_k, head_dim).to_vec()
}

/// Audio model config.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub n_mels: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_heads: usize,
    pub n_audio_layers: usize,
    pub n_vocab: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_heads: usize,
    pub n_text_layers: usize,
}

impl Default for AudioConfig {
    fn default() -> Self {
        // Whisper-base defaults
        Self {
            n_mels: 80,
            n_audio_ctx: 1500,
            n_audio_state: 512,
            n_audio_heads: 8,
            n_audio_layers: 6,
            n_vocab: 51865,
            n_text_ctx: 448,
            n_text_state: 512,
            n_text_heads: 8,
            n_text_layers: 6,
        }
    }
}

/// Whisper encoder weights.
pub struct WhisperEncoderWeights {
    // Conv layers
    pub conv1_weight: Vec<f32>,
    pub conv1_bias: Vec<f32>,
    pub conv2_weight: Vec<f32>,
    pub conv2_bias: Vec<f32>,

    // Positional embedding
    pub pos_embed: Vec<f32>,  // [n_audio_ctx, n_audio_state]

    // Transformer layers
    pub layers: Vec<WhisperLayerWeights>,

    // Final layer norm
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,
}

/// Whisper decoder weights.
pub struct WhisperDecoderWeights {
    // Token embedding
    pub token_embed: Vec<f32>,  // [n_vocab, n_text_state]

    // Positional embedding
    pub pos_embed: Vec<f32>,  // [n_text_ctx, n_text_state]

    // Transformer layers
    pub layers: Vec<WhisperDecoderLayerWeights>,

    // Final layer norm
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,

    // Output projection (tied with token embedding)
}

pub struct WhisperLayerWeights {
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    pub attn_qkv_weight: Vec<f32>,
    pub attn_qkv_bias: Vec<f32>,
    pub attn_proj_weight: Vec<f32>,
    pub attn_proj_bias: Vec<f32>,
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    pub mlp_fc1_weight: Vec<f32>,
    pub mlp_fc1_bias: Vec<f32>,
    pub mlp_fc2_weight: Vec<f32>,
    pub mlp_fc2_bias: Vec<f32>,
}

pub struct WhisperDecoderLayerWeights {
    // Self-attention
    pub self_attn_qkv_weight: Vec<f32>,
    pub self_attn_qkv_bias: Vec<f32>,
    pub self_attn_proj_weight: Vec<f32>,
    pub self_attn_proj_bias: Vec<f32>,
    pub self_attn_ln_weight: Vec<f32>,
    pub self_attn_ln_bias: Vec<f32>,

    // Cross-attention
    pub cross_attn_q_weight: Vec<f32>,
    pub cross_attn_q_bias: Vec<f32>,
    pub cross_attn_k_weight: Vec<f32>,
    pub cross_attn_k_bias: Vec<f32>,
    pub cross_attn_v_weight: Vec<f32>,
    pub cross_attn_v_bias: Vec<f32>,
    pub cross_attn_proj_weight: Vec<f32>,
    pub cross_attn_proj_bias: Vec<f32>,
    pub cross_attn_ln_weight: Vec<f32>,
    pub cross_attn_ln_bias: Vec<f32>,

    // FFN
    pub mlp_fc1_weight: Vec<f32>,
    pub mlp_fc1_bias: Vec<f32>,
    pub mlp_fc2_weight: Vec<f32>,
    pub mlp_fc2_bias: Vec<f32>,
    pub mlp_ln_weight: Vec<f32>,
    pub mlp_ln_bias: Vec<f32>,
}

/// Whisper encoder forward pass.
///
/// `mel`: [batch, n_mels, time] — mel spectrogram input
pub fn whisper_encoder_forward(
    config: &AudioConfig,
    weights: &WhisperEncoderWeights,
    mel: &[f32],
    batch: usize,
    time: usize,
) -> Vec<f32> {
    let d = config.n_audio_state;

    // 1. Conv1d: [batch, n_mels, time] -> [batch, n_audio_state, time/2]
    let conv1_out = conv1d(mel, batch, config.n_mels, time, &weights.conv1_weight,
        d, 3, &weights.conv1_bias, 1, 1, 1);
    let conv1_out = gelu(&conv1_out);

    // 2. Conv1d: [batch, n_audio_state, time/2] -> [batch, n_audio_state, time/2]
    let conv2_out = conv1d(&conv1_out, batch, d, time, &weights.conv2_weight,
        d, 3, &weights.conv2_bias, 1, 1, 1);
    let conv2_out = gelu(&conv2_out);

    // 3. Reshape to [batch, seq_len, d] and add positional embedding
    let seq_len = time / 2;  // After 2 stride-2 convolutions
    let mut hidden = conv2_out;  // Already [batch, d, seq_len]

    // Transpose to [batch, seq_len, d]
    let mut transposed = vec![0.0f32; batch * seq_len * d];
    for b in 0..batch {
        for s in 0..seq_len {
            for i in 0..d {
                transposed[b * seq_len * d + s * d + i] = hidden[b * d * seq_len + i * seq_len + s];
            }
        }
    }
    hidden = transposed;

    // Add positional embedding
    for b in 0..batch {
        for s in 0..seq_len.min(config.n_audio_ctx) {
            for i in 0..d {
                hidden[b * seq_len * d + s * d + i] += weights.pos_embed[s * d + i];
            }
        }
    }

    // 4. Transformer encoder layers
    for layer in &weights.layers {
        let residual = hidden.clone();

        // Self-attention
        let normed = layer_norm(&hidden, &layer.ln1_weight, &layer.ln1_bias, d, 1e-5);
        let qkv = linear(&normed, d, &layer.attn_qkv_weight, d * 3, &layer.attn_qkv_bias);
        let q_len = batch * seq_len * d;
        let q = qkv[..q_len].to_vec();
        let k = qkv[q_len..q_len * 2].to_vec();
        let v = qkv[q_len * 2..].to_vec();
        let attn = sdpa_to_vec(&q, &k, &v, batch, seq_len, seq_len, config.n_audio_heads, config.n_audio_heads, d / config.n_audio_heads);
        let attn = linear(&attn, d, &layer.attn_proj_weight, d, &layer.attn_proj_bias);
        hidden = residual_block(&attn, &residual);

        // FFN
        let residual = hidden.clone();
        let normed = layer_norm(&hidden, &layer.ln2_weight, &layer.ln2_bias, d, 1e-5);
        let mlp = gelu(&linear(&normed, d, &layer.mlp_fc1_weight, d * 4, &layer.mlp_fc1_bias));
        let mlp = linear(&mlp, d * 4, &layer.mlp_fc2_weight, d, &layer.mlp_fc2_bias);
        hidden = residual_block(&mlp, &residual);
    }

    // Final layer norm
    layer_norm(&hidden, &weights.ln_f_weight, &weights.ln_f_bias, d, 1e-5)
}

/// Whisper decoder forward pass (autoregressive).
pub fn whisper_decoder_forward(
    config: &AudioConfig,
    weights: &WhisperDecoderWeights,
    tokens: &[u32],
    encoder_hidden: &[f32],
    batch: usize,
    dec_len: usize,
    enc_len: usize,
) -> Vec<f32> {
    let d = config.n_text_state;

    // Token + position embedding
    let mut hidden = embedding(tokens, &weights.token_embed, config.n_vocab, d);
    for b in 0..batch {
        for s in 0..dec_len {
            for i in 0..d {
                hidden[b * dec_len * d + s * d + i] += weights.pos_embed[s * d + i];
            }
        }
    }

    // Transformer decoder layers
    for layer in &weights.layers {
        // Causal self-attention
        let residual = hidden.clone();
        let normed = layer_norm(&hidden, &layer.self_attn_ln_weight, &layer.self_attn_ln_bias, d, 1e-5);
        let qkv = linear(&normed, d, &layer.self_attn_qkv_weight, d * 3, &layer.self_attn_qkv_bias);
        let q_len = batch * dec_len * d;
        let q = qkv[..q_len].to_vec();
        let k = qkv[q_len..q_len * 2].to_vec();
        let v = qkv[q_len * 2..].to_vec();
        let attn = sdpa_to_vec(&q, &k, &v, batch, dec_len, dec_len, config.n_text_heads, config.n_text_heads, d / config.n_text_heads);
        let attn = linear(&attn, d, &layer.self_attn_proj_weight, d, &layer.self_attn_proj_bias);
        hidden = residual_block(&attn, &residual);

        // Cross-attention (decoder attends to encoder)
        let residual = hidden.clone();
        let normed = layer_norm(&hidden, &layer.cross_attn_ln_weight, &layer.cross_attn_ln_bias, d, 1e-5);
        let q = linear(&normed, d, &layer.cross_attn_q_weight, d, &layer.cross_attn_q_bias);
        let k = linear(encoder_hidden, d, &layer.cross_attn_k_weight, d, &layer.cross_attn_k_bias);
        let v = linear(encoder_hidden, d, &layer.cross_attn_v_weight, d, &layer.cross_attn_v_bias);
        let attn = cross_attention(&q, &k, &v, batch, dec_len, enc_len, d, config.n_text_heads);
        let attn = linear(&attn, d, &layer.cross_attn_proj_weight, d, &layer.cross_attn_proj_bias);
        hidden = residual_block(&attn, &residual);

        // FFN
        let residual = hidden.clone();
        let normed = layer_norm(&hidden, &layer.mlp_ln_weight, &layer.mlp_ln_bias, d, 1e-5);
        let mlp = gelu(&linear(&normed, d, &layer.mlp_fc1_weight, d * 4, &layer.mlp_fc1_bias));
        let mlp = linear(&mlp, d * 4, &layer.mlp_fc2_weight, d, &layer.mlp_fc2_bias);
        hidden = residual_block(&mlp, &residual);
    }

    // Final layer norm + projection to vocab
    hidden = layer_norm(&hidden, &weights.ln_f_weight, &weights.ln_f_bias, d, 1e-5);
    linear(&hidden, d, &weights.token_embed, config.n_vocab, &[])
}

/// Full Whisper forward pass — encode audio, decode to text tokens.
pub fn whisper_forward(
    config: &AudioConfig,
    enc_weights: &WhisperEncoderWeights,
    dec_weights: &WhisperDecoderWeights,
    mel: &[f32],
    tokens: &[u32],
    batch: usize,
    time: usize,
    dec_len: usize,
) -> Vec<f32> {
    let encoder_hidden = whisper_encoder_forward(config, enc_weights, mel, batch, time);
    let enc_len = time / 2;
    whisper_decoder_forward(config, dec_weights, tokens, &encoder_hidden, batch, dec_len, enc_len)
}

/// Whisper generate — greedy decoding.
pub fn whisper_generate(
    config: &AudioConfig,
    enc_weights: &WhisperEncoderWeights,
    dec_weights: &WhisperDecoderWeights,
    mel: &[f32],
    batch: usize,
    time: usize,
    max_tokens: usize,
    decoder_start_token_id: u32,
    eos_token_id: u32,
) -> Vec<u32> {
    let encoder_hidden = whisper_encoder_forward(config, enc_weights, mel, batch, time);
    let enc_len = time / 2;
    let _d = config.n_text_state;

    let mut generated = vec![decoder_start_token_id];

    for _ in 0..max_tokens {
        let dec_len = generated.len();
        let logits = whisper_decoder_forward(config, dec_weights, &generated, &encoder_hidden, batch, dec_len, enc_len);

        // Get logits for last position
        let last_logits = &logits[(dec_len - 1) * config.n_vocab..dec_len * config.n_vocab];
        let next_token = argmax(last_logits) as u32;

        generated.push(next_token);
        if next_token == eos_token_id {
            break;
        }
    }

    generated
}

/// Mel spectrogram from raw audio (simplified).
///
/// `audio`: [batch, samples] — 16kHz mono audio
/// Returns: [batch, n_mels, time]
pub fn audio_to_mel(
    audio: &[f32],
    batch: usize,
    samples: usize,
    n_mels: usize,
    n_fft: usize,
    hop_length: usize,
) -> Vec<f32> {
    let time = (samples - n_fft) / hop_length + 1;
    let mut mel = vec![0.0f32; batch * n_mels * time];

    for b in 0..batch {
        for t in 0..time {
            let start = b * samples + t * hop_length;
            let frame = &audio[start..start + n_fft];

            // Simple DFT magnitude
            for m in 0..n_mels {
                let freq = m as f32 * (16000.0 / 2.0) / n_mels as f32;
                let mut magnitude = 0.0f32;

                for n in 0..n_fft {
                    let angle = 2.0 * std::f32::consts::PI * freq * n as f32 / 16000.0;
                    magnitude += frame[n] * angle.cos();
                }

                mel[b * n_mels * time + m * time + t] = magnitude.abs().ln().max(-10.0);
            }
        }
    }

    mel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_to_mel() {
        let audio = vec![0.0f32; 16000]; // 1 second of silence
        let mel = audio_to_mel(&audio, 1, 16000, 80, 400, 160);
        assert_eq!(mel.len(), 80 * ((16000 - 400) / 160 + 1));
    }

    #[test]
    fn test_whisper_config_default() {
        let config = AudioConfig::default();
        assert_eq!(config.n_mels, 80);
        assert_eq!(config.n_audio_state, 512);
        assert_eq!(config.n_text_state, 512);
    }
}
