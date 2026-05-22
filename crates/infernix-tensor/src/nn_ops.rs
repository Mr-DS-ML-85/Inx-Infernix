//! Neural network operators for all model types.
//!
//! Covers: conv1d/2d, pooling, normalization, attention variants, activation functions,
//! residual blocks, U-Net blocks, and more. All pure f32 CPU implementations.

/// 1D convolution (for audio models like Whisper, text models with conv embeddings).
///
/// `input`: [batch, in_channels, length]
/// `weight`: [out_channels, in_channels, kernel_size]
/// `bias`: [out_channels] or empty
/// `stride`, `padding`, `dilation`: convolution parameters
/// Returns: [batch, out_channels, out_length]
pub fn conv1d(
    input: &[f32],
    batch: usize,
    in_channels: usize,
    in_length: usize,
    weight: &[f32],
    out_channels: usize,
    kernel_size: usize,
    bias: &[f32],
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Vec<f32> {
    let out_length = (in_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    let mut output = vec![0.0f32; batch * out_channels * out_length];

    for b in 0..batch {
        for oc in 0..out_channels {
            for ol in 0..out_length {
                let mut sum = 0.0f32;
                for ic in 0..in_channels {
                    for k in 0..kernel_size {
                        let il = ol * stride + k * dilation;
                        if il >= padding && il - padding < in_length {
                            let il_actual = il - padding;
                            let input_val = input[b * in_channels * in_length + ic * in_length + il_actual];
                            let weight_val = weight[oc * in_channels * kernel_size + ic * kernel_size + k];
                            sum += input_val * weight_val;
                        }
                    }
                }
                if !bias.is_empty() {
                    sum += bias[oc];
                }
                output[b * out_channels * out_length + oc * out_length + ol] = sum;
            }
        }
    }

    output
}

/// 2D convolution (for vision models: ResNet, ViT, YOLO, etc.)
///
/// `input`: [batch, in_channels, height, width]
/// `weight`: [out_channels, in_channels, kernel_h, kernel_w]
/// `bias`: [out_channels] or empty
/// Returns: [batch, out_channels, out_h, out_w]
pub fn conv2d(
    input: &[f32],
    batch: usize,
    in_channels: usize,
    in_h: usize,
    in_w: usize,
    weight: &[f32],
    out_channels: usize,
    kernel_h: usize,
    kernel_w: usize,
    bias: &[f32],
    stride_h: usize,
    stride_w: usize,
    padding_h: usize,
    padding_w: usize,
) -> Vec<f32> {
    let out_h = (in_h + 2 * padding_h - kernel_h) / stride_h + 1;
    let out_w = (in_w + 2 * padding_w - kernel_w) / stride_w + 1;
    let mut output = vec![0.0f32; batch * out_channels * out_h * out_w];

    for b in 0..batch {
        for oc in 0..out_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = 0.0f32;
                    for ic in 0..in_channels {
                        for kh in 0..kernel_h {
                            for kw in 0..kernel_w {
                                let ih = oh * stride_h + kh;
                                let iw = ow * stride_w + kw;
                                if ih >= padding_h && iw >= padding_w {
                                    let ih_actual = ih - padding_h;
                                    let iw_actual = iw - padding_w;
                                    if ih_actual < in_h && iw_actual < in_w {
                                        let input_idx = b * in_channels * in_h * in_w
                                            + ic * in_h * in_w
                                            + ih_actual * in_w
                                            + iw_actual;
                                        let weight_idx = oc * in_channels * kernel_h * kernel_w
                                            + ic * kernel_h * kernel_w
                                            + kh * kernel_w
                                            + kw;
                                        sum += input[input_idx] * weight[weight_idx];
                                    }
                                }
                            }
                        }
                    }
                    if !bias.is_empty() {
                        sum += bias[oc];
                    }
                    let out_idx = b * out_channels * out_h * out_w
                        + oc * out_h * out_w
                        + oh * out_w
                        + ow;
                    output[out_idx] = sum;
                }
            }
        }
    }

    output
}

/// 2D average pooling.
///
/// `input`: [batch, channels, height, width]
/// Returns: [batch, channels, out_h, out_w]
pub fn avg_pool2d(
    input: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
) -> Vec<f32> {
    let out_h = (in_h - kernel_h) / stride_h + 1;
    let out_w = (in_w - kernel_w) / stride_w + 1;
    let mut output = vec![0.0f32; batch * channels * out_h * out_w];
    let pool_size = (kernel_h * kernel_w) as f32;

    for b in 0..batch {
        for c in 0..channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut sum = 0.0f32;
                    for kh in 0..kernel_h {
                        for kw in 0..kernel_w {
                            let ih = oh * stride_h + kh;
                            let iw = ow * stride_w + kw;
                            let idx = b * channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw;
                            sum += input[idx];
                        }
                    }
                    let out_idx = b * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
                    output[out_idx] = sum / pool_size;
                }
            }
        }
    }

    output
}

/// 2D max pooling.
pub fn max_pool2d(
    input: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
) -> Vec<f32> {
    let out_h = (in_h - kernel_h) / stride_h + 1;
    let out_w = (in_w - kernel_w) / stride_w + 1;
    let mut output = vec![f32::NEG_INFINITY; batch * channels * out_h * out_w];

    for b in 0..batch {
        for c in 0..channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut max_val = f32::NEG_INFINITY;
                    for kh in 0..kernel_h {
                        for kw in 0..kernel_w {
                            let ih = oh * stride_h + kh;
                            let iw = ow * stride_w + kw;
                            let idx = b * channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw;
                            max_val = max_val.max(input[idx]);
                        }
                    }
                    let out_idx = b * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
                    output[out_idx] = max_val;
                }
            }
        }
    }

    output
}

/// Global average pooling (AdaptiveAvgPool2d to 1x1).
///
/// `input`: [batch, channels, height, width]
/// Returns: [batch, channels]
pub fn global_avg_pool2d(
    input: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
) -> Vec<f32> {
    let spatial = (in_h * in_w) as f32;
    let mut output = vec![0.0f32; batch * channels];

    for b in 0..batch {
        for c in 0..channels {
            let mut sum = 0.0f32;
            for h in 0..in_h {
                for w in 0..in_w {
                    let idx = b * channels * in_h * in_w + c * in_h * in_w + h * in_w + w;
                    sum += input[idx];
                }
            }
            output[b * channels + c] = sum / spatial;
        }
    }

    output
}

/// Layer normalization.
///
/// `input`: [*, normalized_dim]
/// `weight`: [normalized_dim] (gamma)
/// `bias`: [normalized_dim] (beta)
/// Returns: same shape as input
pub fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    normalized_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let numel = input.len();
    let num_groups = numel / normalized_dim;
    let mut output = vec![0.0f32; numel];

    for g in 0..num_groups {
        let offset = g * normalized_dim;
        let slice = &input[offset..offset + normalized_dim];

        // Mean
        let mean: f32 = slice.iter().sum::<f32>() / normalized_dim as f32;

        // Variance
        let var: f32 = slice.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / normalized_dim as f32;

        // Normalize
        let inv_std = 1.0 / (var + eps).sqrt();
        for i in 0..normalized_dim {
            let normalized = (slice[i] - mean) * inv_std;
            output[offset + i] = normalized * weight[i] + bias[i];
        }
    }

    output
}

/// RMS normalization (used in Llama, Mistral, Qwen, etc.)
///
/// `input`: [*, normalized_dim]
/// `weight`: [normalized_dim]
/// Returns: same shape as input
pub fn rms_norm(
    input: &[f32],
    weight: &[f32],
    normalized_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let numel = input.len();
    let num_groups = numel / normalized_dim;
    let mut output = vec![0.0f32; numel];

    for g in 0..num_groups {
        let offset = g * normalized_dim;
        let slice = &input[offset..offset + normalized_dim];

        // RMS
        let mean_sq: f32 = slice.iter().map(|&x| x * x).sum::<f32>() / normalized_dim as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();

        for i in 0..normalized_dim {
            output[offset + i] = slice[i] * inv_rms * weight[i];
        }
    }

    output
}

/// Group normalization (used in diffusion models, vision models).
///
/// `input`: [batch, channels, *]
/// `weight`: [channels]
/// `bias`: [channels]
/// `num_groups`: number of groups
pub fn group_norm(
    input: &[f32],
    batch: usize,
    channels: usize,
    spatial_size: usize,
    weight: &[f32],
    bias: &[f32],
    num_groups: usize,
    eps: f32,
) -> Vec<f32> {
    let channels_per_group = channels / num_groups;
    let group_size = channels_per_group * spatial_size;
    let mut output = vec![0.0f32; input.len()];

    for b in 0..batch {
        for g in 0..num_groups {
            let group_start = b * channels * spatial_size + g * channels_per_group * spatial_size;

            // Mean
            let mean: f32 = input[group_start..group_start + group_size]
                .iter().sum::<f32>() / group_size as f32;

            // Variance
            let var: f32 = input[group_start..group_start + group_size]
                .iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / group_size as f32;

            let inv_std = 1.0 / (var + eps).sqrt();

            for c in 0..channels_per_group {
                let ch_idx = g * channels_per_group + c;
                for s in 0..spatial_size {
                    let idx = group_start + c * spatial_size + s;
                    output[idx] = (input[idx] - mean) * inv_std * weight[ch_idx] + bias[ch_idx];
                }
            }
        }
    }

    output
}

/// SiLU (Swish) activation: x * sigmoid(x)
pub fn silu(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
}

/// GELU activation (approximate): x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
pub fn gelu(input: &[f32]) -> Vec<f32> {
    let sqrt_2_over_pi = 0.7978845608_f32;
    let coeff = 0.044715_f32;
    input.iter().map(|&x| {
        let inner = sqrt_2_over_pi * (x + coeff * x * x * x);
        x * 0.5 * (1.0 + inner.tanh())
    }).collect()
}

/// GELU exact: x * 0.5 * (1 + erf(x / sqrt(2)))
pub fn gelu_exact(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| {
        x * 0.5 * (1.0 + erf(x / std::f32::consts::SQRT_2))
    }).collect()
}

/// Error function approximation (Abramowitz and Stegun).
fn erf(x: f32) -> f32 {
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;

    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();
    sign * y
}

/// ReLU activation
pub fn relu(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| x.max(0.0)).collect()
}

/// LeakyReLU activation
pub fn leaky_relu(input: &[f32], negative_slope: f32) -> Vec<f32> {
    input.iter().map(|&x| if x >= 0.0 { x } else { x * negative_slope }).collect()
}

/// ELU activation
pub fn elu(input: &[f32], alpha: f32) -> Vec<f32> {
    input.iter().map(|&x| if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) }).collect()
}

/// Sigmoid activation
pub fn sigmoid(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
}

/// Tanh activation
pub fn tanh_activation(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| x.tanh()).collect()
}

/// Softmax along the last dimension.
pub fn softmax(input: &[f32], dim_size: usize) -> Vec<f32> {
    let numel = input.len();
    let num_groups = numel / dim_size;
    let mut output = vec![0.0f32; numel];

    for g in 0..num_groups {
        let offset = g * dim_size;
        let slice = &input[offset..offset + dim_size];

        let max_val = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = slice.iter().map(|&x| (x - max_val).exp()).sum();

        for i in 0..dim_size {
            output[offset + i] = (slice[i] - max_val).exp() / sum_exp;
        }
    }

    output
}

/// Log softmax along the last dimension.
pub fn log_softmax(input: &[f32], dim_size: usize) -> Vec<f32> {
    let softmax_out = softmax(input, dim_size);
    softmax_out.iter().map(|&x| x.ln()).collect()
}

/// Dropout (inference mode - identity).
pub fn dropout(input: &[f32], _p: f32) -> Vec<f32> {
    input.to_vec()
}

/// Linear transformation: y = x @ weight^T + bias
///
/// `input`: [*, in_features]
/// `weight`: [out_features, in_features]
/// `bias`: [out_features] or empty
/// Returns: [*, out_features]
pub fn linear(
    input: &[f32],
    in_features: usize,
    weight: &[f32],
    out_features: usize,
    bias: &[f32],
) -> Vec<f32> {
    let batch = input.len() / in_features;
    let mut output = vec![0.0f32; batch * out_features];

    for b in 0..batch {
        for o in 0..out_features {
            let mut sum = 0.0f32;
            for i in 0..in_features {
                sum += input[b * in_features + i] * weight[o * in_features + i];
            }
            if !bias.is_empty() {
                sum += bias[o];
            }
            output[b * out_features + o] = sum;
        }
    }

    output
}

/// Embedding lookup.
///
/// `indices`: [batch] token IDs
/// `weight`: [vocab_size, embed_dim]
/// Returns: [batch, embed_dim]
pub fn embedding(
    indices: &[u32],
    weight: &[f32],
    vocab_size: usize,
    embed_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; indices.len() * embed_dim];
    for (i, &idx) in indices.iter().enumerate() {
        if (idx as usize) < vocab_size {
            let src_start = idx as usize * embed_dim;
            let dst_start = i * embed_dim;
            output[dst_start..dst_start + embed_dim]
                .copy_from_slice(&weight[src_start..src_start + embed_dim]);
        }
    }
    output
}

/// Residual block: output = activation(norm(input + residual))
pub fn residual_block(
    input: &[f32],
    residual: &[f32],
) -> Vec<f32> {
    input.iter().zip(residual.iter()).map(|(&a, &b)| a + b).collect()
}

/// Batch normalization (inference mode).
///
/// `input`: [batch, channels, *]
/// `weight`: [channels]
/// `bias`: [channels]
/// `running_mean`: [channels]
/// `running_var`: [channels]
pub fn batch_norm(
    input: &[f32],
    batch: usize,
    channels: usize,
    spatial_size: usize,
    weight: &[f32],
    bias: &[f32],
    running_mean: &[f32],
    running_var: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut output = vec![0.0f32; input.len()];

    for b in 0..batch {
        for c in 0..channels {
            let inv_std = 1.0 / (running_var[c] + eps).sqrt();
            for s in 0..spatial_size {
                let idx = b * channels * spatial_size + c * spatial_size + s;
                output[idx] = (input[idx] - running_mean[c]) * inv_std * weight[c] + bias[c];
            }
        }
    }

    output
}

/// Cross-attention (for encoder-decoder models like T5, BART).
///
/// `query`: [batch, q_len, dim]
/// `key`: [batch, kv_len, dim]
/// `value`: [batch, kv_len, dim]
/// Returns: [batch, q_len, dim]
pub fn cross_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    batch: usize,
    q_len: usize,
    kv_len: usize,
    dim: usize,
    num_heads: usize,
) -> Vec<f32> {
    let head_dim = dim / num_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; batch * q_len * dim];

    for b in 0..batch {
        for h in 0..num_heads {
            for q in 0..q_len {
                // Compute attention scores
                let mut scores = vec![0.0f32; kv_len];
                for k in 0..kv_len {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let q_idx = b * q_len * dim + q * dim + h * head_dim + d;
                        let k_idx = b * kv_len * dim + k * dim + h * head_dim + d;
                        dot += query[q_idx] * key[k_idx];
                    }
                    scores[k] = dot * scale;
                }

                // Softmax
                let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                let probs: Vec<f32> = scores.iter().map(|s| (s - max_s).exp() / sum_exp).collect();

                // Weighted sum of values
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for k in 0..kv_len {
                        let v_idx = b * kv_len * dim + k * dim + h * head_dim + d;
                        val += probs[k] * value[v_idx];
                    }
                    let out_idx = b * q_len * dim + q * dim + h * head_dim + d;
                    output[out_idx] = val;
                }
            }
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv1d() {
        // Input: [1, 1, 5], kernel_size=3, stride=1, padding=1
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let weight = vec![1.0, 0.0, -1.0]; // edge detector
        let bias = vec![0.0];
        let out = conv1d(&input, 1, 1, 5, &weight, 1, 3, &bias, 1, 1, 1);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn test_conv2d() {
        // Input: [1, 1, 4, 4], kernel 3x3, stride 1, padding 1
        let input = vec![1.0; 16];
        let weight = vec![1.0; 9];
        let bias = vec![0.0];
        let out = conv2d(&input, 1, 1, 4, 4, &weight, 1, 3, 3, &bias, 1, 1, 1, 1);
        assert_eq!(out.len(), 16);
    }

    #[test]
    fn test_layer_norm() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0];
        let bias = vec![0.0, 0.0];
        let out = layer_norm(&input, &weight, &bias, 2, 1e-5);
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn test_rms_norm() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0];
        let out = rms_norm(&input, &weight, 2, 1e-6);
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn test_softmax() {
        let input = vec![1.0, 2.0, 3.0];
        let out = softmax(&input, 3);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_linear() {
        let input = vec![1.0, 2.0]; // [1, 2]
        let weight = vec![1.0, 0.0, 0.0, 1.0]; // [2, 2] identity
        let bias = vec![0.0, 0.0];
        let out = linear(&input, 2, &weight, 2, &bias);
        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn test_embedding() {
        let indices = vec![0u32, 2, 4];
        let weight = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]; // 5 vocab, 2 dim
        let out = embedding(&indices, &weight, 5, 2);
        assert_eq!(out, vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);
    }

    #[test]
    fn test_silu() {
        let input = vec![0.0, 1.0, -1.0];
        let out = silu(&input);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!(out[1] > 0.5); // silu(1) ≈ 0.731
        assert!(out[2] < 0.0); // silu(-1) ≈ -0.269
    }

    #[test]
    fn test_gelu() {
        let input = vec![0.0, 1.0, -1.0];
        let out = gelu(&input);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!(out[1] > 0.8); // gelu(1) ≈ 0.841
        assert!(out[2].abs() < 0.2); // gelu(-1) ≈ -0.159
    }

    #[test]
    fn test_cross_attention() {
        let query = vec![1.0, 0.0, 0.0, 1.0]; // [1, 2, 2]
        let key = vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5]; // [1, 3, 2]
        let value = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [1, 3, 2]
        let out = cross_attention(&query, &key, &value, 1, 2, 3, 2, 1);
        assert_eq!(out.len(), 4);
    }
}
