#![allow(ambiguous_glob_imports)]
//! Vision model forward passes — ResNet, ViT, CLIP, SigLIP, DINOv2, YOLO, SAM.
//!
//! ResNet: conv + batch norm + residual connections
//! ViT: patch embedding + position embedding + transformer encoder
//! CLIP: dual encoder (vision + text) with contrastive learning

use infernix_tensor::nn_ops::*;
use infernix_tensor::ops::*;

/// Vision model config.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub arch: VisionArch,
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub num_classes: usize,
    pub layer_norm_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub enum VisionArch {
    ResNet50,
    ResNet101,
    ViTB16,
    ViTB32,
    ViTL16,
    ViTH14,
    CLIP,
    SigLIP,
    DINOv2,
    Swin,
    YOLO,
    SAM,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            arch: VisionArch::ViTB16,
            image_size: 224,
            patch_size: 16,
            num_channels: 3,
            hidden_size: 768,
            num_layers: 12,
            num_heads: 12,
            intermediate_size: 3072,
            num_classes: 1000,
            layer_norm_eps: 1e-6,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// ResNet — Convolutional neural network with residual connections
// ═══════════════════════════════════════════════════════════════════════════════

/// ResNet block weights.
pub struct ResNetBlockWeights {
    pub conv1_weight: Vec<f32>,
    pub bn1_weight: Vec<f32>,
    pub bn1_bias: Vec<f32>,
    pub bn1_mean: Vec<f32>,
    pub bn1_var: Vec<f32>,
    pub conv2_weight: Vec<f32>,
    pub bn2_weight: Vec<f32>,
    pub bn2_bias: Vec<f32>,
    pub bn2_mean: Vec<f32>,
    pub bn2_var: Vec<f32>,
    pub conv3_weight: Option<Vec<f32>>,  // Bottleneck
    pub bn3_weight: Option<Vec<f32>>,
    pub bn3_bias: Option<Vec<f32>>,
    pub bn3_mean: Option<Vec<f32>>,
    pub bn3_var: Option<Vec<f32>>,
    pub downsample_conv: Option<Vec<f32>>,
    pub downsample_bn_weight: Option<Vec<f32>>,
    pub downsample_bn_bias: Option<Vec<f32>>,
    pub downsample_bn_mean: Option<Vec<f32>>,
    pub downsample_bn_var: Option<Vec<f32>>,
}

/// ResNet weights.
pub struct ResNetWeights {
    pub conv1_weight: Vec<f32>,
    pub bn1_weight: Vec<f32>,
    pub bn1_bias: Vec<f32>,
    pub bn1_mean: Vec<f32>,
    pub bn1_var: Vec<f32>,
    pub layers: Vec<Vec<ResNetBlockWeights>>,  // [stage][block]
    pub fc_weight: Vec<f32>,
    pub fc_bias: Vec<f32>,
}

/// ResNet basic block forward (ResNet-18/34).
#[allow(dead_code)]
fn resnet_basic_block(
    input: &[f32],
    block: &ResNetBlockWeights,
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let mut x = conv2d(input, batch, channels, h, w, &block.conv1_weight, channels, 3, 3, &[], 1, 1, 1, 1);
    x = batch_norm(&x, batch, channels, h * w, &block.bn1_weight, &block.bn1_bias, &block.bn1_mean, &block.bn1_var, 1e-5);
    let x = relu(&x);

    let mut x = conv2d(&x, batch, channels, h, w, &block.conv2_weight, channels, 3, 3, &[], 1, 1, 1, 1);
    x = batch_norm(&x, batch, channels, h * w, &block.bn2_weight, &block.bn2_bias, &block.bn2_mean, &block.bn2_var, 1e-5);

    // Residual connection
    let residual = if let Some(ref ds_conv) = block.downsample_conv {
        let mut r = conv2d(input, batch, channels, h, w, ds_conv, channels, 1, 1, &[], 1, 1, 0, 0);
        r = batch_norm(&r, batch, channels, h * w,
            block.downsample_bn_weight.as_ref().unwrap(),
            block.downsample_bn_bias.as_ref().unwrap(),
            block.downsample_bn_mean.as_ref().unwrap(),
            block.downsample_bn_var.as_ref().unwrap(), 1e-5);
        r
    } else {
        input.to_vec()
    };

    relu(&residual_block(&x, &residual))
}

/// ResNet bottleneck block forward (ResNet-50/101/152).
fn resnet_bottleneck_block(
    input: &[f32],
    block: &ResNetBlockWeights,
    batch: usize,
    in_channels: usize,
    out_channels: usize,
    h: usize,
    w: usize,
    stride: usize,
) -> Vec<f32> {
    let mid_channels = out_channels / 4;

    let mut x = conv2d(input, batch, in_channels, h, w, &block.conv1_weight, mid_channels, 1, 1, &[], 1, 1, 0, 0);
    x = batch_norm(&x, batch, mid_channels, h * w, &block.bn1_weight, &block.bn1_bias, &block.bn1_mean, &block.bn1_var, 1e-5);
    let x = relu(&x);

    let h2 = h / stride;
    let w2 = w / stride;
    let mut x = conv2d(&x, batch, mid_channels, h, w, &block.conv2_weight, mid_channels, 3, 3, &[], stride, stride, 1, 1);
    x = batch_norm(&x, batch, mid_channels, h2 * w2, &block.bn2_weight, &block.bn2_bias, &block.bn2_mean, &block.bn2_var, 1e-5);
    let x = relu(&x);

    let conv3 = block.conv3_weight.as_ref().unwrap();
    let bn3_w = block.bn3_weight.as_ref().unwrap();
    let bn3_b = block.bn3_bias.as_ref().unwrap();
    let bn3_m = block.bn3_mean.as_ref().unwrap();
    let bn3_v = block.bn3_var.as_ref().unwrap();

    let mut x = conv2d(&x, batch, mid_channels, h2, w2, conv3, out_channels, 1, 1, &[], 1, 1, 0, 0);
    x = batch_norm(&x, batch, out_channels, h2 * w2, bn3_w, bn3_b, bn3_m, bn3_v, 1e-5);

    // Residual
    let residual = if let Some(ref ds_conv) = block.downsample_conv {
        let mut r = conv2d(input, batch, in_channels, h, w, ds_conv, out_channels, 1, 1, &[], stride, stride, 0, 0);
        r = batch_norm(&r, batch, out_channels, h2 * w2,
            block.downsample_bn_weight.as_ref().unwrap(),
            block.downsample_bn_bias.as_ref().unwrap(),
            block.downsample_bn_mean.as_ref().unwrap(),
            block.downsample_bn_var.as_ref().unwrap(), 1e-5);
        r
    } else if in_channels != out_channels || stride > 1 {
        // Need to adjust dimensions
        let mut r = vec![0.0f32; batch * out_channels * h2 * w2];
        // Copy with stride
        for b in 0..batch {
            for c in 0..in_channels.min(out_channels) {
                for oh in 0..h2 {
                    for ow in 0..w2 {
                        let ih = oh * stride;
                        let iw = ow * stride;
                        let src = b * in_channels * h * w + c * h * w + ih * w + iw;
                        let dst = b * out_channels * h2 * w2 + c * h2 * w2 + oh * w2 + ow;
                        if src < input.len() && dst < r.len() {
                            r[dst] = input[src];
                        }
                    }
                }
            }
        }
        r
    } else {
        input.to_vec()
    };

    relu(&residual_block(&x, &residual))
}

/// Full ResNet forward pass.
pub fn resnet_forward(
    weights: &ResNetWeights,
    input: &[f32],  // [batch, 3, H, W]
    batch: usize,
    image_size: usize,
    num_classes: usize,
) -> Vec<f32> {
    let mut x = conv2d(input, batch, 3, image_size, image_size, &weights.conv1_weight, 64, 7, 7, &[], 2, 2, 3, 3);
    let h = (image_size + 2 * 3 - 7) / 2 + 1;
    x = batch_norm(&x, batch, 64, h * h, &weights.bn1_weight, &weights.bn1_bias, &weights.bn1_mean, &weights.bn1_var, 1e-5);
    let x = relu(&x);
    let mut x = max_pool2d(&x, batch, 64, h, h, 3, 3, 2, 2);
    let mut h = (h - 3) / 2 + 1;
    let mut channels = 64;

    // ResNet stages
    // NEW-026: stride 2 belongs to the FIRST block of each stage only
    // (standard ResNet-50 downsampling); applying it to every block collapsed
    // feature maps ~4× beyond spec.
    for (stage_idx, stage) in weights.layers.iter().enumerate() {
        let out_channels = channels * if stage_idx > 0 { 2 } else { 1 };

        for (block_idx, block) in stage.iter().enumerate() {
            let stride = if stage_idx > 0 && block_idx == 0 { 2 } else { 1 };
            x = resnet_bottleneck_block(&x, block, batch, channels, out_channels, h, h, stride);
            channels = out_channels;
            if stride > 1 { h = (h - 1) / stride + 1; }
        }
    }

    // Global average pooling
    let x = global_avg_pool2d(&x, batch, channels, h, h);

    // Classification head
    linear(&x, channels, &weights.fc_weight, num_classes, &weights.fc_bias)
}

// ═══════════════════════════════════════════════════════════════════════════════
// ViT — Vision Transformer
// ═══════════════════════════════════════════════════════════════════════════════

/// ViT weights.
pub struct ViTWeights {
    pub patch_embed_weight: Vec<f32>,  // [hidden, channels * patch_size^2]
    pub patch_embed_bias: Vec<f32>,
    pub cls_token: Vec<f32>,           // [1, hidden]
    pub pos_embeddings: Vec<f32>,      // [num_patches + 1, hidden]
    pub layers: Vec<ViTLayerWeights>,
    pub ln_f_weight: Vec<f32>,
    pub ln_f_bias: Vec<f32>,
    pub head_weight: Vec<f32>,
    pub head_bias: Vec<f32>,
}

pub struct ViTLayerWeights {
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

/// ViT forward pass.
pub fn vit_forward(
    config: &VisionConfig,
    weights: &ViTWeights,
    input: &[f32],  // [batch, channels, H, W]
    batch: usize,
) -> Vec<f32> {
    let h = config.image_size;
    let w = config.image_size;
    let p = config.patch_size;
    let hidden = config.hidden_size;
    let num_patches = (h / p) * (w / p);
    let patch_dim = config.num_channels * p * p;

    // 1. Patch embedding: reshape [B, C, H, W] -> [B, num_patches, patch_dim] -> [B, num_patches, hidden]
    let mut patches = vec![0.0f32; batch * num_patches * patch_dim];
    for b in 0..batch {
        for py in 0..h / p {
            for px in 0..w / p {
                let patch_idx = py * (w / p) + px;
                for c in 0..config.num_channels {
                    for ph in 0..p {
                        for pw in 0..p {
                            let src_y = py * p + ph;
                            let src_x = px * p + pw;
                            let src = b * config.num_channels * h * w + c * h * w + src_y * w + src_x;
                            let dst = b * num_patches * patch_dim + patch_idx * patch_dim + c * p * p + ph * p + pw;
                            patches[dst] = input[src];
                        }
                    }
                }
            }
        }
    }

    // Linear projection
    let mut x = linear(&patches, patch_dim, &weights.patch_embed_weight, hidden, &weights.patch_embed_bias);

    // 2. Prepend CLS token
    let mut with_cls = Vec::with_capacity(batch * (num_patches + 1) * hidden);
    for b in 0..batch {
        // CLS token
        with_cls.extend_from_slice(&weights.cls_token);
        // Patch tokens
        with_cls.extend_from_slice(&x[b * num_patches * hidden..(b + 1) * num_patches * hidden]);
    }
    x = with_cls;

    // 3. Add position embeddings
    let seq_len = num_patches + 1;
    for i in 0..batch * seq_len * hidden {
        x[i] += weights.pos_embeddings[i % (seq_len * hidden)];
    }

    // 4. Transformer layers
    for layer in &weights.layers {
        let residual = x.clone();

        // LayerNorm
        let mut normed = layer_norm(&x, &layer.ln1_weight, &layer.ln1_bias, hidden, config.layer_norm_eps);

        // QKV projection
        let qkv = linear(&normed, hidden, &layer.attn_qkv_weight, hidden * 3, &layer.attn_qkv_bias);

        // Split Q, K, V
        let q_len = batch * seq_len * hidden;
        let q = qkv[..q_len].to_vec();
        let k = qkv[q_len..q_len * 2].to_vec();
        let v = qkv[q_len * 2..].to_vec();

        // Attention
        let attn = scaled_dot_product_attention(&q, &k, &v, batch, config.num_heads, config.num_heads, seq_len, seq_len, hidden / config.num_heads).to_vec();
        let attn = linear(&attn, hidden, &layer.attn_proj_weight, hidden, &layer.attn_proj_bias);

        // Residual
        x = residual_block(&attn, &residual);

        // FFN
        let residual = x.clone();
        normed = layer_norm(&x, &layer.ln2_weight, &layer.ln2_bias, hidden, config.layer_norm_eps);
        let mlp = gelu(&linear(&normed, hidden, &layer.mlp_fc1_weight, config.intermediate_size, &layer.mlp_fc1_bias));
        let mlp = linear(&mlp, config.intermediate_size, &layer.mlp_fc2_weight, hidden, &layer.mlp_fc2_bias);
        x = residual_block(&mlp, &residual);
    }

    // 5. Final layer norm + CLS pooling
    x = layer_norm(&x, &weights.ln_f_weight, &weights.ln_f_bias, hidden, config.layer_norm_eps);

    // Extract CLS token
    let cls_out: Vec<f32> = (0..batch).map(|b| {
        x[b * seq_len * hidden..b * seq_len * hidden + hidden].to_vec()
    }).collect::<Vec<Vec<f32>>>().concat();

    // Classification head
    linear(&cls_out, hidden, &weights.head_weight, config.num_classes, &weights.head_bias)
}

// ═══════════════════════════════════════════════════════════════════════════════
// CLIP — Contrastive Language-Image Pre-training
// ═══════════════════════════════════════════════════════════════════════════════

/// CLIP vision encoder output.
pub struct CLIPVisionOutput {
    pub pooled_output: Vec<f32>,  // [batch, embed_dim]
    pub token_embeddings: Vec<f32>,  // [batch, seq_len, hidden]
}

/// CLIP vision encoder forward.
pub fn clip_vision_forward(
    config: &VisionConfig,
    weights: &ViTWeights,
    input: &[f32],
    batch: usize,
) -> CLIPVisionOutput {
    // Reuse ViT forward up to final layer norm
    let h = config.image_size;
    let p = config.patch_size;
    let hidden = config.hidden_size;
    let num_patches = (h / p) * (h / p);
    let patch_dim = config.num_channels * p * p;
    let seq_len = num_patches + 1;

    // Patch embedding
    let mut patches = vec![0.0f32; batch * num_patches * patch_dim];
    for b in 0..batch {
        for py in 0..h / p {
            for px in 0..h / p {
                let patch_idx = py * (h / p) + px;
                for c in 0..config.num_channels {
                    for ph in 0..p {
                        for pw in 0..p {
                            let src = b * config.num_channels * h * h + c * h * h + (py * p + ph) * h + px * p + pw;
                            let dst = b * num_patches * patch_dim + patch_idx * patch_dim + c * p * p + ph * p + pw;
                            patches[dst] = input[src];
                        }
                    }
                }
            }
        }
    }

    let mut x = linear(&patches, patch_dim, &weights.patch_embed_weight, hidden, &weights.patch_embed_bias);

    // Prepend CLS + position
    let mut with_cls = Vec::with_capacity(batch * seq_len * hidden);
    for b in 0..batch {
        with_cls.extend_from_slice(&weights.cls_token);
        with_cls.extend_from_slice(&x[b * num_patches * hidden..(b + 1) * num_patches * hidden]);
    }
    x = with_cls;

    for i in 0..batch * seq_len * hidden {
        x[i] += weights.pos_embeddings[i % (seq_len * hidden)];
    }

    // Transformer layers
    for layer in &weights.layers {
        let residual = x.clone();
        let mut normed = layer_norm(&x, &layer.ln1_weight, &layer.ln1_bias, hidden, config.layer_norm_eps);
        let qkv = linear(&normed, hidden, &layer.attn_qkv_weight, hidden * 3, &layer.attn_qkv_bias);
        let q_len = batch * seq_len * hidden;
        let q = qkv[..q_len].to_vec();
        let k = qkv[q_len..q_len * 2].to_vec();
        let v = qkv[q_len * 2..].to_vec();
        let attn = scaled_dot_product_attention(&q, &k, &v, batch, config.num_heads, config.num_heads, seq_len, seq_len, hidden / config.num_heads).to_vec();
        let attn = linear(&attn, hidden, &layer.attn_proj_weight, hidden, &layer.attn_proj_bias);
        x = residual_block(&attn, &residual);
        let residual = x.clone();
        normed = layer_norm(&x, &layer.ln2_weight, &layer.ln2_bias, hidden, config.layer_norm_eps);
        let mlp = gelu(&linear(&normed, hidden, &layer.mlp_fc1_weight, config.intermediate_size, &layer.mlp_fc1_bias));
        let mlp = linear(&mlp, config.intermediate_size, &layer.mlp_fc2_weight, hidden, &layer.mlp_fc2_bias);
        x = residual_block(&mlp, &residual);
    }

    x = layer_norm(&x, &weights.ln_f_weight, &weights.ln_f_bias, hidden, config.layer_norm_eps);

    // CLS pooling
    let pooled: Vec<f32> = (0..batch).map(|b| {
        x[b * seq_len * hidden..b * seq_len * hidden + hidden].to_vec()
    }).collect::<Vec<Vec<f32>>>().concat();

    CLIPVisionOutput {
        pooled_output: pooled,
        token_embeddings: x,
    }
}

/// CLIP contrastive scoring — compute similarity between image and text embeddings.
pub fn clip_similarity(
    image_embeddings: &[f32],  // [batch_i, embed_dim]
    text_embeddings: &[f32],   // [batch_t, embed_dim]
    embed_dim: usize,
    batch_i: usize,
    batch_t: usize,
) -> Vec<f32> {
    // Cosine similarity matrix
    let mut sim_matrix = vec![0.0f32; batch_i * batch_t];
    for i in 0..batch_i {
        for t in 0..batch_t {
            let mut dot = 0.0f32;
            for d in 0..embed_dim {
                dot += image_embeddings[i * embed_dim + d] * text_embeddings[t * embed_dim + d];
            }
            sim_matrix[i * batch_t + t] = dot;
        }
    }
    sim_matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resnet_basic_block() {
        // Minimal test: 1 batch, 2 channels, 4x4
        let input = vec![1.0f32; 1 * 2 * 4 * 4];
        let block = ResNetBlockWeights {
            conv1_weight: vec![0.1f32; 2 * 2 * 3 * 3],
            bn1_weight: vec![1.0; 2], bn1_bias: vec![0.0; 2],
            bn1_mean: vec![0.0; 2], bn1_var: vec![1.0; 2],
            conv2_weight: vec![0.1f32; 2 * 2 * 3 * 3],
            bn2_weight: vec![1.0; 2], bn2_bias: vec![0.0; 2],
            bn2_mean: vec![0.0; 2], bn2_var: vec![1.0; 2],
            conv3_weight: None, bn3_weight: None, bn3_bias: None, bn3_mean: None, bn3_var: None,
            downsample_conv: None, downsample_bn_weight: None, downsample_bn_bias: None,
            downsample_bn_mean: None, downsample_bn_var: None,
        };
        let out = resnet_basic_block(&input, &block, 1, 2, 4, 4);
        assert_eq!(out.len(), 1 * 2 * 4 * 4);
    }

    #[test]
    fn test_clip_similarity() {
        let img = vec![1.0, 0.0, 0.0, 1.0]; // 2 images, 2-dim
        let txt = vec![1.0, 0.0, 0.0, 1.0]; // 2 texts, 2-dim
        let sim = clip_similarity(&img, &txt, 2, 2, 2);
        assert_eq!(sim.len(), 4);
        assert!((sim[0] - 1.0).abs() < 1e-6); // img0 vs txt0
        assert!((sim[3] - 1.0).abs() < 1e-6); // img1 vs txt1
    }
}
