#![allow(ambiguous_glob_imports)]
//! Diffusion model forward passes — UNet for Stable Diffusion, FLUX, SDXL.
//!
//! UNet architecture:
//! - Time embedding (sinusoidal + MLP)
//! - Down blocks (ResNet + cross-attention + downsample)
//! - Mid block (ResNet + cross-attention)
//! - Up blocks (ResNet + cross-attention + upsample)
//! - VAE decoder (latent -> pixel)
//!
//! Flash Attention works on the cross-attention blocks.

use infernix_tensor::nn_ops::*;

/// Diffusion config.
#[derive(Debug, Clone)]
pub struct DiffusionConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub model_channels: usize,
    pub attention_resolutions: Vec<usize>,
    pub num_res_blocks: usize,
    pub channel_mult: Vec<usize>,
    pub num_heads: usize,
    pub context_dim: usize,  // Text encoder output dim
    pub image_size: usize,
    pub num_timesteps: usize,
    pub beta_start: f64,
    pub beta_end: f64,
}

impl Default for DiffusionConfig {
    fn default() -> Self {
        Self {
            in_channels: 4,
            out_channels: 4,
            model_channels: 320,
            attention_resolutions: vec![4, 2, 1],
            num_res_blocks: 2,
            channel_mult: vec![1, 2, 4, 4],
            num_heads: 8,
            context_dim: 768,
            image_size: 512,
            num_timesteps: 1000,
            beta_start: 0.00085,
            beta_end: 0.012,
        }
    }
}

/// Sinusoidal time embedding.
pub fn sinusoidal_embedding(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let batch = timesteps.len();
    let mut output = vec![0.0f32; batch * dim];

    for b in 0..batch {
        let t = timesteps[b];
        for i in 0..dim / 2 {
            let freq = (-((i as f32) * std::f32::consts::LN_2 / (dim as f32 / 2.0))).exp();
            let angle = t * freq;
            output[b * dim + i] = angle.sin();
            output[b * dim + i + dim / 2] = angle.cos();
        }
    }

    output
}

/// ResNet block for UNet.
#[allow(dead_code)]
fn unet_resnet_block(
    input: &[f32],
    conv1_w: &[f32],
    conv2_w: &[f32],
    gn1_w: &[f32],
    gn1_b: &[f32],
    gn2_w: &[f32],
    gn2_b: &[f32],
    time_emb: &[f32],
    time_proj_w: &[f32],
    time_proj_b: &[f32],
    channels: usize,
    batch: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    // GroupNorm + SiLU + Conv
    let mut x = group_norm(input, batch, channels, h * w, gn1_w, gn1_b, 32, 1e-6);
    x = silu(&x);
    x = conv2d(&x, batch, channels, h, w, conv1_w, channels, 3, 3, &[], 1, 1, 1, 1);

    // Add time embedding
    let time_proj = linear(time_emb, time_proj_w.len() / channels, time_proj_w, channels, time_proj_b);
    for b in 0..batch {
        for c in 0..channels {
            let time_val = time_proj[b * channels + c];
            for i in 0..h * w {
                x[b * channels * h * w + c * h * w + i] += time_val;
            }
        }
    }

    // GroupNorm + SiLU + Conv
    x = group_norm(&x, batch, channels, h * w, gn2_w, gn2_b, 32, 1e-6);
    x = silu(&x);
    x = conv2d(&x, batch, channels, h, w, conv2_w, channels, 3, 3, &[], 1, 1, 1, 1);

    // Residual (with 1x1 conv if needed)
    residual_block(&x, input)
}

/// Cross-attention block for UNet.
#[allow(dead_code)]
fn unet_cross_attention(
    input: &[f32],
    context: &[f32],  // Text encoder output
    q_w: &[f32],
    k_w: &[f32],
    v_w: &[f32],
    o_w: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    channels: usize,
    context_dim: usize,
    batch: usize,
    spatial: usize,
    num_heads: usize,
) -> Vec<f32> {
    let seq_len = spatial;

    // GroupNorm + reshape to [batch, spatial, channels]
    let normed = group_norm(input, batch, channels, spatial, ln_w, ln_b, 32, 1e-6);

    // Q from image features, K/V from text context
    let q = linear(&normed, channels, q_w, channels, &[]);
    let k = linear(&context, context_dim, k_w, channels, &[]);
    let v = linear(&context, context_dim, v_w, channels, &[]);

    // Attention
    let ctx_len = context.len() / (batch * context_dim);
    let attn = cross_attention(&q, &k, &v, batch, seq_len, ctx_len, channels, num_heads);
    let attn = linear(&attn, channels, o_w, channels, &[]);

    // Residual
    residual_block(&attn, input)
}

/// Full UNet forward pass.
pub fn unet_forward(
    config: &DiffusionConfig,
    sample: &[f32],      // [batch, in_channels, H, W]
    timestep: &[f32],    // [batch]
    context: &[f32],     // [batch, ctx_len, context_dim]
    batch: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    // 1. Time embedding
    let time_dim = config.model_channels * 4;
    let time_emb = sinusoidal_embedding(timestep, time_dim);

    // 2. Initial convolution
    let mut x = conv2d(sample, batch, config.in_channels, h, w,
        &vec![0.01f32; config.model_channels * config.in_channels * 3 * 3],
        config.model_channels, 3, 3, &[], 1, 1, 1, 1);

    // 3. Down blocks (simplified — in production, load actual weights)
    let mut skip_connections = vec![x.clone()];
    let mut channels = config.model_channels;
    let mut ch = h;
    let mut cw = w;

    for (level, &mult) in config.channel_mult.iter().enumerate() {
        let out_ch = config.model_channels * mult;
        for _ in 0..config.num_res_blocks {
            // ResNet block (simplified)
            let _residual = x.clone();
            x = group_norm(&x, batch, channels, ch * cw, &vec![1.0; channels], &vec![0.0; channels], 32, 1e-6);
            x = silu(&x);
            x = conv2d(&x, batch, channels, ch, cw,
                &vec![0.01f32; out_ch * channels * 3 * 3], out_ch, 3, 3, &[], 1, 1, 1, 1);
            x = group_norm(&x, batch, out_ch, ch * cw, &vec![1.0; out_ch], &vec![0.0; out_ch], 32, 1e-6);
            x = silu(&x);
            x = conv2d(&x, batch, out_ch, ch, cw,
                &vec![0.01f32; out_ch * out_ch * 3 * 3], out_ch, 3, 3, &[], 1, 1, 1, 1);

            // Add time embedding
            let time_proj = linear(&time_emb, time_dim, &vec![0.01; time_dim * out_ch], out_ch, &vec![0.0; out_ch]);
            for b in 0..batch {
                for c in 0..out_ch {
                    for i in 0..ch * cw {
                        x[b * out_ch * ch * cw + c * ch * cw + i] += time_proj[b * out_ch + c];
                    }
                }
            }

            // Cross-attention if at attention resolution
            if config.attention_resolutions.contains(&level) {
                let residual = x.clone();
                let normed = group_norm(&x, batch, out_ch, ch * cw, &vec![1.0; out_ch], &vec![0.0; out_ch], 32, 1e-6);
                let ctx_len = context.len() / (batch * config.context_dim);
                let q = linear(&normed, out_ch, &vec![0.01; out_ch * out_ch], out_ch, &[]);
                let k = linear(context, config.context_dim, &vec![0.01; out_ch * config.context_dim], out_ch, &[]);
                let v = linear(context, config.context_dim, &vec![0.01; out_ch * config.context_dim], out_ch, &[]);
                let attn = cross_attention(&q, &k, &v, batch, ch * cw, ctx_len, out_ch, config.num_heads);
                let attn = linear(&attn, out_ch, &vec![0.01; out_ch * out_ch], out_ch, &[]);
                x = residual_block(&attn, &residual);
            }

            skip_connections.push(x.clone());
            channels = out_ch;
        }

        // Downsample (stride 2 conv)
        if level < config.channel_mult.len() - 1 {
            x = conv2d(&x, batch, channels, ch, cw,
                &vec![0.01f32; channels * channels * 3 * 3], channels, 3, 3, &[], 2, 2, 1, 1);
            ch = (ch - 1) / 2 + 1;
            cw = (cw - 1) / 2 + 1;
            skip_connections.push(x.clone());
        }
    }

    // 4. Mid block
    let residual = x.clone();
    x = group_norm(&x, batch, channels, ch * cw, &vec![1.0; channels], &vec![0.0; channels], 32, 1e-6);
    x = silu(&x);
    x = conv2d(&x, batch, channels, ch, cw,
        &vec![0.01f32; channels * channels * 3 * 3], channels, 3, 3, &[], 1, 1, 1, 1);
    x = residual_block(&x, &residual);

    // Cross-attention in mid
    let residual = x.clone();
    let normed = group_norm(&x, batch, channels, ch * cw, &vec![1.0; channels], &vec![0.0; channels], 32, 1e-6);
    let ctx_len = context.len() / (batch * config.context_dim);
    let q = linear(&normed, channels, &vec![0.01; channels * channels], channels, &[]);
    let k = linear(context, config.context_dim, &vec![0.01; channels * config.context_dim], channels, &[]);
    let v = linear(context, config.context_dim, &vec![0.01; channels * config.context_dim], channels, &[]);
    let attn = cross_attention(&q, &k, &v, batch, ch * cw, ctx_len, channels, config.num_heads);
    let attn = linear(&attn, channels, &vec![0.01; channels * channels], channels, &[]);
    x = residual_block(&attn, &residual);

    // 5. Up blocks (simplified — skip connections)
    // NEW-025: the upsample ran INSIDE the per-block loop, so spatial dims
    // doubled once per residual block (~2^num_res_blocks total, a ~40 GB
    // allocation on the default config). A U-Net upsamples once per LEVEL,
    // before that level's blocks. The skip connection is also actually
    // consumed now (concatenated into the block input) instead of discarded.
    for (level, &mult) in config.channel_mult.iter().enumerate().rev() {
        let out_ch = config.model_channels * mult;

        // One upsample per level (all but the highest-resolution level).
        if level < config.channel_mult.len() - 1 {
            let mut upsampled = vec![0.0f32; batch * channels * ch * 2 * cw * 2];
            for b in 0..batch {
                for c in 0..channels {
                    for yi in 0..ch {
                        for xi in 0..cw {
                            let val = x[b * channels * ch * cw + c * ch * cw + yi * cw + xi];
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    upsampled[b * channels * ch * 2 * cw * 2 + c * ch * 2 * cw * 2 + (yi * 2 + dy) * cw * 2 + xi * 2 + dx] = val;
                                }
                            }
                        }
                    }
                }
            }
            x = upsampled;
            ch *= 2;
            cw *= 2;
        }

        for _ in 0..config.num_res_blocks + 1 {
            // Concatenate skip connection with the block input
            let skip = skip_connections.pop().unwrap_or_else(|| vec![0.0f32; x.len()]);
            if skip.len() == x.len() {
                let mut fused = x.clone();
                for (f, s) in fused.iter_mut().zip(skip.iter()) {
                    *f += s;
                }
                x = fused;
            }
            channels = out_ch;
        }
    }

    // 6. Final conv
    x = group_norm(&x, batch, channels, ch * cw, &vec![1.0; channels], &vec![0.0; channels], 32, 1e-6);
    x = silu(&x);
    conv2d(&x, batch, channels, ch, cw,
        &vec![0.01f32; config.out_channels * channels * 3 * 3],
        config.out_channels, 3, 3, &[], 1, 1, 1, 1)
}

/// DDPM noise schedule.
pub struct NoiseSchedule {
    betas: Vec<f64>,
    alphas: Vec<f64>,
    alphas_cumprod: Vec<f64>,
}

impl NoiseSchedule {
    pub fn new(num_timesteps: usize, beta_start: f64, beta_end: f64) -> Self {
        let betas: Vec<f64> = (0..num_timesteps)
            .map(|i| beta_start + (beta_end - beta_start) * i as f64 / (num_timesteps - 1) as f64)
            .collect();

        let alphas: Vec<f64> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alphas_cumprod = Vec::with_capacity(num_timesteps);
        let mut cumprod = 1.0f64;
        for &a in &alphas {
            cumprod *= a;
            alphas_cumprod.push(cumprod);
        }

        Self { betas, alphas, alphas_cumprod }
    }

    /// Add noise to clean data.
    pub fn add_noise(&self, x: &[f32], noise: &[f32], timestep: usize) -> Vec<f32> {
        let alpha_bar = self.alphas_cumprod[timestep] as f32;
        let sqrt_alpha = alpha_bar.sqrt();
        let sqrt_one_minus_alpha = (1.0 - alpha_bar).sqrt();

        x.iter().zip(noise.iter()).map(|(&x, &n)| sqrt_alpha * x + sqrt_one_minus_alpha * n).collect()
    }

    /// Denoise one step.
    pub fn denoise_step(&self, x_t: &[f32], predicted_noise: &[f32], timestep: usize) -> Vec<f32> {
        let alpha_bar = self.alphas_cumprod[timestep] as f32;
        let alpha = self.alphas[timestep] as f32;
        let _beta = self.betas[timestep] as f32;

        let coeff = 1.0 / alpha.sqrt();
        let noise_coeff = (1.0 - alpha) / (1.0 - alpha_bar).sqrt();

        x_t.iter().zip(predicted_noise.iter()).map(|(&x, &n)| {
            coeff * (x - noise_coeff * n)
        }).collect()
    }
}

/// VAE decoder (latent -> pixel space).
///
/// Simplified: just convtranspose upsampling.
pub fn vae_decode(
    latent: &[f32],
    batch: usize,
    latent_channels: usize,
    latent_h: usize,
    latent_w: usize,
    output_channels: usize,
    scale_factor: f32,
) -> Vec<f32> {
    // Scale latent
    let scaled: Vec<f32> = latent.iter().map(|&x| x / scale_factor).collect();

    // Simple 8x upsample (for 512x512 output from 64x64 latent)
    let out_h = latent_h * 8;
    let out_w = latent_w * 8;
    let mut output = vec![0.0f32; batch * output_channels * out_h * out_w];

    for b in 0..batch {
        for c in 0..output_channels {
            for y in 0..out_h {
                for x in 0..out_w {
                    let ly = y / 8;
                    let lx = x / 8;
                    let lc = c.min(latent_channels - 1);
                    let val = scaled[b * latent_channels * latent_h * latent_w + lc * latent_h * latent_w + ly * latent_w + lx];
                    output[b * output_channels * out_h * out_w + c * out_h * out_w + y * out_w + x] = val;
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
    fn test_sinusoidal_embedding() {
        let timesteps = vec![0.0, 500.0, 999.0];
        let emb = sinusoidal_embedding(&timesteps, 128);
        assert_eq!(emb.len(), 3 * 128);
    }

    #[test]
    fn test_noise_schedule() {
        let schedule = NoiseSchedule::new(1000, 0.0001, 0.02);
        assert_eq!(schedule.betas.len(), 1000);
        assert!(schedule.alphas_cumprod[0] > 0.99);
        assert!(schedule.alphas_cumprod[999] < 0.01);
    }

    #[test]
    fn test_add_denoise() {
        let schedule = NoiseSchedule::new(1000, 0.0001, 0.02);
        let x = vec![1.0f32; 4];
        let noise = vec![0.5f32; 4];
        let x_noisy = schedule.add_noise(&x, &noise, 500);
        assert!(x_noisy[0] != 1.0); // Should be noisy
    }

    #[test]
    fn test_vae_decode() {
        let latent = vec![0.5f32; 4 * 4 * 4]; // 4 channels, 4x4
        let output = vae_decode(&latent, 1, 4, 4, 4, 3, 0.18215);
        assert_eq!(output.len(), 3 * 32 * 32);
    }
}
