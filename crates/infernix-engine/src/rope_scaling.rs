//! RoPE context extension: linear scaling and YaRN, from GGUF metadata with
//! llama.cpp-compatible overrides (`--rope-scaling`, `--rope-scale`,
//! `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx`,
//! `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-fast`,
//! `--yarn-beta-slow`).
//!
//! YaRN (Peng et al., 2023) changes RoPE in two ways, both reduced here to
//! numbers every RoPE kernel already consumes:
//!
//! - each rotation pair `i` gets a frequency multiplier
//!   `m_i = s + (1 - s) * ramp_i * ext_factor` (`s` = freq_scale = 1/factor),
//!   interpolating low frequencies and leaving high ones alone; kernels that
//!   take per-pair divisors (`rope_freqs`) divide by `ff_i / m_i`;
//! - cos and sin are scaled by a magnitude `mscale`; since Q and K are both
//!   rotated this is `mscale^2` on the attention logits, which the forward
//!   applies to Q (or to the attention scale) instead.
//!
//! Parameter derivation follows llama.cpp `llama_context` (attention-factor
//! cancellation, DeepSeek-V2 `yarn_log_multiplier`); the ramp and correction
//! dims follow ggml `rope_yarn` / `ggml_rope_yarn_corr_dims`. Algorithm only.

use infernix_model::GgufReader;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind { None, Linear, Yarn }

/// Resolved RoPE scaling for one model.
#[derive(Clone, Debug)]
pub struct RopeScaling {
    pub kind: Kind,
    /// Frequency scale (1 / context factor). 1 = no scaling.
    pub freq_scale: f32,
    /// YaRN extrapolation mix (0 = pure linear interpolation).
    pub ext_factor: f32,
    /// Final magnitude on cos/sin (already includes the attention factor).
    pub mscale: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Context the model was trained on, before extension.
    pub n_ctx_orig: usize,
    /// Base override (`--rope-freq-base`), if any.
    pub freq_base: Option<f32>,
}

fn env_f32(k: &str) -> Option<f32> { std::env::var(k).ok().and_then(|v| v.trim().parse().ok()) }

/// YaRN magnitude `0.1 * mscale * ln(scale) + 1` (1 for scale <= 1).
fn get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
}

impl RopeScaling {
    pub fn none() -> Self {
        RopeScaling { kind: Kind::None, freq_scale: 1.0, ext_factor: 0.0, mscale: 1.0,
                      beta_fast: 32.0, beta_slow: 1.0, n_ctx_orig: 0, freq_base: None }
    }

    /// Resolve from GGUF metadata (`<arch>.rope.scaling.*`) and the CLI
    /// overrides (exported as `INX_ROPE_*` / `INX_YARN_*`).
    pub fn from_gguf(gguf: &GgufReader) -> Self {
        let arch = gguf.architecture().to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let meta_type = gguf.get_str(&k("rope.scaling.type")).map(|s| s.to_ascii_lowercase());
        let meta_factor = gguf.get_f32(&k("rope.scaling.factor")).filter(|f| *f > 0.0);
        let n_ctx_train = gguf.context_length();
        let n_ctx_orig_meta = gguf.get_usize(&k("rope.scaling.original_context_length"))
            .filter(|&n| n > 0).unwrap_or(n_ctx_train);
        Self::resolve(
            meta_type.as_deref(), meta_factor, n_ctx_orig_meta,
            gguf.get_f32(&k("rope.scaling.yarn_ext_factor")),
            gguf.get_f32(&k("rope.scaling.yarn_beta_fast")),
            gguf.get_f32(&k("rope.scaling.yarn_beta_slow")),
            gguf.get_f32(&k("rope.scaling.yarn_log_multiplier")).unwrap_or(0.0),
            gguf.get_f32(&k("rope.scaling.attn_factor")).unwrap_or(1.0),
            arch == "deepseek2",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(meta_type: Option<&str>, meta_factor: Option<f32>, n_ctx_orig_meta: usize,
               meta_ext: Option<f32>, meta_beta_fast: Option<f32>, meta_beta_slow: Option<f32>,
               yarn_log_mul: f32, rope_attn_factor: f32, deepseek2: bool) -> Self {
        let cli_type = std::env::var("INX_ROPE_SCALING").ok().map(|s| s.to_ascii_lowercase());
        // With no scaling type anywhere, a --rope-scale / --rope-freq-scale on
        // the command line means linear (llama.cpp's default type); a factor
        // in the metadata alone does not.
        let cli_scale = env_f32("INX_ROPE_FREQ_SCALE").or(env_f32("INX_ROPE_SCALE")).is_some_and(|s| s > 0.0);
        let kind = match cli_type.as_deref().or(meta_type) {
            Some("yarn") => Kind::Yarn,
            Some("linear") => Kind::Linear,
            None if cli_scale => Kind::Linear,
            _ => Kind::None,
        };
        // --rope-freq-scale wins over --rope-scale (llama.cpp: scale = 1/N).
        let freq_scale = env_f32("INX_ROPE_FREQ_SCALE").filter(|s| *s > 0.0)
            .or_else(|| env_f32("INX_ROPE_SCALE").filter(|s| *s > 0.0).map(|f| 1.0 / f))
            .or_else(|| meta_factor.map(|f| 1.0 / f))
            .unwrap_or(1.0);
        let freq_scale = if kind == Kind::None { 1.0 } else { freq_scale };
        let ext_factor = env_f32("INX_YARN_EXT_FACTOR").filter(|e| *e >= 0.0).or(meta_ext.filter(|e| *e >= 0.0))
            .unwrap_or(if kind == Kind::Yarn { 1.0 } else { 0.0 });
        let beta_fast = env_f32("INX_YARN_BETA_FAST").or(meta_beta_fast).unwrap_or(32.0);
        let beta_slow = env_f32("INX_YARN_BETA_SLOW").or(meta_beta_slow).unwrap_or(1.0);
        let n_ctx_orig = std::env::var("INX_YARN_ORIG_CTX").ok().and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0).unwrap_or(n_ctx_orig_meta);

        // Final magnitude on cos/sin. llama.cpp sets attn_factor so that, after
        // rope_yarn multiplies it by (1 + 0.1 ln(1/freq_scale)), the result is
        // get_mscale(factor[, mscale]) * rope.scaling.attn_factor.
        let mscale = if let Some(a) = env_f32("INX_YARN_ATTN_FACTOR").filter(|a| *a > 0.0) {
            a
        } else if ext_factor != 0.0 {
            let factor = 1.0 / freq_scale;
            let m = if yarn_log_mul != 0.0 {
                let mscale_all = yarn_log_mul;
                let ms = if deepseek2 && mscale_all != 1.0 { mscale_all } else { 1.0 };
                get_mscale(factor, ms) / get_mscale(factor, mscale_all)
            } else {
                get_mscale(factor, 1.0)
            };
            m * rope_attn_factor
        } else {
            rope_attn_factor
        };
        let freq_base = env_f32("INX_ROPE_FREQ_BASE").filter(|b| *b > 0.0);
        RopeScaling { kind, freq_scale, ext_factor, mscale, beta_fast, beta_slow, n_ctx_orig, freq_base }
    }

    /// Whether this changes RoPE at all (frequencies or magnitude).
    pub fn active(&self) -> bool { self.freq_scale != 1.0 || self.mscale != 1.0 }

    /// The base to use: the override, else the model's.
    pub fn base(&self, model_base: f32) -> f32 { self.freq_base.unwrap_or(model_base) }

    /// Per-pair frequency multipliers `m_i` for a RoPE over `n_rot` dims with
    /// base `base` (`n_rot / 2` values). theta_i(pos) = pos * base^(-2i/n_rot) * m_i.
    pub fn pair_multipliers(&self, n_rot: usize, base: f32) -> Vec<f32> {
        let half = n_rot / 2;
        let s = self.freq_scale;
        if self.ext_factor == 0.0 || s == 1.0 {
            return vec![s; half];
        }
        // ggml_rope_yarn_corr_dims
        let n_ctx = self.n_ctx_orig.max(1) as f32;
        let corr = |n_rot_turns: f32| n_rot as f32 * (n_ctx / (n_rot_turns * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * base.ln());
        let low = corr(self.beta_fast).floor().max(0.0);
        let high = corr(self.beta_slow).ceil().min(n_rot as f32 - 1.0);
        (0..half).map(|i| {
            // rope_yarn_ramp(low, high, i0 = 2i): i0/2 - low over the band.
            let y = (i as f32 - low) / (high - low).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * self.ext_factor;
            s * (1.0 - mix) + mix
        }).collect()
    }

    /// Factor on the attention logits (Q and K both carry `mscale`).
    pub fn logit_scale(&self) -> f32 { self.mscale * self.mscale }

    /// One line for the load log.
    pub fn describe(&self) -> String {
        match self.kind {
            Kind::None if self.freq_base.is_none() => "none".into(),
            Kind::None => format!("base {:.0}", self.freq_base.unwrap()),
            Kind::Linear => format!("linear x{:.2}", 1.0 / self.freq_scale),
            Kind::Yarn => format!("YaRN x{:.2} (orig ctx {}, ext {:.2}, beta {}/{}, mscale {:.4})",
                1.0 / self.freq_scale, self.n_ctx_orig, self.ext_factor, self.beta_fast, self.beta_slow, self.mscale),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent reference: Hugging Face `_compute_yarn_parameters`
    /// (inv_freq blend + attention factor), written out in f64.
    fn hf_yarn(dim: usize, base: f64, factor: f64, orig: f64, beta_fast: f64, beta_slow: f64) -> (Vec<f64>, f64) {
        let corr_dim = |rot: f64| (dim as f64 * (orig / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
        let low = corr_dim(beta_fast).floor().max(0.0);
        let high = corr_dim(beta_slow).ceil().min(dim as f64 - 1.0);
        let (lo, mut hi) = (low, high);
        if lo == hi { hi += 0.001; }
        let half = dim / 2;
        let mut out = Vec::new();
        for j in 0..half {
            let pos_freq = base.powf(2.0 * j as f64 / dim as f64);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (factor * pos_freq);
            let ramp = ((j as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            let inv = interp * (1.0 - extrap_factor) + extrap * extrap_factor;
            out.push(inv / extrap); // multiplier on the unscaled frequency
        }
        (out, 0.1 * factor.ln() + 1.0)
    }

    #[test]
    fn yarn_matches_hf_reference() {
        // Qwen3 1M recipe: factor 4 over 262144, base 1e7, partial rotary 64;
        // and a Llama-style full rotary.
        for &(n_rot, base, factor, orig) in &[(64usize, 1.0e7f32, 4.0f32, 262_144usize),
                                               (128, 500_000.0, 8.0, 8192),
                                               (128, 10_000.0, 2.0, 4096)] {
            let r = RopeScaling::resolve(Some("yarn"), Some(factor), orig, None, None, None, 0.0, 1.0, false);
            let m = r.pair_multipliers(n_rot, base);
            let (hf, att) = hf_yarn(n_rot, base as f64, factor as f64, orig as f64, 32.0, 1.0);
            for (i, (a, b)) in m.iter().zip(&hf).enumerate() {
                assert!((*a as f64 - b).abs() < 1e-5, "n_rot {n_rot} pair {i}: {a} vs {b}");
            }
            assert!((r.mscale as f64 - att).abs() < 1e-6, "mscale {} vs {att}", r.mscale);
            // High frequencies untouched, low ones fully interpolated.
            assert!((m[0] - 1.0).abs() < 1e-6);
            assert!((m[n_rot / 2 - 1] - 1.0 / factor).abs() < 1e-6);
        }
    }

    #[test]
    fn linear_and_none() {
        let r = RopeScaling::resolve(Some("linear"), Some(2.0), 4096, None, None, None, 0.0, 1.0, false);
        assert_eq!(r.pair_multipliers(8, 10000.0), vec![0.5; 4]);
        assert_eq!(r.mscale, 1.0);
        let n = RopeScaling::resolve(None, Some(4.0), 4096, None, None, None, 0.0, 1.0, false);
        assert!(!n.active());
    }

    #[test]
    fn deepseek_log_mul_cancels() {
        // DeepSeek-V2: mscale == mscale_all_dim -> attention factor 1.
        let r = RopeScaling::resolve(Some("yarn"), Some(40.0), 4096, None, None, None, 0.707, 1.0, true);
        assert!((r.mscale - 1.0).abs() < 1e-6, "{}", r.mscale);
    }
}
