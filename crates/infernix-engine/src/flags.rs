//! Runtime flags for engine optimization techniques.
//!
//! Auto-detected based on hardware and model properties, overridable via CLI/config.
//! Each flag controls whether a specific optimization is active during inference.

use infernix_core::ModelSpec;

/// Runtime flags for engine optimization techniques.
#[derive(Debug, Clone)]
pub struct EngineFlags {
    /// KV cache compression via TurboQuant (Lloyd-Max + bit-packing).
    /// Default: true on Ada+ GPUs.
    pub turboquant: bool,

    /// MoE sparse expert routing + caching (MoE Stackable).
    /// Default: true for MoE models only.
    pub moe_stackable: bool,

    /// Block diffusion speculative decoding (DFlash).
    /// Default: false — unstable, opt-in only.
    pub dflash: bool,

    /// Flash Attention kernels for attention computation.
    /// Default: true.
    pub flash_attention: bool,

    /// Multi-head Latent Attention (MLA) for low-rank KV compression.
    /// Default: true for DeepSeek-architecture models.
    pub mla: bool,

    /// SSD offload for models exceeding VRAM (OLLM).
    /// Default: false unless model size exceeds available VRAM.
    pub ollm: bool,

    /// Number of transformer layers to keep on GPU.
    /// Default: all layers that fit in VRAM.
    pub gpu_layers: usize,

    /// KV cache quantization bit width for TurboQuant.
    /// Default: 4 (balances quality and compression).
    pub kv_quant_bits: u8,
}

impl Default for EngineFlags {
    fn default() -> Self {
        Self {
            turboquant: true,
            moe_stackable: false,
            dflash: false,
            flash_attention: true,
            mla: false,
            ollm: false,
            gpu_layers: 0,
            kv_quant_bits: 4,
        }
    }
}

impl EngineFlags {
    /// Auto-detect optimal flags for the given hardware and model.
    ///
    /// Reads model metadata (architecture, expert count, layer count) and
    /// available VRAM to produce a sensible default configuration.
    pub fn auto_detect(model: &ModelSpec, vram_mb: usize) -> Self {
        // Estimate model size from parameter count (2 bytes/param for Q4_K_M)
        let model_mb = if model.parameter_count > 0 {
            (model.parameter_count as usize * 2) / (1024 * 1024)
        } else {
            // Fallback: estimate from layers * hidden_size
            model.num_layers * model.hidden_size * model.hidden_size * 2 / (1024 * 1024)
        };
        let needs_ollm = model_mb > vram_mb && vram_mb > 0;

        // Detect if model is MoE
        let is_moe = model.is_moe || model.num_experts > 1;

        // Detect if model uses MLA (DeepSeek architecture)
        let uses_mla = model.supports_mla
            || model.architecture.to_lowercase().contains("deepseek");

        // Compute how many layers fit in VRAM (if known)
        let gpu_layers = if vram_mb == 0 {
            // VRAM unknown — put all layers on GPU (user can override)
            model.num_layers
        } else if needs_ollm {
            // Model doesn't fit — put as many layers as VRAM allows
            // Reserve ~20% VRAM for KV cache + activations
            let usable_vram_mb = (vram_mb * 80) / 100;
            if model.num_layers > 0 && model_mb > 0 {
                let per_layer_mb = model_mb / model.num_layers;
                if per_layer_mb > 0 {
                    (usable_vram_mb / per_layer_mb).min(model.num_layers)
                } else {
                    model.num_layers
                }
            } else {
                model.num_layers
            }
        } else {
            // Model fits in VRAM — put all layers on GPU
            model.num_layers
        };

        Self {
            turboquant: true,
            moe_stackable: is_moe,
            dflash: false, // Unstable, opt-in only
            flash_attention: true,
            mla: uses_mla,
            ollm: needs_ollm,
            gpu_layers,
            kv_quant_bits: 4,
        }
    }

    /// Apply CLI/config overrides on top of auto-detected defaults.
    ///
    /// Each field in `overrides` is `Option<T>` — `None` means "keep the
    /// auto-detected value", `Some(v)` means "override with v".
    pub fn apply_overrides(&mut self, overrides: &FlagOverrides) {
        if let Some(v) = overrides.turboquant {
            self.turboquant = v;
        }
        if let Some(v) = overrides.moe_stackable {
            self.moe_stackable = v;
        }
        if let Some(v) = overrides.dflash {
            self.dflash = v;
        }
        if let Some(v) = overrides.flash_attention {
            self.flash_attention = v;
        }
        if let Some(v) = overrides.mla {
            self.mla = v;
        }
        if let Some(v) = overrides.ollm {
            self.ollm = v;
        }
        if let Some(v) = overrides.gpu_layers {
            self.gpu_layers = v;
        }
        if let Some(v) = overrides.kv_quant_bits {
            self.kv_quant_bits = v;
        }
    }

    /// Return a human-readable summary of active flags.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.turboquant {
            parts.push(format!("TurboQuant({}bit)", self.kv_quant_bits));
        }
        if self.moe_stackable {
            parts.push("MoE-Stackable".to_string());
        }
        if self.dflash {
            parts.push("DFlash".to_string());
        }
        if self.flash_attention {
            parts.push("FlashAttn".to_string());
        }
        if self.mla {
            parts.push("MLA".to_string());
        }
        if self.ollm {
            parts.push("OLLM".to_string());
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// Optional overrides from CLI flags or config file.
/// `None` means "use auto-detected default".
#[derive(Debug, Clone, Default)]
pub struct FlagOverrides {
    pub turboquant: Option<bool>,
    pub moe_stackable: Option<bool>,
    pub dflash: Option<bool>,
    pub flash_attention: Option<bool>,
    pub mla: Option<bool>,
    pub ollm: Option<bool>,
    pub gpu_layers: Option<usize>,
    pub kv_quant_bits: Option<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_model(arch: &str, is_moe: bool, num_experts: usize, num_layers: usize) -> ModelSpec {
        ModelSpec {
            architecture: arch.to_string(),
            is_moe,
            num_experts,
            num_layers,
            hidden_size: 896,
            ..Default::default()
        }
    }

    #[test]
    fn test_auto_detect_dense_model() {
        let model = make_model("qwen2", false, 0, 24);
        let flags = EngineFlags::auto_detect(&model, 8192);
        assert!(flags.turboquant);
        assert!(flags.flash_attention);
        assert!(!flags.moe_stackable);
        assert!(!flags.mla);
        assert!(!flags.dflash);
        assert!(!flags.ollm);
    }

    #[test]
    fn test_auto_detect_moe_model() {
        let model = make_model("qwen2_moe", true, 64, 24);
        let flags = EngineFlags::auto_detect(&model, 8192);
        assert!(flags.turboquant);
        assert!(flags.flash_attention);
        assert!(flags.moe_stackable);
        assert!(!flags.dflash);
    }

    #[test]
    fn test_auto_detect_deepseek_model() {
        let model = make_model("deepseek_v2", false, 0, 60);
        let flags = EngineFlags::auto_detect(&model, 8192);
        assert!(flags.mla);
    }

    #[test]
    fn test_auto_detect_ollm_when_oversized() {
        let model = ModelSpec {
            parameter_count: 4_000_000_000, // 4B params = ~8GB at Q4
            num_layers: 32,
            hidden_size: 2048,
            ..Default::default()
        };
        let flags = EngineFlags::auto_detect(&model, 4096); // Only 4GB VRAM
        assert!(flags.ollm);
    }

    #[test]
    fn test_apply_overrides() {
        let model = make_model("qwen2", false, 0, 24);
        let mut flags = EngineFlags::auto_detect(&model, 8192);
        assert!(flags.turboquant);

        let overrides = FlagOverrides {
            turboquant: Some(false),
            dflash: Some(true),
            ..Default::default()
        };
        flags.apply_overrides(&overrides);

        assert!(!flags.turboquant);
        assert!(flags.dflash);
        assert!(flags.flash_attention); // Unchanged
    }

    #[test]
    fn test_summary() {
        let flags = EngineFlags::default();
        let s = flags.summary();
        assert!(s.contains("TurboQuant"));
        assert!(s.contains("FlashAttn"));
    }

    #[test]
    fn test_summary_empty() {
        let flags = EngineFlags {
            turboquant: false,
            moe_stackable: false,
            dflash: false,
            flash_attention: false,
            mla: false,
            ollm: false,
            gpu_layers: 0,
            kv_quant_bits: 4,
        };
        assert_eq!(flags.summary(), "none");
    }
}
