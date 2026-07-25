// Unified Model Runtime - From llama.cpp's graph-based execution + ArchVariant system

use std::collections::HashMap;

/// Architecture identifier
pub type ArchId = String;

/// Model hyperparameters
#[derive(Clone, Debug)]
pub struct Hparams {
    pub n_vocab: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_layer: u32,
    pub n_ff: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_embd_head_k: u32,
    pub n_embd_head_v: u32,
    pub n_embd_gqa: u32,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub sliding_window: u32,
    pub max_seq_len: u32,
}

impl Default for Hparams {
    fn default() -> Self {
        Self {
            n_vocab: 32000,
            n_embd: 4096,
            n_head: 32,
            n_head_kv: 32,
            n_layer: 32,
            n_ff: 11008,
            n_expert: 0,
            n_expert_used: 0,
            n_embd_head_k: 128,
            n_embd_head_v: 128,
            n_embd_gqa: 4096,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            sliding_window: 0,
            max_seq_len: 2048,
        }
    }
}

/// Architecture variant flags (from llama.cpp ArchVariant)
#[derive(Clone, Debug)]
pub struct ArchVariant {
    pub arch: ArchId,
    pub moe_normalize_weights: bool,
    pub moe_expert_weights_scale: f32,
    pub qk_norm_per_head: bool,
    pub qk_norm_post_rope: bool,
    pub embed_scale: f32,
    pub sandwich_norm: [bool; 2],
    pub attn_softcap: [f32; 2],
    pub is_recr_per_layer: Vec<bool>,
    pub head_dim_override: Option<u32>,
}

impl Default for ArchVariant {
    fn default() -> Self {
        Self {
            arch: "llama".to_string(),
            moe_normalize_weights: false,
            moe_expert_weights_scale: 1.0,
            qk_norm_per_head: false,
            qk_norm_post_rope: false,
            embed_scale: 1.0,
            sandwich_norm: [false; 2],
            attn_softcap: [0.0; 2],
            is_recr_per_layer: Vec::new(),
            head_dim_override: None,
        }
    }
}

impl ArchVariant {
    pub fn from_arch(arch: &str, hparams: &Hparams) -> Self {
        match arch {
            "llama" | "llama2" | "llama3" => Self {
                arch: arch.to_string(),
                ..Default::default()
            },
            "mistral" | "mistral3" => Self {
                arch: arch.to_string(),
                sliding_window: hparams.sliding_window,
                ..Default::default()
            },
            "qwen2" | "qwen2.5" => Self {
                arch: arch.to_string(),
                ..Default::default()
            },
            "gemma2" => Self {
                arch: arch.to_string(),
                embed_scale: hparams.n_embd as f32,
                sandwich_norm: [true, true],
                attn_softcap: [50.0, 50.0],
                ..Default::default()
            },
            "gemma3" => Self {
                arch: arch.to_string(),
                embed_scale: hparams.n_embd as f32,
                sandwich_norm: [true, true],
                attn_softcap: [50.0, 50.0],
                sliding_window: hparams.sliding_window,
                ..Default::default()
            },
            "mixtral" | "olmoe" | "qwen2moe" | "qwen3moe" => Self {
                arch: arch.to_string(),
                moe_normalize_weights: arch != "olmoe",
                ..Default::default()
            },
            "deepseek2" | "deepseek3" => Self {
                arch: arch.to_string(),
                moe_normalize_weights: true,
                moe_expert_weights_scale: 1.0,
                qk_norm_per_head: false,
                qk_norm_post_rope: true,
                ..Default::default()
            },
            "phi3" => Self {
                arch: arch.to_string(),
                ..Default::default()
            },
            _ => Self {
                arch: arch.to_string(),
                ..Default::default()
            },
        }
    }
}

/// Quantization format
#[derive(Clone, Debug, PartialEq)]
pub enum QuantFormat {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
}

impl QuantFormat {
    pub fn bits_per_weight(&self) -> f32 {
        match self {
            Self::F32 => 32.0,
            Self::F16 | Self::Bf16 => 16.0,
            Self::Q8_0 | Self::Q8_K => 8.0,
            Self::Q6_K => 6.0,
            Self::Q5_0 | Self::Q5_1 | Self::Q5_K => 5.0,
            Self::Q4_0 | Self::Q4_1 | Self::Q4_K => 4.0,
            Self::Q3_K => 3.0,
            Self::Q2_K => 2.0,
            Self::Iq4Nl | Self::Iq4Xs => 4.0,
            Self::Iq3Xxs | Self::Iq3S => 3.0,
            Self::Iq2Xxs | Self::Iq2Xs | Self::Iq2S => 2.0,
            Self::Iq1S | Self::Iq1M => 1.0,
            Self::Tq1_0 => 1.0,
            Self::Tq2_0 => 2.0,
            Self::Mxfp4 | Self::Nvfp4 => 4.0,
        }
    }
}

/// Layer type
#[derive(Clone, Debug)]
pub enum LayerType {
    Transformer,
    Moe {
        num_experts: u32,
        top_k: u32,
    },
    Recurrent {
        state_dim: u32,
    },
}

/// Model layer
#[derive(Clone, Debug)]
pub struct Layer {
    pub layer_type: LayerType,
    pub attention_type: crate::attention::AttentionType,
    pub has_rms_norm: bool,
    pub has_qkv_norm: bool,
    pub has_ffn_gate: bool,
    pub has_ffn_up: bool,
    pub has_ffn_down: bool,
}

/// Model weights
pub struct ModelWeights {
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub layers: Vec<LayerWeights>,
}

pub struct LayerWeights {
    pub attention_q: Vec<f32>,
    pub attention_k: Vec<f32>,
    pub attention_v: Vec<f32>,
    pub attention_output: Vec<f32>,
    pub ffn_gate: Option<Vec<f32>>,
    pub ffn_up: Option<Vec<f32>>,
    pub ffn_down: Option<Vec<f32>>,
    pub rms_norm_att: Option<Vec<f32>>,
    pub rms_norm_ffn: Option<Vec<f32>>,
    pub rms_norm_post_att: Option<Vec<f32>>,
    pub rms_norm_post_ffn: Option<Vec<f32>>,
    // MoE
    pub moe_gate_inp: Option<Vec<f32>>,
    pub moe_gate_exps: Option<Vec<f32>>,
    pub moe_up_exps: Option<Vec<f32>>,
    pub moe_down_exps: Option<Vec<f32>>,
    // MLA
    pub attn_q_a: Option<Vec<f32>>,
    pub attn_q_b: Option<Vec<f32>>,
    pub attn_kv_a_mqa: Option<Vec<f32>>,
    pub attn_kv_a_norm: Option<Vec<f32>>,
    pub wk_b: Option<Vec<f32>>,
    pub wv_b: Option<Vec<f32>>,
}

/// Unified model runtime
pub struct UnifiedModelRuntime {
    pub arch: ArchId,
    pub hparams: Hparams,
    pub arch_variant: ArchVariant,
    pub weights: Option<ModelWeights>,
    pub quant_format: QuantFormat,
}

impl UnifiedModelRuntime {
    pub fn new(arch: &str, hparams: Hparams) -> Self {
        let arch_variant = ArchVariant::from_arch(arch, &hparams);
        Self {
            arch: arch.to_string(),
            hparams,
            arch_variant,
            weights: None,
            quant_format: QuantFormat::F16,
        }
    }

    pub fn architecture(&self) -> &str {
        &self.arch
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hparams
    }

    pub fn arch_variant(&self) -> &ArchVariant {
        &self.arch_variant
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arch_variant_llama() {
        let hparams = Hparams::default();
        let variant = ArchVariant::from_arch("llama", &hparams);
        assert_eq!(variant.arch, "llama");
        assert!(!variant.moe_normalize_weights);
    }

    #[test]
    fn test_arch_variant_mixtral() {
        let hparams = Hparams::default();
        let variant = ArchVariant::from_arch("mixtral", &hparams);
        assert_eq!(variant.arch, "mixtral");
        assert!(variant.moe_normalize_weights);
    }

    #[test]
    fn test_quant_format_bits() {
        assert_eq!(QuantFormat::F32.bits_per_weight(), 32.0);
        assert_eq!(QuantFormat::F16.bits_per_weight(), 16.0);
        assert_eq!(QuantFormat::Q4_K.bits_per_weight(), 4.0);
        assert_eq!(QuantFormat::Q8_0.bits_per_weight(), 8.0);
    }

    #[test]
    fn test_model_runtime() {
        let hparams = Hparams::default();
        let runtime = UnifiedModelRuntime::new("llama", hparams);
        assert_eq!(runtime.architecture(), "llama");
    }
}
