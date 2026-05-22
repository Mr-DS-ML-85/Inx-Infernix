//! Model registry — auto-detect architecture from config.json and dispatch to correct forward pass.
//!
//! Supports all major model families:
//! - Decoder-only: Llama, Mistral, Qwen, Phi, Gemma, DeepSeek, Yi, etc.
//! - Encoder-only: BERT, RoBERTa, DeBERTa, etc.
//! - Encoder-decoder: T5, BART, Flan-T5, etc.
//! - Vision: ResNet, ViT, CLIP, SigLIP, etc.
//! - Vision-language: LLaVA, Gemma3, Qwen-VL, etc.
//! - Diffusion: Stable Diffusion, FLUX, SDXL, etc.
//! - Audio: Whisper, MusicGen, AudioLDM, etc.
//! - Embeddings: all-MiniLM, E5, BGE, etc.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use infernix_core::error::{InfernixError, Result};

/// Model architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArch {
    // ── Decoder-only (autoregressive LLMs) ──
    Llama,
    Mistral,
    Qwen2,
    Qwen3,
    Qwen3Next,
    Phi3,
    Phi4,
    Gemma2,
    Gemma3,
    DeepSeekV2,
    DeepSeekV3,
    Yi,
    InternLm2,
    CommandR,
    Olmo2,
    StableLm,
    Openelm,
    Falcon,
    Starcoder2,
    Codellama,

    // ── Encoder-only ──
    Bert,
    Roberta,
    Deberta,
    Albert,
    Electra,
    NomicBert,

    // ── Encoder-decoder ──
    T5,
    FlanT5,
    Bart,
    Marian,
    MBart,
    UL2,

    // ── Vision ──
    ResNet,
    Vit,
    Clip,
    Siglip,
    DinoV2,
    Sam,
    Yolo,
    Swin,

    // ── Vision-language ──
    Llava,
    LlavaNext,
    Qwen2Vl,
    Gemma3Vlm,
    InternVl,
    CogVlm,
    Phi3Vision,
    MiniCpmV,

    // ── Diffusion ──
    StableDiffusion,
    StableDiffusionXL,
    Flux,
    Sd3,
    DiT,
    PixArt,
    HunyuanDiT,

    // ── Video ──
    LtxVideo,
    CogVideoX,
    Wan21,
    HunyuanVideo,
    AnimateDiff,

    // ── Audio ──
    Whisper,
    MusicGen,
    AudioLDM,
    Bark,
    VallE,

    // ── TTS ──
    FishSpeech,
    CosyVoice,
    MeloTTS,
    Chatterbox,
    XTTS,

    // ── Embeddings ──
    AllMiniLM,
    E5,
    BGE,
    NomicEmbed,
    GTE,

    // ── Classical ML ──
    XGBoost,
    LightGBM,
    SklearnTree,
    SklearnLinear,

    // ── Unknown ──
    Unknown,
}

/// Model type for routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelType {
    Decoder,
    Encoder,
    EncoderDecoder,
    Vision,
    VisionLanguage,
    Diffusion,
    Video,
    Audio,
    TTS,
    Embedding,
    ClassicalML,
}

/// Model config parsed from config.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Architecture name (e.g., "LlamaForCausalLM")
    pub architectures: Vec<String>,
    /// Model type (e.g., "llama")
    pub model_type: String,
    /// Hidden size
    pub hidden_size: usize,
    /// Number of layers
    pub num_hidden_layers: usize,
    /// Number of attention heads
    pub num_attention_heads: usize,
    /// Number of KV heads (for GQA)
    pub num_key_value_heads: usize,
    /// Intermediate size (FFN)
    pub intermediate_size: usize,
    /// Vocabulary size
    pub vocab_size: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Max position embeddings
    pub max_position_embeddings: usize,
    /// RMS norm epsilon
    pub rms_norm_eps: f64,
    /// Rope theta
    pub rope_theta: f64,
    /// Tie word embeddings
    pub tie_word_embeddings: bool,
    /// Quantization config
    pub quantization_config: Option<serde_json::Value>,
    /// MoE config
    pub num_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub n_shared_experts: Option<usize>,
    /// Vision config
    pub vision_config: Option<serde_json::Value>,
    /// Audio config
    pub audio_config: Option<serde_json::Value>,
    /// Text config (for encoder-decoder)
    pub text_config: Option<serde_json::Value>,
    /// Decoder config (for encoder-decoder)
    pub decoder_config: Option<serde_json::Value>,
    /// UNet config (for diffusion)
    pub unet_config: Option<serde_json::Value>,
    /// VAE config (for diffusion)
    pub vae_config: Option<serde_json::Value>,
    /// Raw JSON for any extra fields
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl ModelConfig {
    /// Parse config.json from a model directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let data = std::fs::read_to_string(&config_path)
            .map_err(|e| InfernixError::IoError(e))?;
        serde_json::from_str(&data)
            .map_err(|e| InfernixError::ConfigError(format!("Invalid config.json: {}", e)))
    }

    /// Detect the model architecture.
    pub fn detect_arch(&self) -> ModelArch {
        let arch_str = self.architectures.first()
            .map(|s| s.as_str())
            .unwrap_or("");
        let model_type = self.model_type.as_str();

        // Check by model_type first, then by architecture string
        match model_type {
            "llama" => return ModelArch::Llama,
            "mistral" => return ModelArch::Mistral,
            "qwen2" => {
                if arch_str.contains("Qwen2VL") { return ModelArch::Qwen2Vl; }
                return ModelArch::Qwen2;
            }
            "qwen3" => return ModelArch::Qwen3,
            "qwen3_next" => return ModelArch::Qwen3Next,
            "phi3" => {
                if arch_str.contains("Vision") { return ModelArch::Phi3Vision; }
                return ModelArch::Phi3;
            }
            "phi" => return ModelArch::Phi4,
            "gemma2" => return ModelArch::Gemma2,
            "gemma3" => {
                if self.vision_config.is_some() { return ModelArch::Gemma3Vlm; }
                return ModelArch::Gemma3;
            }
            "deepseek_v2" => return ModelArch::DeepSeekV2,
            "deepseek_v3" => return ModelArch::DeepSeekV3,
            "yi" => return ModelArch::Yi,
            "internlm2" => return ModelArch::InternLm2,
            "command-r" => return ModelArch::CommandR,
            "olmo2" => return ModelArch::Olmo2,
            "stablelm" => return ModelArch::StableLm,
            "openelm" => return ModelArch::Openelm,
            "falcon" => return ModelArch::Falcon,
            "starcoder2" => return ModelArch::Starcoder2,
            "codellama" => return ModelArch::Codellama,
            "bert" => return ModelArch::Bert,
            "roberta" => return ModelArch::Roberta,
            "deberta" => return ModelArch::Deberta,
            "albert" => return ModelArch::Albert,
            "electra" => return ModelArch::Electra,
            "nomic_bert" => return ModelArch::NomicBert,
            "t5" => return ModelArch::T5,
            "bart" => return ModelArch::Bart,
            "marian" => return ModelArch::Marian,
            "mbart" => return ModelArch::MBart,
            "llava" => return ModelArch::Llava,
            "qwen2_vl" => return ModelArch::Qwen2Vl,
            "internvl" => return ModelArch::InternVl,
            "cogvlm" => return ModelArch::CogVlm,
            "minicpm-v" => return ModelArch::MiniCpmV,
            "stable-diffusion" => return ModelArch::StableDiffusion,
            "stable-diffusion-xl" => return ModelArch::StableDiffusionXL,
            "flux" => return ModelArch::Flux,
            "sd3" => return ModelArch::Sd3,
            "dit" => return ModelArch::DiT,
            "pixart" => return ModelArch::PixArt,
            "whisper" => return ModelArch::Whisper,
            "musicgen" => return ModelArch::MusicGen,
            "audioldm" => return ModelArch::AudioLDM,
            _ => {}
        }

        // Fallback: check architecture string
        if arch_str.contains("Llama") { return ModelArch::Llama; }
        if arch_str.contains("Mistral") { return ModelArch::Mistral; }
        if arch_str.contains("Qwen2VL") { return ModelArch::Qwen2Vl; }
        if arch_str.contains("Qwen2") { return ModelArch::Qwen2; }
        if arch_str.contains("Qwen3Next") { return ModelArch::Qwen3Next; }
        if arch_str.contains("Qwen3") { return ModelArch::Qwen3; }
        if arch_str.contains("Phi3Vision") { return ModelArch::Phi3Vision; }
        if arch_str.contains("Phi3") { return ModelArch::Phi3; }
        if arch_str.contains("Phi4") { return ModelArch::Phi4; }
        if arch_str.contains("Gemma2") { return ModelArch::Gemma2; }
        if arch_str.contains("Gemma3") {
            return if self.vision_config.is_some() { ModelArch::Gemma3Vlm } else { ModelArch::Gemma3 };
        }
        if arch_str.contains("DeepSeekV2") { return ModelArch::DeepSeekV2; }
        if arch_str.contains("DeepSeekV3") { return ModelArch::DeepSeekV3; }
        if arch_str.contains("Yi") { return ModelArch::Yi; }
        if arch_str.contains("InternLM2") { return ModelArch::InternLm2; }
        if arch_str.contains("CommandR") { return ModelArch::CommandR; }
        if arch_str.contains("OLMo2") { return ModelArch::Olmo2; }
        if arch_str.contains("StableLm") { return ModelArch::StableLm; }
        if arch_str.contains("OpenELM") { return ModelArch::Openelm; }
        if arch_str.contains("Falcon") { return ModelArch::Falcon; }
        if arch_str.contains("StarCoder2") { return ModelArch::Starcoder2; }
        if arch_str.contains("CodeLlama") { return ModelArch::Codellama; }
        if arch_str.contains("Deberta") { return ModelArch::Deberta; }
        if arch_str.contains("Bert") { return ModelArch::Bert; }
        if arch_str.contains("Roberta") { return ModelArch::Roberta; }
        if arch_str.contains("Albert") { return ModelArch::Albert; }
        if arch_str.contains("Electra") { return ModelArch::Electra; }
        if arch_str.contains("NomicBert") { return ModelArch::NomicBert; }
        if arch_str.contains("FlanT5") { return ModelArch::FlanT5; }
        if arch_str.contains("T5") { return ModelArch::T5; }
        if arch_str.contains("Bart") { return ModelArch::Bart; }
        if arch_str.contains("Marian") { return ModelArch::Marian; }
        if arch_str.contains("MBart") { return ModelArch::MBart; }
        if arch_str.contains("LlavaNext") { return ModelArch::LlavaNext; }
        if arch_str.contains("Llava") { return ModelArch::Llava; }
        if arch_str.contains("Qwen2VL") { return ModelArch::Qwen2Vl; }
        if arch_str.contains("InternVL") { return ModelArch::InternVl; }
        if arch_str.contains("CogVLM") { return ModelArch::CogVlm; }
        if arch_str.contains("Phi3Vision") { return ModelArch::Phi3Vision; }
        if arch_str.contains("MiniCPMV") { return ModelArch::MiniCpmV; }
        if arch_str.contains("Whisper") { return ModelArch::Whisper; }
        if arch_str.contains("MusicGen") { return ModelArch::MusicGen; }
        if arch_str.contains("AudioLDM") { return ModelArch::AudioLDM; }
        if arch_str.contains("MiniLM") { return ModelArch::AllMiniLM; }
        if arch_str.contains("E5") { return ModelArch::E5; }
        if arch_str.contains("BGE") { return ModelArch::BGE; }
        if arch_str.contains("NomicEmbed") { return ModelArch::NomicEmbed; }
        if arch_str.contains("GTE") { return ModelArch::GTE; }
        if arch_str.contains("Flux") { return ModelArch::Flux; }
        if arch_str.contains("ResNet") { return ModelArch::ResNet; }
        if arch_str.contains("ViT") { return ModelArch::Vit; }
        if arch_str.contains("CLIP") { return ModelArch::Clip; }
        if arch_str.contains("SigLIP") { return ModelArch::Siglip; }
        if arch_str.contains("DINOv2") { return ModelArch::DinoV2; }
        if arch_str.contains("SAM") { return ModelArch::Sam; }
        if arch_str.contains("YOLO") { return ModelArch::Yolo; }
        if arch_str.contains("Swin") { return ModelArch::Swin; }

        ModelArch::Unknown
    }

    /// Get the model type for routing.
    pub fn model_type(&self) -> ModelType {
        let arch = self.detect_arch();
        match arch {
            ModelArch::Llama | ModelArch::Mistral | ModelArch::Qwen2 |
            ModelArch::Qwen3 | ModelArch::Qwen3Next | ModelArch::Phi3 |
            ModelArch::Phi4 | ModelArch::Gemma2 | ModelArch::Gemma3 |
            ModelArch::DeepSeekV2 | ModelArch::DeepSeekV3 | ModelArch::Yi |
            ModelArch::InternLm2 | ModelArch::CommandR | ModelArch::Olmo2 |
            ModelArch::StableLm | ModelArch::Openelm | ModelArch::Falcon |
            ModelArch::Starcoder2 | ModelArch::Codellama => ModelType::Decoder,

            ModelArch::Bert | ModelArch::Roberta | ModelArch::Deberta |
            ModelArch::Albert | ModelArch::Electra | ModelArch::NomicBert => ModelType::Encoder,

            ModelArch::T5 | ModelArch::FlanT5 | ModelArch::Bart |
            ModelArch::Marian | ModelArch::MBart | ModelArch::UL2 => ModelType::EncoderDecoder,

            ModelArch::ResNet | ModelArch::Vit | ModelArch::Clip |
            ModelArch::Siglip | ModelArch::DinoV2 | ModelArch::Sam |
            ModelArch::Yolo | ModelArch::Swin => ModelType::Vision,

            ModelArch::Llava | ModelArch::LlavaNext | ModelArch::Qwen2Vl |
            ModelArch::Gemma3Vlm | ModelArch::InternVl | ModelArch::CogVlm |
            ModelArch::Phi3Vision | ModelArch::MiniCpmV => ModelType::VisionLanguage,

            ModelArch::StableDiffusion | ModelArch::StableDiffusionXL |
            ModelArch::Flux | ModelArch::Sd3 | ModelArch::DiT |
            ModelArch::PixArt | ModelArch::HunyuanDiT => ModelType::Diffusion,

            ModelArch::LtxVideo | ModelArch::CogVideoX | ModelArch::Wan21 |
            ModelArch::HunyuanVideo | ModelArch::AnimateDiff => ModelType::Video,

            ModelArch::Whisper | ModelArch::MusicGen | ModelArch::AudioLDM |
            ModelArch::Bark | ModelArch::VallE => ModelType::Audio,

            ModelArch::FishSpeech | ModelArch::CosyVoice | ModelArch::MeloTTS |
            ModelArch::Chatterbox | ModelArch::XTTS => ModelType::TTS,

            ModelArch::AllMiniLM | ModelArch::E5 | ModelArch::BGE |
            ModelArch::NomicEmbed | ModelArch::GTE => ModelType::Embedding,

            ModelArch::XGBoost | ModelArch::LightGBM | ModelArch::SklearnTree |
            ModelArch::SklearnLinear => ModelType::ClassicalML,

            ModelArch::Unknown => ModelType::Decoder, // Default to decoder
        }
    }

    /// Is this a MoE model?
    pub fn is_moe(&self) -> bool {
        self.num_experts.is_some() && self.num_experts.unwrap() > 1
    }

    /// Get number of experts (0 if not MoE).
    pub fn num_experts(&self) -> usize {
        self.num_experts.unwrap_or(0)
    }

    /// Get number of active experts per token.
    pub fn num_active_experts(&self) -> usize {
        self.num_experts_per_tok.unwrap_or(0)
    }

    /// Has vision component?
    pub fn has_vision(&self) -> bool {
        self.vision_config.is_some() || matches!(self.model_type(), ModelType::VisionLanguage)
    }

    /// Has audio component?
    pub fn has_audio(&self) -> bool {
        self.audio_config.is_some() || matches!(self.model_type(), ModelType::Audio | ModelType::TTS)
    }
}

/// Model registry — manages loaded models and dispatches inference.
pub struct ModelRegistry {
    /// Registered model configs
    configs: HashMap<String, ModelConfig>,
    /// Model paths
    paths: HashMap<String, String>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self {
            configs: HashMap::new(),
            paths: HashMap::new(),
        }
    }

    /// Register a model from a directory.
    pub fn register(&mut self, model_id: &str, dir: &Path) -> Result<()> {
        let config = ModelConfig::from_dir(dir)?;
        self.configs.insert(model_id.to_string(), config);
        self.paths.insert(model_id.to_string(), dir.display().to_string());
        Ok(())
    }

    /// Get model config.
    pub fn get_config(&self, model_id: &str) -> Option<&ModelConfig> {
        self.configs.get(model_id)
    }

    /// Get model architecture.
    pub fn get_arch(&self, model_id: &str) -> Option<ModelArch> {
        self.configs.get(model_id).map(|c| c.detect_arch())
    }

    /// Get model type.
    pub fn get_model_type(&self, model_id: &str) -> Option<ModelType> {
        self.configs.get(model_id).map(|c| c.model_type())
    }

    /// List registered models.
    pub fn list_models(&self) -> Vec<(&str, ModelArch, ModelType)> {
        self.configs.iter()
            .map(|(id, config)| {
                let arch = config.detect_arch();
                let mtype = config.model_type();
                (id.as_str(), arch, mtype)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_arch_llama() {
        let config = ModelConfig {
            architectures: vec!["LlamaForCausalLM".into()],
            model_type: "llama".into(),
            hidden_size: 4096,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            intermediate_size: 11008,
            vocab_size: 128256,
            head_dim: 128,
            max_position_embeddings: 131072,
            rms_norm_eps: 1e-5,
            rope_theta: 500000.0,
            tie_word_embeddings: false,
            quantization_config: None,
            num_experts: None,
            num_experts_per_tok: None,
            n_shared_experts: None,
            vision_config: None,
            audio_config: None,
            text_config: None,
            decoder_config: None,
            unet_config: None,
            vae_config: None,
            extra: HashMap::new(),
        };

        assert_eq!(config.detect_arch(), ModelArch::Llama);
        assert_eq!(config.model_type(), ModelType::Decoder);
        assert!(!config.is_moe());
    }

    #[test]
    fn test_detect_arch_deepseek_moe() {
        let config = ModelConfig {
            architectures: vec!["DeepseekV3ForCausalLM".into()],
            model_type: "deepseek_v3".into(),
            hidden_size: 7168,
            num_hidden_layers: 61,
            num_attention_heads: 128,
            num_key_value_heads: 128,
            intermediate_size: 18432,
            vocab_size: 129280,
            head_dim: 128,
            max_position_embeddings: 163840,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
            quantization_config: None,
            num_experts: Some(256),
            num_experts_per_tok: Some(8),
            n_shared_experts: Some(1),
            vision_config: None,
            audio_config: None,
            text_config: None,
            decoder_config: None,
            unet_config: None,
            vae_config: None,
            extra: HashMap::new(),
        };

        assert_eq!(config.detect_arch(), ModelArch::DeepSeekV3);
        assert_eq!(config.model_type(), ModelType::Decoder);
        assert!(config.is_moe());
        assert_eq!(config.num_experts(), 256);
        assert_eq!(config.num_active_experts(), 8);
    }

    #[test]
    fn test_detect_arch_bert() {
        let config = ModelConfig {
            architectures: vec!["BertModel".into()],
            model_type: "bert".into(),
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            num_key_value_heads: 12,
            intermediate_size: 3072,
            vocab_size: 30522,
            head_dim: 64,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-12,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
            quantization_config: None,
            num_experts: None,
            num_experts_per_tok: None,
            n_shared_experts: None,
            vision_config: None,
            audio_config: None,
            text_config: None,
            decoder_config: None,
            unet_config: None,
            vae_config: None,
            extra: HashMap::new(),
        };

        assert_eq!(config.detect_arch(), ModelArch::Bert);
        assert_eq!(config.model_type(), ModelType::Encoder);
    }

    #[test]
    fn test_detect_arch_whisper() {
        let config = ModelConfig {
            architectures: vec!["WhisperForConditionalGeneration".into()],
            model_type: "whisper".into(),
            hidden_size: 1024,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            intermediate_size: 4096,
            vocab_size: 51865,
            head_dim: 64,
            max_position_embeddings: 448,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
            quantization_config: None,
            num_experts: None,
            num_experts_per_tok: None,
            n_shared_experts: None,
            vision_config: None,
            audio_config: Some(serde_json::json!({})),
            text_config: None,
            decoder_config: None,
            unet_config: None,
            vae_config: None,
            extra: HashMap::new(),
        };

        assert_eq!(config.detect_arch(), ModelArch::Whisper);
        assert_eq!(config.model_type(), ModelType::Audio);
        assert!(config.has_audio());
    }
}
