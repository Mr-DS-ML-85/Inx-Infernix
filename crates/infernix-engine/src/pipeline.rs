//! End-to-end inference pipeline — the ACTUAL working path.
//!
//! Model download → load weights → tokenize → forward pass → detokenize → stream tokens.
//!
//! This is what connects all the pieces together:
//! - SafeTensors/GGUF loader → weight tensors
//! - Model registry → architecture detection
//! - Tokenizer → token IDs
//! - Forward pass → logits
//! - Sampler → next token
//! - Detokenizer → text output

use std::path::{Path, PathBuf};

use infernix_core::*;
use infernix_core::error::{InfernixError, Result};
use infernix_model::*;
use infernix_model::registry::{ModelArch, ModelConfig, ModelType};

use crate::backend::Backend;
use crate::backends::CpuBackend;
use crate::llama::LlamaModel;
use crate::sampler::Sampler;

/// Inference pipeline — the main entry point for running models.
pub struct InferencePipeline {
    /// Model configuration (from config.json)
    config: ModelConfig,
    /// Detected architecture
    arch: ModelArch,
    /// Model type (decoder, encoder, etc.)
    model_type: ModelType,
    /// Tokenizer
    tokenizer: TokenizerWrapper,
    /// Backend (CPU or CUDA)
    _backend: Box<dyn Backend>,
    /// Model weights (loaded)
    weights: Option<LoadedWeights>,
    /// LlamaModel for decoder forward pass (loaded from GGUF)
    llama_model: Option<LlamaModel>,
    /// Sampler configuration
    sampler: Sampler,
    /// Model directory
    _model_dir: PathBuf,
}

/// Loaded model weights.
pub struct LoadedWeights {
    /// Weight tensors (name -> f32 data)
    pub tensors: std::collections::HashMap<String, Vec<f32>>,
    /// Weight shapes (name -> shape)
    pub shapes: std::collections::HashMap<String, Vec<usize>>,
}

impl InferencePipeline {
    /// Load a model from a directory.
    ///
    /// Supports:
    /// - GGUF single file (Llama, Mistral, etc.)
    /// - SafeTensors (HuggingFace models)
    /// - Auto-detects architecture from config.json
    pub fn load(model_dir: &Path) -> Result<Self> {
        // 1. Detect architecture
        let config_path = model_dir.join("config.json");
        let config = if config_path.exists() {
            ModelConfig::from_dir(model_dir)?
        } else {
            // GGUF-only model (no config.json) — create minimal config
            ModelConfig {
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
                extra: std::collections::HashMap::new(),
            }
        };

        let arch = config.detect_arch();
        let model_type = config.model_type();

        tracing::info!("Detected architecture: {:?}, type: {:?}", arch, model_type);

        // 2. Load tokenizer
        let tokenizer = Self::load_tokenizer(model_dir)?;

        // 3. Load weights
        let weights = Self::load_weights(model_dir, &config)?;

        // 4. Create backend
        let backend: Box<dyn Backend> = Box::new(CpuBackend::new(InfernixConfig::default()));

        // 5. Load LlamaModel for decoder forward pass (GGUF only)
        let llama_model = if model_type == ModelType::Decoder {
            let gguf_path = Self::find_gguf_file(model_dir);
            if let Some(path) = gguf_path {
                match infernix_model::GgufReader::open(path.to_str().unwrap_or("")) {
                    Ok(gguf) => match LlamaModel::from_gguf(&gguf) {
                        Ok(m) => {
                            tracing::info!("LlamaModel loaded for decoder forward pass");
                            Some(m)
                        }
                        Err(e) => {
                            tracing::warn!("Failed to load LlamaModel: {}", e);
                            None
                        }
                    },
                    Err(e) => {
                        tracing::warn!("Failed to open GGUF: {}", e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        // 6. Create sampler
        let sampler = Sampler::new(0.8, 0.95, 50, 1.1);

        Ok(Self {
            config,
            arch,
            model_type,
            tokenizer,
            _backend: backend,
            weights: Some(weights),
            llama_model,
            sampler,
            _model_dir: model_dir.to_path_buf(),
        })
    }

    /// Find and load the tokenizer.
    fn load_tokenizer(model_dir: &Path) -> Result<TokenizerWrapper> {
        // Try tokenizer.json (HuggingFace format)
        let tokenizer_json = model_dir.join("tokenizer.json");
        if tokenizer_json.exists() {
            return TokenizerWrapper::from_file(tokenizer_json.to_str().unwrap());
        }

        // Try tokenizer.model (SentencePiece format)
        let tokenizer_model = model_dir.join("tokenizer.model");
        if tokenizer_model.exists() {
            return TokenizerWrapper::from_file(tokenizer_model.to_str().unwrap());
        }

        // Try looking in subdirectories
        for entry in std::fs::read_dir(model_dir).map_err(|e| InfernixError::IoError(e))? {
            let entry = entry.map_err(|e| InfernixError::IoError(e))?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.contains("tokenizer") && (name.ends_with(".json") || name.ends_with(".model")) {
                return TokenizerWrapper::from_file(entry.path().to_str().unwrap());
            }
        }

        Err(InfernixError::ModelNotFound(
            format!("No tokenizer found in {}", model_dir.display())
        ))
    }

    /// Find the first GGUF file in a directory.
    fn find_gguf_file(model_dir: &Path) -> Option<std::path::PathBuf> {
        std::fs::read_dir(model_dir).ok()?
            .filter_map(|e| e.ok())
            .find(|e| e.file_name().to_string_lossy().ends_with(".gguf"))
            .map(|e| e.path())
    }

    /// Load model weights from GGUF or SafeTensors.
    fn load_weights(model_dir: &Path, _config: &ModelConfig) -> Result<LoadedWeights> {
        // Check for GGUF files
        let gguf_files: Vec<_> = std::fs::read_dir(model_dir)
            .map_err(|e| InfernixError::IoError(e))?
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                name.ends_with(".gguf")
            })
            .collect();

        if !gguf_files.is_empty() {
            return Self::load_gguf_weights(&gguf_files[0].path());
        }

        // Check for SafeTensors files
        let safetensors_files: Vec<_> = std::fs::read_dir(model_dir)
            .map_err(|e| InfernixError::IoError(e))?
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                name.ends_with(".safetensors")
            })
            .collect();

        if !safetensors_files.is_empty() {
            return Self::load_safetensors_weights(model_dir);
        }

        Err(InfernixError::ModelNotFound(
            format!("No model files found in {}", model_dir.display())
        ))
    }

    /// Load weights from a GGUF file.
    fn load_gguf_weights(path: &Path) -> Result<LoadedWeights> {
        let gguf = GgufReader::open(path)?;

        let mut tensors = std::collections::HashMap::new();
        let mut shapes = std::collections::HashMap::new();

        for name in gguf.tensor_names() {
            let data = gguf.load_tensor_f32(name)?;
            // GGUF doesn't expose shapes directly in our API, use empty for now
            shapes.insert(name.to_string(), Vec::new());
            tensors.insert(name.to_string(), data);
        }

        tracing::info!("Loaded {} tensors from GGUF", tensors.len());

        Ok(LoadedWeights { tensors, shapes })
    }

    /// Load weights from SafeTensors files.
    fn load_safetensors_weights(dir: &Path) -> Result<LoadedWeights> {
        let mut loader = SafeTensorsLoader::open(dir)?;

        let mut tensors = std::collections::HashMap::new();
        let mut shapes = std::collections::HashMap::new();

        // Collect names first to avoid borrow conflict
        let names: Vec<String> = loader.tensor_names().iter().map(|s| s.to_string()).collect();

        for name in &names {
            let data = loader.get_tensor_f32(name)?;
            let shape = loader.get_tensor_shape(name).unwrap_or_default();
            tensors.insert(name.clone(), data);
            shapes.insert(name.clone(), shape);
        }

        tracing::info!("Loaded {} tensors from SafeTensors", tensors.len());

        Ok(LoadedWeights { tensors, shapes })
    }

    /// Run inference — the main generation function.
    ///
    /// `prompt`: Input text
    /// `max_tokens`: Maximum tokens to generate
    /// Returns: Generated text
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> Result<String> {
        let weights = self.weights.as_ref()
            .ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;

        // 1. Tokenize
        let token_ids = self.tokenizer.encode(prompt, true)?;
        tracing::info!("Input tokens: {} tokens", token_ids.len());

        // 2. Forward pass (architecture-specific)
        //
        // NEW-009 fix: `forward` returns ONLY the last position's logits
        // (length == vocab_size), never per-position rows. The old
        // `vocab_size = logits.len() / token_ids.len()` assumed per-position
        // output and sliced a wrong sub-range (and OOB once seq_len grew).
        let mut logits = self.forward_pass(&token_ids, weights)?;
        let vocab_size = logits.len();

        // 3. Autoregressive generation
        let mut generated_ids = Vec::new();
        let mut current_ids = token_ids.clone();

        for _ in 0..max_tokens {
            // Logits ARE the last position's distribution.
            let last_logits = &logits[..vocab_size];

            // Sample next token
            let next_token = self.sampler.sample(
                &mut last_logits.to_vec(),
                &current_ids,
            );

            // Check EOS
            if next_token as u32 == self.tokenizer.eos_token_id().unwrap_or(2) {
                break;
            }

            generated_ids.push(next_token as u32);
            current_ids.push(next_token as u32);

            // Run forward pass on full sequence to get logits for next position
            logits = self.forward_pass(&current_ids, weights)?;
        }

        // 4. Detokenize
        let output_text = self.tokenizer.decode(&generated_ids)?;
        Ok(output_text)
    }

    /// Run streaming inference.
    pub fn generate_stream(&self, prompt: &str, max_tokens: usize) -> Result<impl Iterator<Item = String> + '_> {
        let weights = self.weights.as_ref()
            .ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;

        let token_ids = self.tokenizer.encode(prompt, true)?;
        let logits = self.forward_pass(&token_ids, weights)?;

        Ok(GenerationIterator {
            pipeline: self,
            token_ids,
            logits,
            max_tokens,
            generated: 0,
        })
    }

    /// Architecture-specific forward pass.
    fn forward_pass(&self, token_ids: &[u32], weights: &LoadedWeights) -> Result<Vec<f32>> {
        match self.model_type {
            ModelType::Decoder => self.decoder_forward(token_ids, weights),
            ModelType::Encoder => self.encoder_forward(token_ids, weights),
            ModelType::EncoderDecoder => self.encoder_decoder_forward(token_ids, weights),
            ModelType::Vision => self.vision_forward(weights),
            ModelType::VisionLanguage => self.vision_language_forward(token_ids, weights),
            ModelType::Audio => self.audio_forward(weights),
            ModelType::Embedding => self.embedding_forward(token_ids, weights),
            _ => Err(InfernixError::BackendError(
                format!("Forward pass not implemented for {:?}", self.model_type)
            )),
        }
    }

    /// Decoder-only forward pass (Llama, Mistral, Qwen, etc.)
    /// Uses the LlamaModel loaded from GGUF for the actual forward pass.
    fn decoder_forward(&self, token_ids: &[u32], _weights: &LoadedWeights) -> Result<Vec<f32>> {
        match self.llama_model.as_ref() {
            Some(model) => Ok(model.forward(token_ids)),
            None => Err(InfernixError::BackendError(
                "No LlamaModel loaded — GGUF file required for decoder forward pass".into()
            )),
        }
    }

    /// Encoder forward pass (BERT, etc.)
    fn encoder_forward(&self, _token_ids: &[u32], _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Encoder forward pass not yet integrated".into()))
    }

    /// Encoder-decoder forward pass (T5, BART)
    fn encoder_decoder_forward(&self, _token_ids: &[u32], _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Encoder-decoder forward pass not yet integrated".into()))
    }

    /// Vision forward pass (ResNet, ViT)
    fn vision_forward(&self, _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Vision forward pass not yet integrated".into()))
    }

    /// Vision-language forward pass (LLaVA, etc.)
    fn vision_language_forward(&self, _token_ids: &[u32], _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Vision-language forward pass not yet integrated".into()))
    }

    /// Audio forward pass (Whisper)
    fn audio_forward(&self, _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Audio forward pass not yet integrated".into()))
    }

    /// Embedding forward pass (all-MiniLM, etc.)
    fn embedding_forward(&self, _token_ids: &[u32], _weights: &LoadedWeights) -> Result<Vec<f32>> {
        Err(InfernixError::BackendError("Embedding forward pass not yet integrated".into()))
    }

    /// Get model info.
    pub fn model_info(&self) -> ModelInfo {
        ModelInfo {
            arch: self.arch,
            model_type: self.model_type,
            hidden_size: self.config.hidden_size,
            num_layers: self.config.num_hidden_layers,
            num_heads: self.config.num_attention_heads,
            vocab_size: self.config.vocab_size,
            is_moe: self.config.is_moe(),
            num_experts: self.config.num_experts(),
        }
    }
}

/// Model information.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub arch: ModelArch,
    pub model_type: ModelType,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub is_moe: bool,
    pub num_experts: usize,
}

/// Streaming generation iterator.
struct GenerationIterator<'a> {
    pipeline: &'a InferencePipeline,
    token_ids: Vec<u32>,
    logits: Vec<f32>,
    max_tokens: usize,
    generated: usize,
}

impl<'a> Iterator for GenerationIterator<'a> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        if self.generated >= self.max_tokens {
            return None;
        }

        // NEW-009 fix: forward returns last-position logits only (len == vocab).
        let vocab_size = self.logits.len();
        let last_logits = &self.logits[..vocab_size];

        let next_token = self.pipeline.sampler.sample(
            &mut last_logits.to_vec(),
            &self.token_ids,
        );

        if next_token as u32 == self.pipeline.tokenizer.eos_token_id().unwrap_or(2) {
            return None;
        }

        self.token_ids.push(next_token as u32);
        self.generated += 1;

        // Update logits with forward pass on new sequence
        let weights = match self.pipeline.weights.as_ref() {
            Some(w) => w,
            None => return None,
        };
        match self.pipeline.forward_pass(&self.token_ids, weights) {
            Ok(new_logits) => self.logits = new_logits,
            Err(_) => return None,
        }

        match self.pipeline.tokenizer.decode(&[next_token as u32]) {
            Ok(text) => Some(text),
            Err(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_info() {
        // This test just verifies the struct can be created
        let info = ModelInfo {
            arch: ModelArch::Llama,
            model_type: ModelType::Decoder,
            hidden_size: 4096,
            num_layers: 32,
            num_heads: 32,
            vocab_size: 128256,
            is_moe: false,
            num_experts: 0,
        };
        assert_eq!(info.hidden_size, 4096);
    }
}
