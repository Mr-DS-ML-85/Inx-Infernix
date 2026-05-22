//! Multimodal model support — OCR, image gen, video gen, TTS, music gen, STT, embeddings, vision LMs.
//!
//! Registry-based dispatch: detect model type from config, route to correct pipeline.

use std::collections::HashMap;
use std::path::Path;

use infernix_core::error::Result;
use infernix_model::registry::{ModelArch, ModelConfig};

/// Multimodal task type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MultimodalTask {
    // ── Vision ──
    /// Image classification (ResNet, ViT, etc.)
    ImageClassification,
    /// Object detection (YOLO, DETR, etc.)
    ObjectDetection,
    /// Image segmentation (SAM, etc.)
    ImageSegmentation,
    /// Image embedding (CLIP, SigLIP, etc.)
    ImageEmbedding,

    // ── OCR ──
    /// Text extraction from images (PaddleOCR, Surya, etc.)
    OCR,

    // ── Vision-Language ──
    /// Image captioning
    ImageCaptioning,
    /// Visual question answering
    VisualQA,
    /// Image-text understanding (LLaVA, etc.)
    VisionLanguage,

    // ── Image Generation ──
    /// Text-to-image (Stable Diffusion, FLUX, etc.)
    TextToImage,
    /// Image-to-image
    ImageToImage,
    /// Inpainting
    Inpainting,

    // ── Video ──
    /// Text-to-video (LTX, CogVideo, etc.)
    TextToVideo,
    /// Video understanding
    VideoUnderstanding,

    // ── Audio / STT ──
    /// Speech-to-text (Whisper, etc.)
    SpeechToText,
    /// Audio classification
    AudioClassification,
    /// Audio embedding
    AudioEmbedding,

    // ── TTS ──
    /// Text-to-speech (Fish Speech, CosyVoice, etc.)
    TextToSpeech,

    // ── Music ──
    /// Text-to-music (MusicGen, etc.)
    TextToMusic,

    // ── Embeddings ──
    /// Text embedding (all-MiniLM, E5, BGE, etc.)
    TextEmbedding,

    // ── Classical ML ──
    /// Tree-based inference (XGBoost, LightGBM, etc.)
    TreeInference,
    /// Linear model inference
    LinearInference,
}

/// Input for multimodal inference.
#[derive(Debug, Clone)]
pub enum MultimodalInput {
    /// Text input
    Text(String),
    /// Image input (raw bytes: PNG, JPEG, etc.)
    Image(Vec<u8>),
    /// Audio input (raw bytes: WAV, MP3, etc.)
    Audio(Vec<u8>),
    /// Video input (raw bytes: MP4, etc.)
    Video(Vec<u8>),
    /// Text + Image
    TextImage { text: String, image: Vec<u8> },
    /// Text + Audio
    TextAudio { text: String, audio: Vec<u8> },
    /// Embedding vector
    Embedding(Vec<f32>),
    /// Tabular data (for classical ML)
    Tabular(Vec<f32>),
}

/// Output from multimodal inference.
#[derive(Debug, Clone)]
pub enum MultimodalOutput {
    /// Generated text
    Text(String),
    /// Generated tokens (for streaming)
    Tokens(Vec<u32>),
    /// Generated image (PNG bytes)
    Image(Vec<u8>),
    /// Generated audio (WAV bytes)
    Audio(Vec<u8>),
    /// Generated video (MP4 bytes)
    Video(Vec<u8>),
    /// Embedding vector
    Embedding(Vec<f32>),
    /// Classification result (label, confidence)
    Classification { label: String, confidence: f32 },
    /// Detection results (bounding boxes)
    Detections(Vec<Detection>),
    /// Segmentation mask
    Segmentation(Vec<u8>),
    /// OCR results
    OcrResults(Vec<OcrLine>),
    /// Raw f32 output (for classical ML)
    Raw(Vec<f32>),
}

/// Object detection result.
#[derive(Debug, Clone)]
pub struct Detection {
    pub label: String,
    pub confidence: f32,
    pub bbox: [f32; 4],  // [x1, y1, x2, y2] normalized
}

/// OCR line result.
#[derive(Debug, Clone)]
pub struct OcrLine {
    pub text: String,
    pub confidence: f32,
    pub bbox: [f32; 8],  // 4 corners x 2 coords
}

/// Multimodal model registry — manages and dispatches multimodal models.
pub struct MultimodalRegistry {
    /// Registered models: model_id -> (arch, task, config)
    models: HashMap<String, (ModelArch, MultimodalTask, ModelConfig)>,
    /// Model paths
    paths: HashMap<String, String>,
}

impl MultimodalRegistry {
    pub fn new() -> Self {
        Self {
            models: HashMap::new(),
            paths: HashMap::new(),
        }
    }

    /// Register a multimodal model from a directory.
    pub fn register(&mut self, model_id: &str, dir: &Path) -> Result<()> {
        let config = ModelConfig::from_dir(dir)?;
        let arch = config.detect_arch();
        let task = Self::detect_task(arch, &config);

        self.models.insert(model_id.to_string(), (arch, task, config));
        self.paths.insert(model_id.to_string(), dir.display().to_string());

        Ok(())
    }

    /// Detect the multimodal task from architecture and config.
    fn detect_task(arch: ModelArch, config: &ModelConfig) -> MultimodalTask {
        match arch {
            // Vision models
            ModelArch::ResNet | ModelArch::Vit | ModelArch::Swin => MultimodalTask::ImageClassification,
            ModelArch::Yolo => MultimodalTask::ObjectDetection,
            ModelArch::Sam => MultimodalTask::ImageSegmentation,
            ModelArch::Clip | ModelArch::Siglip | ModelArch::DinoV2 => MultimodalTask::ImageEmbedding,
            ModelArch::NomicBert => MultimodalTask::TextEmbedding,

            // OCR
            ModelArch::AllMiniLM if config.extra.contains_key("ocr") => MultimodalTask::OCR,

            // Vision-language
            ModelArch::Llava | ModelArch::LlavaNext | ModelArch::Qwen2Vl |
            ModelArch::Gemma3Vlm | ModelArch::InternVl | ModelArch::CogVlm |
            ModelArch::Phi3Vision | ModelArch::MiniCpmV => MultimodalTask::VisionLanguage,

            // Diffusion
            ModelArch::StableDiffusion | ModelArch::StableDiffusionXL |
            ModelArch::Flux | ModelArch::Sd3 | ModelArch::DiT |
            ModelArch::PixArt | ModelArch::HunyuanDiT => MultimodalTask::TextToImage,

            // Video
            ModelArch::LtxVideo | ModelArch::CogVideoX | ModelArch::Wan21 |
            ModelArch::HunyuanVideo | ModelArch::AnimateDiff => MultimodalTask::TextToVideo,

            // Audio / STT
            ModelArch::Whisper => MultimodalTask::SpeechToText,
            ModelArch::AudioLDM | ModelArch::Bark => MultimodalTask::AudioClassification,
            ModelArch::VallE => MultimodalTask::TextToSpeech,

            // TTS
            ModelArch::FishSpeech | ModelArch::CosyVoice | ModelArch::MeloTTS |
            ModelArch::Chatterbox | ModelArch::XTTS => MultimodalTask::TextToSpeech,

            // Music
            ModelArch::MusicGen => MultimodalTask::TextToMusic,

            // Embeddings
            ModelArch::AllMiniLM | ModelArch::E5 | ModelArch::BGE |
            ModelArch::NomicEmbed | ModelArch::GTE => MultimodalTask::TextEmbedding,

            // Classical ML
            ModelArch::XGBoost | ModelArch::LightGBM => MultimodalTask::TreeInference,
            ModelArch::SklearnTree => MultimodalTask::TreeInference,
            ModelArch::SklearnLinear => MultimodalTask::LinearInference,

            // Default: decoder LLMs
            _ => MultimodalTask::VisionLanguage,
        }
    }

    /// Get the task for a registered model.
    pub fn get_task(&self, model_id: &str) -> Option<MultimodalTask> {
        self.models.get(model_id).map(|(_, task, _)| *task)
    }

    /// Get the architecture for a registered model.
    pub fn get_arch(&self, model_id: &str) -> Option<ModelArch> {
        self.models.get(model_id).map(|(arch, _, _)| *arch)
    }

    /// List registered models.
    pub fn list_models(&self) -> Vec<(&str, ModelArch, MultimodalTask)> {
        self.models.iter()
            .map(|(id, (arch, task, _))| (id.as_str(), *arch, *task))
            .collect()
    }

    /// Check if a model supports a specific task.
    pub fn supports_task(&self, model_id: &str, task: MultimodalTask) -> bool {
        self.models.get(model_id).map_or(false, |(_, t, _)| *t == task)
    }

    /// Get recommended models for a task.
    pub fn models_for_task(&self, task: MultimodalTask) -> Vec<&str> {
        self.models.iter()
            .filter(|(_, (_, t, _))| *t == task)
            .map(|(id, _)| id.as_str())
            .collect()
    }
}

/// Image preprocessing pipeline.
pub struct ImageProcessor {
    /// Target width
    pub width: usize,
    /// Target height
    pub height: usize,
    /// Normalize to [-1, 1] or [0, 1]
    pub normalize: bool,
    /// Mean values for normalization
    pub mean: [f32; 3],
    /// Std values for normalization
    pub std: [f32; 3],
}

impl ImageProcessor {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            normalize: true,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        }
    }

    /// Standard ImageNet preprocessing.
    pub fn imagenet() -> Self {
        Self::new(224, 224)
    }

    /// CLIP preprocessing.
    pub fn clip() -> Self {
        Self::new(224, 224)
    }

    /// Stable Diffusion preprocessing.
    pub fn stable_diffusion(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            normalize: true,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }

    /// Process raw image bytes into normalized f32 tensor.
    /// Returns [3, height, width] in CHW format.
    pub fn process(&self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        // Decode image (simplified - in production use image crate)
        // For now, assume raw RGB bytes
        let pixels = image_bytes.len() / 3;
        let src_h = (pixels as f64).sqrt() as usize;
        let src_w = pixels / src_h;

        let mut output = vec![0.0f32; 3 * self.height * self.width];

        // Simple nearest-neighbor resize + normalize
        for c in 0..3 {
            for h in 0..self.height {
                for w in 0..self.width {
                    let src_h_idx = h * src_h / self.height;
                    let src_w_idx = w * src_w / self.width;
                    let src_idx = (src_h_idx * src_w + src_w_idx) * 3 + c;

                    let val = if src_idx < image_bytes.len() {
                        image_bytes[src_idx] as f32 / 255.0
                    } else {
                        0.0
                    };

                    let normalized = if self.normalize {
                        (val - self.mean[c]) / self.std[c]
                    } else {
                        val
                    };

                    output[c * self.height * self.width + h * self.width + w] = normalized;
                }
            }
        }

        Ok(output)
    }
}

/// Audio preprocessing pipeline.
pub struct AudioProcessor {
    /// Sample rate
    pub sample_rate: usize,
    /// Number of mel bins
    pub n_mels: usize,
    /// FFT window size
    pub n_fft: usize,
    /// Hop length
    pub hop_length: usize,
}

impl AudioProcessor {
    /// Whisper audio processor.
    pub fn whisper() -> Self {
        Self {
            sample_rate: 16000,
            n_mels: 80,
            n_fft: 400,
            hop_length: 160,
        }
    }

    /// MusicGen audio processor.
    pub fn musicgen() -> Self {
        Self {
            sample_rate: 32000,
            n_mels: 128,
            n_fft: 2048,
            hop_length: 512,
        }
    }

    /// Process raw audio bytes into mel spectrogram.
    /// Returns [n_mels, time_frames] tensor.
    pub fn process(&self, audio_bytes: &[u8]) -> Result<Vec<f32>> {
        // Convert bytes to f32 samples (16-bit PCM)
        let samples: Vec<f32> = audio_bytes
            .chunks_exact(2)
            .map(|chunk| {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
                sample as f32 / 32768.0
            })
            .collect();

        // Simple STFT + mel filterbank (simplified)
        let num_frames = (samples.len() - self.n_fft) / self.hop_length + 1;
        let mut mel_spectrogram = vec![0.0f32; self.n_mels * num_frames];

        for frame in 0..num_frames {
            let start = frame * self.hop_length;
            let frame_data = &samples[start..start + self.n_fft];

            // Simple DFT magnitude (not optimized - real impl would use FFT)
            for mel in 0..self.n_mels {
                let freq = mel as f32 * (self.sample_rate as f32 / 2.0) / self.n_mels as f32;
                let mut magnitude = 0.0f32;

                for n in 0..self.n_fft {
                    let angle = 2.0 * std::f32::consts::PI * freq * n as f32 / self.sample_rate as f32;
                    magnitude += frame_data[n] * angle.cos();
                }

                mel_spectrogram[mel * num_frames + frame] = magnitude.abs().ln().max(-10.0);
            }
        }

        Ok(mel_spectrogram)
    }
}

/// Text embedding processor.
pub struct EmbeddingProcessor {
    /// Max sequence length
    pub max_length: usize,
    /// Embedding dimension
    pub embed_dim: usize,
}

impl EmbeddingProcessor {
    pub fn all_minilm() -> Self {
        Self {
            max_length: 256,
            embed_dim: 384,
        }
    }

    pub fn e5_large() -> Self {
        Self {
            max_length: 512,
            embed_dim: 1024,
        }
    }

    pub fn bge_large() -> Self {
        Self {
            max_length: 512,
            embed_dim: 1024,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_config() -> ModelConfig {
        ModelConfig {
            architectures: vec![],
            model_type: String::new(),
            hidden_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            intermediate_size: 0,
            vocab_size: 0,
            head_dim: 0,
            max_position_embeddings: 0,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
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
        }
    }

    #[test]
    fn test_multimodal_task_detection() {
        let config = make_test_config();

        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::ResNet, &config),
            MultimodalTask::ImageClassification
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::Yolo, &config),
            MultimodalTask::ObjectDetection
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::StableDiffusion, &config),
            MultimodalTask::TextToImage
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::Whisper, &config),
            MultimodalTask::SpeechToText
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::FishSpeech, &config),
            MultimodalTask::TextToSpeech
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::MusicGen, &config),
            MultimodalTask::TextToMusic
        );
        assert_eq!(
            MultimodalRegistry::detect_task(ModelArch::AllMiniLM, &config),
            MultimodalTask::TextEmbedding
        );
    }

    #[test]
    fn test_image_processor() {
        let processor = ImageProcessor::imagenet();
        assert_eq!(processor.width, 224);
        assert_eq!(processor.height, 224);
    }

    #[test]
    fn test_audio_processor() {
        let processor = AudioProcessor::whisper();
        assert_eq!(processor.sample_rate, 16000);
        assert_eq!(processor.n_mels, 80);
    }
}
