//! Lite Backend — CPU-only inference with SIMD matmul.
//!
//! Features:
//! - Pure Rust, no GPU dependency
//! - AVX2/SSE4 blocked matmul
//! - Rayon parallel row processing
//! - All GGUF quantization formats
//! - Works on any hardware

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::{GgufReader, TokenizerWrapper};

use crate::backend::{Backend, TokenStream};
use crate::llama::LlamaModel;
use crate::sampler::Sampler;

/// CPU-only backend with SIMD matmul.
pub struct LiteBackend {
    model: Option<LlamaModel>,
    tokenizer: Option<TokenizerWrapper>,
    _config: InfernixConfig,
    loaded: bool,
}

impl LiteBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self {
            model: None,
            tokenizer: None,
            _config: config,
            loaded: false,
        }
    }
}

#[async_trait]
impl Backend for LiteBackend {
    fn name(&self) -> &str {
        "lite"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        Ok(())
    }

    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()> {
        let gguf = GgufReader::open(&spec.path)?;
        let model = LlamaModel::from_gguf(&gguf)?;
        let tokenizer = TokenizerWrapper::load_auto(&gguf, Some(&spec.tokenizer_path))?;
        self.model = Some(model);
        self.tokenizer = Some(tokenizer);
        self.loaded = true;
        tracing::info!("Lite backend loaded: {} layers, {} hidden",
            spec.num_layers, spec.hidden_size);
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        self.model = None;
        self.tokenizer = None;
        self.loaded = false;
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn generate(&self, request: &RequestContext) -> Result<GenerationResult> {
        let start = std::time::Instant::now();
        let model = self.model.as_ref()
            .ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
        let tokenizer = self.tokenizer.as_ref()
            .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;

        let prompt = if !request.prompt.is_empty() {
            request.prompt.clone()
        } else {
            infernix_model::chat_template::render_generic(&request.messages)
        };

        let mut token_ids = tokenizer.encode(&prompt, true)?;
        let prompt_tokens = token_ids.len();
        let mut generated_tokens = Vec::new();
        let mut generated_text = String::new();
        // Wire ALL sampling knobs from the request (min_p / typical_p /
        // presence / frequency / seed / repeat_last_n) — the old 4-arg
        // `Sampler::new` constructor silently dropped them, so the CLI env
        // defaults exported by `inx serve --temp X --min-p Y ...` never
        // reached the sampler. Fixed 2026-07-07 as part of task 63.
        let sampler = Sampler::from_params(
            crate::sampler::SamplingParams::from_request(request));

        let ttft_start = std::time::Instant::now();
        let mut ttft_ms = 0.0;

        for _ in 0..request.max_tokens {
            let logits = model.forward(&token_ids);
            let mut logits = logits;
            let tok_id = sampler.sample(&mut logits, &token_ids);
            let tok_text = tokenizer.decode(&[tok_id as u32])?;

            if generated_tokens.is_empty() {
                ttft_ms = ttft_start.elapsed().as_secs_f64() * 1000.0;
            }

            let is_eos = tokenizer.eos_token_id() == Some(tok_id as u32);
            let is_stop = request.stop.as_ref().map_or(false, |stops| {
                !generated_text.is_empty() && stops.iter().any(|s| generated_text.ends_with(s))
            });

            generated_tokens.push(TokenOutput {
                token_id: tok_id as u32,
                text: tok_text.clone(),
                finished: is_eos || is_stop,
                finish_reason: if is_eos || is_stop { Some("stop".into()) } else { None },
                logprob: 0.0,
            });
            generated_text.push_str(&tok_text);
            token_ids.push(tok_id as u32);

            if is_eos || is_stop { break; }
        }

        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        let completion_tokens = generated_tokens.len();
        let tps = if total_ms > 0.0 { completion_tokens as f64 / (total_ms / 1000.0) } else { 0.0 };

        Ok(GenerationResult {
            request_id: request.request_id.clone(),
            model_id: request.model_id.clone(),
            tokens: generated_tokens,
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            time_to_first_token_ms: ttft_ms,
            total_time_ms: total_ms,
            tokens_per_second: tps,
            backend_used: "lite".into(),
            quant_used: "q4_k_m".into(),
            finish_reason: "stop".into(),
        })
    }

    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        let result = self.generate(request).await?;
        tokio::spawn(async move {
            for tok in result.tokens {
                if tx.send(Ok(tok)).await.is_err() { break; }
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        if let Some(model) = &self.model {
            let param_count = model.spec.num_layers * (
                model.spec.hidden_size * model.spec.hidden_size * 4
                + model.spec.hidden_size * model.spec.intermediate_size * 3
                + model.spec.hidden_size * 2
            );
            let ram_mb = (param_count * 2) / (1024 * 1024); // Q4_K_M ~2 bytes/param
            (0, ram_mb)
        } else {
            (0, 0)
        }
    }
}
