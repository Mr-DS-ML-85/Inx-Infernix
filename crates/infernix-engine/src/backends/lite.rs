//! Lite Backend — the CPU backend behind `inx serve` with no CUDA device (or
//! `-ngl 0`).
//!
//! One [`CpuSession`]: the quantized CPU forward (Q4_K / Q6_K kernels, every
//! other format as Q8_0), its KV cache kept across requests so an agent's
//! growing conversation only prefills the new turn, chunked prefill, and
//! tokens streamed as they are drawn.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::{GgufReader, TokenizerWrapper};

use crate::backend::{Backend, TokenStream};
use crate::cpu_session::CpuSession;
use crate::sampler::Sampler;

pub struct LiteBackend {
    session: Arc<Mutex<Option<CpuSession>>>,
    tokenizer: Option<Arc<TokenizerWrapper>>,
    _config: InfernixConfig,
    loaded: bool,
    weight_mb: usize,
    /// `--parallel N` (N > 1) on a model the multi-sequence step serves:
    /// requests go through the batch worker instead of the shared session.
    batch: Option<super::lite_batch::BatchHandle>,
}

impl LiteBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self { session: Arc::new(Mutex::new(None)), tokenizer: None, _config: config, loaded: false,
               weight_mb: 0, batch: None }
    }
}

/// Generate on the blocking pool, handing each token to `emit` as it is
/// drawn. Returns the stats; `emit` returning false stops (client gone).
fn run_request(session: &Mutex<Option<CpuSession>>, tokenizer: &TokenizerWrapper, request: &RequestContext,
               mut emit: impl FnMut(TokenOutput) -> bool) -> Result<crate::cpu_session::GenStats> {
    let prompt = if !request.prompt.is_empty() {
        request.prompt.clone()
    } else {
        infernix_model::chat_template::render_generic(&request.messages)
    };
    let mut ids = tokenizer.encode(&prompt, true)?;
    if ids.is_empty() {
        return Err(InfernixError::BackendError("empty prompt".into()));
    }
    // Images: encoded before the session lock (the vision tower is slow).
    let images = crate::vision::attach(&mut ids, tokenizer.token_to_id("<|image_pad|>"), &request.images)?;
    let sampler = Sampler::from_params(crate::sampler::SamplingParams::from_request(request));
    let mut eos = tokenizer.eos_token_ids();
    if request.ignore_eos { eos.clear(); }
    let stops: Vec<String> = request.stop.clone().unwrap_or_default();
    let mut guard = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
    let sess = guard.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
    for (at, e) in images { sess.set_image(at, e)?; }
    if ids.len() >= sess.n_ctx() {
        return Err(InfernixError::InvalidRequest(format!(
            "the prompt is {} tokens, the context (-c) holds {}", ids.len(), sess.n_ctx())));
    }
    let boundary = request.prompt_stable_len
        .filter(|&n| prompt.is_char_boundary(n))
        .and_then(|n| tokenizer.encode(&prompt[..n], true).ok())
        .filter(|p| !p.is_empty() && p.len() < ids.len() && ids.starts_with(p))
        .map(|p| p.len());
    sess.set_boundary(boundary);
    sess.model.oe_set_prompt(&prompt);
    let mut grammar = match request.grammar.as_ref() {
        Some(spec) => Some(crate::grammar::compile(spec, tokenizer.vocab_map()).map_err(InfernixError::InvalidRequest)?),
        None => None,
    };
    let mut dec = tokenizer.stream_decoder();
    let mut text = String::new();
    let stats = sess.generate_g(&ids, &sampler, request.max_tokens, &eos,
                                grammar.as_deref_mut().map(|g| g as &mut dyn crate::grammar::GrammarBackend), |t| {
        let piece = dec.push(t);
        text.push_str(&piece);
        let stop_hit = !stops.is_empty() && stops.iter().any(|s| !s.is_empty() && text.contains(s.as_str()));
        let keep = emit(TokenOutput { token_id: t, text: piece, finished: false, finish_reason: None, logprob: 0.0 });
        keep && !stop_hit
    });
    if let Some(r) = sess.model.oe_report() { tracing::info!("{r}"); }
    crate::LAST_PROMPT_TOKENS.store(stats.prompt_tokens, std::sync::atomic::Ordering::Relaxed);
    crate::LAST_PROMPT_CACHED.store(stats.cached_tokens, std::sync::atomic::Ordering::Relaxed);
    Ok(stats)
}

#[async_trait]
impl Backend for LiteBackend {
    fn name(&self) -> &str { "cpu" }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> { Ok(()) }

    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()> {
        let gguf = GgufReader::open(&spec.path)?;
        let sess = CpuSession::load(&gguf)?;
        self.weight_mb = sess.model.weight_bytes() / (1 << 20);
        let tokenizer = TokenizerWrapper::load_auto(&gguf, Some(&spec.tokenizer_path))?;
        let multi = sess.model.supports_multi();
        *self.session.lock().unwrap() = Some(sess);
        let tokenizer = Arc::new(tokenizer);
        self.tokenizer = Some(tokenizer.clone());
        let parallel = std::env::var("INFERNIX_PARALLEL").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        self.batch = if parallel > 1 && multi {
            tracing::info!("CPU backend: --parallel {parallel}, one decode pass for all active requests");
            Some(super::lite_batch::spawn(self.session.clone(), tokenizer, parallel))
        } else {
            if parallel > 1 {
                tracing::warn!("CPU backend: --parallel {parallel} needs an attention-only model without \
                                KV eviction; serving requests one at a time");
            }
            None
        };
        self.loaded = true;
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        *self.session.lock().unwrap() = None;
        self.tokenizer = None;
        self.loaded = false;
        Ok(())
    }

    fn is_loaded(&self) -> bool { self.loaded }

    async fn generate(&self, request: &RequestContext) -> Result<GenerationResult> {
        // Image requests take the session path (images attach to its prefill).
        if let Some(b) = self.batch.as_ref().filter(|_| request.images.is_empty()) {
            let start = std::time::Instant::now();
            let (tx, mut rx) = tokio::sync::mpsc::channel(256);
            b.submit(super::lite_batch::Job { req: request.clone(), tx })?;
            let mut tokens = Vec::new();
            let mut ttft_ms = 0.0;
            while let Some(t) = rx.recv().await {
                if tokens.is_empty() { ttft_ms = start.elapsed().as_secs_f64() * 1000.0; }
                tokens.push(t?);
            }
            let prompt_tokens = self.tokenizer.as_ref()
                .and_then(|t| t.encode(&request.prompt, true).ok()).map_or(0, |v| v.len());
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let n = tokens.len();
            return Ok(GenerationResult {
                request_id: request.request_id.clone(),
                model_id: request.model_id.clone(),
                tokens, prompt_tokens, completion_tokens: n, total_tokens: prompt_tokens + n,
                time_to_first_token_ms: ttft_ms, total_time_ms: ms,
                tokens_per_second: if ms > ttft_ms { n.saturating_sub(1) as f64 / ((ms - ttft_ms) / 1000.0) } else { 0.0 },
                backend_used: "cpu".into(), quant_used: "gguf".into(),
                finish_reason: if n >= request.max_tokens { "length" } else { "stop" }.into(),
            });
        }
        let tokenizer = self.tokenizer.clone()
            .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;
        let session = self.session.clone();
        let req = request.clone();
        let start = std::time::Instant::now();
        let (stats, tokens) = tokio::task::spawn_blocking(move || {
            let mut tokens = Vec::new();
            let s = run_request(&session, &tokenizer, &req, |t| { tokens.push(t); true });
            s.map(|s| (s, tokens))
        }).await.map_err(|e| InfernixError::BackendError(format!("CPU generate task: {e}")))??;
        let total_ms = start.elapsed().as_secs_f64() * 1000.0;
        let n = tokens.len();
        Ok(GenerationResult {
            request_id: request.request_id.clone(),
            model_id: request.model_id.clone(),
            tokens,
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: n,
            total_tokens: stats.prompt_tokens + n,
            time_to_first_token_ms: stats.prefill_secs * 1000.0,
            total_time_ms: total_ms,
            tokens_per_second: if stats.decode_secs > 0.0 { n as f64 / stats.decode_secs } else { 0.0 },
            backend_used: "cpu".into(),
            quant_used: "gguf".into(),
            finish_reason: stats.finish_reason.into(),
        })
    }

    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        if let Some(b) = self.batch.as_ref().filter(|_| request.images.is_empty()) {
            let (tx, rx) = tokio::sync::mpsc::channel(256);
            b.submit(super::lite_batch::Job { req: request.clone(), tx })?;
            return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
        }
        let tokenizer = self.tokenizer.clone()
            .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;
        let session = self.session.clone();
        let req = request.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(256);
        tokio::task::spawn_blocking(move || {
            // The stream ends when the channel closes (as the GPU backend's);
            // only an error is sent as an item.
            if let Err(e) = run_request(&session, &tokenizer, &req, |t| tx.blocking_send(Ok(t)).is_ok()) {
                let _ = tx.blocking_send(Err(e));
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) { (0, self.weight_mb) }
}
