//! Distributed backend — `inx serve --peers ...` / `--discover`: the OpenAI
//! API served from a pipeline ring of `inx worker` nodes (the same
//! [`DistModel`] `inx run --peers` drives).
//!
//! The ring is built when the model loads: workers from `--peers`
//! (`INX_PEERS`, comma-separated) and/or LAN discovery (`INX_DISCOVER`
//! seconds), layers split by each node's measured speed capped by its memory.
//! One request at a time; the ring keeps its KV (and, for hybrid models, a
//! state snapshot at the conversation boundary) between requests, so an
//! agent's growing conversation only prefills the new turn.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::{GgufReader, TokenizerWrapper};

use crate::backend::{Backend, TokenStream};
use crate::dist::head::DistModel;
use crate::sampler::Sampler;

/// Whether `serve` / `bench` were asked to run on a ring.
pub fn requested() -> bool {
    std::env::var("INX_PEERS").map(|v| !v.trim().is_empty()).unwrap_or(false)
        || std::env::var("INX_DISCOVER").map(|v| !v.trim().is_empty()).unwrap_or(false)
}

/// Peers from `INX_PEERS` plus any workers heard during `INX_DISCOVER` seconds.
pub fn ring_peers() -> Vec<String> {
    let mut peers: Vec<String> = std::env::var("INX_PEERS").unwrap_or_default()
        .split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if let Some(secs) = std::env::var("INX_DISCOVER").ok().and_then(|v| v.parse::<f64>().ok()) {
        eprintln!("[dist] listening {secs:.0}s for workers on the LAN...");
        for (addr, node) in crate::dist::node::discover(secs) {
            eprintln!("[dist]   found {addr} ({} {}, {:.1} GB)", node.node_id, node.os, node.mem_bytes as f64 / 1e9);
            if !peers.contains(&addr) { peers.push(addr); }
        }
    }
    peers
}

pub struct DistributedBackend {
    ring: Arc<Mutex<Option<DistModel>>>,
    tokenizer: Option<Arc<TokenizerWrapper>>,
    _config: InfernixConfig,
    loaded: bool,
}

impl DistributedBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self { ring: Arc::new(Mutex::new(None)), tokenizer: None, _config: config, loaded: false }
    }
}

/// One request on the ring; each drawn token goes to `emit` (false = stop).
fn run_request(ring: &Mutex<Option<DistModel>>, tokenizer: &TokenizerWrapper, request: &RequestContext,
               mut emit: impl FnMut(TokenOutput) -> bool) -> Result<(usize, usize, f64, f64, &'static str)> {
    let prompt = if !request.prompt.is_empty() { request.prompt.clone() }
                 else { infernix_model::chat_template::render_generic(&request.messages) };
    let ids = tokenizer.encode(&prompt, true)?;
    if ids.is_empty() { return Err(InfernixError::BackendError("empty prompt".into())); }
    let boundary = request.prompt_stable_len
        .filter(|&n| prompt.is_char_boundary(n))
        .and_then(|n| tokenizer.encode(&prompt[..n], true).ok())
        .filter(|p| !p.is_empty() && p.len() < ids.len() && ids.starts_with(p))
        .map(|p| p.len());
    let sampler = Sampler::from_params(crate::sampler::SamplingParams::from_request(request));
    let mut eos = tokenizer.eos_token_ids();
    if request.ignore_eos { eos.clear(); }
    let stops: Vec<String> = request.stop.clone().unwrap_or_default();
    let mut guard = ring.lock().map_err(|_| InfernixError::BackendError("ring poisoned".into()))?;
    let model = guard.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;

    let t0 = std::time::Instant::now();
    let (mut logits, cached) = model.prefill(&ids, boundary)?;
    let prefill_secs = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let mut seen = ids.clone();
    let mut dec = tokenizer.stream_decoder();
    let mut text = String::new();
    let mut finish = "length";
    for i in 0..request.max_tokens {
        let t = sampler.sample(&mut logits, &seen) as u32;
        if eos.contains(&t) { finish = "stop"; break; }
        seen.push(t);
        let piece = dec.push(t);
        text.push_str(&piece);
        let stop_hit = stops.iter().any(|s| !s.is_empty() && text.contains(s.as_str()));
        if !emit(TokenOutput { token_id: t, text: piece, finished: false, finish_reason: None, logprob: 0.0 }) || stop_hit {
            finish = "stop";
            break;
        }
        if i + 1 == request.max_tokens { break; }
        logits = model.forward(&[t], seen.len() - 1)?;
    }
    crate::LAST_PROMPT_TOKENS.store(ids.len(), std::sync::atomic::Ordering::Relaxed);
    crate::LAST_PROMPT_CACHED.store(cached, std::sync::atomic::Ordering::Relaxed);
    Ok((ids.len(), cached, prefill_secs, t1.elapsed().as_secs_f64(), finish))
}

#[async_trait]
impl Backend for DistributedBackend {
    fn name(&self) -> &str { "distributed" }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> { Ok(()) }

    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()> {
        let token = std::env::var("INX_DIST_TOKEN").ok().filter(|t| !t.is_empty())
            .ok_or_else(|| InfernixError::BackendError(
                "--peers/--discover need --dist-token (or INX_DIST_TOKEN), the secret the workers were started with".into()))?;
        let peers = ring_peers();
        if peers.is_empty() {
            return Err(InfernixError::BackendError("no workers: give --peers or start `inx worker` nodes on the LAN".into()));
        }
        let mem = std::env::var("INX_DIST_MEM_GB").ok().and_then(|v| v.parse::<f64>().ok());
        let head = crate::dist::node::local_node("head", mem);
        let path = std::path::PathBuf::from(&spec.path);
        let t0 = std::time::Instant::now();
        let ring = tokio::task::spawn_blocking(move || DistModel::build(&path, &peers, &token, &head)).await
            .map_err(|e| InfernixError::BackendError(format!("ring build task: {e}")))??;
        eprintln!("[dist] ring ready in {:.1}s", t0.elapsed().as_secs_f64());
        let gguf = GgufReader::open(&spec.path)?;
        let tokenizer = TokenizerWrapper::load_auto(&gguf, Some(&spec.tokenizer_path))?;
        *self.ring.lock().unwrap() = Some(ring);
        self.tokenizer = Some(Arc::new(tokenizer));
        self.loaded = true;
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        *self.ring.lock().unwrap() = None;
        self.tokenizer = None;
        self.loaded = false;
        Ok(())
    }

    fn is_loaded(&self) -> bool { self.loaded }

    async fn generate(&self, request: &RequestContext) -> Result<GenerationResult> {
        let tokenizer = self.tokenizer.clone()
            .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;
        let ring = self.ring.clone();
        let req = request.clone();
        let start = std::time::Instant::now();
        let (stats, tokens) = tokio::task::spawn_blocking(move || {
            let mut tokens = Vec::new();
            run_request(&ring, &tokenizer, &req, |t| { tokens.push(t); true }).map(|s| (s, tokens))
        }).await.map_err(|e| InfernixError::BackendError(format!("ring generate task: {e}")))??;
        let (prompt_tokens, _cached, prefill_secs, decode_secs, finish) = stats;
        let n = tokens.len();
        Ok(GenerationResult {
            request_id: request.request_id.clone(),
            model_id: request.model_id.clone(),
            tokens,
            prompt_tokens,
            completion_tokens: n,
            total_tokens: prompt_tokens + n,
            time_to_first_token_ms: prefill_secs * 1000.0,
            total_time_ms: start.elapsed().as_secs_f64() * 1000.0,
            tokens_per_second: if decode_secs > 0.0 { n as f64 / decode_secs } else { 0.0 },
            backend_used: "distributed".into(),
            quant_used: "gguf".into(),
            finish_reason: finish.into(),
        })
    }

    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        let tokenizer = self.tokenizer.clone()
            .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;
        let ring = self.ring.clone();
        let req = request.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(256);
        tokio::task::spawn_blocking(move || {
            if let Err(e) = run_request(&ring, &tokenizer, &req, |t| tx.blocking_send(Ok(t)).is_ok()) {
                let _ = tx.blocking_send(Err(e));
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
