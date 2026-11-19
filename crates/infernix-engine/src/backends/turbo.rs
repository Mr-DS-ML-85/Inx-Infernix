//! Turbo Backend — GPU inference with custom quantized GEMV kernels.
//!
//! Features:
//! - Custom Q4_K GEMV kernels (no cuBLAS — direct quantized multiplication)
//! - f32 GEMV for Q/K/V/O projections
//! - CUDA RMSNorm, RoPE, FlashAttention, SiLU/add/mul kernels (all GPU)
//! - No CPU roundtrips — all operations stay on GPU
//! - Supports FP16, FP8, INT4, Q4_K_M weights
//! - RTX 4060 (Ada Lovelace) compatible

use infernix_core::InfernixConfig;
#[cfg(feature = "cuda")]
use async_trait::async_trait;
#[cfg(feature = "cuda")]
use infernix_core::*;
#[cfg(feature = "cuda")]
use infernix_core::error::Result;
#[cfg(feature = "cuda")]
use infernix_model::{GgufReader, TokenizerWrapper};

#[cfg(feature = "cuda")]
use crate::backend::{Backend, TokenStream};
#[cfg(feature = "cuda")]
use crate::llama_cuda::LlamaGpuModel;
#[cfg(feature = "cuda")]
use crate::sampler::{Sampler, SamplingParams};

/// GPU backend with custom quantized GEMV kernels (no cuBLAS).
#[cfg(feature = "cuda")]
pub struct TurboBackend {
    // Arc so a streaming request can run generation on a blocking thread.
    model: std::sync::Arc<std::sync::Mutex<Option<LlamaGpuModel>>>,
    tokenizer: std::sync::Arc<std::sync::Mutex<Option<TokenizerWrapper>>>,
    loaded: std::sync::atomic::AtomicBool,
    /// `--parallel N`: the concurrent-serving worker (None = one request at a time).
    batch: Option<super::turbo_batch::BatchHandle>,
}

#[cfg(feature = "cuda")]
impl TurboBackend {
    pub fn new(_config: InfernixConfig) -> Self {
        Self {
            model: std::sync::Arc::new(std::sync::Mutex::new(None)),
            tokenizer: std::sync::Arc::new(std::sync::Mutex::new(None)),
            loaded: std::sync::atomic::AtomicBool::new(false),
            batch: None,
        }
    }
}

#[cfg(feature = "cuda")]
#[async_trait]
impl Backend for TurboBackend {
    fn name(&self) -> &str {
        "turbo"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        if !infernix_tensor::cuda::is_cuda_available() {
            return Err(InfernixError::BackendError("CUDA not available".into()));
        }
        Ok(())
    }

    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()> {
        let gguf = GgufReader::open(&spec.path)?;
        let mut model = LlamaGpuModel::from_gguf(&gguf, 0)?;

        // MTP (NextN) speculative drafting: only when the operator asked for
        // it (--spec-type draft-mtp → INFERNIX_SPEC_TYPE) and the GGUF
        // actually carries nextn.* tensors. A missing set falls back to plain
        // autoregressive decode with a warning, never an error.
        model.opusedge_attach_oracle(&gguf);
        if crate::mtp::mtp_requested() && model.mtp.is_none() {
            if let Err(e) = model.load_mtp_from_gguf(&gguf) {
                tracing::warn!("--spec-type draft-mtp: NextN drafting unavailable: {e}");
            }
        }

        // Report what was actually LOADED, not what was requested. `spec` is
        // the caller's request descriptor and the server leaves its dims at
        // zero, so this line printed "0 layers, 0 hidden" for every model —
        // a fabricated pair of numbers sitting directly beneath the real
        // loader's correct output.
        let (n_layers, hidden) = model.dims_for_report();

        // Tokenizer: sidecar if present, otherwise built straight from the GGUF.
        let tokenizer = TokenizerWrapper::load_auto(&gguf, Some(&spec.tokenizer_path))?;

        // `--parallel N`: reserve N KV slots and serve concurrent requests
        // through batched decode steps.
        let _ = model.prepare_batching();
        let parallel = std::env::var("INFERNIX_PARALLEL").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(1)
            .min(model.max_batch_slots());
        let mut batch_ok = false;
        if parallel >= 2 {
            if !model.batch_decode_capable() {
                let why = model.batch_decode_reject_reasons();
                eprintln!("[parallel] --parallel {parallel}: this model/KV setup has no batched decode, \
                           serving one request at a time:");
                for r in why { eprintln!("[parallel]   - {r}"); }
            } else {
                match model.paged_reserve_slots(parallel) {
                    Ok(()) => { batch_ok = true; }
                    Err(e) => eprintln!("[parallel] slots unavailable ({e}); serving one request at a time"),
                }
            }
        }
        *self.model.lock().unwrap() = Some(model);
        *self.tokenizer.lock().unwrap() = Some(tokenizer);
        if batch_ok {
            let worker_tok = TokenizerWrapper::load_auto(&gguf, Some(&spec.tokenizer_path))?;
            self.batch = Some(super::turbo_batch::spawn(self.model.clone(), self.tokenizer.clone(),
                                                        worker_tok, parallel));
            eprintln!("[parallel] {parallel} concurrent requests (batched decode, one KV slot each)");
        }
        self.loaded.store(true, std::sync::atomic::Ordering::Relaxed);

        tracing::info!("Turbo backend loaded: {} layers, {} hidden, CUDA", n_layers, hidden);
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        *self.model.lock().unwrap() = None;
        *self.tokenizer.lock().unwrap() = None;
        self.loaded.store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn spec_decode_stats(&self) -> Option<(u64, u64, u64)> {
        let model = self.model.lock().unwrap();
        let m = model.as_ref()?;
        let mtp = m.mtp.as_ref()?;
        Some((
            m.mtp_stats_accepted,
            m.mtp_stats_drafted,
            mtp.stats.total_steps,
        ))
    }

    async fn generate(&self, request: &RequestContext) -> Result<GenerationResult> {
        if let Some(b) = self.batch.as_ref() {
            // Through the worker, collected.
            let start = std::time::Instant::now();
            let (tx, mut rx) = tokio::sync::mpsc::channel(256);
            b.submit(super::turbo_batch::Job { req: request.clone(), tx })?;
            let mut tokens = Vec::new();
            // First token's arrival splits prompt from generation for the
            // llama.cpp-style `timings` the API reports.
            let mut ttft_ms = 0.0;
            while let Some(t) = rx.recv().await {
                if tokens.is_empty() { ttft_ms = start.elapsed().as_secs_f64() * 1000.0; }
                tokens.push(t?);
            }
            let prompt_tokens = self.tokenizer.lock().unwrap().as_ref()
                .map(|t| t.encode(&request.prompt, true).map(|v| v.len()).unwrap_or(0)).unwrap_or(0);
            let completion_tokens = tokens.len();
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(GenerationResult {
                request_id: request.request_id.clone(),
                model_id: request.model_id.clone(),
                tokens, prompt_tokens, completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                time_to_first_token_ms: ttft_ms, total_time_ms: ms,
                tokens_per_second: if ms > 0.0 { completion_tokens as f64 / (ms / 1000.0) } else { 0.0 },
                backend_used: "turbo".to_string(), quant_used: "none".to_string(),
                finish_reason: if completion_tokens >= request.max_tokens { "length" } else { "stop" }.to_string(),
            });
        }
        run_request(&self.model, &self.tokenizer, request, None)
    }

    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        if let Some(b) = self.batch.as_ref() {
            let (tx, rx) = tokio::sync::mpsc::channel(256);
            b.submit(super::turbo_batch::Job { req: request.clone(), tx })?;
            return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
        }
        // Real streaming: generation runs on a blocking thread and each token
        // goes out as soon as it is committed. A closed channel (client gone)
        // stops generation at the next token.
        let (tx, rx) = tokio::sync::mpsc::channel(256);
        let (model, tok, req) = (self.model.clone(), self.tokenizer.clone(), request.clone());
        tokio::task::spawn_blocking(move || {
            let tx2 = tx.clone();
            let mut cb = |out: TokenOutput| tx2.blocking_send(Ok(out)).is_ok();
            if let Err(e) = run_request(&model, &tok, &req, Some(&mut cb)) {
                let _ = tx.blocking_send(Err(e));
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        let model = self.model.lock().unwrap();
        if let Some(model) = model.as_ref() {
            let vram_mb = (model.spec.num_layers as f64 * model.spec.hidden_size as f64 *
                model.spec.hidden_size as f64 * 4.0 / 1024.0 / 1024.0) as usize;
            (vram_mb, 0)
        } else {
            (0, 0)
        }
    }
}

/// [`run_request`] for the batch worker's exclusive path.
#[cfg(feature = "cuda")]
pub(crate) fn run_request_pub(
    model_m: &std::sync::Mutex<Option<LlamaGpuModel>>,
    tok_m: &std::sync::Mutex<Option<TokenizerWrapper>>,
    request: &RequestContext,
    on_token: Option<&mut dyn FnMut(TokenOutput) -> bool>,
) -> Result<GenerationResult> {
    run_request(model_m, tok_m, request, on_token)
}

/// One request end to end. `on_token` (streaming) receives every token as soon
/// as generation commits it, already detokenized; returning false stops early.
#[cfg(feature = "cuda")]
fn run_request(
model_m: &std::sync::Mutex<Option<LlamaGpuModel>>,
tok_m: &std::sync::Mutex<Option<TokenizerWrapper>>,
request: &RequestContext,
mut on_token: Option<&mut dyn FnMut(TokenOutput) -> bool>,
) -> Result<GenerationResult> {
    let start = std::time::Instant::now();

    let tokenizer = tok_m.lock().unwrap();
    let tokenizer = tokenizer.as_ref()
        .ok_or_else(|| InfernixError::BackendError("No tokenizer loaded".into()))?;

    // Tokenize the prompt; images (`image_url`, --mmproj) are encoded before
    // the model lock, since the vision tower runs on the CPU for seconds.
    let mut prompt_ids = tokenizer.encode(&request.prompt, true)?;
    let images = crate::vision::attach(&mut prompt_ids, tokenizer.token_to_id("<|image_pad|>"), &request.images)?;

    let mut model = model_m.lock().unwrap();
    let model = model.as_mut()
        .ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
    for (at, e) in images { model.set_image(at, e)?; }
    let prompt_tokens = prompt_ids.len();
    // Conversation/generation-tail boundary in TOKENS, trusted only when the
    // stable text tokenizes to an exact prefix of the full prompt.
    let boundary = request.prompt_stable_len
        .filter(|&n| request.prompt.is_char_boundary(n))
        .and_then(|n| tokenizer.encode(&request.prompt[..n], true).ok())
        .filter(|p| !p.is_empty() && p.len() < prompt_ids.len() && prompt_ids.starts_with(p))
        .map(|p| p.len());
    if infernix_core::env_on("INFERNIX_DEBUG_TOKENS") {
        eprintln!("  [PREFIX] stable_len {:?} of {} bytes -> boundary {:?} of {} tokens",
                  request.prompt_stable_len, request.prompt.len(), boundary, prompt_ids.len());
    }
    model.set_prompt_boundary(boundary);
    // OpusEdge CAL: the integrity tier follows what the request is.
    model.opusedge_set_prompt(&request.prompt);

    // Generation: pass the model's REAL stop-token set so we cut off at
    // `<|im_end|>` / `<|eot_id|>` / `<end_of_turn>` / `<|end|>` /
    // `<|endoftext|>` — not just at the legacy Llama EOS=2. Without this
    // the chat completion API runs to `max_tokens` and the response keeps
    // emitting "Human: ..." continuation patterns past the assistant turn.
    let eos_ids = tokenizer.eos_token_ids();

    // Sampling. Every per-request knob (temperature / top_p / top_k /
    // min_p / typical_p / penalties / repeat_last_n / seed) reaches the
    // decode loop through here. Before this the serve path called
    // `generate_with_eos`, which is hardcoded greedy, so all of them were
    // silently dropped. `Sampler::is_greedy()` keeps the on-device argmax
    // fast path when the request does not actually ask for sampling.
    let sampler = Sampler::from_params(SamplingParams::from_request(request));

    // Structured output (SGLang §4). The vocab map is only built when a
    // grammar was actually requested, and the tokenizer caches it, so
    // non-grammar requests pay nothing. An unsupported grammar kind is a
    // hard error — quietly applying a weaker constraint than the caller
    // asked for would produce output that looks conformant and is not.
    let mut grammar = match request.grammar.as_ref() {
        Some(spec) => Some(
            crate::grammar::compile(spec, tokenizer.vocab_map())
                .map_err(InfernixError::InvalidRequest)?,
        ),
        None => None,
    };

    // `stop` substrings now reach the CUDA decode loop. They used to be
    // consulted only by the CPU Lite backend, so on this path — the one
    // every GPU deployment uses — they were silently ignored and generation
    // ran to max_tokens with the stop text embedded in the reply.
    // Streaming: detokenize as tokens are committed and hold one back so
    // a character left half-assembled at the end lands on the last token.
    let streaming = on_token.is_some();
    let mut sdec = tokenizer.stream_decoder();
    let mut pending: Option<TokenOutput> = None;
    let mut sink = |id: u32| -> bool {
        let out = TokenOutput { token_id: id, text: sdec.push(id), finished: false,
                                finish_reason: None, logprob: 0.0 };
        match (pending.replace(out), on_token.as_mut()) {
            (Some(prev), Some(cb)) => cb(prev),
            _ => true,
        }
    };
    let all_token_ids = model.generate_sampled_stream(
        &prompt_ids,
        request.max_tokens,
        &eos_ids,
        Some(&sampler),
        grammar.as_deref_mut().map(|g| g as &mut dyn crate::grammar::GrammarBackend),
        request.stop.as_deref().unwrap_or(&[]),
        Some(tokenizer),
        if streaming { Some(&mut sink) } else { None },
    )?;
    drop(sink);
    if let (Some(mut last), Some(cb)) = (pending.take(), on_token.as_mut()) {
        last.text.push_str(&sdec.flush());
        cb(last);
    }

    // Extract the newly-generated ids. Per-token detokenize happens in the
    // TokenOutput loop below, so we do NOT decode the whole span here — a
    // dead `let text = tokenizer.decode(...)` used to sit here and paid a
    // full-response detokenize on every request whose result was thrown
    // away. Removed 2026-07-07 (dead code + wasted work in one).
    let generated_ids = &all_token_ids[prompt_tokens..];

    let completion_tokens = generated_ids.len();
    let total_tokens = prompt_tokens + completion_tokens;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let tokens_per_second = if elapsed_ms > 0.0 {
        completion_tokens as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    // Build token outputs.
    //
    // Detokenized through a StreamDecoder, not `decode(&[id])` per token.
    // Byte-level BPE splits a 4-byte emoji across two or more tokens, and
    // decoding each in isolation hands the decoder an incomplete byte
    // sequence which it replaces with U+FFFD — permanently, inside the
    // tokenizer, before the caller ever sees the bytes. That is how `☀️`
    // reached clients as `��️` while the ASCII and 3-byte CJK either side
    // of it (whole tokens, so decodable alone) came through clean.
    //
    // The decoder emits nothing for a token that only half-completes a
    // character and emits the whole character once the run closes, so a
    // consumer that concatenates `text` gets exactly the right string.
    let mut dec = tokenizer.stream_decoder();
    let dbg_tok = infernix_core::env_on("INFERNIX_DEBUG_TOKENS");
    let mut tokens: Vec<TokenOutput> = generated_ids.iter().map(|&id| {
        let piece = dec.push(id);
        if dbg_tok {
            eprintln!("[gen] id={id} piece={piece:?} whole={:?}", tokenizer.decode(&[id]));
        }
        TokenOutput {
            token_id: id,
            text: piece,
            finished: false,
            finish_reason: None,
            logprob: 0.0,
        }
    }).collect();
    // A character left half-assembled at end of turn is surfaced on the
    // last token rather than dropped.
    let tail = dec.flush();
    if !tail.is_empty() {
        if let Some(last) = tokens.last_mut() { last.text.push_str(&tail); }
    }

    Ok(GenerationResult {
        request_id: request.request_id.clone(),
        model_id: request.model_id.clone(),
        tokens,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        time_to_first_token_ms: crate::LAST_PREFILL_US.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0,
        total_time_ms: elapsed_ms,
        tokens_per_second,
        backend_used: "turbo".to_string(),
        quant_used: "none".to_string(),
        // OpenAI semantics: "length" when the cap ended the turn, "stop" for
        // an end-of-turn token or a stop string.
        finish_reason: if completion_tokens >= request.max_tokens
            && !generated_ids.last().is_some_and(|t| eos_ids.contains(t))
        { "length" } else { "stop" }.to_string(),
    })
}

/// Stub when CUDA not available.
#[cfg(not(feature = "cuda"))]
pub struct TurboBackend;

#[cfg(not(feature = "cuda"))]
impl TurboBackend {
    pub fn new(_config: InfernixConfig) -> Self { Self }
}
