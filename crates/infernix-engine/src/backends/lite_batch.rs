//! Concurrent serving for the CPU backend (`--parallel N`, llama-server `-np`).
//!
//! One worker thread owns the model between steps. Each admitted request gets
//! its own KV cache (`SeqKv`); its prompt is prefilled with that cache swapped
//! into the model, and from then on every decoding request advances one token
//! per step through `run_layers_multi`: one pass over the weights for all of
//! them. CPU decode is limited by how fast the weights stream from RAM, so N
//! requests per pass is up to N times the aggregate throughput of serving them
//! one after another.

use std::sync::{Arc, Mutex};

use infernix_core::error::Result;
use infernix_core::{InfernixError, RequestContext, TokenOutput};
use infernix_model::TokenizerWrapper;

use crate::cpu_session::CpuSession;
use crate::llama::SeqKv;
use crate::sampler::{Sampler, SamplingParams};

pub(crate) type TokenTx = tokio::sync::mpsc::Sender<Result<TokenOutput>>;

pub(crate) struct Job {
    pub req: RequestContext,
    pub tx: TokenTx,
}

pub(crate) struct BatchHandle {
    tx: std::sync::mpsc::Sender<Job>,
}

impl BatchHandle {
    pub fn submit(&self, job: Job) -> Result<()> {
        self.tx.send(job).map_err(|_| InfernixError::BackendError("CPU batch worker stopped".into()))
    }
}

/// One admitted request: prefilling while `filled < prompt.len()`, then
/// decoding.
struct Active<'t> {
    kv: SeqKv,
    prompt: Vec<u32>,
    filled: usize,
    /// The token the next step forwards and its position.
    last: u32,
    pos: usize,
    seen: Vec<u32>,
    generated: usize,
    max_new: usize,
    sampler: Sampler,
    eos: Vec<u32>,
    stop: Vec<String>,
    text: String,
    dec: infernix_model::tokenizer::StreamDecoder<'t>,
    /// Recurrent models: where the conversation part of the prompt ends
    /// (prompt-cache checkpoint), and the checkpoints taken.
    boundary: Option<usize>,
    ckpts: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)>,
    /// `--grammar` / json_schema / regex constraint, per request.
    grammar: Option<Box<dyn crate::grammar::GrammarBackend + Send + 't>>,
    tx: TokenTx,
}

impl Active<'_> {
    /// Draw the next token from `logits` under this request's sampler and
    /// grammar, and advance the grammar past it.
    fn draw(&mut self, logits: &mut [f32]) -> u32 {
        let g = self.grammar.as_deref_mut().map(|g| g as &mut dyn crate::grammar::GrammarBackend);
        let t = self.sampler.sample_constrained(logits, &self.seen, g) as u32;
        if let Some(g) = self.grammar.as_deref_mut() { g.accept_token_id(t); }
        t
    }
}

use crate::cpu_session::prefill_chunk;

/// `--parallel-prefill-chunk`: prompt tokens a new request prefills per
/// scheduler step while others decode (default 256; 0 = the whole prompt).
fn parallel_prefill_chunk() -> usize {
    std::env::var("INFERNIX_PARALLEL_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
}

pub(crate) fn spawn(session: Arc<Mutex<Option<CpuSession>>>, tok: Arc<TokenizerWrapper>, slots: usize) -> BatchHandle {
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("inx-cpu-batch".into())
        .spawn(move || worker(session, tok, slots, rx))
        .expect("spawn CPU batch worker");
    BatchHandle { tx }
}

fn worker(session: Arc<Mutex<Option<CpuSession>>>, tok: Arc<TokenizerWrapper>, slots: usize,
          rx: std::sync::mpsc::Receiver<Job>) {
    let tok: &TokenizerWrapper = &tok;
    let mut active: Vec<Active> = Vec::new();
    loop {
        // Block only when there is nothing to do.
        let mut jobs = Vec::new();
        if active.is_empty() {
            match rx.recv() { Ok(j) => jobs.push(j), Err(_) => return }
        }
        while active.len() + jobs.len() < slots {
            match rx.try_recv() { Ok(j) => jobs.push(j), Err(_) => break }
        }
        for job in jobs {
            let tx = job.tx.clone();
            match admit(&session, tok, job) {
                Ok(a) => active.push(a),
                Err(e) => { let _ = tx.blocking_send(Err(e)); }
            }
        }
        if active.is_empty() { continue; }

        // Prefill one chunk of the oldest prompt still prefilling: the whole
        // remainder when nothing is decoding (best time to first token), else
        // at most --parallel-prefill-chunk tokens so streams keep moving.
        let decoding = active.iter().any(|a| a.filled == a.prompt.len());
        if let Some(i) = active.iter().position(|a| a.filled < a.prompt.len()) {
            let ppc = parallel_prefill_chunk();
            let budget = if decoding && ppc > 0 { ppc } else { usize::MAX };
            match prefill_step(&session, &mut active[i], budget) {
                Ok(true) => {}
                Ok(false) => { retire(&session, active.remove(i)); }
                Err(e) => { let a = active.remove(i); let _ = a.tx.blocking_send(Err(e)); }
            }
        }
        // A sequence whose context is full shifts (--context-shift) or ends.
        let mut full = Vec::new();
        if let Ok(mut g) = session.lock() {
            if let Some(s) = g.as_mut() {
                let n_ctx = s.n_ctx();
                for (i, a) in active.iter_mut().enumerate() {
                    if a.filled < a.prompt.len() || a.pos < n_ctx { continue; }
                    s.model.swap_seq_kv(&mut a.kv);
                    let shifted = s.shift_now();
                    s.model.swap_seq_kv(&mut a.kv);
                    match shifted {
                        Some((_, d)) => { a.pos -= d; a.ckpts.clear(); }
                        None => full.push(i),
                    }
                }
            }
        }
        for i in full.into_iter().rev() { retire(&session, active.remove(i)); }
        let dec: Vec<usize> = (0..active.len()).filter(|&i| active[i].filled == active[i].prompt.len()).collect();
        if dec.is_empty() { continue; }

        // One decode step for every decoding request.
        let step: Result<Vec<Vec<f32>>> = (|| {
            let mut g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
            let s = g.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
            let m = &mut s.model;
            let toks: Vec<u32> = dec.iter().map(|&i| active[i].last).collect();
            let pos: Vec<usize> = dec.iter().map(|&i| active[i].pos).collect();
            let mut seqs: Vec<&mut SeqKv> = active.iter_mut().filter(|a| a.filled == a.prompt.len())
                .map(|a| &mut a.kv).collect();
            let h = crate::cpu_moe::in_pool(|| { let e = m.embed(&toks); m.run_layers_multi(e, &pos, &mut seqs) });
            let nr = m.norm_rows(&h);
            let lg = crate::cpu_moe::in_pool(|| m.lm_head_rows(&nr, toks.len()));
            let v = m.spec.vocab_size;
            Ok(lg.chunks(v).map(|c| c.to_vec()).collect())
        })();
        let rows = match step {
            Ok(r) => r,
            Err(e) => {
                let msg = e.to_string();
                for a in active.drain(..) { let _ = a.tx.blocking_send(Err(InfernixError::BackendError(msg.clone()))); }
                continue;
            }
        };
        let mut done = Vec::new();
        for (j, mut row) in rows.into_iter().enumerate() {
            let i = dec[j];
            let a = &mut active[i];
            a.pos += 1;
            let t = a.draw(&mut row);
            if !emit(a, t) { done.push(i); }
        }
        for i in done.into_iter().rev() { retire(&session, active.remove(i)); }
    }
}

/// A request is done: park its sequence in the prompt cache.
fn retire(session: &Mutex<Option<CpuSession>>, a: Active) {
    if let Ok(mut g) = session.lock() {
        if let Some(s) = g.as_mut() {
            // The KV holds `seen` minus at most the last drawn token, unless
            // a context shift dropped some (then it is not a prefix of it).
            let n = a.kv.len();
            if n <= a.seen.len() && n + 1 >= a.seen.len() { s.park(a.kv, a.seen[..n].to_vec(), a.ckpts); }
        }
    }
}

/// Push `t` to the request; false when it is finished.
fn emit(a: &mut Active, t: u32) -> bool {
    if a.eos.contains(&t) { return false; }
    a.seen.push(t);
    a.last = t;
    a.generated += 1;
    let piece = a.dec.push(t);
    a.text.push_str(&piece);
    let stop_hit = a.stop.iter().any(|s| !s.is_empty() && a.text.ends_with(s.as_str()));
    let out = TokenOutput { token_id: t, text: piece, finished: false, finish_reason: None, logprob: 0.0 };
    if a.tx.blocking_send(Ok(out)).is_err() { return false; } // client gone
    !(stop_hit || a.generated >= a.max_new)
}

/// Tokenize `job` into a request with a fresh KV cache; `prefill_step`
/// fills it over the next scheduler steps.
fn admit<'t>(session: &Mutex<Option<CpuSession>>, tok: &'t TokenizerWrapper, job: Job) -> Result<Active<'t>> {
    let Job { req, tx } = job;
    let prompt = if !req.prompt.is_empty() { req.prompt.clone() }
                 else { infernix_model::chat_template::render_generic(&req.messages) };
    let ids = tok.encode(&prompt, true)?;
    if ids.is_empty() { return Err(InfernixError::InvalidRequest("empty prompt".into())); }
    {
        let g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
        let n_ctx = g.as_ref().map_or(usize::MAX, |s| s.n_ctx());
        if ids.len() >= n_ctx {
            return Err(InfernixError::InvalidRequest(format!(
                "the prompt is {} tokens, the context (-c) holds {n_ctx}", ids.len())));
        }
    }
    let grammar = match req.grammar.as_ref() {
        Some(spec) => Some(crate::grammar::compile(spec, tok.vocab_map()).map_err(InfernixError::InvalidRequest)?),
        None => None,
    };
    // Start from the cached sequence sharing the longest prefix (--cache-ram).
    let (kv, filled) = {
        let mut g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
        let s = g.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
        match s.cached_prefix(&ids) { Some(c) => c, None => (s.model.new_seq_kv()?, 0) }
    };
    crate::LAST_PROMPT_CACHED.store(filled, std::sync::atomic::Ordering::Relaxed);
    let boundary = req.prompt_stable_len
        .filter(|&n| prompt.is_char_boundary(n))
        .and_then(|n| tok.encode(&prompt[..n], true).ok())
        .filter(|p| !p.is_empty() && p.len() < ids.len() && ids.starts_with(p))
        .map(|p| p.len());
    Ok(Active {
        kv, last: 0, pos: ids.len(), seen: ids.clone(), prompt: ids, filled, generated: 0,
        max_new: req.max_tokens.max(1),
        eos: if req.ignore_eos { Vec::new() } else { tok.eos_token_ids() },
        stop: req.stop.clone().unwrap_or_default(), text: String::new(), dec: tok.stream_decoder(),
        sampler: Sampler::from_params(SamplingParams::from_request(&req)), grammar, tx,
        boundary, ckpts: Vec::new(),
    })
}

/// Prefill up to `budget` more prompt tokens of `a` (in -ub chunks, its KV
/// swapped into the model); once the prompt is complete, sample and emit the
/// first token. False when the request is already finished.
fn prefill_step(session: &Mutex<Option<CpuSession>>, a: &mut Active, budget: usize) -> Result<bool> {
    let mut g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
    let s = g.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
    let m = &mut s.model;
    let stop = a.filled.saturating_add(budget).min(a.prompt.len());
    m.swap_seq_kv(&mut a.kv);
    let mut logits = Vec::new();
    let recurrent = m.is_recurrent();
    while a.filled < stop {
        let mut end = (a.filled + prefill_chunk()).min(stop);
        // Recurrent state cannot rewind: stop at the conversation boundary to
        // checkpoint it there for the prompt cache.
        if let Some(b) = a.boundary.filter(|&b| recurrent && a.filled < b) { end = end.min(b); }
        let (p, chunk) = (a.filled, &a.prompt[a.filled..end]);
        let h = crate::cpu_moe::in_pool(|| { let e = m.embed(chunk); m.run_layers(e, p, chunk.len()) });
        if end == a.prompt.len() { logits = m.head_logits(&h, chunk.len()); }
        a.filled = end;
        if recurrent && (Some(end) == a.boundary || end == a.prompt.len()) {
            a.ckpts.push((end, m.state_snapshot()));
        }
    }
    m.swap_seq_kv(&mut a.kv);
    drop(g);
    if a.filled < a.prompt.len() { return Ok(true); }
    let first = a.draw(&mut logits);
    Ok(emit(a, first))
}
