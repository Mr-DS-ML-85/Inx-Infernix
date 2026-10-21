//! Concurrent serving for the Turbo backend (`--parallel N`, llama-server
//! `-np`). One worker thread owns the model between steps: it admits requests
//! into reserved KV slots (one paged block-table row each), prefills each new
//! request in its own slot, then advances every active request by one token
//! per step with `forward_decode_batch` — one pass over the weights for all of
//! them. Requests the batched step cannot serve (grammar-constrained ones) run
//! alone in slot 0 through the ordinary single-sequence path once the batch
//! has drained.

#![cfg(feature = "cuda")]

use std::sync::{Arc, Mutex};

use infernix_core::error::Result;
use infernix_core::{InfernixError, RequestContext, TokenOutput};
use infernix_model::TokenizerWrapper;

use crate::llama_cuda::LlamaGpuModel;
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
        self.tx.send(job).map_err(|_| InfernixError::BackendError("batch worker stopped".into()))
    }
}

/// One request in a slot.
struct Active<'t> {
    slot: usize,
    tokens: Vec<u32>,
    /// Position of `tokens.last()` (the token the next step forwards).
    pos: usize,
    generated: usize,
    max_new: usize,
    sampler: Sampler,
    eos: Vec<u32>,
    stop: Vec<String>,
    text: String,
    dec: infernix_model::tokenizer::StreamDecoder<'t>,
    tx: TokenTx,
}

/// Start the worker. `model` must already have `slots` reserved.
pub(crate) fn spawn(
    model: Arc<Mutex<Option<LlamaGpuModel>>>,
    shared_tok: Arc<Mutex<Option<TokenizerWrapper>>>,
    worker_tok: TokenizerWrapper,
    slots: usize,
) -> BatchHandle {
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("inx-batch".into())
        .spawn(move || worker(model, shared_tok, worker_tok, slots, rx))
        .expect("spawn batch worker");
    BatchHandle { tx }
}

fn worker(
    model: Arc<Mutex<Option<LlamaGpuModel>>>,
    shared_tok: Arc<Mutex<Option<TokenizerWrapper>>>,
    tok: TokenizerWrapper,
    slots: usize,
    rx: std::sync::mpsc::Receiver<Job>,
) {
    let tok = &tok;
    let mut pending: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    let mut active: Vec<Active> = Vec::new();
    loop {
        // Collect new jobs: block only when there is nothing to do.
        if active.is_empty() && pending.is_empty() {
            match rx.recv() { Ok(j) => pending.push_back(j), Err(_) => return }
        }
        while let Ok(j) = rx.try_recv() { pending.push_back(j); }

        // Exclusive request at the head: wait for the batch to drain, then run
        // it alone in slot 0 through the full single-sequence path.
        if pending.front().map_or(false, |j| j.req.grammar.is_some()) {
            if active.is_empty() {
                let job = pending.pop_front().unwrap();
                run_exclusive(&model, &shared_tok, job);
            }
        } else {
            // Admit into free slots (lowest first, so columns stay compact).
            while active.len() < slots && pending.front().map_or(false, |j| j.req.grammar.is_none()) {
                let job = pending.pop_front().unwrap();
                let slot = (0..slots).find(|s| active.iter().all(|a| a.slot != *s)).unwrap();
                match admit(&model, tok, slot, job) {
                    Ok(Some(a)) => active.push(a),
                    Ok(None) => {}
                    Err((tx, e)) => { let _ = tx.blocking_send(Err(e)); }
                }
            }
        }
        if active.is_empty() { continue; }

        // One batched decode step. Column c is slot c, so idle slots below the
        // highest active one ride along with a dummy token at position 0.
        let width = active.iter().map(|a| a.slot).max().unwrap() + 1;
        let mut toks = vec![0u32; width];
        let mut pos = vec![0usize; width];
        for a in &active { toks[a.slot] = *a.tokens.last().unwrap(); pos[a.slot] = a.pos; }
        let step: Result<Vec<Vec<f32>>> = (|| {
            let mut g = model.lock().unwrap();
            let m = g.as_mut().ok_or_else(|| InfernixError::BackendError("no model".into()))?;
            m.set_active_slot(None);
            m.forward_decode_batch(&toks, &pos)?;
            let rows: Vec<usize> = active.iter().map(|a| a.slot).collect();
            m.batch_logits_rows(&rows)
        })();
        let logits = match step {
            Ok(l) => l,
            Err(e) => {
                let msg = e.to_string();
                let mut g = model.lock().unwrap();
                for a in active.drain(..) {
                    if let Some(m) = g.as_mut() { m.paged_slot_free(a.slot); }
                    let _ = a.tx.blocking_send(Err(InfernixError::BackendError(msg.clone())));
                }
                continue;
            }
        };
        let mut done: Vec<usize> = Vec::new();
        for (i, (a, mut lg)) in active.iter_mut().zip(logits).enumerate() {
            a.pos += 1;
            let t = a.sampler.sample(&mut lg, &a.tokens) as u32;
            if !emit(a, t) { done.push(i); }
        }
        for i in done.into_iter().rev() {
            let a = active.remove(i);
            let mut g = model.lock().unwrap();
            if let Some(m) = g.as_mut() { m.paged_slot_free(a.slot); }
        }
    }
}

/// Push token `t` to the request; false when the request is finished.
fn emit(a: &mut Active, t: u32) -> bool {
    if a.eos.contains(&t) { return false; }
    a.tokens.push(t);
    a.generated += 1;
    let piece = a.dec.push(t);
    a.text.push_str(&piece);
    let stop_hit = a.stop.iter().any(|s| !s.is_empty() && a.text.ends_with(s.as_str()));
    let out = TokenOutput { token_id: t, text: piece, finished: false, finish_reason: None, logprob: 0.0 };
    if a.tx.blocking_send(Ok(out)).is_err() { return false; }   // client gone
    !(stop_hit || a.generated >= a.max_new)
}

/// Prefill `job` into `slot` and sample its first token.
fn admit<'t>(
    model: &Arc<Mutex<Option<LlamaGpuModel>>>,
    tok: &'t TokenizerWrapper,
    slot: usize,
    job: Job,
) -> std::result::Result<Option<Active<'t>>, (TokenTx, InfernixError)> {
    let Job { req, tx } = job;
    let prompt = match tok.encode(&req.prompt, true) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return Err((tx, InfernixError::InvalidRequest("empty prompt".into()))),
        Err(e) => return Err((tx, e)),
    };
    let sampler = Sampler::from_params(SamplingParams::from_request(&req));
    let first: Result<u32> = (|| {
        let mut g = model.lock().unwrap();
        let m = g.as_mut().ok_or_else(|| InfernixError::BackendError("no model".into()))?;
        m.set_active_slot(Some(slot));
        let r = m.prefill_prompt(&prompt, 0).and_then(|_| m.last_logits());
        m.set_active_slot(None);
        let mut lg = r?;
        Ok(sampler.sample(&mut lg, &prompt) as u32)
    })();
    let first = match first { Ok(t) => t, Err(e) => return Err((tx, e)) };
    let pos = prompt.len();
    let mut a = Active {
        slot, tokens: prompt, pos, generated: 0,
        max_new: req.max_tokens.max(1),
        sampler, eos: tok.eos_token_ids(),
        stop: req.stop.clone().unwrap_or_default(),
        text: String::new(), dec: tok.stream_decoder(), tx,
    };
    if !emit(&mut a, first) {
        let mut g = model.lock().unwrap();
        if let Some(m) = g.as_mut() { m.paged_slot_free(slot); }
        return Ok(None);
    }
    Ok(Some(a))
}

/// A request the batched step cannot serve, alone in slot 0.
fn run_exclusive(
    model: &Arc<Mutex<Option<LlamaGpuModel>>>,
    shared_tok: &Arc<Mutex<Option<TokenizerWrapper>>>,
    job: Job,
) {
    let Job { req, tx } = job;
    if let Some(m) = model.lock().unwrap().as_mut() { m.set_active_slot(Some(0)); }
    let tx2 = tx.clone();
    let mut cb = |out: TokenOutput| tx2.blocking_send(Ok(out)).is_ok();
    let r = super::turbo::run_request_pub(model, shared_tok, &req, Some(&mut cb));
    if let Some(m) = model.lock().unwrap().as_mut() {
        m.paged_slot_free(0);
        m.set_active_slot(None);
    }
    if let Err(e) = r { let _ = tx.blocking_send(Err(e)); }
}
