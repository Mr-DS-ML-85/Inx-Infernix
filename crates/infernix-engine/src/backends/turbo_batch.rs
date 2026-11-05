//! Concurrent serving for the Turbo backend (`--parallel N`, llama-server
//! `-np`). One worker thread owns the model between steps: it admits requests
//! into reserved KV slots (one paged block-table row each) and advances every
//! decoding request by one token per step with `forward_decode_batch` — one
//! pass over the weights for all of them.
//!
//! Prefill is chunked (`--parallel-prefill-chunk`, default 256 tokens): each
//! step prefills at most one chunk of one admitted prompt and then runs the
//! decode step, so a long prompt arriving mid-stream delays the other streams
//! by one chunk per token instead of by its whole prefill. With nothing
//! decoding, the whole prompt runs at once (best time to first token). Requests the batched step cannot serve (grammar-constrained ones) run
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
    /// Prompt tokens already prefilled; the request decodes once this
    /// reaches `prompt_len`.
    filled: usize,
    prompt_len: usize,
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
    let chunk = prefill_chunk();
    let mut pending: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    let mut active: Vec<Active> = Vec::new();
    loop {
        // Collect new jobs: block only when there is nothing to do.
        if active.is_empty() && pending.is_empty() {
            match rx.recv() { Ok(j) => pending.push_back(j), Err(_) => return }
        }
        while let Ok(j) = rx.try_recv() { pending.push_back(j); }

        // Exclusive request at the head (grammar or images): wait for the batch
        // to drain, then run it alone in slot 0 through the full single-sequence path.
        if pending.front().map_or(false, |j| j.req.grammar.is_some() || !j.req.images.is_empty()) {
            if active.is_empty() {
                let job = pending.pop_front().unwrap();
                run_exclusive(&model, &shared_tok, job);
            }
        } else {
            // Admit into free slots (lowest first, so columns stay compact).
            while active.len() < slots && pending.front().map_or(false, |j| j.req.grammar.is_none() && j.req.images.is_empty()) {
                let job = pending.pop_front().unwrap();
                let slot = (0..slots).find(|s| active.iter().all(|a| a.slot != *s)).unwrap();
                match admit(tok, slot, job) {
                    Ok(a) => active.push(a),
                    Err((tx, e)) => { let _ = tx.blocking_send(Err(e)); }
                }
            }
        }
        if active.is_empty() { continue; }

        // Chunked prefill: one chunk of the oldest admitted prompt.
        let decoding = active.iter().any(|a| a.filled == a.prompt_len);
        if let Some(i) = active.iter().position(|a| a.filled < a.prompt_len) {
            let keep = prefill_step(&model, &mut active[i], if decoding { chunk } else { 0 });
            if !keep {
                let a = active.remove(i);
                let mut g = model.lock().unwrap();
                if let Some(m) = g.as_mut() { m.paged_slot_free(a.slot); }
            }
        }
        if !active.iter().any(|a| a.filled == a.prompt_len) { continue; }

        // One batched decode step. Column c is slot c. Idle slots below the
        // highest active one ride along with a dummy token at position 0; a
        // slot still prefilling rides at its next prompt position, which its
        // next chunk overwrites, so its cached prefix stays intact.
        let width = active.iter().map(|a| a.slot).max().unwrap() + 1;
        let mut toks = vec![0u32; width];
        let mut pos = vec![0usize; width];
        for a in &active {
            if a.filled == a.prompt_len { toks[a.slot] = *a.tokens.last().unwrap(); pos[a.slot] = a.pos; }
            else { pos[a.slot] = a.filled; }
        }
        let dec: Vec<usize> = (0..active.len()).filter(|&i| active[i].filled == active[i].prompt_len).collect();
        // A lone decoding request takes the single-sequence decode (with its
        // captured graph) in its own slot; the slot stays active across steps
        // so the graph is reused until the batch changes.
        let solo = active.len() == 1 && dec.len() == 1;
        // All decoding requests greedy: argmax on the GPU, ids only.
        let all_greedy = dec.iter().all(|&i| active[i].sampler.is_greedy());
        let step: Result<Picked> = (|| {
            let mut g = model.lock().unwrap();
            let m = g.as_mut().ok_or_else(|| InfernixError::BackendError("no model".into()))?;
            if solo {
                let a = &active[dec[0]];
                m.set_active_slot(Some(a.slot));
                // The graph-replaying decode (captured per active slot;
                // set_active_slot drops it when the slot changes).
                m.embed_and_forward_graph(*a.tokens.last().unwrap(), a.pos)?;
                // Greedy: the argmax on the GPU, one id back instead of a
                // vocabulary of logits per token.
                if all_greedy {
                    if let Some(ids) = m.batch_argmax_rows(&[0])? { return Ok(Picked::Ids(ids)); }
                }
                return Ok(Picked::Logits(vec![m.last_logits()?]));
            }
            m.set_active_slot(None);
            m.forward_decode_batch(&toks, &pos)?;
            let rows: Vec<usize> = dec.iter().map(|&i| active[i].slot).collect();
            if all_greedy {
                if let Some(ids) = m.batch_argmax_rows(&rows)? { return Ok(Picked::Ids(ids)); }
            }
            Ok(Picked::Logits(m.batch_logits_rows(&rows)?))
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
        let picked: Vec<u32> = match logits {
            Picked::Ids(ids) => ids,
            Picked::Logits(rows) => dec.iter().zip(rows).map(|(&i, mut lg)| {
                active[i].sampler.sample(&mut lg, &active[i].tokens) as u32
            }).collect(),
        };
        for (&i, t) in dec.iter().zip(picked) {
            let a = &mut active[i];
            a.pos += 1;
            if !emit(a, t) { done.push(i); }
        }
        for i in done.into_iter().rev() {
            let a = active.remove(i);
            let mut g = model.lock().unwrap();
            if let Some(m) = g.as_mut() { m.paged_slot_free(a.slot); }
        }
    }
}

/// One decode step's result: logits rows to sample on the host, or the
/// greedy ids already taken on the GPU.
enum Picked { Logits(Vec<Vec<f32>>), Ids(Vec<u32>) }

/// Tokens a new prompt prefills per scheduler step while others decode.
fn prefill_chunk() -> usize {
    std::env::var("INFERNIX_PARALLEL_PREFILL_CHUNK").ok()
        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(256)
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

/// Tokenize `job` into an `Active` for `slot`; its prompt is prefilled by
/// `prefill_step` over the next scheduler steps.
fn admit<'t>(
    tok: &'t TokenizerWrapper,
    slot: usize,
    job: Job,
) -> std::result::Result<Active<'t>, (TokenTx, InfernixError)> {
    let Job { req, tx } = job;
    let prompt = match tok.encode(&req.prompt, true) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return Err((tx, InfernixError::InvalidRequest("empty prompt".into()))),
        Err(e) => return Err((tx, e)),
    };
    let sampler = Sampler::from_params(SamplingParams::from_request(&req));
    Ok(Active {
        slot, prompt_len: prompt.len(), filled: 0, tokens: prompt, pos: 0, generated: 0,
        max_new: req.max_tokens.max(1),
        sampler, eos: if req.ignore_eos { Vec::new() } else { tok.eos_token_ids() },
        stop: req.stop.clone().unwrap_or_default(),
        text: String::new(), dec: tok.stream_decoder(), tx,
    })
}

/// Prefill the next `chunk` prompt tokens of `a` (0 = all that remain) in its
/// slot; when the prompt completes, sample and emit the first token. False
/// when the request is finished (error, client gone, or done at once).
fn prefill_step(model: &Arc<Mutex<Option<LlamaGpuModel>>>, a: &mut Active, chunk: usize) -> bool {
    let end = if chunk == 0 { a.prompt_len } else { (a.filled + chunk).min(a.prompt_len) };
    let r: Result<Option<u32>> = (|| {
        let mut g = model.lock().unwrap();
        let m = g.as_mut().ok_or_else(|| InfernixError::BackendError("no model".into()))?;
        m.set_active_slot(Some(a.slot));
        let r = m.prefill_prompt(&a.tokens[a.filled..end], a.filled).and_then(|_| {
            if end < a.prompt_len { return Ok(None); }
            let mut lg = m.last_logits()?;
            Ok(Some(a.sampler.sample(&mut lg, &a.tokens) as u32))
        });
        m.set_active_slot(None);
        r
    })();
    match r {
        Ok(None) => { a.filled = end; true }
        Ok(Some(first)) => {
            a.filled = end;
            a.pos = a.prompt_len;
            emit(a, first)
        }
        Err(e) => { let _ = a.tx.blocking_send(Err(e)); false }
    }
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
