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

/// One decoding request.
struct Active<'t> {
    kv: SeqKv,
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
    tx: TokenTx,
}

/// Prompt tokens per prefill forward (`-ub`, default 512 as llama.cpp).
fn prefill_chunk() -> usize {
    std::env::var("INX_UBATCH").ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v >= 1).unwrap_or(512)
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
                Ok(Some(a)) => active.push(a),
                Ok(None) => {}
                Err(e) => { let _ = tx.blocking_send(Err(e)); }
            }
        }
        if active.is_empty() { continue; }

        // One decode step for every active request.
        let step: Result<Vec<Vec<f32>>> = (|| {
            let mut g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
            let s = g.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
            let m = &mut s.model;
            let toks: Vec<u32> = active.iter().map(|a| a.last).collect();
            let pos: Vec<usize> = active.iter().map(|a| a.pos).collect();
            let mut seqs: Vec<&mut SeqKv> = active.iter_mut().map(|a| &mut a.kv).collect();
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
        for (i, mut row) in rows.into_iter().enumerate() {
            let a = &mut active[i];
            a.pos += 1;
            let t = a.sampler.sample(&mut row, &a.seen) as u32;
            if !emit(a, t) { done.push(i); }
        }
        for i in done.into_iter().rev() { active.remove(i); }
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

/// Tokenize and prefill `job` into a fresh KV cache, then sample and emit its
/// first token. `None` when the request already finished.
fn admit<'t>(session: &Mutex<Option<CpuSession>>, tok: &'t TokenizerWrapper, job: Job) -> Result<Option<Active<'t>>> {
    let Job { req, tx } = job;
    let prompt = if !req.prompt.is_empty() { req.prompt.clone() }
                 else { infernix_model::chat_template::render_generic(&req.messages) };
    let ids = tok.encode(&prompt, true)?;
    if ids.is_empty() { return Err(InfernixError::InvalidRequest("empty prompt".into())); }
    let mut g = session.lock().map_err(|_| InfernixError::BackendError("CPU session poisoned".into()))?;
    let s = g.as_mut().ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
    let m = &mut s.model;
    let mut kv = m.new_seq_kv()?;
    m.swap_seq_kv(&mut kv);
    let mut logits = Vec::new();
    let mut p = 0;
    while p < ids.len() {
        let end = (p + prefill_chunk()).min(ids.len());
        let chunk = &ids[p..end];
        let h = crate::cpu_moe::in_pool(|| { let e = m.embed(chunk); m.run_layers(e, p, chunk.len()) });
        if end == ids.len() { logits = m.head_logits(&h, chunk.len()); }
        p = end;
    }
    m.swap_seq_kv(&mut kv);
    drop(g);
    let sampler = Sampler::from_params(SamplingParams::from_request(&req));
    let mut a = Active {
        kv, last: 0, pos: ids.len(), seen: ids.clone(), generated: 0, max_new: req.max_tokens.max(1),
        eos: if req.ignore_eos { Vec::new() } else { tok.eos_token_ids() },
        stop: req.stop.clone().unwrap_or_default(), text: String::new(), dec: tok.stream_decoder(),
        sampler, tx,
    };
    let first = a.sampler.sample(&mut logits, &a.seen) as u32;
    Ok(if emit(&mut a, first) { Some(a) } else { None })
}
