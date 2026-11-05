//! The CPU backend's generation session: one `LlamaModel` on the host, its KV
//! cache (and recurrent state) kept between tokens AND between requests, so a
//! follow-up turn that extends the previous conversation only prefills the
//! new tokens. Used by `inx run` (REPL), `inx serve` and `inx bench` when
//! there is no CUDA device or `-ngl 0` asks for the CPU.

use infernix_core::error::Result;
use infernix_model::GgufReader;

use crate::llama::LlamaModel;
use crate::sampler::Sampler;

/// Prompt tokens per forward call: `-ub` / `--ubatch-size` (`INX_UBATCH`,
/// llama.cpp's physical batch), else `--prefill-chunk`
/// (`INFERNIX_PREFILL_CHUNK`; on a routed-MoE model a wider chunk groups more
/// tokens per expert, so each expert's slab is read fewer times per prompt),
/// else 512 as llama.cpp.
pub(crate) fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| ["INX_UBATCH", "INFERNIX_PREFILL_CHUNK"].iter()
        .find_map(|k| std::env::var(k).ok().and_then(|v| v.parse().ok()).filter(|&v: &usize| v >= 1))
        .unwrap_or(512))
}

/// `--no-prefix-cache`: every prompt is prefilled from scratch (A/B checks).
fn no_prefix_cache() -> bool {
    matches!(std::env::var("INX_NO_PREFIX_CACHE").as_deref(), Ok("1") | Ok("true") | Ok("on") | Ok("yes"))
}

/// Host-RAM prompt cache budget in bytes: `--cache-ram N` MiB as llama.cpp's
/// -cram (default 8192, -1 = no limit, 0 = off).
fn cache_ram_bytes() -> usize {
    match std::env::var("INX_CACHE_RAM_MB").ok().and_then(|v| v.parse::<i64>().ok()) {
        Some(n) if n < 0 => usize::MAX,
        Some(n) => n as usize * (1 << 20),
        None => 8192 << 20,
    }
}

/// A sequence parked in the prompt cache.
struct Stashed {
    kv: crate::llama::SeqKv,
    history: Vec<u32>,
    ckpts: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)>,
}

impl Stashed {
    fn bytes(&self) -> usize {
        self.kv.bytes() + self.ckpts.iter().flat_map(|(_, s)| s.iter()).map(|(c, s)| (c.len() + s.len()) * 4).sum::<usize>()
    }
}

/// Least recently used sequences parked in the prompt cache are dropped first
/// once their size passes the budget; one this short is not worth keeping.
const STASH_MIN_TOKENS: usize = 32;

pub struct CpuSession {
    pub model: LlamaModel,
    /// Prompt cache (`--cache-ram` / `--radix-cache`): earlier sequences,
    /// least recently used first. A prompt that shares more with one of them
    /// than with the live sequence swaps it in.
    stash: Vec<Stashed>,
    stash_budget: usize,
    /// Tokens whose KV / state the model holds, in position order.
    history: Vec<u32>,
    /// Recurrent models: state checkpoints `(position, state)`, oldest first
    /// (llama.cpp `--ctx-checkpoints` / `--checkpoint-min-step`). Taken at
    /// the conversation boundary of each prompt (the next turn re-renders the
    /// reply, so only the conversation part is reusable) and every
    /// `min_step` tokens inside long prompts; a new prompt resumes from the
    /// latest one inside its shared prefix.
    ckpts: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)>,
    /// At most this many checkpoints (0 = none).
    ckpt_max: usize,
    /// Minimum tokens between checkpoints within a prompt (0 = every chunk).
    ckpt_step: usize,
    /// Token count of the next prompt's conversation part (without the
    /// generation tail); the snapshot is taken there when set.
    boundary: Option<usize>,
    /// NextN drafter for MTP speculative decoding (`--spec-type draft-mtp`).
    mtp: Option<crate::mtp::MtpProposer>,
    /// N-gram drafts (`--spec-type ngram-*`).
    lookup: bool,
    drafter: crate::ngram_spec::Drafter,
    /// Normed trunk rows of the last `capture_rows` prompt positions, filled
    /// by `prefill` (the drafter's warm-up and its first hidden).
    capture_rows: usize,
    captured: Vec<f32>,
    /// Speculation counters: (drafted, accepted, rounds).
    pub spec_stats: (u64, u64, u64),
    /// `--inx-prof`: decode seconds in (layers, output head, sampling).
    prof: [f64; 3],
    /// Images of the next prompt (`--image`, `image_url`): first row and
    /// embeddings each, ascending.
    images: Vec<(usize, crate::vision::ImageEmbeds)>,
    /// Images in the history: (end row, the text-position shift it added).
    img_shifts: Vec<(usize, i64)>,
}

/// Placeholder token ids for the rows of an image: above any vocabulary and
/// derived from the image, so a cached prefix is reused only for the same
/// image.
pub fn image_token_ids(e: &crate::vision::ImageEmbeds) -> Vec<u32> {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in e.data.iter().step_by(97) { h ^= x.to_bits() as u64; h = h.wrapping_mul(0x100000001b3); }
    let base = 0x8000_0000u32 | ((h as u32) & 0x3FFF_0000);
    (0..(e.rows * e.cols) as u32).map(|i| base | (i & 0xFFFF)).collect()
}

/// Vocabulary rows a host draft scores (`INX_MTP_DRAFT_VOCAB`, default 65536):
/// the full 248k-row head is ~200 MB of weights per draft on Qwen3.5.
fn draft_vocab() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("INX_MTP_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(65536))
}

/// Most prompt-lookup drafts chained into one verify
/// (`--spec-draft-n-max`, default 4).
fn spec_draft_n_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("INFERNIX_SPEC_DRAFT_N_MAX").ok().and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n >= 1).unwrap_or(4).min(16))
}

/// Prompt positions the drafter is warmed over before the first draft.
const MTP_WARM: usize = 256;

/// What one `generate` call did.
#[derive(Debug, Default, Clone)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens served from the cache (not recomputed).
    pub cached_tokens: usize,
    pub generated: Vec<u32>,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    /// "stop" (EOS or the callback asked to stop) or "length".
    pub finish_reason: &'static str,
}

impl CpuSession {
    pub fn load(gguf: &GgufReader) -> Result<Self> {
        // The CPU forward runs ~170 short parallel regions per token: workers
        // that spin briefly between them skip Rayon's park/wake per region, and
        // a short budget (2000 rounds) lets them sleep through anything longer
        // instead of taking cores from other threads (the 4M-round default for
        // host MoE halved serve --parallel here). Qwen2.5-0.5B CPU decode
        // 82 -> 98 tok/s, serve --parallel 8 at 8 requests 233 -> 261.
        // --spinpool / INX_SPIN_ROUNDS still override.
        if std::env::var_os("INX_SPINPOOL").is_none() { std::env::set_var("INX_SPINPOOL", "1"); }
        if std::env::var_os("INX_SPIN_ROUNDS").is_none() { std::env::set_var("INX_SPIN_ROUNDS", "2000"); }
        let n = LlamaModel::gguf_layer_count(gguf);
        let model = LlamaModel::from_gguf_range(gguf, 0, n, true, true, true)?;
        tracing::info!("CPU backend: {} layers, {:.2} GB of weights in RAM, kernels {}",
                       n, model.weight_bytes() as f64 / 1e9, crate::cpu_moe::cpu_kernels_label());
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let mtp = if crate::mtp::mtp_requested() {
            match crate::mtp::proposer_from_gguf(gguf) {
                Ok(p) => Some(p),
                Err(e) => { tracing::warn!("MTP drafter unavailable on the CPU backend: {e}"); None }
            }
        } else { None };
        let stash_budget = if model.supports_multi() { cache_ram_bytes() } else { 0 };
        if stash_budget > 0 {
            tracing::info!("CPU prompt cache: up to {} MiB of earlier sequences in RAM",
                           if stash_budget == usize::MAX { -1 } else { (stash_budget >> 20) as i64 });
        }
        Ok(CpuSession { model, stash: Vec::new(), stash_budget, history: Vec::new(), ckpts: Vec::new(), boundary: None,
                        ckpt_max: env("INX_CTX_CKPTS", 32), ckpt_step: env("INX_CKPT_MIN_STEP", 8192),
                        mtp, lookup: crate::mtp::lookup_requested(), drafter: Default::default(), capture_rows: 0,
                        captured: Vec::new(), spec_stats: (0, 0, 0), prof: [0.0; 3],
                        images: Vec::new(), img_shifts: Vec::new() })
    }

    pub fn hidden_size(&self) -> usize { self.model.spec.hidden_size }

    /// Context size: `-c`, else the model's trained length.
    pub fn n_ctx(&self) -> usize {
        let c = std::env::var("INFERNIX_CTX_SIZE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let c = if c > 0 { c } else { self.model.context_length() };
        if c == 0 { usize::MAX } else { c }
    }

    /// The context is full before appending one more token: shift it
    /// (`--context-shift`, keeping `--keep` leading tokens and dropping half
    /// of the rest, as llama.cpp) or report that generation must stop.
    fn make_room(&mut self) -> bool {
        if self.history.len() < self.n_ctx() { return true; }
        match self.shift_now() {
            Some((keep, discard)) => {
                self.history.drain(keep..keep + discard);
                self.ckpts.clear();
                true
            }
            None => false,
        }
    }

    /// With `--context-shift`, shift the sequence the model holds (length
    /// `kv_len`): `(keep, discard)` on success.
    pub fn shift_now(&mut self) -> Option<(usize, usize)> {
        if !infernix_core::env_on("INX_CONTEXT_SHIFT") { return None; }
        let keep = std::env::var("INX_N_KEEP").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        let n = self.model.seq_len();
        let keep = if keep < 0 { n / 2 } else { (keep as usize).min(n / 2) };
        let discard = (n - keep) / 2;
        self.model.context_shift(keep, discard).then_some((keep, discard))
    }

    /// Where the next prompt's conversation ends and its generation tail
    /// (`<|im_start|>assistant ...`) begins, in tokens. A recurrent model
    /// snapshots its state there: the next turn re-renders that tail as part
    /// of the history, so only the conversation part is reusable.
    pub fn set_boundary(&mut self, b: Option<usize>) { self.boundary = b; }

    /// Drop the cached conversation (next prompt starts at position 0).
    pub fn clear(&mut self) { self.history.clear(); self.ckpts.clear(); self.img_shifts.clear(); }

    /// The next prompt holds an image at rows `start ..` (its ids from
    /// `image_token_ids`); its embeddings replace those rows' token embeddings.
    /// Call once per image, in prompt order.
    pub fn set_image(&mut self, start: usize, e: crate::vision::ImageEmbeds) -> Result<()> {
        if !self.model.supports_images() {
            return Err(infernix_core::InfernixError::InvalidRequest(
                "this model's CPU forward takes no image input (Qwen3.5 / 3.6 / 3.8 family only)".into()));
        }
        if e.data.len() != e.rows * e.cols * self.model.spec.hidden_size {
            return Err(infernix_core::InfernixError::InvalidRequest(format!(
                "image embeddings are {} wide, the model's hidden size is {} (mmproj for another model?)",
                e.data.len() / (e.rows * e.cols).max(1), self.model.spec.hidden_size)));
        }
        self.images.push((start, e));
        Ok(())
    }

    /// Leading tokens of `ids` a sequence with this history and these
    /// checkpoints can serve without recomputing.
    fn usable(&self, history: &[u32], ckpts: &[(usize, Vec<(Vec<f32>, Vec<f32>)>)], ids: &[u32]) -> usize {
        let common = history.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        if !self.model.is_recurrent() || common == history.len() { return common; }
        ckpts.iter().rev().find(|(n, _)| *n <= common).map_or(0, |c| c.0)
    }

    /// For a request served on its own KV (`--parallel`): a copy of the
    /// parked sequence that serves the longest prefix of `ids`, cut to that
    /// prefix, and its length.
    pub fn cached_prefix(&mut self, ids: &[u32]) -> Option<(crate::llama::SeqKv, usize)> {
        if self.stash_budget == 0 || no_prefix_cache() || ids.is_empty() { return None; }
        let (n, i) = (0..self.stash.len())
            .map(|i| (self.usable(&self.stash[i].history, &self.stash[i].ckpts, ids), i))
            .max()?;
        if n == 0 { return None; }
        let e = self.stash.remove(i);
        let kv = if !self.model.is_recurrent() || n == e.history.len() { e.kv.prefix(n, None) }
                 else { e.kv.prefix(n, e.ckpts.iter().find(|c| c.0 == n).map(|c| c.1.as_slice())) };
        self.stash.push(e); // most recently used
        Some((kv, n))
    }

    /// Park a finished request's sequence (`history` = the tokens its KV
    /// holds) in the prompt cache.
    /// `ckpts`: recurrent-state checkpoints taken inside `history`.
    pub fn park(&mut self, kv: crate::llama::SeqKv, history: Vec<u32>,
                ckpts: Vec<(usize, Vec<(Vec<f32>, Vec<f32>)>)>) {
        if self.stash_budget == 0 || history.len() < STASH_MIN_TOKENS || history.len() != kv.len() { return; }
        self.stash.push(Stashed { kv, history, ckpts });
        self.evict();
    }

    fn evict(&mut self) {
        let mut total: usize = self.stash.iter().map(Stashed::bytes).sum();
        while total > self.stash_budget && !self.stash.is_empty() {
            total -= self.stash.remove(0).bytes();
        }
    }

    /// Prompt cache: before `ids` overwrites the live sequence, park it if a
    /// worthwhile part of it would be lost, and bring in the parked sequence
    /// that serves the longest prefix of `ids` if it beats the live one.
    fn stash_select(&mut self, ids: &[u32]) {
        let live = self.usable(&self.history, &self.ckpts, ids);
        let best = (0..self.stash.len())
            .map(|i| (self.usable(&self.stash[i].history, &self.stash[i].ckpts, ids), i))
            .max();
        match best {
            Some((n, i)) if n > live => {
                // Swap: the live sequence takes the parked one's place.
                let mut e = self.stash.remove(i);
                self.model.swap_seq_kv(&mut e.kv);
                std::mem::swap(&mut self.history, &mut e.history);
                std::mem::swap(&mut self.ckpts, &mut e.ckpts);
                if e.history.len() >= STASH_MIN_TOKENS { self.stash.push(e); }
            }
            _ if self.history.len() >= live + STASH_MIN_TOKENS => {
                // The prompt diverges from the live sequence: keep a copy.
                self.stash.push(Stashed { kv: self.model.export_seq_kv(), history: self.history.clone(),
                                          ckpts: self.ckpts.clone() });
            }
            _ => {}
        }
        self.evict();
    }

    /// Run `ids` (the whole prompt) and return the last row's logits and how
    /// many leading tokens were reused from the cache. Attention-only models
    /// reuse the longest common prefix; recurrent ones (Qwen3.5 / 3.8) only a
    /// cache the prompt extends, since their state cannot rewind.
    pub fn prefill(&mut self, ids: &[u32]) -> (Vec<f32>, usize) {
        assert!(!ids.is_empty(), "prefill of an empty prompt");
        if self.stash_budget > 0 && !no_prefix_cache() { self.stash_select(ids); }
        let common = if no_prefix_cache() { 0 }
                     else { self.history.iter().zip(ids).take_while(|(a, b)| a == b).count() };
        let mut reuse = common.min(ids.len() - 1);
        // An image is computed whole: a prefix ending inside it stops before it.
        let imgs = std::mem::take(&mut self.images);
        for (st, e) in &imgs {
            if reuse > *st && reuse < st + e.rows * e.cols { reuse = *st; }
        }
        let recurrent = self.model.is_recurrent();
        if recurrent && reuse < self.history.len() {
            // The state cannot rewind: resume from the latest checkpoint inside
            // the shared prefix, else from the start.
            match self.ckpts.iter().rev().find(|(n, _)| *n <= reuse) {
                Some((n, snap)) => { let n = *n; self.model.state_restore(snap); reuse = n; }
                None => reuse = 0,
            }
        }
        self.history.truncate(reuse);
        // Checkpoints past the cut belong to a history that no longer exists.
        self.ckpts.retain(|(n, _)| *n <= reuse);
        self.img_shifts.retain(|(e, _)| *e <= reuse);
        self.model.set_rope_off(self.img_shifts.iter().map(|s| s.1).sum());
        // The images still to compute.
        let imgs: Vec<_> = imgs.into_iter().filter(|(st, _)| *st >= reuse).collect();
        let boundary = match self.boundary.take() {
            Some(b) if recurrent && b > reuse && b < ids.len() => Some(b),
            _ => None,
        };
        let mut last_ckpt = self.ckpts.last().map_or(0, |c| c.0);
        let mut logits = Vec::new();
        let mut pos = reuse;
        while pos < ids.len() {
            // Chunks stop at the boundary so the state there is captured.
            let mut end = (pos + prefill_chunk()).min(ids.len());
            if let Some(b) = boundary { if pos < b { end = end.min(b); } }
            // An image is one chunk of its own (its rows carry their own
            // positions and shift the text after them).
            let mut img_rows = None;
            for (st, e) in &imgs {
                let n_img = e.rows * e.cols;
                if pos < *st { end = end.min(*st); break; }
                if pos == *st { end = st + n_img; img_rows = Some(e); break; }
            }
            let chunk = &ids[pos..end];
            let p0 = pos;
            let mut h = self.model.embed(chunk);
            if let Some(e) = img_rows {
                h.copy_from_slice(&e.data);
                let t0 = self.model.rope_pos(p0);
                let rows = (0..e.rows * e.cols)
                    .map(|i| (i, [t0, t0 + (i / e.cols) as i64, t0 + (i % e.cols) as i64])).collect();
                let shift = e.rows.max(e.cols) as i64 - (e.rows * e.cols) as i64;
                self.model.set_image_positions(rows, shift);
                self.img_shifts.push((end, shift));
            }
            let m = &mut self.model;
            let h = crate::cpu_moe::in_pool(|| m.run_layers(h, p0, chunk.len()));
            // Normed rows of the prompt's tail, for a drafter.
            if self.capture_rows > 0 {
                let from = ids.len().saturating_sub(self.capture_rows).max(p0);
                if from < end {
                    let hs = self.model.spec.hidden_size;
                    let rows = &h[(from - p0) * hs..(end - p0) * hs];
                    let normed = self.model.norm_rows(rows);
                    self.captured.extend_from_slice(&normed);
                }
            }
            pos = end;
            self.history.extend_from_slice(chunk);
            let due = Some(pos) == boundary
                || (pos < ids.len() && pos - last_ckpt >= self.ckpt_step.max(1) && self.ckpt_step > 0)
                || (self.ckpt_step == 0 && pos < ids.len());
            if recurrent && self.ckpt_max > 0 && due {
                self.ckpts.push((pos, self.model.state_snapshot()));
                last_ckpt = pos;
                while self.ckpts.len() > self.ckpt_max { self.ckpts.remove(0); }
            }
            if pos == ids.len() { logits = self.model.head_logits(&h, chunk.len()); }
        }
        (logits, reuse)
    }

    /// Append one token and return the logits after it.
    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        let pos = self.history.len();
        let m = &mut self.model;
        let prof = &mut self.prof;
        let logits = crate::cpu_moe::in_pool(|| {
            let t0 = std::time::Instant::now();
            let h = m.embed(&[tok]);
            let h = m.run_layers(h, pos, 1);
            let t1 = std::time::Instant::now();
            let lg = m.head_logits(&h, 1);
            prof[0] += (t1 - t0).as_secs_f64();
            prof[1] += t1.elapsed().as_secs_f64();
            lg
        });
        self.history.push(tok);
        logits
    }

    /// Prefill `ids`, then sample up to `max_new` tokens. `on_token` sees each
    /// token as it is drawn (EOS excluded) and returns `false` to stop.
    pub fn generate(&mut self, ids: &[u32], sampler: &Sampler, max_new: usize, eos: &[u32],
                    on_token: impl FnMut(u32) -> bool) -> GenStats {
        self.generate_g(ids, sampler, max_new, eos, None, on_token)
    }

    /// `generate` under a grammar (`--grammar`, `--json-schema`, regex): every
    /// token is drawn from the grammar-masked logits and fed back to it. A
    /// grammar turns speculative decoding off for the request.
    pub fn generate_g(&mut self, ids: &[u32], sampler: &Sampler, max_new: usize, eos: &[u32],
                      mut grammar: Option<&mut dyn crate::grammar::GrammarBackend>,
                      mut on_token: impl FnMut(u32) -> bool) -> GenStats {
        if ids.len() >= self.n_ctx() {
            tracing::warn!("prompt of {} tokens does not fit the {}-token context (-c)", ids.len(), self.n_ctx());
            return GenStats { prompt_tokens: ids.len(), finish_reason: "length", ..Default::default() };
        }
        // Speculation keeps its drafter's positions in step with the trunk,
        // so a context that may shift runs the plain loop.
        if grammar.is_none() && (self.mtp.is_some() || self.lookup) && !infernix_core::env_on("INX_CONTEXT_SHIFT") {
            return self.generate_spec(ids, sampler, max_new, eos, on_token);
        }
        let t0 = std::time::Instant::now();
        let (mut logits, cached) = self.prefill(ids);
        let prefill_secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut seen: Vec<u32> = ids.to_vec();
        let mut out = Vec::new();
        let mut finish = "length";
        self.prof = [0.0; 3];
        for i in 0..max_new {
            let ts = std::time::Instant::now();
            let t = sampler.sample_constrained(&mut logits, &seen,
                grammar.as_deref_mut().map(|g| g as &mut dyn crate::grammar::GrammarBackend)) as u32;
            if eos.contains(&t) { finish = "stop"; break; }
            if let Some(g) = grammar.as_deref_mut() { g.accept_token_id(t); }
            self.model.oe_after_pick(&logits, t);
            self.prof[2] += ts.elapsed().as_secs_f64();
            out.push(t);
            seen.push(t);
            if !on_token(t) { finish = "stop"; break; }
            if i + 1 == max_new { break; }
            if !self.make_room() { break; }
            logits = self.step(t);
        }
        if infernix_core::env_on("INX_PROF") && !out.is_empty() {
            let n = out.len() as f64;
            let [l, h, sm] = self.prof;
            eprintln!("[prof] cpu decode {} tokens: layers {:.2} ms/tok | head {:.2} ms/tok | sampling {:.2} ms/tok | prefill {} tokens {:.1} ms",
                      out.len(), l * 1e3 / n, h * 1e3 / n, sm * 1e3 / n, ids.len() - cached, prefill_secs * 1e3);
        }
        GenStats { prompt_tokens: ids.len(), cached_tokens: cached, generated: out,
                   prefill_secs, decode_secs: t1.elapsed().as_secs_f64(), finish_reason: finish }
    }

    /// `generate` with speculative decoding: each step drafts one token (the
    /// NextN drafter, else a prompt-lookup match) and verifies it together
    /// with the pending token in ONE two-row forward, which reads the weights
    /// once for both. Accepted: two tokens for one forward. Rejected: the
    /// verify still yields the pending token's successor, and the recurrent
    /// state and KV settle to it (`commit_verify`). Lossless: every emitted
    /// token is drawn from the trunk's own logits by `sampler`.
    fn generate_spec(&mut self, ids: &[u32], sampler: &Sampler, max_new: usize, eos: &[u32],
                     mut on_token: impl FnMut(u32) -> bool) -> GenStats {
        let hs = self.model.spec.hidden_size;
        let vocab = self.model.spec.vocab_size;
        let t0 = std::time::Instant::now();
        self.capture_rows = if self.mtp.is_some() { MTP_WARM } else { 0 };
        self.captured.clear();
        let (mut logits, cached) = self.prefill(ids);
        self.capture_rows = 0;
        let cap = std::mem::take(&mut self.captured);
        let k = cap.len() / hs.max(1);
        let n_prompt = ids.len();
        // Drafter warm-up: slot p pairs h_{p-1} with the token at p, so the
        // captured rows for positions n-k .. n-1 fill slots n-k+1 .. n-1.
        let mut h_prev: Vec<f32> = if k > 0 { cap[(k - 1) * hs..k * hs].to_vec() } else { Vec::new() };
        let mut base = n_prompt; // position of the drafter cache's first slot
        if let Some(m) = self.mtp.as_mut() {
            m.reset_cache();
            if k > 0 {
                base = n_prompt - k + 1;
                let model = &self.model;
                crate::cpu_moe::in_pool(|| {
                    for j in 1..k {
                        let p = n_prompt - k + j;
                        m.push_slot(&cap[(j - 1) * hs..j * hs], &model.embed(&[ids[p]]), p);
                    }
                });
            }
        }
        let prefill_secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut seen: Vec<u32> = ids.to_vec();
        let mut out = Vec::new();
        let mut finish = "length";
        let mut pos = n_prompt;
        let mut t = sampler.sample(&mut logits, &seen) as u32;
        // Emit `tok`; false when generation ends.
        macro_rules! emit {
            ($tok:expr) => {{
                let tok: u32 = $tok;
                if eos.contains(&tok) { finish = "stop"; false }
                else {
                    out.push(tok);
                    seen.push(tok);
                    if !on_token(tok) { finish = "stop"; false }
                    else { out.len() < max_new }
                }
            }};
        }
        let prof = std::env::var_os("INX_SPEC_PROF").is_some();
        let (mut t_draft, mut t_verify, mut t_plain) = (0f64, 0f64, 0f64);
        let n_ctx = self.n_ctx();
        loop {
            if !emit!(t) { break; }
            // Context full: stop (the plain loop handles --context-shift).
            if pos + 1 > n_ctx { break; }
            let tp = std::time::Instant::now();
            // Drafts for positions pos+1 .. pos+k: the NextN drafter chained on
            // its own post-norm output (`--mtp-depth`), else prompt-lookup
            // matches chained up to `--spec-draft-n-max`.
            let mut drafts: Vec<u32> = Vec::new();
            if let Some(m) = self.mtp.as_mut() {
                if h_prev.len() == hs && pos >= base && m.cache_len() == pos - base {
                    let model = &self.model;
                    let depth = m.depth.max(1);
                    crate::cpu_moe::in_pool(|| {
                        let (mut h, mut tok) = (h_prev.clone(), t);
                        for j in 0..depth {
                            let hp = m.module_forward_pub(&h, &model.embed(&[tok]), pos + j);
                            let hn = m.output_norm(&hp);
                            let d = model.head_argmax_prefix(&hn, draft_vocab());
                            drafts.push(d);
                            h = hn;
                            tok = d;
                        }
                    });
                }
            }
            if drafts.is_empty() && self.lookup {
                drafts = self.drafter.propose(&seen, spec_draft_n_max());
            }
            drafts.truncate(n_ctx - pos - 1);
            t_draft += tp.elapsed().as_secs_f64();
            let tp = std::time::Instant::now();
            if drafts.is_empty() {
                // Plain step (no draft): the drafter, if any, still needs slot pos.
                let m = &mut self.model;
                let h = crate::cpu_moe::in_pool(|| { let e = m.embed(&[t]); m.run_layers(e, pos, 1) });
                self.history.push(t);
                let nr = self.model.norm_rows(&h);
                logits = self.model.lm_head_rows(&nr, 1);
                if let Some(mm) = self.mtp.as_mut() {
                    if h_prev.len() == hs && mm.cache_len() == pos - base {
                        mm.push_slot(&h_prev, &self.model.embed(&[t]), pos);
                    }
                }
                h_prev = nr;
                pos += 1;
                t = sampler.sample(&mut logits, &seen) as u32;
                t_plain += tp.elapsed().as_secs_f64();
                continue;
            }
            // Verify [t, d1..dk] at pos..pos+k in one forward.
            let k = drafts.len();
            self.spec_stats.0 += k as u64;
            self.spec_stats.2 += 1;
            let mut toks = Vec::with_capacity(k + 1);
            toks.push(t);
            toks.extend_from_slice(&drafts);
            self.model.begin_verify();
            let m = &mut self.model;
            let hv = crate::cpu_moe::in_pool(|| { let e = m.embed(&toks); m.run_layers(e, pos, k + 1) });
            let nr = self.model.norm_rows(&hv);
            let lg = crate::cpu_moe::in_pool(|| self.model.lm_head_rows(&nr, k + 1));
            // Accept while the trunk's own draw equals the draft; the first
            // mismatch (or the row after the last draft) gives the next token.
            let mut n_acc = 0usize;
            let next = loop {
                let mut row = lg[n_acc * vocab..(n_acc + 1) * vocab].to_vec();
                let a = sampler.sample(&mut row, &seen) as u32;
                if n_acc < k && a == drafts[n_acc] && !eos.contains(&a) {
                    seen.push(a); // the next column's sampler sees it
                    n_acc += 1;
                } else {
                    break a;
                }
            };
            seen.truncate(seen.len() - n_acc);
            t_verify += tp.elapsed().as_secs_f64();
            self.spec_stats.1 += n_acc as u64;
            self.model.commit_verify(n_acc + 1, pos);
            self.history.extend_from_slice(&toks[..n_acc + 1]);
            // Drafter: keep the anchor's slot (built from the true h_{pos-1}),
            // rebuild the accepted positions from the trunk's own rows.
            if let Some(mm) = self.mtp.as_mut() {
                if mm.cache_len() >= pos + 1 - base {
                    mm.truncate_cache(pos + 1 - base);
                    let model = &self.model;
                    for j in 1..=n_acc {
                        mm.push_slot(&nr[(j - 1) * hs..j * hs], &model.embed(&[drafts[j - 1]]), pos + j);
                    }
                }
            }
            let mut stopped = false;
            for &d in &drafts[..n_acc] {
                if !emit!(d) { stopped = true; break; }
            }
            if stopped { break; }
            h_prev = nr[n_acc * hs..(n_acc + 1) * hs].to_vec();
            pos += n_acc + 1;
            t = next;
        }
        if prof {
            eprintln!("[spec-prof] draft {:.1} ms, verify {:.1} ms, plain {:.1} ms over {} rounds",
                      t_draft * 1e3, t_verify * 1e3, t_plain * 1e3, self.spec_stats.2);
        }
        GenStats { prompt_tokens: ids.len(), cached_tokens: cached, generated: out,
                   prefill_secs, decode_secs: t1.elapsed().as_secs_f64(), finish_reason: finish }
    }
}

#[cfg(test)]
mod tests {
    /// Checkpoints: a prompt that shares 1200 tokens with the previous one
    /// resumes from the latest checkpoint inside them and matches a fresh
    /// prefill. Ignored; `INX_TEST_MODEL=<hybrid gguf>`.
    /// After a shift, every kept row must be what a fresh prefill of the
    /// kept tokens stores at its new position. Exactly checkable at layer 0,
    /// whose K/V depend only on the token and its position (deeper rows
    /// carry attention to the dropped tokens by design, as in llama.cpp).
    #[test]
    #[ignore]
    fn context_shift_rerotates_keys_exactly() {
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        std::env::set_var("INX_CACHE_TYPE_K", "f32");
        std::env::set_var("INX_CACHE_TYPE_V", "f32");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let ids: Vec<u32> = (0..48).map(|i| 1000 + (i * 7919) % 30000).collect();
        let (keep, discard) = (8usize, 16usize);
        let mut a = super::CpuSession::load(&g).unwrap();
        a.prefill(&ids);
        assert!(a.model.context_shift(keep, discard));
        let mut kept = ids[..keep].to_vec();
        kept.extend_from_slice(&ids[keep + discard..]);
        let mut f = super::CpuSession::load(&g).unwrap();
        f.prefill(&kept);
        for j in 0..kept.len() {
            for v in [false, true] {
                let (x, y) = (a.model.debug_kv_row(0, j, v), f.model.debug_kv_row(0, j, v));
                let d = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                let m = y.iter().map(|q| q.abs()).fold(0f32, f32::max);
                assert!(d <= 1e-5 * m.max(1.0), "row {j} {}: diff {d}", if v { "V" } else { "K" });
            }
        }
    }

    #[test]
    #[ignore]
    fn checkpoints_resume_exactly() {
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let a: Vec<u32> = (0..1500).map(|i| 1000 + (i * 7919) % 30000).collect();
        let mut b: Vec<u32> = a[..1200].to_vec();
        b.extend((0..100).map(|i| 2000 + i));
        for (step, want_reuse) in [(256usize, 1024usize), (8192, 0)] {
            let mut s = super::CpuSession::load(&g).unwrap();
            s.ckpt_step = step;
            s.prefill(&a);
            let (lb, reuse) = s.prefill(&b);
            assert_eq!(reuse, want_reuse, "min_step {step}");
            let mut fresh = super::CpuSession::load(&g).unwrap();
            let (lf, _) = fresh.prefill(&b);
            let d = lb.iter().zip(&lf).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("min_step {step}: reused {reuse}, max |logit diff| vs fresh {d:.2e}");
            assert!(d < 1e-3, "resumed logits differ from a fresh prefill by {d}");
        }
    }
}
