//! The CPU backend's generation session: one `LlamaModel` on the host, its KV
//! cache (and recurrent state) kept between tokens AND between requests, so a
//! follow-up turn that extends the previous conversation only prefills the
//! new tokens. Used by `inx run` (REPL), `inx serve` and `inx bench` when
//! there is no CUDA device or `-ngl 0` asks for the CPU.

use infernix_core::error::Result;
use infernix_model::GgufReader;

use crate::llama::LlamaModel;
use crate::sampler::Sampler;

/// Prompt rows processed per forward: big enough that the batched kernels
/// read each weight once for many rows, small enough to bound activations.
/// Prompt tokens per forward call: `-ub` / `--ubatch-size` (`INX_UBATCH`),
/// llama.cpp's physical batch; default 512 as there.
fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("INX_UBATCH").ok().and_then(|v| v.parse().ok())
        .filter(|&v: &usize| v >= 1).unwrap_or(512))
}

pub struct CpuSession {
    pub model: LlamaModel,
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
}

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
        let n = LlamaModel::gguf_layer_count(gguf);
        let model = LlamaModel::from_gguf_range(gguf, 0, n, true, true, true)?;
        tracing::info!("CPU backend: {} layers, {:.2} GB of weights in RAM, kernels {}",
                       n, model.weight_bytes() as f64 / 1e9, crate::cpu_moe::cpu_kernels_label());
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Ok(CpuSession { model, history: Vec::new(), ckpts: Vec::new(), boundary: None,
                        ckpt_max: env("INX_CTX_CKPTS", 32), ckpt_step: env("INX_CKPT_MIN_STEP", 8192) })
    }

    pub fn hidden_size(&self) -> usize { self.model.spec.hidden_size }

    /// Where the next prompt's conversation ends and its generation tail
    /// (`<|im_start|>assistant ...`) begins, in tokens. A recurrent model
    /// snapshots its state there: the next turn re-renders that tail as part
    /// of the history, so only the conversation part is reusable.
    pub fn set_boundary(&mut self, b: Option<usize>) { self.boundary = b; }

    /// Drop the cached conversation (next prompt starts at position 0).
    pub fn clear(&mut self) { self.history.clear(); self.ckpts.clear(); }

    /// Run `ids` (the whole prompt) and return the last row's logits and how
    /// many leading tokens were reused from the cache. Attention-only models
    /// reuse the longest common prefix; recurrent ones (Qwen3.5 / 3.8) only a
    /// cache the prompt extends, since their state cannot rewind.
    pub fn prefill(&mut self, ids: &[u32]) -> (Vec<f32>, usize) {
        assert!(!ids.is_empty(), "prefill of an empty prompt");
        let common = self.history.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let mut reuse = common.min(ids.len() - 1);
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
            let chunk = &ids[pos..end];
            let m = &mut self.model;
            let p0 = pos;
            let h = crate::cpu_moe::in_pool(|| { let h = m.embed(chunk); m.run_layers(h, p0, chunk.len()) });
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
        let logits = crate::cpu_moe::in_pool(|| {
            let h = m.embed(&[tok]);
            let h = m.run_layers(h, pos, 1);
            m.head_logits(&h, 1)
        });
        self.history.push(tok);
        logits
    }

    /// Prefill `ids`, then sample up to `max_new` tokens. `on_token` sees each
    /// token as it is drawn (EOS excluded) and returns `false` to stop.
    pub fn generate(&mut self, ids: &[u32], sampler: &Sampler, max_new: usize, eos: &[u32],
                    mut on_token: impl FnMut(u32) -> bool) -> GenStats {
        let t0 = std::time::Instant::now();
        let (mut logits, cached) = self.prefill(ids);
        let prefill_secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut seen: Vec<u32> = ids.to_vec();
        let mut out = Vec::new();
        let mut finish = "length";
        for i in 0..max_new {
            let t = sampler.sample(&mut logits, &seen) as u32;
            if eos.contains(&t) { finish = "stop"; break; }
            out.push(t);
            seen.push(t);
            if !on_token(t) { finish = "stop"; break; }
            if i + 1 == max_new { break; }
            logits = self.step(t);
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
