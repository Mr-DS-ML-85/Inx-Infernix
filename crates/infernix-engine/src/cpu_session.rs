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
const PREFILL_CHUNK: usize = 256;

pub struct CpuSession {
    pub model: LlamaModel,
    /// Tokens whose KV / state the model holds, in position order.
    history: Vec<u32>,
    /// Recurrent models: the state after the last prompt (`.0` tokens). The
    /// next turn usually re-renders the reply differently from what was
    /// generated (template markers, stripped thinking), so it is not a pure
    /// extension of `history` — but it does extend the last prompt.
    prompt_snap: Option<(usize, Vec<(Vec<f32>, Vec<f32>)>)>,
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
        Ok(CpuSession { model, history: Vec::new(), prompt_snap: None, boundary: None })
    }

    pub fn hidden_size(&self) -> usize { self.model.spec.hidden_size }

    /// Where the next prompt's conversation ends and its generation tail
    /// (`<|im_start|>assistant ...`) begins, in tokens. A recurrent model
    /// snapshots its state there: the next turn re-renders that tail as part
    /// of the history, so only the conversation part is reusable.
    pub fn set_boundary(&mut self, b: Option<usize>) { self.boundary = b; }

    /// Drop the cached conversation (next prompt starts at position 0).
    pub fn clear(&mut self) { self.history.clear(); self.prompt_snap = None; }

    /// Run `ids` (the whole prompt) and return the last row's logits and how
    /// many leading tokens were reused from the cache. Attention-only models
    /// reuse the longest common prefix; recurrent ones (Qwen3.5 / 3.8) only a
    /// cache the prompt extends, since their state cannot rewind.
    pub fn prefill(&mut self, ids: &[u32]) -> (Vec<f32>, usize) {
        assert!(!ids.is_empty(), "prefill of an empty prompt");
        let common = self.history.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let mut reuse = common.min(ids.len() - 1);
        if self.model.is_recurrent() && reuse < self.history.len() {
            // Resume from the last prompt's state when this prompt extends it.
            match &self.prompt_snap {
                Some((n, snap)) if *n <= reuse => { self.model.state_restore(snap); reuse = *n; }
                _ => reuse = 0,
            }
        }
        self.history.truncate(reuse);
        let recurrent = self.model.is_recurrent();
        let snap_at = match self.boundary.take() {
            Some(b) if recurrent && b > reuse && b < ids.len() => b,
            _ => ids.len(),
        };
        let mut logits = Vec::new();
        let mut pos = reuse;
        while pos < ids.len() {
            // Chunks stop at the snapshot point so the state there is captured.
            let end = (pos + PREFILL_CHUNK).min(if pos < snap_at { snap_at } else { ids.len() });
            let chunk = &ids[pos..end];
            let m = &mut self.model;
            let h = crate::cpu_moe::in_pool(|| { let h = m.embed(chunk); m.run_layers(h, pos, chunk.len()) });
            pos = end;
            self.history.extend_from_slice(chunk);
            if recurrent && pos == snap_at {
                self.prompt_snap = Some((snap_at, self.model.state_snapshot()));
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
