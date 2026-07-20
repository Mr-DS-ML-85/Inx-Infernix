//! Token sampler — full llama.cpp/vLLM-parity sampling pipeline.
//!
//! Pipeline order (matches llama.cpp): repetition / presence / frequency
//! penalties → temperature → softmax → top-k → top-p → min-p → typical-p →
//! categorical draw from a seeded RNG (so `--seed` is reproducible).
//!
//! `temperature <= 0` is greedy argmax. The RNG lives behind a `Cell` so
//! `sample(&self, …)` keeps its existing call sites.

use std::cell::Cell;

/// Sampling parameters (superset of llama.cpp + vLLM/OpenAI knobs).
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub typical_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Window of recent tokens penalties apply to. -1 = whole context, 0 = off.
    pub repeat_last_n: i32,
    /// RNG seed; `None` = random.
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // llama.cpp defaults
        SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            typical_p: 1.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: None,
        }
    }
}

impl SamplingParams {
    /// Greedy decoding (deterministic argmax).
    pub fn greedy() -> Self {
        SamplingParams { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, ..Default::default() }
    }

    /// Build sampling params from a `RequestContext`. Wires ALL the per-request
    /// knobs — this is the canonical conversion used by every backend so the
    /// server-side defaults (populated by CLI `INFERNIX_*` env vars in
    /// `crates/infernix-api/src/server.rs`) reach the sampler.
    ///
    /// The old 3-4 arg `Sampler::new` constructor is preserved for backwards
    /// compatibility but drops min_p / typical_p / presence / frequency /
    /// seed / repeat_last_n — anything going through `RequestContext` should
    /// call this instead.
    pub fn from_request(req: &infernix_core::RequestContext) -> Self {
        SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            typical_p: req.typical_p,
            repetition_penalty: req.repetition_penalty,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            repeat_last_n: req.repeat_last_n,
            seed: req.seed,
        }
    }
}

#[derive(Clone)]
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub typical_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: i32,
    rng: Cell<u64>,
}

impl Sampler {
    /// Back-compat constructor (used by pipeline / lite backend).
    pub fn new(temperature: f32, top_p: f32, top_k: i32, repetition_penalty: f32) -> Self {
        Self::from_params(SamplingParams {
            temperature, top_p, top_k, repetition_penalty, ..Default::default()
        })
    }

    pub fn from_params(p: SamplingParams) -> Self {
        let seed = p.seed.unwrap_or_else(default_seed);
        Sampler {
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k,
            min_p: p.min_p,
            typical_p: p.typical_p,
            repetition_penalty: p.repetition_penalty,
            presence_penalty: p.presence_penalty,
            frequency_penalty: p.frequency_penalty,
            repeat_last_n: p.repeat_last_n,
            rng: Cell::new(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed }),
        }
    }

    /// SplitMix64 — small, fast, seedable.
    fn next_u64(&self) -> u64 {
        let mut z = self.rng.get().wrapping_add(0x9E3779B97F4A7C15);
        self.rng.set(z);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f32(&self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn apply_penalties(&self, logits: &mut [f32], previous: &[u32]) {
        if previous.is_empty() { return; }
        let no_rep = self.repetition_penalty == 1.0;
        let no_freq = self.presence_penalty == 0.0 && self.frequency_penalty == 0.0;
        if no_rep && no_freq { return; }

        let window: &[u32] = if self.repeat_last_n < 0 {
            previous
        } else if self.repeat_last_n == 0 {
            return;
        } else {
            let n = self.repeat_last_n as usize;
            if previous.len() > n { &previous[previous.len() - n..] } else { previous }
        };

        // count occurrences for frequency penalty
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &t in window { *counts.entry(t).or_insert(0) += 1; }

        for (&tok, &cnt) in &counts {
            let idx = tok as usize;
            if idx >= logits.len() { continue; }
            if !no_rep {
                if logits[idx] > 0.0 { logits[idx] /= self.repetition_penalty; }
                else { logits[idx] *= self.repetition_penalty; }
            }
            if !no_freq {
                logits[idx] -= self.frequency_penalty * cnt as f32 + self.presence_penalty;
            }
        }
    }

    /// Apply penalties and return the chosen token id.
    pub fn sample(&self, logits: &mut [f32], previous_tokens: &[u32]) -> usize {
        self.apply_penalties(logits, previous_tokens);

        // Greedy fast-path.
        if self.temperature <= 0.0 || self.top_k == 1 {
            return argmax(logits);
        }

        // Candidate (idx, logit), temperature-scaled.
        let inv_t = 1.0 / self.temperature;
        let mut cand: Vec<(usize, f32)> = logits.iter().enumerate()
            .filter(|(_, &l)| l.is_finite())
            .map(|(i, &l)| (i, l * inv_t))
            .collect();
        if cand.is_empty() { return argmax(logits); }

        // Sort by logit desc (needed for top-k / top-p).
        cand.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // top-k
        if self.top_k > 0 && (self.top_k as usize) < cand.len() {
            cand.truncate(self.top_k as usize);
        }

        // Softmax over remaining candidates (numerically stable).
        let max_l = cand[0].1;
        let mut probs: Vec<f32> = cand.iter().map(|(_, l)| (l - max_l).exp()).collect();
        let sum: f32 = probs.iter().sum();
        if sum > 0.0 { for p in probs.iter_mut() { *p /= sum; } }

        // min-p (relative to the top probability).
        if self.min_p > 0.0 {
            let pmax = probs[0];
            let thresh = self.min_p * pmax;
            let mut keep = probs.len();
            for i in 0..probs.len() { if probs[i] < thresh { keep = i; break; } }
            if keep == 0 { keep = 1; }
            cand.truncate(keep); probs.truncate(keep);
        }

        // top-p (nucleus).
        if self.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = probs.len();
            for i in 0..probs.len() {
                cum += probs[i];
                if cum >= self.top_p { keep = i + 1; break; }
            }
            cand.truncate(keep); probs.truncate(keep);
        }

        // typical-p (locally-typical sampling).
        if self.typical_p < 1.0 && probs.len() > 1 {
            let entropy: f32 = -probs.iter().map(|&p| if p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f32>();
            let mut scored: Vec<(usize, f32, f32)> = probs.iter().enumerate()
                .map(|(i, &p)| (i, p, (( -p.ln()) - entropy).abs()))
                .collect();
            scored.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
            let mut cum = 0.0f32; let mut keep_idx = Vec::new();
            for (i, p, _) in scored {
                cum += p; keep_idx.push(i);
                if cum >= self.typical_p { break; }
            }
            keep_idx.sort_unstable();
            let new_cand: Vec<(usize, f32)> = keep_idx.iter().map(|&i| cand[i]).collect();
            let new_probs: Vec<f32> = keep_idx.iter().map(|&i| probs[i]).collect();
            cand = new_cand; probs = new_probs;
        }

        // Renormalize and draw.
        let total: f32 = probs.iter().sum();
        if total <= 0.0 { return cand[0].0; }
        let r = self.next_f32() * total;
        let mut acc = 0.0f32;
        for i in 0..probs.len() {
            acc += probs[i];
            if r <= acc { return cand[i].0; }
        }
        cand[probs.len() - 1].0
    }
}

fn argmax(logits: &[f32]) -> usize {
    logits.iter().enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn default_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0x1234_5678)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let s = Sampler::from_params(SamplingParams::greedy());
        let mut logits = vec![0.1, 5.0, 0.2, -1.0];
        assert_eq!(s.sample(&mut logits, &[]), 1);
    }

    #[test]
    fn seed_is_reproducible() {
        let p = SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: Some(42), ..Default::default() };
        let a = Sampler::from_params(p.clone());
        let b = Sampler::from_params(p);
        let base = vec![1.0f32, 2.0, 3.0, 0.5, 1.5];
        for _ in 0..20 {
            let mut la = base.clone(); let mut lb = base.clone();
            assert_eq!(a.sample(&mut la, &[]), b.sample(&mut lb, &[]));
        }
    }

    #[test]
    fn repetition_penalty_demotes_seen() {
        let s = Sampler::from_params(SamplingParams { temperature: 0.0, repetition_penalty: 2.0, repeat_last_n: 64, ..Default::default() });
        // token 1 is highest but heavily penalized → token 2 should win
        let mut logits = vec![0.1, 4.0, 3.5, 0.2];
        let pick = s.sample(&mut logits, &[1, 1, 1]);
        assert_eq!(pick, 2);
    }
}
