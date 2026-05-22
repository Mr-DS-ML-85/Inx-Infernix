//! Token sampler — temperature, top-p, top-k, repetition penalty, min-p.

use infernix_tensor::ops;

pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: i32, repetition_penalty: f32) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            min_p: 0.0,
            repetition_penalty,
        }
    }

    /// Apply repetition penalty and sample a token.
    pub fn sample(&self, logits: &mut [f32], previous_tokens: &[u32]) -> usize {
        // Apply repetition penalty
        if self.repetition_penalty != 1.0 && !previous_tokens.is_empty() {
            for &tok_id in previous_tokens {
                let idx = tok_id as usize;
                if idx < logits.len() {
                    if logits[idx] > 0.0 {
                        logits[idx] /= self.repetition_penalty;
                    } else {
                        logits[idx] *= self.repetition_penalty;
                    }
                }
            }
        }

        // Min-p filtering
        if self.min_p > 0.0 {
            let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let threshold = max_logit * self.min_p;
            for l in logits.iter_mut() {
                if *l < threshold {
                    *l = f32::NEG_INFINITY;
                }
            }
        }

        ops::sample_token(logits, self.temperature, self.top_p, self.top_k)
    }
}
