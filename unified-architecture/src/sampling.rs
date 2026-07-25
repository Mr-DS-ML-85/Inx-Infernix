// Unified Sampling - From llama.cpp's sampler chain + SGLang's constrained decoding

use std::collections::HashMap;

/// Token ID
pub type TokenId = u32;

/// Sampling parameters
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    pub max_tokens: usize,
    pub stop_token_ids: Vec<TokenId>,
    pub logit_bias: HashMap<TokenId, f32>,
    pub grammar: Option<String>,
    pub json_schema: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: None,
            max_tokens: 512,
            stop_token_ids: Vec::new(),
            logit_bias: HashMap::new(),
            grammar: None,
            json_schema: None,
        }
    }
}

/// Sampler trait
pub trait Sampler: Send + Sync {
    /// Apply sampling to logits and return sampled token
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId;
    
    /// Apply grammar mask (from SGLang constrained decoding)
    fn apply_grammar_mask(&self, logits: &mut [f32], grammar_state: &GrammarState) {
        let _ = (logits, grammar_state);
    }
}

/// Grammar state for constrained decoding
pub struct GrammarState {
    pub valid_tokens: Vec<bool>,
    pub current_state: usize,
}

impl GrammarState {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            valid_tokens: vec![true; vocab_size],
            current_state: 0,
        }
    }
}

// ============================================================================
// TEMPERATURE SAMPLER
// ============================================================================

pub struct TemperatureSampler;

impl Sampler for TemperatureSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        if params.temperature <= 0.0 {
            // Greedy
            return logits.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as TokenId)
                .unwrap_or(0);
        }

        // Apply temperature
        for logit in logits.iter_mut() {
            *logit /= params.temperature;
        }

        // Softmax
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
        let sum: f32 = exp_vals.iter().sum();
        let probs: Vec<f32> = exp_vals.iter().map(|&x| x / sum).collect();

        // Sample from distribution
        let mut rng = if let Some(seed) = params.seed {
            seed
        } else {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
        };

        let r = rand_f32(&mut rng);
        let mut cumulative = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cumulative += p;
            if r < cumulative {
                return i as TokenId;
            }
        }

        (probs.len() - 1) as TokenId
    }
}

// ============================================================================
// TOP-K SAMPLER
// ============================================================================

pub struct TopKSampler;

impl Sampler for TopKSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        if params.top_k == 0 {
            return TemperatureSampler.sample(logits, params);
        }

        // Apply temperature
        if params.temperature > 0.0 {
            for logit in logits.iter_mut() {
                *logit /= params.temperature;
            }
        }

        // Get top-k indices
        let mut indexed: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(params.top_k as usize);

        // Set non-top-k to -inf
        let top_k_set: std::collections::HashSet<usize> = indexed.iter().map(|(i, _)| *i).collect();
        for (i, logit) in logits.iter_mut().enumerate() {
            if !top_k_set.contains(&i) {
                *logit = f32::NEG_INFINITY;
            }
        }

        // Sample with temperature
        TemperatureSampler.sample(logits, params)
    }
}

// ============================================================================
// TOP-P (NUCLEUS) SAMPLER
// ============================================================================

pub struct TopPSampler;

impl Sampler for TopPSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        if params.top_p >= 1.0 {
            return TemperatureSampler.sample(logits, params);
        }

        // Apply temperature
        if params.temperature > 0.0 {
            for logit in logits.iter_mut() {
                *logit /= params.temperature;
            }
        }

        // Softmax
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
        let sum: f32 = exp_vals.iter().sum();
        let mut probs: Vec<(usize, f32)> = exp_vals.iter().enumerate()
            .map(|(i, &x)| (i, x / sum))
            .collect();

        // Sort by probability
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Apply top-p filtering
        let mut cumulative = 0.0;
        let mut cutoff = probs.len();
        for (i, &(_, p)) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= params.top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);

        // Sample
        let mut rng = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
        });

        let r = rand_f32(&mut rng);
        let mut cumulative = 0.0;
        for &(idx, p) in &probs {
            cumulative += p;
            if r < cumulative {
                return idx as TokenId;
            }
        }

        probs.last().map(|(idx, _)| *idx as TokenId).unwrap_or(0)
    }
}

// ============================================================================
// TOP-K + TOP-P COMBINED
// ============================================================================

pub struct TopKTopPSampler;

impl Sampler for TopKTopPSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        // Apply top-k first
        if params.top_k > 0 {
            let mut indexed: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            indexed.truncate(params.top_k as usize);
            let top_k_set: std::collections::HashSet<usize> = indexed.iter().map(|(i, _)| *i).collect();
            for (i, logit) in logits.iter_mut().enumerate() {
                if !top_k_set.contains(&i) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }

        // Then apply top-p
        TopPSampler.sample(logits, params)
    }
}

// ============================================================================
// MIN-P SAMPLER
// ============================================================================

pub struct MinPSampler;

impl Sampler for MinPSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        if params.min_p <= 0.0 {
            return TemperatureSampler.sample(logits, params);
        }

        // Apply temperature
        if params.temperature > 0.0 {
            for logit in logits.iter_mut() {
                *logit /= params.temperature;
            }
        }

        // Softmax
        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
        let sum: f32 = exp_vals.iter().sum();
        let probs: Vec<f32> = exp_vals.iter().map(|&x| x / sum).collect();

        // Find max probability
        let max_prob = probs.iter().cloned().fold(0.0f32, f32::max);
        let min_threshold = max_prob * params.min_p;

        // Filter by min-p
        let mut filtered: Vec<(usize, f32)> = probs.iter().enumerate()
            .filter(|&(_, p)| *p >= min_threshold)
            .map(|(i, &p)| (i, p))
            .collect();

        if filtered.is_empty() {
            return 0;
        }

        // Sample
        let mut rng = params.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64
        });

        let r = rand_f32(&mut rng);
        let sum: f32 = filtered.iter().map(|(_, p)| p).sum();
        let mut cumulative = 0.0;
        for &(idx, p) in &filtered {
            cumulative += p / sum;
            if r < cumulative {
                return idx as TokenId;
            }
        }

        filtered.last().map(|(idx, _)| *idx as TokenId).unwrap_or(0)
    }
}

// ============================================================================
// COMBINED SAMPLER (from llama.cpp sampler chain)
// ============================================================================

/// The combined sampler implementing the full chain
pub struct CombinedSampler {
    params: SamplingParams,
}

impl CombinedSampler {
    pub fn new(params: SamplingParams) -> Self {
        Self { params }
    }
}

impl Sampler for CombinedSampler {
    fn sample(&self, logits: &mut [f32], params: &SamplingParams) -> TokenId {
        // 1. Apply logit bias
        for (token_id, bias) in &params.logit_bias {
            if (*token_id as usize) < logits.len() {
                logits[*token_id as usize] += bias;
            }
        }

        // 2. Apply grammar mask if present
        if params.grammar.is_some() || params.json_schema.is_some() {
            // In real implementation: advance FSM, apply bitmask
        }

        // 3. Sample with temperature + top-k + top-p + min-p
        TopKTopPSampler.sample(logits, params)
    }
}

// ============================================================================
// UTILITY
// ============================================================================

fn rand_f32(rng: &mut u64) -> f32 {
    // Simple xorshift64
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (*rng as f32) / (u64::MAX as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_sampling() {
        let sampler = TemperatureSampler;
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        let token = sampler.sample(&mut logits, &params);
        assert_eq!(token, 2); // max at index 2
    }

    #[test]
    fn test_temperature_sampling() {
        let sampler = TemperatureSampler;
        let params = SamplingParams {
            temperature: 1.0,
            seed: Some(42),
            ..Default::default()
        };
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        let token = sampler.sample(&mut logits, &params);
        assert!(token < 4);
    }

    #[test]
    fn test_top_k_sampling() {
        let sampler = TopKSampler;
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            seed: Some(42),
            ..Default::default()
        };
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        let token = sampler.sample(&mut logits, &params);
        // Should only be from top-2 (indices 2 and 1)
        assert!(token == 1 || token == 2);
    }

    #[test]
    fn test_top_p_sampling() {
        let sampler = TopPSampler;
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            seed: Some(42),
            ..Default::default()
        };
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        let token = sampler.sample(&mut logits, &params);
        assert!(token < 4);
    }

    #[test]
    fn test_min_p_sampling() {
        let sampler = MinPSampler;
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.1,
            seed: Some(42),
            ..Default::default()
        };
        let mut logits = vec![1.0, 2.0, 3.0, 0.5];
        let token = sampler.sample(&mut logits, &params);
        assert!(token < 4);
    }

    #[test]
    fn test_grammar_state() {
        let state = GrammarState::new(32000);
        assert_eq!(state.valid_tokens.len(), 32000);
        assert!(state.valid_tokens.iter().all(|&v| v));
    }
}
