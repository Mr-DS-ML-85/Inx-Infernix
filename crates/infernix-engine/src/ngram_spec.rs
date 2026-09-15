//! N-gram speculative decoding — zero extra memory, zero training.
//!
//! Looks up the most recent N tokens in the token history buffer.
//! If a match exists, copies the following K tokens as draft candidates.
//! The target model verifies all draft tokens in one forward pass.

/// N-gram speculator — maintains a token history buffer and performs pattern matching.
pub struct NGramSpeculator {
    /// Token history buffer (prompt + all generated tokens so far)
    history: Vec<u32>,
    /// N-gram size range to search
    ngram_min: usize,
    ngram_max: usize,
    /// Number of tokens to draft per match
    num_draft: usize,
    /// Statistics
    pub stats: NGramStats,
}

#[derive(Debug, Clone, Default)]
pub struct NGramStats {
    pub total_drafts: usize,
    pub total_accepted: usize,
    pub total_speculations: usize,
}

impl NGramSpeculator {
    pub fn new(ngram_min: usize, ngram_max: usize, num_draft: usize) -> Self {
        Self {
            history: Vec::new(),
            ngram_min,
            ngram_max,
            num_draft,
            stats: NGramStats::default(),
        }
    }

    /// Initialize history with prompt tokens.
    pub fn init_with_prompt(&mut self, tokens: &[u32]) {
        self.history.clear();
        self.history.extend_from_slice(tokens);
    }

    /// Add a token to the history buffer.
    pub fn push_token(&mut self, token: u32) {
        self.history.push(token);
    }

    /// Get the current history length.
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Perform N-gram lookup and return draft tokens.
    /// Returns the draft tokens (0 to num_draft tokens).
    pub fn speculate(&mut self) -> Vec<u32> {
        self.stats.total_speculations += 1;

        // Try N-gram sizes from max down to min (larger matches are more reliable)
        for ngram_size in (self.ngram_min..=self.ngram_max).rev() {
            if self.history.len() < ngram_size + 1 {
                continue;
            }

            // Extract the last N tokens as the search pattern
            let search_start = self.history.len() - ngram_size;
            let search_ngram = &self.history[search_start..];

            // Search history for matching N-gram (excluding the last ngram_size tokens)
            let search_end = self.history.len() - ngram_size;
            for i in 0..search_end {
                if &self.history[i..i + ngram_size] == search_ngram {
                    // Found a match — extract the following tokens as draft
                    let match_end = i + ngram_size;
                    let draft_end = (match_end + self.num_draft).min(self.history.len());
                    if match_end < draft_end {
                        let draft = self.history[match_end..draft_end].to_vec();
                        self.stats.total_drafts += draft.len();
                        return draft;
                    }
                }
            }
        }

        // No match found
        Vec::new()
    }

    /// Verify draft tokens against the target model's predictions.
    /// Returns the number of accepted tokens (matching prefix).
    pub fn verify(&mut self, draft: &[u32], target_tokens: &[u32]) -> usize {
        let mut accepted = 0;
        for (draft_tok, target_tok) in draft.iter().zip(target_tokens.iter()) {
            if draft_tok == target_tok {
                accepted += 1;
            } else {
                break;
            }
        }
        self.stats.total_accepted += accepted;

        // Add all accepted tokens + the correct target token to history.
        // NEW-033 fix: the old `..=accepted.min(target_tokens.len() - 1)`
        // evaluated `len() - 1` unconditionally — an empty target slice wrapped
        // to usize::MAX and OOB-panicked.
        if !target_tokens.is_empty() {
            for tok in &target_tokens[..=accepted.min(target_tokens.len() - 1)] {
                self.history.push(*tok);
            }
        }

        accepted
    }

    /// Get acceptance rate.
    pub fn acceptance_rate(&self) -> f64 {
        if self.stats.total_drafts == 0 {
            0.0
        } else {
            self.stats.total_accepted as f64 / self.stats.total_drafts as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_speculate_no_match() {
        let mut spec = NGramSpeculator::new(2, 4, 3);
        spec.init_with_prompt(&[1, 2, 3, 4, 5]);
        let draft = spec.speculate();
        assert!(draft.is_empty()); // No repeated patterns
    }

    #[test]
    fn test_ngram_speculate_with_match() {
        let mut spec = NGramSpeculator::new(2, 4, 3);
        // History: [1, 2, 3, 4, 1, 2] — [1, 2] appears twice
        spec.init_with_prompt(&[1, 2, 3, 4, 1, 2]);
        let draft = spec.speculate();
        // After [1, 2] at position 0, the next 3 tokens are [3, 4, 1]
        assert_eq!(draft, vec![3, 4, 1]);
    }

    #[test]
    fn test_ngram_verify() {
        let mut spec = NGramSpeculator::new(2, 4, 3);
        spec.init_with_prompt(&[1, 2, 3, 4, 1, 2]);

        let draft = spec.speculate(); // [3, 4, 1]
        assert_eq!(draft, vec![3, 4, 1]);

        // Target says [3, 4, 1, 5] — all 3 draft tokens accepted
        let accepted = spec.verify(&draft, &[3, 4, 1, 5]);
        assert_eq!(accepted, 3);
        assert_eq!(spec.stats.total_accepted, 3);
    }

    #[test]
    fn test_ngram_verify_partial() {
        let mut spec = NGramSpeculator::new(2, 4, 3);
        spec.init_with_prompt(&[1, 2, 3, 4, 1, 2]);

        let draft = spec.speculate(); // [3, 4, 1]

        // Target says [3, 5] — only first draft token accepted
        let accepted = spec.verify(&draft, &[3, 5]);
        assert_eq!(accepted, 1);
    }

    #[test]
    fn test_ngram_acceptance_rate() {
        let mut spec = NGramSpeculator::new(2, 4, 3);
        spec.init_with_prompt(&[1, 2, 3, 4, 1, 2]);

        let draft = spec.speculate(); // [3, 4, 1]
        spec.verify(&draft, &[3, 4, 1, 5]); // 3 accepted

        assert!((spec.acceptance_rate() - 1.0).abs() < 0.01); // 100% acceptance
    }
}
