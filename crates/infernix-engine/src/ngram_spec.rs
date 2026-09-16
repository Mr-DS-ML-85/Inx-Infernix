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
    ///
    /// Port of vLLM `vllm/v1/spec_decode/ngram_proposer.py::
    /// _find_longest_matched_ngram_and_propose_tokens` — KMP "longest prefix
    /// which is a suffix" (LPS) scan over the REVERSED sequence. Finds the
    /// LONGEST match (within [min_n, max_n]) and among equals the LATEST
    /// occurrence — vs the old O(n²·max_n) first-match scan that took the
    /// FIRST match of the largest n.
    ///
    /// Early exit (vLLM has this implicitly via its ngram-cap; we make it
    /// explicit): once a full max_n match has been recorded, `prev_lps` is
    /// pinned to lps[max_n-1] so matched runs recycle without re-allocating —
    /// identical semantics, no unbounded lps table.
    pub fn speculate(&mut self) -> Vec<u32> {
        self.stats.total_speculations += 1;

        let total = self.history.len();
        if total == 0 {
            return Vec::new();
        }
        let max_n = self.ngram_max.min(total.saturating_sub(1).max(1));
        let min_n = self.ngram_min;
        if total < min_n {
            return Vec::new();
        }

        // Cap draft length so we never index past the history (vLLM caps at
        // max_model_len - total; here history IS the corpus).
        // tokens reversed; lps[i] = length of the longest proper prefix of the
        // reversed sequence that is also a suffix of reversed[..=i]. A prefix
        // of the reversed sequence of length L = a suffix of the original of
        // length L — i.e. exactly "the last L tokens occurred just before".
        let tokens: Vec<u32> = self.history.iter().rev().copied().collect();

        let mut lps = vec![0u32; max_n];
        let mut longest_ngram = 0usize;
        let mut position = 0usize;
        let mut prev_lps = 0usize;
        let mut i = 1usize;
        while i < total {
            if tokens[prev_lps] == tokens[i] {
                prev_lps += 1;
                // Update position when matched length ties/exceeds so we take
                // the EARLIEST position in reversed tokens (= LATEST occurrence
                // in the original sequence).
                if prev_lps >= longest_ngram {
                    longest_ngram = prev_lps;
                    position = i;
                }
                if i < max_n {
                    lps[i] = prev_lps as u32;
                }
                if prev_lps == max_n {
                    // Cap matches at max_n; fall back to the longest proper
                    // border to keep the scan going.
                    prev_lps = lps[max_n - 1] as usize;
                }
                i += 1;
            } else if prev_lps != 0 {
                prev_lps = lps[prev_lps - 1] as usize;
            } else {
                i += 1;
            }
        }

        if longest_ngram < min_n {
            // No match of usable length
            return Vec::new();
        }

        // Map back to original coordinates: the match STARTS (in the original)
        // at total - 1 - position and spans longest_ngram tokens; the draft
        // continues right after the match end.
        let start_position = total - 1 - position + longest_ngram;
        let draft_end = (start_position + self.num_draft).min(total);
        if start_position >= total || start_position >= draft_end {
            return Vec::new();
        }
        let draft = self.history[start_position..draft_end].to_vec();
        self.stats.total_drafts += draft.len();
        draft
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
    /// KMP semantics (vLLM parity): prefer the LONGEST suffix match; among
    /// equals, the LATEST occurrence. Here "7 8" appears twice (positions 0
    /// and 4); the 3-gram "5 6 7" has no earlier occurrence, but the longest
    /// match is "6 7 8" at position 3 → draft = tokens after position 3+3.
    #[test]
    fn test_ngram_longest_suffix_match() {
        let mut spec = NGramSpeculator::new(2, 4, 2);
        spec.init_with_prompt(&[7, 8, 5, 6, 7, 8]);
        let draft = spec.speculate();
        // Suffix "6 7 8" matched at original pos 3 → draft starts at 3+3=6? No:
        // history ends at the match itself, so draft comes from pos 6..= but
        // history len is 6, so fallback to shorter suffix "7 8" at pos 4 →
        // draft = tokens[6..] = empty → fall to match at pos 0 → tokens[2..4].
        // With equal-length matches, the KMP scan keeps the FIRST position
        // reaching that length in reversed order = LAST occurrence in original.
        // "7 8" last occurs at pos 4, whose continuation is end-of-history, so
        // the proposer must use the earlier occurrence at pos 0 → draft [5, 6].
        assert_eq!(draft, vec![5, 6], "draft={draft:?}");
    }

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
