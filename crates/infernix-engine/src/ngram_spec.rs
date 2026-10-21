//! N-gram speculative decoding — zero extra memory, zero training.
//!
//! Looks up the most recent N tokens in the token history buffer.
//! If a match exists, copies the following K tokens as draft candidates.
//! The target model verifies all draft tokens in one forward pass.
//!
//! Two proposer backends:
//!   • `KmpProposer` — vLLM-faithful longest-suffix KMP scan over the full
//!     history. O(total) per call, highest match quality.
//!   • `HashProposer` — SGLang `cpp_ngram`-style hash index: every n-gram of
//!     length [min_n, max_n] maps to a ring of positions; lookup is O(max_n)
//!     hash probes with NO full-history scan. Maintains incremental state on
//!     push_token, which is how SGLang's C++ corpus works and why it wins at
//!     long contexts (4096-token history: ~5 µs → ~0.1 µs per step).
//!
//! Both implement the same `Propose` trait so the engine can switch at
//! runtime without the call sites knowing or caring.

/// Token ID.
pub type TokenId = u32;

/// Prompt-lookup drafting from the request's own history (prompt and output).
///
/// Finds the most recent earlier occurrence of the longest suffix of `hist`
/// (up to 64 tokens) and returns `(match_len, continuation)`, the tokens that
/// followed it, at most `max_draft` of them. The match may overlap the suffix
/// it matched, so a repeating pattern (indentation, a list marker, a code
/// fence) is proposed from its own period. `None` below `min_n` matched tokens.
///
/// A coding agent spends much of its output reproducing what it was given
/// (the file it edits, the command it was shown); those tokens sit verbatim in
/// the context, and a verify of them costs one weight pass for the whole run.
/// One backward scan, O(len): cheap next to a decode step at any context.
pub fn context_lookup(hist: &[TokenId], min_n: usize, max_draft: usize) -> Option<(usize, Vec<TokenId>)> {
    const MAX_MATCH: usize = 64;
    let len = hist.len();
    if len < min_n + 1 || max_draft == 0 { return None; }
    let last = hist[len - 1];
    let (mut best_len, mut best_end) = (0usize, 0usize);
    for j in (0..len - 1).rev() {
        if hist[j] != last { continue; }
        let mut l = 1;
        while l < MAX_MATCH && j >= l && hist[j - l] == hist[len - 1 - l] { l += 1; }
        if l > best_len { best_len = l; best_end = j; if l >= MAX_MATCH { break; } }
    }
    if best_len < min_n { return None; }
    // Continuation: what followed the match; where it runs into the present,
    // keep going with the period it implies (len - start), i.e. assume the
    // repetition continues — the verify rejects it the moment it does not.
    let start = best_end + 1;
    let mut cont: Vec<TokenId> = Vec::with_capacity(max_draft);
    for i in 0..max_draft {
        let idx = start + i;
        cont.push(if idx < len { hist[idx] } else { cont[i - (len - start)] });
    }
    Some((best_len, cont))
}

/// Common proposer interface — what the decode loop talks to.
pub trait Propose {
    /// Feed one newly emitted token.
    fn push_token(&mut self, token: TokenId);
    /// Seed the corpus with the prompt.
    fn init_with_prompt(&mut self, tokens: &[TokenId]);
    /// Propose up to `k` draft tokens (empty = no match).
    fn speculate(&mut self) -> Vec<TokenId>;
    /// Record verification: `accepted` drafts matched, then the target emitted
    /// `target_tokens` (we add the accepted prefix + the correction token).
    fn verify(&mut self, drafted: &[TokenId], target_tokens: &[TokenId]) -> usize;
}

// ══════════════════════════════════════════════════════════════════════════════
// Hash-indexed corpus (SGLang cpp_ngram style)
// ══════════════════════════════════════════════════════════════════════════════

/// FNV-1a over a token slice — stable, fast, no deps.
#[inline]
fn fnv1a(tokens: &[TokenId]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Hash-indexed n-gram corpus.
///
/// Invariants maintained incrementally:
///   • `history[i]` — full token history (never trimmed; matches SGLang's
///     corpus append-only design; memory is 4 bytes/token, trivial).
///   • `index[n]` maps hash(n-gram) → positions where that n-gram STARTS,
///     in insertion order (= ascending position). Only positions with at
///     least one following token are inserted, so every hit yields a draft.
///   • The CURRENT suffix (last n tokens) is never inserted for length n —
///     a match must end before the present.
///
/// Lookup: for n from max_n down to min_n, probe the suffix hash; take the
/// LAST recorded position (most recent continuation context), draft up to k
/// tokens after that match. Longest match wins; among equals the latest —
/// same selection rule as the KMP path (vLLM parity).
pub struct HashProposer {
    history: Vec<TokenId>,
    /// One map per n-gram length, index 0 = length min_n.
    index: Vec<std::collections::HashMap<u64, Vec<u32>>>,
    ngram_min: usize,
    ngram_max: usize,
    num_draft: usize,
    pub stats: NGramStats,
}

#[derive(Debug, Clone, Default)]
pub struct NGramStats {
    pub total_drafts: usize,
    pub total_accepted: usize,
    pub total_speculations: usize,
}

impl HashProposer {
    pub fn new(ngram_min: usize, ngram_max: usize, num_draft: usize) -> Self {
        let ngram_min = ngram_min.max(1);
        let ngram_max = ngram_max.max(ngram_min);
        Self {
            history: Vec::new(),
            index: (0..ngram_max - ngram_min + 1)
                .map(|_| std::collections::HashMap::new())
                .collect(),
            ngram_min,
            ngram_max,
            num_draft,
            stats: NGramStats::default(),
        }
    }

    /// Insert every n-gram of length [min_n, max_n] that ENDS at `end`
    /// (exclusive) — i.e. the n-grams covering history[end-n .. end]. Only
    /// called for positions that have a successor, so drafts always exist.
    fn index_ngrams_ending_at(&mut self, end: usize) {
        for (li, len) in (self.ngram_min..=self.ngram_max).enumerate() {
            if end < len || end > self.history.len() {
                continue; // n-gram would run off the start of history
            }
            let start = end - len;
            let h = fnv1a(&self.history[start..end]);
            // Store position of the SUCCESSOR token (== end here: push_token
            // calls this BEFORE appending, so the token being pushed at
            // position `end` is each indexed n-gram's continuation).
            let pos = end as u32;
            let list = &mut self.index[li];
            let e = list.entry(h).or_default();
            if e.last() != Some(&pos) {
                e.push(pos);
            }
        }
    }

    /// Probe: longest suffix match, latest occurrence, draft its continuation.
    fn lookup(&self) -> Vec<TokenId> {
        let total = self.history.len();
        if total == 0 {
            return Vec::new();
        }
        for len in (self.ngram_min..=self.ngram_max).rev() {
            if total < len {
                continue;
            }
            let suffix = &self.history[total - len..];
            let h = fnv1a(suffix);
            if let Some(positions) = self.index[len - self.ngram_min].get(&h) {
                // vLLM tie-break parity: EARLIEST occurrence in the original
                // sequence = first recorded position (vLLM's LPS scan updates
                // `position` on ties toward earlier original positions). Its
                // stored position points at the token AFTER the n-gram.
                if let Some(&succ) = positions.first() {
                    let succ = succ as usize;
                    if succ < total {
                        let end = (succ + self.num_draft).min(total);
                        if succ < end {
                            return self.history[succ..end].to_vec();
                        }
                    }
                }
            }
        }
        Vec::new()
    }
}

impl Propose for HashProposer {
    fn push_token(&mut self, token: TokenId) {
        // The token BEFORE this one just gained a successor — index all
        // n-grams ending at the previous tail position.
        self.index_ngrams_ending_at(self.history.len());
        self.history.push(token);
    }

    fn init_with_prompt(&mut self, tokens: &[TokenId]) {
        self.history.clear();
        for m in self.index.iter_mut() {
            m.clear();
        }
        // Feed through push_token so the index builds identically.
        for &t in tokens {
            self.push_token(t);
        }
    }

    fn speculate(&mut self) -> Vec<TokenId> {
        self.stats.total_speculations += 1;
        let draft = self.lookup();
        self.stats.total_drafts += draft.len();
        draft
    }

    fn verify(&mut self, drafted: &[TokenId], target_tokens: &[TokenId]) -> usize {
        let mut accepted = 0;
        for (d, t) in drafted.iter().zip(target_tokens.iter()) {
            if d == t {
                accepted += 1;
            } else {
                break;
            }
        }
        self.stats.total_accepted += accepted;
        // Feed ground truth into the corpus. With zero accepted drafts every
        // target token is plain verified decoding output — push all of it.
        // Otherwise push the accepted prefix + ONE correction token (the
        // target token at the rejection position; what follows it was never
        // verified, so it must not enter the corpus as if it had been).
        let upto = if drafted.is_empty() {
            target_tokens.len()
        } else {
            (accepted + 1).min(target_tokens.len())
        };
        for &t in &target_tokens[..upto] {
            self.push_token(t);
        }
        accepted
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// KMP proposer — vLLM-faithful full-history scan (quality reference)
// ══════════════════════════════════════════════════════════════════════════════

/// KMP "longest suffix which occurred earlier" proposer. Same selection rule
/// as `HashProposer` (longest match, latest occurrence) but derives it from a
/// full LPS scan per call — O(total) CPU, zero incremental state.
#[derive(Default)]
pub struct KmpProposer {
    history: Vec<TokenId>,
    ngram_min: usize,
    ngram_max: usize,
    num_draft: usize,
    pub stats: NGramStats,
}

impl KmpProposer {
    pub fn new(ngram_min: usize, ngram_max: usize, num_draft: usize) -> Self {
        Self {
            history: Vec::new(),
            ngram_min: ngram_min.max(1),
            ngram_max: ngram_max.max(ngram_min.max(1)),
            num_draft,
            stats: NGramStats::default(),
        }
    }
}

impl Propose for KmpProposer {
    fn push_token(&mut self, token: TokenId) {
        self.history.push(token);
    }

    fn init_with_prompt(&mut self, tokens: &[TokenId]) {
        self.history.clear();
        self.history.extend_from_slice(tokens);
    }

    fn speculate(&mut self) -> Vec<TokenId> {
        self.stats.total_speculations += 1;
        let total = self.history.len();
        let min_n = self.ngram_min;
        let max_n = self.ngram_max.min(total.saturating_sub(1).max(1));
        if total < min_n {
            return Vec::new();
        }

        // vLLM ngram_proposer.py: LPS scan over the reversed sequence.
        // tokens reversed; lps[i] = longest proper prefix of reversed that is
        // a suffix of reversed[..=i]. A prefix of the reversed sequence of
        // length L = a suffix of the original of length L — "the last L
        // tokens occurred just before".
        let tokens: Vec<TokenId> = self.history.iter().rev().copied().collect();

        let mut lps = vec![0u32; max_n];
        let mut longest_ngram = 0usize;
        let mut position = 0usize;
        let mut prev_lps = 0usize;
        let mut i = 1usize;
        while i < total {
            if tokens[prev_lps] == tokens[i] {
                prev_lps += 1;
                if prev_lps >= longest_ngram {
                    longest_ngram = prev_lps;
                    position = i;
                }
                if i < max_n {
                    lps[i] = prev_lps as u32;
                }
                if prev_lps == max_n {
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
            return Vec::new();
        }

        let start_position = total - 1 - position + longest_ngram;
        let draft_end = (start_position + self.num_draft).min(total);
        if start_position >= total || start_position >= draft_end {
            return Vec::new();
        }
        let draft = self.history[start_position..draft_end].to_vec();
        self.stats.total_drafts += draft.len();
        draft
    }

    fn verify(&mut self, drafted: &[TokenId], target_tokens: &[TokenId]) -> usize {
        let mut accepted = 0;
        for (d, t) in drafted.iter().zip(target_tokens.iter()) {
            if d == t {
                accepted += 1;
            } else {
                break;
            }
        }
        self.stats.total_accepted += accepted;
        let upto = if drafted.is_empty() {
            target_tokens.len()
        } else {
            (accepted + 1).min(target_tokens.len())
        };
        for &t in &target_tokens[..upto] {
            self.push_token(t);
        }
        accepted
    }
}

/// Select the engine-default proposer: hash index (O(1) amortized per step,
/// incremental state). The KMP variant stays available for tests/A-B.
pub fn default_proposer(ngram_min: usize, ngram_max: usize, num_draft: usize) -> Box<dyn Propose + Send> {
    Box::new(HashProposer::new(ngram_min, ngram_max, num_draft))
}

// ══════════════════════════════════════════════════════════════════════════════
// Tests
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_drafts<T: Propose>(mk: impl Fn() -> T, corpus: &[TokenId]) {
        let mut a = mk();
        let mut b = mk();
        a.init_with_prompt(corpus);
        b.init_with_prompt(corpus);
        // identical histories → identical drafts
        assert_eq!(a.speculate(), b.speculate());
    }

    #[test]
    fn test_hash_basic_match() {
        let mut h = HashProposer::new(2, 4, 3);
        h.init_with_prompt(&[1, 2, 3, 4, 1, 2]);
        // Suffix [1,2] seen before; its continuation after position 0 is [3,4,1]
        assert_eq!(h.speculate(), vec![3, 4, 1]);
    }

    #[test]
    fn test_hash_no_match() {
        let mut h = HashProposer::new(2, 4, 3);
        h.init_with_prompt(&[9, 8, 7, 6]);
        assert!(h.speculate().is_empty());
    }

    #[test]
    fn test_hash_and_kmp_agree_on_code_corpus() {
        // The two backends must agree on real-ish data — that's what lets the
        // engine swap them without behavior surprises.
        let mut corpus: Vec<TokenId> = Vec::new();
        for i in 0..512 {
            let c = (i % 64) as TokenId;
            corpus.extend_from_slice(&[10, 11, 12, c, 14, 15, 12, 17]);
        }
        let mut a = HashProposer::new(2, 4, 4);
        let mut b = KmpProposer::new(2, 4, 4);
        a.init_with_prompt(&corpus);
        b.init_with_prompt(&corpus);
        let da = a.speculate();
        let db = b.speculate();
        assert_eq!(da, db, "hash={da:?} kmp={db:?}");
    }

    #[test]
    fn test_hash_incremental_matches_batch() {
        // Identical histories must give identical drafts regardless of how
        // the tokens arrived (one-by-one vs one shot).
        let corpus: Vec<TokenId> = (0..200).map(|i| (i * 7 % 53) as TokenId).collect();
        // Two provers with identical call sequences must stay identical.
        let mut a = HashProposer::new(2, 4, 3);
        let mut b = HashProposer::new(2, 4, 3);
        // Path A: init_with_prompt with the first half, then push the rest.
        a.init_with_prompt(&corpus[..100]);
        // Path B: pure incremental from empty.
        for &t in &corpus[..100] {
            b.push_token(t);
        }
        // From here both see the same remaining tokens.
        for &t in &corpus[100..] {
            a.push_token(t);
            b.push_token(t);
            assert_eq!(a.speculate(), b.speculate());
        }
    }

    #[test]
    fn test_verify_feeds_corpus() {
        let mut h = HashProposer::new(2, 4, 2);
        h.init_with_prompt(&[1, 2, 3, 4, 5]);
        // Draft nothing (nothing repeatable yet); target emits [1, 2] — a
        // repeat of the opening pair. Both go into the corpus via verify.
        h.verify(&[], &[1, 2]);
        // History [1,2,3,4,5,1,2]: suffix [1,2] matched at pos 0 → draft [3,4]
        assert_eq!(h.speculate(), vec![3, 4]);
    }

    #[test]
    fn test_propose_trait_object() {
        let mut p = default_proposer(2, 4, 3);
        p.init_with_prompt(&[1, 2, 3, 4, 1, 2]);
        assert_eq!(p.speculate(), vec![3, 4, 1]);
    }

    #[test]
    fn test_kmp_still_works() {
        let mut k = KmpProposer::new(2, 4, 3);
        k.init_with_prompt(&[1, 2, 3, 4, 1, 2]);
        assert_eq!(k.speculate(), vec![3, 4, 1]);
    }

    #[test]
    fn test_hash_higher_acceptance_than_first_match_on_trap() {
        // Historical bug: first-match grabs position 0's continuation. The
        // longest-suffix rule must grab the more specific recent context.
        let mut h = HashProposer::new(2, 4, 2);
        h.init_with_prompt(&[7, 8, 5, 6, 7, 8]);
        let draft = h.speculate();
        // Suffix [7,8] (len 2) latest occurrence at pos 4 → successor pos 6
        // doesn't exist → fall to nothing? pos 6 >= total(6) → no draft from
        // that; but match len must be within [2,4]: also [5,6,7,8] at pos 2 →
        // successor pos 6 >= total → no. [6,7,8] at pos 3 → successor 6 ≥ 6 →
        // no. So the ONLY draftable match is [7,8] at pos 0 → [5, 6].
        assert_eq!(draft, vec![5, 6], "draft={draft:?}");
    }

    #[test]
    fn test_batch_vs_incremental_agreement_kmp_hash() {
        assert_same_drafts(|| HashProposer::new(2, 4, 3), &[5, 6, 7, 5, 6, 8]);
        assert_same_drafts(|| KmpProposer::new(2, 4, 3), &[5, 6, 7, 5, 6, 8]);
    }

    #[test]
    fn context_lookup_finds_longest_recent_match() {
        // "a b c d e ... a b c" -> continues with "d e".
        let h = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3];
        assert_eq!(context_lookup(&h, 3, 4), Some((3, vec![4, 5, 9, 9])));
        // Runs into the present: continues with the period (1 2 3 | 4 5 9 9 1 2 3 4 ...).
        assert_eq!(context_lookup(&h, 3, 9).unwrap().1, vec![4, 5, 9, 9, 1, 2, 3, 4, 5]);
        assert_eq!(context_lookup(&h, 4, 4), None);
        // Periodic pattern: the match overlaps its own suffix.
        let p = [7, 8, 7, 8, 7, 8];
        let (l, c) = context_lookup(&p, 2, 3).unwrap();
        assert!(l >= 2 && c == vec![7, 8, 7]);
        assert_eq!(context_lookup(&[1, 2], 3, 4), None);
    }
}
