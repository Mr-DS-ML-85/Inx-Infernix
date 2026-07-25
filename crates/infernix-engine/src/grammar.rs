// ══════════════════════════════════════════════════════════════════════════════
// GRAMMAR — Structured output / constrained decoding (SGLang §4)
// ══════════════════════════════════════════════════════════════════════════════
//
// How it works:
//   1. Compile the requested grammar into an incremental recognizer.
//   2. At each decode step, ask the recognizer which tokens keep the output
//      on a path to a valid document.
//   3. Set every other token's logit to -infinity, so sampling cannot pick it.
//   4. Feed the sampled token back in so the recognizer advances.
//
// Step 4 is not optional. Skipping it leaves the recognizer in its start state
// forever and the constraint silently degenerates to "first token only".
//
// The mask tests the WHOLE token, not just its first character. A first-char
// test is unsound: from a state where `[` is legal, it would admit the token
// `["]` because the token starts with `[`, even though the token as a whole is
// not valid JSON.

use std::collections::HashMap;

use crate::json_pda::{JsonPda, Root, StateKey};

/// Cap on cached masks. Each entry is `vocab_size` bits — ~19 KB for a 152k
/// vocabulary — so this bounds the cache at a few MB for the lifetime of one
/// request. On overflow the cache is cleared wholesale rather than evicted
/// one entry at a time; a JSON document revisits far fewer than this many
/// distinct states, so in practice the limit is never reached.
const MAX_CACHED_MASKS: usize = 128;

/// Read the top-level `"type"` out of a JSON Schema.
///
/// This is the one part of a schema that maps directly onto something the
/// recognizer can enforce today. Anything unparseable or unrecognised falls
/// back to "any JSON value", which is weaker but never wrong.
fn root_type_of(schema: &str) -> Root {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(schema) else {
        return Root::Any;
    };
    match v.get("type").and_then(|t| t.as_str()) {
        Some("object") => Root::Object,
        Some("array") => Root::Array,
        _ => Root::Any,
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// TRAIT
// ══════════════════════════════════════════════════════════════════════════════

/// Grammar backend trait — all grammar implementations must implement this.
pub trait GrammarBackend {
    /// Apply the grammar constraint to logits, setting invalid tokens to
    /// -infinity.
    fn apply_constraint(&mut self, logits: &mut [f32], tokens: &[u32], vocab_size: usize);

    /// Reset to the start state (for a new generation).
    fn reset(&mut self);

    /// Is the output a complete, valid document as of right now?
    fn is_accepting(&self) -> bool;

    /// How many tokens are legal from the current state. Diagnostics only —
    /// it costs a full vocabulary scan.
    fn valid_token_count(&self, vocab_size: usize) -> usize;

    /// Advance by the text of the token that was just sampled. Returns false
    /// if the recognizer rejected it, which means the mask and the recognizer
    /// disagree — a bug in the backend.
    fn accept_token(&mut self, token_str: &str) -> bool;

    /// Advance by token id, resolving the surface form through the backend's
    /// own vocab map.
    ///
    /// The decode loop only ever holds token ids and must not be forced to
    /// carry a tokenizer just to feed the grammar. Ids that emit no text
    /// (BOS/EOS and other specials) are accepted without advancing.
    fn accept_token_id(&mut self, token_id: u32) -> bool;
}

/// Compile a transport-level [`GrammarSpec`] into a live backend.
///
/// `vocab` maps token id -> the exact text that token emits, as produced by
/// `TokenizerWrapper::vocab_map()`. It must be the *full* vocabulary of the
/// model being served; a partial map silently leaves the missing ids
/// unconstrained. It is borrowed, not cloned — it is ~150k strings and the
/// tokenizer caches it for the process lifetime.
///
/// Returns `Err` for grammar kinds that are not implemented yet, so the server
/// can reject the request instead of quietly applying a weaker constraint than
/// the caller asked for.
///
/// [`GrammarSpec`]: infernix_core::GrammarSpec
pub fn compile<'v>(
    spec: &infernix_core::GrammarSpec,
    vocab: &'v HashMap<u32, String>,
) -> std::result::Result<Box<dyn GrammarBackend + Send + 'v>, String> {
    use infernix_core::GrammarSpec as S;
    match spec {
        // OpenAI's `response_format: {"type": "json_object"}` promises an
        // object, not an arbitrary JSON value.
        S::JsonObject => Ok(Box::new(JsonGrammar::new(vocab, Root::Object))),

        S::JsonSchema(schema) => {
            // The root `"type"` is enforced. Per-property enforcement
            // (required keys, value types, enums) is not built yet — say so
            // rather than let the caller believe the whole schema was applied.
            tracing::warn!(
                "guided_json/json_schema: enforcing well-formed JSON and the root type only; \
                 property-level schema constraints are not implemented yet"
            );
            Ok(Box::new(JsonGrammar::new(vocab, root_type_of(schema))))
        }

        // The previous implementations built an FSM that treated every regex
        // metacharacter as a literal and parsed GBNF by scanning lines for
        // `::=`. Neither enforced anything close to the requested language.
        // Failing loudly beats returning text that looks constrained but is
        // not.
        S::Regex(_) => Err(
            "guided_regex is not implemented yet (no regex engine is wired to the sampler)"
                .to_string(),
        ),
        S::Gbnf(_) => Err(
            "guided_grammar (GBNF) is not implemented yet (no GBNF parser is wired to the sampler)"
                .to_string(),
        ),
    }
}

/// Set every logit whose bit is clear to -infinity.
///
/// Words that are all-ones are skipped outright, which is the common case: in
/// most states the great majority of the vocabulary is legal, so this walks
/// 64 logits at a time instead of one.
///
/// Ids past the end of `mask` are masked, not left alone. They are positions in
/// the logit vector with no corresponding vocabulary entry, and leaving them
/// live lets argmax select an id that cannot be detokenized.
fn apply_mask(logits: &mut [f32], mask: &[u64]) {
    for (w, chunk) in logits.chunks_mut(64).enumerate() {
        let bits = mask.get(w).copied().unwrap_or(0);
        if bits == u64::MAX {
            continue;
        }
        if bits == 0 {
            chunk.fill(f32::NEG_INFINITY);
            continue;
        }
        for (i, slot) in chunk.iter_mut().enumerate() {
            if bits & (1u64 << i) == 0 {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// JSON
// ══════════════════════════════════════════════════════════════════════════════

/// Constrains output to a well-formed JSON document.
///
/// Backed by [`JsonPda`], a real pushdown recognizer — JSON allows unbounded
/// nesting, which no finite state machine can express.
pub struct JsonGrammar<'v> {
    /// Recognizer state for the text emitted so far.
    pda: JsonPda,
    /// Reusable trial recognizer. Testing a token means "would the recognizer
    /// still be alive after consuming this token's text?", which requires a
    /// throwaway copy. Reusing one buffer keeps the per-step mask free of
    /// allocation; cloning per token would mean ~150k allocations per token.
    scratch: JsonPda,
    /// token id -> emitted text. Borrowed from the tokenizer's cached map.
    vocab: &'v HashMap<u32, String>,
    /// Recognizer state -> allowed-token bitset (bit `i` set = token `i` legal).
    ///
    /// Which tokens are legal is a pure function of the recognizer state, and
    /// that state repeats constantly during generation: every step inside a
    /// string literal shares one state, as does every step inside a number.
    /// Without this, each of those steps re-simulates the PDA over all ~152k
    /// vocabulary entries to arrive at the identical answer.
    cache: HashMap<StateKey, Box<[u64]>>,
    /// Bitset width, in u64 words, sized to the largest id in `vocab`.
    words: usize,
    /// Every token's text, concatenated. Indexed via `spans`.
    ///
    /// A cache miss replays the recognizer over the whole vocabulary. Walking
    /// a `HashMap<u32, String>` to do that chases one pointer per entry in hash
    /// order; this buffer is contiguous and visited in id order, so the miss
    /// costs a linear scan of ~1 MB instead of 152k scattered loads.
    text: Vec<u8>,
    /// Per token id: `(start, len)` into `text`.
    ///
    /// `start == ABSENT` marks an id with no vocabulary entry. Those are always
    /// masked: they are positions in the logit vector that cannot be
    /// detokenized, so allowing one would emit garbage. This is deliberately
    /// distinct from `len == 0`, which is a real control token (EOS and
    /// friends) that emits no text and is legal once the document is complete.
    spans: Vec<(u32, u32)>,
    /// Ids of the real, text-less control tokens, for the dead-end fallback.
    control_ids: Vec<u32>,
}

/// `spans` sentinel for "no vocabulary entry with this id".
const ABSENT: u32 = u32::MAX;

impl<'v> JsonGrammar<'v> {
    pub fn new(vocab: &'v HashMap<u32, String>, root: Root) -> Self {
        let max_id = vocab.keys().copied().max().unwrap_or(0) as usize;

        // Flatten once per request. This copies the vocabulary's bytes (~1 MB),
        // which is paid back by the first cache miss.
        let total: usize = vocab.values().map(|s| s.len()).sum();
        let mut text = Vec::with_capacity(total);
        let mut spans = vec![(ABSENT, 0u32); max_id + 1];
        let mut control_ids = Vec::new();
        for (&id, s) in vocab.iter() {
            spans[id as usize] = (text.len() as u32, s.len() as u32);
            text.extend_from_slice(s.as_bytes());
            if s.is_empty() {
                control_ids.push(id);
            }
        }

        JsonGrammar {
            pda: JsonPda::with_root(root),
            scratch: JsonPda::with_root(root),
            vocab,
            cache: HashMap::new(),
            words: max_id / 64 + 1,
            text,
            spans,
            control_ids,
        }
    }

    /// Build the allowed-token bitset for the current recognizer state.
    ///
    /// This is the expensive path — one PDA replay per vocabulary entry — and
    /// is what the cache exists to avoid repeating.
    fn build_mask(&mut self) -> Box<[u64]> {
        let mut bits = vec![0u64; self.words].into_boxed_slice();
        let complete = self.pda.is_complete();
        let mut n_valid = 0usize;

        for (id, &(start, len)) in self.spans.iter().enumerate() {
            if start == ABSENT {
                // No such token. Bit stays clear, so it is masked.
                continue;
            }
            let allowed = if len == 0 {
                // A control token (EOS, BOS, `<|im_end|>`, ...). It emits no
                // text so it cannot break the grammar, but it does END
                // generation — allow it only once the document is finished,
                // otherwise the model can stop on `{"a":`.
                complete
            } else {
                let s = &self.text[start as usize..(start + len) as usize];
                self.scratch.copy_from(&self.pda);
                self.scratch.accept_bytes(s)
            };
            if allowed {
                bits[id / 64] |= 1u64 << (id % 64);
                n_valid += 1;
            }
        }

        if n_valid == 0 {
            // Dead end: no token can continue the document. Masking everything
            // would leave argmax to pick an arbitrary index out of an all
            // -infinity vector, emitting a garbage token. Re-admit the
            // text-less tokens so generation stops here instead, and leave
            // their logits untouched so the model's preferred stop token wins.
            for &id in &self.control_ids {
                bits[id as usize / 64] |= 1u64 << (id % 64);
            }
        }

        bits
    }
}

impl GrammarBackend for JsonGrammar<'_> {
    fn apply_constraint(&mut self, logits: &mut [f32], _tokens: &[u32], _vocab_size: usize) {
        // Reuse the mask for this state if it has been seen before. `None`
        // means the document is nested past what a key can encode, which is
        // rare enough to just recompute.
        match self.pda.state_key() {
            Some(k) => {
                if !self.cache.contains_key(&k) {
                    if self.cache.len() >= MAX_CACHED_MASKS {
                        self.cache.clear();
                    }
                    let bits = self.build_mask();
                    self.cache.insert(k, bits);
                }
                apply_mask(logits, &self.cache[&k]);
            }
            None => {
                // Uncacheable state: build, apply, discard.
                let bits = self.build_mask();
                apply_mask(logits, &bits);
            }
        }
    }

    fn reset(&mut self) {
        self.pda.reset();
    }

    fn is_accepting(&self) -> bool {
        self.pda.is_complete()
    }

    fn valid_token_count(&self, _vocab_size: usize) -> usize {
        let mut scratch = JsonPda::new();
        let complete = self.pda.is_complete();
        self.vocab
            .values()
            .filter(|text| {
                if text.is_empty() {
                    return complete;
                }
                scratch.copy_from(&self.pda);
                scratch.accept_str(text)
            })
            .count()
    }

    fn accept_token(&mut self, token_str: &str) -> bool {
        if token_str.is_empty() {
            return true;
        }
        self.pda.accept_str(token_str)
    }

    fn accept_token_id(&mut self, token_id: u32) -> bool {
        match self.vocab.get(&token_id) {
            Some(text) if !text.is_empty() => self.pda.accept_str(text),
            // Absent from the map, or a control token that emits nothing.
            _ => true,
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// TESTS
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny vocabulary with the shapes that matter: single characters,
    /// multi-character tokens, a token that is a valid prefix but invalid as a
    /// whole, and a text-less control token standing in for EOS.
    fn test_vocab() -> HashMap<u32, String> {
        let entries: [(u32, &str); 15] = [
            (0, "{"),
            (1, "}"),
            (2, "["),
            (3, "]"),
            (4, "\""),
            (5, ":"),
            (6, ","),
            (7, "1"),
            (8, "true"),
            (9, "abc"),
            (10, "\"a\""),
            // Starts with a legal `[` but cannot be completed: an array is
            // never closed by `}`. A first-character mask admits it because
            // char 0 is `[`.
            (11, "[}"),
            (12, "{}"),
            // Control token: emits no text (EOS).
            (13, ""),
            // The exact string the old grammar emitted as a final answer. It
            // IS a live prefix (of `["]"]`), so the mask must allow it — what
            // stops it being the answer is that EOS stays masked until the
            // document is complete. Covered in the EOS test below.
            (14, "[\"]"),
        ];
        entries.iter().map(|(id, s)| (*id, s.to_string())).collect()
    }

    /// Which ids survive the mask from the grammar's current state.
    fn allowed(g: &mut JsonGrammar, vocab: &HashMap<u32, String>) -> Vec<u32> {
        let n = vocab.len();
        let mut logits = vec![0.0f32; n];
        g.apply_constraint(&mut logits, &[], n);
        (0..vocab.len() as u32).filter(|&i| logits[i as usize].is_finite()).collect()
    }

    /// The mask a cache returns must be the mask a fresh scan would produce.
    ///
    /// This is the whole risk of caching: a state fingerprint that collapses
    /// two states which do NOT accept the same tokens would silently hand back
    /// the wrong mask, and the output would still look like valid JSON. So
    /// every step of a nested document is cross-checked against the recognizer
    /// simulated directly, with no cache in the path.
    #[test]
    fn cached_masks_match_an_uncached_scan() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        // Built to revisit states, which is where the cache earns its keep:
        // a string spanning several tokens (every step inside it shares one
        // state) and three key/value pairs at the same depth (each `,`, key,
        // `:` and value repeats the state of the pair before it).
        let script = [
            "{", "\"", "abc", "abc", "\"", ":", "1", ",", "\"a\"", ":", "1", ",", "\"a\"", ":",
            "1", "}",
        ];

        let mut reference = JsonPda::new();
        for (step, tok) in script.iter().enumerate() {
            let got = allowed(&mut g, &vocab);

            // Independent ground truth: replay the reference recognizer over
            // each vocabulary entry from scratch.
            let complete = reference.is_complete();
            let mut want: Vec<u32> = vocab
                .iter()
                .filter(|(_, text)| {
                    if text.is_empty() {
                        return complete;
                    }
                    let mut probe = reference.clone();
                    probe.accept_str(text)
                })
                .map(|(&id, _)| id)
                .collect();
            want.sort_unstable();

            assert_eq!(got, want, "mask diverged at step {} (before {:?})", step, tok);

            assert!(g.accept_token(tok), "grammar rejected {:?} at step {}", tok, step);
            assert!(reference.accept_str(tok), "reference rejected {:?}", tok);
        }

        assert!(g.is_accepting());
        // 16 decode steps, 7 distinct states: the other 9 were served from the
        // cache without touching the recognizer. That ratio is the reason the
        // cache exists, so regressing it should fail the test.
        assert_eq!(g.cache.len(), 7, "expected 7 distinct states across {} steps", script.len());
    }

    #[test]
    fn mask_validates_the_whole_token_not_just_its_first_char() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        let ids = allowed(&mut g, &vocab);

        // `[` (id 2) opens an array and is legal.
        assert!(ids.contains(&2), "`[` must be legal at the start of a document");
        // `[}` (id 11) starts with the same legal `[`, so a first-character
        // mask admits it — but an array is never closed by `}`.
        assert!(
            !ids.contains(&11),
            "`[}}` must be rejected: legal first char, illegal as a whole token"
        );
        // `abc` (id 9) is a bare word, illegal anywhere outside a string.
        assert!(!ids.contains(&9), "`abc` is not a JSON value");
        // Only the leading `t` of `true` is a legal first char of a value, and
        // the whole token is legal too, so it must survive.
        assert!(ids.contains(&8), "`true` is a complete legal value");
    }

    #[test]
    fn mask_tracks_state_across_tokens() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        // At the start, `}` cannot open a document.
        assert!(!allowed(&mut g, &vocab).contains(&1), "`}}` cannot start a document");

        // Open an object. Now a key string may start, and `}` may close it.
        assert!(g.accept_token("{"));
        let ids = allowed(&mut g, &vocab);
        assert!(ids.contains(&1), "`}}` must close an empty object");
        assert!(ids.contains(&4), "a key string must be able to start");
        assert!(!ids.contains(&7), "a bare number is not a legal object key");
        assert!(!ids.contains(&0), "`{{` is not legal where a key is expected");
    }

    #[test]
    fn eos_is_masked_until_the_document_is_complete() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        // id 13 is the text-less control token.
        assert!(!allowed(&mut g, &vocab).contains(&13), "EOS must be masked before any output");

        assert!(g.accept_token("{"));
        assert!(!allowed(&mut g, &vocab).contains(&13), "EOS must be masked inside an object");

        assert!(g.accept_token("}"));
        assert!(g.is_accepting());
        assert!(allowed(&mut g, &vocab).contains(&13), "EOS must be allowed once complete");
    }

    /// The concrete failure this whole module exists to prevent: the server
    /// used to answer a `response_format: json_object` request with `["]`.
    /// That token sequence is a legal JSON *prefix*, so the mask rightly
    /// permits it — what must stop it from being the final answer is that EOS
    /// stays masked while the string and array are still open.
    #[test]
    fn cannot_stop_on_an_unterminated_document() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        // id 14 is `["]` — permitted, because it can still become `["]"]`.
        assert!(allowed(&mut g, &vocab).contains(&14), "`[\"]` is a legal prefix");
        assert!(g.accept_token("[\"]"));

        // But it is not a document, so generation cannot end here.
        assert!(!g.is_accepting(), "`[\"]` is not a complete document");
        assert!(
            !allowed(&mut g, &vocab).contains(&13),
            "EOS must stay masked while the string and array are open"
        );

        // Closing it out reaches a state where stopping is allowed.
        assert!(g.accept_token("\""));
        assert!(g.accept_token("]"));
        assert!(g.is_accepting());
        assert!(allowed(&mut g, &vocab).contains(&13));
    }

    #[test]
    fn accept_token_id_matches_accept_token() {
        let vocab = test_vocab();

        let mut by_str = JsonGrammar::new(&vocab, Root::Any);
        let mut by_id = JsonGrammar::new(&vocab, Root::Any);

        assert!(by_str.accept_token("{}"));
        assert!(by_id.accept_token_id(12)); // id 12 is "{}"
        assert_eq!(by_str.is_accepting(), by_id.is_accepting());
        assert!(by_id.is_accepting());

        // A control token must not advance or fail.
        assert!(by_id.accept_token_id(13));
        assert!(by_id.is_accepting());
        // An id outside the vocab must not fail either.
        assert!(by_id.accept_token_id(u32::MAX));
    }

    #[test]
    fn reset_returns_to_the_start_state() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        assert!(g.accept_token("{}"));
        assert!(g.is_accepting());

        g.reset();
        assert!(!g.is_accepting());
        // `}` is illegal again at the start.
        assert!(!allowed(&mut g, &vocab).contains(&1));
    }

    #[test]
    fn multi_token_document_stays_constrained_end_to_end() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Any);

        // Drive {"a":1} through the same interface the decode loop uses,
        // checking the mask agrees with the recognizer at every step.
        for tok in ["{", "\"a\"", ":", "1", "}"] {
            let id = *vocab.iter().find(|(_, v)| v.as_str() == tok).unwrap().0;
            assert!(
                allowed(&mut g, &vocab).contains(&id),
                "token {tok:?} must be permitted by the mask at this position"
            );
            assert!(g.accept_token(tok), "recognizer must accept {tok:?}");
        }
        assert!(g.is_accepting(), "{{\"a\":1}} must be a complete document");
    }

    /// Without a root-type constraint the model satisfies a
    /// `response_format: json_object` request with a bare `1.1` — well-formed
    /// JSON, and not what the caller asked for. Observed on Qwen2.5-0.5B
    /// before this was added.
    #[test]
    fn json_object_root_must_be_an_object() {
        let vocab = test_vocab();
        let mut g = JsonGrammar::new(&vocab, Root::Object);

        let ids = allowed(&mut g, &vocab);
        assert!(ids.contains(&0), "`{{` must open the document");
        assert!(!ids.contains(&2), "`[` must not: the root is pinned to an object");
        assert!(!ids.contains(&7), "a bare number must not be a whole document");
        assert!(!ids.contains(&8), "a bare `true` must not be a whole document");
        assert!(!ids.contains(&4), "a bare string must not be a whole document");

        // The restriction applies only to the root: nested values are free.
        assert!(g.accept_token("{"));
        assert!(g.accept_token("\"a\""));
        assert!(g.accept_token(":"));
        let ids = allowed(&mut g, &vocab);
        assert!(ids.contains(&2), "`[` is a legal value inside the object");
        assert!(ids.contains(&7), "a number is a legal value inside the object");
    }

    #[test]
    fn schema_root_type_is_read_from_the_schema() {
        let vocab = test_vocab();
        use infernix_core::GrammarSpec as S;

        // An array-rooted schema must reject `{`.
        let mut g = compile(&S::JsonSchema(r#"{"type":"array"}"#.into()), &vocab).unwrap();
        let n = vocab.len();
        let mut logits = vec![0.0f32; n];
        g.apply_constraint(&mut logits, &[], n);
        assert!(logits[2].is_finite(), "`[` must open an array-rooted document");
        assert!(!logits[0].is_finite(), "`{{` must not");

        // An unparseable or type-less schema falls back to any JSON value —
        // weaker, but never wrong.
        let mut g = compile(&S::JsonSchema("not json".into()), &vocab).unwrap();
        let mut logits = vec![0.0f32; n];
        g.apply_constraint(&mut logits, &[], n);
        assert!(logits[0].is_finite() && logits[2].is_finite());
    }

    #[test]
    fn unimplemented_grammars_are_rejected_not_silently_weakened() {
        let vocab = test_vocab();
        use infernix_core::GrammarSpec as S;

        assert!(compile(&S::JsonObject, &vocab).is_ok());
        assert!(compile(&S::JsonSchema("{}".into()), &vocab).is_ok());
        assert!(compile(&S::Regex("[0-9]+".into()), &vocab).is_err());
        assert!(compile(&S::Gbnf("root ::= \"a\"".into()), &vocab).is_err());
    }
}
