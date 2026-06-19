//! Tokenizer wrapper — dispatches over multiple llama.cpp tokenizer families.
//!
//! Inlines, in this single file, the per-family ports of llama.cpp's
//! `llm_tokenizer_*` classes (currently SPM + GPT-2 byte-level BPE; WPM/UGM are
//! marked TODO). Keeping the dispatcher + every backend + every helper in one
//! file is intentional — the historic bugs around tokenizer routing came from
//! split-file wiring (path resolution, BOS/EOS mismatch, byte-fallback
//! disagreement). Co-locating means one read confirms the whole path.
//!
//! Construction paths:
//!  - [`TokenizerWrapper::from_file`]: load a sidecar `tokenizer.json` via the
//!    HuggingFace `tokenizers` crate (covers any pre-built `tokenizer.json`).
//!  - [`TokenizerWrapper::from_gguf`]: dispatch on `tokenizer.ggml.model`:
//!      * `"gpt2"`  → byte-level BPE assembled in-memory (Qwen, Llama-3, Phi,
//!         SmolLM, GPT-2, Falcon3, OLMo-E, …).
//!      * `"llama"` → pure-Rust SentencePiece BPE-mode port of
//!         `llm_tokenizer_spm` (Llama 1/2, TinyLlama, Mistral, Vicuna, Yi,
//!         Baichuan, Alpaca, …).
//!      * `"bert"` / `"t5"` → TODO (WPM / Unigram).

use std::collections::{BinaryHeap, HashMap};
use std::str::FromStr;

use infernix_core::{InfernixError, Result};
use tokenizers::Tokenizer;

use crate::gguf::GgufReader;

/// Backend selector — kept private so all dispatch funnels through
/// [`TokenizerWrapper`]'s public surface. Adding a new family means: add a
/// variant here, add its ctor in `from_gguf`, and add a `match` arm in each
/// public method below.
enum Backend {
    /// Byte-level BPE driven by the HuggingFace `tokenizers` crate (sidecar
    /// `tokenizer.json` or in-memory-assembled GGUF→json).
    Bpe(Tokenizer),
    /// Pure-Rust SentencePiece port — see `SpmTokenizer` further down.
    Spm(SpmTokenizer),
}

pub struct TokenizerWrapper {
    backend: Backend,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    /// Mirrors GGUF `tokenizer.ggml.add_bos_token`. When `true`, the encode
    /// path injects the BOS token automatically — Llama-family SPM models are
    /// TRAINED with BOS at position 0 and produce stuck-token gibberish
    /// (the famous "给给给给…" TinyLlama symptom) when it's missing.
    /// llama.cpp respects the same flag in `src/llama-vocab.cpp` line 3303.
    auto_add_bos: bool,
}

impl TokenizerWrapper {
    pub fn from_file(path: &str) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| InfernixError::TokenizerError(format!("Failed to load tokenizer: {e}")))?;

        let bos_token_id = tokenizer.token_to_id("<s>").or_else(|| tokenizer.token_to_id("<|begin_of_text|>"));
        let eos_token_id = tokenizer.token_to_id("</s>")
            .or_else(|| tokenizer.token_to_id("<|end_of_text|>"))
            .or_else(|| tokenizer.token_to_id("<|eot_id|>"));

        // Sidecar tokenizer.json carries its own BOS handling via post_processor;
        // we don't auto-inject. Caller passes `add_special=true` if they want BOS.
        Ok(Self { backend: Backend::Bpe(tokenizer), bos_token_id, eos_token_id, auto_add_bos: false })
    }

    /// Build a tokenizer directly from GGUF metadata (no sidecar `tokenizer.json`).
    ///
    /// Supports byte-level BPE (`tokenizer.ggml.model == "gpt2"`), which covers
    /// Qwen2/Qwen2.5, Llama-3.x, Phi, SmolLM, GPT-2, Falcon3, etc. SentencePiece
    /// (`"llama"`) / WordPiece (`"bert"`) return `Err`, so the caller can fall back
    /// to a sidecar file for those families.
    ///
    /// The construction mirrors the reference HuggingFace `tokenizer.json`: we
    /// assemble that exact JSON shape in-memory (vocab + merges pass straight
    /// through from the GGUF arrays; per-`tokenizer.ggml.pre` split regex from
    /// llama.cpp) and load it via `Tokenizer::from_str`.
    pub fn from_gguf(gguf: &GgufReader) -> Result<Self> {
        let model = gguf.tokenizer_model().unwrap_or("");

        // ── SPM path (Llama/TinyLlama/Mistral/Vicuna/Yi/Baichuan/…) ─────────
        // llama.cpp's `llm_tokenizer_spm` lives here in `tokenizer_spm`, plus
        // the orchestrator below that does whitespace-escape + BOS injection.
        if model == "llama" {
            let tokens = gguf.tokens().ok_or_else(|| {
                InfernixError::TokenizerError("from_gguf: missing tokenizer.ggml.tokens".into())
            })?;
            let scores = gguf.scores().ok_or_else(|| {
                InfernixError::TokenizerError(
                    "from_gguf: SPM 'llama' vocab requires tokenizer.ggml.scores".into())
            })?;
            let token_types = gguf.token_types();
            let unk_id = gguf.get_usize("tokenizer.ggml.unknown_token_id").map(|v| v as u32);

            let spm = SpmTokenizer::from_arrays(tokens.clone(), scores, token_types, unk_id);

            let bos_token_id = gguf.bos_token_id_opt()
                .or_else(|| spm.token_to_id("<s>"))
                .or_else(|| spm.token_to_id("<|begin_of_text|>"));
            let eos_token_id = gguf.eos_token_id_opt()
                .or_else(|| Some(gguf.eos_token_id()))
                .or_else(|| spm.token_to_id("</s>"));

            // GGUF flag: defaults TRUE for SPM (mirrors llama.cpp behavior — all
            // Llama-family SPM vocabs train with BOS at position 0).
            let auto_add_bos = gguf.get_usize("tokenizer.ggml.add_bos_token")
                .map(|v| v != 0)
                .unwrap_or(true);

            tracing::info!(
                "Tokenizer built from GGUF: model=llama (SPM) pre={} vocab={} bos={:?} eos={:?} auto_add_bos={}",
                gguf.tokenizer_pre().unwrap_or("default"),
                spm.n_tokens(), bos_token_id, eos_token_id, auto_add_bos
            );

            return Ok(Self { backend: Backend::Spm(spm), bos_token_id, eos_token_id, auto_add_bos });
        }

        // ── BPE path (gpt2-family — Qwen/Llama-3/Phi/SmolLM/…) ──────────────
        if model != "gpt2" {
            return Err(InfernixError::TokenizerError(format!(
                "from_gguf: unsupported tokenizer.ggml.model '{model}' \
                 (built-in support: 'gpt2' BPE, 'llama' SPM; 'bert'/'t5' planned). \
                 Provide a sidecar tokenizer.json for now."
            )));
        }

        let tokens = gguf.tokens().ok_or_else(|| {
            InfernixError::TokenizerError("from_gguf: missing tokenizer.ggml.tokens".into())
        })?;
        let merges = gguf.merges().ok_or_else(|| {
            InfernixError::TokenizerError("from_gguf: missing tokenizer.ggml.merges".into())
        })?;
        let token_types = gguf.token_types();
        let pre = gguf.tokenizer_pre().unwrap_or("gpt-2");

        // vocab: { token_string -> id }, id == array index.
        let mut vocab = serde_json::Map::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            vocab.insert(tok.clone(), serde_json::Value::from(id as u64));
        }

        // added_tokens: CONTROL (3) and USER_DEFINED (4) become whole-token units.
        // CONTROL → special=true (skipped on decode); USER_DEFINED → special=false.
        let mut added_tokens: Vec<serde_json::Value> = Vec::new();
        if let Some(tt) = &token_types {
            for (id, &ty) in tt.iter().enumerate() {
                if ty == 3 || ty == 4 {
                    if let Some(content) = tokens.get(id) {
                        added_tokens.push(serde_json::json!({
                            "id": id as u64,
                            "content": content,
                            "single_word": false,
                            "lstrip": false,
                            "rstrip": false,
                            "normalized": false,
                            "special": ty == 3,
                        }));
                    }
                }
            }
        }

        let split_regex = pretokenizer_regex(pre);
        let byte_level = serde_json::json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        });

        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": normalizer_json(pre),
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split",
                      "pattern": { "Regex": split_regex },
                      "behavior": "Isolated",
                      "invert": false },
                    byte_level,
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": merges,
            }
        });

        let json_str = serde_json::to_string(&tokenizer_json).map_err(|e| {
            InfernixError::TokenizerError(format!("from_gguf: serialize tokenizer.json: {e}"))
        })?;
        let tokenizer = Tokenizer::from_str(&json_str).map_err(|e| {
            InfernixError::TokenizerError(format!("from_gguf: build tokenizer from GGUF: {e}"))
        })?;

        let bos_token_id = gguf.bos_token_id_opt();
        let eos_token_id = gguf.eos_token_id_opt().or_else(|| Some(gguf.eos_token_id()));

        // BPE GGUFs (Qwen / Llama-3 / SmolLM / …): respect the GGUF flag too.
        // Most Qwen GGUFs default to FALSE (the chat template handles `<|im_start|>`);
        // Llama-3 typically TRUE.
        let auto_add_bos = gguf.get_usize("tokenizer.ggml.add_bos_token")
            .map(|v| v != 0)
            .unwrap_or(false);

        tracing::info!(
            "Tokenizer built from GGUF: model={model} pre={pre} vocab={} merges={} added={} auto_add_bos={}",
            tokens.len(), gguf.merges().map(|m| m.len()).unwrap_or(0), added_tokens.len(), auto_add_bos
        );

        Ok(Self { backend: Backend::Bpe(tokenizer), bos_token_id, eos_token_id, auto_add_bos })
    }

    /// Load a tokenizer for a model with Ollama-style "just works" fallback:
    ///   1. an explicit sidecar path (if provided and it exists),
    ///   2. a `tokenizer.json` sitting next to the GGUF,
    ///   3. otherwise build it straight from the GGUF metadata ([`Self::from_gguf`]).
    ///
    /// Step 3 is what lets a bare GGUF (the common case for HF GGUF repos, which
    /// ship no `tokenizer.json`) run with no extra files.
    pub fn load_auto(gguf: &GgufReader, explicit_sidecar: Option<&str>) -> Result<Self> {
        if let Some(p) = explicit_sidecar {
            if !p.is_empty() && std::path::Path::new(p).exists() {
                tracing::info!("Tokenizer: sidecar {p}");
                return Self::from_file(p);
            }
        }
        if let Some(dir) = std::path::Path::new(&gguf.path).parent() {
            let sibling = dir.join("tokenizer.json");
            if sibling.exists() {
                tracing::info!("Tokenizer: sibling {}", sibling.display());
                return Self::from_file(&sibling.to_string_lossy());
            }
        }
        tracing::info!("Tokenizer: building from GGUF metadata (no sidecar tokenizer.json)");
        Self::from_gguf(gguf)
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Bpe(t) => {
                let encoding = t.encode(text, add_special)
                    .map_err(|e| InfernixError::TokenizerError(format!("Encode failed: {e}")))?;
                Ok(encoding.get_ids().to_vec())
            }
            Backend::Spm(spm) => {
                let mut out = Vec::new();
                // BOS injection mirrors llama.cpp `LLAMA_VOCAB_TYPE_SPM` at
                // src/llama-vocab.cpp:3303-3306. SPM models train with BOS at
                // position 0 — without it the model gets stuck on a single
                // high-bias token (the "给给给给…" TinyLlama symptom).
                let inject_bos = add_special || self.auto_add_bos;
                if inject_bos {
                    if let Some(bos) = self.bos_token_id { out.push(bos); }
                }
                // llama.cpp `LLAMA_VOCAB_TYPE_SPM` (lines 3314-3325): prepend a
                // phantom space because the previous fragment was "special"
                // (BOS we just injected, or start-of-input), then escape ASCII
                // spaces to U+2581 `▁`.
                let mut t = String::with_capacity(text.len() + 1);
                t.push(' ');
                t.push_str(text);
                let escaped = t.replace(' ', "\u{2581}");
                spm.tokenize_fragment(&escaped, &mut out);
                Ok(out)
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match &self.backend {
            Backend::Bpe(t) => t.decode(ids, true)
                .map_err(|e| InfernixError::TokenizerError(format!("Decode failed: {e}"))),
            Backend::Spm(spm) => {
                // SPM decode walks tokens, glues byte fallbacks back into
                // bytes, then un-escapes `▁` to ASCII space. Skip the leading
                // space we prepended on encode if present.
                let mut s = spm.decode(ids);
                if s.starts_with(' ') { s.remove(0); }
                Ok(s)
            }
        }
    }

    pub fn vocab_size(&self) -> usize {
        match &self.backend {
            Backend::Bpe(t) => t.get_vocab_size(true),
            Backend::Spm(spm) => spm.n_tokens(),
        }
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Bpe(t) => t.token_to_id(token),
            Backend::Spm(spm) => spm.token_to_id(token),
        }
    }
}

impl std::fmt::Debug for TokenizerWrapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match &self.backend { Backend::Bpe(_) => "BPE", Backend::Spm(_) => "SPM" };
        f.debug_struct("TokenizerWrapper")
            .field("backend", &kind)
            .field("vocab_size", &self.vocab_size())
            .field("bos_token_id", &self.bos_token_id)
            .field("eos_token_id", &self.eos_token_id)
            .finish()
    }
}

/// Pre-tokenizer split regex keyed by `tokenizer.ggml.pre`, copied verbatim from
/// llama.cpp `src/llama-vocab.cpp`. The GGUF stores only the *name* of the
/// variant; the regex itself is hardcoded per name. Backslashes are doubled for
/// Rust source — the string handed to the (onig) regex engine is the single-
/// backslash form (e.g. `\p{L}`, `\s+(?!\S)`).
fn pretokenizer_regex(pre: &str) -> &'static str {
    // GPT-2 family: simplest, no contraction case-folding, greedy digit runs.
    const GPT2: &str =
        "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
    // Qwen2 / DeepSeek-R1-Qwen: single-digit `\p{N}`, case-insensitive contractions.
    const QWEN2: &str =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    // Llama-3 / falcon3 / smollm: 1–3 digit groups (`\p{N}{1,3}`).
    const LLAMA3: &str =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    match pre {
        "qwen2" | "deepseek-r1-qwen" => QWEN2,
        "llama3" | "llama-bpe" | "falcon3" | "smollm" | "smaug-bpe" | "jina-v2-code" => LLAMA3,
        // "gpt-2", "phi-2", "olmo", "jais", "default", and anything unknown:
        // GPT-2's regex is the safe, widely-shared default for byte-level BPE.
        _ => GPT2,
    }
}

/// Normalizer keyed by `tokenizer.ggml.pre`. Qwen's reference `tokenizer.json`
/// applies NFC; Llama-3 / GPT-2 use no normalizer. The GGUF does not record the
/// normalizer, so it is inferred from the pre-tokenizer family.
fn normalizer_json(pre: &str) -> serde_json::Value {
    match pre {
        "qwen2" | "deepseek-r1-qwen" => serde_json::json!({ "type": "NFC" }),
        _ => serde_json::Value::Null,
    }
}

// ════════════════════════════════════════════════════════════════════════════
// SPM (SentencePiece BPE-mode) tokenizer — port of llama.cpp
// `llm_tokenizer_spm` + `llm_tokenizer_spm_session`
// (src/llama-vocab.cpp lines 110-238 at master).
//
// Algorithm verbatim:
//   1. Split text into UTF-8 codepoints (each a `Symbol`).
//   2. Seed a max-heap of every adjacent pair whose concatenation is in vocab
//      (score = token's SPM score).
//   3. Pop highest-score bigram; if both endpoints still match the original
//      byte-lengths, merge (right consumed, left grows, chain re-linked) and
//      enqueue any new bigrams the merged symbol can form.
//   4. Walk the chain; emit each segment via vocab lookup, recursive
//      resegmentation, or byte fallback `<0xHH>`.
//
// BOS/EOS injection and whitespace escape live in `TokenizerWrapper::encode`
// above (matching llama.cpp's orchestrator on lines 3294-3344).
// ════════════════════════════════════════════════════════════════════════════

/// `struct llm_symbol` — one surviving entry in the SPM merge chain.
#[derive(Clone, Copy, Debug)]
struct SpmSymbol {
    offset: usize,
    n:      usize,
    prev:   i32,
    next:   i32,
}

/// `struct llm_bigram_spm` — priority-queue payload. `size` is the byte-length
/// at push time so we can detect stale entries on pop (sizes shrink as merges
/// fire).
#[derive(Clone, Copy, Debug)]
struct SpmBigram {
    left:  i32,
    right: i32,
    score: f32,
    size:  usize,
}

// Max-heap ordering: higher score first; on tie, lower `left` wins (matches
// llama.cpp's `operator<` on `llm_bigram_spm`). BinaryHeap is a max-heap, so
// the `cmp` direction returned here is what gets popped FIRST.
impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool { self.score == other.score && self.left == other.left }
}
impl Eq for SpmBigram {}
impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let by_score = self.score.partial_cmp(&other.score).unwrap_or(std::cmp::Ordering::Equal);
        if by_score != std::cmp::Ordering::Equal { return by_score; }
        other.left.cmp(&self.left)
    }
}
impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}

/// SentencePiece BPE-mode tokenizer state. Built once per model load; the
/// `tokenize_fragment` call is stateless (works on local scratch).
#[derive(Debug)]
pub(crate) struct SpmTokenizer {
    tokens:     Vec<String>,
    scores:     Vec<f32>,
    text_to_id: HashMap<String, u32>,
    /// 256-entry byte-fallback lookup (token id of `<0xHH>` if present).
    byte_to_id: [Option<u32>; 256],
    unk_id:     Option<u32>,
}

impl SpmTokenizer {
    pub fn from_arrays(
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Option<Vec<i32>>,
        unk_id: Option<u32>,
    ) -> Self {
        assert_eq!(tokens.len(), scores.len(),
                   "SPM: tokens/scores length mismatch ({}, {})", tokens.len(), scores.len());

        let mut text_to_id = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            text_to_id.entry(tok.clone()).or_insert(id as u32);
        }

        // Byte fallback table: prefer `token_type==6` (explicit BYTE), then
        // back-fill via `<0xHH>` text lookup for vocabs that don't tag them.
        let mut byte_to_id: [Option<u32>; 256] = [None; 256];
        if let Some(tt) = &token_types {
            for (id, &ty) in tt.iter().enumerate() {
                if ty == 6 {
                    if let Some(b) = spm_parse_byte_token(&tokens[id]) {
                        byte_to_id[b as usize] = Some(id as u32);
                    }
                }
            }
        }
        for b in 0u8..=255 {
            if byte_to_id[b as usize].is_none() {
                let name = format!("<0x{:02X}>", b);
                if let Some(&id) = text_to_id.get(&name) {
                    byte_to_id[b as usize] = Some(id);
                }
            }
        }

        Self { tokens, scores, text_to_id, byte_to_id, unk_id }
    }

    pub fn n_tokens(&self) -> usize { self.tokens.len() }

    pub fn token_to_id(&self, text: &str) -> Option<u32> {
        self.text_to_id.get(text).copied()
    }

    pub fn id_to_token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    /// Tokenize a single text fragment — caller injected BOS and did
    /// whitespace escape (`▁`). Mirrors `llm_tokenizer_spm_session::tokenize`.
    pub fn tokenize_fragment(&self, text: &str, output: &mut Vec<u32>) {
        if text.is_empty() { return; }

        // [1] Split into UTF-8 codepoint symbols. Driven by leading-byte
        //     UTF-8 length — invalid bytes still advance one step.
        let bytes = text.as_bytes();
        let mut symbols: Vec<SpmSymbol> = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            let n = spm_utf8_len(bytes[i]).min(bytes.len() - i);
            let idx = symbols.len() as i32;
            symbols.push(SpmSymbol {
                offset: i,
                n,
                prev:   idx - 1,
                next:   if i + n >= bytes.len() { -1 } else { idx + 1 },
            });
            i += n;
        }

        // [2] Seed the priority queue with every adjacent bigram that's a
        //     known token. `rev_merge` lets us replay merges during
        //     resegmentation.
        let mut work: BinaryHeap<SpmBigram> = BinaryHeap::new();
        let mut rev_merge: HashMap<String, (i32, i32)> = HashMap::new();
        for j in 1..symbols.len() {
            self.try_add_bigram(text, &symbols, &mut work, &mut rev_merge,
                                (j - 1) as i32, j as i32);
        }

        // [3] Merge loop — drain heap, skip stale, fire valid merges.
        while let Some(b) = work.pop() {
            let li = b.left as usize;
            let ri = b.right as usize;
            if symbols[li].n == 0 || symbols[ri].n == 0
                || symbols[li].n + symbols[ri].n != b.size { continue; }
            symbols[li].n += symbols[ri].n;
            symbols[ri].n  = 0;
            let right_next = symbols[ri].next;
            symbols[li].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = b.left;
            }
            let new_prev = symbols[li].prev;
            let new_next = symbols[li].next;
            self.try_add_bigram(text, &symbols, &mut work, &mut rev_merge, new_prev, b.left);
            self.try_add_bigram(text, &symbols, &mut work, &mut rev_merge, b.left, new_next);
        }

        // [4] Walk surviving chain → emit tokens.
        let mut i: i32 = 0;
        while i != -1 {
            let sym = symbols[i as usize];
            self.resegment(text, &symbols, &rev_merge, sym, output);
            i = sym.next;
        }
    }

    /// Decode ids → text. Byte-fallback tokens (`<0xHH>`) reassemble to raw
    /// bytes; `▁` un-escapes to ASCII space.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let t = self.id_to_token(id);
            if t.is_empty() { continue; }
            if let Some(b) = spm_parse_byte_token(t) { buf.push(b); }
            else { buf.extend_from_slice(t.as_bytes()); }
        }
        // Replace `▁` (U+2581 = E2 96 81) with ` ` on the byte stream.
        let mut out = Vec::with_capacity(buf.len());
        let mut i = 0;
        while i < buf.len() {
            if i + 3 <= buf.len() && buf[i] == 0xE2 && buf[i + 1] == 0x96 && buf[i + 2] == 0x81 {
                out.push(b' ');
                i += 3;
            } else {
                out.push(buf[i]);
                i += 1;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// `resegment` — emit a chain segment. If text is in vocab → push id. If
    /// it was formed via a known merge → recurse into the pair. Otherwise →
    /// byte fallback (one `<0xHH>` per UTF-8 byte; falls back to UNK if no
    /// byte token exists).
    fn resegment(
        &self,
        text:    &str,
        symbols: &[SpmSymbol],
        rev:     &HashMap<String, (i32, i32)>,
        sym:     SpmSymbol,
        out:     &mut Vec<u32>,
    ) {
        let slice = &text.as_bytes()[sym.offset .. sym.offset + sym.n];
        // SAFETY: `text` is UTF-8; chain was built from UTF-8-length splits.
        let s = unsafe { std::str::from_utf8_unchecked(slice) };

        if let Some(&id) = self.text_to_id.get(s) { out.push(id); return; }
        if let Some(&(l, r)) = rev.get(s) {
            self.resegment(text, symbols, rev, symbols[l as usize], out);
            self.resegment(text, symbols, rev, symbols[r as usize], out);
            return;
        }
        for &b in slice {
            if let Some(id) = self.byte_to_id[b as usize] { out.push(id); }
            else if let Some(unk) = self.unk_id { out.push(unk); }
        }
    }

    fn try_add_bigram(
        &self,
        text:    &str,
        symbols: &[SpmSymbol],
        work:    &mut BinaryHeap<SpmBigram>,
        rev:     &mut HashMap<String, (i32, i32)>,
        left:    i32,
        right:   i32,
    ) {
        if left == -1 || right == -1 { return; }
        let l = &symbols[left as usize];
        let r = &symbols[right as usize];
        let off = l.offset;
        let n   = l.n + r.n;
        if off + n > text.len() { return; }
        let slice = &text.as_bytes()[off .. off + n];
        let s = match std::str::from_utf8(slice) { Ok(s) => s, Err(_) => return };
        if let Some(&id) = self.text_to_id.get(s) {
            if (id as usize) >= self.scores.len() { return; }
            work.push(SpmBigram {
                left, right,
                score: self.scores[id as usize],
                size:  n,
            });
            rev.insert(s.to_string(), (left, right));
        }
    }
}

#[inline]
fn spm_utf8_len(b: u8) -> usize {
    if b < 0x80 { 1 }
    else if (b & 0xE0) == 0xC0 { 2 }
    else if (b & 0xF0) == 0xE0 { 3 }
    else if (b & 0xF8) == 0xF0 { 4 }
    else { 1 }
}

/// Parse `<0xHH>` → byte value. None if not a byte token literal.
fn spm_parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let h = hex_digit(b[3])?;
        let l = hex_digit(b[4])?;
        Some((h << 4) | l)
    } else { None }
}

#[inline]
fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod spm_tests {
    use super::*;

    fn toy() -> SpmTokenizer {
        let mut tokens = vec!["<unk>".to_string(), "<s>".into(), "</s>".into()];
        let mut scores = vec![0.0, 0.0, 0.0];
        let mut types  = vec![2i32, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-1000.0);
            types.push(6);
        }
        // Vocab MUST contain every intermediate fragment — SPM only merges
        // pairs whose concatenation is already a token. Real llama-family
        // vocabs satisfy this densely; this toy lists the chain stepping
        // stones explicitly.
        tokens.push("\u{2581}the".into()); scores.push(10.0); types.push(1); // 259
        tokens.push("\u{2581}th".into());  scores.push(8.0);  types.push(1); // 260
        tokens.push("\u{2581}t".into());   scores.push(6.0);  types.push(1); // 261
        tokens.push("e".into());            scores.push(5.0);  types.push(1); // 262
        tokens.push("\u{2581}".into());     scores.push(3.0);  types.push(1); // 263
        tokens.push("T".into());            scores.push(4.0);  types.push(1); // 264
        SpmTokenizer::from_arrays(tokens, scores, Some(types), Some(0))
    }

    #[test]
    fn full_merge_wins() {
        let tk = toy();
        let mut out = Vec::new();
        tk.tokenize_fragment("\u{2581}the", &mut out);
        assert_eq!(out, vec![259]);
    }

    #[test]
    fn partial_merge_then_byte_fallback() {
        let tk = toy();
        let mut out = Vec::new();
        // "▁them" → "▁the" wins (score 10), then "m" → byte fallback (3+0x6D).
        tk.tokenize_fragment("\u{2581}them", &mut out);
        assert_eq!(out, vec![259, 3 + 0x6D]);
    }

    #[test]
    fn pure_byte_fallback() {
        let tk = toy();
        let mut out = Vec::new();
        tk.tokenize_fragment("Z", &mut out);
        assert_eq!(out, vec![3 + b'Z' as u32]);
    }

    #[test]
    fn decode_unescapes_metaspace() {
        let tk = toy();
        // ids: ["▁the", "m"-byte, "T"] → " them" + "T" → " themT"
        let s = tk.decode(&[259, 3 + 0x6D, 264]);
        assert_eq!(s, " themT");
    }
}
