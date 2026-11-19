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
    /// Lazily-built `token_id -> emitted text` map for constrained decoding.
    /// See [`TokenizerWrapper::vocab_map`]. Only populated if some request
    /// actually asks for a grammar, so non-grammar users never pay for it.
    vocab_text: std::sync::OnceLock<HashMap<u32, String>>,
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
        Ok(Self { backend: Backend::Bpe(tokenizer), bos_token_id, eos_token_id, auto_add_bos: false, vocab_text: Default::default() })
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

            let mut spm = SpmTokenizer::from_arrays(tokens.clone(), scores, token_types, unk_id);
            spm.add_space_prefix = gguf.get_usize("tokenizer.ggml.add_space_prefix")
                .map(|v| v != 0).unwrap_or(true);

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

            return Ok(Self { backend: Backend::Spm(spm), bos_token_id, eos_token_id, auto_add_bos, vocab_text: Default::default() });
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

        let (regexes, known) = pretokenizer_regexes(pre);
        if !known {
            eprintln!("[tokenizer] unknown pre-tokenizer '{pre}' — using llama.cpp's default \
                       split; token ids may differ from the model's training tokenizer");
        }
        let mut pretokenizers: Vec<serde_json::Value> = regexes.iter().map(|r| serde_json::json!({
            "type": "Split", "pattern": { "Regex": r }, "behavior": "Isolated", "invert": false })).collect();
        let byte_level = serde_json::json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        });
        pretokenizers.push(byte_level);

        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": normalizer_json(pre),
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": pretokenizers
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

        Ok(Self { backend: Backend::Bpe(tokenizer), bos_token_id, eos_token_id, auto_add_bos, vocab_text: Default::default() })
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
                // Special-token text becomes the token; each plain-text
                // fragment that starts the input or follows a special token
                // gets the phantom leading space when the vocab asks for it
                // (add_space_prefix), then ASCII spaces escape to U+2581 `▁`.
                let mut prev_special = true;
                for frag in spm.split_specials(text) {
                    match frag {
                        SpmFragment::Special(id) => { out.push(id); prev_special = true; }
                        SpmFragment::Text(s) => {
                            let mut t = String::with_capacity(s.len() + 1);
                            if spm.add_space_prefix && prev_special { t.push(' '); }
                            t.push_str(s);
                            let escaped = t.replace(' ', "\u{2581}");
                            spm.tokenize_fragment(&escaped, &mut out);
                            prev_special = false;
                        }
                    }
                }
                // A chat template that writes its own `<bos>` plus the
                // tokenizer's auto-BOS would put two BOS tokens up front.
                if inject_bos && out.len() >= 2 && Some(out[1]) == self.bos_token_id
                    && Some(out[0]) == self.bos_token_id {
                    out.remove(1);
                }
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

    /// Incremental detokenizer for streaming output. See [`StreamDecoder`].
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder { tk: self, pending: Vec::new(), prev: Vec::new(), warned: false }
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

    /// Full stop-token set: the GGUF-declared EOS plus any chat-template
    /// turn-end markers this tokenizer's vocab contains. Each `token_to_id`
    /// lookup returns `None` on miss so we never falsely stop on a token the
    /// loaded model doesn't emit. Used by the serve (`turbo::generate`) path
    /// via `generate_with_eos`. Callers should also honour `INFERNIX_IGNORE_EOS`
    /// upstream if they want to disable stopping entirely.
    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        if let Some(e) = self.eos_token_id { ids.push(e); }
        for tok in &[
            "<|im_end|>",          // ChatML (Qwen2/2.5/3, Qwen3.5/Ornith, Phi-4, OLMoE, many)
            "<|endoftext|>",       // GPT-2 BPE family (OLMo, OLMoE)
            "<|eot_id|>",          // Llama 3.x instruct
            "<|end|>",             // Phi-3
            "<end_of_turn>",       // Gemma 2/3
            "<|EOT|>",             // DeepSeek-coder
        ] {
            if let Some(id) = self.token_to_id(tok) {
                if !ids.contains(&id) { ids.push(id); }
            }
        }
        ids
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Bpe(t) => t.token_to_id(token),
            Backend::Spm(spm) => spm.token_to_id(token),
        }
    }

    /// The exact text a single token contributes to the output string.
    ///
    /// This is deliberately NOT the raw vocab surface form. Byte-level BPE
    /// stores ` world` as `Ġworld` and non-ASCII bytes as characters in the
    /// `Ā`-`ſ` range; matching those against a grammar would compare the
    /// model's internal alphabet to the user's, which is wrong. Running the
    /// tokenizer's own decoder gives the real text.
    ///
    /// Special/control tokens (BOS, EOS, `<|im_end|>`, ...) decode to the
    /// empty string. That is the correct answer, not a failure: they emit no
    /// text and therefore cannot violate a grammar.
    fn decode_token_text(&self, id: u32) -> String {
        match &self.backend {
            Backend::Bpe(t) => t.decode(&[id], true).unwrap_or_default(),
            // NB: deliberately not `self.decode`, which strips a leading space
            // to undo the phantom space `encode` prepends. That fixup is right
            // for a whole sequence and wrong for a single token — it would
            // report `▁the` as `the` and let the grammar accept a token that
            // actually emits a space.
            Backend::Spm(spm) => spm.decode(&[id]),
        }
    }

    /// Full `token_id -> emitted text` map, for constrained decoding.
    ///
    /// The grammar engine needs to know what text each token id emits so it
    /// can decide which ids are legal from the current grammar state.
    ///
    /// Built lazily and cached for the lifetime of the tokenizer: it is one
    /// decode call per vocabulary entry (~150k on Qwen-class models), far too
    /// expensive to redo per request, let alone per token.
    pub fn vocab_map(&self) -> &std::collections::HashMap<u32, String> {
        self.vocab_text.get_or_init(|| {
            let n = match &self.backend {
                Backend::Bpe(t) => t.get_vocab_size(true) as u32,
                Backend::Spm(spm) => spm.n_tokens() as u32,
            };
            (0..n).map(|id| (id, self.decode_token_text(id))).collect()
        })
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

// Pre-tokenizer regexes per llama.cpp `llm_tokenizer_bpe` (src/llama-vocab.cpp),
// in the adapted forms llama.cpp itself runs. Families with several regexes apply
// them in order, each splitting the pieces the previous one produced.
const RE_GPT2: &str = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)";
const RE_QWEN2: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const RE_QWEN35: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const RE_LLAMA3: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const RE_JAIS2: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s{512}(?!\\S)|\\s{256}(?!\\S)|\\s{128}(?!\\S)|\\s{64}(?!\\S)|\\s{32}(?!\\S)|\\s{16}(?!\\S)|\\s{8}(?!\\S)|\\s{4}(?!\\S)|\\s{1,2}(?!\\S)|\\s{1}";
const RE_DS3_MAIN: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
const RE_GPT4O: &str = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const RE_TEKKEN: &str = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const RE_BLOOM: &str = " ?[^(\\s|.,!?…。，、।۔،)]+";

/// Pre-tokenizer split regexes keyed by `tokenizer.ggml.pre`, with the GGUF
/// name -> family mapping of llama.cpp `llama_vocab::impl::load`. The GGUF
/// stores only the name; the regexes are fixed per family.
///
/// A wrong family is silent and damaging: Ornith/Qwen3.5 GGUFs say `qwen35`,
/// which used to fall through to GPT-2 — `list_dir` split as `list`,`_`,`dir`
/// and digits grouped — so every prompt reached the model in a tokenization it
/// was never trained on (it then wrote tool names like `list_Dir`). The second
/// value is false for an unknown name (the caller warns).
fn pretokenizer_regexes(pre: &str) -> (Vec<&'static str>, bool) {
    let v = match pre {
        "qwen35" => vec![RE_QWEN35],
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "stablelm2" | "megrez" | "hunyuan"
        | "solar-open" | "grok-2" => vec![RE_QWEN2],
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0"
        | "lfm2" | "jina-v5-nano" | "dbrx" | "smaug-bpe" | "chatglm-bpe" | "glm4" | "glm5" => vec![RE_LLAMA3],
        "jais-2" => vec![RE_JAIS2],
        "deepseek-v3" | "hunyuan-dense" | "hy_v4" | "joyai-llm" =>
            vec!["\\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+", RE_DS3_MAIN],
        "deepseek-coder" => vec!["[\r\n]", "\\s?\\p{L}+", "\\s?\\p{P}+", "[一-龥ࠀ-一가-퟿]+", "\\p{N}"],
        "falcon" => vec!["[\\p{P}\\$\\+<=>\\^~\\|`]+", RE_GPT2, "[0-9][0-9][0-9]"],
        "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone" | "minerva-7b"
        | "mellum2" => vec!["\\p{N}", RE_GPT2],
        "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de"
        | "a.x-4.0" | "mellum" | "modern-bert" | "jina-v1-en" | "jina-v2-code" | "roberta-bpe"
        | "mpt" | "olmo" | "jais" | "trillion" | "granite-docling" | "exaone4" => vec![RE_GPT2],
        "poro-chat" | "bloom" | "gpt3-finnish" => vec![RE_BLOOM],
        "viking" => vec![RE_BLOOM, "\\p{N}"],
        "tekken" => vec![RE_TEKKEN],
        "gpt-4o" | "llama4" | "kanana2" | "talkie" | "minimax-m2" => vec![RE_GPT4O],
        "bailingmoe" | "bailingmoe2" | "llada-moe" =>
            vec!["'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"],
        "seed-coder" =>
            vec!["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"],
        "ufakzeka" => vec!["[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"],
        "laguna" => vec!["[^\\n]+|[\\n]+", RE_QWEN2],
        "minicpm5" => vec!["\\p{N}{1,3}",
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"],
        "exaone-moe" => vec!["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"],
        "k2-horizon" => vec!["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\x{200C}|\\x{200D})+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"],
        "superbpe" => vec!["\\p{N}+", "(?=(\\d{3})+(?!\\d))"],
        "default" => vec!["[\\p{P}\\$\\+<=>\\^~\\|]+", RE_GPT2, "\\p{N}+", "[0-9][0-9][0-9]"],
        _ => return (vec!["[\\p{P}\\$\\+<=>\\^~\\|]+", RE_GPT2, "\\p{N}+", "[0-9][0-9][0-9]"], false),
    };
    (v, true)
}

/// Normalizer keyed by `tokenizer.ggml.pre`. Qwen's reference `tokenizer.json`
/// applies NFC; Llama-3 / GPT-2 use no normalizer. The GGUF does not record the
/// normalizer, so it is inferred from the pre-tokenizer family.
fn normalizer_json(pre: &str) -> serde_json::Value {
    match pre {
        "qwen2" | "deepseek-r1-qwen" | "qwen35" => serde_json::json!({ "type": "NFC" }),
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
    /// Control / user-defined / unknown tokens, by first byte, longest text
    /// first. Their text in the input is emitted as the token itself — chat
    /// templates write `<start_of_turn>`, `[INST]`, `<bos>` as text, and
    /// running those through BPE merges produces `<`, `start`, `_of`, … which
    /// the model was never trained on.
    specials: HashMap<u8, Vec<(String, u32)>>,
    /// `tokenizer.ggml.add_space_prefix` (default true; Gemma ships false):
    /// whether a text fragment that starts the input or follows a special
    /// token gets the phantom leading space.
    pub(crate) add_space_prefix: bool,
}

/// One piece of the input after special-token partitioning.
enum SpmFragment<'a> { Special(u32), Text(&'a str) }

impl SpmTokenizer {
    pub fn from_arrays(
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Option<Vec<i32>>,
        unk_id: Option<u32>,
    ) -> Self {
        // NEW-061 fix: a crafted GGUF with mismatched tokens/scores arrays used
        // to abort the process via assert_eq!. Truncate to the shorter array
        // instead — extra entries in either are meaningless anyway.
        let n = tokens.len().min(scores.len());
        let mut tokens = tokens;
        let mut scores = scores;
        tokens.truncate(n);
        scores.truncate(n);

        let mut text_to_id = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            text_to_id.entry(tok.clone()).or_insert(id as u32);
        }

        // Byte fallback table: prefer `token_type==6` (explicit BYTE), then
        // back-fill via `<0xHH>` text lookup for vocabs that don't tag them.
        let mut byte_to_id: [Option<u32>; 256] = [None; 256];
        if let Some(tt) = &token_types {
            for (id, &ty) in tt.iter().enumerate() {
                // NEW-061 fix: token_types can be longer/shorter than tokens in a
                // crafted file; index safely instead of panicking.
                let Some(tok) = tokens.get(id) else { continue };
                if ty == 6 {
                    if let Some(b) = spm_parse_byte_token(&tok) {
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

        let mut specials: HashMap<u8, Vec<(String, u32)>> = HashMap::new();
        if let Some(tt) = &token_types {
            for (id, &ty) in tt.iter().enumerate() {
                let Some(tok) = tokens.get(id) else { continue };
                if matches!(ty, 2 | 3 | 4) && !tok.is_empty() {
                    specials.entry(tok.as_bytes()[0]).or_default().push((tok.clone(), id as u32));
                }
            }
        }
        for v in specials.values_mut() { v.sort_by(|a, b| b.0.len().cmp(&a.0.len())); }

        Self { tokens, scores, text_to_id, byte_to_id, unk_id, specials, add_space_prefix: true }
    }

    /// Split `text` into special-token matches (longest wins) and plain text.
    fn split_specials<'a>(&self, text: &'a str) -> Vec<SpmFragment<'a>> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0usize, 0usize);
        while i < bytes.len() {
            let hit = self.specials.get(&bytes[i]).and_then(|cands| {
                cands.iter().find(|(t, _)| text[i..].starts_with(t.as_str()))
            });
            if let Some((t, id)) = hit {
                if start < i { out.push(SpmFragment::Text(&text[start..i])); }
                out.push(SpmFragment::Special(*id));
                i += t.len();
                start = i;
            } else {
                i += 1;
                while i < bytes.len() && !text.is_char_boundary(i) { i += 1; }
            }
        }
        if start < bytes.len() { out.push(SpmFragment::Text(&text[start..])); }
        out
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

    /// Special-token text is emitted as the token (not merged as text), the
    /// space prefix follows add_space_prefix, and a template BOS is not doubled.
    #[test]
    fn specials_are_partitioned_out() {
        let mut spm = toy();
        // Make `T` (264) act as a control token for the test.
        let mut tokens: Vec<String> = (0..spm.n_tokens()).map(|i| spm.id_to_token(i as u32).to_string()).collect();
        tokens.push("<turn>".into());                                   // 265
        let mut types = vec![2i32, 3, 3];
        types.extend(std::iter::repeat(6).take(256));
        types.extend([1, 1, 1, 1, 1, 1, 4]);
        let scores = vec![0.0f32; tokens.len()];
        spm = SpmTokenizer::from_arrays(tokens, scores, Some(types), Some(0));
        let tk = TokenizerWrapper {
            backend: Backend::Spm(spm),
            bos_token_id: Some(1), eos_token_id: Some(2), auto_add_bos: true,
            vocab_text: Default::default(),
        };
        // "<s>" in the text + auto BOS -> one BOS; "<turn>" -> 265; text after
        // a special gets the phantom space ("▁the" = 259).
        assert_eq!(tk.encode("<s><turn>the", false).unwrap(), vec![1, 265, 259]);
        if let Backend::Spm(s) = &tk.backend { assert!(s.add_space_prefix); }
    }

    /// Streaming must reproduce a whole-sequence decode: the leading-space
    /// trim applies to the first token of the stream only. Per-token decoding
    /// trimmed every word token's `▁` ("▁the ▁the" streamed as "thethe").
    #[test]
    fn stream_decode_keeps_word_spaces() {
        let tk = TokenizerWrapper {
            backend: Backend::Spm(toy()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            auto_add_bos: false,
            vocab_text: Default::default(),
        };
        let ids = [259u32, 259, 263, 264, 259];
        let whole = tk.decode(&ids).unwrap();
        let mut sd = tk.stream_decoder();
        let mut streamed: String = ids.iter().map(|&id| sd.push(id)).collect();
        streamed.push_str(&sd.flush());
        assert_eq!(whole, "the the T the");
        assert_eq!(streamed, whole);
    }
}

/// Byte-level BPE pre-tokenizer split behaviour.
///
/// These lock down the `Split{ pattern: Regex }` stage built in `from_gguf`.
/// That stage runs on whichever regex engine the `tokenizers` crate was
/// compiled against, and we deliberately build it against `fancy-regex`
/// (pure Rust) rather than the default `onig` (Oniguruma, C). All three
/// patterns in `pretokenizer_regexes` use the negative lookahead `\s+(?!\S)`,
/// which the plain `regex` crate cannot express at all — so the engine choice
/// is load-bearing, not cosmetic, and a silent behaviour change here would
/// corrupt every token ID downstream while still "working".
///
/// The cases below are the ones where engines actually diverge: lookahead at
/// end-of-input, trailing runs of spaces, case-insensitive contraction groups,
/// CRLF handling, and the single-digit vs grouped-digit distinction that
/// separates the Qwen2 and Llama-3 patterns.
#[cfg(test)]
mod pretokenizer_tests {
    use super::pretokenizer_regexes;
    use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
    use tokenizers::{PreTokenizedString, PreTokenizer, SplitDelimiterBehavior};

    /// Apply one family's regex the same way `from_gguf` wires it up
    /// (`behavior: Isolated`, `invert: false`) and return the pieces.
    ///
    /// `SplitPattern::Regex` is mandatory here: `impl From<&str> for
    /// SplitPattern` yields `SplitPattern::String`, a LITERAL match, which
    /// would quietly turn every assertion below into a no-op test of the
    /// wrong code path.
    fn split_with(pre: &str, text: &str) -> Vec<String> {
        let mut s = PreTokenizedString::from(text);
        for re in pretokenizer_regexes(pre).0 {
            let split = Split::new(SplitPattern::Regex(re.to_string()), SplitDelimiterBehavior::Isolated, false)
                .expect("pretokenizer regex must compile on the active engine");
            split.pre_tokenize(&mut s).expect("pre_tokenize");
        }
        s.get_splits(
            tokenizers::OffsetReferential::Original,
            tokenizers::OffsetType::Byte,
        )
        .into_iter()
        .map(|(piece, _, _)| piece.to_string())
        .collect()
    }

    #[test]
    fn qwen2_splits_single_digits() {
        // `\p{N}` (not `\p{N}{1,3}`) is what distinguishes QWEN2 from LLAMA3:
        // every digit must land in its own piece.
        assert_eq!(split_with("qwen2", "1234"), ["1", "2", "3", "4"]);
    }

    #[test]
    fn llama3_groups_digits_in_threes() {
        // `\p{N}{1,3}` is greedy and leftmost, so 1234 is 123 + 4, NOT 1 + 234.
        assert_eq!(split_with("llama3", "1234"), ["123", "4"]);
    }

    #[test]
    fn gpt2_runs_digits_together() {
        // GPT-2 uses ` ?\p{N}+` — an unbounded greedy run.
        assert_eq!(split_with("gpt-2", "1234"), ["1234"]);
    }

    #[test]
    fn trailing_whitespace_lookahead() {
        // `\s+(?!\S)` is the negative-lookahead branch. With three trailing
        // spaces and nothing after them, the whole run is one piece; the
        // preceding word must not absorb any of it.
        assert_eq!(split_with("qwen2", "hi   "), ["hi", "   "]);
    }

    #[test]
    fn interior_space_attaches_to_following_word() {
        // Here `(?!\S)` FAILS (a non-space follows), so the alternation falls
        // through to `[^\r\n\p{L}\p{N}]?\p{L}+`, which pulls the single leading
        // space into the next word. This is the case that most often differs
        // between a correct and an incorrect engine port.
        assert_eq!(split_with("qwen2", "hi there"), ["hi", " there"]);
    }

    #[test]
    fn contractions_are_case_insensitive_for_qwen2() {
        // `(?i:'s|...)` — uppercase must split identically to lowercase.
        assert_eq!(split_with("qwen2", "it's"), ["it", "'s"]);
        assert_eq!(split_with("qwen2", "IT'S"), ["IT", "'S"]);
    }

    #[test]
    fn gpt2_contractions_are_case_sensitive() {
        // GPT2 has no `(?i:)` wrapper, so "'S" must NOT match the contraction
        // branch. It falls to ` ?[^\s\p{L}\p{N}]+` for the apostrophe, leaving
        // "S" as its own letter run.
        assert_eq!(split_with("gpt-2", "IT'S"), ["IT", "'", "S"]);
    }

    #[test]
    fn crlf_newlines_group() {
        // `\s*[\r\n]+` must swallow the CR and the LF together rather than
        // emitting them separately.
        assert_eq!(split_with("qwen2", "a\r\nb"), ["a", "\r\n", "b"]);
    }

    #[test]
    fn qwen35_keeps_underscore_words_and_single_digits() {
        // Ornith / Qwen3.5 GGUFs declare `qwen35`; GPT-2's split turned
        // `list_dir` into `list`,`_`,`dir`.
        assert_eq!(split_with("qwen35", "list_dir 42"), ["list", "_dir", " ", "4", "2"]);
    }

    #[test]
    fn every_family_compiles() {
        for pre in ["qwen35", "qwen2", "llama3", "jais-2", "deepseek-v3", "deepseek-coder", "falcon",
                    "starcoder", "gpt-2", "bloom", "viking", "tekken", "gpt-4o", "bailingmoe",
                    "seed-coder", "ufakzeka", "laguna", "minicpm5", "exaone-moe", "k2-horizon",
                    "superbpe", "default", "unknown-arch"] {
            let _ = split_with(pre, "Hello, World! it's 12345 list_dir\r\n  x");
        }
    }
}

/// Incremental detokenizer: turns a stream of token ids into text without
/// splitting multi-byte characters.
///
/// Decoding one id at a time — `decode(&[id])` per token — is wrong for any
/// character whose UTF-8 encoding spans several tokens. Byte-level BPE splits a
/// 4-byte emoji into two or more tokens, and decoding each alone hands the
/// decoder an incomplete byte sequence, which it replaces with U+FFFD. The loss
/// is permanent: substitution happens inside the tokenizer, so the original
/// bytes never reach the caller and no amount of care downstream can recover
/// them. Observed as `☀️` arriving at the client as `��️` while neighbouring
/// ASCII and 3-byte CJK — which happened to be whole tokens — came through
/// intact, which is what makes the bug easy to miss.
///
/// The fix is to hold ids back until they decode cleanly. The hold-back is
/// bounded two ways so a genuinely undecodable token can never stall the
/// stream: a scalar value needs at most 4 bytes, and byte-fallback tokens carry
/// one byte each, so 8 pending ids is already far past any legitimate sequence;
/// and `flush` empties whatever remains at end of turn.
///
/// Each chunk is also decoded *in context*: the last few already-emitted ids
/// are decoded with it and only the new suffix is returned. Decoders that trim
/// a leading space at the start of a sequence (SPM's phantom space, HF
/// Metaspace) would otherwise trim it from every token — on a Llama-2/Mistral
/// vocab, where nearly every word token starts with `▁`, that printed
/// "Thecapitalof…". With context, only the first token of the stream is
/// trimmed, exactly as a whole-sequence `decode` would do.
pub struct StreamDecoder<'a> {
    tk: &'a TokenizerWrapper,
    pending: Vec<u32>,
    /// Tail of already-emitted ids, used as decode context.
    prev: Vec<u32>,
    /// One-shot latch so a failing decoder reports its first error, not one
    /// line per token.
    warned: bool,
}

impl<'a> StreamDecoder<'a> {
    /// Longest pending run tolerated before emitting whatever we have. A UTF-8
    /// scalar is at most 4 bytes; 8 leaves generous headroom for a tokenizer
    /// that emits one byte per token while still bounding the stall.
    const MAX_PENDING: usize = 8;
    /// Emitted ids kept as context. Enough for any leading-space or byte
    /// decision a decoder makes from its left neighbour.
    const CONTEXT: usize = 4;

    /// Decode `pending` against `prev` and return only the new text.
    fn decode_new(&self) -> Result<String> {
        if self.prev.is_empty() {
            return self.tk.decode(&self.pending);
        }
        let mut all = self.prev.clone();
        all.extend_from_slice(&self.pending);
        let full = self.tk.decode(&all)?;
        let base = self.tk.decode(&self.prev)?;
        Ok(match full.strip_prefix(base.as_str()) {
            Some(rest) => rest.to_string(),
            // A decoder that rewrites its left context (rare) — fall back to
            // the context-free decode rather than emit a garbled diff.
            None => self.tk.decode(&self.pending)?,
        })
    }

    /// Move `pending` into the context window after it has been emitted.
    fn commit(&mut self) {
        self.prev.append(&mut self.pending);
        let n = self.prev.len();
        if n > Self::CONTEXT { self.prev.drain(..n - Self::CONTEXT); }
    }

    /// Feed one token id. Returns the text that is now safe to emit, which is
    /// empty while a multi-byte character is still being assembled.
    pub fn push(&mut self, id: u32) -> String {
        self.pending.push(id);
        match self.decode_new() {
            // U+FFFD means the run is still incomplete — keep buffering. A
            // model that genuinely emits U+FFFD is indistinguishable here, but
            // MAX_PENDING bounds the cost of guessing wrong.
            Ok(s) if !s.contains('\u{FFFD}') => { self.commit(); s }
            Ok(s) if self.pending.len() >= Self::MAX_PENDING => { self.commit(); s }
            Ok(_) => String::new(),
            Err(e) if self.pending.len() >= Self::MAX_PENDING => {
                // A decoder that fails is not the same as a character that is
                // still being assembled: dropping the run silently turned every
                // token of a broken tokenizer into empty text, so the whole
                // reply came back as `""` with a healthy token count. Say it.
                if !self.warned {
                    self.warned = true;
                    eprintln!("[tokenizer] decode failed for {:?}: {e} — emitting empty text",
                              self.pending);
                }
                self.pending.clear();
                String::new()
            }
            Err(e) => {
                if !self.warned {
                    self.warned = true;
                    eprintln!("[tokenizer] decode failed for {id}: {e}");
                }
                String::new()
            }
        }
    }

    /// Emit anything still buffered. Call once at end of turn so a truncated
    /// final character is surfaced rather than silently dropped.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() { return String::new(); }
        let s = self.decode_new().unwrap_or_default();
        self.commit();
        s
    }
}
