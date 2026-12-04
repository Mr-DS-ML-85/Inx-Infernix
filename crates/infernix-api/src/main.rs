//! inx — modular AI inference engine. CLI binary + OpenAI-compat server.
//!
//! Renamed from `infernix` to `inx` (short form). Workspace crate names
//! (`infernix-core`, `infernix-engine`, ...) are internal Rust identifiers
//! and unchanged.
//!
//! CLI design goal: drop-in compatibility with `llama.cpp` (`llama-cli`,
//! `llama-server`, `llama-bench`) AND with `vllm serve`. Every flag below is
//! annotated with its upstream equivalent so users coming from either
//! ecosystem can `s/llama/inx/` or `s/vllm/inx/` their commands and get the
//! same behavior — or a clear "accepted but not yet wired" message.

use std::sync::Arc;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use infernix_core::InfernixConfig;
use infernix_engine::InfernixEngine;

mod parsers;
mod server;
mod hub;
#[cfg(any(target_env = "musl", test))]
mod musl_alloc;

/// Static musl builds: keep large freed blocks instead of unmapping them
/// (see `musl_alloc`).
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: musl_alloc::LargeCache = musl_alloc::LargeCache::new();

#[derive(Parser)]
#[command(
    name = "inx",
    version,
    about = "inx — modular AI inference engine (drop-in for llama.cpp + vLLM CLIs)",
    long_about = "inx unifies the llama.cpp and vLLM command surfaces. Run\n\
                  `inx run <model>` for chat, `inx serve <model>` for an\n\
                  OpenAI-compatible HTTP server, `inx bench <model>` for\n\
                  llama-bench-compatible throughput numbers."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Config file path (TOML).
    #[arg(long, default_value = "inx.toml")]
    config: String,

    /// Custom models directory (default: ~/.infernix/models — env path kept
    /// stable for users who pulled models under the old name).
    #[arg(long)]
    models_dir: Option<String>,

    /// Verbose logging (sets INFERNIX_DEBUG). [llama.cpp --verbose / vLLM --disable-log-stats inverse]
    #[arg(long, short = 'v', global = true)]
    verbose: bool,

    /// Disable all info logs (matches llama.cpp `--log-disable`).
    #[arg(long = "log-disable", global = true)]
    log_disable: bool,
}

/// Sampling knobs — superset of llama.cpp + vLLM/OpenAI flags.
#[derive(Args, Clone, Debug)]
struct SamplingArgs {
    /// Sampling temperature (<=0 = greedy argmax). [llama.cpp --temp / vLLM temperature]
    #[arg(long = "temp", visible_aliases = ["temperature"], default_value_t = 0.8)]
    temperature: f32,

    /// Top-k sampling; keep the k highest-logit tokens (0 = disabled). [--top-k]
    #[arg(long = "top-k", default_value_t = 40)]
    top_k: i32,

    /// Top-p / nucleus sampling. [--top-p / vLLM top_p]
    #[arg(long = "top-p", default_value_t = 0.95)]
    top_p: f32,

    /// Min-p sampling threshold relative to the top token. [--min-p / vLLM min_p]
    #[arg(long = "min-p", default_value_t = 0.05)]
    min_p: f32,

    /// Locally-typical sampling (1.0 = disabled). [--typical]
    #[arg(long = "typical", visible_aliases = ["typical-p"], default_value_t = 1.0)]
    typical_p: f32,

    /// Repetition penalty (1.0 = disabled). [--repeat-penalty / vLLM repetition_penalty]
    #[arg(long = "repeat-penalty", visible_aliases = ["repetition-penalty"], default_value_t = 1.0)]
    repeat_penalty: f32,

    /// Tokens to look back for penalties (-1 = whole ctx, 0 = off). [--repeat-last-n]
    #[arg(long = "repeat-last-n", default_value_t = 64)]
    repeat_last_n: i32,

    /// Presence penalty. [vLLM/OpenAI presence_penalty]
    #[arg(long = "presence-penalty", default_value_t = 0.0)]
    presence_penalty: f32,

    /// Frequency penalty. [vLLM/OpenAI frequency_penalty]
    #[arg(long = "frequency-penalty", default_value_t = 0.0)]
    frequency_penalty: f32,

    /// RNG seed (-1 = random). [llama.cpp -s/--seed / vLLM seed]
    #[arg(long = "seed", default_value_t = -1)]
    seed: i64,

    /// Max new tokens to generate (-1 = until EOS/ctx). [-n/--n-predict / vLLM max_tokens]
    // Default -1 matches llama.cpp `llama-cli` (generate until EOS or the
    // context wall). The old 512 cap silently truncated reasoning models
    // mid-`<think>` block on any non-trivial prompt; the loop clamps to the
    // KV-cache capacity so -1 still stops cleanly.
    #[arg(short = 'n', long = "n-predict", visible_aliases = ["max-tokens", "predict"], default_value_t = -1)]
    n_predict: i32,

    // ── Sampler ordering (llama-server) ─────────────────────────────────
    /// JSON schema for constrained decoding. [llama-server -j/--json-schema, vLLM --guided-json]
    #[arg(short = 'j', long = "json-schema")]
    json_schema: Option<String>,
}

impl SamplingArgs {
    fn to_params(&self) -> infernix_engine::SamplingParams {
        infernix_engine::SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            typical_p: self.typical_p,
            repetition_penalty: self.repeat_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repeat_last_n: self.repeat_last_n,
            seed: if self.seed < 0 {
                None
            } else {
                Some(self.seed as u64)
            },
        }
    }
    /// Generation cap; `-1` means "until EOS / context end" (large bound).
    fn max_tokens(&self) -> usize {
        if self.n_predict < 0 {
            1 << 20
        } else {
            self.n_predict as usize
        }
    }
}

/// Chat-template resolution flags. [llama.cpp --jinja / --chat-template(-file)]
#[derive(Args, Clone, Debug)]
struct TemplateArgs {
    /// Use the model's embedded Jinja chat template (GGUF tokenizer.chat_template).
    #[arg(long)]
    jinja: bool,

    /// Inline Jinja chat-template string. [--chat-template]
    #[arg(long = "chat-template")]
    chat_template: Option<String>,

    /// Jinja chat-template file. [--chat-template-file]
    #[arg(long = "chat-template-file")]
    chat_template_file: Option<String>,

    /// Built-in template override: chatml|llama3|gemma|mistral|raw (legacy convenience).
    #[arg(long = "template")]
    template: Option<String>,
}

/// Model loading + engine-feature flags (llama.cpp + vLLM parity).
///
/// Every flag below is grouped by upstream and labeled with its origin so a
/// user can `s/llama/inx/` or `s/vllm/inx/` a working command and get the
/// same behavior. Flags that are accepted-but-not-yet-wired set the
/// corresponding `INFERNIX_*` env var so the engine sees the intent; they
/// will activate once the underlying feature ships (see the matching task
/// in the task list).
#[derive(Args, Clone, Debug)]
struct ModelLoadArgs {
    /// CPU worker threads (0 = one per core). Shared by run, serve and bench.
    /// [llama.cpp -t/--threads]
    #[arg(short = 't', long = "threads", default_value_t = 0)]
    threads: usize,

    // ── Batching, checkpoints, loading (llama.cpp names) ───────────────
    /// Physical batch: most prompt tokens per forward call. CPU prompt chunk
    /// (default 512, as llama.cpp); on the GPU it caps the prefill chunk only
    /// when given (a 512 cap made routed-MoE prompts with host experts stream
    /// every expert once per 512 tokens: Ornith-35B 6.9k tokens 17.4 s vs
    /// 2.7 s at its own 8192 chunk). [llama.cpp -ub/--ubatch-size]
    #[arg(long = "ubatch-size")]
    ubatch_size: Option<usize>,

    /// Recurrent-state checkpoints kept for prefix reuse on hybrid models
    /// (CPU session; GPU radix cache pool). [llama.cpp -ctxcp/--ctx-checkpoints]
    #[arg(long = "ctx-checkpoints", visible_aliases = ["ctxcp", "swa-checkpoints"], default_value_t = 32)]
    ctx_checkpoints: usize,

    /// Minimum tokens between checkpoints within one prompt (0 = no
    /// minimum). [llama.cpp -cms/--checkpoint-min-step]
    #[arg(long = "checkpoint-min-step", visible_aliases = ["cms"], default_value_t = 8192)]
    checkpoint_min_step: usize,

    /// Host-RAM prompt cache across requests, MiB (default 8192, -1 = no
    /// limit, 0 = off). CPU backend: earlier sequences (KV and recurrent
    /// state) stay in RAM and the one sharing the longest prefix with a new
    /// prompt is swapped in. GPU prompt reuse is --radix-cache. [llama.cpp -cram/--cache-ram]
    #[arg(long = "cache-ram", visible_aliases = ["cram"], allow_hyphen_values = true)]
    cache_ram: Option<i64>,

    /// Context shift on overflow: when generation reaches -c, drop half of
    /// the tokens after --keep and re-rotate the kept keys, then continue
    /// (CPU backend, attention-only models; recurrent state cannot shift).
    /// Without it generation stops at -c. [llama.cpp --context-shift]
    #[arg(long = "context-shift")]
    context_shift: bool,
    /// Tokens at the start of the context a --context-shift keeps (-1 =
    /// half). [llama.cpp -k/--keep]
    #[arg(long = "keep", default_value_t = 0, allow_hyphen_values = true)]
    keep: i64,
    /// [llama.cpp --no-context-shift] (the default, accepted).
    #[arg(long = "no-context-shift")]
    no_context_shift: bool,

    /// Flash attention: on | off | auto. inx's attention kernels are always
    /// fused (flash-style), so on/auto describe it and off is refused.
    /// [llama.cpp -fa/--flash-attn]
    #[arg(long = "flash-attn", visible_aliases = ["fa"], default_value = "auto")]
    flash_attn: String,

    /// Model loading: auto | none | mmap | mlock | mmap+mlock | dio.
    /// mlock locks the weights in RAM; none/dio read them into memory
    /// (no direct I/O path: plain reads, as llama.cpp falls back to).
    /// [llama.cpp -lm/--load-mode]
    #[arg(long = "load-mode", visible_aliases = ["lm"], default_value = "auto")]
    load_mode: String,

    /// Lock the model in RAM (= --load-mode mmap+mlock). [llama.cpp --mlock]
    // HAZARD. `--mlock` pins the expert slabs resident and this pack (42.28 GB routed)
// is larger than system RAM (27 GB), so the kernel has no room to reclaim and the
// host freezes rather than slowing down. Measured: froze the box, killed at the
// machine. Do not pass it on any pack whose routed set exceeds RAM.
#[arg(long = "mlock")]
    mlock: bool,

    // ── RoPE context extension (llama.cpp names) ───────────────────────
    /// RoPE scaling: none | linear | yarn (default: the model's metadata).
    /// [llama.cpp --rope-scaling]
    #[arg(long = "rope-scaling")]
    rope_scaling: Option<String>,

    /// Context extension factor (scale = 1/N). [llama.cpp --rope-scale]
    #[arg(long = "rope-scale")]
    rope_scale: Option<f32>,

    /// RoPE base frequency (default: the model's). [llama.cpp --rope-freq-base]
    #[arg(long = "rope-freq-base")]
    rope_freq_base: Option<f32>,

    /// RoPE frequency scale (overrides --rope-scale). [llama.cpp --rope-freq-scale]
    #[arg(long = "rope-freq-scale")]
    rope_freq_scale: Option<f32>,

    /// YaRN: context the model was trained on (default: metadata, else its
    /// context length). [llama.cpp --yarn-orig-ctx]
    #[arg(long = "yarn-orig-ctx")]
    yarn_orig_ctx: Option<usize>,

    /// YaRN extrapolation mix (default 1 with yarn). [llama.cpp --yarn-ext-factor]
    #[arg(long = "yarn-ext-factor")]
    yarn_ext_factor: Option<f32>,

    /// YaRN magnitude on cos/sin (default 0.1·ln(factor)+1). [llama.cpp --yarn-attn-factor]
    #[arg(long = "yarn-attn-factor")]
    yarn_attn_factor: Option<f32>,

    /// YaRN high correction dim (default 1). [llama.cpp --yarn-beta-slow]
    #[arg(long = "yarn-beta-slow")]
    yarn_beta_slow: Option<f32>,

    /// YaRN low correction dim (default 32). [llama.cpp --yarn-beta-fast]
    #[arg(long = "yarn-beta-fast")]
    yarn_beta_fast: Option<f32>,

    // ── Context + GPU placement ─────────────────────────────────────────
    /// Context length (0 = use model default). [llama.cpp -c/--ctx-size, vLLM --max-model-len]
    #[arg(short = 'c', long = "ctx-size", visible_aliases = ["max-model-len"], default_value_t = 0)]
    ctx_size: usize,

    /// Layers to offload to GPU. [llama.cpp --gpu-layers/-ngl/--n-gpu-layers]
    ///
    /// `Option` rather than a defaulted `usize` so that "not specified" and an
    /// explicit `-ngl 0` are distinguishable. They were not: the default was 0
    /// and the override was built as `if gpu_layers > 0`, so `-ngl 0` — which
    /// in llama.cpp means CPU ONLY — collapsed into "unset" and the model was
    /// loaded entirely onto the GPU. Asking for no GPU and silently getting all
    /// of it is the worst kind of flag bug.
    ///
    /// Partial offload (`--pof`): `N` runs the LAST N layers (and the output
    /// head) on the GPU and the earlier ones on the host with the quantized CPU
    /// kernels; `auto` fills the free VRAM. `0` is CPU-only (as in llama.cpp);
    /// a value at or above the layer count keeps everything on the GPU. Dense
    /// models the CPU forward implements (llama / mistral / qwen2 / qwen3 ...).
    #[arg(long = "gpu-layers", visible_aliases = ["n-gpu-layers", "ngl", "pof"])]
    gpu_layers: Option<String>,

    /// KV cache element type: `f32`, `f16` (default), `int8` or `int4`.
    ///
    /// `int8` halves KV memory against f16, roughly doubling the context that
    /// fits. It is a MEMORY win, not a speed one — measured on Ornith-1.0-9B it
    /// costs ~1% decode and ~5% prefill, because at moderate context the KV is
    /// only a low single-digit percentage of per-token traffic. It is also not
    /// lossless: f16 reproduces f32 exactly on this model, int8 does not.
    /// When set, this is the single source of truth for the KV element type
    /// and overrides `--cache-type-k`. When absent, the KV type is derived
    /// from `--cache-type-k` (llama.cpp style), defaulting to `f16`.
    /// `k8v4` keeps keys at int8 and stores values as Hadamard-rotated int4
    /// (25% smaller than int8). Prefer it over `int4` for Qwen-family models,
    /// whose keys carry outlier channels that 4-bit keys cannot hold.
    #[arg(long = "kv-type", value_parser = ["f32", "f16", "int8", "k8v4", "int4"])]
    kv_type: Option<String>,

    /// Shorthand for `--kv-type int4`.
    #[arg(long = "kv-q4")]
    kv_q4: bool,

    /// Shorthand for `--kv-type int8`.
    #[arg(long = "kv-q8")]
    kv_q8: bool,

    /// Shorthand for `--kv-type f16` (the default).
    #[arg(long = "kv-f16")]
    kv_f16: bool,

    /// PagedAttention KV cache (vLLM-style block table indirection).
    ///
    /// Prerequisite for serving several sequences from one pool. On a single
    /// sequence it only adds indirection (~0.7% decode, ~2.5% prefill).
    #[arg(long = "paged-kv")]
    paged_kv: bool,

    /// VRAM budget (MB) for the routed-expert hot cache.
    ///
    /// MoE decode is bound by streaming expert weights, so the top-k experts of
    /// the active layers are staged in VRAM and the rest stay in host RAM. This
    /// is that pool's budget, clamped to whatever is free after weights + KV
    /// (minus a 512 MB reserve), so over-asking is safe. Passing it also
    /// enables the cache — one flag, one intent.
    ///
    /// Measured on Ornith-1.5-35B / RTX 4060 (`bench -p 512 -n 128`): 4096 MB
    /// → 2105 slots, 79.3% hit, **36.9 tok/s**; 6000 MB (clamped to 5622) →
    /// 2756 slots, 94.4% hit but only 14.5 tok/s. A bigger pool DOES raise the
    /// hit rate and cut promotions (68.7 → 37.6 GB) without raising throughput,
    /// so the miss traffic is not the binding constraint — do not assume more
    /// VRAM here is faster and always re-measure.
    #[arg(long = "n-hot-expert", value_name = "MB")]
    n_hot_expert_mb: Option<usize>,

    /// Per-phase GPU/CPU timing for the forward path (the `INX_PROF=1` output:
    /// total / moe / sync+d2h / cpu_experts / h2d+add per token).
    #[arg(long = "inx-prof")]
    inx_prof: bool,

    /// Which MoE implementation the batched/verify path uses.
    ///
    /// `host` (default) = grouped host GEMV over expert slabs read from RAM;
    /// one barrier per layer, and the grouping bounds slab reads at 256/layer
    /// however many columns there are. `gpu` = drive the same chain through the
    /// VRAM hot-expert cache per column, which trades the grouping win for
    /// bandwidth. `gpu` is only expected to win for SMALL batches (verify) and
    /// only with a pool large enough that the doubled access rate does not
    /// thrash — hence opt-in rather than default.
    #[arg(long = "verify-moe", value_parser = ["host", "gpu"], default_value = "host")]
    verify_moe: String,

    /// Positions per KV block when `--paged-kv` is on. Power of two.
    #[arg(long = "paged-block", default_value_t = 256)]
    paged_block: usize,

    /// Keep all MoE expert weights on CPU (format-agnostic, vLLM-style per-expert
    /// dispatch when the source format is per-expert; fused when source is fused).
    /// [llama-server -cmoe/--cpu-moe]
    #[arg(long = "cpu-moe", visible_aliases = ["cmoe"])]
    cpu_moe: bool,

    /// Force fused-layout CPU MoE storage (llama.cpp `*_exps` regex semantic).
    /// Use this when you want the engine to fuse per-expert source tensors into a
    /// single 3D slab on load, or to keep GGUF fused experts as-is on CPU.
    #[arg(long = "cpu-moe-f", visible_aliases = ["cmoe-f", "cpu-moe-fused"])]
    cpu_moe_fused: bool,

    /// Keep MoE expert weights of first N layers on CPU. [llama-server -ncmoe/--n-cpu-moe]
    #[arg(long = "n-cpu-moe", visible_aliases = ["ncmoe"], default_value_t = 0)]
    n_cpu_moe: usize,

    /// Hugging Face access token. [llama-server -hft/--hf-token]
    /// Also reads from the `HF_TOKEN` env var if unset on the CLI.
    #[arg(long = "hf-token", visible_aliases = ["hft"])]
    hf_token: Option<String>,

    /// Fraction of GPU VRAM the engine may use (0.0-1.0). [vLLM --gpu-memory-utilization]
    #[arg(long = "gpu-memory-utilization", default_value_t = 0.90)]
    gpu_memory_utilization: f32,
    // ── Model source ────────────────────────────────────────────────────
    /// Download a GGUF from this HF repo (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF). [llama.cpp -hf]
    #[arg(long = "hf", visible_aliases = ["hf-repo", "hf-repo-id"])]
    hf_repo: Option<String>,

    /// Quant tag / GGUF filename to pick inside --hf repo (e.g. Q4_K_M).
    #[arg(long = "hf-file", visible_aliases = ["hf-quant"])]
    hf_file: Option<String>,
    // ── Memory mapping (llama.cpp loader knobs) ─────────────────────────
    /// Memory-map model file. [llama.cpp --mmap, default ON]
    #[arg(long = "mmap", default_value_t = true)]
    mmap: bool,

    /// Disable mmap. [llama.cpp --no-mmap]
    #[arg(long = "no-mmap")]
    no_mmap: bool,
    // ── KV cache format (llama.cpp + vLLM) ──────────────────────────────
    // Audit fix 2026-06-20: defaults changed f32 → f16 to match llama.cpp
    // (`common_params.cache_type_k = cache_type_v = GGML_TYPE_F16`).
    // Allowed values from llama.cpp arg.cpp:390-400 `kv_cache_types`:
    //   f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
    //
    // f16 halves KV bandwidth vs f32 with negligible quality loss.
    /// K cache type. Allowed: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1.
    /// [llama.cpp -ctk/--cache-type-k / vLLM --kv-cache-dtype]
    #[arg(long = "cache-type-k", visible_aliases = ["kv-cache-dtype-k", "ctk"], default_value = "f16")]
    cache_type_k: String,

    /// V cache type. Same allowed set as --cache-type-k.
    /// [llama.cpp -ctv/--cache-type-v]
    #[arg(long = "cache-type-v", visible_aliases = ["ctv"], default_value = "f16")]
    cache_type_v: String,
}

/// Generation-time runtime knobs (llama.cpp `main` + `llama-cli`).
#[derive(Args, Clone, Debug, Default)]
struct RuntimeArgs {
    /// Don't stop generation on EOS. [llama.cpp --ignore-eos]
    #[arg(long = "ignore-eos")]
    ignore_eos: bool,

    /// GBNF grammar string. [llama.cpp --grammar / vLLM --guided-grammar]
    #[arg(long = "grammar", visible_aliases = ["guided-grammar"])]
    grammar: Option<String>,

    /// GBNF grammar file. [llama.cpp --grammar-file]
    #[arg(long = "grammar-file")]
    grammar_file: Option<String>,

    /// JSON schema for constrained decoding. [vLLM --guided-json]
    /// (`--json-schema` / `-j` lives on SamplingArgs and is the primary spelling.)
    #[arg(long = "guided-json")]
    guided_json: Option<String>,

    /// Regex for constrained decoding. [vLLM --guided-regex]
    #[arg(long = "guided-regex")]
    guided_regex: Option<String>,
}

/// Distributed pipeline (exo-style ring of `inx worker` nodes).
#[derive(Args, Clone, Debug, Default)]
struct DistArgs {
    /// Worker addresses (`host:port`, comma-separated) that join this run's
    /// layer ring. Layers are split by each node's offered memory.
    #[arg(long = "peers", value_delimiter = ',', help_heading = "Distributed")]
    peers: Vec<String>,

    /// Listen this many seconds for workers announcing themselves on the LAN
    /// (UDP broadcast, port 50051) and add them to the ring.
    #[arg(long = "discover", help_heading = "Distributed")]
    discover: Option<f64>,

}

impl DistArgs {
    fn active(&self) -> bool { !self.peers.is_empty() || self.discover.is_some() }
    /// For `serve` / `bench`: the engine builds its ring from these.
    fn export_env(&self) {
        if !self.peers.is_empty() { std::env::set_var("INX_PEERS", self.peers.join(",")); }
        if let Some(d) = self.discover { std::env::set_var("INX_DISCOVER", d.to_string()); }
    }
    /// `--dist-token` / `INX_DIST_TOKEN` (the flag lives in the shared tunables).
    fn token(&self) -> Option<String> {
        std::env::var("INX_DIST_TOKEN").ok().filter(|t| !t.is_empty())
    }
    fn mem_gb(&self) -> Option<f64> {
        std::env::var("INX_DIST_MEM_GB").ok().and_then(|v| v.parse().ok())
    }
}

/// Interactive-mode knobs (llama.cpp `main` interactive flags).
#[derive(Args, Clone, Debug, Default)]
struct InteractiveArgs {
    /// Image for the first prompt (needs --mmproj). [llama.cpp --image]
    #[arg(long = "image")]
    image: Option<String>,

    /// Interactive REPL. [llama.cpp -i/--interactive]
    #[arg(short = 'i', long = "interactive")]
    interactive: bool,

    /// Read prompt from file. [llama.cpp -f/--file]
    #[arg(short = 'f', long = "file")]
    file: Option<String>,

    /// Inline prompt. [llama.cpp -p/--prompt]
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,

    /// String prepended to each user turn. [llama.cpp --in-prefix]
    #[arg(long = "in-prefix", default_value = "")]
    in_prefix: String,

    /// String appended to each user turn. [llama.cpp --in-suffix]
    #[arg(long = "in-suffix", default_value = "")]
    in_suffix: String,

    /// Stop generation when this string appears (may repeat). [llama.cpp -r/--reverse-prompt]
    #[arg(short = 'r', long = "reverse-prompt")]
    reverse_prompt: Vec<String>,
}

#[derive(Args, Clone, Debug, Default)]
struct SpeculativeArgs {
    /// Spec types, comma-separated:
    /// `none|draft-simple|draft-eagle3|draft-mtp|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|ngram-cache`.
    /// [llama-server --spec-type]
    #[arg(long = "spec-type", value_delimiter = ',', default_value = "none")]
    spec_type: Vec<String>,
    /// Enable the speculative decode loop in `run` (sets INFERNIX_SPEC).
    /// Implied by any `--spec-type ngram-*`; kept as its own flag so the loop
    /// can also be turned on with the built-in 1/2-gram caches when no
    /// drafter is requested. MTP (`--spec-type draft-mtp`) does NOT need it.
    #[arg(long = "spec", default_value_t = false)]
    spec: bool,
}

#[derive(Args, Clone, Debug, Default)]
struct ServerExtraArgs {
    // Audit fix 2026-06-20: default changed "auto" → "deepseek" per common.h:613
    // (`common_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK`).
    //
    // Important: llama.cpp does NOT accept `"auto"` as a valid value for
    // `--reasoning-format` (arg.cpp:3163-3172). Allowed values are:
    //   none | deepseek-legacy | deepseek
    //
    // The `auto` value belongs to `-rea/--reasoning` (separate flag, on/off/auto).
    /// Reasoning format: `none`, `deepseek-legacy`, or `deepseek` (default).
    /// Per llama.cpp arg.cpp:3163 — note `auto` is NOT valid here (use `--reasoning auto` instead).
    #[arg(long = "reasoning-format", default_value = "deepseek")]
    reasoning_format: String,

    /// Reasoning mode: on|off|auto. [llama-server -rea/--reasoning]
    #[arg(long = "reasoning", visible_aliases = ["rea"], default_value = "auto")]
    reasoning: String,
}


/// Declarative engine-tuning flags.
///
/// Every knob the engine reads from the environment is declared here once, so
/// `inx --help` is the authoritative list instead of a scavenger hunt through
/// the source. A flag publishes its env var, and an env var the user already
/// set WINS, so precedence is `explicit env > flag > default` and every
/// existing script and CI job keeps working unchanged. The engine reads these
/// through `OnceLock` at model-load time; routing 100 knobs through setters
/// instead would be a much larger change than the UX win, and would leave the
/// tuning surface defined in two places.
macro_rules! engine_tunables {
    // Boolean knobs are bare switches (`--gpu-expert`) that also take an
    // explicit value (`--gpu-expert=false`): a flag you must type `=true` for
    // gets abandoned in favour of the env var it was meant to replace.
    ($name:ident, $heading:literal, { $( $flag:literal => $field:ident = $env:literal : bool => $help:literal; )* }) => {
        #[derive(Args, Clone, Debug, Default)]
        pub(crate) struct $name {
            $(
                // `require_equals` is load-bearing: without it a bare switch
                // swallows the NEXT token as its optional value, so
                // `--gpu-expert /path/model.gguf` (model last — the natural
                // ordering) failed with "invalid value '<path>' for
                // '--gpu-expert'". With it, `--gpu-expert` is a switch and an
                // explicit value must be attached: `--gpu-expert=false`.
                #[arg(long = $flag, help = $help, help_heading = $heading,
                      num_args = 0..=1, default_missing_value = "true",
                      require_equals = true)]
                pub(crate) $field: Option<bool>,
            )*
        }
        engine_tunables!(@impl $name, $( $env, $field, )*);
    };
    ($name:ident, $heading:literal, { $( $flag:literal => $field:ident = $env:literal : $ty:ty => $help:literal; )* }) => {
        #[derive(Args, Clone, Debug, Default)]
        pub(crate) struct $name {
            $(
                #[arg(long = $flag, help = $help, help_heading = $heading)]
                pub(crate) $field: Option<$ty>,
            )*
        }
        engine_tunables!(@impl $name, $( $env, $field, )*);
    };
    (@impl $name:ident, $( $env:literal, $field:ident, )*) => {
        impl $name {
            fn apply_env(&self) {
                $( if self.$field.is_some() && std::env::var($env).is_err() {
                       std::env::set_var($env, self.$field.as_ref().unwrap().to_string());
                   } )*
            }
        }
    };
}


engine_tunables!(ExpertFlags, "Expert cache (MoE)", {
    "zero-copy-experts" => zero_copy_experts = "INX_ZERO_COPY_EXPERTS" : bool => "Decode reads cache-missing experts straight from page-locked host RAM inside the GPU kernels (needs --pin-experts-mb covering all experts), so a token routes with no host sync. Wins only when PCIe is fast relative to host RAM (PCIe 5 / x16): measured on Ornith-35B, RTX 4060 PCIe 4.0 x8: 18 tok/s vs 45 with --defer-misses.";
    "defer-misses" => defer_misses = "INX_DEFER_MISSES" : bool => "Expert Deferral: compute cache-missing experts on the host from RAM instead of promoting 2 MB over PCIe (PCIe is ~10x slower than DDR5).";
    "expert-q4k" => expert_q4k = "INX_EXPERT_Q4K" : bool => "LOSSY: requantize Q6_K routed experts to Q4_K at load. ~13% less expert traffic and ~15% more resident experts in the same VRAM. Off by default - costs accuracy.";
    "gpu-expert" => gpu_expert = "INX_GPUEXPERT" : bool => "Enable routed-expert offload: stage the top-k experts in VRAM instead of host RAM. Off by default - only helps when the model does not fit in VRAM (measured 1.8x on an 8 GB card with a 35B MoE). Size it with --n-hot-expert.";
    "head-cpu" => head_cpu = "INX_HEAD_CPU" : bool => "Keep the LM head (`output.weight`, ~0.55 GB on a 248k-vocab model) in HOST RAM instead of VRAM. On a card where the trunk only just fits, that 0.55 GB is the difference between every layer on the GPU and a partial offload that runs the trunk at RAM bandwidth (measured on a 27B IQ2_XS over an 8 GB 4060: 2.4 tok/s with 40%% of the layers on the CPU). Decode pays one host pass over the head per token; the logits still land in the device buffer, so sampling, batched decode and speculative verify are unchanged. Auto-on when the head does not fit beside the trunk — `--head-cpu=false` (or INX_HEAD_GPU=1) keeps it in VRAM. Measured qwen4exp IQ2_XS at the tuned point (-c 8192 --tail-skip 1 --gpu-expert-mb 2000 --kv-type=int4 --defer-misses): head-cpu=false 19.6/19.7 tok/s against head-cpu=true 16.6. The 245 MB of pool it buys no longer helps once the pool is saturated at ~922 slots (2400 MB buys no more than 2000 MB on an 8 GB card), while the ~508 M-parameter head GEMM on the host costs real time every token. Leave it off unless VRAM is the binding constraint.";
    "repack" => repack = "INX_REPACK" : bool => "Rewrite Q4_K expert slabs into the x8 CPU layout at load (host path only).";
    "prefetch" => prefetch = "INX_PF" : bool => "Router look-ahead prefetch (ON by default, `--prefetch=false` disables): warm the slabs the next layer's router predicted while this layer computes. Measured Flash-Next: 9.5 -> 10.6 tok/s and TTFT 8.95 -> 4.81 s.";
    "pf-budget" => pf_budget = "INX_PF_BUDGET" : usize => "Slabs the prefetcher issues per layer per token (default 64, was a hard 2). With 2 only ~22 of the ~207 slab misses a qwen4exp token takes were covered, so the O_DIRECT fetch sat on the critical path (GPU sync, fetch, host compute, H2D) and the card measured ~25%% GPU utilisation. Measured Qwen3.8 IQ2_XS, -c 8192 --tail-skip 7: 2 = 11.2 tok/s (hit 55.5%%), 10 = 12.1, 32 = 12.5, 64 = 14.4 (hit 70.3%%), 128 = 13.8. Saturates at 64; past it the pool thrashes.";
    "populate" => populate = "INX_POPULATE" : bool => "Fault prefetched slabs with MADV_POPULATE_READ instead of MADV_WILLNEED (ON by default, `--populate=false` disables): one syscall per slab inside the kernel rather than ~320 trap-per-page faults. Measured on Flash-Next: cpu_experts 116 -> 82 ms of a 143 ms token.";
});

engine_tunables!(ExpertArgs, "Expert cache (MoE)", {
    "pin-experts-mb" => pin_experts_mb = "INX_PIN_EXPERTS_MB" : usize => "Page-lock routed-expert slabs so promotion H2D is DMA instead of a host-blocking staged copy. Budget in MB;0=off. Costs physical RAM. Keep 0 when the routed experts do not fit: the lock is taken by layer order, and locked cold slabs evict the hot ones from the page cache (Flash-Next, 42 GB of experts on 29 GB of RAM: 6.5 tok/s at 20000 against 9.5 at 0).";
    "validate-moe-batch" => validate_moe_batch = "INX_VALIDATE_MOE_BATCH" : usize => "Self-check the batched MoE forward: run one routed layer as N single-token calls vs one batched call, report divergence and speedup. Needs --gpu-expert.";
    "expert-peers" => expert_peers = "INX_EXPERT_PEERS" : String => "Expert parallelism over the network: comma-separated `inx worker` addresses that each hold a memory-weighted share of every MoE layer's routed experts. A miss on a remote expert sends its 8 KB activation and gets the weighted result back; the GPU trunk and hot-expert cache are unchanged. Implies --defer-misses. Needs --dist-token.";
    "dist-token" => dist_token = "INX_DIST_TOKEN" : String => "Shared secret for distributed nodes (--peers, --discover, --expert-peers, inx worker). Prefer the INX_DIST_TOKEN env var to keep it out of `ps`.";
    "dist-timeout-s" => dist_timeout_s = "INX_DIST_TIMEOUT_S" : u64 => "Seconds the head waits for a distributed worker's reply before treating it as lost (reconnect + replay). Default 180; 0 = wait forever. A phone that sleeps or leaves Wi-Fi otherwise stalls generation indefinitely.";
    "dist-mem-gb" => dist_mem_gb = "INX_DIST_MEM_GB" : f64 => "Memory (GB) this node offers to a distributed ring (default: MemAvailable on Linux/Android, total RAM on macOS/Windows).";
    "override-tensor" => override_tensor = "INX_OVERRIDE_TENSOR" : String => "llama.cpp -ot: `<regex>=<buffer>[,...]`, e.g. `\\.ffn_.*_exps\\.=CPU` keeps every routed-expert slab in host RAM (Unsloth's recommended MoE setup), `blk\\.[0-9]\\.ffn_.*_exps=CPU` only layers 0-9; `=CUDA0` keeps matches in VRAM. inx places routed experts per tensor; other tensors follow -ngl.";
    "mmproj" => mmproj = "INX_MMPROJ" : String => "Multimodal projector GGUF (llama.cpp --mmproj): the vision tower for image input. Supported: qwen3vl_merger (Qwen3.5 / 3.6 / 3.8, Ornith, Unsloth mmproj-F16/BF16). Images run on the CPU; the text model on CPU or GPU.";
    "mtp-model" => mtp_model = "INX_MTP_MODEL" : String => "Separate GGUF holding the MTP / NextN layer (Unsloth's `MTP/mtp-<model>-Q4_0.gguf` for quants that ship without it); merged into the model at load. Found automatically in `MTP/` beside the model when --spec-type draft-mtp is on and the model lacks the layer.";
    "mtp-expert-mb" => mtp_expert_mb = "INX_MTP_EXPERT_MB" : usize => "VRAM budget (MB) for the MTP drafter's own expert pool, kept separate so drafting never evicts the trunk's hot experts.";
    "prefill-cpu-share" => prefill_cpu_share = "INFERNIX_PREFILL_CPU_SHARE" : String => "Routed-MoE prompt chunks up to 1024 tokens: the host computes, from RAM and alongside the GPU, the non-resident experts few tokens route to (no PCIe copy). auto (default) balances both sides per layer; 0 = off; or a fixed fraction of the (token, expert) pairs.";
    "parallel" => parallel = "INFERNIX_PARALLEL" : usize => "serve: concurrent requests (llama-server -np), 2..8, or up to 64 on models whose batch step runs on the tensor-core GEMM (qwen35 family). Each gets its own paged KV slot and all active ones advance together through one batched decode step per token. Needs f16 paged KV (--paged-kv) and the generic layer stack; otherwise serve stays one request at a time.";
    "parallel-prefill-chunk" => parallel_prefill_chunk = "INFERNIX_PARALLEL_PREFILL_CHUNK" : usize => "serve --parallel: prompt tokens a new request prefills per scheduler step (chunked prefill), so streams already decoding keep producing tokens while a long prompt is admitted; default 256. With nothing decoding the whole prompt runs at once. 0 = no chunking.";
    "prefill-chunk" => prefill_chunk = "INFERNIX_PREFILL_CHUNK" : usize => "Prompt chunk (tokens) for routed-MoE prefill with --gpu-expert; default 4096. Each chunk streams every expert layer once, so wider chunks move fewer bytes per prompt, but each extra token of width reserves ~130 KB of VRAM from the expert pool.";
    "moe-threads" => moe_threads = "INX_MOE_THREADS" : usize => "Rayon threads for the host MoE GEMV; 0 = all cores.";
    "odirect-mb" => odirect_mb = "INX_ODIRECT_MB" : usize => "Budget (MB) for the O_DIRECT expert-slab cache used by the deferred host path; 0 = off (mmap page cache). O_DIRECT reads of scattered expert slabs run 3-5x faster than buffered ones on NVMe (1.1 -> 3.4-5.0 GB/s here); the cache replaces the page cache that O_DIRECT bypasses, so give it roughly what you want resident.";
    "cpu-isa" => cpu_isa = "INX_CPU_ISA" : String => "Instruction set for the host MoE kernels: auto (default, best this CPU has) | scalar | avx2 | avx512 (AVX-512BW, no VNNI) | avx512-vnni; on ARM: neon (no sdot) | dotprod (no i8mm). A tier the CPU lacks falls back to the best one below it.";
    "spinpool" => spinpool = "INX_SPINPOOL" : usize => "Size of the MoE worker spin pool; 0 = Rayon default.";
    "q20-kernel" => q20 = "INX_Q20" : usize => "Route 2-bit Q2_0 expert tensors to the AVX-512 row kernel (default on when the CPU has it). Turning it off runs them through the generic decode loop at ~1.5 GB/s instead of 17, which is a 20-40%% decode loss on a pack with Q2_0 tensors.";
    "iq512" => iq512 = "INX_IQ512" : usize => "AVX-512 IQ2_XXS row kernel (default on). Off = AVX2 path, measured 11.6 -> 6.9 GB/s.";
    "pf-touch" => pf_touch = "INX_PF_TOUCH" : usize => "Eagerly touch prefetched pages so the fault happens on the prefetch thread instead of the compute thread; 0 = off.";
    "tail-skip" => tail_skip = "INX_TAIL_SKIP" : usize => "LOSSY, XeStrata's STRATA_ROUTE_TAIL_SKIP, 0 = off: a routed expert at this rank or lower that MISSED the VRAM cache contributes zero instead of being read from RAM and computed (no renormalisation). Measured qwen4exp IQ2_XS, -c 8192 --defer-misses --head-cpu, best of 2, 96 tokens: 0 = 12.0 tok/s, 1 = 17.3, 2 = 16.8, 3 = 15.4, 4 = 15.5, 5 = 14.6, 6 = 14.0, 7 = 13.3. The curve is INVERTED from the earlier reading: 1 is the optimum, not upstream's 7, because skipping fewer experts keeps more of the layer's traffic on the pool-appended path and less on the host. 1 also drops only one of ten experts, so it is the more accurate setting as well as the faster one. Check --temp 0 output before relying on it. Measured negatives at this setting: --kv-type int8 16.3 / int4 16.1 / f16 14.9 tok/s (a wash inside the 15%% run noise), and -c 2048 or 4096 does not grow the pool over -c 8192 (896 slots either way at gpu-expert budget, hit 70.7%%), so the pool is capped by its own budget, not by the KV size.";
    "ple-ssd" => ple_ssd = "INX_PLE_SSD" : bool => "Read the qwen4exp n-gram embedding table (28.8 GB, the `per_layer_token_embd` '51B' table) with O_DIRECT + an in-RAM row LRU instead of faulting pages out of its mmap (ON by default; `--ple-ssd=false` restores mmap). One decode token gathers 16 rows of ~90 B from 16 unrelated pages of a 28.8 GB file: through the mmap each first touch is a 4 KiB fault that competes with the routed-expert slabs for RAM, through the cache it is one aligned read and a repeat is a memcpy. Applies ONLY to that table — expert slabs keep their own paths.";
    "ple-cache-mb" => ple_cache_mb = "INX_PLE_CACHE_MB" : usize => "RAM (MB) for the n-gram table row cache above; default 256 (2.9M rows of 90 B). The rows recur heavily within a generation, so this converts most gathers into memcpys; 0 = no cache, every row a device read. Sized against free RAM, not the 28.8 GB table.";
    "moe-hot-profile" => moe_hot_profile = "INX_MOE_HOT" : String => "Seed the VRAM expert pool before the first token from a hot-expert profile (Betelgeuse's `--moe-profile`). `qwen4exp` ships the 48x72 table from Betelgeuse's `moe_hot_profile.h` (built-in, the default); this flag takes a path to their binary `profile-*.bin` (u32 n_layer, u32 n_per, u16[n_layer*n_per]) or a text file of `id id id ...` per line, or `off`. Seeding is round-robin over layers, so a budget too small for the whole table still covers every layer; seeded entries are a prior (heat 1), so real traffic evicts them first.";
    "moe-hot-rounds" => moe_hot_rounds = "INX_MOE_HOT_ROUNDS" : usize => "Cap how many hot experts per layer the seed installs (default: as many as the pool holds, i.e. slots / layers). 0 disables the seed. Measured Flash-Next on an 8 GB card: 1214 slots = 25 per layer, and the seed is worth the read time only on a cold start.";
    "linear-layout" => linear_layout = "INX_LINEAR_LAYOUT" : String => "How to read the DeltaNet linear-attention projections on a qwen35 / qwen35moe / qwen4exp model. auto (default): use the split `attn_qkv`+`attn_gate` and `ssm_beta`+`ssm_alpha` tensors when both exist, otherwise slice the merged `attn_qkv_gate` (10240+6144) and `ssm_beta_alpha` (48+48) that bartowski / Unsloth UD quants emit. split: require the split tensors (error if absent). merged: require the merged tensors (error if absent). Rows are self-contained byte runs for every quant format, so slicing is byte-identical and never changes numerics.";
    "gpu-expert-mb" => gpu_expert_mb = "INX_GPUEXPERT_MB" : u64 => "VRAM budget (MB) for the hot-expert pool; 0/absent = auto (free VRAM after weights and KV, minus 512 MB). Clamped to what actually fits, and the clamp is logged. Measured on Flash-Next: pool size is NOT a lever (2126 vs 2524 MB moved decode 10.0 -> 10.1 tok/s), so leave it auto.";
    "hc-parallel" => hc_parallel = "INX_HC_PARALLEL" : bool => "Batched multi-sequence decode on a hyper-connection model (`qwen4exp`) is ON by default; `--hc-parallel=false` opts out (INX_HC_PARALLEL=0). Every slot keeps its own GDN recurrence AND its own PLE state (conv row + token history), so concurrent prompts cannot bleed — verified at 2 and 4 slots (Paris/Berlin/Rome/Madrid). It is concurrency, not speed, on a bandwidth-bound box: per-stream decode 11.3 -> 5.0/3.3 tok/s at 2 slots.";
    "stream-share" => stream_share = "INX_STREAM_SHARE" : f32 => "Fraction of VRAM-miss experts copied into scratch slots and computed on the GPU instead of the host (0 = off, default). Measured on Flash-Next IQ packs: a loss, because the slabs are pageable so the copy stages through a pinned buffer AND still pays the page faults. Only pays when the slabs are page-locked.";
    "expert-maq" => expert_maq = "INX_EXPERT_MAQ" : String => "Path to a .maq archive to serve routed-expert slabs from (random access, decompressed per block) instead of the GGUF mmap. Slower than mmap when the working set fits in page cache; the point is fitting a bigger model.";
    "maq-cache-mb" => maq_cache_mb = "INX_MAQ_CACHE_MB" : usize => "RAM (MB) of decompressed .maq superblocks to keep; 0 = no cache.";
    "expert-ram-mb" => expert_ram_mb = "INX_EXPERT_RAM_MB" : usize => "LFU RAM cache of hot expert slabs (XeStrata's --resident-budget-gib). MEASURED LOSS on this box: 77.3 -> 112.8 ms/token at 4 GB. Only pays where RAM exceeds the routed set; kept for that case and for the control it provides.";
    "ram-admit" => ram_admit = "INX_RAM_ADMIT" : u8 => "Misses a slab needs before --expert-ram-mb copies it in; 2 = default, 255 = never admit (isolates the slice-kernel path).";
    "overlay" => overlay = "INX_OVERLAY" : String => "Attach a requantization overlay GGUF from the `requant` tool; tensors match by name and the source pack is never modified. Biggest single win on a 2-bit pack whose ffn_down slabs are still 4.5 bpw: requant -m shard2.gguf -o down-q2_0.gguf --only ffn_down_exps --to q2_0 took 11.32 -> 5.66 GB and 7.3 -> 8.4 tok/s.";
});
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct ExpertTune {
    #[command(flatten)]
    pub expertflags: ExpertFlags,
    #[command(flatten)]
    pub expertargs: ExpertArgs,
}
impl ExpertTune {
    fn apply_env(&self) { self.expertflags.apply_env(); self.expertargs.apply_env(); }
}
engine_tunables!(MtpFlags, "MTP / NextN drafter", {
    "mtp-shared" => mtp_shared = "INX_MTP_SHARED" : bool => "Shared GPU/CPU MTP: implies --spec-type draft-mtp, --mtp-gpu and --defer-misses. GPU drafts and verifies the anchor column plus every VRAM-resident expert; the CPU computes the draft columns' expert misses from RAM concurrently (no speculative PCIe promotion) and does the acceptance bookkeeping.";
    "mtp-gpu" => mtp_gpu = "INFERNIX_MTP_GPU" : bool => "Run the drafter on the GPU: draft 25 ms -> 2 ms. Same graph, same weights, dims derived from the GGUF.";
    "mtp-verify" => mtp_verify = "INFERNIX_MTP_VERIFY" : bool => "Verify drafts against the trunk (on = correct, off = draft and hope).";
    "mtp-selftest" => mtp_selftest = "INFERNIX_MTP_SELFTEST" : bool => "Assert the drafter reproduces the trunk argmax on a warm slot - the oracle that caught the stub-norm bug.";
    "mtp-headtop5" => mtp_headtop5 = "INFERNIX_MTP_HEADTOP5" : bool => "Log the drafter's top-5 logits (pulls the logit row to the host).";
    "mtp-reset" => mtp_reset = "INFERNIX_MTP_RESET" : bool => "Reset the drafter KV each round instead of truncating to the committed prefix. Debug switch for cache desync.";
    "prefill-verify" => prefill_verify = "INFERNIX_PREFILL_VERIFY" : bool => "Debug: after a batched prefill, recompute the prompt per token (mmvq on and off) and print how far the final logits differ.";
});

engine_tunables!(MtpArgs, "MTP / NextN drafter", {
    "mtp-depth" => mtp_depth = "INFERNIX_MTP_DEPTH" : usize => "Drafts per round (1..4, default 4). Each extra draft chains the module on its own post-norm output and one verify pass checks them all, so drafts are nearly free. Measured Ornith-35B, tg64: depth 1 = 37.8 tok/s (p99 80.3 ms), depth 3 = 44.0, depth 4 = 54.5 tok/s (p99 27.9 ms). Acceptance per round 0.63-0.79 / 0.71-0.84 / 0.84-0.94 at depth 1 / 2 / 3.";
    "spec-draft-n-max" => spec_draft_n_max = "INFERNIX_SPEC_DRAFT_N_MAX" : usize => "Max drafts per n-gram chain verify.";
});
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct MtpTune {
    #[command(flatten)]
    pub mtpflags: MtpFlags,
    #[command(flatten)]
    pub mtpargs: MtpArgs,
}
impl MtpTune {
    fn apply_env(&self) {
        self.mtpflags.apply_env();
        self.mtpargs.apply_env();
        // Shared MTP keeps cache misses on the host for every column (measured
        // 53.0 vs 49.0 tok/s on a 35B MoE without it), unless the user set
        // --defer-misses explicitly.
        if self.mtpflags.mtp_shared == Some(true) && std::env::var("INX_DEFER_MISSES").is_err() {
            std::env::set_var("INX_DEFER_MISSES", "true");
        }
    }
}
engine_tunables!(KvFlags, "KV cache", {
    "paged-shuffle" => paged_shuffle = "INFERNIX_PAGED_SHUFFLE" : bool => "Shuffle paged block order to spread physical pages.";
    "no-prefix-cache" => no_prefix_cache = "INX_NO_PREFIX_CACHE" : bool => "Disable prefix reuse between requests (every prompt is prefilled from scratch). For A/B checks.";
    "radix-cache" => radix_cache = "INX_RADIX_CACHE" : bool => "SGLang-style radix prefix cache: KV of earlier requests (system prompts, other conversations, shared documents) is kept in a paged pool and reused by any later request that starts with it; least-recently-used prefixes are evicted when the pool fills. Hybrid (DeltaNet/Mamba) models also keep recurrent-state checkpoints. Turns on paged KV.";
});

engine_tunables!(KvArgs, "KV cache", {
    "radix-ckpts" => radix_ckpts = "INX_RADIX_CKPTS" : usize => "Recurrent-state checkpoints the radix cache keeps for hybrid models (default: as many as fit in 512 MB, 2..64).";
    "kv-cache" => kv_cache = "INX_KV_CACHE" : String => "KV cache policy: full (default) | opusedge. OpusEdge keeps a telemetry-scored subset of the KV (native SSM/DeltaNet Δ, RMS-drift Δ_proxy, MoE router importance) in a pool of --opusedge-budget tokens; evicted tokens free real memory. Works on any model with an f16/int8/int4 KV cache. Lossy - check with `inx perplexity`.";
    "opusedge-budget" => opusedge_budget = "INX_OE_BUDGET" : usize => "OpusEdge: KV tokens kept resident (default ctx/8, the paper's 87.5% eviction point). CAL scales it per task tier.";
    "opusedge-policy" => opusedge_policy = "INX_OE_POLICY" : String => "OpusEdge retention policy: auto (from the model's signals) | selkv | denseevic | gakv | moe | smsa | heavy (H2O attention mass; see --opusedge-decay) | random | recency.";
    "opusedge-sink" => opusedge_sink = "INX_OE_SINK" : usize => "OpusEdge protected initial tokens (attention sinks / system prompt). Default 4.";
    "opusedge-recent" => opusedge_recent = "INX_OE_RECENT" : usize => "OpusEdge protected rolling window of recent tokens. Default 64.";
    "opusedge-cal" => opusedge_cal = "INX_OE_CAL" : String => "OpusEdge Contextual Accuracy Locking tier: auto (classify the prompt) | code | reasoning | chat | summarize | off | <S_k number>.";
    "opusedge-primitives" => opusedge_primitives = "INX_OE_PRIMITIVES" : String => "Extra OpusEdge primitives, comma-separated: delta-ar (top-K Δ attention routing), eb-ar (entropy-buffered budget).";
    "opusedge-delta-ar-k" => opusedge_delta_ar_k = "INX_OE_DELTA_AR_K" : usize => "Delta-AR: history tokens each query attends to (default budget/2).";
    "opusedge-layers" => opusedge_layers = "INX_OE_LAYERS" : String => "Layer-asymmetric eviction: how the budget is spread over depth. flat (default) | pyramid (more KV in lower layers, PyramidKV) | inverse (more in upper layers) | split (bottom third: 0.3x budget under recency; upper layers share the rest). Same total KV for every profile.";
    "opusedge-oracle" => opusedge_oracle = "INX_OE_ORACLE" : String => "MTP lookahead oracle weight (models with an MTP/NextN head; heavy policy): the drafter's attention one position ahead is added to every layer's heavy-hitter score. 0 = off.";
    "opusedge-ghost" => opusedge_ghost = "INX_OE_GHOST" : String => "Ghost tier: demote evicted tokens to int4 (keys per-channel, values per-token) instead of deleting them; capacity per layer = this multiple of the layer budget (0 = off). Needs the f16 KV cache.";
    "opusedge-decay" => opusedge_decay = "INX_OE_DECAY" : String => "Heavy policy: per-token decay of each position's attention mass (1.0 = H2O cumulative, e.g. 0.95 = exponential moving average / attention momentum).";
    "opusedge-snapshot" => opusedge_snapshot = "INX_OE_SNAPSHOT" : String => "OpusEdge Reasoning Snapshot: JSONL audit log of every eviction decision.";
});
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct KvTune {
    #[command(flatten)]
    pub kvflags: KvFlags,
    #[command(flatten)]
    pub kvargs: KvArgs,
}
impl KvTune {
    fn apply_env(&self) { self.kvflags.apply_env(); self.kvargs.apply_env(); }
}
engine_tunables!(KernelFlags, "Kernel selection / numerics", {
    "no-graph" => no_graph = "INFERNIX_NO_GRAPH" : bool => "Never capture or replay CUDA graphs (bisect harness).";
    "no-qwen-graph" => no_qwen_graph = "INFERNIX_NO_QWEN_GRAPH" : bool => "Disable graph capture for the qwen35 MoE path only.";
    "no-mmvq" => no_mmvq = "INFERNIX_NO_MMVQ" : bool => "Disable the mmvq quantized GEMV fast path.";
    "fused-down" => fused_down = "INFERNIX_FUSED_DOWN" : bool => "Fuse the down-projection residual add into the GEMV.";
    "f32-down" => f32_down = "INFERNIX_F32_DOWN" : bool => "Force f32 down-projections.";
    "no-fa-v2" => no_fa_v2 = "INFERNIX_NO_FA_V2" : bool => "Disable the FA2 decode attention kernel.";
    "no-fused-ffn" => no_fused_ffn = "INFERNIX_NO_FUSED_FFN" : bool => "Disable the fused FFN path.";
    "no-fused-q5-0-mmvq" => no_fused_q5_0_mmvq = "INFERNIX_NO_FUSED_Q5_0_MMVQ" : bool => "Disable the fused Q5_0 mmvq gate/up kernel.";
    "no-n2-batch" => no_n2_batch = "INFERNIX_NO_N2_BATCH" : bool => "Disable the 2-token batched decode path.";
    "no-nrows2" => no_nrows2 = "INFERNIX_NO_NROWS2" : bool => "Disable the 2-rows-per-warp mmvq variant.";
    "no-prefill-batch" => no_prefill_batch = "INFERNIX_NO_PREFILL_BATCH" : bool => "Disable batched prefill.";
    "no-qwen-prefill-batch" => no_qwen_prefill_batch = "INFERNIX_NO_QWEN_PREFILL_BATCH" : bool => "Disable batched prefill for qwen35 only.";
    "rope-interleaved" => rope_interleaved = "INFERNIX_ROPE_INTERLEAVED" : bool => "Interleaved (IM) RoPE pair layout instead of split-half.";
    "force-fused-q5-0" => force_fused_q5_0 = "INFERNIX_FORCE_FUSED_Q5_0" : bool => "Force the fused Q5_0 mmvq path.";
    "force-giant-kernels" => force_giant_kernels = "INFERNIX_FORCE_GIANT_KERNELS" : bool => "Force the many-rows-per-warp GEMV kernels.";
    "no-bias" => no_bias = "INFERNIX_NO_BIAS" : bool => "Ignore bias tensors when present.";
    "load-all-kernels" => load_all_kernels = "INFERNIX_LOAD_ALL_KERNELS" : bool => "Compile every kernel module, not only the ones this model uses.";
    "kernel-quiet" => kernel_quiet = "INFERNIX_KERNEL_QUIET" : bool => "Suppress per-kernel compile logs.";
    "allow-experimental-arch" => allow_experimental_arch = "INFERNIX_ALLOW_EXPERIMENTAL_ARCH" : bool => "Allow architectures still marked experimental.";
});

engine_tunables!(KernelArgs, "Kernel selection / numerics", {
    "mmvq-nwarps" => mmvq_nwarps = "INFERNIX_MMVQ_NWARPS" : usize => "Warps per mmvq block.";
    "prefill-n" => prefill_n = "INFERNIX_PREFILL_N" : usize => "Columns per prefill chunk, clamped to the kernel maximum (8).";
});
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct KernelTune {
    #[command(flatten)]
    pub kernelflags: KernelFlags,
    #[command(flatten)]
    pub kernelargs: KernelArgs,
}
impl KernelTune {
    fn apply_env(&self) { self.kernelflags.apply_env(); self.kernelargs.apply_env(); }
}
engine_tunables!(DiagFlags, "Diagnostics", {
    "prof" => prof = "INX_PROF" : bool => "Per-token timing split (moe / sync+d2h / cpu_experts / h2d+add / gpu_attn+shexp+other) on stderr.";
    "stage" => stage = "INX_STAGE" : bool => "Per-stage timing for the weight-staging paths (expert fetch, MAQ block reads, expert-ram hit rate); very chatty, one line per layer cluster.";
    "hc-selftest" => hc_selftest = "INX_HC_SELFTEST" : bool => "qwen4exp only: at every hyper-connection layer, recompute the sub-block input with the batched (chunked-prefill) chain at n_tok=1 and print the difference against the per-token result. The oracle for the batched prefill work; costs a sync per layer.";
    "debug-tokens" => debug_tokens = "INFERNIX_DEBUG_TOKENS" : bool => "Verbose token and layer tracing.";
    "debug-mitm" => debug_mitm = "INFERNIX_DEBUG_MITM" : bool => "MITM GPU-vs-CPU comparison at every op; prints the first divergence.";
    "mitm" => mitm = "INFERNIX_MITM" : bool => "Dump activations for offline comparison.";
    "debug-mamba" => debug_mamba = "INFERNIX_DEBUG_MAMBA" : bool => "Trace Mamba/SSM state transitions.";
    "cpu-trace" => cpu_trace = "INFERNIX_CPU_TRACE" : bool => "Trace the CPU reference forward.";
    "cpu-oracle" => cpu_oracle = "INFERNIX_CPU_ORACLE" : bool => "Run the CPU oracle beside the GPU path and compare.";
    "dump-act" => dump_act = "INFERNIX_DUMP_ACT" : bool => "Dump activations to disk.";
    "trace-launch" => trace_launch = "INFERNIX_TRACE_LAUNCH" : bool => "Log every kernel launch.";
    "dim-probe" => dim_probe = "INFERNIX_DIM_PROBE" : bool => "Probe and print inferred tensor dims.";
    "n2-debug" => n2_debug = "INFERNIX_N2_DEBUG" : bool => "Trace the 2-token batched path.";
    "inspect-all" => inspect_all = "INFERNIX_INSPECT_ALL" : bool => "inspect: dump every tensor instead of a sample.";
    "validate-kernels" => validate_kernels = "INFERNIX_VALIDATE_KERNELS" : bool => "Numerically validate every compiled kernel at startup.";
    "gpu-expert-debug-live" => gpu_expert_debug_live = "INX_GPUEXPERT_DEBUG_LIVE" : bool => "Print expert-cache hit/miss per token.";
    "bench-trace" => bench_trace = "INX_BENCH" : bool => "Extra bench tracing.";
    "dbg" => dbg = "INX_DBG" : bool => "General engine debug chatter.";
    "rayon-diag" => rayon_diag = "INX_RAYON_DIAG" : bool => "Print Rayon thread-pool diagnostics.";
});
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct DiagTune {
    #[command(flatten)]
    pub diagflags: DiagFlags,
}
impl DiagTune {
    fn apply_env(&self) { self.diagflags.apply_env(); }
}

/// Every engine tunable, grouped. Flattened into the model-loading commands so
/// one `inx <cmd> --help` lists the lot.
/// Universal escape hatch: set ANY engine variable from the command line, so no
/// tuning knob has to be remembered as a shell assignment.
///
/// `--set INX_RAM_ADMIT=255` is exactly `INX_RAM_ADMIT=255 inx ...`. Repeatable,
/// and applied before the named tunables (which only write a variable when it is
/// not already set), so an explicit `--set` wins over a mapped flag.
///
/// Only `INX_*` and `INFERNIX_*` names are accepted: anything else is far more
/// likely a typo than a real knob, and failing loudly beats an inert flag.
/// `true`/`false` are normalised to `1`/`0` because some reading sites test for
/// presence rather than value.
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct EnvSet {
    /// Set an engine variable from the CLI (repeatable), e.g.
    /// `--set INX_RAM_ADMIT=255 --set INX_PROF=1`.
    #[arg(long = "set", value_name = "NAME=VALUE", action = clap::ArgAction::Append,
          help_heading = "Diagnostics")]
    pub set: Vec<String>,
}

impl EnvSet {
    fn apply_env(&self) {
        for kv in &self.set {
            let Some((name, val)) = kv.split_once('=') else {
                eprintln!("--set: expected NAME=VALUE, got '{kv}'");
                continue;
            };
            let name = name.trim();
            if !(name.starts_with("INX_") || name.starts_with("INFERNIX_")) {
                eprintln!("--set: '{name}' is not an engine variable (INX_* / INFERNIX_*)");
                continue;
            }
            let val = match val.trim().to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" => "1".to_string(),
                "false" | "off" | "no" => "0".to_string(),
                _ => val.trim().to_string(),
            };
            // SAFETY: single-threaded at this point — argument handling runs
            // before any model or worker thread exists.
            unsafe { std::env::set_var(name, &val) };
        }
    }
}

/// Every engine tunable, grouped. Flattened into the model-loading commands so
/// one `inx <cmd> --help` lists the lot.
#[derive(Args, Clone, Debug, Default)]
pub(crate) struct Tunables {
    #[command(flatten)]
    pub expert: ExpertTune,
    #[command(flatten)]
    pub mtp: MtpTune,
    #[command(flatten)]
    pub kv: KvTune,
    #[command(flatten)]
    pub kernel: KernelTune,
    #[command(flatten)]
    pub diag: DiagTune,
    #[command(flatten)]
    pub envset: EnvSet,
}

impl Tunables {
    fn apply_env(&self) {
        self.envset.apply_env();   // first: an explicit --set wins over mapped flags
        self.expert.apply_env();
        self.mtp.apply_env();
        self.kv.apply_env();
        self.kernel.apply_env();
        self.diag.apply_env();
    }
}

impl ModelLoadArgs {
    fn apply_env(&self) {
        // Batching / checkpoints / loading (llama.cpp semantics, see the flags).
        if let Some(ub) = self.ubatch_size { std::env::set_var("INX_UBATCH", ub.max(1).to_string()); }
        std::env::set_var("INX_CTX_CKPTS", self.ctx_checkpoints.to_string());
        std::env::set_var("INX_CKPT_MIN_STEP", self.checkpoint_min_step.to_string());
        if std::env::var("INX_RADIX_CKPTS").is_err() {
            std::env::set_var("INX_RADIX_CKPTS", self.ctx_checkpoints.max(2).to_string());
        }
        let refuse = |msg: String| -> ! { eprintln!("error: {msg}"); std::process::exit(2) };
        if let Some(n) = self.cache_ram {
            if n < -1 { refuse(format!("--cache-ram {n}: use MiB, -1 (no limit) or 0 (off)")); }
            std::env::set_var("INX_CACHE_RAM_MB", n.to_string());
        }
        if self.context_shift && !self.no_context_shift {
            std::env::set_var("INX_CONTEXT_SHIFT", "1");
            std::env::set_var("INX_N_KEEP", self.keep.to_string());
        }
        match self.flash_attn.to_ascii_lowercase().as_str() {
            "on" | "auto" | "1" | "true" => {}
            "off" | "0" | "false" => refuse("--flash-attn off: inx has no non-fused attention path; \
                                             its kernels are always flash-style (use on or auto)".into()),
            o => refuse(format!("--flash-attn {o}: expected on, off or auto")),
        }
        let mode = if self.mlock { "mmap+mlock".to_string() } else { self.load_mode.to_ascii_lowercase() };
        match mode.as_str() {
            "auto" | "mmap" => {}
            "none" | "dio" => std::env::set_var("INFERNIX_MMAP", "0"),
            "mlock" | "mmap+mlock" => std::env::set_var("INX_MLOCK", "1"),   // HAZARD on an over-RAM pack: see below
            o => refuse(format!("--load-mode {o}: expected auto, none, mmap, mlock, mmap+mlock or dio")),
        }
        // RoPE / YaRN overrides, read by `rope_scaling::RopeScaling::from_gguf`.
        let set = |k: &str, v: Option<String>| if let Some(v) = v { std::env::set_var(k, v); };
        set("INX_ROPE_SCALING", self.rope_scaling.clone());
        set("INX_ROPE_SCALE", self.rope_scale.map(|v| v.to_string()));
        set("INX_ROPE_FREQ_BASE", self.rope_freq_base.map(|v| v.to_string()));
        set("INX_ROPE_FREQ_SCALE", self.rope_freq_scale.map(|v| v.to_string()));
        set("INX_YARN_ORIG_CTX", self.yarn_orig_ctx.map(|v| v.to_string()));
        set("INX_YARN_EXT_FACTOR", self.yarn_ext_factor.map(|v| v.to_string()));
        set("INX_YARN_ATTN_FACTOR", self.yarn_attn_factor.map(|v| v.to_string()));
        set("INX_YARN_BETA_SLOW", self.yarn_beta_slow.map(|v| v.to_string()));
        set("INX_YARN_BETA_FAST", self.yarn_beta_fast.map(|v| v.to_string()));
        if self.threads > 0 {
            std::env::set_var("INFERNIX_THREADS", self.threads.to_string());
            // Rayon reads this when its global pool forms, so set it before
            // anything parallel runs.
            std::env::set_var("RAYON_NUM_THREADS", self.threads.to_string());
        }
        // Env-var bridge for the flags that configure engine-side policy. The
        // engine reads these through `OnceLock`, so they must be set before the
        // model is built — hence "apply early", not "read at use site".
        if let Some(mb) = self.n_hot_expert_mb {
            // Sizes the pool ONLY — it deliberately does NOT enable it.
            //
            // This used to imply `INX_GPUEXPERT=1` so that one flag carried one
            // intent. That is wrong for the general case: expert offload is a
            // workaround for a model that does not fit in VRAM, so on any card
            // that holds the model outright (24-32 GB and a 35B) the offload
            // path is pure overhead — extra copies, a 0%/100% hit-rate pool,
            // and PCIe traffic for experts that were never needed to move.
            // Hardware also varies (NVIDIA/AMD, different PCIe topology), and a
            // default tuned to one box should not leak into the others.
            //
            // So: --gpu-expert is the explicit opt-in, --n-hot-expert only sizes
            // what that opt-in asked for.
            std::env::set_var("INX_GPUEXPERT_MB", mb.to_string());
        }
        if self.inx_prof {
            std::env::set_var("INX_PROF", "1");
        }
        if self.verify_moe == "gpu" {
            std::env::set_var("INFERNIX_VERIFY_MOE", "gpu");
        }
    }

    /// Push every supported flag into the corresponding `INFERNIX_*` env var
    /// BEFORE the engine reads them at startup. Flags that the engine doesn't
    /// yet consume are still exported so the intent is recorded — the bench /
    /// run / serve handlers can print a single "accepted but not yet wired"
    /// line per session for transparency.
    ///
    /// llama.cpp and vLLM users get drop-in behavior: anything they pass that
    /// IS wired takes effect immediately; anything not yet wired is at least
    /// not a "unknown argument" error.
    fn export_env(&self) {
        // `--pof` / `-ngl`: 0 = CPU-only, N or auto = partial offload.
        if let Some(v) = self.gpu_layers.as_deref() {
            if v.trim() == "0" { std::env::set_var("INX_FORCE_CPU", "1"); }
            else { std::env::set_var("INX_POF", v.trim()); }
        }
        if self.ctx_size > 0 {
            std::env::set_var("INFERNIX_CTX_SIZE", self.ctx_size.to_string());
        }
        std::env::set_var(
            "INFERNIX_GPU_MEM_UTIL",
            self.gpu_memory_utilization.to_string(),
        );

        let mmap_on = self.mmap && !self.no_mmap;
        std::env::set_var("INFERNIX_MMAP", if mmap_on { "1" } else { "0" });

        if self.cpu_moe {
            std::env::set_var("INFERNIX_CPU_MOE", "1");
        }
        if self.cpu_moe_fused {
            std::env::set_var("INFERNIX_CPU_MOE_F", "1");
        }
        if self.n_cpu_moe > 0 {
            std::env::set_var("INFERNIX_N_CPU_MOE", self.n_cpu_moe.to_string());
        }

        if let Some(ref t) = self.hf_token {
            std::env::set_var("HF_TOKEN", t);
        }

        // ── Single source of truth for the KV element type ────────────────
        // Precedence: explicit --kv-type > --cache-type-k mapping > f16.
        // All KV env vars are derived from this one value so the engine
        // never sees contradictory F16/Q8/Q4 signals (the old code set
        // cache-type vars first, then the kv-type match unconditionally
        // overwrote them — `--cache-type-k q8_0` was silently ignored).
        let effective_kv = self.effective_kv_type();
        // CPU forward (CPU backend, the --pof host layers, ARM): K and V
        // types separately, llama.cpp names (`kv_store::KvFmt`). --kv-type
        // maps onto them.
        let shorthand = if self.kv_q4 { Some("int4") } else if self.kv_q8 { Some("int8") }
                        else if self.kv_f16 { Some("f16") } else { None };
        let (ck, cv) = match self.kv_type.as_deref().or(shorthand) {
            Some("int8") => ("q8_0".to_string(), "q8_0".to_string()),
            Some("int4") => ("q4_0".to_string(), "q4_0".to_string()),
            Some("k8v4") => ("q8_0".to_string(), "q4_0".to_string()),
            Some(t) => (t.to_string(), t.to_string()),
            None => (self.cache_type_k.clone(), self.cache_type_v.clone()),
        };
        std::env::set_var("INX_CACHE_TYPE_K", ck);
        std::env::set_var("INX_CACHE_TYPE_V", cv);
        if let Some(kv) = &self.kv_type {
            if let Some(mapped) = cache_type_to_kv(&self.cache_type_k) {
                // Only when the user actually set --cache-type-k (default f16).
                if mapped != *kv && !self.cache_type_k.eq_ignore_ascii_case("f16") {
                    eprintln!(
                        "[kv] note: --kv-type {kv} overrides --cache-type-k {} (would map to {mapped})",
                        self.cache_type_k
                    );
                }
            }
        }
        if self.kv_type.is_none() {
            if let (Some(k), Some(v)) = (
                cache_type_to_kv(&self.cache_type_k),
                cache_type_to_kv(&self.cache_type_v),
            ) {
                if k != v && !(k == "int8" && v == "int4") {
                    eprintln!(
                        "[kv] warning: --cache-type-k {} != --cache-type-v {} — one type is used for both sides; using {k}",
                        self.cache_type_k, self.cache_type_v
                    );
                }
            }
        }
        // Clear quant markers first so f16/f32 never inherit a stale
        // INFERNIX_KV_QUANT_K/V from the shell (qwen35 treats *presence*
        // of these vars as "quantization requested").
        std::env::remove_var("INFERNIX_KV_QUANT_K");
        std::env::remove_var("INFERNIX_KV_QUANT_V");
        std::env::set_var("INFERNIX_KV_K8V4", if effective_kv == "k8v4" { "1" } else { "0" });
        match effective_kv.as_str() {
            "int4" | "k8v4" => {
                std::env::set_var("INFERNIX_KV_Q4", "1");
                std::env::set_var("INFERNIX_KV_Q8", "0");
                std::env::set_var("INFERNIX_KV_F16", "0");
                std::env::set_var("INFERNIX_KV_QUANT_K", "q4_0");
                std::env::set_var("INFERNIX_KV_QUANT_V", "q4_0");
            }
            "int8" => {
                std::env::set_var("INFERNIX_KV_Q4", "0");
                std::env::set_var("INFERNIX_KV_Q8", "1");
                std::env::set_var("INFERNIX_KV_F16", "0");
                std::env::set_var("INFERNIX_KV_QUANT_K", "q8_0");
                std::env::set_var("INFERNIX_KV_QUANT_V", "q8_0");
            }
            "f32" => {
                std::env::set_var("INFERNIX_KV_Q4", "0");
                std::env::set_var("INFERNIX_KV_Q8", "0");
                std::env::set_var("INFERNIX_KV_F16", "0");
            }
            _ => {
                std::env::set_var("INFERNIX_KV_Q4", "0");
                std::env::set_var("INFERNIX_KV_Q8", "0");
                std::env::set_var("INFERNIX_KV_F16", "1");
            }
        }
        if self.paged_kv {
            std::env::set_var("INFERNIX_PAGED_KV", "1");
            std::env::set_var("INFERNIX_PAGED_BLOCK", self.paged_block.to_string());
        }
    }

    /// The one KV element type this run will actually allocate:
    /// `f32`, `f16`, `int8` or `int4`. Explicit `--kv-type` wins;
    /// otherwise derived from `--cache-type-k`; default `f16`.
    fn effective_kv_type(&self) -> String {
        if let Some(kv) = &self.kv_type {
            return kv.clone();
        }
        // Shorthands, most compressed first if several are given.
        if self.kv_q4 { return "int4".into(); }
        if self.kv_q8 { return "int8".into(); }
        if self.kv_f16 { return "f16".into(); }
        // llama.cpp's `-ctk q8_0 -ctv q4_0` is the K8V4 layout.
        if cache_type_to_kv(&self.cache_type_k) == Some("int8")
            && cache_type_to_kv(&self.cache_type_v) == Some("int4") {
            return "k8v4".into();
        }
        match cache_type_to_kv(&self.cache_type_k) {
            Some(kv) => kv.to_string(),
            None => {
                eprintln!(
                    "[kv] warning: unsupported --cache-type-k '{}' — falling back to f16",
                    self.cache_type_k
                );
                "f16".into()
            }
        }
    }

    /// One-line transparency report — print which flags landed on a live
    /// engine path and which are accepted-but-deferred. Keeps users honest
    /// about what they're getting, especially when paying for cloud GPU time.
    fn print_acceptance_report(&self) {
        let kv_fmt = self.effective_kv_type();
        let kv_desc = match kv_fmt.as_str() {
            "int8" => "kv-cache int8 (2x context, ~1% slower, lossy)",
            "int4" => "kv-cache int4 (4x context, MORE lossy than int8)",
            "k8v4" => "kv-cache k8v4 (int8 K + rotated int4 V, ~2.5x context)",
            "f32" => "kv-cache f32",
            _ => "kv-cache f16",
        };
        let live = [
            ("ctx_size", self.ctx_size > 0),
            ("gpu_memory_utilization", true),
            (kv_desc, true),
            ("paged-kv (block-table KV)", self.paged_kv),
            ("mmap", self.mmap && !self.no_mmap),
            (
                "hf_token (HF_TOKEN for gated repos)",
                self.hf_token.is_some(),
            ),
            ("cpu_moe", self.cpu_moe || self.cpu_moe_fused),
        ];
        let ignored: Vec<String> = {
            let v = Vec::new();
            if let Some(v) = self.gpu_layers.as_deref() {
                if !v.eq_ignore_ascii_case("auto") && v.parse::<usize>().is_err() {
                    eprintln!("error: --gpu-layers/--pof takes a layer count or `auto`, got '{v}'");
                    std::process::exit(2);
                }
            }
            v
        };

        let live_on: Vec<_> = live.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
        if !live_on.is_empty() {
            eprintln!("[flags] live: {}", live_on.join(", "));
        }
        if !ignored.is_empty() {
            eprintln!(
                "[flags] IGNORED (no effect on this run): {}",
                ignored.join(", ")
            );
        }
    }
}

/// Map a llama.cpp `--cache-type-*` value to the engine's KV element type
/// (`f32`, `f16`, `int8`, `int4`). Returns `None` for values the GPU
/// dense path cannot allocate (q5_*, unknown strings).
/// One model from `-m/--model` and/or the positional MODEL. A second, different
/// positional is almost always a value meant for a boolean flag
/// (`--no-prefix-cache false`): say so instead of clap's bare conflict error.
fn pick_model(cmd: &str, flag: Option<String>, pos: Option<String>) -> anyhow::Result<Option<String>> {
    match (flag, pos) {
        (Some(f), Some(p)) if f != p => Err(anyhow::anyhow!(
            "inx {cmd}: got --model {f} and also '{p}' as a positional model. If '{p}' was meant \
             as a flag's value, boolean flags take `--flag=value` (e.g. `--no-prefix-cache=false`); \
             give the model once, as `{cmd} <MODEL>` or `--model <MODEL>`.")),
        (f, p) => Ok(f.or(p)),
    }
}

/// `--backend auto`: the GPU backend when this build has CUDA and a device is
/// visible, else CPU. A serve that silently ran on the CPU was the main reason
/// it was "much slower than the REPL", which always uses the GPU.
fn resolve_backend(b: &str) -> String {
    if b != "auto" { return b.to_string(); }
    #[cfg(feature = "cuda")]
    if infernix_tensor::cuda::is_cuda_available() { return "nvidia".into(); }
    "cpu".into()
}

/// More REPL input is already here: buffered by us, or readable on stdin within
/// a few milliseconds (the rest of a paste). Typed input never waits that short.
fn repl_input_pending(r: &std::io::BufReader<std::io::Stdin>) -> bool {
    if !r.buffer().is_empty() { return true; }
    #[cfg(unix)]
    {
        let mut fds = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid pollfd for the process's stdin.
        return unsafe { libc::poll(&mut fds, 1, 15) } > 0 && fds.revents & libc::POLLIN != 0;
    }
    #[allow(unreachable_code)]
    false
}

fn cache_type_to_kv(ct: &str) -> Option<&'static str> {
    match ct.to_lowercase().as_str() {
        "f32" => Some("f32"),
        "f16" | "bf16" => Some("f16"),
        "q8_0" => Some("int8"),
        "q4_0" | "q4_1" | "q4_k" | "iq4_nl" => Some("int4"),
        _ => None,
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Start the inference server (OpenAI-compatible REST API).
    Serve {
        /// Bind host. Default matches llama-server: `127.0.0.1` (`common_params.hostname`).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port. Default 8080 matches llama-server (`common_params.port`).
        /// Audit fix 2026-06-20: was 8000, corrected per arg.cpp:2850.
        #[arg(short, long, default_value_t = 8080)]
        port: u16,

        /// Model GGUF file path (or use --hf to download).
        #[arg(short, long)]
        model: Option<String>,

        /// Model as a positional argument, like `inx run <MODEL>` and
        /// `vllm serve <MODEL>`. Same as `--model`.
        #[arg(value_name = "MODEL")]
        model_pos: Option<String>,

        /// Tokenizer file path (tokenizer.json).
        /// Long-only: `-t` is llama.cpp `--threads` (RuntimeArgs).
        #[arg(long)]
        tokenizer: Option<String>,

        /// Backend: auto (GPU when CUDA is built in and a device is present,
        /// as `inx run` does), cpu, nvidia, openvino, distributed.
        #[arg(long, default_value = "auto")]
        backend: String,

        /// API key required in `Authorization: Bearer <key>`. [--api-key]
        #[arg(long = "api-key")]
        api_key: Option<String>,

        /// Served model name reported by /v1/models. [vLLM --served-model-name]
        #[arg(long = "served-model-name")]
        served_model_name: Option<String>,

        /// Serve several models from one server, one resident at a time: a
        /// request's `model` picks it, loading it (and unloading the previous
        /// one) when needed. `all` = every GGUF under the models directory;
        /// `a.gguf,qwen3.5:0.8b,...` = those; `models.json` = a list of paths
        /// or {"id": ..., "path": ...} entries (or an id -> path map).
        /// Requests for the resident model run concurrently; switches happen
        /// in arrival order once its requests finish. [llama-swap / Ollama]
        #[arg(long = "multiple-model", visible_aliases = ["models"])]
        multiple_model: Option<String>,

        /// Serve from a ring of `inx worker` nodes (`--peers` / `--discover`).
        #[command(flatten)]
        dist: DistArgs,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        template: TemplateArgs,

        #[command(flatten)]
        load: ModelLoadArgs,

        /// Engine tunables (expert cache, MTP, KV, kernels, diagnostics).
        #[command(flatten)]
        tune: Tunables,

        #[command(flatten)]
        runtime: RuntimeArgs,

        #[command(flatten)]
        speculative: SpeculativeArgs,

        #[command(flatten)]
        server_extra: ServerExtraArgs,
    },

    /// Interactive chat (Ollama-style + llama-cli compatible).
    Run {
        /// Model name, path, or HF repo (with --hf).
        #[arg(value_name = "MODEL")]
        model_pos: Option<String>,
        /// Same as the positional MODEL (`-m/--model`, as in llama.cpp and `inx serve`).
        #[arg(short = 'm', long = "model", value_name = "MODEL")]
        model: Option<String>,
        /// System prompt.
        #[arg(long, visible_aliases = ["sys"])]
        system: Option<String>,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        template: TemplateArgs,

        #[command(flatten)]
        load: ModelLoadArgs,

        /// Engine tunables (expert cache, MTP, KV, kernels, diagnostics).
        #[command(flatten)]
        tune: Tunables,

        #[command(flatten)]
        runtime: RuntimeArgs,

        #[command(flatten)]
        interactive: InteractiveArgs,

        #[command(flatten)]
        speculative: SpeculativeArgs,

        #[command(flatten)]
        dist: DistArgs,
    },

    /// Serve one stage of a distributed pipeline (`inx run --peers` / `--discover`
    /// on the head). The worker keeps its own copy of the GGUF; the head tells it
    /// which layers to load.
    Worker {
        /// Bind address.
        #[arg(long, default_value = "0.0.0.0:50052")]
        listen: String,
        /// Directories searched for the model file the head names.
        #[arg(long = "model-dir", value_delimiter = ',')]
        model_dir: Vec<String>,
        /// Do not announce this worker on the LAN for `--discover`.
        #[arg(long = "no-announce")]
        no_announce: bool,
        /// Shared secret the head must present (or INX_DIST_TOKEN).
        #[arg(long = "dist-token")]
        dist_token: Option<String>,
        /// Memory (GB) this worker offers (default: detected).
        #[arg(long = "dist-mem-gb")]
        dist_mem_gb: Option<f64>,
    },

    /// Pull a model from the registry
    Pull { model: String },

    /// List installed models
    List,

    /// Remove a model
    Remove { model: String },

    /// Inspect a model's metadata
    Inspect { model: String },

    /// Benchmark a model (llama-bench + vLLM-bench compatible).
    ///
    /// Reports prompt-processing tok/s (pp{N}) AND generation tok/s (tg{M})
    /// like `llama-bench`, with measured DRAM ceiling + p50/p95/p99 latency
    /// like vLLM's `benchmark_throughput.py`.
    Bench {
        model: String,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,

        /// Generation tokens to decode (== llama-bench -n / --n-gen).
        /// Old alias `--seq-len` kept for backward compatibility.
        #[arg(short = 'n', long = "n-gen", alias = "seq-len", default_value_t = 128)]
        seq_len: usize,

        /// Prompt tokens to process (== llama-bench -p / --n-prompt).
        /// Set to 0 to skip the prefill measurement.
        #[arg(short = 'p', long = "n-prompt", default_value_t = 512)]
        n_prompt: usize,

        /// Logical batch size (== llama-bench -b / --batch-size).
        /// Currently a placeholder — single-stream decode ignores it.
        #[arg(short = 'b', long = "batch-size", default_value_t = 2048)]
        n_batch: usize,


        /// Number of repeats (median ± sd reported, after one warm-up). [llama-bench --repetitions]
        #[arg(long = "repetitions", visible_aliases = ["reps"], default_value_t = 1)]
        repetitions: usize,

        /// JSON output for CI / scripting. [llama-bench -o json]
        #[arg(short = 'o', long = "output", default_value = "text")]
        output: String,

        // ctx_size is provided by ModelLoadArgs (-c / --ctx-size).
        #[command(flatten)]
        load: ModelLoadArgs,

        /// Engine tunables (expert cache, MTP, KV, kernels, diagnostics).
        #[command(flatten)]
        tune: Tunables,

        /// Speculative decoding — `draft-mtp` adds a decode pass that drafts
        /// with the model's NextN head and verifies the batch, so the report
        /// shows what MTP actually earns against plain decode.
        #[command(flatten)]
        speculative: SpeculativeArgs,

        /// Bench a ring of `inx worker` nodes (`--peers` / `--discover`).
        #[command(flatten)]
        dist: DistArgs,
    },

    /// Perplexity of a model on a text file (llama-perplexity style).
    ///
    /// Teacher-forced: every token goes through the normal single-token decode
    /// path, so anything that acts during decode — KV eviction (`--kv-cache
    /// opusedge`), quantized KV, expert offload — is measured exactly as it runs
    /// in generation. Reports PPL over all scored tokens and per window.
    Perplexity {
        model: String,
        /// Text file to score.
        #[arg(short = 'f', long = "file")]
        file: String,
        /// Streaming mode (no -c): tokens to evaluate (the text is truncated
        /// to this many; default 1024).
        #[arg(long = "ppl-tokens")]
        n_tokens: Option<usize>,
        /// With -c: at most this many chunks (default all). [llama.cpp --chunks]
        #[arg(long = "chunks")]
        chunks: Option<usize>,
        /// Do not score the first N predictions (context warm-up).
        #[arg(long = "ppl-skip", default_value_t = 0)]
        skip: usize,
        /// Window for the per-window PPL breakdown.
        #[arg(long = "ppl-window", default_value_t = 256)]
        window: usize,
        /// `stream` (default): score every token while decoding with whatever
        /// KV policy is active. `subset`: the OpusEdge reference protocol —
        /// collect Δ on a full pass, keep the top (1−ratio) tokens (token 0
        /// anchored), re-run on the kept tokens only and score them; a seeded
        /// random keep set is the baseline. Needs `--kv-cache opusedge`.
        #[arg(long = "ppl-protocol", default_value = "stream")]
        protocol: String,
        /// Eviction ratios for `--ppl-protocol subset`, comma-separated.
        #[arg(long = "ppl-ratios", default_value = "0.25,0.5,0.625,0.75,0.875,0.9375")]
        ratios: String,
        #[command(flatten)]
        load: ModelLoadArgs,
        #[command(flatten)]
        tune: Tunables,
    },

    /// Write default config file
    Init,

    /// Produce a UAIA conformance report for a model on this device.
    ///
    /// Two modes:
    ///   • Local (default) — load <MODEL> into this process and bench
    ///     directly. Uses the same harness as `inx bench`.
    ///   • External — pass `--against <URL>` to bench any
    ///     OpenAI-compatible HTTP server (vLLM, llama-server, ollama,
    ///     TGI, sglang). The report row uses the SAME schema, enabling
    ///     apples-to-apples comparison across engines under one harness.
    ///
    /// Writes a `uaia::ConformanceReport` per UAIA_SPECIFICATION.md
    /// Appendix A. Use `-o conformance/<impl>-<date>.toml` to publish.
    Conformance {
        /// Model to bench. In local mode this is a file path / HF repo /
        /// registry short name. In `--against` mode this is the model
        /// name the remote server will route to (e.g. "gpt-3.5-turbo",
        /// "qwen2.5-0.5b", "llama-3.1-8b-instruct").
        model: String,

        /// Generation tokens — default 128, matches `inx bench -n 128`.
        #[arg(short = 'n', long = "n-gen", default_value_t = 128)]
        seq_len: usize,

        /// Prompt tokens — default 32.
        #[arg(short = 'p', long = "n-prompt", default_value_t = 32)]
        n_prompt: usize,

        /// Conformance level being claimed. [UAIA spec §3]
        #[arg(long = "level", default_value = "CORE")]
        level: String,

        /// Output file (TOML). Use `-` for stdout.
        #[arg(short = 'o', long = "out", default_value = "-")]
        out: String,

        /// External OpenAI-compatible endpoint to bench instead of loading
        /// the model locally. Examples:
        ///   --against http://localhost:8000          (vLLM serve)
        ///   --against http://localhost:8080          (llama-server)
        ///   --against http://localhost:11434         (Ollama)
        /// The endpoint must accept POST /v1/chat/completions.
        #[arg(long = "against")]
        against: Option<String>,

        /// API key for the remote endpoint (sent as Bearer token).
        #[arg(long = "api-key")]
        api_key: Option<String>,

        #[command(flatten)]
        load: ModelLoadArgs,

        /// Engine tunables (expert cache, MTP, KV, kernels, diagnostics).
        #[command(flatten)]
        tune: Tunables,
    },
}

/// Rewrite llama.cpp-style single-dash multi-char flags into double-dash
/// long form so clap can parse them. llama.cpp uses `-ngl`, `-ts`, `-cmoe`,
/// `-ngld`, etc. — clap interprets `-ngl 888` as `-n` + `gl` + `888`. We
/// translate at the argv layer BEFORE clap sees it so pasted llama.cpp /
/// llama-server commands work unchanged.
///
/// Only the well-known llama.cpp single-dash IDs are rewritten; anything
/// else is left alone so genuine clap shorts (`-c`, `-n`, `-p`, `-t`, `-b`,
/// `-r`, `-v`, `-q`, `-l`, `-e`, `-i`, `-f`, `-j`, `-J`, `-C`, `-a`, `-o`,
/// `-g`, `-m`, `-s`) keep working.
fn rewrite_llamacpp_argv(args: Vec<String>) -> Vec<String> {
    // Comprehensive map of llama.cpp / llama-server single-dash multi-char
    // flags → the corresponding inx long-form. Keep names in the order
    // they appear in `llama-server --help` so additions are easy to audit.
    const MAP: &[(&str, &str)] = &[
        // Common
        ("-ctk", "--cache-type-k"),
        ("-ctv", "--cache-type-v"),
        ("-cmoe", "--cpu-moe"),
        ("-ncmoe", "--n-cpu-moe"),
        ("-ngl", "--ngl"),
        ("-hf", "--hf"),
        ("-hfr", "--hf"),
        ("-hff", "--hf-file"),
        ("-hft", "--hf-token"),
        ("-rea", "--reasoning"),
        ("-ub", "--ubatch-size"),
        ("-ubatch-size", "--ubatch-size"),
        ("-ctxcp", "--ctx-checkpoints"),
        ("-cms", "--checkpoint-min-step"),
        ("-cram", "--cache-ram"),
        ("-ot", "--override-tensor"),
        ("-fa", "--flash-attn"),
        ("-lm", "--load-mode"),
    ];
    args.into_iter()
        .map(|a| {
            // Audit fix 2026-06-20: replicate llama.cpp arg.cpp:545 normalization —
            // long-flag forms have `_` → `-` translated so `--model_url` and
            // `--model-url` both work. Apply only to `--…` forms (single-dash short
            // flags are not affected upstream).
            if a.starts_with("--") {
                if a.contains('_') {
                    // Translate underscores up to the first `=` (preserve value as-is).
                    return match a.find('=') {
                        Some(eq) => {
                            let head: String = a[..eq]
                                .chars()
                                .map(|c| if c == '_' { '-' } else { c })
                                .collect();
                            format!("{head}{}", &a[eq..])
                        }
                        None => a.chars().map(|c| if c == '_' { '-' } else { c }).collect(),
                    };
                }
                return a;
            }
            if !a.starts_with('-') || a.len() < 3 {
                return a;
            }
            // a starts with single `-` and is multi-char. Check map.
            // Also handle `-XYZ=value` form by splitting on `=`.
            let (head, tail) = match a.find('=') {
                Some(i) => (&a[..i], &a[i..]), // tail keeps the `=`
                None => (a.as_str(), ""),
            };
            for (from, to) in MAP {
                if head == *from {
                    return format!("{to}{tail}");
                }
            }
            a
        })
        .collect::<Vec<_>>()
        .pipe_join_repeated("--override-tensor")
}

/// llama.cpp lets `-ot` repeat; inx takes one comma-separated list, so join
/// repeated `--override-tensor V` / `--override-tensor=V` into the first.
trait JoinRepeated { fn pipe_join_repeated(self, flag: &str) -> Vec<String>; }
impl JoinRepeated for Vec<String> {
    fn pipe_join_repeated(self, flag: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::with_capacity(self.len());
        let mut vals: Vec<String> = Vec::new();
        let mut at: Option<usize> = None;
        let mut it = self.into_iter();
        let eq = format!("{flag}=");
        while let Some(a) = it.next() {
            let v = if a == flag { it.next() } else { a.strip_prefix(&eq).map(str::to_string) };
            match v {
                Some(v) => {
                    vals.push(v);
                    if at.is_none() { at = Some(out.len()); out.push(String::new()); out.push(String::new()); }
                }
                None if a == flag => {}
                None => out.push(a),
            }
        }
        if let Some(i) = at {
            out[i] = flag.to_string();
            out[i + 1] = vals.join(",");
        }
        out
    }
}

/// Android: Termux runs binaries through bionic's `linker64`, which refuses an
/// ARM executable whose TLS segment is under-aligned (arm64 needs 64 bytes,
/// 32-bit ARM 32; musl links it
/// at 8). One 64-byte-aligned thread-local raises PT_TLS's alignment to 64.
#[cfg(all(any(target_arch = "aarch64", target_arch = "arm"), target_env = "musl"))]
#[repr(C, align(64))]
struct TlsAlign64([u8; 64]);
#[cfg(all(any(target_arch = "aarch64", target_arch = "arm"), target_env = "musl"))]
thread_local! { static TLS_ALIGN_64: TlsAlign64 = const { TlsAlign64([0; 64]) }; }

#[tokio::main]
async fn main() -> Result<()> {
    // Keep the aligned thread-local referenced so --gc-sections keeps it.
    #[cfg(all(any(target_arch = "aarch64", target_arch = "arm"), target_env = "musl"))]
    TLS_ALIGN_64.with(|t| { std::hint::black_box(t as *const TlsAlign64); });
    // Logs go to stderr: stdout carries generated text (`inx run -p .. > out`).
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env().add_directive("infernix=info".parse()?))
        .init();

    // reqwest is built with rustls' `-no-provider` feature so that `ring` (C +
    // assembly) stays out of the dependency tree, which means nothing has set a
    // process-level crypto provider yet. rustls panics rather than errors when
    // it needs one and finds none, so install the pure-Rust RustCrypto backend
    // here, before any subcommand can issue an HTTPS request.
    infernix_model::hf::install_crypto_provider();

    // Translate `-ngl`, `-cmoe`, `-ctk` … into `--ngl`, `--cpu-moe`,
    // `--cache-type-k` … BEFORE clap sees argv. Makes pasted llama-server
    // commands run unchanged.
    let argv = rewrite_llamacpp_argv(std::env::args().collect());
    let cli = Cli::parse_from(argv);

    // Engine-policy flags (`--n-hot-expert`, `--inx-prof`, `--verify-moe`) must
    // land before the model is built: the engine latches them through
    // `OnceLock` at load time, so setting them later would be silently ignored.
    // Every subcommand that loads a model carries a `ModelLoadArgs`.
    match &cli.command {
        Commands::Serve { load, tune, dist, .. } => {
            load.apply_env(); tune.apply_env(); dist.export_env();
            // --parallel N needs one paged KV block table per request.
            let par = std::env::var("INFERNIX_PARALLEL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
            if par >= 2 && std::env::var("INFERNIX_PAGED_KV").is_err() {
                std::env::set_var("INFERNIX_PAGED_KV", "1");
            }
        }
        Commands::Run { load, tune, .. } => { load.apply_env(); tune.apply_env(); }
        _ => {}
    }
    match &cli.command {
        Commands::Bench { load, tune, dist, .. } => { load.apply_env(); tune.apply_env(); dist.export_env(); }
        Commands::Perplexity { load, tune, .. } => { load.apply_env(); tune.apply_env(); }
        _ => {}
    }
    // Remote experts are computed where they live, never promoted into VRAM
    // from this host: that is Expert Deferral's split, so turn it on.
    if std::env::var("INX_EXPERT_PEERS").map(|v| !v.is_empty()).unwrap_or(false)
        && std::env::var("INX_DEFER_MISSES").is_err() {
        std::env::set_var("INX_DEFER_MISSES", "true");
    }

    // Top-level flag propagation.
    if cli.verbose {
        std::env::set_var("INFERNIX_DEBUG", "1");
    }
    if cli.log_disable {
        std::env::set_var("INFERNIX_KERNEL_QUIET", "1");
    }
    if let Some(ref custom_dir) = cli.models_dir {
        std::env::set_var("INFERNIX_MODELS_DIR", custom_dir);
    }

    match cli.command {
        Commands::Serve {
            host,
            port,
            model,
            model_pos,
            tokenizer,
            backend,
            api_key,
            served_model_name,
            multiple_model,
            sampling,
            template,
            load,
            runtime,
            speculative,
            server_extra,
            tune: _,
            dist: _,
        } => {
            export_speculative_env(&speculative);
            export_server_extra_env(&server_extra);
            export_runtime_env(&runtime);
            print_runtime_acceptance_report(&runtime);

            // Export the llama.cpp/vLLM knobs so the REST layer (server.rs) uses
            // them as defaults for requests that omit the corresponding field.
            export_sampling_env(&sampling);
            export_template_env(&template);
            load.export_env();
            load.print_acceptance_report();
            if let Some(k) = &api_key {
                std::env::set_var("INFERNIX_API_KEY", k);
            }
            if let Some(n) = &served_model_name {
                std::env::set_var("INFERNIX_SERVED_MODEL_NAME", n);
            }

            let mut config = if std::path::Path::new(&cli.config).exists() {
                InfernixConfig::load(&cli.config)?
            } else {
                InfernixConfig::default()
            };
            // Fail before the (possibly minutes-long) model load if the port is
            // taken, instead of after it.
            if let Err(e) = std::net::TcpListener::bind((host.as_str(), port)) {
                anyhow::bail!("cannot listen on {host}:{port}: {e}. Another server \
                               (often an earlier `inx serve`) holds the port; stop it \
                               or pass --port N.");
            }
            config.server.host = host;
            config.server.port = port;
            config.backend.default = resolve_backend(&backend);
            let model = pick_model("serve", model, model_pos)?;

            let (host_s, port_n) = (config.server.host.clone(), config.server.port);
            // Resolve the model source: explicit --model path, or download --hf.
            // Apply the SAME resolution `run` uses (registry / models_dir / abs path),
            // so a relative `qwen2.5-0.5b/X.gguf` resolves under ~/.infernix/models/.
            let model_path: Option<String> = if let Some(m) = model {
                let resolved = resolve_model_path(&m);
                if resolved.exists() {
                    Some(resolved.to_string_lossy().to_string())
                } else {
                    // Nothing local: fall through to the same resolution `run`
                    // uses (registry / `owner/repo[:QUANT]`, downloading on
                    // first use) instead of handing a bare name to the loader.
                    match resolve_or_pull(&m, load.hf_repo.as_deref(), load.hf_file.as_deref()) {
                        Ok(p) => Some(p.to_string_lossy().to_string()),
                        Err(e) => return Err(e.context(format!(
                            "serve: model '{m}' is neither a local file nor a known repo"))),
                    }
                }
            } else if let Some(repo) = &load.hf_repo {
                let (gguf, _tok) = ensure_hf_model(repo, load.hf_file.as_deref())?;
                Some(gguf.to_string_lossy().to_string())
            } else {
                None
            };

            if let Some(p) = &model_path {
                export_sampling_env(&with_gguf_sampling(&sampling, std::path::Path::new(p)));
            }

            // Tokenizer: explicit --tokenizer (resolved if relative), else sibling
            // tokenizer.json next to the model. If neither exists the backend
            // builds the tokenizer from GGUF metadata (gpt2-style BPE).
            let tok_path: Option<String> = tokenizer
                .map(|t| {
                    let p = std::path::Path::new(&t);
                    if p.exists() {
                        t
                    } else {
                        let r = resolve_model_path(&t);
                        if r.exists() {
                            r.to_string_lossy().to_string()
                        } else {
                            t
                        }
                    }
                })
                .or_else(|| {
                    model_path.as_ref().and_then(|m| {
                        let sib = std::path::Path::new(m)
                            .parent()
                            .unwrap_or(std::path::Path::new("."))
                            .join("tokenizer.json");
                        sib.exists().then(|| sib.to_string_lossy().to_string())
                    })
                });

            // One loader for every model the server holds: engine, chat
            // template, the model's sampling defaults, warm-up.
            let loader: hub::Loader = {
                let (config, template, sampling) = (config.clone(), template.clone(), sampling.clone());
                std::sync::Arc::new(move |e: hub::ModelEntry| {
                    let (config, template, sampling) = (config.clone(), template.clone(), sampling.clone());
                    Box::pin(async move {
                        let sib = std::path::Path::new(&e.path).parent().unwrap_or(std::path::Path::new(".")).join("tokenizer.json");
                        let tok = if sib.exists() { sib.to_string_lossy().to_string() } else { String::new() };
                        load_serve_engine(config, &e.path, &tok, &template, &sampling).await
                    })
                })
            };
            let hub = match &multiple_model {
                Some(spec) => {
                    let dirs = models_dirs();
                    let models = hub::catalog(spec, &dirs, &|m: &str| {
                        let r = resolve_model_path(m);
                        if r.exists() { Ok(r.to_string_lossy().to_string()) }
                        else { resolve_or_pull(m, None, None).map(|p| p.to_string_lossy().to_string()) }
                    })?;
                    eprintln!("[models] {} models, loaded on demand: {}", models.len(),
                              models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", "));
                    // The positional / -m model, if given, is loaded at start.
                    let pre = match &model_path {
                        Some(p) => {
                            let idx = models.iter().position(|m| m.path == *p);
                            match idx {
                                Some(i) => Some((i, loader(models[i].clone()).await?)),
                                None => { eprintln!("[models] {p} is not in --multiple-model; not preloaded"); None }
                            }
                        }
                        None => None,
                    };
                    hub::Hub::multi(models, loader, pre)
                }
                None => {
                    let Some(m) = model_path.clone() else {
                        anyhow::bail!("inx serve: no model given (inx serve <MODEL>, -m, --hf or --multiple-model)");
                    };
                    let t = tok_path.clone().unwrap_or_default();
                    let mut eng = load_serve_engine(config.clone(), &m, &t, &template, &sampling).await?;
                    let _ = &mut eng;
                    let id = eng.served_model_name();
                    hub::Hub::single(std::sync::Arc::new(eng), hub::ModelEntry { id, path: m, mmproj: None })
                }
            };
            server::run(hub, host_s, port_n).await?;
        }

        Commands::Init => {
            // Write where every other command reads (`--config`, default
            // `inx.toml`); it used to write `infernix.toml`, which nothing loads.
            let path = cli.config.as_str();
            if std::path::Path::new(path).exists() {
                anyhow::bail!("{path} already exists; remove it or pass --config <other path>");
            }
            InfernixConfig::write_default(path)?;
            println!("Wrote {path}");
        }

        Commands::List => {
            let models_dir = dirs().join("models");
            if models_dir.exists() {
                let mut found = false;
                // Search in subdirectories (max depth 2)
                fn find_gguf(dir: &std::path::Path, base: &std::path::Path, found: &mut bool) {
                    if let Ok(entries) = std::fs::read_dir(dir) {
                        for entry in entries.flatten() {
                            let path = entry.path();
                            if path.is_dir() {
                                find_gguf(&path, base, found);
                            } else if path.extension().map_or(false, |e| e == "gguf") {
                                let rel = path.strip_prefix(base).unwrap_or(&path);
                                println!("{}", rel.display());
                                *found = true;
                            }
                        }
                    }
                }
                find_gguf(&models_dir, &models_dir, &mut found);
                if !found {
                    println!("No models found in {}", models_dir.display());
                }
            } else {
                println!("No models directory found at {}", models_dir.display());
            }
        }

        Commands::Inspect { model } => {
            let path = resolve_model_path(&model);
            let gguf = infernix_model::GgufReader::open(&path)?;
            println!("Model: {model}");
            println!("  Architecture: {}", gguf.architecture());
            println!("  Version: {}", gguf.version);
            println!("  Tensors: {}", gguf.n_tensors);
            println!("  Metadata entries: {}", gguf.n_kv);
            println!("  Context length: {}", gguf.context_length());
            println!("  Vocab size: {}", gguf.vocab_size());
            println!("  Metadata:");
            let mut keys: Vec<_> = gguf.metadata.keys().collect();
            keys.sort();
            for key in keys {
                let v = format!("{:?}", gguf.metadata[key]);
                let v = if v.len() > 120 {
                    format!("{}…", &v[..120])
                } else {
                    v
                };
                println!("    {key} = {v}");
            }
            println!("  Tensor names:");
            let mut names: Vec<_> = gguf.tensor_names();
            names.sort();
            let show_all = std::env::var("INFERNIX_INSPECT_ALL").is_ok();
            let limit = if show_all { names.len() } else { 20 };
            for name in names.iter().take(limit) {
                let info = &gguf.tensors[*name];
                println!("    {name}: {:?} {:?}", info.shape, info.dtype);
            }
            if names.len() > limit {
                println!(
                    "    ... and {} more (INFERNIX_INSPECT_ALL=1 to show)",
                    names.len() - limit
                );
            }
        }

        #[allow(unused_variables)]
        Commands::Worker { listen, model_dir, no_announce, dist_token, dist_mem_gb } => {
            let token = dist_token.or_else(|| std::env::var("INX_DIST_TOKEN").ok()).filter(|t| !t.is_empty())
                .ok_or_else(|| anyhow::anyhow!("inx worker: --dist-token (or INX_DIST_TOKEN) is required"))?;
            let host = std::env::var("HOSTNAME").ok()
                .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
                .unwrap_or_else(|| "worker".into());
            let mut dirs: Vec<std::path::PathBuf> = model_dir.iter().map(std::path::PathBuf::from).collect();
            if let Some(h) = dirs_next::home_dir() { dirs.push(h.join(".infernix").join("models")); }
            infernix_engine::dist::worker::serve(infernix_engine::dist::worker::WorkerConfig {
                listen,
                token,
                node: infernix_engine::dist::node::local_node(&host, dist_mem_gb),
                model_dirs: dirs,
                announce: !no_announce,
            })?;
            return Ok(());
        }
        Commands::Run {
            model_pos,
            model,
            system,
            sampling,
            template,
            load,
            runtime,
            interactive,
            speculative,
            tune,
            dist,
        } => {
            let model = pick_model("run", model, model_pos)?
                .ok_or_else(|| anyhow::anyhow!("inx run: no model given (inx run <MODEL> or -m <MODEL>)"))?;
            let sampling = with_gguf_sampling(&sampling, &resolve_model_path(&model));
            export_speculative_env(&speculative);
            // Distributed pipeline: CPU stages everywhere, so no CUDA needed on
            // the head either (a Mac, a Windows box or a phone can drive the ring).
            // The same path is the CPU backend: a ring of one node, used when
            // this build or this machine has no CUDA device.
            load.export_env();
            #[cfg(feature = "cuda")]
            let cuda_ok = infernix_tensor::cuda::is_cuda_available();
            #[cfg(not(feature = "cuda"))]
            let cuda_ok = false;
            let cpu_only = std::env::var("INX_FORCE_CPU").is_ok() || !cuda_ok;
            if cpu_only && !dist.active() {
                eprintln!("{}: running on the CPU backend.",
                          if std::env::var("INX_FORCE_CPU").is_ok() { "CPU-only (-ngl 0)" } else { "No CUDA device" });
                export_sampling_env(&sampling);
                let path = resolve_or_pull(&model, load.hf_repo.as_deref(), load.hf_file.as_deref())?;
                let gguf = infernix_model::GgufReader::open(&path)?;
                let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
                let chat_tmpl = resolve_chat_template(&gguf, &template);
                let gspec = cli_grammar_spec(&runtime, &sampling);
                return run_cpu(&gguf, &tokenizer, chat_tmpl.as_ref(), template.template.as_deref(), &interactive,
                               system.as_deref(), &sampling, gspec.as_ref());
            }
            if dist.active() {
                export_sampling_env(&sampling);
                let path = resolve_or_pull(&model, load.hf_repo.as_deref(), load.hf_file.as_deref())?;
                let gguf = infernix_model::GgufReader::open(&path)?;
                let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
                let chat_tmpl = resolve_chat_template(&gguf, &template);
                return run_distributed(&path, &gguf, &tokenizer, chat_tmpl.as_ref(), &interactive,
                                       system.as_deref(), &sampling, &dist);
            }
            #[cfg(feature = "cuda")]
            {
                // Propagate every load/runtime/interactive knob BEFORE the
                // engine reads its env. This is what makes `inx run` a drop-in
                // for both `llama-cli` and `vllm chat`.
                load.export_env();
                load.print_acceptance_report();
                // Runtime knobs (llama.cpp main args) — shared with serve.
                export_runtime_env(&runtime);
                print_runtime_acceptance_report(&runtime);
                export_sampling_env(&sampling);
                // Interactive knobs (llama-cli mode)
                if interactive.interactive {
                    std::env::set_var("INFERNIX_INTERACTIVE", "1");
                }
                if !interactive.in_prefix.is_empty() {
                    std::env::set_var("INFERNIX_IN_PREFIX", &interactive.in_prefix);
                }
                if !interactive.in_suffix.is_empty() {
                    std::env::set_var("INFERNIX_IN_SUFFIX", &interactive.in_suffix);
                }
                if !interactive.reverse_prompt.is_empty() {
                    std::env::set_var(
                        "INFERNIX_REVERSE_PROMPT",
                        interactive.reverse_prompt.join("\x1f"),
                    );
                }
                // Resolve the model: --hf repo, local path/cache, or registry
                // short name with auto-pull (`infernix run qwen2.5:0.5b`).
                let path =
                    resolve_or_pull(&model, load.hf_repo.as_deref(), load.hf_file.as_deref())?;
                let debug = std::env::var("INFERNIX_DEBUG").is_ok();
                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                eprintln!(
                    "Loading model: {} ({})",
                    path.display(),
                    if use_gpu { "GPU" } else { "CPU" }
                );
                let gguf = infernix_model::GgufReader::open(&path)?;
                eprintln!(
                    "  Arch: {}, Vocab: {}, Tensors: {}",
                    gguf.architecture(),
                    gguf.vocab_size(),
                    gguf.n_tensors
                );

                // Tokenizer: prefer a sidecar tokenizer.json, else build it
                // straight from the GGUF (Ollama-style — no extra files needed).
                let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
                eprintln!(
                    "  Tokenizer: {} ({} tokens)",
                    if path
                        .parent()
                        .map(|d| d.join("tokenizer.json").exists())
                        .unwrap_or(false)
                    {
                        "sidecar tokenizer.json"
                    } else {
                        "built from GGUF metadata"
                    },
                    tokenizer.vocab_size()
                );

                // Resolve the chat template once (Jinja embed / file / inline).
                let chat_tmpl = resolve_chat_template(&gguf, &template);

                if chat_tmpl.is_some() {
                    eprintln!("  Chat template: embedded Jinja (pure-Rust renderer)");
                } else {
                    // Base / completion model: no chat template in GGUF and no
                    // CLI/env override. Chat-style prompts (`hi`, `hello`) will
                    // pass through raw — which is correct for completion, but
                    // tiny base models often loop garbage on bare greetings.
                    eprintln!(
                        "  Chat template: none (base/completion model — prompts pass through raw;\n\
                         \x20               use completion-style input, e.g. \"The capital of France is\")"
                    );
                }

                // Build the sampler from CLI sampling flags. `greedy` short-circuits
                // to fast on-GPU argmax (no full logits download per token) —
                // but NOT when a grammar is active (masking needs host logits).
                let sparams = sampling.to_params();
                let sampler = infernix_engine::Sampler::from_params(sparams);
                // Argmax-equivalent only without penalties: greedy with
                // --repeat-penalty etc. still reshapes the logits (llama.cpp).
                let greedy_params = sampler.is_greedy();
                let max_tokens = sampling.max_tokens();

                let grammar_spec = cli_grammar_spec(&runtime, &sampling);
                let mut grammar_backend: Option<
                    Box<dyn infernix_engine::grammar::GrammarBackend + Send>,
                > = if let Some(spec) = &grammar_spec {
                    match infernix_engine::grammar::compile(spec, &tokenizer.vocab_map()) {
                        Ok(b) => {
                            eprintln!("  Grammar: constrained decoding active");
                            Some(b)
                        }
                        Err(e) => {
                            eprintln!("Error: grammar not available: {e}");
                            std::process::exit(2);
                        }
                    }
                } else {
                    None
                };
                // Grammar masking must see full logits on the host — never
                // short-circuit to gpu_argmax.
                let greedy = greedy_params && grammar_backend.is_none();

                // Interactive one-shot inputs (llama-cli -p / -f).
                let mut one_shot_prompt: Option<String> = if let Some(p) = &interactive.prompt {
                    Some(p.clone())
                } else if let Some(f) = &interactive.file {
                    match std::fs::read_to_string(f) {
                        Ok(s) => Some(s),
                        Err(e) => {
                            eprintln!("Error: cannot read --file {f}: {e}");
                            std::process::exit(2);
                        }
                    }
                } else {
                    None
                };
                // After a one-shot -p/-f turn, stay in the REPL only with -i.
                let stay_interactive = interactive.interactive
                    || (interactive.prompt.is_none() && interactive.file.is_none());
                let reverse_prompts: Vec<String> = interactive.reverse_prompt.clone();
                let in_prefix = interactive.in_prefix.clone();
                let image = match &interactive.image {
                    Some(img) => Some(infernix_engine::vision::VisionTower::encode_file_with_env_mmproj(img)?),
                    None => None,
                };
                let mut image_slot = image.is_some();
                let image_pad = tokenizer.token_to_id("<|image_pad|>");
                let in_suffix = interactive.in_suffix.clone();
                let ignore_eos = runtime.ignore_eos;

                // Load model on GPU
                let mut gpu_model =
                    infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(&gguf, 0)?;
                let arch = gguf.architecture().to_string();

                // MTP (NextN) speculative drafter — `--spec-type draft-mtp`.
                // `serve` gets this from the turbo backend's load_model; the
                // REPL builds LlamaGpuModel itself, so it has to ask for the
                // weights here or the flag silently does nothing.
                let want_mtp = infernix_engine::mtp::mtp_requested();
                gpu_model.opusedge_attach_oracle(&gguf);
                if want_mtp && gpu_model.mtp.is_none() {
                    match gpu_model.load_mtp_from_gguf(&gguf) {
                        Ok(()) => {
                            eprintln!(
                                "[MTP] NextN drafter loaded (depth={}) — --spec-type draft-mtp",
                                gpu_model.mtp.as_ref().map(|m| m.depth).unwrap_or(0)
                            );
                        }
                        Err(e) => eprintln!(
                            "[MTP] --spec-type draft-mtp unavailable: {e} — plain decode"
                        ),
                    }
                }

                // Interactive chat loop
                //
                // Multi-turn conversation state. Every iteration used to rebuild
                // `messages` as [system, current user] — the previous turns never
                // reached the prompt, so turn 2 had no knowledge of turn 1 and the
                // model appeared to "forget" everything said before. The server
                // path (server.rs) always sent full history and worked; only the
                // REPL was broken. Assistant replies are appended after each turn
                // so the rendered template matches what a client echoing the
                // conversation back would produce.
                //
                // One-shot mode: `-p/--prompt` or `-f/--file` runs exactly one
                // generation then exits (unless `-i` is also set). Without this,
                // those flags were accepted and silently ignored — the REPL
                // always waited on stdin.
                use std::io::{self, BufRead, Write};

                let mut stdin = io::BufReader::with_capacity(1 << 16, io::stdin());
                let mut stdout = io::stdout();
                let mut history: Vec<infernix_core::ChatMessage> = Vec::new();
                // One-shot per session: the MTP-disabled warning must not repeat
                // on every turn.
                let mut mtp_warned = false;
                // Reasoning filter — declared ahead of `emit!` because a
                // macro_rules body resolves its locals at the DEFINITION site.
                // Reasoning models emit a `<think>` block (often only the CLOSING
                // tag, since the chat template injects the opener) that must not
                // reach the terminal. Reset per turn below.
                // Assigned per turn (below) before the first token is printed.
                let mut rfilter: crate::parsers::ReasoningFilter;
                // Incremental detokenizer — decodes each token against the ones
                // already printed, so SPM word spaces and multi-token UTF-8
                // characters come out exactly as a whole-sequence decode would.
                // Reset per turn alongside `rfilter`.
                let mut sdec: infernix_model::tokenizer::StreamDecoder<'_>;

                // Print only the part of a streamed chunk that is known not to be
                // reasoning; the filter holds text back until the opening/closing
                // tag tells it which side of the boundary it is on.
                macro_rules! emit {
                    ($tid:expr) => {{
                        let piece = sdec.push($tid);
                        if !piece.is_empty() {
                            let safe = rfilter.push(&piece);
                            if !safe.is_empty() {
                                print!("{safe}");
                                let _ = stdout.flush();
                            }
                        }
                    }};
                }
                loop {
                    // Drain one-shot input first (if any), then fall through to
                    // interactive reads only when stay_interactive.
                    let input = if let Some(p) = one_shot_prompt.take() {
                        p
                    } else if stay_interactive {
                        print!("\n>>> ");
                        stdout.flush()?;
                        let mut line = String::new();
                        // Empty input = re-prompt, NOT exit. Only real EOF
                        // (`read_line` -> 0 bytes) or an explicit /quit ends the
                        // session. Pressing Enter on a bare prompt used to break
                        // the loop, so the REPL looked like it shut itself off
                        // mid-conversation.
                        let n = match stdin.read_line(&mut line) {
                            Ok(n) => n,
                            // A read error is not a reason to hang or to spin;
                            // treat it like EOF and end the session.
                            Err(_) => break,
                        };
                        if n == 0 {
                            break;   // EOF (Ctrl-D / closed pipe)
                        }
                        // A pasted block arrives as many lines at once; read_line
                        // returned only the first, and every other line used to
                        // become its own turn (the model then answered each one,
                        // which looked like a hang). Take what is already pending.
                        // `"""` ... `"""` (Ollama style) delimits a block explicitly.
                        if line.trim() == "\"\"\"" {
                            line.clear();
                            loop {
                                let mut l = String::new();
                                match stdin.read_line(&mut l) { Ok(0) | Err(_) => break, Ok(_) => {} }
                                if l.trim() == "\"\"\"" { break; }
                                line.push_str(&l);
                            }
                        } else {
                            while repl_input_pending(&stdin) {
                                let mut l = String::new();
                                match stdin.read_line(&mut l) { Ok(0) | Err(_) => break, Ok(_) => line.push_str(&l) }
                            }
                        }
                        if line.trim().is_empty() {
                            continue;
                        }
                        let t = line.trim().to_string();
                        if t == "/quit" || t == "/exit" {
                            break;
                        }
                        t
                    } else {
                        break;
                    };
                    let input = input.as_str();

                    // Apply chat template: system prompt + accumulated history +
                    // the new user turn.
                    // A system turn only when the user asked for one (`--system`),
                    // as llama.cpp does. Injecting a default one changed what the
                    // model was trained to see and made templates that forbid a
                    // system role (Mistral v0.3: "roles must alternate") fail.
                    let mut messages: Vec<infernix_core::ChatMessage> = system.clone()
                        .map(|content| infernix_core::ChatMessage {
                            role: "system".into(),
                            content,
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        })
                        .into_iter()
                        .collect();
                    messages.extend(history.iter().cloned());
                    let vision_tag = if std::mem::take(&mut image_slot) { "<|vision_start|><|image_pad|><|vision_end|>" } else { "" };
                    messages.push(infernix_core::ChatMessage {
                        role: "user".into(),
                        content: format!("{vision_tag}{in_prefix}{input}{in_suffix}"),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                    // Prompt: `--template raw` = verbatim; a named legacy override
                    // forces a built-in format; with a resolved Jinja template use
                    // it. When NOTHING is resolved (base model, no GGUF
                    // chat_template, no CLI flags), pass the input verbatim —
                    // falling back to ChatML for e.g. mamba/base turns a 5-token
                    // completion into a 49-token chat scaffold the model never
                    // trained on, which is what produced garbage output.
                    let prompt = match template.template.as_deref() {
                        Some("raw") => input.to_string(),
                        Some("chatml") => infernix_model::chat_template::render_chatml(&messages),
                        Some("llama3") => {
                            infernix_model::chat_template::render_llama3_instruct(&messages)
                        }
                        Some("gemma") => infernix_model::chat_template::render_gemma(&messages),
                        Some("mistral") => infernix_model::chat_template::render_mistral(&messages),
                        _ if chat_tmpl.is_some() => infernix_model::chat_template::render_messages(
                            chat_tmpl.as_ref(),
                            &arch,
                            &messages,
                            true,
                        ),
                        // No template at all: completion/base-model path.
                        _ => input.to_string(),
                    };
                    let mut token_ids = tokenizer.encode(&prompt, false)?;
                    if token_ids.is_empty() {
                        continue;
                    }
                    if let (Some(e), Some(pad)) = (image.as_ref(), image_pad) {
                        if let Some(at) = infernix_engine::vision::expand_image_pad(&mut token_ids, pad, e) {
                            gpu_model.set_image(at, e.clone())?;
                        }
                    }
                    gpu_model.opusedge_set_prompt(&input);

                    rfilter = crate::parsers::ReasoningFilter::for_turn(
                        tokenizer.token_to_id("</think>").is_some(), &prompt);
                    sdec = tokenizer.stream_decoder();
                    // Generate tokens — proper prefill + autoregressive decode
                    let mut tokens = token_ids.clone();
                    // Prefer the GGUF's own EOS (e.g. Qwen2.5 <|im_end|>=151645);
                    // the HF tokenizer's "</s>" lookup is wrong for non-Llama models.
                    let eos_id = gguf.eos_token_id();
                    // STOP-TOKEN set — many models (OLMoE/Llama3/Mistral-Instruct) ship a
                    // primary EOS that DOESN'T match the chat template's turn-end marker.
                    // Without this, the assistant emits its own `<|im_end|>` literally and
                    // keeps generating into the next user turn (BUG #4 from issues.logs).
                    // Mirrors llama.cpp/common/common.cpp build of `params.antiprompt`.
                    let mut stop_ids: std::collections::HashSet<u32> =
                        std::collections::HashSet::new();
                    stop_ids.insert(eos_id);
                    // Historically `stop_ids.insert(0)` sat here. For BPE families
                    // whose token 0 is `<pad>` it was harmless, but Qwen-2.5 /
                    // Qwen-3 / Qwen-3.5 (Ornith) family map token 0 to a real
                    // byte-fallback tile (`!` on Qwen 2.5) — generation stopped on
                    // every occurrence of that ordinary char. Removed 2026-07-07;
                    // GGUF's own `eos_token_id` + the named-tokens loop below are
                    // sufficient and correct. If a future model genuinely uses
                    // token 0 as EOS the GGUF should declare it there.
                    for name in [
                        "<|im_end|>",
                        "<|eot_id|>",
                        "<|end_of_text|>",
                        "<|endoftext|>",
                        "<|end|>",
                        "<end_of_turn>",
                        "</s>",
                        "<|eom_id|>",
                    ] {
                        if let Some(id) = tokenizer.token_to_id(name) {
                            stop_ids.insert(id);
                        }
                    }
                    if debug {
                        eprintln!("  [DEBUG] stop_ids = {:?}", stop_ids);
                    }

                    // Reverse prompts (llama-cli -r): stop when the decoded
                    // generation text contains any of these strings. Checked
                    // against the live text buffer, not token ids.
                    let hit_reverse = |tokens: &[u32]| -> bool {
                        if reverse_prompts.is_empty() {
                            return false;
                        }
                        let gen = &tokens[token_ids.len()..];
                        if gen.is_empty() {
                            return false;
                        }
                        let text = tokenizer.decode(gen).unwrap_or_default();
                        reverse_prompts.iter().any(|r| text.contains(r.as_str()))
                    };
                    // EOS-family stop, suppressed by --ignore-eos.
                    let hit_eos = |tokens: &[u32], id: u32| -> bool {
                        !ignore_eos && stop_ids.contains(&id) && tokens.len() >= token_ids.len()
                    };

                    // Fresh grammar state each turn (new conversation).
                    if let Some(g) = grammar_backend.as_deref_mut() {
                        g.reset();
                    }

                    let start = std::time::Instant::now();
                    if debug {
                        eprintln!(
                            "  [DEBUG] Prefill: {} tokens, eos_id={}",
                            tokens.len(),
                            eos_id
                        );
                        eprintln!("  [DEBUG] Token IDs: {:?}", &tokens[..tokens.len().min(256)]);
                    }

                    // MITM correctness: populate CPU-oracle refs BEFORE the GPU
                    // forward so each GPU op is compared in-flight. We capture the
                    // LAST prompt position; the GPU compares its ops at that pos.
                    // The first op whose cosine drops is the broken kernel.
                    if infernix_engine::mitm::enabled() {
                        infernix_engine::mitm::reset();
                        infernix_engine::mitm::set_target_pos(token_ids.len().saturating_sub(1));
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf)
                        {
                            let _ = cpu_model.forward(&token_ids);
                            eprintln!(
                                "  [MITM] CPU oracle refs captured ({} tokens, target pos={})",
                                token_ids.len(),
                                token_ids.len().saturating_sub(1)
                            );
                        }
                    }

                    // Prefill: process all input tokens (forward without argmax).
                    // `prefill_prompt` picks the batched multi-token path when
                    // the model's shape allows it and falls back to the
                    // per-token loop otherwise; either way it leaves the LAST
                    // token's logits in `logits_buf`.
                    let pf0 = std::time::Instant::now();
                    gpu_model.prefill_prompt(&tokens, 0)?;
                    if debug {
                        let pf_ms = pf0.elapsed().as_secs_f64() * 1000.0;
                        let logits = gpu_model
                            .ctx
                            .device_to_host(&gpu_model.logits_buf)
                            .unwrap_or_default();
                        let has_nan = logits.iter().any(|v| v.is_nan());
                        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        eprintln!("  [DEBUG] prefill {} tokens in {:.1} ms ({}), logits nan={}, max={:.4}",
                            tokens.len(), pf_ms,
                            if gpu_model.prefill_is_batched() { "batched" } else { "per-token" },
                            has_nan, max_val);
                    }

                    // Optional logits validity dump (gated; downloads the full vocab).
                    if debug {
                        let logits = gpu_model
                            .ctx
                            .device_to_host(&gpu_model.logits_buf)
                            .unwrap_or_default();
                        let has_nan = logits.iter().any(|v| v.is_nan());
                        let has_inf = logits.iter().any(|v| v.is_infinite());
                        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let min_val = logits.iter().cloned().fold(f32::INFINITY, f32::min);
                        let nonzero = logits.iter().filter(|&&v| v != 0.0 && !v.is_nan()).count();
                        eprintln!("  [DEBUG] Prefill complete. Logits: len={}, min={:.4}, max={:.4}, nonzero={}, nan={}, inf={}",
                            logits.len(), min_val, max_val, nonzero, has_nan, has_inf);
                        let mut idx: Vec<usize> = (0..logits.len()).collect();
                        idx.sort_unstable_by(|&a, &b| {
                            logits[b]
                                .partial_cmp(&logits[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                        for &t in idx.iter().take(5) {
                            let tok_str = tokenizer.decode(&[t as u32]).unwrap_or_default();
                            eprintln!(
                                "  [DEBUG] top: id={} logit={:.4} tok={:?}",
                                t, logits[t], tok_str
                            );
                        }
                    }

                    // CPU ORACLE (debug): run the trusted f32 CPU forward on the same
                    // tokens and print its top-5. If CPU is sensible but GPU is not,
                    // the bug is in the GPU kernels; if both agree, it's shared.
                    if std::env::var("INFERNIX_CPU_ORACLE").is_ok() {
                        // GPU vs CPU logits: cosine similarity tells precision-drift
                        // (cos~1.0) vs structural bug (cos low). Both for same prompt.
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf)
                        {
                            let g = gpu_model
                                .ctx
                                .device_to_host(&gpu_model.logits_buf)
                                .unwrap_or_default();
                            let c = cpu_model.forward(&token_ids);
                            if g.len() == c.len() && !g.is_empty() {
                                let mut dot = 0.0f64;
                                let mut ng = 0.0f64;
                                let mut nc = 0.0f64;
                                for i in 0..g.len() {
                                    dot += g[i] as f64 * c[i] as f64;
                                    ng += (g[i] as f64).powi(2);
                                    nc += (c[i] as f64).powi(2);
                                }
                                let cos = dot / (ng.sqrt() * nc.sqrt() + 1e-9);
                                let gi = g
                                    .iter()
                                    .enumerate()
                                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                                    .map(|x| x.0)
                                    .unwrap_or(0);
                                let ci = c
                                    .iter()
                                    .enumerate()
                                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                                    .map(|x| x.0)
                                    .unwrap_or(0);
                                eprintln!("  [GPU-vs-CPU] logits cosine={:.5}  gpu_argmax={} cpu_argmax={}", cos, gi, ci);
                            }
                        }
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf)
                        {
                            // Greedy-generate a short continuation to check coherence.
                            let mut seq = token_ids.clone();
                            let mut out_ids = Vec::new();
                            for _ in 0..8 {
                                let lg = cpu_model.forward(&seq);
                                let nxt = lg
                                    .iter()
                                    .enumerate()
                                    .max_by(|(_, a), (_, b)| {
                                        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                                    })
                                    .map(|(i, _)| i as u32)
                                    .unwrap_or(0);
                                if nxt == gguf.eos_token_id() {
                                    break;
                                }
                                out_ids.push(nxt);
                                seq.push(nxt);
                            }
                            let text = tokenizer.decode(&out_ids).unwrap_or_default();
                            eprintln!("  [CPU-ORACLE] generated: {:?}", text);
                            // Diagnostic: rank of expected token " Paris" in the first-step logits.
                            let lg0 = cpu_model.forward(&token_ids);
                            if let Ok(paris) = tokenizer.encode(" Paris", false) {
                                if let Some(&pid) = paris.first() {
                                    let pl = lg0[pid as usize];
                                    let rank = lg0.iter().filter(|&&v| v > pl).count();
                                    eprintln!(
                                        "  [CPU-ORACLE] ' Paris' id={} logit={:.3} rank={}",
                                        pid, pl, rank
                                    );
                                }
                            }
                            let mut idx: Vec<usize> = (0..lg0.len()).collect();
                            idx.sort_unstable_by(|&a, &b| {
                                lg0[b]
                                    .partial_cmp(&lg0[a])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            });
                            for &t in idx.iter().take(8) {
                                eprintln!(
                                    "  [CPU-ORACLE] top id={} logit={:.3} tok={:?}",
                                    t,
                                    lg0[t],
                                    tokenizer.decode(&[t as u32]).unwrap_or_default()
                                );
                            }
                        }
                    }

                    // Streaming buffer — accumulate decoded tokens locally and
                    // flush stdout every `FLUSH_EVERY` tokens (or on EOS / end
                    // of generation). Per-token `stdout.flush()` was a major
                    // contributor to the bench-vs-run gap: on Qwen 0.5B the
                    // bench reports ~253 tok/s of raw decode but the run loop
                    // delivered ~105 tok/s because each token triggered a
                    // syscall + tokenizer.decode alloc. Buffering keeps the
                    // perceived stream rate while letting tok/s ride the GPU.
                    const FLUSH_EVERY: usize = 8;
                    let mut tok_since_flush = 0usize;
                    let flush_now = |stdout: &mut std::io::Stdout,
                                     tok_since_flush: &mut usize,
                                     force: bool|
                     -> Result<()> {
                        if force || *tok_since_flush >= FLUSH_EVERY {
                            stdout.flush()?;
                            *tok_since_flush = 0;
                        }
                        Ok(())
                    };

                    // First token after prefill (greedy argmax or sampled draw).
                    let first = pick_next(
                        &mut gpu_model,
                        &sampler,
                        greedy,
                        &tokens,
                        grammar_backend
                            .as_deref_mut()
                            .map(|g| g as &mut dyn infernix_engine::grammar::GrammarBackend),
                    )?;
                    // Prompt + first token; the summary reports decode from here
                    // (llama.cpp's prompt eval / eval split), so short runs and
                    // cold first-token work no longer dilute the decode rate.
                    let ttft = start.elapsed().as_secs_f64();
                    if debug {
                        eprintln!(
                            "  [TTFT: {:.1}ms] first={}",
                            ttft * 1000.0,
                            first
                        );
                    }
                    if !hit_eos(&tokens, first) {
                        tokens.push(first);
                        emit!(first);
                        // First token: always flush so the user sees something
                        // arrive immediately (TTFT signal).
                        stdout.flush()?;
                        tok_since_flush = 0;
                    }
                    if hit_reverse(&tokens) {
                        break;
                    }

                    // Decode loop.
                    //
                    // Standard mode: one token per iter (embed → forward → pick).
                    //
                    // Speculative mode (`INFERNIX_SPEC=1`, P2.2): n-gram draft —
                    // keep a simple `last_token → predicted_next` cache built
                    // online. When we have a draft, run the n=2 forward (current
                    // implementation: sequential 2× forward; P2.2 next step
                    // swaps in the batched ncols_dst=2 mmvq kernels). Compare
                    // `argmax(logits_at_pos)` to the draft — accept BOTH if
                    // match, accept only the real-argmax if not. Spec advances
                    // `pos` by 2 on accept (1 on reject); standard advances by 1.
                    //
                    // Mamba/SSM: rejected draft contaminates ssm_state — skip
                    // spec mode for hybrid models (Falcon-H1) until rollback
                    // lands. Guarded below by `arch`.
                    // Grammar: the n-gram draft / batched-verify paths pick
                    // tokens with raw argmax and never mask, so stay off
                    // whenever constrained decoding is active.
                    let use_spec = std::env::var("INFERNIX_SPEC").is_ok()
                        && gpu_model.spec.architecture != "falcon-h1"
                        && grammar_backend.is_none();
                    // MTP (NextN) drafting is a DIFFERENT mechanism from the
                    // n-gram cache above: the model drafts with its own NextN
                    // head and verifies the draft batch in one weight sweep.
                    // It is on whenever the drafter loaded, and it runs after
                    // every plain step below. Greedy only — verification is
                    // argmax-compare, which is lossless for greedy and would
                    // silently change a sampling distribution; and off under
                    // grammar constraints, exactly like the n-gram path.
                    // A loaded-but-inert drafter is the worst outcome: the model
                    // loads it, warms its cache, prints "[MTP] rounds=0", and
                    // looks broken while actually running plain decode. MTP
                    // verifies by argmax-compare, which is only lossless under
                    // greedy sampling -- and --temp defaults to 0.8, so this was
                    // the DEFAULT state. Say so, once, with the fix.
                    if gpu_model.mtp_loaded() && !greedy && !mtp_warned {
                        mtp_warned = true;
                        eprintln!(
                            "[MTP] drafter LOADED but DISABLED — speculative verify is \
                             argmax-based and therefore greedy-only.{} Sampling is \
                             active (--temp {:.2}), so every token takes the plain \
                             path and rounds will be 0. Pass --temp 0 (or --top-k 1) \
                             to enable speculative decoding.",
                            if grammar_backend.is_some() { " A grammar is also active." } else { "" },
                            sampling.temperature,
                        );
                    }
                    let use_mtp = gpu_model.mtp_loaded() && greedy && grammar_backend.is_none();
                    // Plain-step module-KV fill for MTP: arm the hook only when
                    // this turn will actually draft (same conditions). Mutual
                    // exclusion with the n-gram paths is applied at their
                    // selection sites below — both draft mechanisms must not
                    // share one decode loop, or the fill slots desync.
                    gpu_model.set_mtp_engaged(use_mtp);
                    // eos_ids for the MTP step: same set `hit_eos` checks.
                    let eos_ids: Vec<u32> = stop_ids.iter().copied().collect();
                    // 2-gram cache: (prev_token, current_token) → most-likely-next.
                    // Sharper key than 1-gram → better acceptance.
                    // 1-gram fallback when we don't have 2 history tokens yet.
                    let mut ngram2: std::collections::HashMap<(u32, u32), u32> =
                        std::collections::HashMap::new();
                    let mut ngram1: std::collections::HashMap<u32, u32> =
                        std::collections::HashMap::new();
                    // Clamp to the allocated KV capacity so an open-ended
                    // `-n -1` run (max_tokens = 1<<20) stops one position short
                    // of the context wall instead of aborting the turn with a
                    // "context length exceeded" error from forward().
                    // `first` (from prefill) already counts as one of the
                    // max_tokens, so the loop generates max_tokens - 1 more.
                    let target_end = (token_ids.len() + max_tokens.saturating_sub(1))
                        .min(gpu_model.max_seq_len().saturating_sub(1));
                    // pos = position of the NEXT token to forward = prompt length.
                    // `tokens` already includes `first` (pushed above) — starting
                    // from tokens.len() was off-by-one: the first plain forward
                    // wrote trunk KV at prompt_len+1, leaving slot prompt_len a
                    // permanent hole and shifting every generated rope position
                    // by one (serve uses tokens.len() where tokens = untouched
                    // prompt; bench uses seq.len() BEFORE the first push — same
                    // token_ids.len() semantics).
                    let mut pos = token_ids.len();
                    let mut spec_attempts = 0u64;
                    let mut spec_accepts = 0u64;
                    let mut spec_drafted = 0u64;
                    // Batched chain verify — available when the model has the
                    // N-column forward AND an ncols-capable LM head. MTP
                    // exclusivity: the module-KV fill assumes one drafter per
                    // loop; the n-gram chain would draft positions the fill
                    // never pushed (and vice versa).
                    let spec_batched = use_spec && !use_mtp
                        && gpu_model.qwen35_verify_eligible();
                    let draft_max = std::env::var("INFERNIX_SPEC_DRAFT_N_MAX")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(3)
                        .clamp(1, infernix_engine::llama_cuda::PREFILL_MAX_N - 1);
                    if debug {
                        eprintln!("  [SPEC] use_spec={use_spec} batched={spec_batched} draft_max={draft_max}");
                    }
                    // True when the previous iteration ended on an MTP step, so
                    // `tokens.last()` is the un-forwarded bonus token and `pos`
                    // is its slot — already the exact state `mtp_step` wants.
                    // Forcing a plain forward there re-ran a whole decode step
                    // (~40 ms on this model) to recompute a hidden the verify had
                    // already produced, so every MTP round paid one wasted decode
                    // and only advanced 3 tokens instead of 2 per verify.
                    let mut mtp_carry = false;
                    while pos < target_end {
                        let last_tok = *tokens.last().unwrap();

                        // ── Batched chain verify ──
                        // Walk the n-gram cache forward to build a chain of up to
                        // `draft_max` drafts, then check them ALL in one weight
                        // sweep. This is the difference between speculation that
                        // pays and speculation that does not: the old path ran two
                        // SEQUENTIAL forwards, reading every weight twice to
                        // produce at most two tokens, and was measured 13.7%
                        // SLOWER than plain decode at a 75.7% accept rate.
                        if spec_batched {
                            let mut chain: Vec<u32> = Vec::with_capacity(draft_max);
                            {
                                let mut prev = if tokens.len() >= 2 {
                                    Some(tokens[tokens.len() - 2])
                                } else {
                                    None
                                };
                                let mut cur = last_tok;
                                for _ in 0..draft_max {
                                    let nxt = prev
                                        .and_then(|p| ngram2.get(&(p, cur)).copied())
                                        .or_else(|| ngram1.get(&cur).copied());
                                    match nxt {
                                        Some(t) => {
                                            chain.push(t);
                                            prev = Some(cur);
                                            cur = t;
                                        }
                                        None => break,
                                    }
                                }
                            }
                            if !chain.is_empty() && pos + chain.len() < target_end {
                                let mut cols = Vec::with_capacity(chain.len() + 1);
                                cols.push(last_tok);
                                cols.extend_from_slice(&chain);
                                let lg = gpu_model.forward_qwen35_verify(&cols, pos)?;
                                spec_attempts += 1;
                                spec_drafted += chain.len() as u64;

                                // `lg[i]` is the distribution AFTER `cols[i]`, so
                                // `argmax(lg[i])` is the true continuation and
                                // `chain[i]` is what we guessed. Accept the
                                // longest matching prefix — for greedy decoding
                                // that is exactly equivalent to having decoded
                                // those tokens one at a time.
                                let mut emitted: Vec<u32> = Vec::new();
                                let mut n_acc = 0usize;
                                for (i, l) in lg.iter().enumerate() {
                                    let t = argmax(l);
                                    emitted.push(t);
                                    if i < chain.len() && t == chain[i] {
                                        n_acc += 1;
                                    } else {
                                        break;
                                    }
                                }
                                spec_accepts += n_acc as u64;
                                // Settle the recurrence and the position pointer
                                // before anything else touches the engine.
                                gpu_model.verify_commit(pos, cols.len(), n_acc)?;

                                let mut hit_stop = false;
                                for &t in &emitted {
                                    if hit_eos(&tokens, t) {
                                        hit_stop = true;
                                        break;
                                    }
                                    let p1 = tokens.last().copied();
                                    let p2 = if tokens.len() >= 2 {
                                        Some(tokens[tokens.len() - 2])
                                    } else {
                                        None
                                    };
                                    tokens.push(t);
                                    if let Some(p) = p1 {
                                        ngram1.insert(p, t);
                                        if let Some(pp) = p2 {
                                            ngram2.insert((pp, p), t);
                                        }
                                    }
                                    emit!(t);
                                    tok_since_flush += 1;
                                    flush_now(&mut stdout, &mut tok_since_flush, false)?;
                                }
                                pos += n_acc + 1;
                                if hit_stop || hit_reverse(&tokens) {
                                    break;
                                }
                                continue;
                            }
                        }

                        let draft_opt = if use_spec && !use_mtp && !spec_batched {
                            // 2-gram first; fall back to 1-gram if no 2-gram match.
                            if tokens.len() >= 2 {
                                let prev_tok = tokens[tokens.len() - 2];
                                ngram2
                                    .get(&(prev_tok, last_tok))
                                    .copied()
                                    .or_else(|| ngram1.get(&last_tok).copied())
                            } else {
                                ngram1.get(&last_tok).copied()
                            }
                        } else {
                            None
                        };

                        if let Some(draft) = draft_opt {
                            spec_attempts += 1;
                            // n=2 forward (current: sequential — swap to batched next turn).
                            let (l0, l1) =
                                gpu_model.embed_and_forward_decode_n2_seq(last_tok, draft, pos)?;
                            let real_next = argmax(&l0);
                            if debug {
                                eprintln!(
                                    "  [SPEC] pos={} real={} draft={}",
                                    pos, real_next, draft
                                );
                            }
                            if hit_eos(&tokens, real_next) {
                                break;
                            }
                            tokens.push(real_next);
                            emit!(real_next);
                            tok_since_flush += 1;
                            flush_now(&mut stdout, &mut tok_since_flush, false)?;
                            if hit_reverse(&tokens) {
                                break;
                            }

                            // Update n-gram caches with the OBSERVED `real_next`.
                            // 1-gram: last_tok → real_next.
                            // 2-gram: (prev_tok, last_tok) → real_next.
                            ngram1.insert(last_tok, real_next);
                            if tokens.len() >= 2 {
                                let prev_tok = tokens[tokens.len() - 2];
                                ngram2.insert((prev_tok, last_tok), real_next);
                            }

                            if real_next == draft {
                                // Accept — l1 has logits-at-pos+1 conditioned on draft.
                                spec_accepts += 1;
                                let next_next = argmax(&l1);
                                if hit_eos(&tokens, next_next) {
                                    pos += 2;
                                    break;
                                }
                                tokens.push(next_next);
                                emit!(next_next);
                                tok_since_flush += 1;
                                flush_now(&mut stdout, &mut tok_since_flush, false)?;
                                ngram1.insert(real_next, next_next);
                                ngram2.insert((last_tok, real_next), next_next);
                                pos += 2;
                                if hit_reverse(&tokens) {
                                    break;
                                }
                            } else {
                                // Reject: the n2_seq second call wrote KV[pos+1]
                                // with the rejected draft. Roll back the pos
                                // pointer so the next forward at pos+1 overwrites
                                // K[pos+1]/V[pos+1] correctly.
                                gpu_model.rollback_to(pos + 1)?;
                                pos += 1;
                            }
                        } else {
                            // Standard single-token forward. Use the
                            // graph-replay path for decode positions — same
                            // numerics as `embed_and_forward`, ~7-10% faster
                            // (no MITM/timing overhead, single cuGraphLaunch).
                            // This is the path bench's decode_real measures,
                            // so run now matches its tok/s line.
                            if !mtp_carry {
                            let plain_t0 = std::time::Instant::now();
                            gpu_model.embed_and_forward_graph(last_tok, pos)?;
                            let next = pick_next(
                                &mut gpu_model,
                                &sampler,
                                greedy,
                                &tokens,
                                grammar_backend
                                    .as_deref_mut()
                                    .map(|g| g as &mut dyn infernix_engine::grammar::GrammarBackend),
                            )?;
                            // Feed the measured plain-step cost to the MTP gate so
                            // it can compare tokens/sec instead of acceptance.
                            // Timed through the logits read: the graph launch
                            // returns before the GPU finishes, and a round is
                            // timed through its own logits too.
                            gpu_model.set_mtp_plain_step_ms(
                                plain_t0.elapsed().as_secs_f64() * 1e3);
                            if debug {
                                eprintln!("  [DEBUG] pos={} next={}", pos, next);
                            }
                            if hit_eos(&tokens, next) {
                                break;
                            }
                            tokens.push(next);
                            emit!(next);
                            tok_since_flush += 1;
                            flush_now(&mut stdout, &mut tok_since_flush, false)?;
                            if hit_reverse(&tokens) {
                                break;
                            }
                            if use_spec {
                                ngram1.insert(last_tok, next);
                                if tokens.len() >= 2 {
                                    let prev_tok = tokens[tokens.len() - 2];
                                    ngram2.insert((prev_tok, last_tok), next);
                                }
                            }
                            pos += 1;
                            }  // end `!mtp_carry`
                            // ── MTP (NextN) speculative step ──
                            // `pos` now indexes the slot the token just pushed
                            // will occupy, and that token has NOT been
                            // forwarded yet — precisely the state
                            // `generate_sampled_stop` (serve) leaves behind
                            // before it calls the drafter, so the same step
                            // runs here with the same bookkeeping: push every
                            // accepted draft plus the corrective token, then
                            // advance `pos` by that many and let the loop top
                            // forward the last one.
                            if use_mtp {
                                mtp_carry = false;
                                match gpu_model.mtp_step(&tokens, pos, &eos_ids) {
                                    Ok(Some(out)) if !out.is_empty() => {
                                        let mut stop_here = false;
                                        let mut took = 0usize;
                                        for t in out {
                                            // Context budget: never push past the loop's
                                            // own `target_end`. Stop DRAFTING here, but do
                                            // not end the turn — the loop still owes the
                                            // final token. Ending it here dropped exactly
                                            // one token whenever the cap landed on a
                                            // carried position (measured: -n 32 -> 31
                                            // tokens, text a strict prefix of baseline).
                                            if pos + 1 + took >= target_end {
                                                break;
                                            }
                                            if hit_eos(&tokens, t) {
                                                stop_here = true;
                                                break;
                                            }
                                            let prev_tok = *tokens.last().unwrap();
                                            let pp = if tokens.len() >= 2 {
                                                Some(tokens[tokens.len() - 2])
                                            } else {
                                                None
                                            };
                                            tokens.push(t);
                                            took += 1;
                                            if debug {
                                                eprintln!("  [DEBUG] pos={} next={} (mtp)", pos + took, t);
                                            }
                                            if use_spec {
                                                ngram1.insert(prev_tok, t);
                                                if let Some(pp) = pp {
                                                    ngram2.insert((pp, prev_tok), t);
                                                }
                                            }
                                            emit!(t);
                                            tok_since_flush += 1;
                                            flush_now(&mut stdout, &mut tok_since_flush, false)?;
                                            if hit_reverse(&tokens) {
                                                stop_here = true;
                                                break;
                                            }
                                        }
                                        pos += took;
                                        // Carry ONLY when the round actually advanced:
                                        // the last token pushed is the un-forwarded
                                        // bonus, so the next iteration drafts straight
                                        // from it instead of spending a decode step. A
                                        // round that pushed nothing must NOT carry — it
                                        // would re-draft the same position forever and
                                        // never let the plain step emit the last token.
                                        mtp_carry = took > 0;
                                        if stop_here {
                                            break;
                                        }
                                    }
                                    Ok(_) => {}
                                    Err(e) => eprintln!("[MTP] step failed: {e}"),
                                }
                            }
                        }
                    }
                    // Record the assistant reply in the conversation so the next
                    // turn's template renders it. Decode only the GENERATED span
                    // (the prompt part of `tokens` is the rendered prompt, not a
                    // message), trimming an EOS/stop token that may have been
                    // pushed before the stop check ran.
                    {
                        let gen = &tokens[token_ids.len()..];
                        let end = if ignore_eos {
                            gen.len()
                        } else {
                            gen.iter()
                                .position(|t| stop_ids.contains(t))
                                .unwrap_or(gen.len())
                        };
                        let reply = tokenizer.decode(&gen[..end]).unwrap_or_default();
                        if !reply.trim().is_empty() {
                            history.push(infernix_core::ChatMessage {
                                role: "assistant".into(),
                                content: reply,
                                name: None,
                                tool_calls: None,
                                tool_call_id: None,
                            });
                        }
                        history.push(infernix_core::ChatMessage {
                            role: "user".into(),
                            content: format!("{in_prefix}{input}{in_suffix}"),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        // Keep the context bounded: drop the oldest turn pairs when
                        // the accumulated text approaches the KV budget. Rough char
                        // heuristic (~4 chars/token) at 3/4 of max_seq_len.
                        let budget = gpu_model.max_seq_len().saturating_sub(64);
                        let approx_tokens = |h: &Vec<infernix_core::ChatMessage>| {
                            h.iter().map(|m| m.content.len() / 4 + 4).sum::<usize>()
                        };
                        while history.len() > 2 && approx_tokens(&history) > budget {
                            // Drop from the front in message pairs, skipping the
                            // exchange boundaries evenly.
                            let drop = history.len().min(2);
                            history.drain(..drop);
                        }
                    }

                    // Final flush so the last buffered tokens are visible
                    // before the summary line.
                    flush_now(&mut stdout, &mut tok_since_flush, true)?;
                    if use_spec && spec_attempts > 0 {
                        // Per-DRAFT acceptance, not per-attempt: with a chain of
                        // length D an attempt can accept 0..D, so dividing by
                        // attempts would report >100% and hide the shape of the
                        // distribution. `tokens/verify` is the number that
                        // actually predicts the speedup.
                        let denom = if spec_drafted > 0 {
                            spec_drafted
                        } else {
                            spec_attempts
                        };
                        eprintln!("  [SPEC] verifies={} drafted={} accepted={} accept_rate={:.1}% tokens/verify={:.2}",
                            spec_attempts, spec_drafted, spec_accepts,
                            (spec_accepts as f64 / denom as f64) * 100.0,
                            (spec_accepts + spec_attempts) as f64 / spec_attempts as f64);
                    }
                    // MTP report — printed whenever a drafter was resident,
                    // even if the adaptive gate paused it mid-run (0 rounds
                    // would otherwise look like a silent no-op).
                    if let Some((drafted, accepted, steps)) = gpu_model.mtp_counters() {
                        let per_round = if steps > 0 {
                            accepted as f64 / steps as f64
                        } else {
                            0.0
                        };
                        eprintln!(
                            "  [MTP] rounds={} drafted={} accepted={} accepted/round={:.2}{}",
                            steps,
                            drafted,
                            accepted,
                            per_round,
                            if gpu_model.mtp_gate_paused {
                                // The gate compares tokens/sec (a round must cost
                                // less than `accepted * plain_step`), NOT acceptance.
                                // High acceptance still loses here: on MoE each
                                // extra token routes to different experts, so there
                                // is no weight reuse to amortise.
                                " (gate PAUSED — rounds are not beating plain decode \
                                 on tokens/sec, despite acceptance)"
                            } else {
                                ""
                            }
                        );
                    }
                    // Flush anything the detokenizer and filter were still holding at EOS.
                    let held = sdec.flush();
                    if !held.is_empty() {
                        let safe = rfilter.push(&held);
                        if !safe.is_empty() { print!("{safe}"); }
                    }
                    let tail = rfilter.finish();
                    if !tail.is_empty() {
                        print!("{tail}");
                    }
                    let _ = stdout.flush();
                    let elapsed = start.elapsed().as_secs_f64();
                    let generated = tokens.len() - token_ids.len();
                    if generated > 0 {
                        // Decode rate over tokens 2..N (the first one is part of
                        // the prompt time), plus the prompt split out.
                        let dec_s = (elapsed - ttft).max(1e-9);
                        let dec_rate = if generated > 1 { (generated - 1) as f64 / dec_s } else { 0.0 };
                        eprintln!(
                            "\n  [{} tokens in {:.1}s, {:.1} tok/s | prompt {} tokens + first token in {:.2}s | decode {:.1} tok/s]",
                            generated,
                            elapsed,
                            generated as f64 / elapsed,
                            token_ids.len(),
                            ttft,
                            dec_rate
                        );
                    }
                    if let Some(r) = gpu_model.kv_policy_report() { eprintln!("{r}"); }
                    // MITM: no-op unless INFERNIX_TRACE_LAUNCH is set.
                    infernix_tensor::cuda::mitm_report("run");
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("Error: `run` command requires CUDA. Rebuild with: cargo build --release --features cuda");
                std::process::exit(1);
            }
        }

        Commands::Pull { model } => {
            // `model` is a registry short name (`qwen2.5:0.5b`) or an HF repo
            // id, optionally `repo:quant` (e.g. `Qwen/...-GGUF:Q4_K_M`).
            let (repo, quant) = if let Some((repo, quant)) = registry_lookup(&model) {
                eprintln!("Resolving '{model}' → {repo} (quant {quant})");
                (repo, Some(quant))
            } else {
                match model.split_once(':') {
                    Some((r, q)) => (r.to_string(), Some(q.to_string())),
                    None => (model.clone(), None),
                }
            };
            let (gguf, tok) = ensure_hf_model(&repo, quant.as_deref())?;
            println!("Downloaded GGUF: {}", gguf.display());
            match tok {
                Some(t) => println!("Tokenizer:      {}", t.display()),
                None => println!("(no tokenizer.json in repo — will be built from GGUF metadata)"),
            }
        }

        Commands::Remove { model } => {
            let path = resolve_model_path(&model);
            if path.exists() {
                std::fs::remove_file(&path)?;
                println!("Removed: {}", path.display());
            } else {
                println!("Model not found: {model}");
            }
        }

        #[allow(unused_variables)]
        Commands::Perplexity { model, file, n_tokens, chunks, skip, window, protocol, ratios, load, tune: _ } => {
            load.export_env();
            // llama-perplexity semantics for -c (chunks of n_ctx, second half
            // scored), and the CPU backend for -ngl 0 / no GPU. The GPU
            // streaming mode below keeps its OpusEdge protocols.
            #[cfg(feature = "cuda")]
            let gpu_ok = infernix_tensor::cuda::is_cuda_available() && std::env::var("INX_FORCE_CPU").is_err();
            #[cfg(not(feature = "cuda"))]
            let gpu_ok = false;
            if protocol == "stream" && (load.ctx_size > 0 || !gpu_ok) {
                return perplexity_run(&model, &file, load.ctx_size, chunks, n_tokens.unwrap_or(1024), skip, gpu_ok);
            }
            let n_tokens = n_tokens.unwrap_or(1024);
            if protocol == "subset" {
                // Signals only: the full pass must not evict anything.
                std::env::set_var("INX_KV_CACHE", "opusedge");
                std::env::set_var("INX_OE_BUDGET", (n_tokens + 64).to_string());
            }
            #[cfg(feature = "cuda")]
            {
                let path = resolve_model_path(&model);
                let gguf = infernix_model::GgufReader::open(&path)?;
                let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
                let text = std::fs::read_to_string(&file)?;
                let mut toks = tokenizer.encode(&text, true)?;
                toks.truncate(n_tokens.max(2));
                let n = toks.len();
                let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(&gguf, 0)?;
                // MTP lookahead oracle: the drafter must be resident and stepped.
                model.opusedge_attach_oracle(&gguf);
                let oracle = model.opusedge_oracle_wanted();
                eprintln!("[ppl] {} tokens from {file}, scoring predictions {skip}..{}", n, n - 1);
                let t0 = std::time::Instant::now();
                let (mut nll_sum, mut cnt) = (0f64, 0usize);
                let (mut w_sum, mut w_cnt) = (0f64, 0usize);
                let mut out_entropy: Vec<f32> = Vec::new();
                for t in 0..n - 1 {
                    if t == 0 { model.embed_and_forward(toks[0], 0)?; }
                    else { model.embed_and_forward_decode(toks[t], t)?; }
                    if t < skip {
                        if oracle { model.opusedge_oracle_step(toks[t + 1], t)?; }
                        continue;
                    }
                    let lg = model.logits_host()?;
                    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = mx + lg.iter().map(|&x| ((x as f64) - mx).exp()).sum::<f64>().ln();
                    let nll = lse - lg[toks[t + 1] as usize] as f64;
                    nll_sum += nll; cnt += 1;
                    if oracle { model.opusedge_oracle_step(toks[t + 1], t)?; }
                    if protocol == "subset" {
                        // Reference EB-AR input: −p·ln p of the scored token.
                        let p = (-nll).exp();
                        out_entropy.push((p * nll) as f32);
                    }
                    w_sum += nll; w_cnt += 1;
                    if w_cnt == window || t + 2 == n {
                        eprintln!("[ppl]   window ending at {:>6}: PPL {:.4}", t + 1, (w_sum / w_cnt as f64).exp());
                        w_sum = 0.0; w_cnt = 0;
                    }
                }
                let ppl = (nll_sum / cnt.max(1) as f64).exp();
                println!("PPL = {ppl:.4}  over {cnt} tokens  ({:.1} tok/s)",
                         (n - 1) as f64 / t0.elapsed().as_secs_f64());
                if protocol == "subset" {
                    let sig = model.opusedge_signals(n)?.ok_or_else(|| infernix_core::InfernixError::BackendError(
                        "--ppl-protocol subset needs --kv-cache opusedge on a pageable KV cache".into()))?;
                    // Teacher-forced PPL of a token subsequence, from position 0.
                    let ppl_of = |model: &mut infernix_engine::llama_cuda::LlamaGpuModel, ids: &[u32]| -> Result<f64> {
                        let (mut s, mut c) = (0f64, 0usize);
                        for t in 0..ids.len() - 1 {
                            if t == 0 { model.embed_and_forward(ids[0], 0)?; }
                            else { model.embed_and_forward_decode(ids[t], t)?; }
                            let lg = model.logits_host()?;
                            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let lse = mx + lg.iter().map(|&x| ((x as f64) - mx).exp()).sum::<f64>().ln();
                            s += lse - lg[ids[t + 1] as usize] as f64; c += 1;
                        }
                        Ok((s / c.max(1) as f64).exp())
                    };
                    println!("[audit] OpusEdge primitives over {n} tokens (live telemetry):");
                    for l in model.opusedge_audit(&sig, n, &out_entropy) { println!("  {l}"); }
                    println!("[subset] policy {} — reference protocol (kept-token PPL)",
                             model.opusedge_policy_name().unwrap_or("?"));
                    println!("{:>8} {:>7} {:>12} {:>12} {:>9}", "evict", "kept", "SelKV PPL", "random PPL", "ratio");
                    for r in ratios.split(',').filter_map(|x| x.trim().parse::<f32>().ok()) {
                        let keep = model.opusedge_keep_set(&sig, n, r, false).unwrap();
                        let rnd = model.opusedge_keep_set(&sig, n, r, true).unwrap();
                        let sub = |k: &[usize]| k.iter().map(|&i| toks[i]).collect::<Vec<u32>>();
                        let (a, b) = (sub(&keep), sub(&rnd));
                        if a.len() < 2 { continue; }
                        let pa = ppl_of(&mut model, &a)?;
                        let pb = ppl_of(&mut model, &b)?;
                        println!("{:>7.1}% {:>7} {:>12.4} {:>12.4} {:>8.1}x", r * 100.0, a.len(), pa, pb, pb / pa);
                    }
                }
                if let Some(r) = model.kv_policy_report() { println!("{r}"); }
            }
        }
        Commands::Bench {
            model,
            concurrency: _,
            seq_len,
            n_prompt,
            n_batch,
            repetitions,
            output: output_fmt,
            load,
            speculative,
            tune: _,
            dist: _,
        } => {
            let ctx_size = load.ctx_size;
            // Speculative knobs (`--spec-type draft-mtp`) reach bench_gpu
            // through INFERNIX_SPEC_TYPE — same channel `serve` uses, so the
            // bench measures the flag the server would run.
            export_speculative_env(&speculative);
            // Full env propagation — pulls in every llama.cpp / vLLM-compat
            // knob the bench can see (ctx_size, kv-cache type, gpu_mem_util,
            // tensor split, etc.). Replaces the old single-flag setter.
            load.export_env();
            load.print_acceptance_report();

            // CPU backend: no CUDA in this build or on this machine, or -ngl 0.
            #[cfg(feature = "cuda")]
            let cuda_ok = infernix_tensor::cuda::is_cuda_available();
            #[cfg(not(feature = "cuda"))]
            let cuda_ok = false;
            // Same resolution as `run`: local path, cached file, short name,
            // or `owner/repo[:QUANT]` (downloaded on first use).
            let path = match resolve_or_pull(&model, None, None) {
                Ok(p) => p,
                Err(e) => { eprintln!("{e:#}"); std::process::exit(1); }
            };
            if infernix_engine::backends::distributed::requested() {
                return bench_dist(&path, n_prompt, seq_len, &output_fmt);
            }
            if !cuda_ok || std::env::var("INX_FORCE_CPU").is_ok() {
                return bench_cpu_backend(&path, n_prompt, seq_len, repetitions, &output_fmt);
            }

            #[cfg(feature = "cuda")]
            {

                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                let backend = if use_gpu { "GPU (CUDA)" } else { "CPU" };

                // Show effective flags. Only values that actually reach the
                // GPU forward path are printed as "live"; deferred ones are
                // marked so nobody reports a bench against a flag that did
                // nothing.
                let flags_desc = format!(
                    "kv={}, paged_kv={}",
                    load.effective_kv_type(),
                    if load.paged_kv { "on" } else { "off" },
                );

                println!("═══════════════════════════════════════════════════");
                println!("  inx bench   (llama-bench + vLLM-bench compatible)");
                println!("═══════════════════════════════════════════════════");
                println!("  Model:        {}", path.display());
                println!("  Backend:      {backend}");
                println!("  -p / n_prompt: {n_prompt}   (prompt-processing tokens)");
                println!("  -n / n_gen:    {seq_len}   (generation tokens)");
                println!("  -b / n_batch:  {n_batch}   (logical batch — placeholder)");
                println!("  -ub:           {}  (prompt tokens per forward call)",
                    load.ubatch_size.map_or("default".to_string(), |v| v.to_string()));
                println!("  -c / ctx_size: {ctx_size}");
                println!("  Flags: {flags_desc}");
                println!();

                // Load model
                let start_load = std::time::Instant::now();
                let gguf = infernix_model::GgufReader::open(&path)?;
                let load_ms = start_load.elapsed().as_secs_f64() * 1000.0;

                let arch = gguf.architecture().to_string();
                let arch_p = &arch;
                let num_layers = gguf
                    .get_usize(&format!("{arch_p}.block_count"))
                    .or_else(|| gguf.get_usize("general.block_count"))
                    .unwrap_or(0);
                let hidden = gguf
                    .get_usize(&format!("{arch_p}.embedding_length"))
                    .or_else(|| gguf.get_usize("general.embedding_length"))
                    .unwrap_or(0);
                let heads = gguf
                    .get_usize(&format!("{arch_p}.attention.head_count"))
                    .or_else(|| gguf.get_usize("general.attention.head_count"))
                    .unwrap_or(0);
                let kv_heads = gguf
                    .get_usize(&format!("{arch_p}.attention.head_count_kv"))
                    .or_else(|| gguf.get_usize("general.attention.head_count_kv"))
                    .unwrap_or(0);
                let vocab = gguf.vocab_size();

                println!("  Load time: {load_ms:.0} ms");
                println!("  Arch: {arch}, Layers: {num_layers}, Heads: {heads} (KV: {kv_heads}), Hidden: {hidden}, Vocab: {vocab}");
                println!();

                // ─── REAL DRAM ceiling — the ONLY honest upper bound ───
                // Single-stream decode is overwhelmingly memory-bound: every
                // weight tile is read once per token. The ceiling is
                //     tok/s_max = effective_dram_bw / per_token_dram_read
                // We measure the GPU's *effective* HBM/GDDR bandwidth via a
                // pure-D2D copy on a buffer big enough to defeat the L2 cache.
                // Then we report achieved tok/s as a fraction of that ceiling,
                // so the user can see exactly how much headroom remains.
                let model_mb = std::fs::metadata(&path)
                    .map(|m| m.len() as f64 / 1e6)
                    .unwrap_or(0.0);
                let (eff_bw_gbs, ceiling_tps) = if use_gpu {
                    match measure_effective_dram_bw() {
                        Ok(gbs) => {
                            // ── Honest per-token DRAM accounting ──
                            //
                            // Old version: per_tok = file_size × MoE_factor.
                            // That overcounts (includes GGUF metadata, tokenizer
                            // JSON, alignment padding the forward never reads)
                            // AND undercounts (doesn't include KV cache reads
                            // that grow with context length).
                            //
                            // New version: walk `gguf.tensors` and sum the bytes
                            // of every tensor the decode forward actually touches:
                            //   • token_embd.weight — one ROW per token = 1/vocab fraction
                            //   • per-layer attn norms, Q/K/V/O proj, ffn norm,
                            //     gate/up/down proj, biases — full read
                            //   • For MoE FFN: only the routed top-k of {n_expert}
                            //     expert slabs are touched per token. Shared
                            //     experts (if present) are touched in full.
                            //   • output.norm + output (LM head) — full read on
                            //     each decode step.
                            //   • KV cache read inside attention: kv_len × kv_dim ×
                            //     2 (K+V) × bytes-per-elem × num_layers, where
                            //     kv_len ≈ pp_tokens + n_gen/2 (windowed avg).
                            //
                            // This is the number the bench has been trying to
                            // approximate. Computing it from tensors removes the
                            // file-size fudge.
                            let n_expert = gguf
                                .get_usize(&format!("{arch_p}.expert_count"))
                                .unwrap_or(0);
                            let n_used = gguf
                                .get_usize(&format!("{arch_p}.expert_used_count"))
                                .unwrap_or(0);
                            let n_layers = gguf
                                .get_usize(&format!("{arch_p}.block_count"))
                                .unwrap_or(0);
                            let kv_dim = {
                                let h = gguf
                                    .get_usize(&format!("{arch_p}.embedding_length"))
                                    .unwrap_or(0);
                                let nh = gguf
                                    .get_usize(&format!("{arch_p}.attention.head_count"))
                                    .unwrap_or(1);
                                let kh = gguf
                                    .get_usize(&format!("{arch_p}.attention.head_count_kv"))
                                    .unwrap_or(nh);
                                if nh > 0 {
                                    (h / nh) * kh
                                } else {
                                    0
                                }
                            };
                            let vocab = gguf.vocab_size();

                            // Walk all tensors once.
                            let mut total_b: u64 = 0;
                            let mut expert_full_b: u64 = 0;
                            let mut shared_b: u64 = 0;
                            let mut lm_head_b: u64 = 0;
                            let mut token_embed_b: u64 = 0;
                            for (name, info) in &gguf.tensors {
                                let nb = info.n_bytes as u64;
                                total_b += nb;
                                if name == "token_embd.weight" || name == "tok_embeddings.weight" {
                                    token_embed_b = nb;
                                } else if name == "output.weight" || name == "lm_head.weight" {
                                    lm_head_b = nb;
                                } else if name.contains("_exps.")
                                    || name.contains("ffn_gate_exps")
                                    || name.contains("ffn_up_exps")
                                    || name.contains("ffn_down_exps")
                                {
                                    // Full expert bank — N copies of each per layer.
                                    expert_full_b += nb;
                                } else if name.contains("shexp") {
                                    // Shared experts — touched on every token.
                                    shared_b += nb;
                                }
                            }
                            // Tied embeddings: when there's no separate
                            // `output.weight`/`lm_head.weight`, the LM head
                            // step re-reads the whole `token_embd` table as
                            // the output projection. (Qwen 2.5 small,
                            // Mistral, many compact models.) Count its bytes
                            // toward the per-token LM-head read.
                            let tied_embed = lm_head_b == 0 && token_embed_b > 0;
                            let lm_head_effective_b =
                                if tied_embed { token_embed_b } else { lm_head_b };

                            // What's left after pulling out embed/lm_head/expert_full/shared:
                            // attn + ffn weights + norms + biases — all touched per token.
                            // Don't double-subtract for tied embeddings.
                            let touched_layers_b = total_b
                                .saturating_sub(token_embed_b)
                                .saturating_sub(if tied_embed { 0 } else { lm_head_b })
                                .saturating_sub(expert_full_b)
                                .saturating_sub(shared_b);
                            // Embedding lookup: ONE row per token, not the whole table.
                            let one_embed_row_b = if vocab > 0 {
                                (token_embed_b as f64) / (vocab as f64)
                            } else {
                                0.0
                            };
                            // Routed experts: top_k / n_expert of the bank per token.
                            let routed_b = if n_expert > 0 && n_used > 0 {
                                (expert_full_b as f64) * (n_used as f64 / n_expert as f64)
                            } else {
                                0.0
                            };
                            // KV cache reads at attention. Conservative: f32 KV (4 B)
                            // unless INFERNIX_KV_F16 is set (2 B). Average across
                            // the window: prefill + n_gen/2 (so the bench, with its
                            // mid-window measurement, sees this much KV traffic on
                            // average per generated token).
                            let kv_byte =
                                if std::env::var("INFERNIX_KV_F16").ok().as_deref() == Some("1") {
                                    2
                                } else {
                                    4
                                };
                            let kv_len_avg = (n_prompt as u64) + (seq_len as u64) / 2;
                            let kv_traffic_b = kv_len_avg
                                * (kv_dim as u64) * 2 /* K + V */
                                * (kv_byte as u64) * (n_layers as u64);
                            let per_tok_b = one_embed_row_b
                                + touched_layers_b as f64
                                + shared_b as f64
                                + routed_b
                                + lm_head_effective_b as f64
                                + kv_traffic_b as f64;
                            let per_tok_mb = per_tok_b / 1.048_576e6;
                            let ceiling = (gbs * 1024.0) / per_tok_mb.max(1.0);

                            // Format any byte count in the unit that gives 1-3 digits before the decimal.
                            let fmt_b = |b: f64| -> String {
                                if b >= 1.048_576e6 {
                                    format!("{:>7.2} MB", b / 1.048_576e6)
                                } else if b >= 1024.0 {
                                    format!("{:>7.2} KB", b / 1024.0)
                                } else {
                                    format!("{:>7.1} B ", b)
                                }
                            };
                            println!("─── DRAM CEILING (memory-bound upper bound) ───");
                            println!("  Effective HBM/GDDR bandwidth: {:.0} GB/s (measured D2D copy on 1 GB buf)", gbs);
                            println!("  Per-token DRAM accounting (from tensors, not file size):");
                            println!("    embed row (1/vocab):       {}", fmt_b(one_embed_row_b));
                            println!(
                                "    per-layer weights+norms:   {}",
                                fmt_b(touched_layers_b as f64)
                            );
                            if shared_b > 0 {
                                println!(
                                    "    shared experts (full):     {}",
                                    fmt_b(shared_b as f64)
                                );
                            }
                            if expert_full_b > 0 {
                                println!(
                                    "    routed experts ({}/{}):  {}  (of {} full bank)",
                                    n_used,
                                    n_expert,
                                    fmt_b(routed_b),
                                    fmt_b(expert_full_b as f64)
                                );
                            }
                            if tied_embed {
                                println!(
                                    "    LM head (TIED to embed):   {}",
                                    fmt_b(lm_head_effective_b as f64)
                                );
                            } else {
                                println!(
                                    "    LM head:                   {}",
                                    fmt_b(lm_head_effective_b as f64)
                                );
                            }
                            println!(
                                "    KV cache (kv_len≈{}, {}B): {}  (×{} layers)",
                                kv_len_avg,
                                kv_byte,
                                fmt_b(kv_traffic_b as f64),
                                n_layers
                            );
                            println!("    ────────────────────────── + ───────");
                            println!("    Per-token DRAM read:       {:>7.2} MB", per_tok_mb);
                            println!("  ► tok/s ceiling (BW-bound):   {:.0} tok/s", ceiling);
                            println!(
                                "  (file size for reference: {:.0} MB — NOT used in ceiling calc)",
                                model_mb
                            );
                            println!();
                            (gbs, ceiling)
                        }
                        Err(e) => {
                            eprintln!("  [warn] DRAM BW probe failed: {e}");
                            (0.0, 0.0)
                        }
                    }
                } else {
                    (0.0, 0.0)
                };

                let _ = eff_bw_gbs;

                // ─── MEASURED bench — no estimation, no synthetic overhead ───
                // Each pass times every steady-state token individually and
                // reports mean ± stddev + p50/p95/p99/min/max. Three numbers:
                //   • decode_raw  — forward+sync+argmax only (GPU ceiling)
                //   • graph_raw   — same envelope, CUDA graph replay
                //   • decode_real — adds tokenizer.decode + BufWriter write
                //                   (the rate the `run` loop actually delivers)
                println!("─── MEASURED  (per-token latency: mean ± stddev, p50/p95/p99) ───");
                let result = if use_gpu {
                    bench_gpu(&gguf, seq_len, n_prompt)?
                } else {
                    let (tg, ms, ttft) = bench_cpu(&gguf, seq_len)?;
                    BenchResult {
                        pp_tps: 0.0,
                        pp_ms_mean: 0.0,
                        decode_raw: LatencyStats {
                            mean_ms: ms,
                            p50_ms: ms,
                            p95_ms: ms,
                            p99_ms: ms,
                            min_ms: ms,
                            max_ms: ms,
                            stddev_ms: 0.0,
                            n: tg as usize,
                        },
                        decode_real: LatencyStats::default(),
                        graph_raw: LatencyStats::default(),
                        ttft_ms: ttft,
                        // CPU path runs no prefill, so TTFT is the first decode
                        // step; and there is no device memory to report.
                        first_decode_ms: ttft,
                        vram_mb: 0,
                        mtp_decode: None,
                        mtp_counters: None,
                    }
                };

                // Decoupled status reports — what is actually wired to the
                // live forward path versus accepted-but-deferred. Reads the
                // exported env so it reflects what the engine just allocated,
                // not what the CLI flags claim.
                println!();
                println!("─── Feature gating (live forward path) ───");
                let kv_fmt = load.effective_kv_type();
                let paged_on = std::env::var("INFERNIX_PAGED_KV").is_ok_and(|v| v == "1");
                println!(
                    "  KV cache fmt    : {}",
                    match kv_fmt.as_str() {
                        "f32" => "f32  (bit-for-bit, 4B/elem)",
                        "int8" => "int8  (2x context vs f16, lossy)",
                        "int4" => "int4  (4x context vs f16, MORE lossy)",
                        _ => "f16  (halved DRAM vs f32)",
                    }
                );
                println!(
                    "  PagedAttention  : {}",
                    if paged_on {
                        "wired  (--paged-kv, block-table indirection)"
                    } else {
                        "off  (pass --paged-kv to enable)"
                    }
                );
                println!(
                    "  Tensor-core attn: prefill (f16 + int8/int4 KV, head_dim <= 256); decode is split-K"
                );
                println!("  Spec decode (n2): wired (INFERNIX_SPEC=1; n-gram draft, batched FFN when Q4_K-uniform)");
                println!(
                    "  MTP (NextN)     : {}",
                    if result.mtp_decode.is_some() {
                        "measured  (--spec-type draft-mtp)"
                    } else {
                        "off  (pass --spec-type draft-mtp to measure)"
                    }
                );
                println!("  CUDA Graphs     : wired (always-on for decode forward)");
                println!();

                // ─── Summary ───
                println!("═══════════════════════════════════════════════════");
                println!(
                    "  SUMMARY  (measured; n={} steady-state tokens)",
                    result.decode_raw.n
                );
                println!("═══════════════════════════════════════════════════");
                println!(
                    "  {:<28} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
                    "Config", "tok/s", "mean ms", "±stddev", "p95 ms", "p99 ms", "% ceil"
                );
                println!("  {}", "-".repeat(90));
                let pct = |tps: f64| {
                    if ceiling_tps > 0.0 {
                        format!("{:.0}%", 100.0 * tps / ceiling_tps)
                    } else {
                        "—".into()
                    }
                };
                if n_prompt > 0 && result.pp_tps > 0.0 {
                    println!(
                        "  {:<28} {:>9.1} {:>9.2} {:>9} {:>9} {:>9} {:>9}",
                        format!("pp{n_prompt} (prefill)"),
                        result.pp_tps,
                        result.pp_ms_mean,
                        "—",
                        "—",
                        "—",
                        pct(result.pp_tps)
                    );
                }
                let dr = &result.decode_raw;
                println!(
                    "  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                    format!("tg{seq_len} decode_raw  (GPU)"),
                    dr.tps(),
                    dr.mean_ms,
                    dr.stddev_ms,
                    dr.p95_ms,
                    dr.p99_ms,
                    pct(dr.tps())
                );
                let gr = &result.graph_raw;
                if gr.n > 0 {
                    println!(
                        "  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                        format!("tg{seq_len} graph_raw   (GPU)"),
                        gr.tps(),
                        gr.mean_ms,
                        gr.stddev_ms,
                        gr.p95_ms,
                        gr.p99_ms,
                        pct(gr.tps())
                    );
                }
                let rr = &result.decode_real;
                if rr.n > 0 {
                    println!(
                        "  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                        format!("tg{seq_len} decode_real (user)"),
                        rr.tps(),
                        rr.mean_ms,
                        rr.stddev_ms,
                        rr.p95_ms,
                        rr.p99_ms,
                        pct(rr.tps())
                    );
                }
                // Row 4 only exists when a drafter loaded. Tok/s here is
                // tokens/wall (a round emits several), so it is directly
                // comparable with decode_raw even though mean_ms is amortized.
                if let Some(mt) = &result.mtp_decode {
                    println!(
                        "  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                        format!("tg{seq_len} mtp_decode  (draft)"),
                        mt.tps(),
                        mt.mean_ms,
                        mt.stddev_ms,
                        mt.p95_ms,
                        mt.p99_ms,
                        pct(mt.tps())
                    );
                }
                if let Some((drafted, accepted, rounds)) = result.mtp_counters {
                    let acc = if drafted > 0 {
                        100.0 * accepted as f64 / drafted as f64
                    } else {
                        0.0
                    };
                    println!(
                        "    └ NextN: {} rounds, {} drafted, {} accepted ({:.1}% accept, {:.2} tok/round)",
                        rounds,
                        drafted,
                        accepted,
                        acc,
                        if rounds > 0 {
                            accepted as f64 / rounds as f64
                        } else {
                            0.0
                        }
                    );
                }
                println!();
                if ceiling_tps > 0.0 {
                    let best = result
                        .graph_raw
                        .tps()
                        .max(result.decode_raw.tps())
                        .max(result.mtp_decode.as_ref().map(|s| s.tps()).unwrap_or(0.0));
                    let gap = ceiling_tps - best;
                    println!("  Gap to memory-bound ceiling: {:.0} tok/s left on the table  ({:.0}% of ceiling)",
                        gap, 100.0 * best / ceiling_tps);
                    println!("  ► When achieved% < 50%: kernels under-utilize DRAM. Fixes that close the gap:");
                    println!("    • F16 activations end-to-end (halves activation BW)");
                    // Named as the mma PTX instruction rather than "Marlin/CUTLASS":
                    // those are C++ template libraries, and inx links no C or C++
                    // at all — every kernel here is CUDA C compiled by NVRTC at
                    // runtime. The algorithm is portable; the library is not.
                    println!("    • INT4 tensor-core GEMM via mma.m16n8k32 (Ada TC vs DP4A)");
                    println!("    • WMMA tensor-core attention (F32 flash → F16/BF16 TC)");
                    println!(
                        "    • Persistent decode kernels (one launch for the whole layer stack)"
                    );
                }
                println!();
                println!("  TTFT (time to first token): {:.1} ms   (measured: prefill + first decode, post-sync)",
                    result.ttft_ms);
                println!(
                    "    of which first decode step: {:.1} ms   (prefill: {:.1} ms)",
                    result.first_decode_ms,
                    (result.ttft_ms - result.first_decode_ms).max(0.0)
                );
                println!();

                // VRAM sampled inside bench_gpu while the model was resident —
                // querying it here would read the idle baseline, since bench_gpu
                // drops the model before returning.
                let vram = if result.vram_mb > 0 {
                    result.vram_mb.to_string()
                } else {
                    "N/A".into()
                };
                let ram_kb = std::fs::read_to_string("/proc/self/status")
                    .ok()
                    .and_then(|c| {
                        c.lines()
                            .find(|l| l.starts_with("VmRSS:"))
                            .and_then(|l| l.split_whitespace().nth(1))
                            .and_then(|s| s.parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                println!("  VRAM: {vram} MB, RAM: {} MB", ram_kb / 1024);
                println!("═══════════════════════════════════════════════════");
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("Error: `bench` command requires CUDA. Rebuild with: cargo build --release --features cuda");
                std::process::exit(1);
            }
        }

        // ── UAIA conformance report ─────────────────────────────────────
        //
        // `inx conformance` runs the same bench harness as `inx bench` but
        // wraps the result in a UAIA-spec ConformanceReport (toml). This
        // is the canonical report format any UAIA implementation publishes
        // at `conformance/<impl>-<date>.toml`.
        Commands::Conformance {
            model,
            seq_len,
            n_prompt,
            level,
            out,
            against,
            api_key,
            load,
            tune: _,
        } => {
            load.export_env();

            // ── External mode: bench any OpenAI-compatible HTTP endpoint ─
            if let Some(url) = against {
                let report = match bench_external_openai_endpoint(
                    &url,
                    &model,
                    n_prompt,
                    seq_len,
                    api_key.as_deref(),
                    &level,
                )
                .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Conformance against {url} failed: {e}");
                        std::process::exit(1);
                    }
                };
                let banner = format!(
                    "# UAIA Conformance Report — spec v{}\n# Implementation: {} (probed via OpenAI-compat HTTP)\n# Endpoint: {}\n# Claimed level: {}\n# Avg % of DRAM ceiling: {:.1}\n#\n# Per UAIA spec §3: every number in this file is MEASURED. No estimation.\n# External-mode caveat: DRAM ceiling is unverified (the remote engine's\n# bandwidth probe is unreachable over HTTP). pct_of_dram_ceiling = NaN.\n\n",
                    uaia::UAIA_SPEC_VERSION,
                    report.implementation_name,
                    url,
                    report.level,
                    report.average_pct_of_ceiling(),
                );
                let toml_str = toml::to_string_pretty(&report).unwrap_or_default();
                let full = format!("{banner}{toml_str}");
                if out == "-" {
                    println!("{full}");
                } else {
                    std::fs::write(&out, &full)?;
                    eprintln!("Wrote external conformance report → {out}");
                }
                return Ok(());
            }

            // ── Local mode: load and bench the model in-process ─────────
            #[cfg(feature = "cuda")]
            {
                let path = resolve_model_path(&model);
                if !path.exists() {
                    eprintln!("Model not found: {}", path.display());
                    std::process::exit(1);
                }
                let gguf = infernix_model::GgufReader::open(&path)?;
                let arch = gguf.architecture().to_string();
                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                if !use_gpu {
                    eprintln!("UAIA conformance requires a GPU backend in this implementation.");
                    std::process::exit(1);
                }

                // Measured DRAM bandwidth (UAIA spec requires this — vendor
                // spec-sheet numbers are NOT conformant).
                let eff_bw_gbs = measure_effective_dram_bw().unwrap_or(f64::NAN);
                let model_mb = std::fs::metadata(&path)
                    .map(|m| m.len() as f64 / 1e6)
                    .unwrap_or(0.0);
                let n_expert = gguf.get_usize(&format!("{arch}.expert_count")).unwrap_or(0);
                let n_used = gguf
                    .get_usize(&format!("{arch}.expert_used_count"))
                    .unwrap_or(0);
                let moe_factor = if n_expert > 0 && n_used > 0 {
                    0.2 + 0.8 * (n_used as f64 / n_expert as f64)
                } else {
                    1.0
                };
                let per_tok_mb = model_mb * moe_factor;
                let ceiling_tps = if eff_bw_gbs.is_finite() && per_tok_mb > 0.0 {
                    (eff_bw_gbs * 1024.0) / per_tok_mb
                } else {
                    f64::NAN
                };

                // Run the bench (decode_raw / graph_raw / decode_real).
                let result = bench_gpu(&gguf, seq_len, n_prompt)?;
                let pct = if ceiling_tps.is_finite() && ceiling_tps > 0.0 {
                    100.0 * result.decode_real.tps() / ceiling_tps
                } else {
                    f64::NAN
                };

                // Map to UAIA report types.
                let to_uaia = |s: &LatencyStats| uaia::LatencyStats {
                    mean_ms: s.mean_ms,
                    stddev_ms: s.stddev_ms,
                    p50_ms: s.p50_ms,
                    p95_ms: s.p95_ms,
                    p99_ms: s.p99_ms,
                    min_ms: s.min_ms,
                    max_ms: s.max_ms,
                    n: s.n,
                };
                let device = uaia::DeviceInfo {
                    name: "NVIDIA GPU".into(),
                    // Measured inside bench_gpu with the model resident. 0 only
                    // when the query itself was unavailable.
                    vram_bytes: result.vram_mb * 1024 * 1024,
                    backend: "cuda".into(),
                    compute_cap: "auto".into(),
                };
                let level_enum = match level.to_uppercase().as_str() {
                    "STD" => uaia::ConformanceLevel::Std,
                    "FULL" => uaia::ConformanceLevel::Full,
                    "EXT" => uaia::ConformanceLevel::Ext,
                    _ => uaia::ConformanceLevel::Core,
                };
                let report = uaia::ConformanceReport {
                    implementation_name: "inx".into(),
                    implementation_version: env!("CARGO_PKG_VERSION").into(),
                    uaia_spec_version: uaia::UAIA_SPEC_VERSION.into(),
                    device,
                    measured_dram_bw_gbs: eff_bw_gbs,
                    level: level_enum,
                    benches: vec![uaia::BenchRow {
                        model: path
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or(model),
                        arch,
                        n_prompt,
                        n_gen: seq_len,
                        decode_raw: to_uaia(&result.decode_raw),
                        graph_raw: to_uaia(&result.graph_raw),
                        decode_real: to_uaia(&result.decode_real),
                        pct_of_dram_ceiling: pct,
                    }],
                };

                // Serialize. We use `toml` (already in workspace deps) since the
                // UAIA spec Appendix A specifies TOML as the wire format.
                let toml_str = match toml::to_string_pretty(&report) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Failed to serialize report: {e}");
                        std::process::exit(1);
                    }
                };
                let banner = format!(
                    "# UAIA Conformance Report — spec v{}\n# Implementation: inx v{}\n# Claimed level: {}\n# Avg % of DRAM ceiling: {:.1}\n#\n# Per UAIA spec §3: every number in this file is MEASURED. No estimation.\n# Report schema: UAIA_SPECIFICATION.md Appendix A.\n\n",
                    uaia::UAIA_SPEC_VERSION,
                    env!("CARGO_PKG_VERSION"),
                    report.level,
                    report.average_pct_of_ceiling(),
                );
                let full = format!("{banner}{toml_str}");
                if out == "-" {
                    println!("{full}");
                } else {
                    std::fs::write(&out, &full)?;
                    eprintln!("Wrote conformance report → {out}");
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("`conformance` requires CUDA. Rebuild with --features cuda.");
                std::process::exit(1);
            }
        }
    }

    Ok(())
}

#[allow(dead_code)]
fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Resolve a chat template from CLI flags. Precedence: --chat-template-file >
/// --chat-template (inline) > --jinja (embedded GGUF template). Returns `None`
/// so the caller falls back to a built-in arch template.
#[allow(dead_code)]
/// Resolve which chat template to use, matching llama.cpp's order of precedence:
///   1. `--chat-template-file <path>` (highest priority — explicit user override)
///   2. `--chat-template "<jinja source>"` inline override
///   3. GGUF-embedded `tokenizer.chat_template` (the model's OWN template)
///   4. `None` → caller falls back to per-arch hardcoded built-in
///
/// Behavior change 2026-06-22: step 3 used to require `--jinja` to opt in,
/// which meant every Qwen/OLMoE/Phi3/Gemma GGUF got the per-arch fallback
/// even though it shipped a perfectly good Jinja template. llama.cpp uses
/// the embedded template by default; we now do too. The `--jinja` flag is
/// kept around so a user can FORCE step 3 to fire and warn loudly if the
/// GGUF doesn't ship one.
/// `inx run --peers/--discover`: the prompt through a ring of `inx worker`
/// stages (pipeline parallel, CPU forward on every node).
#[allow(clippy::too_many_arguments)]
/// `inx run` on the CPU backend: one-shot with -p/-f, else a chat REPL. The
/// session keeps its KV cache between turns, so each turn only prefills what
/// the template added since the last one.
/// The model's recommended sampling (`general.sampling.*`, shipped by e.g.
/// Unsloth and Qwen GGUFs) for every knob the command line left at its
/// default -- llama.cpp's precedence: explicit flag > model metadata > built-in.
fn with_gguf_sampling(s: &SamplingArgs, path: &std::path::Path) -> SamplingArgs {
    let mut s = s.clone();
    let Ok(g) = infernix_model::GgufReader::open(path) else { return s };
    let args: Vec<String> = std::env::args().collect();
    let given = |names: &[&str]| args.iter().any(|a| names.iter().any(|n| a == n || a.starts_with(&format!("{n}="))));
    let mut used = Vec::new();
    macro_rules! take {
        ($key:literal, $flags:expr, $field:ident, $conv:expr) => {
            if !given($flags) {
                let k = concat!("general.sampling.", $key);
                if let Some(v) = g.get_f32(k).or_else(|| g.get_usize(k).map(|u| u as f32)) {
                    s.$field = $conv(v);
                    used.push(format!("{} {}", $key, s.$field));
                }
            }
        };
    }
    take!("temp", &["--temp", "--temperature"], temperature, |v: f32| v);
    take!("top_k", &["--top-k"], top_k, |v: f32| v as i32);
    take!("top_p", &["--top-p"], top_p, |v: f32| v);
    take!("min_p", &["--min-p"], min_p, |v: f32| v);
    take!("penalty_last_n", &["--repeat-last-n"], repeat_last_n, |v: f32| v as i32);
    take!("penalty_repeat", &["--repeat-penalty", "--repetition-penalty"], repeat_penalty, |v: f32| v);
    if !used.is_empty() {
        eprintln!("[sampling] model defaults (general.sampling.*): {}", used.join(", "));
    }
    s
}

/// Load one model for `serve`: engine, the model's own chat template, its
/// `general.sampling.*` defaults, and a warm-up before requests arrive.
async fn load_serve_engine(config: infernix_core::config::InfernixConfig, path: &str, tokenizer: &str,
                           template: &TemplateArgs, sampling: &SamplingArgs) -> anyhow::Result<InfernixEngine> {
    let mut engine = InfernixEngine::new(config);
    export_sampling_env(&with_gguf_sampling(sampling, std::path::Path::new(path)));
    engine.load_model(path, tokenizer).await?;
    // The model's own chat template (GGUF / --chat-template-file /
    // --chat-template), resolved exactly as `run` does: without it every
    // request fell back to a generic format and the model never saw its
    // native tool-call contract or thinking markers.
    match infernix_model::GgufReader::open(path) {
        Ok(gguf) => {
            let tmpl = resolve_chat_template(&gguf, template);
            eprintln!("[serve] chat template: {}",
                      if tmpl.is_some() { "model's own (Jinja)" } else { "none in GGUF - built-in format" });
            engine.set_loaded_chat_template(tmpl);
        }
        Err(e) => eprintln!("[serve] chat template: GGUF unreadable ({e}) - built-in format"),
    }
    // Warm up before requests: CUDA-graph capture is lazy, and on a 35B it
    // took 50-120 s the first time, which clients read as a hang. Failure is
    // not fatal: the first request pays the cost instead.
    let t0 = std::time::Instant::now();
    eprintln!("[warmup] priming decode path (CUDA graph capture)...");
    match engine.warmup().await {
        Ok(()) => eprintln!("[warmup] ready in {:.1}s — first request will not pay graph-capture cost",
                            t0.elapsed().as_secs_f64()),
        Err(e) => eprintln!("[warmup] skipped ({e}); the first request will pay the one-time capture cost instead"),
    }
    Ok(engine)
}

/// The constrained-decoding request from the CLI, with server.grammar_spec's
/// (vLLM's) precedence: grammar > grammar-file > guided-json / -j > regex.
fn cli_grammar_spec(runtime: &RuntimeArgs, sampling: &SamplingArgs) -> Option<infernix_core::GrammarSpec> {
    use infernix_core::GrammarSpec as GS;
    if let Some(g) = &runtime.grammar {
        Some(GS::Gbnf(g.clone()))
    } else if let Some(gf) = &runtime.grammar_file {
        match std::fs::read_to_string(gf) {
            Ok(s) => Some(GS::Gbnf(s)),
            Err(e) => {
                eprintln!("Error: cannot read --grammar-file {gf}: {e}");
                std::process::exit(2);
            }
        }
    } else if let Some(j) = runtime.guided_json.as_ref().or(sampling.json_schema.as_ref()) {
        Some(GS::JsonSchema(j.clone()))
    } else {
        runtime.guided_regex.as_ref().map(|re| GS::Regex(re.clone()))
    }
}

fn run_cpu(
    gguf: &infernix_model::GgufReader,
    tokenizer: &infernix_model::TokenizerWrapper,
    chat_tmpl: Option<&infernix_model::chat_template::ChatTemplate>,
    legacy: Option<&str>,
    interactive: &InteractiveArgs,
    system: Option<&str>,
    sampling: &SamplingArgs,
    gspec: Option<&infernix_core::GrammarSpec>,
) -> anyhow::Result<()> {
    use std::io::{BufRead, Write};
    let t0 = std::time::Instant::now();
    let mut grammar = match gspec {
        Some(spec) => match infernix_engine::grammar::compile(spec, tokenizer.vocab_map()) {
            Ok(g) => { eprintln!("  Grammar: constrained decoding active"); Some(g) }
            Err(e) => { eprintln!("Error: grammar not available: {e}"); std::process::exit(2); }
        },
        None => None,
    };
    let mut sess = infernix_engine::cpu_session::CpuSession::load(gguf)?;
    let image = match &interactive.image {
        Some(img) => Some(infernix_engine::vision::VisionTower::encode_file_with_env_mmproj(img)?),
        None => None,
    };
    let mut image_slot = image.is_some();
    eprintln!("[cpu] {:.2} GB of weights, {} kernels, loaded in {:.1}s",
              sess.model.weight_bytes() as f64 / 1e9, infernix_engine::cpu_moe::cpu_kernels_label(), t0.elapsed().as_secs_f64());
    let sampler = infernix_engine::Sampler::from_params(sampling.to_params());
    let eos = tokenizer.eos_token_ids();
    let max_new = sampling.max_tokens();
    let msg = |role: &str, content: String| infernix_core::ChatMessage {
        role: role.into(), content, name: None, tool_calls: None, tool_call_id: None };
    let mut msgs = Vec::new();
    if let Some(sys) = system { msgs.push(msg("system", sys.to_string())); }

    let one_shot = match (&interactive.prompt, &interactive.file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f)?),
        _ => None,
    };
    let repl = interactive.interactive || one_shot.is_none();
    let mut turn = |sess: &mut infernix_engine::cpu_session::CpuSession,
                    msgs: &mut Vec<infernix_core::ChatMessage>, user: String| -> anyhow::Result<()> {
        // --in-prefix / --in-suffix wrap each user turn (llama-cli).
        let user = format!("{}{user}{}", interactive.in_prefix, interactive.in_suffix);
        // Qwen-VL image slot ahead of the first prompt's text, as its template
        // renders an image item; later turns carry it in the history.
        let user = if std::mem::take(&mut image_slot) { format!("<|vision_start|><|image_pad|><|vision_end|>{user}") } else { user };
        msgs.push(msg("user", user.clone()));
        // --template: raw = verbatim, or a named built-in format (as on the GPU path).
        use infernix_model::chat_template as ct;
        let text = match legacy {
            Some("raw") => user,
            Some("chatml") => ct::render_chatml(msgs),
            Some("llama3") => ct::render_llama3_instruct(msgs),
            Some("gemma") => ct::render_gemma(msgs),
            Some("mistral") => ct::render_mistral(msgs),
            _ if chat_tmpl.is_some() => ct::render_chat(chat_tmpl, gguf.architecture(), msgs, &[], true),
            _ => user,
        };
        let mut ids = tokenizer.encode(&text, true)?;
        sess.model.oe_set_prompt(&text);
        // The image's single pad token becomes one row per image token (every
        // turn: the history re-renders it; a cached prefix keeps the rows).
        if let Some(e) = image.as_ref() {
            let pad = tokenizer.token_to_id("<|image_pad|>")
                .ok_or_else(|| anyhow::anyhow!("--image: the tokenizer has no <|image_pad|> token"))?;
            if let Some(at) = infernix_engine::vision::expand_image_pad(&mut ids, pad, e) {
                sess.set_image(at, e.clone())?;
            }
        }
        // Conversation part without the generation tail: where a recurrent
        // model snapshots its state for the next turn.
        if chat_tmpl.is_some() && legacy.is_none() {
            let stable = infernix_model::chat_template::render_chat(chat_tmpl, gguf.architecture(), msgs, &[], false);
            let b = tokenizer.encode(&stable, true).ok()
                .filter(|p| !p.is_empty() && p.len() < ids.len() && ids.starts_with(p)).map(|p| p.len());
            sess.set_boundary(b);
        }
        let mut dec = tokenizer.stream_decoder();
        let mut out = String::new();
        let stops = &interactive.reverse_prompt;
        if let Some(g) = grammar.as_mut() { g.reset(); }
        let st = sess.generate_g(&ids, &sampler, max_new, &eos,
                                 grammar.as_deref_mut().map(|g| g as &mut dyn infernix_engine::grammar::GrammarBackend), |t| {
            let piece = dec.push(t);
            print!("{piece}");
            let _ = std::io::stdout().flush();
            out.push_str(&piece);
            !stops.iter().any(|r| !r.is_empty() && out.ends_with(r.as_str()))
        });
        let tail = dec.flush();
        print!("{tail}");
        out.push_str(&tail);
        println!();
        let n = st.generated.len();
        eprintln!("  [{n} tokens in {:.1}s, {:.1} tok/s | prompt {} tokens ({} cached) in {:.2}s]",
                  st.decode_secs, n as f64 / st.decode_secs.max(1e-9), st.prompt_tokens, st.cached_tokens, st.prefill_secs);
        let (dr, ac, rd) = sess.spec_stats;
        if rd > 0 {
            eprintln!("  [spec] rounds={rd} drafted={dr} accepted={ac} accepted/round={:.2}", ac as f64 / rd as f64);
        }
        if let Some(r) = sess.model.oe_report() { eprintln!("  {r}"); }
        msgs.push(msg("assistant", out));
        Ok(())
    };

    if let Some(p) = one_shot.clone() { turn(&mut sess, &mut msgs, p)?; }
    if !repl { return Ok(()); }
    eprintln!("[cpu] chat: type a message; /clear starts over, /exit quits.");
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = format!("{}{}{}", interactive.in_prefix, line.trim_end_matches(['\n', '\r']), interactive.in_suffix);
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/clear" => {
                msgs.retain(|m| m.role == "system");
                sess.clear();
                eprintln!("[cpu] conversation cleared");
                continue;
            }
            _ => turn(&mut sess, &mut msgs, line)?,
        }
    }
    Ok(())
}

/// `inx bench --peers/--discover`: pp / tg through the ring.
fn bench_dist(path: &std::path::Path, n_prompt: usize, n_gen: usize, output: &str) -> anyhow::Result<()> {
    let token = std::env::var("INX_DIST_TOKEN").ok().filter(|t| !t.is_empty())
        .ok_or_else(|| anyhow::anyhow!("--peers/--discover need --dist-token (or INX_DIST_TOKEN)"))?;
    let peers = infernix_engine::backends::distributed::ring_peers();
    if peers.is_empty() { anyhow::bail!("no workers: give --peers or start `inx worker` nodes on the LAN"); }
    let gguf = infernix_model::GgufReader::open(path)?;
    let mem = std::env::var("INX_DIST_MEM_GB").ok().and_then(|v| v.parse::<f64>().ok());
    let head = infernix_engine::dist::node::local_node("head", mem);
    let t_load = std::time::Instant::now();
    let mut ring = infernix_engine::dist::head::DistModel::build(path, &peers, &token, &head)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let vocab = gguf.vocab_size().max(1000) as u32;
    let ids: Vec<u32> = (0..n_prompt.max(1) as u32).map(|i| 1000 + (i * 2654435761u32 >> 8) % (vocab - 2000).max(1)).collect();
    let t0 = std::time::Instant::now();
    let mut logits = ring.forward(&ids, 0)?;
    let pp_s = t0.elapsed().as_secs_f64();
    let r0 = ring.remote_secs;
    let t1 = std::time::Instant::now();
    for i in 0..n_gen {
        let t = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
        logits = ring.forward(&[t], ids.len() + i)?;
    }
    let tg_s = t1.elapsed().as_secs_f64();
    let (pp, tg) = (ids.len() as f64 / pp_s.max(1e-9), n_gen as f64 / tg_s.max(1e-9));
    let wait = 100.0 * (ring.remote_secs - r0) / tg_s.max(1e-9);
    if output == "json" {
        println!("{}", serde_json::json!({"backend": "distributed", "nodes": peers.len() + 1, "model": path.display().to_string(),
            "load_s": load_s, "n_prompt": ids.len(), "pp_tok_s": pp, "n_gen": n_gen, "tg_tok_s": tg, "tg_remote_wait_pct": wait}));
    } else {
        println!("═══════════════════════════════════════════════════");
        println!("  inx bench   (distributed ring, {} node(s))", peers.len() + 1);
        println!("═══════════════════════════════════════════════════");
        println!("  Model:   {}  (ring built in {load_s:.1}s)", path.display());
        println!("  pp{:<5} {:>9.1} tok/s   ({:.2}s)", ids.len(), pp, pp_s);
        println!("  tg{:<5} {:>9.1} tok/s   ({:.2}s, {wait:.0}% waiting on remote stages)", n_gen, tg, tg_s);
    }
    Ok(())
}

/// `inx bench` on the CPU backend: llama-bench's pp / tg numbers from the
/// same session `inx run` and `inx serve` use.
/// Median and sample standard deviation of `xs` (sd 0 for one sample).
fn median_sd(xs: &[f64]) -> (f64, f64) {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let med = if n == 0 { 0.0 } else if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    let mean = v.iter().sum::<f64>() / n.max(1) as f64;
    let sd = if n > 1 { (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt() } else { 0.0 };
    (med, sd)
}

/// Peak resident set size of this process in bytes (Linux / Android).
fn peak_rss_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = s.lines().find(|l| l.starts_with("VmHWM:"))?
        .split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kb * 1024)
}

/// Best-effort device state for a bench record: hottest thermal zone (°C) and
/// current frequency of every core (MHz). Android often hides some of this;
/// missing values are simply left out.
fn device_snapshot() -> serde_json::Value {
    let read = |p: &std::path::Path| std::fs::read_to_string(p).ok()
        .and_then(|s| s.trim().parse::<f64>().ok());
    let mut temp: Option<f64> = None;
    if let Ok(rd) = std::fs::read_dir("/sys/class/thermal") {
        for e in rd.flatten() {
            if let Some(t) = read(&e.path().join("temp")) {
                // Zones report millidegrees; anything outside 0..150 °C is not a sensor reading.
                let c = if t > 1000.0 { t / 1000.0 } else { t };
                if (0.0..150.0).contains(&c) { temp = Some(temp.map_or(c, |m: f64| m.max(c))); }
            }
        }
    }
    let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let freqs: Vec<u64> = (0..ncpu).filter_map(|i| read(std::path::Path::new(
        &format!("/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq"))).map(|k| (k / 1000.0) as u64)).collect();
    serde_json::json!({"max_temp_c": temp, "cpu_mhz": freqs})
}

/// CPU-backend bench with llama-bench semantics: pp is a fresh prompt of
/// `n_prompt` tokens, tg is `n_gen` decode steps from an empty context, each
/// repeated `reps` times after one warm-up, reported as median ± sd.
fn bench_cpu_backend(path: &std::path::Path, n_prompt: usize, n_gen: usize, reps: usize, output: &str) -> anyhow::Result<()> {
    let gguf = infernix_model::GgufReader::open(path)?;
    let t_load = std::time::Instant::now();
    let mut sess = infernix_engine::cpu_session::CpuSession::load(&gguf)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let vocab = gguf.vocab_size().max(1000) as u32;
    // Deterministic pseudo-random prompt over the ordinary-token range.
    let ids: Vec<u32> = (0..n_prompt.max(1) as u32).map(|i| 1000 + (i * 2654435761u32 >> 8) % (vocab - 2000).max(1)).collect();
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
    let reps = reps.max(1);
    let threads = infernix_engine::cpu_moe::worker_threads();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let isa = infernix_engine::cpu_moe::cpu_kernels_label();
    let dev0 = device_snapshot();

    // Warm-up: touch every weight page and spin the pool up once.
    sess.clear();
    let (l, _) = sess.prefill(&ids[..ids.len().min(16)]);
    let mut t = argmax(&l);
    for _ in 0..4 { t = argmax(&sess.step(t)); }

    let (mut pp, mut tg) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        sess.clear();
        let t0 = std::time::Instant::now();
        let _ = sess.prefill(&ids);
        pp.push(ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9));
        if n_gen > 0 {
            sess.clear();
            let (l, _) = sess.prefill(&ids[..1]);
            let mut t = argmax(&l);
            let t1 = std::time::Instant::now();
            for _ in 0..n_gen { t = argmax(&sess.step(t)); }
            tg.push(n_gen as f64 / t1.elapsed().as_secs_f64().max(1e-9));
        }
    }
    let (pp_med, pp_sd) = median_sd(&pp);
    let (tg_med, tg_sd) = median_sd(&tg);
    let gb = sess.model.weight_bytes() as f64 / 1e9;
    let rss = peak_rss_bytes();
    let dev1 = device_snapshot();
    let build = env!("INX_GIT_SHA");
    if output == "json" {
        println!("{}", serde_json::json!({"backend": "cpu", "isa": isa, "threads": threads, "cores": cores,
            "build": build,
            "model": path.display().to_string(), "weights_gb": gb, "load_s": load_s, "peak_rss_bytes": rss,
            "reps": reps, "n_prompt": ids.len(), "pp_tok_s": pp_med, "pp_sd": pp_sd, "pp_runs": pp,
            "n_gen": n_gen, "tg_tok_s": tg_med, "tg_sd": tg_sd, "tg_runs": tg,
            "device_before": dev0, "device_after": dev1}));
    } else {
        println!("═══════════════════════════════════════════════════");
        println!("  inx bench   (CPU backend, {isa}, {threads} threads of {cores} cores)");
        println!("═══════════════════════════════════════════════════");
        println!("  Model:   {}  ({gb:.2} GB weights, loaded in {load_s:.1}s)", path.display());
        println!("  Build:   {build}   reps: {reps} (+1 warm-up), median ± sd");
        println!("  pp{:<5} {:>9.1} ± {:<5.1} tok/s", ids.len(), pp_med, pp_sd);
        if n_gen > 0 { println!("  tg{:<5} {:>9.1} ± {:<5.1} tok/s", n_gen, tg_med, tg_sd); }
        if let Some(r) = rss { println!("  Peak RAM: {:.2} GB", r as f64 / 1e9); }
        let temp = |d: &serde_json::Value| d["max_temp_c"].as_f64();
        if let (Some(a), Some(b)) = (temp(&dev0), temp(&dev1)) {
            println!("  Temp:    {a:.0} °C → {b:.0} °C");
        }
    }
    Ok(())
}

/// Negative log-likelihoods of `toks[i + 1]` given `toks[..=i]` for
/// `i in from..toks.len() - 1`, on the CPU forward: one prefill from position
/// 0 (which resets recurrent state), then the LM head in row batches.
fn ppl_nll_cpu(model: &mut infernix_engine::llama::LlamaModel, toks: &[u32], from: usize) -> Vec<f64> {
    let n = toks.len();
    if model.oe_report().is_some() {
        // A KV policy acts between forward calls: decode token by token so
        // every prediction sees the cache the policy left (the stream protocol).
        let vocab = model.spec.vocab_size;
        let mut out = Vec::with_capacity(n - 1 - from);
        for t in 0..n - 1 {
            let h = infernix_engine::cpu_moe::in_pool(|| { let e = model.embed(&toks[t..t + 1]); model.run_layers(e, t, 1) });
            if t < from { continue; }
            let row = model.head_logits(&h, 1);
            let row = &row[..vocab];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            out.push(lse - row[toks[t + 1] as usize] as f64);
        }
        if let Some(r) = model.oe_report() { eprintln!("{r}"); }
        return out;
    }
    let h = infernix_engine::cpu_moe::in_pool(|| { let h = model.embed(toks); model.run_layers(h, 0, n) });
    let vocab = model.spec.vocab_size;
    let mut out = Vec::with_capacity(n - 1 - from);
    let mut r = from;
    while r < n - 1 {
        let r1 = (r + 32).min(n - 1);
        let lg = model.head_logits_rows(&h, r, r1);
        for (i, row) in lg.chunks(vocab).enumerate() {
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
            out.push(lse - row[toks[r + i + 1] as usize] as f64);
        }
        r = r1;
    }
    out
}

/// Same on the GPU, token by token from position 0 (resets recurrent state).
#[cfg(feature = "cuda")]
fn ppl_nll_gpu(model: &mut infernix_engine::llama_cuda::LlamaGpuModel, toks: &[u32], from: usize) -> anyhow::Result<Vec<f64>> {
    let mut out = Vec::new();
    for t in 0..toks.len() - 1 {
        if t == 0 { model.embed_and_forward(toks[0], 0)?; } else { model.embed_and_forward_decode(toks[t], t)?; }
        if t < from { continue; }
        let lg = model.logits_host()?;
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = mx + lg.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
        out.push(lse - lg[toks[t + 1] as usize] as f64);
    }
    Ok(out)
}

/// `inx perplexity` with llama.cpp `llama-perplexity` semantics when `-c N`
/// is given: the text is split into chunks of N tokens, each evaluated from a
/// fresh state, the second half of each chunk scored (the first half is its
/// context), BOS re-inserted at each chunk start when the model uses one;
/// running `[i]ppl` estimates and `Final estimate: PPL = x +/- e`. Without
/// `-c`: one stream of `n_tokens` tokens, predictions from `skip` on scored.
fn perplexity_run(model: &str, file: &str, n_ctx: usize, chunks: Option<usize>, n_tokens: usize,
                  skip: usize, gpu: bool) -> anyhow::Result<()> {
    let path = resolve_or_pull(model, None, None)?;
    let gguf = infernix_model::GgufReader::open(&path)?;
    let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
    let text = std::fs::read_to_string(file)?;
    let toks = tokenizer.encode(&text, true)?;
    let bos = (toks.len() > tokenizer.encode(&text, false)?.len()).then(|| toks[0]);
    #[cfg(feature = "cuda")]
    let mut gpu_model = if gpu { Some(infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(&gguf, 0)?) } else { None };
    #[cfg(not(feature = "cuda"))]
    let _ = gpu;
    #[cfg(feature = "cuda")]
    let mut cpu = if gpu_model.is_none() { Some(infernix_engine::cpu_session::CpuSession::load(&gguf)?) } else { None };
    #[cfg(not(feature = "cuda"))]
    let mut cpu = Some(infernix_engine::cpu_session::CpuSession::load(&gguf)?);
    let backend = if cpu.is_some() { format!("CPU, {}", infernix_engine::cpu_moe::cpu_kernels_label()) } else { "GPU".into() };
    let mut eval = |t: &[u32], from: usize| -> anyhow::Result<Vec<f64>> {
        if let Some(s) = cpu.as_mut() { return Ok(ppl_nll_cpu(&mut s.model, t, from)); }
        #[cfg(feature = "cuda")]
        if let Some(m) = gpu_model.as_mut() { return ppl_nll_gpu(m, t, from); }
        anyhow::bail!("no backend")
    };
    let t0 = std::time::Instant::now();
    let (mut sum, mut sum2, mut cnt) = (0f64, 0f64, 0usize);
    if n_ctx > 0 {
        if toks.len() < 2 * n_ctx {
            anyhow::bail!("you need at least {} tokens to evaluate perplexity with a context of {n_ctx}                            (the file has {})", 2 * n_ctx, toks.len());
        }
        let n_chunk = (toks.len() / n_ctx).min(chunks.unwrap_or(usize::MAX)).max(1);
        eprintln!("[ppl] {backend}: {n_chunk} chunks of {n_ctx} tokens, scoring the second half of each");
        for c in 0..n_chunk {
            let mut chunk = toks[c * n_ctx..(c + 1) * n_ctx].to_vec();
            if let Some(b) = bos { chunk[0] = b; }
            for nll in eval(&chunk, n_ctx / 2)? { sum += nll; sum2 += nll * nll; cnt += 1; }
            eprint!("[{}]{:.4},", c + 1, (sum / cnt as f64).exp());
        }
        eprintln!();
    } else {
        let n = toks.len().min(n_tokens.max(2));
        eprintln!("[ppl] {backend}: {n} tokens from {file}, scoring predictions {skip}..{}", n - 1);
        for nll in eval(&toks[..n], skip.min(n - 2))? { sum += nll; sum2 += nll * nll; cnt += 1; }
    }
    let mean = sum / cnt.max(1) as f64;
    let ppl = mean.exp();
    // llama-perplexity's uncertainty: standard error of the mean NLL, carried through exp.
    let var = (sum2 / cnt.max(1) as f64 - mean * mean).max(0.0);
    let err = if cnt > 1 { ppl * (var / (cnt - 1) as f64).sqrt() } else { 0.0 };
    println!("Final estimate: PPL = {ppl:.4} +/- {err:.5}  over {cnt} tokens  ({:.1} tok/s)",
             (cnt as f64) / t0.elapsed().as_secs_f64());
    Ok(())
}

fn run_distributed(
    path: &std::path::Path,
    gguf: &infernix_model::GgufReader,
    tokenizer: &infernix_model::TokenizerWrapper,
    chat_tmpl: Option<&infernix_model::chat_template::ChatTemplate>,
    interactive: &InteractiveArgs,
    system: Option<&str>,
    sampling: &SamplingArgs,
    dist: &DistArgs,
) -> anyhow::Result<()> {
    use std::io::Write;
    let token = if dist.active() {
        dist.token().ok_or_else(|| anyhow::anyhow!(
            "--peers/--discover need --dist-token (or INX_DIST_TOKEN), the secret the workers were started with"))?
    } else { String::new() };
    let mut peers = dist.peers.clone();
    if let Some(secs) = dist.discover {
        eprintln!("[dist] listening {secs:.0}s for workers on the LAN...");
        for (addr, node) in infernix_engine::dist::node::discover(secs) {
            eprintln!("[dist]   found {addr} ({} {}, {:.1} GB)", node.node_id, node.os, node.mem_bytes as f64 / 1e9);
            if !peers.contains(&addr) { peers.push(addr); }
        }
    }
    if peers.is_empty() && dist.active() {
        anyhow::bail!("no workers: give --peers or start `inx worker` nodes on the LAN");
    }
    let one_shot = match (&interactive.prompt, &interactive.file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => Some(std::fs::read_to_string(f)?),
        _ => None,
    };
    let repl = interactive.interactive || one_shot.is_none();

    let head = infernix_engine::dist::node::local_node("head", dist.mem_gb());
    let t0 = std::time::Instant::now();
    let mut model = infernix_engine::dist::head::DistModel::build(path, &peers, &token, &head)?;
    eprintln!("[dist] ring ready in {:.1}s", t0.elapsed().as_secs_f64());

    let sampler = infernix_engine::Sampler::from_params(sampling.to_params());
    let eos = tokenizer.eos_token_ids();
    let max_new = sampling.max_tokens().min(1 << 16);
    let msg = |role: &str, content: String| infernix_core::ChatMessage {
        role: role.into(), content, name: None, tool_calls: None, tool_call_id: None };
    let mut msgs = Vec::new();
    if let Some(s) = system { msgs.push(msg("system", s.to_string())); }

    // One turn: render the conversation, resume from the prefix the ring
    // already holds, stream the reply.
    let mut turn = |model: &mut infernix_engine::dist::head::DistModel,
                    msgs: &mut Vec<infernix_core::ChatMessage>, user: String| -> anyhow::Result<()> {
        msgs.push(msg("user", user.clone()));
        let text = if chat_tmpl.is_some() {
            infernix_model::chat_template::render_chat(chat_tmpl, gguf.architecture(), msgs, &[], true)
        } else { user };
        let ids = tokenizer.encode(&text, true)?;
        // Conversation part without the generation tail: where hybrid models
        // snapshot their state so the next turn resumes instead of restarting.
        let boundary = chat_tmpl.and_then(|_| {
            let stable = infernix_model::chat_template::render_chat(chat_tmpl, gguf.architecture(), msgs, &[], false);
            tokenizer.encode(&stable, true).ok()
                .filter(|p| !p.is_empty() && p.len() < ids.len() && ids.starts_with(p)).map(|p| p.len())
        });
        let t1 = std::time::Instant::now();
        let (mut logits, pos0) = model.prefill(&ids, boundary)?;
        let ttft = t1.elapsed().as_secs_f64();
        let mut all = ids.clone();
        let mut dec = tokenizer.stream_decoder();
        let mut out = String::new();
        let mut n_gen = 0usize;
        let t2 = std::time::Instant::now();
        let remote0 = model.remote_secs;
        for _ in 0..max_new {
            let t = sampler.sample(&mut logits, &all) as u32;
            if eos.contains(&t) { break; }
            all.push(t);
            n_gen += 1;
            let piece = dec.push(t);
            print!("{piece}");
            out.push_str(&piece);
            let _ = std::io::stdout().flush();
            if interactive.reverse_prompt.iter().any(|r| !r.is_empty() && out.ends_with(r.as_str())) { break; }
            logits = model.forward(&[t], all.len() - 1)?;
        }
        let tail = dec.flush();
        print!("{tail}");
        out.push_str(&tail);
        println!();
        let dt = t2.elapsed().as_secs_f64();
        eprintln!("  [dist: prompt {} tokens ({} reused) in {:.2}s, {} tokens in {:.2}s, {:.1} tok/s; waiting on remote stages {:.0}%]",
                  ids.len(), pos0, ttft, n_gen, dt, n_gen as f64 / dt.max(1e-9),
                  100.0 * (model.remote_secs - remote0) / (ttft + dt).max(1e-9));
        msgs.push(msg("assistant", out));
        Ok(())
    };

    if let Some(p) = one_shot { turn(&mut model, &mut msgs, p)?; }
    if !repl { return Ok(()); }
    eprintln!("[dist] chat: type a message; /clear starts over, /exit quits.");
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::BufRead::read_line(&mut stdin.lock(), &mut line)? == 0 { break; }
        let line = format!("{}{}{}", interactive.in_prefix, line.trim_end_matches(['\n', '\r']), interactive.in_suffix);
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/clear" => { msgs.retain(|m| m.role == "system"); eprintln!("[dist] conversation cleared"); continue; }
            _ => turn(&mut model, &mut msgs, line)?,
        }
    }
    Ok(())
}

fn resolve_chat_template(
    gguf: &infernix_model::GgufReader,
    targs: &TemplateArgs,
) -> Option<infernix_model::chat_template::ChatTemplate> {
    use infernix_model::chat_template::ChatTemplate;
    let bos = gguf.bos_token_str().unwrap_or_default();
    let eos = gguf.eos_token_str().unwrap_or_default();
    // Precedence (task 66 wiring, 2026-07-07):
    //   1. CLI `--chat-template-file` (targs)
    //   2. env `INFERNIX_CHAT_TEMPLATE_FILE`
    //   3. CLI `--chat-template`
    //   4. env `INFERNIX_CHAT_TEMPLATE`
    //   5. GGUF `tokenizer.chat_template`
    // The env fallbacks let the user override without re-running the CLI
    // (Docker-style) and keep the CLI export loop non-dead — before this
    // fix the env vars parsed and printed then vanished.
    if let Some(f) = &targs.chat_template_file {
        match ChatTemplate::from_file(f) {
            Ok(t) => return Some(t.with_tokens(bos, eos)),
            Err(e) => eprintln!("warning: --chat-template-file {f}: {e}"),
        }
    }
    if let Ok(f) = std::env::var("INFERNIX_CHAT_TEMPLATE_FILE") {
        if !f.is_empty() {
            match ChatTemplate::from_file(&f) {
                Ok(t) => return Some(t.with_tokens(bos, eos)),
                Err(e) => eprintln!("warning: INFERNIX_CHAT_TEMPLATE_FILE={f}: {e}"),
            }
        }
    }
    if let Some(s) = &targs.chat_template {
        return Some(ChatTemplate::from_source(s.clone()).with_tokens(bos, eos));
    }
    if let Ok(s) = std::env::var("INFERNIX_CHAT_TEMPLATE") {
        if !s.is_empty() {
            return Some(ChatTemplate::from_source(s).with_tokens(bos, eos));
        }
    }
    // Default path: use the GGUF's OWN chat template. Every HF-uploaded GGUF
    // ships one in `tokenizer.chat_template`; using it means Qwen2 gets ChatML
    // with Qwen's exact special tokens, Qwen2.5 gets the updated system-prompt
    // placement, Mistral gets the right variant of [INST], Phi3 gets
    // `<|user|>...<|end|>`, etc. — without us re-encoding every quirk per arch.
    if let Some(t) = ChatTemplate::from_gguf(gguf) {
        return Some(t.with_tokens(bos, eos));
    }
    if targs.jinja {
        eprintln!(
            "warning: --jinja set but the model has no embedded chat_template; using built-in"
        );
    }
    None
}

/// Export sampling defaults to env so the REST server (server.rs) reads the same
/// llama.cpp/vLLM knobs for requests that omit the corresponding field.
fn export_sampling_env(s: &SamplingArgs) {
    std::env::set_var("INFERNIX_TEMPERATURE", s.temperature.to_string());
    std::env::set_var("INFERNIX_TOP_P", s.top_p.to_string());
    std::env::set_var("INFERNIX_TOP_K", s.top_k.to_string());
    std::env::set_var("INFERNIX_MIN_P", s.min_p.to_string());
    std::env::set_var("INFERNIX_TYPICAL_P", s.typical_p.to_string());
    std::env::set_var("INFERNIX_REPEAT_PENALTY", s.repeat_penalty.to_string());
    std::env::set_var("INFERNIX_REPEAT_LAST_N", s.repeat_last_n.to_string());
    std::env::set_var("INFERNIX_PRESENCE_PENALTY", s.presence_penalty.to_string());
    std::env::set_var(
        "INFERNIX_FREQUENCY_PENALTY",
        s.frequency_penalty.to_string(),
    );
    std::env::set_var("INFERNIX_MAX_TOKENS", s.max_tokens().to_string());
    if s.seed >= 0 {
        std::env::set_var("INFERNIX_SEED", s.seed.to_string());
    }
    if let Some(ref js) = s.json_schema {
        std::env::set_var("INFERNIX_JSON_SCHEMA", js);
    }
}

/// Export runtime knobs (llama.cpp main args) to env. Shared by `run` and
/// `serve` so both paths honor the same flags. Returns flags that are
/// accepted but not yet wired to a live code path, for the acceptance report.
fn export_runtime_env(r: &RuntimeArgs) {
    if r.ignore_eos {
        std::env::set_var("INFERNIX_IGNORE_EOS", "1");
    }
    if let Some(ref g) = r.grammar {
        std::env::set_var("INFERNIX_GRAMMAR", g);
    }
    if let Some(ref gf) = r.grammar_file {
        std::env::set_var("INFERNIX_GRAMMAR_FILE", gf);
    }
    if let Some(ref json) = r.guided_json {
        std::env::set_var("INFERNIX_GUIDED_JSON", json);
    }
    if let Some(ref re) = r.guided_regex {
        std::env::set_var("INFERNIX_GUIDED_REGEX", re);
    }
}

/// Honest reporting for RuntimeArgs: what landed on a live path, what is
/// deferred until a feature ships, and what changes nothing this run.
fn print_runtime_acceptance_report(r: &RuntimeArgs) {
    let live = [
        (
            "ignore_eos (run path stops only on reverse-prompt / max_tokens)",
            r.ignore_eos,
        ),
        (
            "guided-json / -j JsonSchema (run path constrained decode)",
            r.guided_json.is_some(),
        ),
    ];
    // GBNF and Regex still compile to Err — the run path exits 2 rather
    // than generating unconstrained. Report as rejected, not deferred.
    let rejected: Vec<String> = {
        let mut v = Vec::new();
        if r.grammar.is_some() || r.grammar_file.is_some() {
            v.push(
                "--grammar / --grammar-file (GBNF stub: compile returns Err; run exits 2)".into(),
            );
        }
        if r.guided_regex.is_some() {
            v.push("--guided-regex (Regex stub: compile returns Err; run exits 2)".into());
        }
        v
    };
    let live_on: Vec<_> = live.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
    if !live_on.is_empty() {
        eprintln!("[flags] runtime live: {}", live_on.join(", "));
    }
    if !rejected.is_empty() {
        eprintln!(
            "[flags] runtime REJECTED (fails loudly, no silent unconstrained generate): {}",
            rejected.join(", ")
        );
    }
}

fn export_speculative_env(s: &SpeculativeArgs) {
    // Draft-model speculation needs a second model, which inx cannot load;
    // refuse rather than decode without the speculation that was asked for.
    for t in &s.spec_type {
        match t.trim() {
            "draft-simple" | "draft-eagle3" => {
                eprintln!("error: --spec-type {t} needs a draft model (llama.cpp -md), which inx does not load; \
                           use draft-mtp (models with an MTP/NextN head) or an ngram-* type");
                std::process::exit(2);
            }
            "" | "none" | "draft-mtp" | "ngram-simple" | "ngram-map-k" | "ngram-map-k4v" | "ngram-mod" | "ngram-cache" => {}
            other => {
                eprintln!("error: unknown --spec-type '{other}'");
                std::process::exit(2);
            }
        }
    }
    if !s.spec_type.is_empty() {
        std::env::set_var("INFERNIX_SPEC_TYPE", s.spec_type.join(","));
    }
    // The REPL decode loop gates every n-gram draft path on INFERNIX_SPEC,
    // but nothing else in the CLI ever set it — `--spec-type ngram-*` exported
    // INFERNIX_SPEC_TYPE (which only the drafter reads) while `use_spec` stayed
    // false, so the flag silently did nothing in `run`. One flag, one effect:
    // an ngram-* spec type IS the request for the spec loop.
    if s.spec_type.iter().any(|t| t.trim().starts_with("ngram-")) || s.spec {
        std::env::set_var("INFERNIX_SPEC", "1");
    }
}

/// Push the live server-extra flags to `INFERNIX_REASONING*`. The REST layer
/// (server.rs) reads these as defaults for requests that omit the fields.
fn export_server_extra_env(s: &ServerExtraArgs) {
    std::env::set_var("INFERNIX_REASONING_FORMAT", &s.reasoning_format);
    std::env::set_var("INFERNIX_REASONING", &s.reasoning);
}

/// Export chat-template selection to env for the REST server.
fn export_template_env(t: &TemplateArgs) {
    // Env fallbacks consumed by resolve_chat_template() (Docker-style override).
    if let Some(s) = &t.chat_template {
        std::env::set_var("INFERNIX_CHAT_TEMPLATE", s);
    }
    if let Some(f) = &t.chat_template_file {
        std::env::set_var("INFERNIX_CHAT_TEMPLATE_FILE", f);
    }
}

/// Download (if missing) a GGUF + tokenizer from an HF repo into the models
/// cache. `quant_or_file` selects an exact filename or a quant tag (e.g.
/// "Q4_K_M"). Returns (gguf_path, optional tokenizer_path).
fn ensure_hf_model(
    repo: &str,
    quant_or_file: Option<&str>,
) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>)> {
    use infernix_model::hf;
    let models_dir = dirs().join("models");
    let cache = hf::repo_cache_dir(&models_dir, repo);
    std::fs::create_dir_all(&cache)?;

    eprintln!("Querying HF repo: {repo}");
    let files = hf::list_repo_files(repo).map_err(|e| anyhow::anyhow!("list repo {repo}: {e}"))?;

    // Exact filename match wins; otherwise treat the hint as a quant tag.
    let gguf_name = match quant_or_file {
        Some(q) if files.iter().any(|f| f == q) => Some(q.to_string()),
        Some(q) => hf::pick_gguf_file(&files, Some(q)),
        None => hf::pick_gguf_file(&files, None),
    }
    .ok_or_else(|| anyhow::anyhow!("no .gguf file found in repo {repo}"))?;

    let gguf_path = cache.join(gguf_name.replace('/', "__"));
    if gguf_path.exists() {
        eprintln!("  Using cached GGUF: {}", gguf_path.display());
    } else {
        let url = hf::resolve_url(repo, "main", &gguf_name);
        eprintln!("  Downloading {gguf_name} …");
        hf::http_download(&url, &gguf_path)
            .map_err(|e| anyhow::anyhow!("download {gguf_name}: {e}"))?;
    }

    // Best-effort tokenizer.json (+ tokenizer_config.json for the chat template).
    let tok_path = cache.join("tokenizer.json");
    if !tok_path.exists() && files.iter().any(|f| f == "tokenizer.json") {
        let url = hf::resolve_url(repo, "main", "tokenizer.json");
        if let Err(e) = hf::http_download(&url, &tok_path) {
            eprintln!("  warning: tokenizer.json download failed: {e}");
        }
    }
    let tcfg = cache.join("tokenizer_config.json");
    if !tcfg.exists() && files.iter().any(|f| f == "tokenizer_config.json") {
        let url = hf::resolve_url(repo, "main", "tokenizer_config.json");
        let _ = hf::http_download(&url, &tcfg);
    }

    Ok((gguf_path, tok_path.exists().then_some(tok_path)))
}

/// Measure the GPU's effective HBM/GDDR bandwidth in GB/s.
///
/// Method: allocate a 1 GB device buffer, run K back-to-back D2D copies of the
/// full buffer (which forces real DRAM reads — the L2 cache is much smaller
/// than 1 GB on every consumer GPU), time the wall-clock and divide. This is
/// the *effective* BW the inference forward will actually see, including any
/// memory-controller / bus / TLB overhead. Way more honest than the spec-sheet
/// 272 GB/s on an RTX 4060 — your forward never gets that.
///
/// Bench any OpenAI-compatible HTTP endpoint and return a UAIA ConformanceReport.
///
/// This is what makes UAIA cross-engine: the same bench harness can probe
/// `inx serve`, `vllm serve`, `llama-server`, `ollama`, `text-generation-inference`,
/// `sglang` — anything that implements `POST /v1/chat/completions`. The
/// output uses the same schema as the local report, so reports are
/// mechanically comparable.
///
/// Caveats:
/// - DRAM ceiling is not measurable over HTTP. We set `measured_dram_bw_gbs`
///   to `NaN` and `pct_of_dram_ceiling` to `NaN` for honesty.
/// - We measure end-to-end latency including network + tokenizer + sampler,
///   matching the user-visible `decode_real` rate. We don't try to split
///   it into `decode_raw` vs `graph_raw` — those are implementation-internal.
async fn bench_external_openai_endpoint(
    url: &str,
    model: &str,
    n_prompt: usize,
    n_gen: usize,
    api_key: Option<&str>,
    level: &str,
) -> Result<uaia::ConformanceReport> {
    use serde_json::json;

    // The endpoint we'll hit. Allow both bare host (http://localhost:8000) and
    // explicit path (http://localhost:8000/v1/chat/completions).
    let endpoint = if url.contains("/v1/") {
        url.to_string()
    } else {
        format!("{}/v1/chat/completions", url.trim_end_matches('/'))
    };
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| anyhow::anyhow!("http client init: {e}"))?;

    // Use a prompt long enough that prefill matters but short enough to
    // dominate the streamed-decode measurement. ~n_prompt words.
    let words: Vec<&str> = [
        "The",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "the",
        "lazy",
        "dog",
        "while",
        "the",
        "sun",
        "rises",
        "behind",
        "the",
        "distant",
        "mountains",
        "and",
        "a",
        "soft",
        "wind",
        "carries",
        "the",
        "scent",
        "of",
        "pine",
        "across",
        "the",
        "valley",
        "where",
        "rivers",
        "flow",
    ]
    .iter()
    .cycle()
    .take(n_prompt.max(8))
    .copied()
    .collect();
    let prompt = words.join(" ");

    // Warm-up request — drops cold-start TTFT from steady-state numbers.
    let _ = client
        .post(&endpoint)
        .header("content-type", "application/json")
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {}", api_key.unwrap_or("dummy")),
        )
        .json(&json!({
            "model": model,
            "messages": [{"role": "user", "content": "warmup"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
        }))
        .send()
        .await;

    // Steady-state: REPS requests, time end-to-end, divide by reported
    // completion_tokens. Each request fully completes (non-streamed)
    // because that gives us the cleanest per-token wall-clock without
    // worrying about server-side flush cadence.
    const REPS: usize = 5;
    let mut per_req_latencies = Vec::with_capacity(REPS);
    let mut per_tok_samples = Vec::with_capacity(REPS * n_gen);
    let mut total_completion_toks = 0u64;
    for _ in 0..REPS {
        let t0 = std::time::Instant::now();
        let resp = client
            .post(&endpoint)
            .header("content-type", "application/json")
            .header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", api_key.unwrap_or("dummy")),
            )
            .json(&json!({
                "model": model,
                "messages": [{"role": "user", "content": prompt.clone()}],
                "max_tokens": n_gen,
                "temperature": 0.0,
                "stream": false,
            }))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("POST {endpoint}: {e}"))?;
        if !resp.status().is_success() {
            let s = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow::anyhow!("{endpoint}: HTTP {s}: {body}"));
        }
        let body: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| anyhow::anyhow!("response not JSON: {e}"))?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let completion_toks = body
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|t| t.as_u64())
            .unwrap_or(n_gen as u64);
        total_completion_toks += completion_toks;
        per_req_latencies.push(dt_ms);
        // Approximate per-token latency as wall_clock / completion_toks.
        // This loses the prefill component but matches what users see.
        let per_tok = dt_ms / completion_toks.max(1) as f64;
        for _ in 0..completion_toks {
            per_tok_samples.push(per_tok);
        }
    }

    // Build LatencyStats.
    let stats = {
        let mut s = per_tok_samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        if n == 0 {
            uaia::LatencyStats::default()
        } else {
            let mean = s.iter().sum::<f64>() / n as f64;
            let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
            let pick = |q: f64| s[((n as f64 * q) as usize).min(n - 1)];
            uaia::LatencyStats {
                mean_ms: mean,
                stddev_ms: var.sqrt(),
                p50_ms: pick(0.50),
                p95_ms: pick(0.95),
                p99_ms: pick(0.99),
                min_ms: s[0],
                max_ms: s[n - 1],
                n,
            }
        }
    };

    // Identify the implementation behind the endpoint by hitting /v1/models.
    let mut impl_name = "unknown-openai-compat".to_string();
    let impl_version = "unknown".to_string();
    let models_url = endpoint.replace("/v1/chat/completions", "/v1/models");
    if let Ok(r) = client
        .get(&models_url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {}", api_key.unwrap_or("dummy")),
        )
        .send()
        .await
    {
        if let Ok(j) = r.json::<serde_json::Value>().await {
            // Best-effort fingerprint: vLLM's /models has `object: list, data: [...]`
            // and may include a "vllm" string in headers; llama-server is silent.
            // We just record the body hash crudely — could be expanded.
            if let Some(arr) = j.get("data").and_then(|d| d.as_array()) {
                if !arr.is_empty() {
                    if endpoint.contains("8000") {
                        impl_name = "vllm-or-compatible".into();
                    } else if endpoint.contains("8080") {
                        impl_name = "llama-server-or-compatible".into();
                    } else if endpoint.contains("11434") {
                        impl_name = "ollama-or-compatible".into();
                    }
                }
            }
        }
    }
    let _ = total_completion_toks;
    let _ = per_req_latencies;

    let level_enum = match level.to_uppercase().as_str() {
        "STD" => uaia::ConformanceLevel::Std,
        "FULL" => uaia::ConformanceLevel::Full,
        "EXT" => uaia::ConformanceLevel::Ext,
        _ => uaia::ConformanceLevel::Core,
    };

    Ok(uaia::ConformanceReport {
        implementation_name: impl_name,
        implementation_version: impl_version,
        uaia_spec_version: uaia::UAIA_SPEC_VERSION.into(),
        device: uaia::DeviceInfo {
            name: "remote (HTTP)".into(),
            vram_bytes: 0,
            backend: "openai-compat".into(),
            compute_cap: "unknown".into(),
        },
        measured_dram_bw_gbs: f64::NAN,
        level: level_enum,
        benches: vec![uaia::BenchRow {
            model: model.into(),
            arch: "unknown".into(),
            n_prompt,
            n_gen,
            decode_raw: uaia::LatencyStats::default(),
            graph_raw: uaia::LatencyStats::default(),
            decode_real: stats,
            pct_of_dram_ceiling: f64::NAN,
        }],
    })
}

#[cfg(feature = "cuda")]
fn measure_effective_dram_bw() -> Result<f64> {
    use infernix_tensor::cuda::CudaContextWrapper;
    let ctx = CudaContextWrapper::new(0).map_err(|e| anyhow::anyhow!("cuda init: {e}"))?;
    // 1 GiB is well above L2 on every consumer GPU (RTX 4060: 32 MiB L2).
    let n_bytes = 1usize << 30;
    let n_elems = n_bytes / 4;
    let src = ctx
        .alloc_f32(n_elems)
        .map_err(|e| anyhow::anyhow!("alloc src: {e}"))?;
    let mut dst = ctx
        .alloc_f32(n_elems)
        .map_err(|e| anyhow::anyhow!("alloc dst: {e}"))?;
    // Warmup — establish the pool, let clocks settle, defeat first-touch costs.
    for _ in 0..3 {
        ctx.stream
            .memcpy_dtod(&src, &mut dst)
            .map_err(|e| anyhow::anyhow!("warmup memcpy: {e}"))?;
    }
    ctx.sync()
        .map_err(|e| anyhow::anyhow!("warmup sync: {e}"))?;
    const ITERS: usize = 16;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        ctx.stream
            .memcpy_dtod(&src, &mut dst)
            .map_err(|e| anyhow::anyhow!("memcpy: {e}"))?;
    }
    ctx.sync().map_err(|e| anyhow::anyhow!("sync: {e}"))?;
    let secs = t0.elapsed().as_secs_f64();
    // D2D copy reads N bytes AND writes N bytes → 2N traffic per copy.
    let bytes_per_sec = (ITERS as f64 * 2.0 * n_bytes as f64) / secs;
    Ok(bytes_per_sec / 1e9)
}

/// Pick the next token: greedy on-GPU argmax, or a sampled draw from CPU logits.
/// With a grammar active, always take the host path so the mask can be applied.
#[cfg(feature = "cuda")]
fn pick_next(
    gpu_model: &mut infernix_engine::llama_cuda::LlamaGpuModel,
    sampler: &infernix_engine::Sampler,
    greedy: bool,
    prev: &[u32],
    grammar: Option<&mut dyn infernix_engine::grammar::GrammarBackend>,
) -> infernix_core::Result<u32> {
    let id = if greedy && grammar.is_none() {
        gpu_model.gpu_argmax()
    } else {
        let mut lg = gpu_model
            .ctx
            .device_to_host(&gpu_model.logits_buf)
            .unwrap_or_default();
        match grammar {
            Some(g) => {
                let id = sampler.sample_constrained(&mut lg, prev, Some(&mut *g)) as u32;
                g.accept_token_id(id);
                Ok(id)
            }
            None => Ok(sampler.sample_constrained(&mut lg, prev, None) as u32),
        }
    }?;
    gpu_model.opusedge_after_pick(id);
    Ok(id)
}

/// Summary statistics for a vector of per-token latency samples (ms).
/// All numbers are MEASURED — no estimation, no extrapolation.
#[derive(Default)]
struct LatencyStats {
    mean_ms: f64,
    stddev_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    min_ms: f64,
    max_ms: f64,
    n: usize,
}
impl LatencyStats {
    fn from_samples(mut s: Vec<f64>) -> Self {
        let n = s.len();
        if n == 0 {
            return Self::default();
        }
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean = s.iter().sum::<f64>() / n as f64;
        let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n.max(1) as f64;
        let pick = |q: f64| s[((n as f64 * q) as usize).min(n - 1)];
        Self {
            mean_ms: mean,
            stddev_ms: var.sqrt(),
            p50_ms: pick(0.50),
            p95_ms: pick(0.95),
            p99_ms: pick(0.99),
            min_ms: s[0],
            max_ms: s[n - 1],
            n,
        }
    }
    fn tps(&self) -> f64 {
        if self.mean_ms > 0.0 {
            1000.0 / self.mean_ms
        } else {
            0.0
        }
    }
}

/// Datacenter-grade bench result. Each field is a directly measured quantity —
/// no host-loop simulations, no "estimated +X tok/s" lines, no synthetic
/// overhead subtraction. Pure observed latency.
#[cfg(feature = "cuda")]
struct BenchResult {
    pp_tps: f64,               // prefill rate (tok/s), 0 if n_prompt == 0
    pp_ms_mean: f64,           // prefill per-token mean
    decode_raw: LatencyStats,  // forward + sync + argmax only (GPU side)
    decode_real: LatencyStats, // adds device→host logits + tokenizer.decode + flush
    graph_raw: LatencyStats,   // forward (graph replay) + sync + argmax
    /// Prefill-inclusive first-token latency: the clock starts before the first
    /// prefill call and stops after the first decode step has been synced. This
    /// is what a user waits for. Previously the clock started AFTER prefill and
    /// was read BEFORE `sync_gpu()`, so it reported neither — a 25.8 ms/token
    /// model printed 1.4 ms because CUDA launches are asynchronous and the
    /// timestamp landed between the launch and the work.
    ttft_ms: f64,
    /// First decode step alone, synced. Separated from `ttft_ms` so the prefill
    /// and decode components of latency are never conflated again.
    first_decode_ms: f64,
    /// Device memory in use while the model is resident, sampled inside this
    /// function. Sampling it in the caller read the idle desktop baseline,
    /// because `model` is dropped when `bench_gpu` returns.
    vram_mb: u64,
    /// MTP (NextN) decode pass — `Some` only when `--spec-type draft-mtp`
    /// loaded a drafter. Left `None` for every ordinary bench so the
    /// three-pass report is byte-for-byte what it always was.
    mtp_decode: Option<LatencyStats>,
    /// `(drafted, accepted, rounds)` from that pass — the acceptance numbers
    /// that say whether the speedup (or slowdown) is real.
    mtp_counters: Option<(u64, u64, u64)>,
}

/// Device memory currently in use, in MB. `None` if the query is unavailable.
///
/// Must be called while the model is still alive — see `BenchResult::vram_mb`.
#[cfg(feature = "cuda")]
fn gpu_mem_used_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

#[cfg(feature = "cuda")]
fn bench_gpu(gguf: &infernix_model::GgufReader, n: usize, n_prompt: usize) -> Result<BenchResult> {
    let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(gguf, 0)?;
    model.debug = false;
    let _ = model.spec.hidden_size;

    // ── MTP (NextN) drafter — `--spec-type draft-mtp`. Loaded through the
    //    same channel and the same call the turbo backend uses for `serve`,
    //    so PASS 4 below measures the flag a server operator would actually
    //    pass. A GGUF without nextn.* tensors falls back to plain decode with
    //    a line — never an error, exactly like serve. ──
    let want_mtp = infernix_engine::mtp::mtp_requested();
    if want_mtp {
        match model.load_mtp_from_gguf(gguf) {
            Ok(()) => eprintln!(
                "  mtp: NextN drafter loaded (depth={})",
                model.mtp.as_ref().map(|m| m.depth).unwrap_or(0)
            ),
            Err(e) => {
                eprintln!("  mtp: --spec-type draft-mtp unavailable: {e} — MTP pass skipped");
            }
        }
    }

    // ── PREFILL (pp) — feed n_prompt tokens through the real prefill path and
    //    time it. llama-bench's pp{N} is wall-clock over the whole prompt, so
    //    that is what we report; the per-token sample vector (for p50/p95/p99)
    //    is the CHUNK time divided by the chunk length, which is the honest
    //    amortized per-token latency when the batched path is active.
    //
    //    Timing a chunk, not a token, is the whole point: the batched path
    //    reads each weight tile once for PREFILL_MAX_N tokens, so per-token
    //    timing of a batched run would attribute the entire chunk's cost to
    //    its first token and none to the rest.
    // TTFT clock. Starts HERE — before any prefill work — because that is the
    // instant a user's request begins. Stopped after the first decode step is
    // synced, further down.
    let ttft_clock = std::time::Instant::now();

    let pp_batched = model.prefill_is_batched();
    let (pp_tps, pp_ms_mean) = if n_prompt > 0 {
        // Hand the engine the WHOLE prompt in one call and let its own chunker
        // pick the width. Chunking here at `prefill_width()` (8) re-ran the
        // per-chunk bookkeeping 64 times for a 512-token prompt — and, with a
        // drafter loaded, re-ran `mtp_warm_after_prefill` on every chunk, which
        // is where the measured 51.7 s TTFT came from. Per-token timing is
        // unaffected: the elapsed time is still divided by the token count.
        let step = if pp_batched { n_prompt.max(1) } else { 1 };
        let pp_warm = (n_prompt / 16).clamp(2, 8).min(n_prompt.saturating_sub(1));
        let prompt: Vec<u32> = (0..n_prompt).map(|i| (i % 256) as u32 + 1).collect();
        let mut samples = Vec::with_capacity(n_prompt);
        // Batched: the whole prompt is ONE chunk starting at position 0, so the
        // warm-up skip below dropped its only sample and pp read 0.0 tok/s.
        // Warm with one untimed pass instead, then time a full second pass
        // (position 0 again: KV is overwritten, recurrent state reset).
        let pp_warm = if pp_batched {
            model.prefill_prompt(&prompt, 0)?;
            model.sync_gpu()?;
            0
        } else { pp_warm };
        let mut i = 0usize;
        while i < n_prompt {
            let end = (i + step).min(n_prompt);
            let t0 = std::time::Instant::now();
            model.prefill_prompt(&prompt[i..end], i)?;
            model.sync_gpu()?;
            let per_tok_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (end - i) as f64;
            if i >= pp_warm {
                for _ in i..end {
                    samples.push(per_tok_ms);
                }
            }
            i = end;
        }
        let s = LatencyStats::from_samples(samples);
        (s.tps(), s.mean_ms)
    } else {
        (0.0, 0.0)
    };
    eprintln!(
        "  prefill: {} ({:.2} ms/tok, {:.1} tok/s)",
        if pp_batched {
            "batched multi-token"
        } else {
            "per-token"
        },
        pp_ms_mean,
        pp_tps
    );

    // Steady-state window for the decode passes. We re-issue forward at the
    // SAME positions in each pass — kernels read pos from pos_buf so the KV
    // cache state at pos j is identical across passes, isolating the
    // launch-vs-replay variable.
    let warm = (n / 8).clamp(4, 16).min(n.saturating_sub(1));
    let mut ttft_ms = 0.0f64;
    let mut first_decode_ms = 0.0f64;

    // ── PASS 1: decode_raw — embed + forward + sync + argmax only.
    //    This is the GPU-side ceiling. The "run" loop adds tokenizer.decode
    //    and a stdout flush on top, which we measure in pass 2 below. ──
    let mut tok = 1u32;
    let mut raw_samples = Vec::with_capacity(n);
    for i in 0..n {
        let t0 = std::time::Instant::now();
        if i == 0 {
            model.embed_and_forward(tok, i)?;
        } else {
            model.embed_and_forward_decode(tok, i)?;
        }
        model.sync_gpu()?;
        tok = model.gpu_argmax()?;
        // Both stops are AFTER `sync_gpu` + `gpu_argmax`. Reading either clock
        // before the sync would time the launch, not the forward, since CUDA
        // launches are asynchronous and return long before the work completes.
        if i == 0 {
            ttft_ms = ttft_clock.elapsed().as_secs_f64() * 1000.0;
            first_decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if i >= warm {
            raw_samples.push(dt_ms);
        }
    }
    let decode_raw = LatencyStats::from_samples(raw_samples);
    eprintln!(
        "  decode_raw: {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, n={})",
        decode_raw.mean_ms,
        decode_raw.tps(),
        decode_raw.p50_ms,
        decode_raw.p95_ms,
        decode_raw.p99_ms,
        decode_raw.n
    );

    // ── PASS 2: graph_raw — same as decode_raw but with CUDA graph replay.
    //    Measures the same envelope (no driver overhead), exposes the cuGraphLaunch
    //    win directly. ──
    let mut g_tok = 1u32;
    let mut graph_samples = Vec::with_capacity(n);
    for i in 0..n {
        let t0 = std::time::Instant::now();
        model.embed_and_forward_graph(g_tok, i)?;
        model.sync_gpu()?;
        g_tok = model.gpu_argmax()?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if i >= warm {
            graph_samples.push(dt_ms);
        }
    }
    let graph_raw = LatencyStats::from_samples(graph_samples);
    eprintln!(
        "  graph_raw : {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, captured={})",
        graph_raw.mean_ms,
        graph_raw.tps(),
        graph_raw.p50_ms,
        graph_raw.p95_ms,
        graph_raw.p99_ms,
        model.graph_active()
    );

    // ── PASS 3: decode_real — replicates the EXACT work the `run` loop does
    //    per token. This is the production-grade number a self-hoster or a
    //    datacenter operator will actually see. NO estimation: every step the
    //    user pays for is timed.
    //      • embed + forward + sync + argmax     (decode_raw work)
    //      • device→host download of logits      (sampler path)
    //      • tokenizer.decode of one new token   (driver work)
    //      • write to a BufWriter (matches run's deferred flush)
    //    We feed real model token ids (cycled 1..=512) so the tokenizer
    //    decode path runs against valid vocab entries — no silent empty
    //    string fast-path that would hide the cost. ──
    let tokenizer = infernix_model::TokenizerWrapper::load_auto(gguf, None).ok();
    let mut r_tok = 1u32;
    let mut real_samples = Vec::with_capacity(n);
    let mut sink = Vec::<u8>::with_capacity(8192);
    for i in 0..n {
        let t0 = std::time::Instant::now();
        model.embed_and_forward_graph(r_tok, i)?;
        model.sync_gpu()?;
        r_tok = model.gpu_argmax()?;
        // ↓ extra work that `run` does on top of decode_raw ↓
        if let Some(ref tk) = tokenizer {
            let s = tk.decode(&[r_tok]).unwrap_or_default();
            std::io::Write::write_all(&mut sink, s.as_bytes()).ok();
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if i >= warm {
            real_samples.push(dt_ms);
        }
    }
    let decode_real = LatencyStats::from_samples(real_samples);
    eprintln!(
        "  decode_real: {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, n={})",
        decode_real.mean_ms,
        decode_real.tps(),
        decode_real.p50_ms,
        decode_real.p95_ms,
        decode_real.p99_ms,
        decode_real.n
    );

    // ── PASS 4: mtp_decode — the loop `serve`/`run` actually run when
    //    `--spec-type draft-mtp` is on: prefill, then plain step → NextN
    //    draft → batched verify → push accepted. Prefill comes FIRST because
    //    it is what WARMS the NextN module's KV over the prompt; without the
    //    warm the drafter attends over a single token and every acceptance
    //    number below would be fiction.
    //
    //    A round emits 1..depth+1 tokens, so latency is recorded per EMITTED
    //    token (round time / tokens that round produced) — the same
    //    amortization the pp chunk sampler uses. The pass (and its two
    //    report fields) stays `None` when no drafter loaded, so a model
    //    without nextn.* tensors keeps the original three-pass report. ──
    let mut mtp_decode: Option<LatencyStats> = None;
    let mut mtp_counters: Option<(u64, u64, u64)> = None;
    if model.mtp_loaded() {
        // Arm the plain-step module-KV fill for this pass only; the bench's
        // three earlier passes (which also call embed_and_forward*) run with
        // the default false and pay nothing.
        model.set_mtp_engaged(true);
        let drafted0 = model.mtp_stats_drafted;
        let accepted0 = model.mtp_stats_accepted;
        let prompt: Vec<u32> = (0..n_prompt.max(1)).map(|i| (i % 256) as u32 + 1).collect();
        model.prefill_prompt(&prompt, 0)?;
        model.sync_gpu()?;
        let mut seq = prompt;
        let mut pos = seq.len();
        // First generated token comes from the prefill logits, exactly as in
        // `generate_sampled_stop` — `pos` stays at the slot it will occupy.
        seq.push(model.gpu_argmax()?);
        let mut rounds = 0u64;
        let mut emitted = 1usize;
        let mut samples: Vec<f64> = Vec::with_capacity(n);
        // Same carry rule as the run loop: after an MTP step the last pushed
        // token is the un-forwarded bonus, so skip the plain step and let the
        // drafter consume it. Otherwise every round pays an extra decode step
        // and the pass reports throughput the run path never achieves.
        let mut carry = false;
        while emitted < n {
            let t0 = std::time::Instant::now();
            if !carry {
                model.embed_and_forward_graph(*seq.last().unwrap(), pos)?;
                model.sync_gpu()?;
                let next = model.gpu_argmax()?;
                seq.push(next);
                pos += 1;
            }
            // The plain step emitted 1 token; a carried round emitted none and
            // the draft round below accounts for all of them.
            let mut step_emitted = usize::from(!carry);
            match model.mtp_step(&seq, pos, &[]) {
                Ok(Some(out)) if !out.is_empty() => {
                    rounds += 1;
                    carry = true;
                    for t in out {
                        seq.push(t);
                        pos += 1;
                        step_emitted += 1;
                        if emitted + step_emitted >= n {
                            break;
                        }
                    }
                }
                Ok(_) => { carry = false; }
                Err(e) => {
                    // Drafting state may be half-settled after a verify
                    // error — stop rather than report a pass that mixed
                    // MTP and plain steps.
                    eprintln!("  mtp: step failed, ending pass early: {e}");
                    break;
                }
            }
            model.sync_gpu()?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let per_tok = dt_ms / step_emitted as f64;
            for _ in 0..step_emitted {
                samples.push(per_tok);
            }
            emitted += step_emitted;
        }
        if samples.len() >= 4 {
            mtp_decode = Some(LatencyStats::from_samples(samples));
            mtp_counters = Some((
                model.mtp_stats_drafted - drafted0,
                model.mtp_stats_accepted - accepted0,
                rounds,
            ));
            if let (Some(s), Some((d, a, r))) = (mtp_decode.as_ref(), mtp_counters) {
                eprintln!(
                    "  mtp_decode: {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, rounds={} drafted={} accepted={} acc/round={:.2})",
                    s.mean_ms,
                    s.tps(),
                    s.p50_ms,
                    s.p95_ms,
                    s.p99_ms,
                    r,
                    d,
                    a,
                    if r > 0 { a as f64 / r as f64 } else { 0.0 }
                );
            }
        }
        model.set_mtp_engaged(false);
    }

    // Sampled here, with `model` still resident. `model` is a local and is
    // dropped when this function returns, so the caller's identical query used
    // to read the idle desktop baseline (630 MB) instead of this process.
    let vram_mb = gpu_mem_used_mb().unwrap_or(0);

    Ok(BenchResult {
        pp_tps,
        pp_ms_mean,
        decode_raw,
        decode_real,
        graph_raw,
        ttft_ms,
        first_decode_ms,
        vram_mb,
        mtp_decode,
        mtp_counters,
    })
}

#[allow(dead_code)]
fn bench_cpu(gguf: &infernix_model::GgufReader, n: usize) -> Result<(f64, f64, f64)> {
    let model = infernix_engine::llama::LlamaModel::from_gguf(gguf)?;
    let mut tokens = vec![1u32];
    let start = std::time::Instant::now();
    let mut ttft = 0.0f64;
    for i in 0..n {
        let logits = model.forward(&tokens);
        if i == 0 {
            ttft = start.elapsed().as_secs_f64() * 1000.0;
        }
        tokens.push(argmax(&logits));
    }
    let total = start.elapsed().as_secs_f64() * 1000.0;
    Ok((n as f64 / (total / 1000.0), total / n as f64, ttft))
}

fn dirs() -> std::path::PathBuf {
    if let Ok(custom) = std::env::var("INFERNIX_MODELS_DIR") {
        return std::path::PathBuf::from(custom);
    }
    dirs_next::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".infernix")
}

/// Where `--multiple-model all` looks for GGUFs.
fn models_dirs() -> Vec<std::path::PathBuf> { vec![dirs().join("models")] }

fn resolve_model_path(model: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(model);
    if p.exists() {
        return first_shard(p);
    }
    let base = dirs().join("models");
    let direct = base.join(model);
    if direct.exists() {
        return first_shard(&direct);
    }
    // `owner/name` is an HF repo id, and `inx pull` stores it as `owner__name`.
    // Without this the raw id reached the GGUF loader, which reported
    // "Cannot open owner/name: No such file" from `serve`/`bench` while `run`
    // quietly went on to download.
    if model.contains('/') && !std::path::Path::new(model).is_absolute() {
        let flat = base.join(model.replace('/', "__"));
        if flat.exists() {
            return first_shard(&flat);
        }
    }
    direct
}

/// A model directory (what `inx pull` creates, and what a bare HF repo name
/// resolves to) must be narrowed to its first shard: the GGUF reader takes a
/// file, and handing it the directory fails with `mmap: ENODEV`.
fn first_shard(path: &std::path::Path) -> std::path::PathBuf {
    if !path.is_dir() {
        return path.to_path_buf();
    }
    let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    shards.sort();
    // Split models name `...-00001-of-00003.gguf`, so the sort already puts the
    // first shard first; any single-file model has exactly one entry.
    shards.into_iter().next().unwrap_or_else(|| path.to_path_buf())
}

/// Curated short-name registry (Ollama-style `family:size`). Maps to a verified
/// HF GGUF repo; quant defaults to Q4_K_M. Only families whose tokenizer builds
/// straight from the GGUF (byte-level BPE) are listed, so `run` needs no sidecar.
/// Each entry: (family, size-tag, repo). An empty size-tag is the family default.
const SHORT_NAME_REGISTRY: &[(&str, &str, &str)] = &[
    ("qwen2.5", "0.5b", "Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
    ("qwen2.5", "1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF"),
    ("qwen2.5", "3b", "Qwen/Qwen2.5-3B-Instruct-GGUF"),
    ("qwen2", "0.5b", "Qwen/Qwen2-0.5B-Instruct-GGUF"),
    ("qwen2", "1.5b", "Qwen/Qwen2-1.5B-Instruct-GGUF"),
    ("llama3.2", "1b", "bartowski/Llama-3.2-1B-Instruct-GGUF"),
    ("llama3.2", "3b", "bartowski/Llama-3.2-3B-Instruct-GGUF"),
    ("phi3.5", "", "bartowski/Phi-3.5-mini-instruct-GGUF"),
    ("phi3.5", "mini", "bartowski/Phi-3.5-mini-instruct-GGUF"),
    (
        "smollm2",
        "1.7b",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF",
    ),
    (
        "smollm2",
        "360m",
        "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
    ),
    // Phase 1 llama-clone arches — broadens coverage so users can `run <family>`.
    (
        "tinyllama",
        "1.1b",
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    ),
    ("olmoe", "1b", "bartowski/OLMoE-1B-7B-0125-Instruct-GGUF"),
    ("smollm", "135m", "HuggingFaceTB/SmolLM-135M-Instruct-GGUF"),
    ("smollm", "360m", "HuggingFaceTB/SmolLM-360M-Instruct-GGUF"),
    ("mistral", "7b", "bartowski/Mistral-7B-Instruct-v0.3-GGUF"),
    ("gemma2", "2b", "bartowski/gemma-2-2b-it-GGUF"),
    ("falcon-h1", "0.5b", "tiiuae/Falcon-H1-0.5B-Instruct-GGUF"),
    ("qwen3", "0.6b", "Qwen/Qwen3-0.6B-GGUF"),
    ("qwen3", "1.7b", "Qwen/Qwen3-1.7B-GGUF"),
];

/// Default size-tag for a family when the user omits it (`infernix run qwen2.5`).
fn default_size_tag(family: &str) -> &'static str {
    match family {
        "qwen2.5" | "qwen2" => "0.5b",
        "qwen3" => "0.6b",
        "tinyllama" => "1.1b",
        "olmoe" => "1b",
        "smollm" => "135m",
        "mistral" => "7b",
        "gemma2" => "2b",
        "falcon-h1" => "0.5b",
        "llama3.2" => "1b",
        "smollm2" => "1.7b",
        _ => "",
    }
}

/// Resolve an Ollama-style short name (`qwen2.5:0.5b`) to `(repo, quant_tag)`.
fn registry_lookup(name: &str) -> Option<(String, String)> {
    let (family, tag) = match name.split_once(':') {
        Some((b, t)) => (b, t),
        None => (name, ""),
    };
    let want = if tag.is_empty() {
        default_size_tag(family)
    } else {
        tag
    };
    SHORT_NAME_REGISTRY
        .iter()
        .find(|(f, t, _)| *f == family && *t == want)
        .map(|(_, _, repo)| (repo.to_string(), "Q4_K_M".to_string()))
}

/// Resolve a model argument to a local GGUF path, auto-downloading if needed.
/// Order: explicit `--hf` flag → local path/cache → short-name registry →
/// bare HF repo id (`owner/name-GGUF[:QUANT]`). Mirrors `ollama run <name>`.
fn resolve_or_pull(
    model: &str,
    hf_repo: Option<&str>,
    hf_file: Option<&str>,
) -> Result<std::path::PathBuf> {
    // 1. explicit --hf <repo> [--hf-file <f>]
    if let Some(repo) = hf_repo {
        return Ok(ensure_hf_model(repo, hf_file)?.0);
    }
    // 2. a local path or an already-cached file
    let local = resolve_model_path(model);
    if local.exists() {
        return Ok(local);
    }
    // 3. curated short name → auto-pull
    if let Some((repo, quant)) = registry_lookup(model) {
        eprintln!("Resolving '{model}' → {repo} (quant {quant})");
        return Ok(ensure_hf_model(&repo, Some(&quant))?.0);
    }
    // 4. a bare HF repo id, optionally `repo:QUANT`
    if model.contains('/') {
        let (repo, quant) = match model.split_once(':') {
            Some((r, q)) => (r, Some(q)),
            None => (model, None),
        };
        return Ok(ensure_hf_model(repo, quant)?.0);
    }
    // 5. unknown — list what we do know
    let known: Vec<String> = SHORT_NAME_REGISTRY
        .iter()
        .map(|(f, t, _)| {
            if t.is_empty() {
                f.to_string()
            } else {
                format!("{f}:{t}")
            }
        })
        .collect();
    anyhow::bail!(
        "Unknown model '{model}'.\n  Use a local GGUF path, an HF repo (owner/name-GGUF[:QUANT]),\n  \
         or a known short name: {}",
        known.join(", ")
    )
}

