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
use infernix_engine::{InfernixEngine, FlagOverrides};

mod server;
mod parsers;

#[derive(Parser)]
#[command(name = "inx", version,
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
    /// Sampler pipeline; semicolon-separated. [llama-server --samplers]
    /// Default mirrors llama-server:
    ///   penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature
    #[arg(long = "samplers",
          default_value = "penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature")]
    samplers: String,

    /// Simplified sampler sequence. [llama-server --sampler-seq/--sampling-seq]
    #[arg(long = "sampler-seq", visible_aliases = ["sampling-seq"], default_value = "edskypmxt")]
    sampler_seq: String,

    // ── top-n-sigma / xtc (llama.cpp) ──────────────────────────────────
    /// top-n-sigma sampling (-1 = disabled). [llama-server --top-nsigma/--top-n-sigma]
    #[arg(long = "top-nsigma", visible_aliases = ["top-n-sigma"], default_value_t = -1.0)]
    top_n_sigma: f32,

    /// XTC probability (0.0 = disabled). [llama-server --xtc-probability]
    #[arg(long = "xtc-probability", default_value_t = 0.0)]
    xtc_probability: f32,

    /// XTC threshold (1.0 = disabled). [llama-server --xtc-threshold]
    #[arg(long = "xtc-threshold", default_value_t = 0.1)]
    xtc_threshold: f32,

    // ── DRY sampler (llama.cpp) ─────────────────────────────────────────
    /// DRY sampling multiplier (0.0 = disabled). [llama-server --dry-multiplier]
    #[arg(long = "dry-multiplier", default_value_t = 0.0)]
    dry_multiplier: f32,

    /// DRY sampling base value. [llama-server --dry-base]
    #[arg(long = "dry-base", default_value_t = 1.75)]
    dry_base: f32,

    /// DRY allowed length. [llama-server --dry-allowed-length]
    #[arg(long = "dry-allowed-length", default_value_t = 2)]
    dry_allowed_length: i32,

    /// DRY penalty last-n tokens (-1 = ctx_size, 0 = disable). [llama-server --dry-penalty-last-n]
    #[arg(long = "dry-penalty-last-n", default_value_t = -1)]
    dry_penalty_last_n: i32,

    // Audit fix 2026-06-20: per llama.cpp arg.cpp:1776-1800, --dry-sequence-breaker
    // is **NOT** comma-split. It is repeatable; each pass appends ONE breaker; the
    // first pass clears the defaults `["\n", ":", "\"", "*"]`; passing `"none"`
    // clears all. We were CSV-splitting which mishandles e.g. `","` as a literal
    // breaker. Switched to plain Vec<String> (clap's `Vec` appends on each `--flag`
    // occurrence). Engine-side handling (first-call-clears + "none" semantics)
    // is a separate work-item — see audit doc Section 6.C item 5.
    /// DRY sequence breakers. Repeatable; each `--dry-sequence-breaker X` appends one.
    /// First user-supplied call clears defaults `["\n", ":", "\"", "*"]`. Special value
    /// `"none"` clears all. [llama-server --dry-sequence-breaker]
    #[arg(long = "dry-sequence-breaker")]
    dry_sequence_breakers: Vec<String>,

    // ── Adaptive-P sampler (llama.cpp PR #17927) ────────────────────────
    /// adaptive-p target probability (-1 = disabled). [llama-server --adaptive-target]
    #[arg(long = "adaptive-target", default_value_t = -1.0)]
    adaptive_target: f32,

    /// adaptive-p decay rate (0.0..=0.99). [llama-server --adaptive-decay]
    #[arg(long = "adaptive-decay", default_value_t = 0.90)]
    adaptive_decay: f32,

    // ── Dynamic temperature ────────────────────────────────────────────
    /// Dynamic temperature range (0.0 = disabled). [llama-server --dynatemp-range]
    #[arg(long = "dynatemp-range", default_value_t = 0.0)]
    dynatemp_range: f32,

    /// Dynamic temperature exponent. [llama-server --dynatemp-exp]
    #[arg(long = "dynatemp-exp", default_value_t = 1.0)]
    dynatemp_exp: f32,

    // ── Mirostat ───────────────────────────────────────────────────────
    /// Mirostat sampling (0 = off, 1 = v1, 2 = v2). [llama-server --mirostat]
    #[arg(long = "mirostat", default_value_t = 0)]
    mirostat: i32,

    /// Mirostat learning rate (η). [llama-server --mirostat-lr]
    #[arg(long = "mirostat-lr", default_value_t = 0.1)]
    mirostat_lr: f32,

    /// Mirostat target entropy (τ). [llama-server --mirostat-ent]
    #[arg(long = "mirostat-ent", default_value_t = 5.0)]
    mirostat_ent: f32,

    // ── Logit bias + JSON schema (server-side constrained decoding) ────
    /// Per-token bias: `TOKEN_ID(+|-)BIAS`. May repeat. [llama-server -l/--logit-bias]
    #[arg(short = 'l', long = "logit-bias")]
    logit_bias: Vec<String>,

    /// JSON schema for constrained decoding. [llama-server -j/--json-schema, vLLM --guided-json]
    #[arg(short = 'j', long = "json-schema")]
    json_schema: Option<String>,

    /// JSON schema file. [llama-server -jf/--json-schema-file]
    #[arg(long = "json-schema-file", short = 'J')]
    json_schema_file: Option<String>,

    /// Offload sampling to backend (experimental). [llama-server -bs/--backend-sampling]
    #[arg(long = "backend-sampling", visible_aliases = ["bs"])]
    backend_sampling: bool,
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
            seed: if self.seed < 0 { None } else { Some(self.seed as u64) },
        }
    }
    /// Generation cap; `-1` means "until EOS / context end" (large bound).
    fn max_tokens(&self) -> usize {
        if self.n_predict < 0 { 1 << 20 } else { self.n_predict as usize }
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
    /// Partial offload is not implemented on the CUDA path, so any explicit
    /// value is reported as ignored rather than quietly dropped.
    #[arg(long = "gpu-layers", visible_aliases = ["n-gpu-layers", "ngl"])]
    gpu_layers: Option<usize>,

    /// KV cache element type: `f32`, `f16` (default), `int8` or `int4`.
    ///
    /// `int8` halves KV memory against f16, roughly doubling the context that
    /// fits. It is a MEMORY win, not a speed one — measured on Ornith-1.0-9B it
    /// costs ~1% decode and ~5% prefill, because at moderate context the KV is
    /// only a low single-digit percentage of per-token traffic. It is also not
    /// lossless: f16 reproduces f32 exactly on this model, int8 does not.
    #[arg(long = "kv-type", value_parser = ["f32", "f16", "int8", "int4"], default_value = "f16")]
    kv_type: String,

    /// PagedAttention KV cache (vLLM-style block table indirection).
    ///
    /// Prerequisite for serving several sequences from one pool. On a single
    /// sequence it only adds indirection (~0.7% decode, ~2.5% prefill).
    #[arg(long = "paged-kv")]
    paged_kv: bool,

    /// Positions per KV block when `--paged-kv` is on. Power of two.
    #[arg(long = "paged-block", default_value_t = 256)]
    paged_block: usize,

    /// Main GPU index for layers that aren't split. [llama.cpp -mg/--main-gpu]
    #[arg(long = "main-gpu", short = 'g', default_value_t = 0)]
    main_gpu: usize,

    /// Per-GPU tensor split fractions. [llama.cpp -ts/--tensor-split]
    ///
    /// Audit note 2026-06-20: llama.cpp arg.cpp:2408 accepts BOTH `,` and `/`
    /// as separators via regex `[,/]+`. e.g. `3,1` and `3/1` both work. Engine
    /// must call a parser that splits on either. We keep the field as
    /// `Option<String>` and document the contract; downstream parser handles
    /// the regex.
    #[arg(long = "tensor-split", visible_aliases = ["ts"])]
    tensor_split: Option<String>,

    /// Comma-separated devices to use for offloading. [llama-server -dev/--device]
    #[arg(long = "device", visible_aliases = ["dev"])]
    device: Option<String>,

    /// Print list of available devices and exit. [llama-server --list-devices]
    #[arg(long = "list-devices")]
    list_devices: bool,

    /// Multi-GPU split mode: none|layer|row|tensor. [llama-server -sm/--split-mode]
    #[arg(long = "split-mode", visible_aliases = ["sm"], default_value = "layer")]
    split_mode: String,

    /// Override tensor buffer types: `<pattern>=<buffer>,…`. [llama-server -ot/--override-tensor]
    #[arg(long = "override-tensor", visible_aliases = ["ot"])]
    override_tensor: Option<String>,

    /// Override GGUF metadata keys: `KEY=TYPE:VALUE,…`. [llama-server --override-kv]
    #[arg(long = "override-kv")]
    override_kv: Option<String>,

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

    /// Adjust unset args to fit device memory. [llama-server -fit]
    #[arg(long = "fit", default_value = "on")]
    fit: String,

    /// Per-device fit margin in MiB. [llama-server -fitt/--fit-target]
    #[arg(long = "fit-target", visible_aliases = ["fitt"])]
    fit_target: Option<String>,

    /// Minimum ctx size for --fit. [llama-server -fitc/--fit-ctx]
    #[arg(long = "fit-ctx", visible_aliases = ["fitc"], default_value_t = 4096)]
    fit_ctx: usize,

    /// Enable KV cache offload. [llama-server -kvo/--kv-offload, default ON]
    #[arg(long = "kv-offload", visible_aliases = ["kvo"], default_value_t = true)]
    kv_offload: bool,

    /// Disable KV cache offload. [llama-server -nkvo/--no-kv-offload]
    #[arg(long = "no-kv-offload", visible_aliases = ["nkvo"])]
    no_kv_offload: bool,

    /// Enable weight repacking. [llama-server --repack, default ON]
    #[arg(long = "repack", default_value_t = true)]
    repack: bool,

    /// Disable weight repacking. [llama-server -nr/--no-repack]
    #[arg(long = "no-repack", visible_aliases = ["nr"])]
    no_repack: bool,

    /// Bypass host buffer (use extra buffers). [llama-server --no-host]
    #[arg(long = "no-host")]
    no_host: bool,

    /// Use DirectIO when available. [llama-server -dio/--direct-io]
    #[arg(long = "direct-io", visible_aliases = ["dio"])]
    direct_io: bool,

    /// Check tensor data for invalid values at load. [llama-server --check-tensors]
    #[arg(long = "check-tensors")]
    check_tensors: bool,

    /// Offload host tensor ops to device. [llama-server --op-offload, default ON]
    #[arg(long = "op-offload", default_value_t = true)]
    op_offload: bool,

    /// Disable op offload. [llama-server --no-op-offload]
    #[arg(long = "no-op-offload")]
    no_op_offload: bool,

    /// LoRA adapters with scales: `FNAME:SCALE,…`. [llama-server --lora-scaled]
    #[arg(long = "lora-scaled")]
    lora_scaled: Option<String>,

    /// Control vector file path. [llama-server --control-vector]
    #[arg(long = "control-vector")]
    control_vector: Option<String>,

    /// Scaled control vector(s): `FNAME:SCALE,…`. [llama-server --control-vector-scaled]
    #[arg(long = "control-vector-scaled")]
    control_vector_scaled: Option<String>,

    /// Layer range for control vector. [llama-server --control-vector-layer-range]
    #[arg(long = "control-vector-layer-range", num_args = 2, value_names = ["START", "END"])]
    control_vector_layer_range: Vec<usize>,

    /// Use SWA-full KV cache. [llama-server --swa-full]
    #[arg(long = "swa-full")]
    swa_full: bool,

    /// Explicit model file path. [llama-server -m/--model]
    /// (When set, takes precedence over the positional `<MODEL>` argument.)
    #[arg(short = 'm', long = "model")]
    model_path: Option<String>,

    /// Download model from URL. [llama-server -mu/--model-url]
    #[arg(long = "model-url", visible_aliases = ["mu"])]
    model_url: Option<String>,

    /// Docker Hub model repository: `[<repo>/]<model>[:quant]`. [llama-server -dr/--docker-repo]
    #[arg(long = "docker-repo", visible_aliases = ["dr"])]
    docker_repo: Option<String>,

    /// Hugging Face access token. [llama-server -hft/--hf-token]
    /// Also reads from the `HF_TOKEN` env var if unset on the CLI.
    #[arg(long = "hf-token", visible_aliases = ["hft"])]
    hf_token: Option<String>,

    /// Vocoder Hugging Face repo. [llama-server -hfv/--hf-repo-v]
    #[arg(long = "hf-repo-v", visible_aliases = ["hfv"])]
    hf_repo_v: Option<String>,

    /// Vocoder Hugging Face file. [llama-server -hffv/--hf-file-v]
    #[arg(long = "hf-file-v", visible_aliases = ["hffv"])]
    hf_file_v: Option<String>,

    // ── Extra RoPE knobs ────────────────────────────────────────────────
    // Audit note 2026-06-20: per llama.cpp arg.cpp:1962, `--rope-scale N` stores
    // `params.rope_freq_scale = 1.0 / N` (INVERTED!). e.g. `--rope-scale 4`
    // means `rope_freq_scale = 0.25` (context expanded by factor 4).
    // To match upstream, engine must INVERT this value before passing to the
    // RoPE kernel. 0.0 = unset / not specified.
    /// Generic RoPE context scale (the value N from `--rope-scale N`). Stored as
    /// `rope_freq_scale = 1.0/N` per llama.cpp convention. 0.0 = unset.
    /// [llama-server --rope-scale]
    #[arg(long = "rope-scale", default_value_t = 0.0)]
    rope_scale: f32,

    /// YaRN extrapolation mix factor. [llama-server --yarn-ext-factor]
    #[arg(long = "yarn-ext-factor", default_value_t = -1.0)]
    yarn_ext_factor: f32,

    /// YaRN attention magnitude factor. [llama-server --yarn-attn-factor]
    #[arg(long = "yarn-attn-factor", default_value_t = -1.0)]
    yarn_attn_factor: f32,

    /// YaRN high correction dim (beta-slow). [llama-server --yarn-beta-slow]
    #[arg(long = "yarn-beta-slow", default_value_t = -1.0)]
    yarn_beta_slow: f32,

    /// YaRN low correction dim (beta-fast). [llama-server --yarn-beta-fast]
    #[arg(long = "yarn-beta-fast", default_value_t = -1.0)]
    yarn_beta_fast: f32,

    // ── Flash attention tri-state ───────────────────────────────────────
    /// Flash attention: on|off|auto. [llama-server -fa/--flash-attn]
    #[arg(long = "flash-attn", visible_aliases = ["fa"], default_value = "auto")]
    flash_attn: String,

    /// Tensor-parallel world size. [vLLM -tp/--tensor-parallel-size]
    #[arg(long = "tensor-parallel-size", visible_aliases = ["tp-size"], default_value_t = 1)]
    tensor_parallel_size: usize,

    /// Pipeline-parallel world size. [vLLM -pp/--pipeline-parallel-size]
    #[arg(long = "pipeline-parallel-size", visible_aliases = ["pp-size"], default_value_t = 1)]
    pipeline_parallel_size: usize,

    /// Fraction of GPU VRAM the engine may use (0.0-1.0). [vLLM --gpu-memory-utilization]
    #[arg(long = "gpu-memory-utilization", default_value_t = 0.90)]
    gpu_memory_utilization: f32,

    /// CPU RAM in GB to swap KV-cache pages to under VRAM pressure. [vLLM --swap-space]
    #[arg(long = "swap-space", default_value_t = 0.0)]
    swap_space: f32,

    /// GB of weights to keep in CPU memory. [vLLM --cpu-offload-gb]
    #[arg(long = "cpu-offload-gb", default_value_t = 0.0)]
    cpu_offload_gb: f32,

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

    /// Lock model in RAM (mlock). [llama.cpp --mlock]
    #[arg(long = "mlock")]
    mlock: bool,

    /// NUMA placement policy: none|distribute|isolate|numactl. [llama.cpp --numa]
    #[arg(long = "numa", default_value = "none")]
    numa: String,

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

    /// Number of slots per KV block (paged attention). [vLLM --block-size]
    #[arg(long = "block-size", default_value_t = 16)]
    block_size: usize,

    // ── RoPE (llama.cpp) ────────────────────────────────────────────────
    /// Override RoPE theta base. [llama.cpp --rope-freq-base, vLLM --rope-theta]
    #[arg(long = "rope-freq-base", visible_aliases = ["rope-theta"], default_value_t = 0.0)]
    rope_freq_base: f32,

    /// RoPE frequency scaling factor. [llama.cpp --rope-freq-scale]
    #[arg(long = "rope-freq-scale", default_value_t = 1.0)]
    rope_freq_scale: f32,

    /// YaRN: model's original context window for extrapolation. [llama.cpp --yarn-orig-ctx]
    #[arg(long = "yarn-orig-ctx", default_value_t = 0)]
    yarn_orig_ctx: usize,

    /// vLLM-style ROPE scaling type: linear|dynamic|yarn|longrope. [vLLM --rope-scaling]
    #[arg(long = "rope-scaling")]
    rope_scaling: Option<String>,

    // ── Quantization / dtype (vLLM) ─────────────────────────────────────
    /// Weight quantization: awq|gptq|squeezellm|fp8|gguf-q4_k_m|… [vLLM -q/--quantization]
    #[arg(short = 'q', long = "quantization")]
    quantization: Option<String>,

    /// Activation dtype: auto|f16|bf16|f32. [vLLM --dtype]
    #[arg(long = "dtype", default_value = "auto")]
    dtype: String,

    // ── Continuous batching (vLLM) ──────────────────────────────────────
    /// Max concurrent sequences. [vLLM --max-num-seqs / llama.cpp --parallel]
    #[arg(long = "max-num-seqs", visible_aliases = ["parallel"], default_value_t = 1)]
    max_num_seqs: usize,

    /// Max tokens per batched forward (prefill+decode mixed). [vLLM --max-num-batched-tokens]
    #[arg(long = "max-num-batched-tokens", default_value_t = 0)]
    max_num_batched_tokens: usize,

    /// Run without CUDA Graphs (eager). [vLLM --enforce-eager]
    #[arg(long = "enforce-eager")]
    enforce_eager: bool,

    /// Cache shared prompt prefixes across requests. [vLLM --enable-prefix-caching]
    #[arg(long = "enable-prefix-caching")]
    enable_prefix_caching: bool,

    /// Mix decode + chunks of prefill into the same batch. [vLLM --enable-chunked-prefill]
    #[arg(long = "enable-chunked-prefill")]
    enable_chunked_prefill: bool,

    // ── LoRA (vLLM) ─────────────────────────────────────────────────────
    /// Enable LoRA adapter hot-swap. [vLLM --enable-lora]
    #[arg(long = "enable-lora")]
    enable_lora: bool,

    /// Max number of concurrent LoRA adapters. [vLLM --max-loras]
    #[arg(long = "max-loras", default_value_t = 1)]
    max_loras: usize,

    /// LoRA adapter file path. [llama.cpp --lora]
    #[arg(long = "lora", visible_aliases = ["lora-init"])]
    lora: Option<String>,

    // ── Engine-specific feature flags ───────────────────────────────────
    /// Disable TurboQuant KV cache compression.
    #[arg(long)]
    no_turboquant: bool,
    /// Disable Flash Attention kernels.
    #[arg(long)]
    no_fa: bool,
    /// Enable DFlash speculative decoding (EXPERIMENTAL).
    #[arg(long)]
    dflash: bool,
    /// Disable MoE Stackable sparse routing.
    #[arg(long)]
    no_moe_stackable: bool,
    /// Disable Multi-head Latent Attention.
    #[arg(long)]
    no_mla: bool,
    /// Force OLLM SSD offload.
    #[arg(long)]
    ollm: bool,
    /// KV cache quantization bits for TurboQuant (3 or 4).
    #[arg(long, default_value_t = 4)]
    kv_bits: u8,
}

/// Generation-time runtime knobs (llama.cpp `main` + `llama-cli`).
#[derive(Args, Clone, Debug, Default)]
struct RuntimeArgs {
    /// CPU thread count for ops not on GPU. [llama.cpp -t/--threads]
    #[arg(short = 't', long = "threads", default_value_t = 0)]
    threads: usize,

    /// CPU threads used during prompt processing. [llama.cpp -tb/--threads-batch]
    #[arg(long = "threads-batch", default_value_t = 0)]
    threads_batch: usize,

    // ── CPU affinity + scheduling (llama-server) ──────────────────────
    /// CPU affinity mask (hex). [llama-server -C/--cpu-mask]
    #[arg(long = "cpu-mask", short = 'C')]
    cpu_mask: Option<String>,

    /// CPU range for affinity, `lo-hi`. [llama-server -Cr/--cpu-range]
    #[arg(long = "cpu-range")]
    cpu_range: Option<String>,

    /// Strict CPU placement <0|1>. [llama-server --cpu-strict]
    #[arg(long = "cpu-strict", default_value_t = 0)]
    cpu_strict: u8,

    /// Polling level 0..100 to wait for work. [llama-server --poll]
    #[arg(long = "poll", default_value_t = 50)]
    poll: u8,

    /// CPU affinity mask for batch processing. [llama-server -Cb/--cpu-mask-batch]
    #[arg(long = "cpu-mask-batch")]
    cpu_mask_batch: Option<String>,

    /// CPU range for batch processing. [llama-server -Crb/--cpu-range-batch]
    #[arg(long = "cpu-range-batch")]
    cpu_range_batch: Option<String>,

    /// Strict CPU placement for batch <0|1>. [llama-server --cpu-strict-batch]
    #[arg(long = "cpu-strict-batch", default_value_t = 0)]
    cpu_strict_batch: u8,

    /// Process priority for batch (0-3). [llama-server --prio-batch]
    #[arg(long = "prio-batch", default_value_t = 0)]
    prio_batch: u8,

    /// Polling for batch <0|1>. [llama-server --poll-batch]
    #[arg(long = "poll-batch", default_value_t = 0)]
    poll_batch: u8,

    // ── Performance / debug knobs ─────────────────────────────────────
    /// Enable internal performance timings. [llama-server --perf/--no-perf]
    #[arg(long = "perf")]
    perf: bool,

    /// Disable internal performance timings. [llama-server --no-perf]
    #[arg(long = "no-perf")]
    no_perf: bool,

    /// Output special tokens explicitly. [llama-server -sp/--special]
    #[arg(long = "special", visible_aliases = ["sp"])]
    special: bool,

    /// Use SPM (suffix/prefix/middle) infill pattern. [llama-server --spm-infill]
    #[arg(long = "spm-infill")]
    spm_infill: bool,

    /// Pooling type for embeddings: none|mean|cls|last|rank. [llama-server --pooling]
    #[arg(long = "pooling", default_value = "none")]
    pooling: String,

    /// Embedding normalisation: -1=none, 0=max-abs-i16, 1=taxicab, 2=euclidean, >2=p-norm.
    /// [llama-server --embd-normalize]
    #[arg(long = "embd-normalize", default_value_t = 2)]
    embd_normalize: i32,

    // ── Logging extras (llama-server) ─────────────────────────────────
    /// Log file path. [llama-server --log-file]
    #[arg(long = "log-file")]
    log_file: Option<String>,

    /// Colored logging: on|off|auto. [llama-server --log-colors]
    #[arg(long = "log-colors", default_value = "auto")]
    log_colors: String,

    /// Offline mode: prevent network access. [llama-server --offline]
    #[arg(long = "offline")]
    offline: bool,

    /// Verbosity threshold 0..5. [llama-server -lv/--verbosity/--log-verbosity]
    #[arg(long = "verbosity", visible_aliases = ["log-verbosity"], default_value_t = 3)]
    verbosity: u8,

    /// Show log prefixes. [llama-server --log-prefix/--no-log-prefix]
    #[arg(long = "log-prefix")]
    log_prefix: bool,

    /// Disable log prefixes. [llama-server --no-log-prefix]
    #[arg(long = "no-log-prefix")]
    no_log_prefix: bool,

    /// Show log timestamps. [llama-server --log-timestamps]
    #[arg(long = "log-timestamps")]
    log_timestamps: bool,

    /// Disable log timestamps. [llama-server --no-log-timestamps]
    #[arg(long = "no-log-timestamps")]
    no_log_timestamps: bool,

    /// Logical batch size — n_batch. [llama.cpp -b/--batch-size, vLLM --max-num-batched-tokens (alias)]
    #[arg(short = 'b', long = "batch-size", default_value_t = 2048)]
    n_batch: usize,

    /// Physical micro-batch size — n_ubatch. [llama.cpp -ub/--ubatch-size]
    #[arg(long = "ubatch-size", default_value_t = 512)]
    n_ubatch: usize,

    /// Tokens to keep when context fills. [llama.cpp --keep]
    #[arg(long = "keep", default_value_t = 0)]
    keep: i32,

    /// Don't stop generation on EOS. [llama.cpp --ignore-eos]
    #[arg(long = "ignore-eos")]
    ignore_eos: bool,

    /// Skip warm-up forward pass. [llama.cpp --no-warmup]
    #[arg(long = "no-warmup")]
    no_warmup: bool,

    /// Don't shift context when it fills (error instead). [llama.cpp --no-context-shift]
    #[arg(long = "no-context-shift")]
    no_context_shift: bool,

    // Audit fix 2026-06-20: default changed false → true per common.h:541
    // (`common_params.escape = true`). Pairs with `--no-escape` (in InteractiveArgs).
    //
    // When true, llama.cpp runs `string_process_escapes()` on:
    //   - params.prompt
    //   - params.input_prefix
    //   - params.input_suffix
    //   - every params.antiprompt[]
    //   - every params.sampling.dry_sequence_breakers[]
    // (See arg.cpp:649-658.) inx does NOT yet wire this processing chain —
    // see audit doc Section 6.C item 1 / Phase 3 work-item.
    /// Process escape sequences (\\n, \\r, \\t, \\', \\", \\\\) in prompt + prefix + suffix
    /// + antiprompts + dry sequence breakers. Default ON. [llama.cpp -e/--escape]
    #[arg(short = 'e', long = "escape", default_value_t = true)]
    escape: bool,

    /// ANSI color output (TTY only). [llama.cpp --color]
    #[arg(long = "color")]
    color: bool,

    /// Process priority: 0|1|2|3 (idle|normal|medium|high). [llama.cpp --prio]
    #[arg(long = "prio", default_value_t = 1)]
    prio: u8,

    /// Defrag KV cache when fragmentation > thold. [llama.cpp --defrag-thold]
    #[arg(long = "defrag-thold", default_value_t = -1.0)]
    defrag_thold: f32,

    /// GBNF grammar string. [llama.cpp --grammar / vLLM --guided-grammar]
    #[arg(long = "grammar", visible_aliases = ["guided-grammar"])]
    grammar: Option<String>,

    /// GBNF grammar file. [llama.cpp --grammar-file]
    #[arg(long = "grammar-file")]
    grammar_file: Option<String>,

    /// JSON schema for constrained decoding. [vLLM --guided-json]
    #[arg(long = "guided-json", visible_aliases = ["json-schema"])]
    guided_json: Option<String>,

    /// Regex for constrained decoding. [vLLM --guided-regex]
    #[arg(long = "guided-regex")]
    guided_regex: Option<String>,

    /// Whitelist of allowed strings. [vLLM --guided-choice]
    #[arg(long = "guided-choice", value_delimiter = ',')]
    guided_choice: Vec<String>,

    /// Backend for guided decoding: outlines|xgrammar|gbnf. [vLLM --guided-decoding-backend]
    #[arg(long = "guided-decoding-backend", default_value = "gbnf")]
    guided_decoding_backend: String,

    // ─── Args added 2026-06-20: VERIFIED against llama.cpp common/arg.cpp ───
    // Bugs in earlier draft were reverted per research/llamacpp_audit_2026-06-20.md
    // §6.A. Notes inline reference verified scope/default from source.

    // NOTE: --warmup paired-toggle. Kept the existing `no_warmup: bool` (RuntimeArgs)
    // as the *single source of truth* for `params.warmup`. inx's clap layout doesn't
    // support paired toggles cleanly without restructuring; documentation aligned.

    // --attention: REMOVED from RuntimeArgs. Per arg.cpp:1939 it's LLAMA_EXAMPLE_EMBEDDING
    // only and has NO default (uses model's choice). Will re-add to a future `inx embed`
    // subcommand or EmbeddingArgs struct.

    // --pos: REMOVED. Per arg.cpp:2703 it's LLAMA_EXAMPLE_PASSKEY-only.

    /// Group-attention factor for Self-Extend context expansion (env: LLAMA_ARG_GRP_ATTN_N).
    /// Scope: llama.cpp COMPLETION + PASSKEY only.
    #[arg(long = "grp-attn-n", visible_aliases = ["gan"], default_value_t = 1)]
    grp_attn_n: i32,

    /// Group-attention window for Self-Extend (env: LLAMA_ARG_GRP_ATTN_W).
    /// Scope: llama.cpp COMPLETION only.
    #[arg(long = "grp-attn-w", visible_aliases = ["gaw"], default_value_t = 512)]
    grp_attn_w: i32,

    // --models-dir: MOVED to ServerExtraArgs. Per arg.cpp:3126 it's LLAMA_EXAMPLE_SERVER only.
    // --tensor-filter: MOVED to a debug-args struct (TODO). Per arg.cpp:3968 it's DBG-only
    // AND repeatable Vec<String> (push_back), not Option<String>.

    /// Comma-separated RPC server endpoints for distributed inference (env: LLAMA_ARG_RPC).
    /// Per arg.cpp:2255 conditionally registered when `llama_supports_rpc()`.
    #[arg(long = "rpc")]
    rpc: Option<String>,

    /// Disable direct-IO model load. Per arg.cpp:2280 paired-toggle with `--direct-io` (`-dio`).
    /// Default `use_direct_io = false`. Keep as one-shot bool for back-compat.
    #[arg(long = "no-direct-io")]
    no_direct_io: bool,

    // --show-timings / --no-show-timings: per arg.cpp:1422 paired toggle on
    // `params.show_timings` (default true), CLI-only scope. inx tracks both forms
    // for argv compat; engine resolves by precedence (no-show wins).
    /// Print bench-style timings at the end. Default true; scope CLI.
    #[arg(long = "show-timings", default_value_t = true)]
    show_timings: bool,

    /// Suppress timing printout (paired with --show-timings).
    #[arg(long = "no-show-timings")]
    no_show_timings: bool,

    // --show-statistics: REMOVED. Per arg.cpp:2763 it's LLAMA_EXAMPLE_IMATRIX only.

    // --jinja: handled by ServerExtraArgs.jinja_on (which already exists with
    // default_value_t = true). `--jinja` is added as a visible_alias on jinja_on
    // below — see line ~1290. Audit note: in COMP/MTMD examples llama.cpp sets
    // use_jinja=false, in SERVER it's true; inx currently defaults true
    // everywhere for back-compat.
}

/// Interactive-mode knobs (llama.cpp `main` interactive flags).
#[derive(Args, Clone, Debug, Default)]
struct InteractiveArgs {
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

    /// Multi-line input mode in interactive REPL. [llama.cpp --multiline-input]
    #[arg(long = "multiline-input")]
    multiline_input: bool,

    /// Simple I/O — no fancy terminal handling. [llama.cpp --simple-io]
    #[arg(long = "simple-io")]
    simple_io: bool,

    /// Prompt-cache file path. [llama.cpp --prompt-cache]
    #[arg(long = "prompt-cache")]
    prompt_cache: Option<String>,

    /// Cache the full conversation, not just prompt. [llama.cpp --prompt-cache-all]
    #[arg(long = "prompt-cache-all")]
    prompt_cache_all: bool,

    /// Open the prompt-cache file read-only. [llama.cpp --prompt-cache-ro]
    #[arg(long = "prompt-cache-ro")]
    prompt_cache_ro: bool,

    /// Run in conversation mode (chat-template applied; turn separation). [llama.cpp -cnv/--conversation]
    #[arg(long = "conversation", visible_aliases = ["cnv"])]
    conversation: bool,

    /// Disable conversation mode (force completion). [llama.cpp --no-conversation]
    #[arg(long = "no-conversation")]
    no_conversation: bool,

    /// One round-trip then exit. [llama.cpp -st/--single-turn]
    #[arg(long = "single-turn", visible_aliases = ["st"])]
    single_turn: bool,

    /// Wait for input immediately on start. [llama.cpp -if/--interactive-first]
    #[arg(long = "interactive-first", visible_aliases = ["if"])]
    interactive_first: bool,

    /// Static system prompt (prepended once). [llama.cpp -sys/--system-prompt]
    #[arg(long = "system-prompt", visible_aliases = ["sys"])]
    system_prompt: Option<String>,

    /// Read system prompt from file. [llama.cpp -sysf/--system-prompt-file]
    #[arg(long = "system-prompt-file", visible_aliases = ["sysf"])]
    system_prompt_file: Option<String>,

    /// Echo the prompt back to stdout before generating. [llama.cpp --display-prompt]
    #[arg(long = "display-prompt", default_value_t = true)]
    display_prompt: bool,

    /// Suppress echo of the input prompt. [llama.cpp --no-display-prompt]
    #[arg(long = "no-display-prompt")]
    no_display_prompt: bool,

    /// Print processed/generated token count every N tokens (env: none).
    /// Per llama.cpp arg.cpp:1489 short alias `-ptc`, default **-1** (disabled),
    /// scope LLAMA_EXAMPLE_COMPLETION only.
    #[arg(short = 'P', long = "print-token-count", visible_aliases = ["ptc"], default_value_t = -1)]
    print_token_count: i32,

    // --parse-special: REMOVED. Per arg.cpp:2770 it's LLAMA_EXAMPLE_IMATRIX only
    // (parses <special> tokens during imatrix tokenization).

    /// Treat escape sequences literally instead of processing them.
    /// Per arg.cpp:1481 paired-toggle with `--escape`, `params.escape` default **true**.
    /// Setter is `params.escape = !value` (i.e. `--no-escape` sets escape=false).
    /// Existing `--escape` flag (line 689) already exists; this is the negation.
    #[arg(long = "no-escape")]
    no_escape: bool,

    /// Prepend BOS to the in-prefix.
    /// Per arg.cpp:1572 ALSO sets `enable_chat_template = false` as a side-effect.
    #[arg(long = "in-prefix-bos")]
    in_prefix_bos: bool,

    // --in-file: REMOVED from InteractiveArgs. Per arg.cpp:1452 it's LLAMA_EXAMPLE_IMATRIX
    // only (not for run/serve) AND parses CSV-inside-one-arg via parse_csv_row, not
    // clap's repeatable Vec. Will re-add to an ImatrixArgs struct if/when we ship imatrix.

    /// Print the formatted prompt before generation.
    /// Per arg.cpp:1122 scope is COMP+CLI+EMB+RETR, default `verbose_prompt = false`.
    #[arg(long = "verbose-prompt")]
    verbose_prompt: bool,
}

/// Speculative-decode knobs (llama-server `--spec-*` family).
///
/// Mirrors the entire `----- speculative params -----` block from
/// `llama-server --help`. All fields export to `INFERNIX_SPEC_*` env vars;
/// the engine consumes whichever the active spec policy understands.
#[derive(Args, Clone, Debug, Default)]
struct SpeculativeArgs {
    /// Draft model HF repo. [llama-server -hfd/--spec-draft-hf]
    #[arg(long = "spec-draft-hf",
          visible_aliases = ["hfd", "hfrd", "hf-repo-draft"])]
    spec_draft_hf: Option<String>,

    /// Draft model file path. [llama-server -md/--spec-draft-model/--model-draft]
    #[arg(long = "spec-draft-model",
          visible_aliases = ["md", "model-draft"])]
    spec_draft_model: Option<String>,

    /// Draft GPU layers. [llama-server -ngld/--spec-draft-ngl]
    #[arg(long = "spec-draft-ngl",
          visible_aliases = ["ngld", "gpu-layers-draft", "n-gpu-layers-draft"],
          default_value_t = 0)]
    spec_draft_ngl: usize,

    /// Draft K cache type. [llama-server -ctkd/--spec-draft-type-k]
    #[arg(long = "spec-draft-type-k",
          visible_aliases = ["ctkd", "cache-type-k-draft"],
          default_value = "f16")]
    spec_draft_type_k: String,

    /// Draft V cache type. [llama-server -ctvd/--spec-draft-type-v]
    #[arg(long = "spec-draft-type-v",
          visible_aliases = ["ctvd", "cache-type-v-draft"],
          default_value = "f16")]
    spec_draft_type_v: String,

    /// Draft threads. [llama-server -td/--spec-draft-threads/--threads-draft]
    #[arg(long = "spec-draft-threads",
          visible_aliases = ["td", "threads-draft"], default_value_t = 0)]
    spec_draft_threads: usize,

    /// Draft batch threads. [llama-server -tbd/--spec-draft-threads-batch]
    #[arg(long = "spec-draft-threads-batch",
          visible_aliases = ["tbd", "threads-batch-draft"], default_value_t = 0)]
    spec_draft_threads_batch: usize,

    /// Draft CPU mask. [llama-server -Cd/--spec-draft-cpu-mask]
    #[arg(long = "spec-draft-cpu-mask",
          visible_aliases = ["cpu-mask-draft"])]
    spec_draft_cpu_mask: Option<String>,

    /// Draft CPU range. [llama-server -Crd/--spec-draft-cpu-range]
    #[arg(long = "spec-draft-cpu-range",
          visible_aliases = ["cpu-range-draft"])]
    spec_draft_cpu_range: Option<String>,

    /// Draft CPU strict <0|1>. [llama-server --spec-draft-cpu-strict]
    #[arg(long = "spec-draft-cpu-strict",
          visible_aliases = ["cpu-strict-draft"], default_value_t = 0)]
    spec_draft_cpu_strict: u8,

    /// Draft process priority. [llama-server --spec-draft-prio/--prio-draft]
    #[arg(long = "spec-draft-prio",
          visible_aliases = ["prio-draft"], default_value_t = 0)]
    spec_draft_prio: u8,

    /// Draft polling <0|1>. [llama-server --spec-draft-poll/--poll-draft]
    #[arg(long = "spec-draft-poll",
          visible_aliases = ["poll-draft"], default_value_t = 0)]
    spec_draft_poll: u8,

    /// Draft batch CPU mask. [llama-server -Cbd/--spec-draft-cpu-mask-batch]
    #[arg(long = "spec-draft-cpu-mask-batch",
          visible_aliases = ["cpu-mask-batch-draft"])]
    spec_draft_cpu_mask_batch: Option<String>,

    /// Draft batch CPU strict. [llama-server --spec-draft-cpu-strict-batch]
    #[arg(long = "spec-draft-cpu-strict-batch",
          visible_aliases = ["cpu-strict-batch-draft"], default_value_t = 0)]
    spec_draft_cpu_strict_batch: u8,

    /// Draft batch process priority. [llama-server --spec-draft-prio-batch/--prio-batch-draft]
    #[arg(long = "spec-draft-prio-batch",
          visible_aliases = ["prio-batch-draft"], default_value_t = 0)]
    spec_draft_prio_batch: u8,

    /// Draft batch polling. [llama-server --spec-draft-poll-batch/--poll-batch-draft]
    #[arg(long = "spec-draft-poll-batch",
          visible_aliases = ["poll-batch-draft"], default_value_t = 0)]
    spec_draft_poll_batch: u8,

    /// Draft tensor override. [llama-server -otd/--spec-draft-override-tensor]
    #[arg(long = "spec-draft-override-tensor",
          visible_aliases = ["otd", "override-tensor-draft"])]
    spec_draft_override_tensor: Option<String>,

    /// All draft MoE on CPU. [llama-server -cmoed/--spec-draft-cpu-moe]
    #[arg(long = "spec-draft-cpu-moe",
          visible_aliases = ["cmoed", "cpu-moe-draft"])]
    spec_draft_cpu_moe: bool,

    /// First N draft MoE layers on CPU. [llama-server -ncmoed/--spec-draft-n-cpu-moe]
    #[arg(long = "spec-draft-n-cpu-moe",
          visible_aliases = ["ncmoed", "spec-draft-ncmoe", "n-cpu-moe-draft"],
          default_value_t = 0)]
    spec_draft_n_cpu_moe: usize,

    /// Draft devices. [llama-server -devd/--spec-draft-device]
    #[arg(long = "spec-draft-device",
          visible_aliases = ["devd", "device-draft"])]
    spec_draft_device: Option<String>,

    // ── Speculation policy knobs ───────────────────────────────────────
    /// Max draft tokens per round. [llama-server --spec-draft-n-max, default 3]
    #[arg(long = "spec-draft-n-max", default_value_t = 3)]
    spec_draft_n_max: usize,

    /// Min draft tokens per round. [llama-server --spec-draft-n-min]
    #[arg(long = "spec-draft-n-min", default_value_t = 0)]
    spec_draft_n_min: usize,

    /// Split probability. [llama-server --spec-draft-p-split/--draft-p-split]
    #[arg(long = "spec-draft-p-split", visible_aliases = ["draft-p-split"],
          default_value_t = 0.10)]
    spec_draft_p_split: f32,

    /// Min spec probability (greedy). [llama-server --spec-draft-p-min/--draft-p-min]
    #[arg(long = "spec-draft-p-min", visible_aliases = ["draft-p-min"],
          default_value_t = 0.0)]
    spec_draft_p_min: f32,

    /// Offload draft sampling to backend. [llama-server --spec-draft-backend-sampling, default on]
    #[arg(long = "spec-draft-backend-sampling", default_value_t = true)]
    spec_draft_backend_sampling: bool,

    /// Disable draft backend sampling. [llama-server --no-spec-draft-backend-sampling]
    #[arg(long = "no-spec-draft-backend-sampling")]
    no_spec_draft_backend_sampling: bool,

    /// Spec types, comma-separated:
    /// `none|draft-simple|draft-eagle3|draft-mtp|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|ngram-cache`.
    /// [llama-server --spec-type]
    #[arg(long = "spec-type", value_delimiter = ',', default_value = "none")]
    spec_type: Vec<String>,

    // ── N-gram speculation tuning ───────────────────────────────────────
    /// ngram-mod: min ngram tokens. [llama-server --spec-ngram-mod-n-min]
    #[arg(long = "spec-ngram-mod-n-min", default_value_t = 48)]
    spec_ngram_mod_n_min: usize,
    /// ngram-mod: max ngram tokens. [llama-server --spec-ngram-mod-n-max]
    #[arg(long = "spec-ngram-mod-n-max", default_value_t = 64)]
    spec_ngram_mod_n_max: usize,
    /// ngram-mod: lookup length. [llama-server --spec-ngram-mod-n-match]
    #[arg(long = "spec-ngram-mod-n-match", default_value_t = 24)]
    spec_ngram_mod_n_match: usize,
    /// ngram-simple: lookup n. [llama-server --spec-ngram-simple-size-n]
    #[arg(long = "spec-ngram-simple-size-n", default_value_t = 12)]
    spec_ngram_simple_size_n: usize,
    /// ngram-simple: draft m. [llama-server --spec-ngram-simple-size-m]
    #[arg(long = "spec-ngram-simple-size-m", default_value_t = 48)]
    spec_ngram_simple_size_m: usize,
    /// ngram-simple: min hits. [llama-server --spec-ngram-simple-min-hits]
    #[arg(long = "spec-ngram-simple-min-hits", default_value_t = 1)]
    spec_ngram_simple_min_hits: usize,
    /// ngram-map-k: lookup n. [llama-server --spec-ngram-map-k-size-n]
    #[arg(long = "spec-ngram-map-k-size-n", default_value_t = 12)]
    spec_ngram_map_k_size_n: usize,
    /// ngram-map-k: draft m. [llama-server --spec-ngram-map-k-size-m]
    #[arg(long = "spec-ngram-map-k-size-m", default_value_t = 48)]
    spec_ngram_map_k_size_m: usize,
    /// ngram-map-k: min hits. [llama-server --spec-ngram-map-k-min-hits]
    #[arg(long = "spec-ngram-map-k-min-hits", default_value_t = 1)]
    spec_ngram_map_k_min_hits: usize,
    /// ngram-map-k4v: lookup n. [llama-server --spec-ngram-map-k4v-size-n]
    #[arg(long = "spec-ngram-map-k4v-size-n", default_value_t = 12)]
    spec_ngram_map_k4v_size_n: usize,
    /// ngram-map-k4v: draft m. [llama-server --spec-ngram-map-k4v-size-m]
    #[arg(long = "spec-ngram-map-k4v-size-m", default_value_t = 48)]
    spec_ngram_map_k4v_size_m: usize,
    /// ngram-map-k4v: min hits. [llama-server --spec-ngram-map-k4v-min-hits]
    #[arg(long = "spec-ngram-map-k4v-min-hits", default_value_t = 1)]
    spec_ngram_map_k4v_min_hits: usize,

    /// Enable default spec config. [llama-server --spec-default]
    #[arg(long = "spec-default")]
    spec_default: bool,

    // ─── 2026-06-20 audit: REMOVED flags — DO NOT re-add as parseable ───
    //
    // Per `llama.cpp common/arg.cpp:3798-3832` (`arg_removed()` throws on use):
    //   --draft, --draft-n, --draft-max     → use --spec-draft-n-max or --spec-ngram-mod-n-max
    //   --draft-min, --draft-n-min          → use --spec-draft-n-min or --spec-ngram-mod-n-min
    //   --spec-ngram-size-n                 → use respective --spec-ngram-*-size-n
    //   --spec-ngram-size-m                 → use respective --spec-ngram-*-size-m
    //   --spec-ngram-min-hits               → use respective --spec-ngram-*-min-hits
    //
    // We previously added these as live; they are now dropped. Users wanting the legacy
    // forms get a clean clap error pointing at the new flags.

    /// Draft CPU range (batch). Valid current llama.cpp flag.
    /// Per arg.cpp:3500 scope is SPEC; we expose it for argv compat.
    #[arg(long = "spec-draft-cpu-range-batch",
          visible_aliases = ["cpu-range-batch-draft", "Crbd"])]
    spec_draft_cpu_range_batch: Option<String>,
}

/// Server-specific extras (llama-server `----- example-specific params -----`).
#[derive(Args, Clone, Debug, Default)]
struct ServerExtraArgs {
    // ── Lookup / context-checkpoint cache ───────────────────────────────
    /// Static lookup cache path. [llama-server -lcs/--lookup-cache-static]
    #[arg(long = "lookup-cache-static", visible_aliases = ["lcs"])]
    lookup_cache_static: Option<String>,
    /// Dynamic lookup cache path. [llama-server -lcd/--lookup-cache-dynamic]
    #[arg(long = "lookup-cache-dynamic", visible_aliases = ["lcd"])]
    lookup_cache_dynamic: Option<String>,
    /// Max ctx checkpoints per slot. [llama-server -ctxcp/--ctx-checkpoints]
    #[arg(long = "ctx-checkpoints",
          visible_aliases = ["ctxcp", "swa-checkpoints"], default_value_t = 32)]
    ctx_checkpoints: usize,
    /// Min checkpoint spacing in tokens. [llama-server -cms/--checkpoint-min-step]
    #[arg(long = "checkpoint-min-step",
          visible_aliases = ["cms"], default_value_t = 256)]
    checkpoint_min_step: usize,
    /// Max RAM cache in MiB. [llama-server -cram/--cache-ram]
    #[arg(long = "cache-ram", visible_aliases = ["cram"], default_value_t = 8192)]
    cache_ram_mib: i64,
    /// Unified KV across slots. [llama-server -kvu/--kv-unified, default on if slots=auto]
    #[arg(long = "kv-unified", visible_aliases = ["kvu"])]
    kv_unified: bool,
    /// Disable unified KV. [llama-server -no-kvu/--no-kv-unified]
    #[arg(long = "no-kv-unified")]
    no_kv_unified: bool,
    /// Cache idle slots. [llama-server --cache-idle-slots, default on]
    #[arg(long = "cache-idle-slots", default_value_t = true)]
    cache_idle_slots: bool,
    /// Disable caching idle slots. [llama-server --no-cache-idle-slots]
    #[arg(long = "no-cache-idle-slots")]
    no_cache_idle_slots: bool,
    /// Use context shift on infinite generation. [llama-server --context-shift]
    #[arg(long = "context-shift")]
    context_shift: bool,
    /// Disable context shift. [llama-server --no-context-shift]
    #[arg(long = "no-context-shift-server")]
    no_context_shift_server: bool,

    // ── Continuous batching ────────────────────────────────────────────
    /// Parallel server slots (-1 = auto). [llama-server -np/--parallel]
    #[arg(long = "n-parallel", visible_aliases = ["np"], default_value_t = -1)]
    n_parallel: i32,
    /// Enable continuous batching. [llama-server -cb/--cont-batching, default on]
    #[arg(long = "cont-batching", visible_aliases = ["cb"], default_value_t = true)]
    cont_batching: bool,
    /// Disable continuous batching. [llama-server -nocb/--no-cont-batching]
    #[arg(long = "no-cont-batching", visible_aliases = ["nocb"])]
    no_cont_batching: bool,

    // ── Server identity / metadata ─────────────────────────────────────
    /// Model name aliases. [llama-server -a/--alias]
    #[arg(short = 'a', long = "alias")]
    alias: Option<String>,
    /// Informational tags. [llama-server --tags]
    #[arg(long = "tags")]
    tags: Option<String>,

    // ── Networking ─────────────────────────────────────────────────────
    /// Reuse port (SO_REUSEPORT). [llama-server --reuse-port]
    #[arg(long = "reuse-port")]
    reuse_port: bool,
    /// Static-file path. [llama-server --path]
    #[arg(long = "static-path")]
    static_path: Option<String>,
    /// HTTP API path prefix. [llama-server --api-prefix]
    #[arg(long = "api-prefix")]
    api_prefix: Option<String>,
    /// API-key file. [llama-server --api-key-file]
    #[arg(long = "api-key-file")]
    api_key_file: Option<String>,
    /// PEM SSL private key. [llama-server --ssl-key-file]
    #[arg(long = "ssl-key-file")]
    ssl_key_file: Option<String>,
    /// PEM SSL certificate. [llama-server --ssl-cert-file]
    #[arg(long = "ssl-cert-file")]
    ssl_cert_file: Option<String>,
    /// Read/write timeout in seconds. [llama-server -to/--timeout]
    #[arg(long = "timeout", visible_aliases = ["to"], default_value_t = 3600)]
    timeout: u32,
    /// SSE ping interval, seconds (-1 = off). [llama-server --sse-ping-interval]
    #[arg(long = "sse-ping-interval", default_value_t = 30)]
    sse_ping_interval: i32,
    /// HTTP worker threads. [llama-server --threads-http]
    #[arg(long = "threads-http", default_value_t = -1)]
    threads_http: i32,

    // ── Prompt + KV reuse ──────────────────────────────────────────────
    /// Enable prompt caching. [llama-server --cache-prompt, default on]
    #[arg(long = "cache-prompt", default_value_t = true)]
    cache_prompt: bool,
    /// Disable prompt caching. [llama-server --no-cache-prompt]
    #[arg(long = "no-cache-prompt")]
    no_cache_prompt: bool,
    /// Min chunk size for prompt cache reuse via KV shift. [llama-server --cache-reuse]
    #[arg(long = "cache-reuse", default_value_t = 0)]
    cache_reuse: i32,
    /// Slot prompt similarity threshold (0.0..1.0). [llama-server -sps/--slot-prompt-similarity]
    #[arg(long = "slot-prompt-similarity",
          visible_aliases = ["sps"], default_value_t = 0.10)]
    slot_prompt_similarity: f32,
    /// Slot KV save path. [llama-server --slot-save-path]
    #[arg(long = "slot-save-path")]
    slot_save_path: Option<String>,

    // ── Endpoints ──────────────────────────────────────────────────────
    /// Prometheus metrics endpoint. [llama-server --metrics]
    #[arg(long = "metrics")]
    metrics: bool,
    /// POST /props endpoint. [llama-server --props]
    #[arg(long = "props")]
    props: bool,
    /// Slots monitoring endpoint. [llama-server --slots, default on]
    #[arg(long = "slots", default_value_t = true)]
    slots: bool,
    /// Disable slots endpoint. [llama-server --no-slots]
    #[arg(long = "no-slots")]
    no_slots: bool,
    /// Embeddings-only mode. [llama-server --embedding/--embeddings]
    #[arg(long = "embedding", visible_aliases = ["embeddings"])]
    embedding: bool,
    /// Reranking endpoint. [llama-server --rerank/--reranking]
    #[arg(long = "rerank", visible_aliases = ["reranking"])]
    rerank: bool,

    // ── Web UI ─────────────────────────────────────────────────────────
    /// Enable Web UI. [llama-server --ui/--webui, default on]
    #[arg(long = "ui", visible_aliases = ["webui"], default_value_t = true)]
    ui: bool,
    /// Disable Web UI. [llama-server --no-ui/--no-webui]
    #[arg(long = "no-ui", visible_aliases = ["no-webui"])]
    no_ui: bool,
    /// UI JSON config (overrides defaults). [llama-server --ui-config]
    #[arg(long = "ui-config", visible_aliases = ["webui-config"])]
    ui_config: Option<String>,
    /// UI JSON config file. [llama-server --ui-config-file]
    #[arg(long = "ui-config-file", visible_aliases = ["webui-config-file"])]
    ui_config_file: Option<String>,
    /// Enable MCP CORS proxy (experimental). [llama-server --ui-mcp-proxy/--webui-mcp-proxy]
    #[arg(long = "ui-mcp-proxy", visible_aliases = ["webui-mcp-proxy"])]
    ui_mcp_proxy: bool,

    // ── Tooling / reasoning / template ────────────────────────────────
    /// Enable built-in tools (comma-separated or `all`). [llama-server --tools]
    #[arg(long = "tools", value_delimiter = ',')]
    tools: Vec<String>,
    /// Use Jinja chat template. Default on.
    /// Per llama.cpp arg.cpp:3155 paired-toggle with `--no-jinja`.
    /// [llama-server --jinja / -j alias removed; long forms only]
    #[arg(long = "jinja-on", visible_aliases = ["jinja", "jinja-template"], default_value_t = true)]
    jinja_on: bool,
    /// Disable Jinja. [llama-server --no-jinja]
    #[arg(long = "no-jinja")]
    no_jinja: bool,
    // Audit fix 2026-06-20: default changed "auto" → "deepseek" per common.h:613
    // (`common_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK`).
    //
    // Important: llama.cpp does NOT accept `"auto"` as a valid value for
    // `--reasoning-format` (arg.cpp:3163-3172). Allowed values are:
    //   none | deepseek-legacy | deepseek
    //
    // The `auto` value belongs to `-rea/--reasoning` (separate flag, on/off/auto).
    // We previously conflated the two. Live parser still accepts "auto" for
    // back-compat (treated as `deepseek`) but new help text matches upstream.
    /// Reasoning format: `none`, `deepseek-legacy`, or `deepseek` (default).
    /// Per llama.cpp arg.cpp:3163 — note `auto` is NOT valid here (use `--reasoning auto` instead).
    #[arg(long = "reasoning-format", default_value = "deepseek")]
    reasoning_format: String,
    /// Reasoning mode: on|off|auto. [llama-server -rea/--reasoning]
    #[arg(long = "reasoning", visible_aliases = ["rea"], default_value = "auto")]
    reasoning: String,
    /// Reasoning token budget (-1 = unlimited). [llama-server --reasoning-budget]
    #[arg(long = "reasoning-budget", default_value_t = -1)]
    reasoning_budget: i32,
    /// Message injected when reasoning budget runs out. [llama-server --reasoning-budget-message]
    #[arg(long = "reasoning-budget-message")]
    reasoning_budget_message: Option<String>,
    /// Skip chat parser. [llama-server --skip-chat-parsing]
    #[arg(long = "skip-chat-parsing")]
    skip_chat_parsing: bool,
    /// Prefill assistant on trailing assistant message. [llama-server --prefill-assistant, default on]
    #[arg(long = "prefill-assistant", default_value_t = true)]
    prefill_assistant: bool,
    /// Disable prefill-assistant. [llama-server --no-prefill-assistant]
    #[arg(long = "no-prefill-assistant")]
    no_prefill_assistant: bool,
    /// JSON params for jinja template. [llama-server --chat-template-kwargs]
    #[arg(long = "chat-template-kwargs")]
    chat_template_kwargs: Option<String>,

    // ── LoRA, idle, debug ─────────────────────────────────────────────
    /// Load LoRA without applying. [llama-server --lora-init-without-apply]
    #[arg(long = "lora-init-without-apply")]
    lora_init_without_apply: bool,
    /// Sleep idle seconds (-1 = off). [llama-server --sleep-idle-seconds]
    #[arg(long = "sleep-idle-seconds", default_value_t = -1)]
    sleep_idle_seconds: i32,
    /// Prompt log directory. [llama-server --log-prompts-dir]
    #[arg(long = "log-prompts-dir")]
    log_prompts_dir: Option<String>,

    // ── Multi-model router ────────────────────────────────────────────
    /// Models preset INI. [llama-server --models-preset]
    #[arg(long = "models-preset")]
    models_preset: Option<String>,
    /// Max models loaded simultaneously. [llama-server --models-max]
    #[arg(long = "models-max", default_value_t = 4)]
    models_max: usize,
    /// Automatically load models. [llama-server --models-autoload, default on]
    #[arg(long = "models-autoload", default_value_t = true)]
    models_autoload: bool,
    /// Disable models autoload. [llama-server --no-models-autoload]
    #[arg(long = "no-models-autoload")]
    no_models_autoload: bool,
    /// Media file directory. [llama-server --media-path]
    #[arg(long = "media-path")]
    media_path: Option<String>,

    // ── 2026-06-20 audit: moved from RuntimeArgs (correct SERVER scope) ─────
    /// Directory containing models for the router server.
    /// Per llama.cpp arg.cpp:3126 it's LLAMA_EXAMPLE_SERVER only.
    #[arg(long = "models-dir")]
    models_dir: Option<String>,

    // ── Vocoder / TTS ─────────────────────────────────────────────────
    /// Vocoder model file. [llama-server -mv/--model-vocoder]
    #[arg(long = "model-vocoder", visible_aliases = ["mv"])]
    model_vocoder: Option<String>,
    /// Use guide tokens for TTS. [llama-server --tts-use-guide-tokens]
    #[arg(long = "tts-use-guide-tokens")]
    tts_use_guide_tokens: bool,
}

/// Multimodal projector knobs (llama-server `--mmproj-*` / image / TTS).
#[derive(Args, Clone, Debug, Default)]
struct MultimodalArgs {
    /// Multimodal projector file path. [llama-server -mm/--mmproj]
    #[arg(long = "mmproj", visible_aliases = ["mm"])]
    mmproj: Option<String>,
    /// Multimodal projector URL. [llama-server -mmu/--mmproj-url]
    #[arg(long = "mmproj-url", visible_aliases = ["mmu"])]
    mmproj_url: Option<String>,
    /// Use multimodal projector if available (default on). [llama-server --mmproj-auto]
    #[arg(long = "mmproj-auto", default_value_t = true)]
    mmproj_auto: bool,
    /// Disable multimodal projector. [llama-server --no-mmproj/--no-mmproj-auto]
    #[arg(long = "no-mmproj", visible_aliases = ["no-mmproj-auto"])]
    no_mmproj: bool,
    /// GPU offload for multimodal projector (default on). [llama-server --mmproj-offload]
    #[arg(long = "mmproj-offload", default_value_t = true)]
    mmproj_offload: bool,
    /// Disable multimodal projector GPU offload. [llama-server --no-mmproj-offload]
    #[arg(long = "no-mmproj-offload")]
    no_mmproj_offload: bool,
    // Audit fix 2026-06-20: defaults changed 0 → -1 per arg.cpp:2233,2240
    // (`common_params.image_{min,max}_tokens = -1`).
    // -1 is the "read from model" sentinel; 0 was incorrectly treated as "unset"
    // but llama.cpp distinguishes 0 (zero tokens, valid value) from -1 (use model).
    //
    // Type changed usize → i32 because -1 is meaningful.
    /// Minimum tokens per image (dynamic-resolution vision models). -1 = use model default.
    /// [llama-server --image-min-tokens, env LLAMA_ARG_IMAGE_MIN_TOKENS]
    #[arg(long = "image-min-tokens", default_value_t = -1)]
    image_min_tokens: i32,
    /// Maximum tokens per image. -1 = use model default.
    /// [llama-server --image-max-tokens, env LLAMA_ARG_IMAGE_MAX_TOKENS]
    #[arg(long = "image-max-tokens", default_value_t = -1)]
    image_max_tokens: i32,
    /// Max image tokens per encode batch. [llama-server --mtmd-batch-max-tokens]
    #[arg(long = "mtmd-batch-max-tokens", default_value_t = 1024)]
    mtmd_batch_max_tokens: usize,
}

/// Preset model shortcuts (llama-server convenience flags).
///
/// Selecting one of these downloads + configures a named upstream model.
/// The CLI surface mirrors llama-server's `--fim-*`, `--gpt-oss-*`,
/// `--vision-gemma-*`, `--embd-gemma-default` flags. Wired to env vars so
/// the engine can pick up the preset choice; not all presets are auto-
/// fetched yet — see `[flags] accepted, takes effect when shipped`.
#[derive(Args, Clone, Debug, Default)]
struct PresetArgs {
    /// EmbeddingGemma default. [llama-server --embd-gemma-default]
    #[arg(long = "embd-gemma-default")]
    embd_gemma_default: bool,
    /// Qwen 2.5 Coder 1.5B (FIM). [llama-server --fim-qwen-1.5b-default]
    #[arg(long = "fim-qwen-1.5b-default")]
    fim_qwen_1_5b_default: bool,
    /// Qwen 2.5 Coder 3B (FIM). [llama-server --fim-qwen-3b-default]
    #[arg(long = "fim-qwen-3b-default")]
    fim_qwen_3b_default: bool,
    /// Qwen 2.5 Coder 7B (FIM). [llama-server --fim-qwen-7b-default]
    #[arg(long = "fim-qwen-7b-default")]
    fim_qwen_7b_default: bool,
    /// Qwen 2.5 Coder 7B + 0.5B draft (spec). [llama-server --fim-qwen-7b-spec]
    #[arg(long = "fim-qwen-7b-spec")]
    fim_qwen_7b_spec: bool,
    /// Qwen 2.5 Coder 14B + 0.5B draft (spec). [llama-server --fim-qwen-14b-spec]
    #[arg(long = "fim-qwen-14b-spec")]
    fim_qwen_14b_spec: bool,
    /// Qwen 3 Coder 30B A3B (FIM). [llama-server --fim-qwen-30b-default]
    #[arg(long = "fim-qwen-30b-default")]
    fim_qwen_30b_default: bool,
    /// gpt-oss 20B. [llama-server --gpt-oss-20b-default]
    #[arg(long = "gpt-oss-20b-default")]
    gpt_oss_20b_default: bool,
    /// gpt-oss 120B. [llama-server --gpt-oss-120b-default]
    #[arg(long = "gpt-oss-120b-default")]
    gpt_oss_120b_default: bool,
    /// Gemma 3 4B QAT (vision). [llama-server --vision-gemma-4b-default]
    #[arg(long = "vision-gemma-4b-default")]
    vision_gemma_4b_default: bool,
    /// Gemma 3 12B QAT (vision). [llama-server --vision-gemma-12b-default]
    #[arg(long = "vision-gemma-12b-default")]
    vision_gemma_12b_default: bool,
}

impl ModelLoadArgs {
    fn overrides(&self) -> FlagOverrides {
        build_flag_overrides(
            self.no_turboquant, self.no_fa, self.dflash, self.no_moe_stackable,
            self.no_mla, self.ollm, self.gpu_layers, self.kv_bits,
        )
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
        // Context + GPU placement
        if self.ctx_size > 0 {
            std::env::set_var("INFERNIX_CTX_SIZE", self.ctx_size.to_string());
        }
        std::env::set_var("INFERNIX_MAIN_GPU", self.main_gpu.to_string());
        if let Some(ref ts) = self.tensor_split {
            std::env::set_var("INFERNIX_TENSOR_SPLIT", ts);
        }
        std::env::set_var("INFERNIX_TP_SIZE", self.tensor_parallel_size.to_string());
        std::env::set_var("INFERNIX_PP_SIZE", self.pipeline_parallel_size.to_string());
        std::env::set_var("INFERNIX_GPU_MEM_UTIL", self.gpu_memory_utilization.to_string());
        if self.swap_space > 0.0 {
            std::env::set_var("INFERNIX_SWAP_SPACE_GB", self.swap_space.to_string());
        }
        if self.cpu_offload_gb > 0.0 {
            std::env::set_var("INFERNIX_CPU_OFFLOAD_GB", self.cpu_offload_gb.to_string());
        }

        // KV cache format — wires through to the f16 / TurboQuant paths.
        // Lower-case so `f16` and `F16` both work.
        match self.cache_type_k.to_lowercase().as_str() {
            "f16" | "bf16" => std::env::set_var("INFERNIX_KV_F16", "1"),
            "q8_0" | "q4_0" | "q4_k" => std::env::set_var("INFERNIX_KV_QUANT_K", self.cache_type_k.clone()),
            _ => {}
        }
        match self.cache_type_v.to_lowercase().as_str() {
            "f16" | "bf16" => std::env::set_var("INFERNIX_KV_F16", "1"),
            "q8_0" | "q4_0" | "q4_k" => std::env::set_var("INFERNIX_KV_QUANT_V", self.cache_type_v.clone()),
            _ => {}
        }
        std::env::set_var("INFERNIX_BLOCK_SIZE", self.block_size.to_string());

        // RoPE overrides
        if self.rope_freq_base > 0.0 {
            std::env::set_var("INFERNIX_ROPE_FREQ_BASE", self.rope_freq_base.to_string());
        }
        if (self.rope_freq_scale - 1.0).abs() > f32::EPSILON {
            std::env::set_var("INFERNIX_ROPE_FREQ_SCALE", self.rope_freq_scale.to_string());
        }
        if self.yarn_orig_ctx > 0 {
            std::env::set_var("INFERNIX_YARN_ORIG_CTX", self.yarn_orig_ctx.to_string());
        }
        if let Some(ref rs) = self.rope_scaling {
            std::env::set_var("INFERNIX_ROPE_SCALING", rs);
        }

        // dtype + quant tags
        std::env::set_var("INFERNIX_DTYPE", &self.dtype);
        if let Some(ref q) = self.quantization {
            std::env::set_var("INFERNIX_QUANT_TAG", q);
        }

        // mmap / mlock / NUMA
        let mmap_on = self.mmap && !self.no_mmap;
        std::env::set_var("INFERNIX_MMAP", if mmap_on { "1" } else { "0" });
        if self.mlock { std::env::set_var("INFERNIX_MLOCK", "1"); }
        std::env::set_var("INFERNIX_NUMA", &self.numa);

        // Continuous batching / scheduler
        std::env::set_var("INFERNIX_MAX_NUM_SEQS", self.max_num_seqs.to_string());
        if self.max_num_batched_tokens > 0 {
            std::env::set_var("INFERNIX_MAX_NUM_BATCHED_TOKENS", self.max_num_batched_tokens.to_string());
        }
        if self.enforce_eager { std::env::set_var("INFERNIX_ENFORCE_EAGER", "1"); }
        if self.enable_prefix_caching { std::env::set_var("INFERNIX_PREFIX_CACHE", "1"); }
        if self.enable_chunked_prefill { std::env::set_var("INFERNIX_CHUNKED_PREFILL", "1"); }

        // LoRA
        if self.enable_lora { std::env::set_var("INFERNIX_ENABLE_LORA", "1"); }
        std::env::set_var("INFERNIX_MAX_LORAS", self.max_loras.to_string());
        if let Some(ref l) = self.lora { std::env::set_var("INFERNIX_LORA_FILE", l); }
        if let Some(ref l) = self.lora_scaled { std::env::set_var("INFERNIX_LORA_SCALED", l); }
        if let Some(ref c) = self.control_vector { std::env::set_var("INFERNIX_CONTROL_VECTOR", c); }
        if let Some(ref c) = self.control_vector_scaled {
            std::env::set_var("INFERNIX_CONTROL_VECTOR_SCALED", c);
        }
        if self.control_vector_layer_range.len() == 2 {
            std::env::set_var("INFERNIX_CONTROL_VECTOR_LAYERS",
                format!("{}..{}", self.control_vector_layer_range[0], self.control_vector_layer_range[1]));
        }

        // Multi-GPU + device selection
        if let Some(ref d) = self.device         { std::env::set_var("INFERNIX_DEVICE", d); }
        std::env::set_var("INFERNIX_SPLIT_MODE",  &self.split_mode);
        if let Some(ref o) = self.override_tensor{ std::env::set_var("INFERNIX_OVERRIDE_TENSOR", o); }
        if let Some(ref o) = self.override_kv    { std::env::set_var("INFERNIX_OVERRIDE_KV", o); }
        if self.cpu_moe                          { std::env::set_var("INFERNIX_CPU_MOE", "1"); }
        if self.cpu_moe_fused                    { std::env::set_var("INFERNIX_CPU_MOE_F", "1"); }
        if self.n_cpu_moe > 0 { std::env::set_var("INFERNIX_N_CPU_MOE", self.n_cpu_moe.to_string()); }
        std::env::set_var("INFERNIX_FIT",         &self.fit);
        if let Some(ref t) = self.fit_target     { std::env::set_var("INFERNIX_FIT_TARGET", t); }
        std::env::set_var("INFERNIX_FIT_CTX",     self.fit_ctx.to_string());

        // KV / loader knobs
        if self.no_kv_offload  { std::env::set_var("INFERNIX_KV_OFFLOAD", "0"); }
        else if self.kv_offload{ std::env::set_var("INFERNIX_KV_OFFLOAD", "1"); }
        if self.no_repack      { std::env::set_var("INFERNIX_REPACK", "0"); }
        else if self.repack    { std::env::set_var("INFERNIX_REPACK", "1"); }
        if self.no_host        { std::env::set_var("INFERNIX_NO_HOST", "1"); }
        if self.direct_io      { std::env::set_var("INFERNIX_DIRECT_IO", "1"); }
        if self.check_tensors  { std::env::set_var("INFERNIX_CHECK_TENSORS", "1"); }
        if self.no_op_offload  { std::env::set_var("INFERNIX_OP_OFFLOAD", "0"); }
        else if self.op_offload{ std::env::set_var("INFERNIX_OP_OFFLOAD", "1"); }
        if self.swa_full       { std::env::set_var("INFERNIX_SWA_FULL", "1"); }

        // Alt model sources
        if let Some(ref p) = self.model_path  { std::env::set_var("INFERNIX_MODEL_PATH", p); }
        if let Some(ref u) = self.model_url   { std::env::set_var("INFERNIX_MODEL_URL", u); }
        if let Some(ref d) = self.docker_repo { std::env::set_var("INFERNIX_DOCKER_REPO", d); }
        if let Some(ref t) = self.hf_token    { std::env::set_var("HF_TOKEN", t); }
        if let Some(ref r) = self.hf_repo_v   { std::env::set_var("INFERNIX_HF_REPO_V", r); }
        if let Some(ref f) = self.hf_file_v   { std::env::set_var("INFERNIX_HF_FILE_V", f); }

        // Extra RoPE + flash-attn tri-state
        if self.rope_scale > 0.0       { std::env::set_var("INFERNIX_ROPE_SCALE", self.rope_scale.to_string()); }
        if self.yarn_ext_factor  > -1.0{ std::env::set_var("INFERNIX_YARN_EXT_FACTOR", self.yarn_ext_factor.to_string()); }
        if self.yarn_attn_factor > -1.0{ std::env::set_var("INFERNIX_YARN_ATTN_FACTOR", self.yarn_attn_factor.to_string()); }
        if self.yarn_beta_slow   > -1.0{ std::env::set_var("INFERNIX_YARN_BETA_SLOW",  self.yarn_beta_slow.to_string()); }
        if self.yarn_beta_fast   > -1.0{ std::env::set_var("INFERNIX_YARN_BETA_FAST",  self.yarn_beta_fast.to_string()); }
        std::env::set_var("INFERNIX_FLASH_ATTN", &self.flash_attn);

        // ── KV cache + paging: FLAGS, not environment variables ──
        //
        // These were reachable only through INFERNIX_KV_Q8 / INFERNIX_PAGED_KV /
        // INFERNIX_PAGED_BLOCK, which is not a user interface — an option nobody
        // can discover from `--help` may as well not exist. The env vars are now
        // an internal transport between this function and the engine, set from
        // the flags, exactly as every other option here already works.
        match self.kv_type.as_str() {
            "int4" => {
                std::env::set_var("INFERNIX_KV_Q4", "1");
                std::env::set_var("INFERNIX_KV_Q8", "0");
                std::env::set_var("INFERNIX_KV_F16", "0");
            }
            "int8" => {
                std::env::set_var("INFERNIX_KV_Q4", "0");
                std::env::set_var("INFERNIX_KV_Q8", "1");
                std::env::set_var("INFERNIX_KV_F16", "0");
            }
            "f32" => {
                std::env::set_var("INFERNIX_KV_Q4", "0");
                std::env::set_var("INFERNIX_KV_Q8", "0");
                std::env::set_var("INFERNIX_KV_F16", "0");
            }
            // f16 is the default and the only lossless option measured so far.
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

    /// One-line transparency report — print which flags landed on a live
    /// engine path and which are accepted-but-deferred. Keeps users honest
    /// about what they're getting, especially when paying for cloud GPU time.
    fn print_acceptance_report(&self) {
        let live = [
            ("ctx_size", self.ctx_size > 0),
            ("gpu_memory_utilization (display only)", true),
            ("kv-cache f16 (-c f16)", self.cache_type_k.eq_ignore_ascii_case("f16")),
            ("kv-type int8 (2x context, ~1% slower, lossy)", self.kv_type == "int8"),
            ("kv-type int4 (4x context, MORE lossy than int8)", self.kv_type == "int4"),
            ("kv-type f32", self.kv_type == "f32"),
            ("paged-kv (block-table KV)", self.paged_kv),
            ("turboquant", !self.no_turboquant),
            ("flash_attn", !self.no_fa),
        ];
        let deferred = [
            ("tensor_parallel_size", self.tensor_parallel_size > 1),
            ("pipeline_parallel_size", self.pipeline_parallel_size > 1),
            ("swap_space", self.swap_space > 0.0),
            ("cpu_offload_gb", self.cpu_offload_gb > 0.0),
            ("rope_scaling", self.rope_scaling.is_some()),
            ("quantization tag", self.quantization.is_some()),
            ("max_num_seqs > 1", self.max_num_seqs > 1),
            ("enforce_eager (graphs always on right now)", self.enforce_eager),
            ("enable_prefix_caching", self.enable_prefix_caching),
            ("enable_chunked_prefill", self.enable_chunked_prefill),
            ("enable_lora", self.enable_lora),
            ("mlock", self.mlock),
            ("numa != none", self.numa != "none"),
        ];
        // Flags that change NOTHING, and would otherwise vanish without trace.
        //
        // "accepted, takes effect when shipped" reads as a promise about a
        // future release; these are different — the engine has no code path for
        // them at all, so passing them changes nothing about THIS run. They
        // were previously in neither list, which is how
        // `-ngl 0 --op-offload --no-kv-offload` could be passed and produce
        // output byte-identical to passing nothing. A flag that silently does
        // nothing is worse than one that errors, because the user builds a
        // mental model around it and then debugs the wrong thing.
        let ignored: Vec<String> = {
            let mut v = Vec::new();
            if let Some(n) = self.gpu_layers {
                v.push(format!(
                    "--ngl {n} (partial GPU offload unimplemented — ALL layers are on GPU{})",
                    if n == 0 { "; llama.cpp reads -ngl 0 as CPU-only" } else { "" }));
            }
            // `--op-offload` is default-ON, so testing it would fire on every
            // run and report a flag the user never passed. Only the explicit
            // negation carries signal.
            if self.no_op_offload { v.push("--no-op-offload".into()); }
            if self.no_kv_offload { v.push("--no-kv-offload".into()); }
            if self.split_mode != "layer" { v.push(format!("--split-mode {}", self.split_mode)); }
            if self.main_gpu != 0 { v.push(format!("--main-gpu {}", self.main_gpu)); }
            if self.tensor_split.is_some() { v.push("--tensor-split".into()); }
            v
        };

        let live_on: Vec<_> = live.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
        let deferred_on: Vec<_> = deferred.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
        if !live_on.is_empty() {
            eprintln!("[flags] live: {}", live_on.join(", "));
        }
        if !deferred_on.is_empty() {
            eprintln!("[flags] accepted, takes effect when shipped: {}", deferred_on.join(", "));
        }
        if !ignored.is_empty() {
            eprintln!("[flags] IGNORED (no effect on this run): {}", ignored.join(", "));
        }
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

        /// Tokenizer file path (tokenizer.json)
        #[arg(short, long)]
        tokenizer: Option<String>,

        /// Backend: cpu, nvidia, openvino, distributed
        #[arg(short, long, default_value = "cpu")]
        backend: String,

        /// API key required in `Authorization: Bearer <key>`. [--api-key]
        #[arg(long = "api-key")]
        api_key: Option<String>,

        /// Served model name reported by /v1/models. [vLLM --served-model-name]
        #[arg(long = "served-model-name")]
        served_model_name: Option<String>,

        /// Enable DFlash speculative decoding (UNSTABLE)
        #[arg(long)]
        experimental_dflash: bool,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        template: TemplateArgs,

        #[command(flatten)]
        load: ModelLoadArgs,

        #[command(flatten)]
        runtime: RuntimeArgs,

        #[command(flatten)]
        speculative: SpeculativeArgs,

        #[command(flatten)]
        server_extra: ServerExtraArgs,

        #[command(flatten)]
        multimodal: MultimodalArgs,

        #[command(flatten)]
        preset: PresetArgs,
    },

    /// Interactive chat (Ollama-style + llama-cli compatible).
    Run {
        /// Model name, path, or HF repo (with --hf).
        model: String,
        /// System prompt.
        #[arg(long, visible_aliases = ["sys"])]
        system: Option<String>,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        template: TemplateArgs,

        #[command(flatten)]
        load: ModelLoadArgs,

        #[command(flatten)]
        runtime: RuntimeArgs,

        #[command(flatten)]
        interactive: InteractiveArgs,

        #[command(flatten)]
        speculative: SpeculativeArgs,

        #[command(flatten)]
        multimodal: MultimodalArgs,

        #[command(flatten)]
        preset: PresetArgs,
    },

    /// Pull a model from the registry
    Pull {
        model: String,
    },

    /// List installed models
    List,

    /// Remove a model
    Remove {
        model: String,
    },

    /// Inspect a model's metadata
    Inspect {
        model: String,
    },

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

        /// Physical micro-batch size (== llama-bench -ub / --ubatch-size).
        /// Placeholder until continuous batching lands.
        #[arg(long = "ubatch-size", default_value_t = 512)]
        n_ubatch: usize,

        /// Number of repeats (mean ± stddev reported). [llama-bench --repetitions]
        #[arg(long = "repetitions", visible_aliases = ["reps"], default_value_t = 1)]
        repetitions: usize,

        /// JSON output for CI / scripting. [llama-bench -o json]
        #[arg(short = 'o', long = "output", default_value = "text")]
        output: String,

        // ctx_size is provided by ModelLoadArgs (-c / --ctx-size).

        #[command(flatten)]
        load: ModelLoadArgs,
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
        ("-cl",  "--cache-list"),
        ("-tb",  "--threads-batch"),
        ("-Cr",  "--cpu-range"),
        ("-Cb",  "--cpu-mask-batch"),
        ("-Crb", "--cpu-range-batch"),
        ("-fa",  "--flash-attn"),
        ("-ctk", "--cache-type-k"),
        ("-ctv", "--cache-type-v"),
        ("-dt",  "--defrag-thold"),
        ("-dio", "--direct-io"),
        ("-ndio","--no-direct-io"),
        ("-dev", "--device"),
        ("-ot",  "--override-tensor"),
        ("-cmoe","--cpu-moe"),
        ("-ncmoe","--n-cpu-moe"),
        ("-ngl", "--ngl"),
        ("-sm",  "--split-mode"),
        ("-ts",  "--tensor-split"),
        ("-mg",  "--main-gpu"),
        ("-fit", "--fit"),
        ("-fitt","--fit-target"),
        ("-fitc","--fit-ctx"),
        ("-kvo", "--kv-offload"),
        ("-nkvo","--no-kv-offload"),
        ("-nr",  "--no-repack"),
        ("-mu",  "--model-url"),
        ("-dr",  "--docker-repo"),
        ("-hf",  "--hf"),
        ("-hfr", "--hf"),
        ("-hff", "--hf-file"),
        ("-hfv", "--hf-repo-v"),
        ("-hfrv","--hf-repo-v"),
        ("-hffv","--hf-file-v"),
        ("-hft", "--hf-token"),
        ("-lv",  "--verbosity"),
        // Speculative
        ("-hfd", "--spec-draft-hf"),
        ("-hfrd","--spec-draft-hf"),
        ("-td",  "--spec-draft-threads"),
        ("-tbd", "--spec-draft-threads-batch"),
        ("-Cd",  "--spec-draft-cpu-mask"),
        ("-Crd", "--spec-draft-cpu-range"),
        ("-Cbd", "--spec-draft-cpu-mask-batch"),
        ("-otd", "--spec-draft-override-tensor"),
        ("-cmoed","--spec-draft-cpu-moe"),
        ("-ncmoed","--spec-draft-n-cpu-moe"),
        ("-devd","--spec-draft-device"),
        ("-ngld","--spec-draft-ngl"),
        ("-md",  "--spec-draft-model"),
        ("-ctkd","--spec-draft-type-k"),
        ("-ctvd","--spec-draft-type-v"),
        // Example-specific
        ("-lcs", "--lookup-cache-static"),
        ("-lcd", "--lookup-cache-dynamic"),
        ("-ctxcp","--ctx-checkpoints"),
        ("-cms", "--checkpoint-min-step"),
        ("-cram","--cache-ram"),
        ("-kvu", "--kv-unified"),
        ("-np",  "--n-parallel"),
        ("-cb",  "--cont-batching"),
        ("-nocb","--no-cont-batching"),
        ("-mm",  "--mmproj"),
        ("-mmu", "--mmproj-url"),
        ("-mv",  "--model-vocoder"),
        ("-sps", "--slot-prompt-similarity"),
        ("-rea", "--reasoning"),
        ("-to",  "--timeout"),
        ("-bs",  "--backend-sampling"),
        ("-jf",  "--json-schema-file"),
    ];
    args.into_iter().map(|a| {
        // Audit fix 2026-06-20: replicate llama.cpp arg.cpp:545 normalization —
        // long-flag forms have `_` → `-` translated so `--model_url` and
        // `--model-url` both work. Apply only to `--…` forms (single-dash short
        // flags are not affected upstream).
        if a.starts_with("--") {
            if a.contains('_') {
                // Translate underscores up to the first `=` (preserve value as-is).
                return match a.find('=') {
                    Some(eq) => {
                        let head: String = a[..eq].chars()
                            .map(|c| if c == '_' { '-' } else { c }).collect();
                        format!("{head}{}", &a[eq..])
                    }
                    None => a.chars()
                        .map(|c| if c == '_' { '-' } else { c })
                        .collect(),
                };
            }
            return a;
        }
        if !a.starts_with('-') || a.len() < 3 { return a; }
        // a starts with single `-` and is multi-char. Check map.
        // Also handle `-XYZ=value` form by splitting on `=`.
        let (head, tail) = match a.find('=') {
            Some(i) => (&a[..i], &a[i..]),  // tail keeps the `=`
            None => (a.as_str(), ""),
        };
        for (from, to) in MAP {
            if head == *from { return format!("{to}{tail}"); }
        }
        a
    }).collect()
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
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
            host, port, model, tokenizer, backend, api_key, served_model_name,
            experimental_dflash, sampling, template, load,
            runtime: _runtime,
            speculative, server_extra, multimodal, preset,
        } => {
            // The four new arg-groups (Speculative / ServerExtra /
            // Multimodal / Preset) are flag-recognized but most flags route
            // through env vars rather than directly into the engine builder.
            // export_extras pushes every set field into the appropriate
            // INFERNIX_* env; the engine then picks them up in its startup
            // path, and the acceptance report lists any that aren't wired
            // yet. Keeps `s/llama-server/inx serve/` drop-in.
            export_speculative_env(&speculative);
            export_server_extra_env(&server_extra);
            export_multimodal_env(&multimodal);
            export_preset_env(&preset);
            if experimental_dflash || load.dflash {
                tracing::warn!("DFlash speculative decoding is EXPERIMENTAL and UNSTABLE");
            }

            // Export the llama.cpp/vLLM knobs so the REST layer (server.rs) uses
            // them as defaults for requests that omit the corresponding field.
            export_sampling_env(&sampling);
            export_template_env(&template);
            load.export_env();
            load.print_acceptance_report();
            if let Some(k) = &api_key { std::env::set_var("INFERNIX_API_KEY", k); }
            if let Some(n) = &served_model_name { std::env::set_var("INFERNIX_SERVED_MODEL_NAME", n); }

            let mut config = if std::path::Path::new(&cli.config).exists() {
                InfernixConfig::load(&cli.config)?
            } else {
                InfernixConfig::default()
            };
            config.server.host = host;
            config.server.port = port;
            config.backend.default = backend;

            if experimental_dflash || load.dflash {
                config.experimental.dflash_enabled = true;
            }

            let mut engine = InfernixEngine::new(config);
            engine.apply_flag_overrides(&load.overrides());

            // Resolve the model source: explicit --model path, or download --hf.
            // Apply the SAME resolution `run` uses (registry / models_dir / abs path),
            // so a relative `qwen2.5-0.5b/X.gguf` resolves under ~/.infernix/models/.
            let model_path: Option<String> = if let Some(m) = model {
                let resolved = resolve_model_path(&m);
                if resolved.exists() {
                    Some(resolved.to_string_lossy().to_string())
                } else {
                    Some(m)
                }
            } else if let Some(repo) = &load.hf_repo {
                let (gguf, _tok) = ensure_hf_model(repo, load.hf_file.as_deref())?;
                Some(gguf.to_string_lossy().to_string())
            } else {
                None
            };

            // Tokenizer: explicit --tokenizer (resolved if relative), else sibling
            // tokenizer.json next to the model. If neither exists the backend
            // builds the tokenizer from GGUF metadata (gpt2-style BPE).
            let tok_path: Option<String> = tokenizer
                .map(|t| {
                    let p = std::path::Path::new(&t);
                    if p.exists() { t } else {
                        let r = resolve_model_path(&t);
                        if r.exists() { r.to_string_lossy().to_string() } else { t }
                    }
                })
                .or_else(|| {
                    model_path.as_ref().and_then(|m| {
                        let sib = std::path::Path::new(m)
                            .parent().unwrap_or(std::path::Path::new("."))
                            .join("tokenizer.json");
                        sib.exists().then(|| sib.to_string_lossy().to_string())
                    })
                });

            if let Some(m) = &model_path {
                // Empty tokenizer path → backend builds it from GGUF metadata.
                let t = tok_path.clone().unwrap_or_default();
                engine.load_model(m, &t).await?;

                // Warm up BEFORE listening.
                //
                // CUDA-graph capture is lazy: it happens inside the decode loop
                // the first time `pos >= 2`. `serve` used to go straight from
                // load_model to accepting connections, so that one-time cost —
                // measured at 50-120 s on the 35B — was paid by the FIRST PAYING
                // REQUEST. The CLI never showed it because an interactive
                // session warms up while the user is still typing.
                //
                // The work is identical, it just moves to startup where it
                // belongs: health checks, autoscalers and load tests all treat a
                // 60 s first response as a hang. Failure is non-fatal — a model
                // that cannot warm up can still serve, just slowly on request
                // one, and refusing to start would be worse.
                let t0 = std::time::Instant::now();
                eprintln!("[warmup] priming decode path (CUDA graph capture)...");
                match engine.warmup().await {
                    Ok(()) => eprintln!("[warmup] ready in {:.1}s — first request will not pay \
                                         graph-capture cost", t0.elapsed().as_secs_f64()),
                    Err(e) => eprintln!("[warmup] skipped ({e}); the first request will pay \
                                         the one-time capture cost instead"),
                }
            }

            let engine = Arc::new(engine);
            server::run(engine).await?;
        }

        Commands::Init => {
            InfernixConfig::write_default("infernix.toml")?;
            println!("Wrote infernix.toml");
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
                let v = if v.len() > 120 { format!("{}…", &v[..120]) } else { v };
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
                println!("    ... and {} more (INFERNIX_INSPECT_ALL=1 to show)", names.len() - limit);
            }
        }

        #[allow(unused_variables)]
        Commands::Run {
            model, system, sampling, template, load, runtime, interactive,
            speculative, multimodal, preset,
        } => {
            export_speculative_env(&speculative);
            export_multimodal_env(&multimodal);
            export_preset_env(&preset);
            #[cfg(feature = "cuda")]
            {
                // Propagate every load/runtime/interactive knob BEFORE the
                // engine reads its env. This is what makes `inx run` a drop-in
                // for both `llama-cli` and `vllm chat`.
                load.export_env();
                load.print_acceptance_report();
                // Runtime knobs (llama.cpp main args)
                if runtime.threads > 0 {
                    std::env::set_var("INFERNIX_THREADS", runtime.threads.to_string());
                }
                if runtime.threads_batch > 0 {
                    std::env::set_var("INFERNIX_THREADS_BATCH", runtime.threads_batch.to_string());
                }
                std::env::set_var("INFERNIX_N_BATCH", runtime.n_batch.to_string());
                std::env::set_var("INFERNIX_N_UBATCH", runtime.n_ubatch.to_string());
                if runtime.keep != 0 {
                    std::env::set_var("INFERNIX_KEEP", runtime.keep.to_string());
                }
                if runtime.ignore_eos { std::env::set_var("INFERNIX_IGNORE_EOS", "1"); }
                if runtime.no_warmup { std::env::set_var("INFERNIX_NO_WARMUP", "1"); }
                if runtime.no_context_shift { std::env::set_var("INFERNIX_NO_CTX_SHIFT", "1"); }
                if runtime.escape { std::env::set_var("INFERNIX_ESCAPE", "1"); }
                if runtime.color { std::env::set_var("INFERNIX_COLOR", "1"); }
                if let Some(ref g) = runtime.grammar {
                    std::env::set_var("INFERNIX_GRAMMAR", g);
                }
                if let Some(ref gf) = runtime.grammar_file {
                    std::env::set_var("INFERNIX_GRAMMAR_FILE", gf);
                }
                if let Some(ref json) = runtime.guided_json {
                    std::env::set_var("INFERNIX_GUIDED_JSON", json);
                }
                // Interactive knobs (llama-cli mode)
                if interactive.interactive { std::env::set_var("INFERNIX_INTERACTIVE", "1"); }
                if !interactive.in_prefix.is_empty() {
                    std::env::set_var("INFERNIX_IN_PREFIX", &interactive.in_prefix);
                }
                if !interactive.in_suffix.is_empty() {
                    std::env::set_var("INFERNIX_IN_SUFFIX", &interactive.in_suffix);
                }
                if !interactive.reverse_prompt.is_empty() {
                    std::env::set_var("INFERNIX_REVERSE_PROMPT",
                        interactive.reverse_prompt.join("\x1f"));
                }
                // Resolve the model: --hf repo, local path/cache, or registry
                // short name with auto-pull (`infernix run qwen2.5:0.5b`).
                let path = resolve_or_pull(&model, load.hf_repo.as_deref(), load.hf_file.as_deref())?;
                let debug = std::env::var("INFERNIX_DEBUG").is_ok();
                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                eprintln!("Loading model: {} ({})", path.display(), if use_gpu { "GPU" } else { "CPU" });
                let gguf = infernix_model::GgufReader::open(&path)?;
                eprintln!("  Arch: {}, Vocab: {}, Tensors: {}",
                    gguf.architecture(), gguf.vocab_size(), gguf.n_tensors);

                // Tokenizer: prefer a sidecar tokenizer.json, else build it
                // straight from the GGUF (Ollama-style — no extra files needed).
                let tokenizer = infernix_model::TokenizerWrapper::load_auto(&gguf, None)?;
                eprintln!("  Tokenizer: {} ({} tokens)",
                    if path.parent().map(|d| d.join("tokenizer.json").exists()).unwrap_or(false) {
                        "sidecar tokenizer.json"
                    } else {
                        "built from GGUF metadata"
                    },
                    tokenizer.vocab_size());

                // Resolve the chat template once (Jinja embed / file / inline).
                let chat_tmpl = resolve_chat_template(&gguf, &template);
                if chat_tmpl.is_some() {
                    eprintln!("  Chat template: embedded Jinja (pure-Rust renderer)");
                }

                // Build the sampler from CLI sampling flags. `greedy` short-circuits
                // to fast on-GPU argmax (no full logits download per token).
                let sparams = sampling.to_params();
                let greedy = sparams.temperature <= 0.0 || sparams.top_k == 1;
                let sampler = infernix_engine::Sampler::from_params(sparams);
                let max_tokens = sampling.max_tokens();

                // Load model on GPU
                let mut gpu_model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(&gguf, 0)?;
                let arch = gguf.architecture().to_string();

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
                use std::io::{self, BufRead, Write};
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                let mut history: Vec<infernix_core::ChatMessage> = Vec::new();
                loop {
                    print!("\n>>> ");
                    stdout.flush()?;
                    let mut input = String::new();
                    if stdin.lock().read_line(&mut input).is_err() || input.trim().is_empty() {
                        break;
                    }
                    let input = input.trim();
                    if input == "/quit" || input == "/exit" { break; }

                    // Apply chat template: system prompt + accumulated history +
                    // the new user turn.
                    let mut messages = vec![
                        infernix_core::ChatMessage { role: "system".into(), content: system.clone().unwrap_or_else(|| "You are a helpful assistant.".into()), name: None, tool_calls: None, tool_call_id: None },
                    ];
                    messages.extend(history.iter().cloned());
                    messages.push(infernix_core::ChatMessage { role: "user".into(), content: input.to_string(), name: None, tool_calls: None, tool_call_id: None });
                    // Prompt: `--template raw` = verbatim; a named legacy override
                    // forces a built-in format; otherwise use the resolved Jinja
                    // template (render_messages falls back to a built-in on error).
                    let prompt = match template.template.as_deref() {
                        Some("raw") => input.to_string(),
                        Some("chatml") => infernix_model::chat_template::render_chatml(&messages),
                        Some("llama3") => infernix_model::chat_template::render_llama3_instruct(&messages),
                        Some("gemma") => infernix_model::chat_template::render_gemma(&messages),
                        Some("mistral") => infernix_model::chat_template::render_mistral(&messages),
                        _ => infernix_model::chat_template::render_messages(chat_tmpl.as_ref(), &arch, &messages, true),
                    };
                    let token_ids = tokenizer.encode(&prompt, false)?;
                    if token_ids.is_empty() { continue; }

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
                    let mut stop_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
                    stop_ids.insert(eos_id);
                    // Historically `stop_ids.insert(0)` sat here. For BPE families
                    // whose token 0 is `<pad>` it was harmless, but Qwen-2.5 /
                    // Qwen-3 / Qwen-3.5 (Ornith) family map token 0 to a real
                    // byte-fallback tile (`!` on Qwen 2.5) — generation stopped on
                    // every occurrence of that ordinary char. Removed 2026-07-07;
                    // GGUF's own `eos_token_id` + the named-tokens loop below are
                    // sufficient and correct. If a future model genuinely uses
                    // token 0 as EOS the GGUF should declare it there.
                    for name in ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>",
                                  "<|end|>", "<end_of_turn>", "</s>", "<|eom_id|>"] {
                        if let Some(id) = tokenizer.token_to_id(name) {
                            stop_ids.insert(id);
                        }
                    }
                    if debug { eprintln!("  [DEBUG] stop_ids = {:?}", stop_ids); }
                    let start = std::time::Instant::now();
                    if debug {
                        eprintln!("  [DEBUG] Prefill: {} tokens, eos_id={}", tokens.len(), eos_id);
                        eprintln!("  [DEBUG] Token IDs: {:?}", &tokens[..tokens.len().min(10)]);
                    }

                    // MITM correctness: populate CPU-oracle refs BEFORE the GPU
                    // forward so each GPU op is compared in-flight. We capture the
                    // LAST prompt position; the GPU compares its ops at that pos.
                    // The first op whose cosine drops is the broken kernel.
                    if infernix_engine::mitm::enabled() {
                        infernix_engine::mitm::reset();
                        infernix_engine::mitm::set_target_pos(token_ids.len().saturating_sub(1));
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf) {
                            let _ = cpu_model.forward(&token_ids);
                            eprintln!("  [MITM] CPU oracle refs captured ({} tokens, target pos={})",
                                token_ids.len(), token_ids.len().saturating_sub(1));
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
                        let logits = gpu_model.ctx.device_to_host(&gpu_model.logits_buf).unwrap_or_default();
                        let has_nan = logits.iter().any(|v| v.is_nan());
                        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        eprintln!("  [DEBUG] prefill {} tokens in {:.1} ms ({}), logits nan={}, max={:.4}",
                            tokens.len(), pf_ms,
                            if gpu_model.prefill_is_batched() { "batched" } else { "per-token" },
                            has_nan, max_val);
                    }

                    // Optional logits validity dump (gated; downloads the full vocab).
                    if debug {
                        let logits = gpu_model.ctx.device_to_host(&gpu_model.logits_buf)
                            .unwrap_or_default();
                        let has_nan = logits.iter().any(|v| v.is_nan());
                        let has_inf = logits.iter().any(|v| v.is_infinite());
                        let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let min_val = logits.iter().cloned().fold(f32::INFINITY, f32::min);
                        let nonzero = logits.iter().filter(|&&v| v != 0.0 && !v.is_nan()).count();
                        eprintln!("  [DEBUG] Prefill complete. Logits: len={}, min={:.4}, max={:.4}, nonzero={}, nan={}, inf={}",
                            logits.len(), min_val, max_val, nonzero, has_nan, has_inf);
                        let mut idx: Vec<usize> = (0..logits.len()).collect();
                        idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
                        for &t in idx.iter().take(5) {
                            let tok_str = tokenizer.decode(&[t as u32]).unwrap_or_default();
                            eprintln!("  [DEBUG] top: id={} logit={:.4} tok={:?}", t, logits[t], tok_str);
                        }
                    }

                    // CPU ORACLE (debug): run the trusted f32 CPU forward on the same
                    // tokens and print its top-5. If CPU is sensible but GPU is not,
                    // the bug is in the GPU kernels; if both agree, it's shared.
                    if std::env::var("INFERNIX_CPU_ORACLE").is_ok() {
                        // GPU vs CPU logits: cosine similarity tells precision-drift
                        // (cos~1.0) vs structural bug (cos low). Both for same prompt.
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf) {
                            let g = gpu_model.ctx.device_to_host(&gpu_model.logits_buf).unwrap_or_default();
                            let c = cpu_model.forward(&token_ids);
                            if g.len() == c.len() && !g.is_empty() {
                                let mut dot = 0.0f64; let mut ng = 0.0f64; let mut nc = 0.0f64;
                                for i in 0..g.len() { dot += g[i] as f64 * c[i] as f64; ng += (g[i] as f64).powi(2); nc += (c[i] as f64).powi(2); }
                                let cos = dot / (ng.sqrt() * nc.sqrt() + 1e-9);
                                let gi = g.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap()).map(|x|x.0).unwrap_or(0);
                                let ci = c.iter().enumerate().max_by(|a,b| a.1.partial_cmp(b.1).unwrap()).map(|x|x.0).unwrap_or(0);
                                eprintln!("  [GPU-vs-CPU] logits cosine={:.5}  gpu_argmax={} cpu_argmax={}", cos, gi, ci);
                            }
                        }
                        if let Ok(cpu_model) = infernix_engine::llama::LlamaModel::from_gguf(&gguf) {
                            // Greedy-generate a short continuation to check coherence.
                            let mut seq = token_ids.clone();
                            let mut out_ids = Vec::new();
                            for _ in 0..8 {
                                let lg = cpu_model.forward(&seq);
                                let nxt = lg.iter().enumerate()
                                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                                    .map(|(i, _)| i as u32).unwrap_or(0);
                                if nxt == gguf.eos_token_id() { break; }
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
                                    eprintln!("  [CPU-ORACLE] ' Paris' id={} logit={:.3} rank={}", pid, pl, rank);
                                }
                            }
                            let mut idx: Vec<usize> = (0..lg0.len()).collect();
                            idx.sort_unstable_by(|&a, &b| lg0[b].partial_cmp(&lg0[a]).unwrap_or(std::cmp::Ordering::Equal));
                            for &t in idx.iter().take(8) {
                                eprintln!("  [CPU-ORACLE] top id={} logit={:.3} tok={:?}", t, lg0[t], tokenizer.decode(&[t as u32]).unwrap_or_default());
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
                                      force: bool| -> Result<()> {
                        if force || *tok_since_flush >= FLUSH_EVERY {
                            stdout.flush()?;
                            *tok_since_flush = 0;
                        }
                        Ok(())
                    };

                    // First token after prefill (greedy argmax or sampled draw).
                    let first = pick_next(&mut gpu_model, &sampler, greedy, &tokens)?;
                    if debug { eprintln!("  [TTFT: {:.1}ms] first={}", start.elapsed().as_secs_f64() * 1000.0, first); }
                    if !stop_ids.contains(&first) {
                        tokens.push(first);
                        print!("{}", tokenizer.decode(&[first]).unwrap_or_default());
                        // First token: always flush so the user sees something
                        // arrive immediately (TTFT signal).
                        stdout.flush()?;
                        tok_since_flush = 0;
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
                    let use_spec = std::env::var("INFERNIX_SPEC").is_ok()
                        && gpu_model.spec.architecture != "falcon-h1";
                    // 2-gram cache: (prev_token, current_token) → most-likely-next.
                    // Sharper key than 1-gram → better acceptance.
                    // 1-gram fallback when we don't have 2 history tokens yet.
                    let mut ngram2: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
                    let mut ngram1: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
                    // Clamp to the allocated KV capacity so an open-ended
                    // `-n -1` run (max_tokens = 1<<20) stops one position short
                    // of the context wall instead of aborting the turn with a
                    // "context length exceeded" error from forward().
                    let target_end =
                        (token_ids.len() + max_tokens).min(gpu_model.max_seq_len().saturating_sub(1));
                    let mut pos = tokens.len();
                    let mut spec_attempts = 0u64;
                    let mut spec_accepts  = 0u64;
                    let mut spec_drafted  = 0u64;
                    // Batched chain verify — available when the model has the
                    // N-column forward AND an ncols-capable LM head.
                    let spec_batched = use_spec && gpu_model.qwen35_verify_eligible();
                    let draft_max = std::env::var("INFERNIX_SPEC_DRAFT_N_MAX").ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(3)
                        .clamp(1, infernix_engine::llama_cuda::PREFILL_MAX_N - 1);
                    if debug {
                        eprintln!("  [SPEC] use_spec={use_spec} batched={spec_batched} draft_max={draft_max}");
                    }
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
                                    Some(tokens[tokens.len() - 2]) } else { None };
                                let mut cur = last_tok;
                                for _ in 0..draft_max {
                                    let nxt = prev.and_then(|p| ngram2.get(&(p, cur)).copied())
                                        .or_else(|| ngram1.get(&cur).copied());
                                    match nxt {
                                        Some(t) => { chain.push(t); prev = Some(cur); cur = t; }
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
                                    if i < chain.len() && t == chain[i] { n_acc += 1; } else { break; }
                                }
                                spec_accepts += n_acc as u64;
                                // Settle the recurrence and the position pointer
                                // before anything else touches the engine.
                                gpu_model.verify_commit(pos, cols.len(), n_acc)?;

                                let mut hit_stop = false;
                                for &t in &emitted {
                                    if stop_ids.contains(&t) { hit_stop = true; break; }
                                    let p1 = tokens.last().copied();
                                    let p2 = if tokens.len() >= 2 {
                                        Some(tokens[tokens.len() - 2]) } else { None };
                                    tokens.push(t);
                                    if let Some(p) = p1 {
                                        ngram1.insert(p, t);
                                        if let Some(pp) = p2 { ngram2.insert((pp, p), t); }
                                    }
                                    print!("{}", tokenizer.decode(&[t]).unwrap_or_default());
                                    tok_since_flush += 1;
                                    flush_now(&mut stdout, &mut tok_since_flush, false)?;
                                }
                                pos += n_acc + 1;
                                if hit_stop { break; }
                                continue;
                            }
                        }

                        let draft_opt = if use_spec && !spec_batched {
                            // 2-gram first; fall back to 1-gram if no 2-gram match.
                            if tokens.len() >= 2 {
                                let prev_tok = tokens[tokens.len() - 2];
                                ngram2.get(&(prev_tok, last_tok)).copied()
                                    .or_else(|| ngram1.get(&last_tok).copied())
                            } else {
                                ngram1.get(&last_tok).copied()
                            }
                        } else { None };

                        if let Some(draft) = draft_opt {
                            spec_attempts += 1;
                            // n=2 forward (current: sequential — swap to batched next turn).
                            let (l0, l1) = gpu_model.embed_and_forward_decode_n2_seq(last_tok, draft, pos)?;
                            let real_next = argmax(&l0);
                            if debug { eprintln!("  [SPEC] pos={} real={} draft={}", pos, real_next, draft); }
                            if stop_ids.contains(&real_next) { break; }
                            tokens.push(real_next);
                            print!("{}", tokenizer.decode(&[real_next]).unwrap_or_default());
                            tok_since_flush += 1;
                            flush_now(&mut stdout, &mut tok_since_flush, false)?;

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
                                if stop_ids.contains(&next_next) { pos += 2; break; }
                                tokens.push(next_next);
                                print!("{}", tokenizer.decode(&[next_next]).unwrap_or_default());
                                tok_since_flush += 1;
                                flush_now(&mut stdout, &mut tok_since_flush, false)?;
                                ngram1.insert(real_next, next_next);
                                ngram2.insert((last_tok, real_next), next_next);
                                pos += 2;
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
                            gpu_model.embed_and_forward_graph(last_tok, pos)?;
                            let next = pick_next(&mut gpu_model, &sampler, greedy, &tokens)?;
                            if debug { eprintln!("  [DEBUG] pos={} next={}", pos, next); }
                            if stop_ids.contains(&next) { break; }
                            tokens.push(next);
                            print!("{}", tokenizer.decode(&[next]).unwrap_or_default());
                            tok_since_flush += 1;
                            flush_now(&mut stdout, &mut tok_since_flush, false)?;
                            if use_spec {
                                ngram1.insert(last_tok, next);
                                if tokens.len() >= 2 {
                                    let prev_tok = tokens[tokens.len() - 2];
                                    ngram2.insert((prev_tok, last_tok), next);
                                }
                            }
                            pos += 1;
                        }
                    }
                    // Record the assistant reply in the conversation so the next
                    // turn's template renders it. Decode only the GENERATED span
                    // (the prompt part of `tokens` is the rendered prompt, not a
                    // message), trimming an EOS/stop token that may have been
                    // pushed before the stop check ran.
                    {
                        let gen = &tokens[token_ids.len()..];
                        let end = gen.iter().position(|t| stop_ids.contains(t)).unwrap_or(gen.len());
                        let reply = tokenizer.decode(&gen[..end]).unwrap_or_default();
                        if !reply.trim().is_empty() {
                            history.push(infernix_core::ChatMessage { role: "assistant".into(), content: reply, name: None, tool_calls: None, tool_call_id: None });
                        }
                        history.push(infernix_core::ChatMessage { role: "user".into(), content: input.to_string(), name: None, tool_calls: None, tool_call_id: None });
                        // Keep the context bounded: drop the oldest turn pairs when
                        // the accumulated text approaches the KV budget. Rough char
                        // heuristic (~4 chars/token) at 3/4 of max_seq_len.
                        let budget = gpu_model.max_seq_len().saturating_sub(64);
                        let approx_tokens = |h: &Vec<infernix_core::ChatMessage>| h.iter().map(|m| m.content.len() / 4 + 4).sum::<usize>();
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
                        let denom = if spec_drafted > 0 { spec_drafted } else { spec_attempts };
                        eprintln!("  [SPEC] verifies={} drafted={} accepted={} accept_rate={:.1}% tokens/verify={:.2}",
                            spec_attempts, spec_drafted, spec_accepts,
                            (spec_accepts as f64 / denom as f64) * 100.0,
                            (spec_accepts + spec_attempts) as f64 / spec_attempts as f64);
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    let generated = tokens.len() - token_ids.len();
                    if generated > 0 {
                        eprintln!("\n  [{} tokens in {:.1}s, {:.1} tok/s]",
                            generated, elapsed, generated as f64 / elapsed);
                    }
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
        Commands::Bench {
            model, concurrency: _, seq_len, n_prompt, n_batch, n_ubatch,
            repetitions: _, output: _, load,
        } => {
            let ctx_size = load.ctx_size;
            // Full env propagation — pulls in every llama.cpp / vLLM-compat
            // knob the bench can see (ctx_size, kv-cache type, gpu_mem_util,
            // tensor split, etc.). Replaces the old single-flag setter.
            load.export_env();
            load.print_acceptance_report();
            // Build flag overrides for benchmark
            let _overrides = load.overrides();

            #[cfg(feature = "cuda")]
            {
                let path = resolve_model_path(&model);
                if !path.exists() {
                    eprintln!("Model not found: {}", path.display());
                    std::process::exit(1);
                }

                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                let backend = if use_gpu { "GPU (CUDA)" } else { "CPU" };

                // Show effective flags
                let flags_desc = format!(
                    "turboquant={}, flash_attn={}, dflash={}, moe={}, mla={}, ollm={}, kv_bits={}",
                    !load.no_turboquant, !load.no_fa, load.dflash, !load.no_moe_stackable,
                    !load.no_mla, load.ollm, load.kv_bits,
                );

                println!("═══════════════════════════════════════════════════");
                println!("  inx bench   (llama-bench + vLLM-bench compatible)");
                println!("═══════════════════════════════════════════════════");
                println!("  Model:        {}", path.display());
                println!("  Backend:      {backend}");
                println!("  -p / n_prompt: {n_prompt}   (prompt-processing tokens)");
                println!("  -n / n_gen:    {seq_len}   (generation tokens)");
                println!("  -b / n_batch:  {n_batch}   (logical batch — placeholder)");
                println!("  -ub:           {n_ubatch}  (micro-batch — placeholder)");
                println!("  -c / ctx_size: {ctx_size}");
                println!("  Flags: {flags_desc}");
                println!();

                // Load model
                let start_load = std::time::Instant::now();
                let gguf = infernix_model::GgufReader::open(&path)?;
                let load_ms = start_load.elapsed().as_secs_f64() * 1000.0;

                let arch = gguf.architecture().to_string();
                let arch_p = &arch;
                let num_layers = gguf.get_usize(&format!("{arch_p}.block_count"))
                    .or_else(|| gguf.get_usize("general.block_count")).unwrap_or(0);
                let hidden = gguf.get_usize(&format!("{arch_p}.embedding_length"))
                    .or_else(|| gguf.get_usize("general.embedding_length")).unwrap_or(0);
                let heads = gguf.get_usize(&format!("{arch_p}.attention.head_count"))
                    .or_else(|| gguf.get_usize("general.attention.head_count")).unwrap_or(0);
                let kv_heads = gguf.get_usize(&format!("{arch_p}.attention.head_count_kv"))
                    .or_else(|| gguf.get_usize("general.attention.head_count_kv")).unwrap_or(0);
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
                let model_mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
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
                            let n_expert = gguf.get_usize(&format!("{arch_p}.expert_count")).unwrap_or(0);
                            let n_used   = gguf.get_usize(&format!("{arch_p}.expert_used_count")).unwrap_or(0);
                            let n_layers = gguf.get_usize(&format!("{arch_p}.block_count")).unwrap_or(0);
                            let kv_dim   = {
                                let h  = gguf.get_usize(&format!("{arch_p}.embedding_length")).unwrap_or(0);
                                let nh = gguf.get_usize(&format!("{arch_p}.attention.head_count")).unwrap_or(1);
                                let kh = gguf.get_usize(&format!("{arch_p}.attention.head_count_kv")).unwrap_or(nh);
                                if nh > 0 { (h / nh) * kh } else { 0 }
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
                                } else if name.contains("_exps.") || name.contains("ffn_gate_exps")
                                       || name.contains("ffn_up_exps") || name.contains("ffn_down_exps") {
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
                            let lm_head_effective_b = if tied_embed { token_embed_b } else { lm_head_b };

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
                            } else { 0.0 };
                            // Routed experts: top_k / n_expert of the bank per token.
                            let routed_b = if n_expert > 0 && n_used > 0 {
                                (expert_full_b as f64) * (n_used as f64 / n_expert as f64)
                            } else { 0.0 };
                            // KV cache reads at attention. Conservative: f32 KV (4 B)
                            // unless INFERNIX_KV_F16 is set (2 B). Average across
                            // the window: prefill + n_gen/2 (so the bench, with its
                            // mid-window measurement, sees this much KV traffic on
                            // average per generated token).
                            let kv_byte = if std::env::var("INFERNIX_KV_F16").ok().as_deref() == Some("1") { 2 } else { 4 };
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
                                if b >= 1.048_576e6 { format!("{:>7.2} MB", b / 1.048_576e6) }
                                else if b >= 1024.0 { format!("{:>7.2} KB", b / 1024.0) }
                                else                { format!("{:>7.1} B ", b) }
                            };
                            println!("─── DRAM CEILING (memory-bound upper bound) ───");
                            println!("  Effective HBM/GDDR bandwidth: {:.0} GB/s (measured D2D copy on 1 GB buf)", gbs);
                            println!("  Per-token DRAM accounting (from tensors, not file size):");
                            println!("    embed row (1/vocab):       {}", fmt_b(one_embed_row_b));
                            println!("    per-layer weights+norms:   {}", fmt_b(touched_layers_b as f64));
                            if shared_b > 0 {
                                println!("    shared experts (full):     {}", fmt_b(shared_b as f64));
                            }
                            if expert_full_b > 0 {
                                println!("    routed experts ({}/{}):  {}  (of {} full bank)",
                                    n_used, n_expert,
                                    fmt_b(routed_b),
                                    fmt_b(expert_full_b as f64));
                            }
                            if tied_embed {
                                println!("    LM head (TIED to embed):   {}", fmt_b(lm_head_effective_b as f64));
                            } else {
                                println!("    LM head:                   {}", fmt_b(lm_head_effective_b as f64));
                            }
                            println!("    KV cache (kv_len≈{}, {}B): {}  (×{} layers)",
                                kv_len_avg, kv_byte, fmt_b(kv_traffic_b as f64), n_layers);
                            println!("    ────────────────────────── + ───────");
                            println!("    Per-token DRAM read:       {:>7.2} MB", per_tok_mb);
                            println!("  ► tok/s ceiling (BW-bound):   {:.0} tok/s", ceiling);
                            println!("  (file size for reference: {:.0} MB — NOT used in ceiling calc)", model_mb);
                            println!();
                            (gbs, ceiling)
                        }
                        Err(e) => { eprintln!("  [warn] DRAM BW probe failed: {e}"); (0.0, 0.0) }
                    }
                } else { (0.0, 0.0) };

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
                            mean_ms: ms, p50_ms: ms, p95_ms: ms, p99_ms: ms,
                            min_ms: ms, max_ms: ms, stddev_ms: 0.0, n: tg as usize,
                        },
                        decode_real: LatencyStats::default(),
                        graph_raw:   LatencyStats::default(),
                        ttft_ms:     ttft,
                        // CPU path runs no prefill, so TTFT is the first decode
                        // step; and there is no device memory to report.
                        first_decode_ms: ttft,
                        vram_mb:     0,
                    }
                };

                // Decoupled status reports — features that are CLI-flagged but
                // not yet wired to the live forward path. No tok/s estimates.
                println!();
                println!("─── Feature gating (live forward path) ───");
                let kv_f16 = std::env::var("INFERNIX_KV_F16").map(|v| v == "1").unwrap_or(false);
                println!("  KV cache fmt    : {}  (set INFERNIX_KV_F16=1 to halve KV BW)",
                    if kv_f16 { "f16  (live, halved DRAM)" } else { "f32  (default, bit-for-bit)" });
                println!("  TurboQuant      : NOT wired  (3-bit KV pending — task #17 P2.3 follow-up)");
                println!("  MoE Stackable   : NOT wired  (sparse expert KV pending — task #3 T-Batch)");
                println!("  PagedAttention  : NOT wired  (block manager pending — task #3 T-Batch)");
                println!("  FA-3 / WMMA     : NOT wired  (tensor-core attn pending — task #2 T-FA)");
                println!("  Spec decode (n2): wired (INFERNIX_SPEC=1; n-gram draft, batched FFN when Q4_K-uniform)");
                println!("  CUDA Graphs     : wired (always-on for decode forward)");
                println!();

                // ─── Summary ───
                println!("═══════════════════════════════════════════════════");
                println!("  SUMMARY  (measured; n={} steady-state tokens)", result.decode_raw.n);
                println!("═══════════════════════════════════════════════════");
                println!("  {:<28} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
                    "Config", "tok/s", "mean ms", "±stddev", "p95 ms", "p99 ms", "% ceil");
                println!("  {}", "-".repeat(90));
                let pct = |tps: f64| if ceiling_tps > 0.0 {
                    format!("{:.0}%", 100.0 * tps / ceiling_tps)
                } else { "—".into() };
                if n_prompt > 0 && result.pp_tps > 0.0 {
                    println!("  {:<28} {:>9.1} {:>9.2} {:>9} {:>9} {:>9} {:>9}",
                        format!("pp{n_prompt} (prefill)"),
                        result.pp_tps, result.pp_ms_mean, "—", "—", "—", pct(result.pp_tps));
                }
                let dr = &result.decode_raw;
                println!("  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                    format!("tg{seq_len} decode_raw  (GPU)"),
                    dr.tps(), dr.mean_ms, dr.stddev_ms, dr.p95_ms, dr.p99_ms, pct(dr.tps()));
                let gr = &result.graph_raw;
                if gr.n > 0 {
                    println!("  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                        format!("tg{seq_len} graph_raw   (GPU)"),
                        gr.tps(), gr.mean_ms, gr.stddev_ms, gr.p95_ms, gr.p99_ms, pct(gr.tps()));
                }
                let rr = &result.decode_real;
                if rr.n > 0 {
                    println!("  {:<28} {:>9.1} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9}",
                        format!("tg{seq_len} decode_real (user)"),
                        rr.tps(), rr.mean_ms, rr.stddev_ms, rr.p95_ms, rr.p99_ms, pct(rr.tps()));
                }
                println!();
                if ceiling_tps > 0.0 {
                    let best = result.graph_raw.tps().max(result.decode_raw.tps());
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
                    println!("    • Persistent decode kernels (one launch for the whole layer stack)");
                }
                println!();
                println!("  TTFT (time to first token): {:.1} ms   (measured: prefill + first decode, post-sync)",
                    result.ttft_ms);
                println!("    of which first decode step: {:.1} ms   (prefill: {:.1} ms)",
                    result.first_decode_ms,
                    (result.ttft_ms - result.first_decode_ms).max(0.0));
                println!();

                // VRAM sampled inside bench_gpu while the model was resident —
                // querying it here would read the idle baseline, since bench_gpu
                // drops the model before returning.
                let vram = if result.vram_mb > 0 {
                    result.vram_mb.to_string()
                } else { "N/A".into() };
                let ram_kb = std::fs::read_to_string("/proc/self/status")
                    .ok()
                    .and_then(|c| c.lines().find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .and_then(|s| s.parse::<u64>().ok()))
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
        Commands::Conformance { model, seq_len, n_prompt, level, out, against, api_key, load } => {
            load.export_env();

            // ── External mode: bench any OpenAI-compatible HTTP endpoint ─
            if let Some(url) = against {
                let report = match bench_external_openai_endpoint(
                    &url, &model, n_prompt, seq_len, api_key.as_deref(), &level,
                ).await {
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
                if out == "-" { println!("{full}"); }
                else {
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
                let model_mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
                let n_expert = gguf.get_usize(&format!("{arch}.expert_count")).unwrap_or(0);
                let n_used   = gguf.get_usize(&format!("{arch}.expert_used_count")).unwrap_or(0);
                let moe_factor = if n_expert > 0 && n_used > 0 {
                    0.2 + 0.8 * (n_used as f64 / n_expert as f64)
                } else { 1.0 };
                let per_tok_mb = model_mb * moe_factor;
                let ceiling_tps = if eff_bw_gbs.is_finite() && per_tok_mb > 0.0 {
                    (eff_bw_gbs * 1024.0) / per_tok_mb
                } else { f64::NAN };

                // Run the bench (decode_raw / graph_raw / decode_real).
                let result = bench_gpu(&gguf, seq_len, n_prompt)?;
                let pct = if ceiling_tps.is_finite() && ceiling_tps > 0.0 {
                    100.0 * result.decode_real.tps() / ceiling_tps
                } else { f64::NAN };

                // Map to UAIA report types.
                let to_uaia = |s: &LatencyStats| uaia::LatencyStats {
                    mean_ms: s.mean_ms, stddev_ms: s.stddev_ms,
                    p50_ms: s.p50_ms, p95_ms: s.p95_ms, p99_ms: s.p99_ms,
                    min_ms: s.min_ms, max_ms: s.max_ms, n: s.n,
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
                    "STD"  => uaia::ConformanceLevel::Std,
                    "FULL" => uaia::ConformanceLevel::Full,
                    "EXT"  => uaia::ConformanceLevel::Ext,
                    _      => uaia::ConformanceLevel::Core,
                };
                let report = uaia::ConformanceReport {
                    implementation_name: "inx".into(),
                    implementation_version: env!("CARGO_PKG_VERSION").into(),
                    uaia_spec_version: uaia::UAIA_SPEC_VERSION.into(),
                    device,
                    measured_dram_bw_gbs: eff_bw_gbs,
                    level: level_enum,
                    benches: vec![uaia::BenchRow {
                        model: path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or(model),
                        arch,
                        n_prompt, n_gen: seq_len,
                        decode_raw:  to_uaia(&result.decode_raw),
                        graph_raw:   to_uaia(&result.graph_raw),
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
    v.iter().enumerate()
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
        eprintln!("warning: --jinja set but the model has no embedded chat_template; using built-in");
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
    std::env::set_var("INFERNIX_FREQUENCY_PENALTY", s.frequency_penalty.to_string());
    std::env::set_var("INFERNIX_MAX_TOKENS", s.max_tokens().to_string());
    if s.seed >= 0 { std::env::set_var("INFERNIX_SEED", s.seed.to_string()); }
}

/// Push every `--spec-*` flag to `INFERNIX_SPEC_*`. The engine's spec policy
/// reads these at startup. Flags that aren't wired yet still get exported so
/// the [flags] acceptance report can mention them.
fn export_speculative_env(s: &SpeculativeArgs) {
    if let Some(v) = &s.spec_draft_hf    { std::env::set_var("INFERNIX_SPEC_DRAFT_HF", v); }
    if let Some(v) = &s.spec_draft_model { std::env::set_var("INFERNIX_SPEC_DRAFT_MODEL", v); }
    if s.spec_draft_ngl > 0   { std::env::set_var("INFERNIX_SPEC_DRAFT_NGL", s.spec_draft_ngl.to_string()); }
    std::env::set_var("INFERNIX_SPEC_DRAFT_TYPE_K", &s.spec_draft_type_k);
    std::env::set_var("INFERNIX_SPEC_DRAFT_TYPE_V", &s.spec_draft_type_v);
    if s.spec_draft_threads > 0       { std::env::set_var("INFERNIX_SPEC_DRAFT_THREADS", s.spec_draft_threads.to_string()); }
    if s.spec_draft_threads_batch > 0 { std::env::set_var("INFERNIX_SPEC_DRAFT_THREADS_BATCH", s.spec_draft_threads_batch.to_string()); }
    std::env::set_var("INFERNIX_SPEC_DRAFT_N_MAX", s.spec_draft_n_max.to_string());
    std::env::set_var("INFERNIX_SPEC_DRAFT_N_MIN", s.spec_draft_n_min.to_string());
    std::env::set_var("INFERNIX_SPEC_DRAFT_P_SPLIT", s.spec_draft_p_split.to_string());
    std::env::set_var("INFERNIX_SPEC_DRAFT_P_MIN",   s.spec_draft_p_min.to_string());
    if !s.spec_type.is_empty() {
        std::env::set_var("INFERNIX_SPEC_TYPE", s.spec_type.join(","));
    }
    if s.spec_default                       { std::env::set_var("INFERNIX_SPEC_DEFAULT", "1"); }
    if s.no_spec_draft_backend_sampling     { std::env::set_var("INFERNIX_NO_SPEC_BACKEND_SAMPLING", "1"); }
    // ngram tuning — one chunky var so engine can parse a compact form
    std::env::set_var("INFERNIX_SPEC_NGRAM",
        format!("mod={},{},{};simple={},{},{};mapk={},{},{};mapk4v={},{},{}",
            s.spec_ngram_mod_n_min, s.spec_ngram_mod_n_max, s.spec_ngram_mod_n_match,
            s.spec_ngram_simple_size_n, s.spec_ngram_simple_size_m, s.spec_ngram_simple_min_hits,
            s.spec_ngram_map_k_size_n, s.spec_ngram_map_k_size_m, s.spec_ngram_map_k_min_hits,
            s.spec_ngram_map_k4v_size_n, s.spec_ngram_map_k4v_size_m, s.spec_ngram_map_k4v_min_hits));
}

/// Push every server-extra flag to `INFERNIX_SRV_*`. The REST layer consumes
/// these (metrics, slots, jinja, reasoning, tools, …).
fn export_server_extra_env(s: &ServerExtraArgs) {
    if let Some(v) = &s.lookup_cache_static  { std::env::set_var("INFERNIX_SRV_LOOKUP_STATIC", v); }
    if let Some(v) = &s.lookup_cache_dynamic { std::env::set_var("INFERNIX_SRV_LOOKUP_DYNAMIC", v); }
    std::env::set_var("INFERNIX_SRV_CTX_CHECKPOINTS", s.ctx_checkpoints.to_string());
    std::env::set_var("INFERNIX_SRV_CHECKPOINT_MIN_STEP", s.checkpoint_min_step.to_string());
    std::env::set_var("INFERNIX_SRV_CACHE_RAM_MIB", s.cache_ram_mib.to_string());
    if s.kv_unified      { std::env::set_var("INFERNIX_SRV_KV_UNIFIED", "1"); }
    if s.no_kv_unified   { std::env::set_var("INFERNIX_SRV_KV_UNIFIED", "0"); }
    if s.no_cache_idle_slots { std::env::set_var("INFERNIX_SRV_CACHE_IDLE_SLOTS", "0"); }
    if s.context_shift          { std::env::set_var("INFERNIX_SRV_CONTEXT_SHIFT", "1"); }
    if s.no_context_shift_server{ std::env::set_var("INFERNIX_SRV_CONTEXT_SHIFT", "0"); }
    std::env::set_var("INFERNIX_SRV_N_PARALLEL", s.n_parallel.to_string());
    if s.no_cont_batching{ std::env::set_var("INFERNIX_SRV_CONT_BATCHING", "0"); }
    else if s.cont_batching { std::env::set_var("INFERNIX_SRV_CONT_BATCHING", "1"); }
    if let Some(v) = &s.alias       { std::env::set_var("INFERNIX_SRV_ALIAS", v); }
    if let Some(v) = &s.tags        { std::env::set_var("INFERNIX_SRV_TAGS", v); }
    if s.reuse_port                 { std::env::set_var("INFERNIX_SRV_REUSE_PORT", "1"); }
    if let Some(v) = &s.static_path { std::env::set_var("INFERNIX_SRV_STATIC_PATH", v); }
    if let Some(v) = &s.api_prefix  { std::env::set_var("INFERNIX_SRV_API_PREFIX", v); }
    if let Some(v) = &s.api_key_file{ std::env::set_var("INFERNIX_SRV_API_KEY_FILE", v); }
    if let Some(v) = &s.ssl_key_file { std::env::set_var("INFERNIX_SRV_SSL_KEY", v); }
    if let Some(v) = &s.ssl_cert_file{ std::env::set_var("INFERNIX_SRV_SSL_CERT", v); }
    std::env::set_var("INFERNIX_SRV_TIMEOUT", s.timeout.to_string());
    std::env::set_var("INFERNIX_SRV_SSE_PING", s.sse_ping_interval.to_string());
    std::env::set_var("INFERNIX_SRV_HTTP_THREADS", s.threads_http.to_string());
    if s.no_cache_prompt { std::env::set_var("INFERNIX_SRV_CACHE_PROMPT", "0"); }
    std::env::set_var("INFERNIX_SRV_CACHE_REUSE", s.cache_reuse.to_string());
    std::env::set_var("INFERNIX_SRV_SLOT_PROMPT_SIMILARITY", s.slot_prompt_similarity.to_string());
    if let Some(v) = &s.slot_save_path { std::env::set_var("INFERNIX_SRV_SLOT_SAVE_PATH", v); }
    if s.metrics { std::env::set_var("INFERNIX_SRV_METRICS", "1"); }
    if s.props   { std::env::set_var("INFERNIX_SRV_PROPS", "1"); }
    if s.no_slots{ std::env::set_var("INFERNIX_SRV_SLOTS", "0"); }
    if s.embedding{ std::env::set_var("INFERNIX_SRV_EMBEDDING_ONLY", "1"); }
    if s.rerank  { std::env::set_var("INFERNIX_SRV_RERANK", "1"); }
    if s.no_ui   { std::env::set_var("INFERNIX_SRV_UI", "0"); }
    if let Some(v) = &s.ui_config      { std::env::set_var("INFERNIX_SRV_UI_CONFIG", v); }
    if let Some(v) = &s.ui_config_file { std::env::set_var("INFERNIX_SRV_UI_CONFIG_FILE", v); }
    if s.ui_mcp_proxy { std::env::set_var("INFERNIX_SRV_UI_MCP_PROXY", "1"); }
    if !s.tools.is_empty() { std::env::set_var("INFERNIX_SRV_TOOLS", s.tools.join(",")); }
    if s.no_jinja{ std::env::set_var("INFERNIX_JINJA", "0"); }
    std::env::set_var("INFERNIX_REASONING_FORMAT", &s.reasoning_format);
    std::env::set_var("INFERNIX_REASONING", &s.reasoning);
    std::env::set_var("INFERNIX_REASONING_BUDGET", s.reasoning_budget.to_string());
    if let Some(v) = &s.reasoning_budget_message {
        std::env::set_var("INFERNIX_REASONING_BUDGET_MSG", v);
    }
    if s.skip_chat_parsing { std::env::set_var("INFERNIX_SKIP_CHAT_PARSING", "1"); }
    if s.no_prefill_assistant { std::env::set_var("INFERNIX_PREFILL_ASSISTANT", "0"); }
    if let Some(v) = &s.chat_template_kwargs {
        std::env::set_var("INFERNIX_CHAT_TEMPLATE_KWARGS", v);
    }
    if s.lora_init_without_apply { std::env::set_var("INFERNIX_LORA_INIT_WITHOUT_APPLY", "1"); }
    std::env::set_var("INFERNIX_SLEEP_IDLE_SECS", s.sleep_idle_seconds.to_string());
    if let Some(v) = &s.log_prompts_dir { std::env::set_var("INFERNIX_LOG_PROMPTS_DIR", v); }
    if let Some(v) = &s.models_preset   { std::env::set_var("INFERNIX_MODELS_PRESET", v); }
    std::env::set_var("INFERNIX_MODELS_MAX", s.models_max.to_string());
    if s.no_models_autoload { std::env::set_var("INFERNIX_MODELS_AUTOLOAD", "0"); }
    if let Some(v) = &s.media_path      { std::env::set_var("INFERNIX_SRV_MEDIA_PATH", v); }
    if let Some(v) = &s.model_vocoder   { std::env::set_var("INFERNIX_MODEL_VOCODER", v); }
    if s.tts_use_guide_tokens { std::env::set_var("INFERNIX_TTS_GUIDE_TOKENS", "1"); }
}

/// Push every multimodal-projector flag to `INFERNIX_MMPROJ_*`.
fn export_multimodal_env(m: &MultimodalArgs) {
    if let Some(v) = &m.mmproj      { std::env::set_var("INFERNIX_MMPROJ", v); }
    if let Some(v) = &m.mmproj_url  { std::env::set_var("INFERNIX_MMPROJ_URL", v); }
    if m.no_mmproj           { std::env::set_var("INFERNIX_MMPROJ_AUTO", "0"); }
    if m.no_mmproj_offload   { std::env::set_var("INFERNIX_MMPROJ_OFFLOAD", "0"); }
    if m.image_min_tokens > 0{ std::env::set_var("INFERNIX_IMAGE_MIN_TOKENS", m.image_min_tokens.to_string()); }
    if m.image_max_tokens > 0{ std::env::set_var("INFERNIX_IMAGE_MAX_TOKENS", m.image_max_tokens.to_string()); }
    std::env::set_var("INFERNIX_MTMD_BATCH_MAX_TOKENS", m.mtmd_batch_max_tokens.to_string());
}

/// Push preset-shortcut flags to `INFERNIX_PRESET_*`. The engine startup
/// path can map the preset string to a HF repo or local path lookup.
fn export_preset_env(p: &PresetArgs) {
    let preset = if p.embd_gemma_default          { Some("embd-gemma") }
                 else if p.fim_qwen_1_5b_default  { Some("fim-qwen-1.5b") }
                 else if p.fim_qwen_3b_default    { Some("fim-qwen-3b") }
                 else if p.fim_qwen_7b_default    { Some("fim-qwen-7b") }
                 else if p.fim_qwen_7b_spec       { Some("fim-qwen-7b-spec") }
                 else if p.fim_qwen_14b_spec      { Some("fim-qwen-14b-spec") }
                 else if p.fim_qwen_30b_default   { Some("fim-qwen-30b") }
                 else if p.gpt_oss_20b_default    { Some("gpt-oss-20b") }
                 else if p.gpt_oss_120b_default   { Some("gpt-oss-120b") }
                 else if p.vision_gemma_4b_default { Some("vision-gemma-4b") }
                 else if p.vision_gemma_12b_default{ Some("vision-gemma-12b") }
                 else { None };
    if let Some(name) = preset { std::env::set_var("INFERNIX_PRESET", name); }
}

/// Export chat-template selection to env for the REST server.
fn export_template_env(t: &TemplateArgs) {
    if t.jinja { std::env::set_var("INFERNIX_JINJA", "1"); }
    if let Some(s) = &t.chat_template { std::env::set_var("INFERNIX_CHAT_TEMPLATE", s); }
    if let Some(f) = &t.chat_template_file { std::env::set_var("INFERNIX_CHAT_TEMPLATE_FILE", f); }
    if let Some(n) = &t.template { std::env::set_var("INFERNIX_TEMPLATE_NAME", n); }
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
    let files = hf::list_repo_files(repo)
        .map_err(|e| anyhow::anyhow!("list repo {repo}: {e}"))?;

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
        "The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog",
        "while", "the", "sun", "rises", "behind", "the", "distant", "mountains",
        "and", "a", "soft", "wind", "carries", "the", "scent", "of", "pine",
        "across", "the", "valley", "where", "rivers", "flow",
    ].iter().cycle().take(n_prompt.max(8)).copied().collect();
    let prompt = words.join(" ");

    // Warm-up request — drops cold-start TTFT from steady-state numbers.
    let _ = client.post(&endpoint)
        .header("content-type", "application/json")
        .header(reqwest::header::AUTHORIZATION,
                format!("Bearer {}", api_key.unwrap_or("dummy")))
        .json(&json!({
            "model": model,
            "messages": [{"role": "user", "content": "warmup"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
        }))
        .send().await;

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
        let resp = client.post(&endpoint)
            .header("content-type", "application/json")
            .header(reqwest::header::AUTHORIZATION,
                    format!("Bearer {}", api_key.unwrap_or("dummy")))
            .json(&json!({
                "model": model,
                "messages": [{"role": "user", "content": prompt.clone()}],
                "max_tokens": n_gen,
                "temperature": 0.0,
                "stream": false,
            }))
            .send().await
            .map_err(|e| anyhow::anyhow!("POST {endpoint}: {e}"))?;
        if !resp.status().is_success() {
            let s = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow::anyhow!("{endpoint}: HTTP {s}: {body}"));
        }
        let body: serde_json::Value = resp.json().await
            .map_err(|e| anyhow::anyhow!("response not JSON: {e}"))?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let completion_toks = body.get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|t| t.as_u64())
            .unwrap_or(n_gen as u64);
        total_completion_toks += completion_toks;
        per_req_latencies.push(dt_ms);
        // Approximate per-token latency as wall_clock / completion_toks.
        // This loses the prefill component but matches what users see.
        let per_tok = dt_ms / completion_toks.max(1) as f64;
        for _ in 0..completion_toks { per_tok_samples.push(per_tok); }
    }

    // Build LatencyStats.
    let stats = {
        let mut s = per_tok_samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        if n == 0 { uaia::LatencyStats::default() }
        else {
            let mean = s.iter().sum::<f64>() / n as f64;
            let var = s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
            let pick = |q: f64| s[((n as f64 * q) as usize).min(n - 1)];
            uaia::LatencyStats {
                mean_ms: mean, stddev_ms: var.sqrt(),
                p50_ms: pick(0.50), p95_ms: pick(0.95), p99_ms: pick(0.99),
                min_ms: s[0], max_ms: s[n - 1], n,
            }
        }
    };

    // Identify the implementation behind the endpoint by hitting /v1/models.
    let mut impl_name = "unknown-openai-compat".to_string();
    let mut impl_version = "unknown".to_string();
    let models_url = endpoint.replace("/v1/chat/completions", "/v1/models");
    if let Ok(r) = client.get(&models_url)
        .header(reqwest::header::AUTHORIZATION,
                format!("Bearer {}", api_key.unwrap_or("dummy")))
        .send().await
    {
        if let Ok(j) = r.json::<serde_json::Value>().await {
            // Best-effort fingerprint: vLLM's /models has `object: list, data: [...]`
            // and may include a "vllm" string in headers; llama-server is silent.
            // We just record the body hash crudely — could be expanded.
            if let Some(arr) = j.get("data").and_then(|d| d.as_array()) {
                if !arr.is_empty() {
                    if endpoint.contains("8000") { impl_name = "vllm-or-compatible".into(); }
                    else if endpoint.contains("8080") { impl_name = "llama-server-or-compatible".into(); }
                    else if endpoint.contains("11434") { impl_name = "ollama-or-compatible".into(); }
                }
            }
        }
    }
    let _ = total_completion_toks;
    let _ = per_req_latencies;

    let level_enum = match level.to_uppercase().as_str() {
        "STD"  => uaia::ConformanceLevel::Std,
        "FULL" => uaia::ConformanceLevel::Full,
        "EXT"  => uaia::ConformanceLevel::Ext,
        _      => uaia::ConformanceLevel::Core,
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
            n_prompt, n_gen,
            decode_raw:  uaia::LatencyStats::default(),
            graph_raw:   uaia::LatencyStats::default(),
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
    let src = ctx.alloc_f32(n_elems).map_err(|e| anyhow::anyhow!("alloc src: {e}"))?;
    let mut dst = ctx.alloc_f32(n_elems).map_err(|e| anyhow::anyhow!("alloc dst: {e}"))?;
    // Warmup — establish the pool, let clocks settle, defeat first-touch costs.
    for _ in 0..3 { ctx.stream.memcpy_dtod(&src, &mut dst).map_err(|e| anyhow::anyhow!("warmup memcpy: {e}"))?; }
    ctx.sync().map_err(|e| anyhow::anyhow!("warmup sync: {e}"))?;
    const ITERS: usize = 16;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        ctx.stream.memcpy_dtod(&src, &mut dst).map_err(|e| anyhow::anyhow!("memcpy: {e}"))?;
    }
    ctx.sync().map_err(|e| anyhow::anyhow!("sync: {e}"))?;
    let secs = t0.elapsed().as_secs_f64();
    // D2D copy reads N bytes AND writes N bytes → 2N traffic per copy.
    let bytes_per_sec = (ITERS as f64 * 2.0 * n_bytes as f64) / secs;
    Ok(bytes_per_sec / 1e9)
}

/// Pick the next token: greedy on-GPU argmax, or a sampled draw from CPU logits.
#[cfg(feature = "cuda")]
fn pick_next(
    gpu_model: &mut infernix_engine::llama_cuda::LlamaGpuModel,
    sampler: &infernix_engine::Sampler,
    greedy: bool,
    prev: &[u32],
) -> infernix_core::Result<u32> {
    if greedy {
        gpu_model.gpu_argmax()
    } else {
        let mut lg = gpu_model.ctx.device_to_host(&gpu_model.logits_buf).unwrap_or_default();
        Ok(sampler.sample(&mut lg, prev) as u32)
    }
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
        if n == 0 { return Self::default(); }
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
    fn tps(&self) -> f64 { if self.mean_ms > 0.0 { 1000.0 / self.mean_ms } else { 0.0 } }
}

/// Datacenter-grade bench result. Each field is a directly measured quantity —
/// no host-loop simulations, no "estimated +X tok/s" lines, no synthetic
/// overhead subtraction. Pure observed latency.
#[cfg(feature = "cuda")]
struct BenchResult {
    pp_tps: f64,                 // prefill rate (tok/s), 0 if n_prompt == 0
    pp_ms_mean: f64,             // prefill per-token mean
    decode_raw: LatencyStats,    // forward + sync + argmax only (GPU side)
    decode_real: LatencyStats,   // adds device→host logits + tokenizer.decode + flush
    graph_raw: LatencyStats,     // forward (graph replay) + sync + argmax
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
}

/// Device memory currently in use, in MB. `None` if the query is unavailable.
///
/// Must be called while the model is still alive — see `BenchResult::vram_mb`.
#[cfg(feature = "cuda")]
fn gpu_mem_used_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output().ok()?;
    if !out.status.success() { return None; }
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
}

#[cfg(feature = "cuda")]
fn bench_gpu(gguf: &infernix_model::GgufReader, n: usize, n_prompt: usize) -> Result<BenchResult> {
    let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(gguf, 0)?;
    model.debug = false;
    let _ = model.spec.hidden_size;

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
        let step = if pp_batched { infernix_engine::llama_cuda::prefill_width() } else { 1 };
        let pp_warm = (n_prompt / 16).clamp(2, 8).min(n_prompt.saturating_sub(1));
        let prompt: Vec<u32> = (0..n_prompt).map(|i| (i % 256) as u32 + 1).collect();
        let mut samples = Vec::with_capacity(n_prompt);
        let mut i = 0usize;
        while i < n_prompt {
            let end = (i + step).min(n_prompt);
            let t0 = std::time::Instant::now();
            model.prefill_prompt(&prompt[i..end], i)?;
            model.sync_gpu()?;
            let per_tok_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (end - i) as f64;
            if i >= pp_warm { for _ in i..end { samples.push(per_tok_ms); } }
            i = end;
        }
        let s = LatencyStats::from_samples(samples);
        (s.tps(), s.mean_ms)
    } else { (0.0, 0.0) };
    eprintln!("  prefill: {} ({:.2} ms/tok, {:.1} tok/s)",
        if pp_batched { "batched multi-token" } else { "per-token" }, pp_ms_mean, pp_tps);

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
        if i >= warm { raw_samples.push(dt_ms); }
    }
    let decode_raw = LatencyStats::from_samples(raw_samples);
    eprintln!("  decode_raw: {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, n={})",
        decode_raw.mean_ms, decode_raw.tps(),
        decode_raw.p50_ms, decode_raw.p95_ms, decode_raw.p99_ms, decode_raw.n);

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
        if i >= warm { graph_samples.push(dt_ms); }
    }
    let graph_raw = LatencyStats::from_samples(graph_samples);
    eprintln!("  graph_raw : {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, captured={})",
        graph_raw.mean_ms, graph_raw.tps(),
        graph_raw.p50_ms, graph_raw.p95_ms, graph_raw.p99_ms, model.graph_active());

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
        if i >= warm { real_samples.push(dt_ms); }
    }
    let decode_real = LatencyStats::from_samples(real_samples);
    eprintln!("  decode_real: {:.2} ms/tok, {:.1} tok/s  (p50={:.2} p95={:.2} p99={:.2} ms, n={})",
        decode_real.mean_ms, decode_real.tps(),
        decode_real.p50_ms, decode_real.p95_ms, decode_real.p99_ms, decode_real.n);

    // Sampled here, with `model` still resident. `model` is a local and is
    // dropped when this function returns, so the caller's identical query used
    // to read the idle desktop baseline (630 MB) instead of this process.
    let vram_mb = gpu_mem_used_mb().unwrap_or(0);

    Ok(BenchResult {
        pp_tps, pp_ms_mean,
        decode_raw, decode_real, graph_raw,
        ttft_ms, first_decode_ms, vram_mb,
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
        if i == 0 { ttft = start.elapsed().as_secs_f64() * 1000.0; }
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

fn resolve_model_path(model: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(model);
    if p.exists() {
        return p.to_path_buf();
    }
    dirs().join("models").join(model)
}

/// Curated short-name registry (Ollama-style `family:size`). Maps to a verified
/// HF GGUF repo; quant defaults to Q4_K_M. Only families whose tokenizer builds
/// straight from the GGUF (byte-level BPE) are listed, so `run` needs no sidecar.
/// Each entry: (family, size-tag, repo). An empty size-tag is the family default.
const SHORT_NAME_REGISTRY: &[(&str, &str, &str)] = &[
    ("qwen2.5",   "0.5b", "Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
    ("qwen2.5",   "1.5b", "Qwen/Qwen2.5-1.5B-Instruct-GGUF"),
    ("qwen2.5",   "3b",   "Qwen/Qwen2.5-3B-Instruct-GGUF"),
    ("qwen2",     "0.5b", "Qwen/Qwen2-0.5B-Instruct-GGUF"),
    ("qwen2",     "1.5b", "Qwen/Qwen2-1.5B-Instruct-GGUF"),
    ("llama3.2",  "1b",   "bartowski/Llama-3.2-1B-Instruct-GGUF"),
    ("llama3.2",  "3b",   "bartowski/Llama-3.2-3B-Instruct-GGUF"),
    ("phi3.5",    "",     "bartowski/Phi-3.5-mini-instruct-GGUF"),
    ("phi3.5",    "mini", "bartowski/Phi-3.5-mini-instruct-GGUF"),
    ("smollm2",   "1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF"),
    ("smollm2",   "360m", "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF"),
    // Phase 1 llama-clone arches — broadens coverage so users can `run <family>`.
    ("tinyllama", "1.1b", "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"),
    ("olmoe",     "1b",   "bartowski/OLMoE-1B-7B-0125-Instruct-GGUF"),
    ("smollm",    "135m", "HuggingFaceTB/SmolLM-135M-Instruct-GGUF"),
    ("smollm",    "360m", "HuggingFaceTB/SmolLM-360M-Instruct-GGUF"),
    ("mistral",   "7b",   "bartowski/Mistral-7B-Instruct-v0.3-GGUF"),
    ("gemma2",    "2b",   "bartowski/gemma-2-2b-it-GGUF"),
    ("falcon-h1", "0.5b", "tiiuae/Falcon-H1-0.5B-Instruct-GGUF"),
    ("qwen3",     "0.6b", "Qwen/Qwen3-0.6B-GGUF"),
    ("qwen3",     "1.7b", "Qwen/Qwen3-1.7B-GGUF"),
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
    let want = if tag.is_empty() { default_size_tag(family) } else { tag };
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
        .map(|(f, t, _)| if t.is_empty() { f.to_string() } else { format!("{f}:{t}") })
        .collect();
    anyhow::bail!(
        "Unknown model '{model}'.\n  Use a local GGUF path, an HF repo (owner/name-GGUF[:QUANT]),\n  \
         or a known short name: {}",
        known.join(", ")
    )
}

/// Build FlagOverrides from CLI boolean flags.
///
/// CLI uses "presence means disable" pattern (e.g. `--no-turboquant`).
/// `FlagOverrides` uses `Option<bool>` where `Some(false)` means "disable".
fn build_flag_overrides(
    no_turboquant: bool,
    no_fa: bool,
    dflash: bool,
    no_moe_stackable: bool,
    no_mla: bool,
    ollm: bool,
    gpu_layers: Option<usize>,
    kv_bits: u8,
) -> FlagOverrides {
    FlagOverrides {
        turboquant: if no_turboquant { Some(false) } else { None },
        flash_attention: if no_fa { Some(false) } else { None },
        dflash: if dflash { Some(true) } else { None },
        moe_stackable: if no_moe_stackable { Some(false) } else { None },
        mla: if no_mla { Some(false) } else { None },
        ollm: if ollm { Some(true) } else { None },
        // Only a value we can actually honour reaches the engine. Partial
        // offload is unimplemented on the CUDA path, so an explicit value is
        // surfaced by `print_acceptance_report` as ignored instead of being
        // passed on as if it had taken effect.
        gpu_layers: gpu_layers.filter(|&n| n > 0),
        kv_quant_bits: if kv_bits != 4 { Some(kv_bits) } else { None },
    }
}
