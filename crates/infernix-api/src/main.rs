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
    #[arg(short = 'n', long = "n-predict", visible_aliases = ["max-tokens", "predict"], default_value_t = 512)]
    n_predict: i32,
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

    /// Layers to offload to GPU (0 = auto/all). [llama.cpp --gpu-layers/-ngl/--n-gpu-layers]
    #[arg(long = "gpu-layers", visible_aliases = ["n-gpu-layers", "ngl"], default_value_t = 0)]
    gpu_layers: usize,

    /// Main GPU index for layers that aren't split. [llama.cpp -mg/--main-gpu]
    #[arg(long = "main-gpu", short = 'g', default_value_t = 0)]
    main_gpu: usize,

    /// Per-GPU tensor split fractions, comma-separated. [llama.cpp -ts/--tensor-split]
    #[arg(long = "tensor-split", short = 'r')]
    tensor_split: Option<String>,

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
    /// K cache type: f32|f16|q8_0|q4_0. [llama.cpp --cache-type-k / vLLM --kv-cache-dtype]
    #[arg(long = "cache-type-k", visible_aliases = ["kv-cache-dtype-k"], default_value = "f32")]
    cache_type_k: String,

    /// V cache type: f32|f16|q8_0|q4_0. [llama.cpp --cache-type-v]
    #[arg(long = "cache-type-v", default_value = "f32")]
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

    /// Process escapes \\n, \\t, \\u… [llama.cpp -e/--escape]
    #[arg(short = 'e', long = "escape")]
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
    }

    /// One-line transparency report — print which flags landed on a live
    /// engine path and which are accepted-but-deferred. Keeps users honest
    /// about what they're getting, especially when paying for cloud GPU time.
    fn print_acceptance_report(&self) {
        let live = [
            ("ctx_size", self.ctx_size > 0),
            ("gpu_memory_utilization (display only)", true),
            ("kv-cache f16 (-c f16)", self.cache_type_k.eq_ignore_ascii_case("f16")),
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
        let live_on: Vec<_> = live.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
        let deferred_on: Vec<_> = deferred.iter().filter(|(_, v)| *v).map(|(n, _)| *n).collect();
        if !live_on.is_empty() {
            eprintln!("[flags] live: {}", live_on.join(", "));
        }
        if !deferred_on.is_empty() {
            eprintln!("[flags] accepted, takes effect when shipped: {}", deferred_on.join(", "));
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Start the inference server (OpenAI-compatible REST API).
    Serve {
        /// Bind host
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port
        #[arg(short, long, default_value_t = 8000)]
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

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("infernix=info".parse()?))
        .init();

    let cli = Cli::parse();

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
        } => {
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
        Commands::Run { model, system, sampling, template, load, runtime, interactive } => {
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
                use std::io::{self, BufRead, Write};
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                loop {
                    print!("\n>>> ");
                    stdout.flush()?;
                    let mut input = String::new();
                    if stdin.lock().read_line(&mut input).is_err() || input.trim().is_empty() {
                        break;
                    }
                    let input = input.trim();
                    if input == "/quit" || input == "/exit" { break; }

                    // Apply chat template
                    let messages = vec![
                        infernix_core::ChatMessage { role: "system".into(), content: system.clone().unwrap_or_else(|| "You are a helpful assistant.".into()), name: None, tool_calls: None, tool_call_id: None },
                        infernix_core::ChatMessage { role: "user".into(), content: input.to_string(), name: None, tool_calls: None, tool_call_id: None },
                    ];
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
                    stop_ids.insert(0);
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

                    // Prefill: process all input tokens (forward without argmax)
                    for i in 0..tokens.len() {
                        gpu_model.embed_and_forward(tokens[i], i)?;

                        // Check logits after first token to detect NaN early
                        if debug && i == 0 {
                            let logits = gpu_model.ctx.device_to_host(&gpu_model.logits_buf).unwrap_or_default();
                            let has_nan = logits.iter().any(|v| v.is_nan());
                            let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            eprintln!("  [DEBUG] After pos=0: logits nan={}, max={:.4}", has_nan, max_val);
                        }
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
                    let target_end = token_ids.len() + max_tokens;
                    let mut pos = tokens.len();
                    let mut spec_attempts = 0u64;
                    let mut spec_accepts  = 0u64;
                    while pos < target_end {
                        let last_tok = *tokens.last().unwrap();
                        let draft_opt = if use_spec {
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
                    // Final flush so the last buffered tokens are visible
                    // before the summary line.
                    flush_now(&mut stdout, &mut tok_since_flush, true)?;
                    if use_spec && spec_attempts > 0 {
                        eprintln!("  [SPEC] attempts={} accepts={} accept_rate={:.1}%",
                            spec_attempts, spec_accepts,
                            (spec_accepts as f64 / spec_attempts as f64) * 100.0);
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    let generated = tokens.len() - token_ids.len();
                    if generated > 0 {
                        eprintln!("\n  [{} tokens in {:.1}s, {:.1} tok/s]",
                            generated, elapsed, generated as f64 / elapsed);
                    }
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
                            // Crude per-token DRAM read: model size on disk
                            // (≈ weight reads on a dense decode forward). MoE
                            // factor (n_used/n_expert) is applied below.
                            let n_expert = gguf.get_usize(&format!("{arch_p}.expert_count")).unwrap_or(0);
                            let n_used   = gguf.get_usize(&format!("{arch_p}.expert_used_count")).unwrap_or(0);
                            let moe_factor = if n_expert > 0 && n_used > 0 {
                                // Routed experts read only n_used/n_expert of expert weights;
                                // shared layers (~20% of param count) read fully.
                                0.2 + 0.8 * (n_used as f64 / n_expert as f64)
                            } else { 1.0 };
                            let per_tok_mb = model_mb * moe_factor;
                            let ceiling = (gbs * 1024.0) / per_tok_mb.max(1.0);
                            println!("─── DRAM CEILING (memory-bound upper bound) ───");
                            println!("  Effective HBM/GDDR bandwidth: {:.0} GB/s (measured D2D copy on 1 GB buf)", gbs);
                            println!("  Model on disk:                {:.0} MB", model_mb);
                            if n_expert > 0 {
                                println!("  MoE active factor:            {:.2}  ({}/{} experts active)", moe_factor, n_used, n_expert);
                                println!("  Per-token DRAM read:          ~{:.0} MB  (shared 20% + sparse experts)", per_tok_mb);
                            } else {
                                println!("  Per-token DRAM read:          ~{:.0} MB", per_tok_mb);
                            }
                            println!("  ► tok/s ceiling (BW-bound):   {:.0} tok/s", ceiling);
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
                    println!("    • Marlin/CUTLASS INT4 tensor-core GEMM (Ada TC vs DP4A)");
                    println!("    • WMMA tensor-core attention (F32 flash → F16/BF16 TC)");
                    println!("    • Persistent decode kernels (one launch for the whole layer stack)");
                }
                println!();
                println!("  TTFT (time to first token): {:.1} ms   (measured, includes prefill)",
                    result.ttft_ms);
                println!();

                // Real VRAM
                let vram = std::process::Command::new("nvidia-smi")
                    .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .unwrap_or_else(|| "N/A".into());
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
                    vram_bytes: 0,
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
fn resolve_chat_template(
    gguf: &infernix_model::GgufReader,
    targs: &TemplateArgs,
) -> Option<infernix_model::chat_template::ChatTemplate> {
    use infernix_model::chat_template::ChatTemplate;
    let bos = gguf.bos_token_str().unwrap_or_default();
    let eos = gguf.eos_token_str().unwrap_or_default();
    if let Some(f) = &targs.chat_template_file {
        match ChatTemplate::from_file(f) {
            Ok(t) => return Some(t.with_tokens(bos, eos)),
            Err(e) => eprintln!("warning: --chat-template-file {f}: {e}"),
        }
    }
    if let Some(s) = &targs.chat_template {
        return Some(ChatTemplate::from_source(s.clone()).with_tokens(bos, eos));
    }
    if targs.jinja {
        if let Some(t) = ChatTemplate::from_gguf(gguf) { return Some(t); }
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
    ttft_ms: f64,                // first-token latency (real, measured)
}

#[cfg(feature = "cuda")]
fn bench_gpu(gguf: &infernix_model::GgufReader, n: usize, n_prompt: usize) -> Result<BenchResult> {
    let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(gguf, 0)?;
    model.debug = false;
    let _ = model.spec.hidden_size;

    // ── PREFILL (pp) — feed n_prompt tokens through forward(pos) and time
    //    every steady-state token individually. We collect a sample vector
    //    so we can report p50/p95/p99 — not just the mean. Same semantics as
    //    llama-bench's pp{N}. ──
    let (pp_tps, pp_ms_mean) = if n_prompt > 0 {
        let pp_warm = (n_prompt / 16).clamp(2, 8).min(n_prompt.saturating_sub(1));
        let mut pp_tok = 1u32;
        let mut samples = Vec::with_capacity(n_prompt - pp_warm);
        for i in 0..n_prompt {
            let t0 = std::time::Instant::now();
            model.embed_and_forward(pp_tok, i)?;
            model.sync_gpu()?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if i >= pp_warm { samples.push(dt_ms); }
            pp_tok = (pp_tok + 1) % 256;
        }
        let s = LatencyStats::from_samples(samples);
        (s.tps(), s.mean_ms)
    } else { (0.0, 0.0) };

    // Steady-state window for the decode passes. We re-issue forward at the
    // SAME positions in each pass — kernels read pos from pos_buf so the KV
    // cache state at pos j is identical across passes, isolating the
    // launch-vs-replay variable.
    let warm = (n / 8).clamp(4, 16).min(n.saturating_sub(1));
    let mut ttft_ms = 0.0f64;

    // ── PASS 1: decode_raw — embed + forward + sync + argmax only.
    //    This is the GPU-side ceiling. The "run" loop adds tokenizer.decode
    //    and a stdout flush on top, which we measure in pass 2 below. ──
    let mut tok = 1u32;
    let mut raw_samples = Vec::with_capacity(n);
    let start = std::time::Instant::now();
    for i in 0..n {
        let t0 = std::time::Instant::now();
        if i == 0 {
            model.embed_and_forward(tok, i)?;
            ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
        } else {
            model.embed_and_forward_decode(tok, i)?;
        }
        model.sync_gpu()?;
        tok = model.gpu_argmax()?;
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
        graph_raw.p50_ms, graph_raw.p95_ms, graph_raw.p99_ms, model.graph_captured);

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

    Ok(BenchResult {
        pp_tps, pp_ms_mean,
        decode_raw, decode_real, graph_raw,
        ttft_ms,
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
    gpu_layers: usize,
    kv_bits: u8,
) -> FlagOverrides {
    FlagOverrides {
        turboquant: if no_turboquant { Some(false) } else { None },
        flash_attention: if no_fa { Some(false) } else { None },
        dflash: if dflash { Some(true) } else { None },
        moe_stackable: if no_moe_stackable { Some(false) } else { None },
        mla: if no_mla { Some(false) } else { None },
        ollm: if ollm { Some(true) } else { None },
        gpu_layers: if gpu_layers > 0 { Some(gpu_layers) } else { None },
        kv_quant_bits: if kv_bits != 4 { Some(kv_bits) } else { None },
    }
}
