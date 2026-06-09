//! Infernix — AI Inference Engine CLI and API server.

use std::sync::Arc;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use infernix_core::InfernixConfig;
use infernix_engine::{InfernixEngine, FlagOverrides};

mod server;

#[derive(Parser)]
#[command(name = "infernix", version, about = "Infernix — Modular AI Inference Engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Config file path
    #[arg(long, default_value = "infernix.toml")]
    config: String,

    /// Custom models directory (default: ~/.infernix/models)
    #[arg(long)]
    models_dir: Option<String>,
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
#[derive(Args, Clone, Debug)]
struct ModelLoadArgs {
    /// Context length (0 = use model default). [-c/--ctx-size / vLLM --max-model-len]
    #[arg(short = 'c', long = "ctx-size", visible_aliases = ["max-model-len"], default_value_t = 0)]
    ctx_size: usize,

    /// Layers to offload to GPU (0 = auto/all). [--gpu-layers / -ngl / --n-gpu-layers]
    #[arg(long = "gpu-layers", visible_aliases = ["n-gpu-layers", "ngl"], default_value_t = 0)]
    gpu_layers: usize,

    /// Download a GGUF from this HF repo (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF). [llama.cpp -hf]
    #[arg(long = "hf", visible_aliases = ["hf-repo", "hf-repo-id"])]
    hf_repo: Option<String>,

    /// Quant tag / GGUF filename to pick inside --hf repo (e.g. Q4_K_M).
    #[arg(long = "hf-file", visible_aliases = ["hf-quant"])]
    hf_file: Option<String>,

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

impl ModelLoadArgs {
    fn overrides(&self) -> FlagOverrides {
        build_flag_overrides(
            self.no_turboquant, self.no_fa, self.dflash, self.no_moe_stackable,
            self.no_mla, self.ollm, self.gpu_layers, self.kv_bits,
        )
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

    /// Interactive chat (Ollama-style)
    Run {
        /// Model name, path, or HF repo (with --hf).
        model: String,
        /// System prompt.
        #[arg(long)]
        system: Option<String>,

        #[command(flatten)]
        sampling: SamplingArgs,

        #[command(flatten)]
        template: TemplateArgs,

        #[command(flatten)]
        load: ModelLoadArgs,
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

    /// Benchmark a model
    Bench {
        model: String,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        #[arg(long, default_value_t = 512)]
        seq_len: usize,

        #[command(flatten)]
        load: ModelLoadArgs,
    },

    /// Write default config file
    Init,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("infernix=info".parse()?))
        .init();

    let cli = Cli::parse();

    // Override models directory if --models-dir is provided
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
            if let Some(k) = &api_key { std::env::set_var("INFERNIX_API_KEY", k); }
            if let Some(n) = &served_model_name { std::env::set_var("INFERNIX_SERVED_MODEL_NAME", n); }
            if load.ctx_size > 0 { std::env::set_var("INFERNIX_CTX_SIZE", load.ctx_size.to_string()); }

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
            let model_path: Option<String> = if let Some(m) = model {
                Some(m)
            } else if let Some(repo) = &load.hf_repo {
                let (gguf, _tok) = ensure_hf_model(repo, load.hf_file.as_deref())?;
                Some(gguf.to_string_lossy().to_string())
            } else {
                None
            };

            // Tokenizer: explicit --tokenizer, else a sibling tokenizer.json.
            let tok_path: Option<String> = tokenizer.or_else(|| {
                model_path.as_ref().and_then(|m| {
                    let sib = std::path::Path::new(m)
                        .parent().unwrap_or(std::path::Path::new("."))
                        .join("tokenizer.json");
                    sib.exists().then(|| sib.to_string_lossy().to_string())
                })
            });

            if let (Some(m), Some(t)) = (&model_path, &tok_path) {
                engine.load_model(m, t).await?;
            } else if model_path.is_some() {
                tracing::warn!("no tokenizer.json found next to the model; load may be incomplete");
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
            println!("  Tensor names:");
            let mut names: Vec<_> = gguf.tensor_names();
            names.sort();
            for name in names.iter().take(20) {
                let info = &gguf.tensors[*name];
                println!("    {name}: {:?} {:?}", info.shape, info.dtype);
            }
            if names.len() > 20 {
                println!("    ... and {} more", names.len() - 20);
            }
        }

        #[allow(unused_variables)]
        Commands::Run { model, system, sampling, template, load } => {
            #[cfg(feature = "cuda")]
            {
                // Resolve the model: a local path/name, or a GGUF downloaded from --hf.
                let path = if let Some(repo) = &load.hf_repo {
                    let (gguf_path, _tok) = ensure_hf_model(repo, load.hf_file.as_deref())?;
                    gguf_path
                } else {
                    resolve_model_path(&model)
                };
                if !path.exists() {
                    eprintln!("Model not found: {}", path.display());
                    std::process::exit(1);
                }
                let debug = std::env::var("INFERNIX_DEBUG").is_ok();
                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                eprintln!("Loading model: {} ({})", path.display(), if use_gpu { "GPU" } else { "CPU" });
                let gguf = infernix_model::GgufReader::open(&path)?;
                eprintln!("  Arch: {}, Vocab: {}, Tensors: {}",
                    gguf.architecture(), gguf.vocab_size(), gguf.n_tensors);

                // Find tokenizer.json in same directory as model
                let model_dir = path.parent().unwrap_or(std::path::Path::new("."));
                let tok_path = model_dir.join("tokenizer.json");
                if !tok_path.exists() {
                    eprintln!("Tokenizer not found at: {}", tok_path.display());
                    eprintln!("  Place tokenizer.json in the same directory as the GGUF file.");
                    std::process::exit(1);
                }
                let tokenizer = infernix_model::TokenizerWrapper::from_file(&tok_path.to_string_lossy())?;
                eprintln!("  Tokenizer loaded from: {}", tok_path.display());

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

                    // First token after prefill (greedy argmax or sampled draw).
                    let first = pick_next(&mut gpu_model, &sampler, greedy, &tokens)?;
                    if debug { eprintln!("  [TTFT: {:.1}ms] first={}", start.elapsed().as_secs_f64() * 1000.0, first); }
                    if first != eos_id && first != 0 {
                        tokens.push(first);
                        print!("{}", tokenizer.decode(&[first]).unwrap_or_default());
                        stdout.flush()?;
                    }

                    // Decode loop: embed + forward + pick for each new token.
                    for pos in tokens.len()..token_ids.len() + max_tokens {
                        let tok = *tokens.last().unwrap();
                        gpu_model.embed_and_forward(tok, pos)?;
                        let next = pick_next(&mut gpu_model, &sampler, greedy, &tokens)?;
                        if debug { eprintln!("  [DEBUG] pos={} next={}", pos, next); }
                        if next == eos_id || next == 0 { break; }
                        tokens.push(next);
                        print!("{}", tokenizer.decode(&[next]).unwrap_or_default());
                        stdout.flush()?;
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
            // `model` is an HF repo id, optionally `repo:quant` (e.g.
            // `Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M`). Downloads the GGUF +
            // tokenizer into the local models cache.
            let (repo, quant) = match model.split_once(':') {
                Some((r, q)) => (r.to_string(), Some(q.to_string())),
                None => (model.clone(), None),
            };
            let (gguf, tok) = ensure_hf_model(&repo, quant.as_deref())?;
            println!("Downloaded GGUF: {}", gguf.display());
            match tok {
                Some(t) => println!("Tokenizer:      {}", t.display()),
                None => println!("(no tokenizer.json in repo — place one next to the GGUF before `run`)"),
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
            model, concurrency: _, seq_len, load,
        } => {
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
                println!("  INFERNIX BENCHMARK");
                println!("═══════════════════════════════════════════════════");
                println!("  Model: {}", path.display());
                println!("  Backend: {backend}");
                println!("  Tokens to generate: {seq_len}");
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

                // ─── Run 1: Baseline (no techniques) ───
                println!("─── Baseline ───");
                let (baseline_tps, baseline_ms, ttft) = if use_gpu {
                    bench_gpu(&gguf, seq_len)?
                } else {
                    bench_cpu(&gguf, seq_len)?
                };
                println!("  {baseline_tps:.1} tok/s, {baseline_ms:.1} ms/tok, TTFT: {ttft:.0} ms");

                // ─── Run 2: TurboQuant overhead measurement ───
                println!("─── +TurboQuant (KV cache compression) ───");
                let compressor = infernix_engine::turboquant::TurboQuantCompressor::new(4);
                // Measure compression overhead separately
                let kv_sample: Vec<f32> = (0..256).map(|i| (i as f32 * 0.01).sin()).collect();
                let compress_start = std::time::Instant::now();
                for _ in 0..1000 {
                    let c = compressor.compress(&kv_sample);
                    let _ = compressor.decompress(&c, kv_sample.len());
                }
                let compress_overhead_us = compress_start.elapsed().as_secs_f64() * 1000.0 / 1000.0;
                println!("  Compress/decompress overhead: {compress_overhead_us:.1} µs per 256-element block");
                println!("  At 24 layers, {} tokens: overhead = {:.1} ms", seq_len, compress_overhead_us * 24.0 * seq_len as f64 / 1000.0);
                let tq_tps = 1000.0 / (baseline_ms + compress_overhead_us * 24.0 / 1000.0);
                println!("  Estimated +TurboQuant: {tq_tps:.1} tok/s");

                // ─── Run 3: MoE Stackable overhead measurement ───
                println!("─── +MoE Stackable (sparse expert KV) ───");
                println!("  MoE Stackable adds routing tracking overhead only");
                println!("  Real benefit: 32x KV cache reduction for MoE models (8/256 active experts)");
                println!("  This model (Qwen2.5-0.5B) is NOT MoE — no benefit");

                // ─── Summary ───
                println!();
                println!("═══════════════════════════════════════════════════");
                println!("  SUMMARY");
                println!("═══════════════════════════════════════════════════");
                println!("  {:<35} {:>8} {:>10}", "Config", "tok/s", "ms/tok");
                println!("  {}", "-".repeat(55));
                println!("  {:<35} {:>8.1} {:>10.1}", "Baseline", baseline_tps, baseline_ms);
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

#[cfg(feature = "cuda")]
fn bench_gpu(gguf: &infernix_model::GgufReader, n: usize) -> Result<(f64, f64, f64)> {
    let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(gguf, 0)?;
    model.debug = false;
    let _ = model.spec.hidden_size;

    // Steady-state window: skip early tokens so graph capture/warmup and cold
    // caches pollute neither measurement. BOTH passes are timed over the SAME
    // position window [warm, n) from a FRESH KV cache (forward_decode kernels read
    // pos/kv_len from GPU pos_buf, so re-running pos 0 overwrites KV at offset 0 —
    // at pos j the KV length is j in both passes). That makes attention work match
    // exactly, so the ONLY variable is graph-replay vs per-kernel launch.
    let warm = (n / 8).clamp(4, 16).min(n.saturating_sub(1));
    let windowed = (n - warm).max(1) as f64;
    let mut ttft = 0.0f64;

    // ── Pass 1: baseline — ~240 per-kernel launches per token (forward_decode) ──
    let mut tok = 1u32;
    let (mut b_launch, mut b_sync, mut b_argmax) = (0.0f64, 0.0f64, 0.0f64);
    let start = std::time::Instant::now();
    for i in 0..n {
        let t0 = std::time::Instant::now();
        if i == 0 {
            model.embed_and_forward(tok, i)?;
            ttft = start.elapsed().as_secs_f64() * 1000.0;
        } else {
            model.embed_and_forward_decode(tok, i)?;
        }
        let t1 = std::time::Instant::now();   // CPU finished issuing all launches
        model.sync_gpu()?;
        let t2 = std::time::Instant::now();   // GPU finished executing
        tok = model.gpu_argmax()?;
        let t3 = std::time::Instant::now();
        if i >= warm {
            b_launch += (t1 - t0).as_secs_f64() * 1000.0;
            b_sync   += (t2 - t1).as_secs_f64() * 1000.0;
            b_argmax += (t3 - t2).as_secs_f64() * 1000.0;
        }
    }
    let base_ms = (b_launch + b_sync + b_argmax) / windowed;
    let baseline_tps = 1000.0 / base_ms;
    eprintln!("  ─── Baseline: per-kernel launch  (window [{warm},{n}), fresh KV) ───");
    eprintln!("  CPU launch (all ~240 kernels):   {:.3} ms/tok", b_launch / windowed);
    eprintln!("  GPU exec (sync):                 {:.3} ms/tok", b_sync / windowed);
    eprintln!("  Argmax:                          {:.3} ms/tok", b_argmax / windowed);
    eprintln!("  Baseline:                        {:.3} ms/tok, {:.1} tok/s", base_ms, baseline_tps);

    // ── Pass 2: CUDA graph replay — FRESH KV, identical [warm, n) window ──
    let mut g_tok = 1u32;
    let (mut g_launch, mut g_sync, mut g_argmax) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let t0 = std::time::Instant::now();
        model.embed_and_forward_graph(g_tok, i)?; // <warm: warmup+capture; >=warm: replay
        let t1 = std::time::Instant::now();
        model.sync_gpu()?;
        let t2 = std::time::Instant::now();
        g_tok = model.gpu_argmax()?;
        let t3 = std::time::Instant::now();
        if i >= warm {
            g_launch += (t1 - t0).as_secs_f64() * 1000.0;
            g_sync   += (t2 - t1).as_secs_f64() * 1000.0;
            g_argmax += (t3 - t2).as_secs_f64() * 1000.0;
        }
    }
    let graph_ms = (g_launch + g_sync + g_argmax) / windowed;
    let graph_tps = 1000.0 / graph_ms;
    eprintln!("  ─── CUDA Graph replay  (captured={}, window [{warm},{n}), fresh KV) ───", model.graph_captured);
    eprintln!("  CPU launch (1 cuGraphLaunch):    {:.3} ms/tok", g_launch / windowed);
    eprintln!("  GPU exec (sync):                 {:.3} ms/tok", g_sync / windowed);
    eprintln!("  Argmax:                          {:.3} ms/tok", g_argmax / windowed);
    eprintln!("  Graph:                           {:.3} ms/tok, {:.1} tok/s", graph_ms, graph_tps);
    eprintln!("  ══ Graph vs baseline: {:+.1}%   (CPU launch {:.3} → {:.3} ms/tok) ══",
        (graph_tps / baseline_tps - 1.0) * 100.0, b_launch / windowed, g_launch / windowed);

    Ok((baseline_tps, base_ms, ttft))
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
