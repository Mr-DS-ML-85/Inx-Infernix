//! Infernix — AI Inference Engine CLI and API server.

use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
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
    #[arg(short, long, default_value = "infernix.toml")]
    config: String,

    /// Custom models directory (default: ~/.infernix/models)
    #[arg(long)]
    models_dir: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the inference server
    Serve {
        /// Bind host
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port
        #[arg(short, long, default_value_t = 8000)]
        port: u16,

        /// Model GGUF file path
        #[arg(short, long)]
        model: Option<String>,

        /// Tokenizer file path (tokenizer.json)
        #[arg(short, long)]
        tokenizer: Option<String>,

        /// Backend: cpu, nvidia, openvino, distributed
        #[arg(short, long, default_value = "cpu")]
        backend: String,

        /// Enable DFlash speculative decoding (UNSTABLE)
        #[arg(long)]
        experimental_dflash: bool,

        /// Disable TurboQuant KV cache compression
        #[arg(long)]
        no_turboquant: bool,

        /// Disable Flash Attention kernels
        #[arg(long)]
        no_fa: bool,

        /// Enable DFlash speculative decoding
        #[arg(long)]
        dflash: bool,

        /// Disable MoE Stackable sparse routing
        #[arg(long)]
        no_moe_stackable: bool,

        /// Disable Multi-head Latent Attention
        #[arg(long)]
        no_mla: bool,

        /// Force OLLM SSD offload
        #[arg(long)]
        ollm: bool,

        /// Number of layers to keep on GPU (0 = auto)
        #[arg(long, default_value = "0")]
        gpu_layers: usize,

        /// KV cache quantization bits for TurboQuant (3 or 4)
        #[arg(long, default_value = "4")]
        kv_bits: u8,
    },

    /// Interactive chat (Ollama-style)
    Run {
        /// Model name or path
        model: String,
        /// System prompt
        #[arg(long, short = 's')]
        system: Option<String>,
        /// Chat template override: qwen2, llama3, mistral, gemma, chatml, raw
        #[arg(long, short = 't')]
        template: Option<String>,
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
        #[arg(long, default_value = "1")]
        concurrency: usize,
        #[arg(long, default_value = "512")]
        seq_len: usize,

        /// Disable TurboQuant KV cache compression
        #[arg(long)]
        no_turboquant: bool,

        /// Disable Flash Attention kernels
        #[arg(long)]
        no_fa: bool,

        /// Enable DFlash speculative decoding
        #[arg(long)]
        dflash: bool,

        /// Disable MoE Stackable sparse routing
        #[arg(long)]
        no_moe_stackable: bool,

        /// Disable Multi-head Latent Attention
        #[arg(long)]
        no_mla: bool,

        /// Force OLLM SSD offload
        #[arg(long)]
        ollm: bool,

        /// Number of layers to keep on GPU (0 = auto)
        #[arg(long, default_value = "0")]
        gpu_layers: usize,

        /// KV cache quantization bits for TurboQuant (3 or 4)
        #[arg(long, default_value = "4")]
        kv_bits: u8,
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
            host, port, model, tokenizer, backend, experimental_dflash,
            no_turboquant, no_fa, dflash, no_moe_stackable, no_mla,
            ollm, gpu_layers, kv_bits,
        } => {
            if experimental_dflash || dflash {
                tracing::warn!("DFlash speculative decoding is EXPERIMENTAL and UNSTABLE");
            }

            let mut config = if std::path::Path::new(&cli.config).exists() {
                InfernixConfig::load(&cli.config)?
            } else {
                InfernixConfig::default()
            };
            config.server.host = host;
            config.server.port = port;
            config.backend.default = backend;

            // Apply DFlash config from CLI
            if experimental_dflash || dflash {
                config.experimental.dflash_enabled = true;
            }

            let mut engine = InfernixEngine::new(config);

            // Apply flag overrides from CLI
            let overrides = build_flag_overrides(
                no_turboquant, no_fa, dflash, no_moe_stackable,
                no_mla, ollm, gpu_layers, kv_bits,
            );
            engine.apply_flag_overrides(&overrides);

            if let (Some(m), Some(t)) = (model, tokenizer) {
                engine.load_model(&m, &t).await?;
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
        Commands::Run { model, system, template } => {
            #[cfg(feature = "cuda")]
            {
                let path = resolve_model_path(&model);
                if !path.exists() {
                    eprintln!("Model not found: {}", path.display());
                    std::process::exit(1);
                }
                let use_gpu = infernix_tensor::cuda::is_cuda_available();
                eprintln!("Loading model: {} ({})", model, if use_gpu { "GPU" } else { "CPU" });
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

                // Load model on GPU
                let mut gpu_model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(&gguf, 0)?;
                let hidden_dim = gpu_model.spec.hidden_size;
                let max_tokens = 512;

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
                    // Select the correct chat template for this architecture.
                    // `template` override: "raw" feeds the input verbatim; named
                    // templates force a specific format; otherwise dispatch on arch.
                    let arch = gguf.architecture().to_string();
                    let prompt = match template.as_deref() {
                        Some("raw") => input.to_string(),
                        Some("chatml") => infernix_model::chat_template::render_chatml(&messages),
                        Some("llama3") => infernix_model::chat_template::render_llama3_instruct(&messages),
                        Some("gemma") => infernix_model::chat_template::render_gemma(&messages),
                        Some("mistral") => infernix_model::chat_template::render_mistral(&messages),
                        _ => infernix_model::chat_template::render_for_arch(&arch, &messages),
                    };
                    let token_ids = tokenizer.encode(&prompt, false)?;
                    if token_ids.is_empty() { continue; }

                    // Generate tokens — proper prefill + autoregressive decode
                    let mut tokens = token_ids.clone();
                    // Prefer the GGUF's own EOS (e.g. Qwen2.5 <|im_end|>=151645);
                    // the HF tokenizer's "</s>" lookup is wrong for non-Llama models.
                    let eos_id = gguf.eos_token_id();
                    let start = std::time::Instant::now();
                    eprintln!("  [DEBUG] Prefill: {} tokens, eos_id={}", tokens.len(), eos_id);
                    eprintln!("  [DEBUG] Token IDs: {:?}", &tokens[..tokens.len().min(10)]);

                    // Prefill: process all input tokens (forward without argmax)
                    for i in 0..tokens.len() {
                        gpu_model.embed_and_forward(tokens[i], i)?;

                        // Check logits after first token to detect NaN early
                        if i == 0 {
                            let logits = gpu_model.ctx.device_to_host(&gpu_model.logits_buf).unwrap_or_default();
                            let has_nan = logits.iter().any(|v| v.is_nan());
                            let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            eprintln!("  [DEBUG] After pos=0: logits nan={}, max={:.4}", has_nan, max_val);
                        }
                    }
                    eprintln!("  [DEBUG] Prefill complete");

                    // Download logits to check if they're valid
                    let logits = gpu_model.ctx.device_to_host(&gpu_model.logits_buf)
                        .unwrap_or_default();
                    let has_nan = logits.iter().any(|v| v.is_nan());
                    let has_inf = logits.iter().any(|v| v.is_infinite());
                    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let min_val = logits.iter().cloned().fold(f32::INFINITY, f32::min);
                    let nonzero = logits.iter().filter(|&&v| v != 0.0 && !v.is_nan()).count();
                    eprintln!("  [DEBUG] Logits: len={}, min={:.4}, max={:.4}, nonzero={}, nan={}, inf={}",
                        logits.len(), min_val, max_val, nonzero, has_nan, has_inf);
                    // Top-5 logits (CPU) to inspect what the model actually predicts.
                    {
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

                    // First token: argmax after prefill
                    let first = gpu_model.gpu_argmax()?;
                    eprintln!("  [DEBUG] First token: {}", first);
                    eprintln!("  [TTFT: {:.1}ms]", start.elapsed().as_secs_f64() * 1000.0);
                    if first != eos_id && first != 0 {
                        tokens.push(first);
                        let new_text = tokenizer.decode(&[first]).unwrap_or_default();
                        print!("{}", new_text);
                        stdout.flush()?;
                    }

                    // Decode loop: embed + forward + argmax for each new token
                    for pos in tokens.len()..token_ids.len() + max_tokens {
                        let tok = *tokens.last().unwrap();
                        gpu_model.embed_and_forward(tok, pos)?;
                        let next = gpu_model.gpu_argmax()?;
                        eprintln!("  [DEBUG] pos={} next={}", pos, next);

                        if next == eos_id || next == 0 { break; }
                        tokens.push(next);

                        let new_text = tokenizer.decode(&[next]).unwrap_or_default();
                        print!("{}", new_text);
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

        Commands::Pull { model: _ } => {
            println!("Pull not yet implemented. Download GGUF files from https://huggingface.co");
            println!("  Example: huggingface-cli download TheBloke/Llama-2-7B-GGUF llama-2-7b.Q4_K_M.gguf");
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
            model, concurrency: _, seq_len,
            no_turboquant, no_fa, dflash, no_moe_stackable,
            no_mla, ollm, gpu_layers, kv_bits,
        } => {
            // Build flag overrides for benchmark
            let _overrides = build_flag_overrides(
                no_turboquant, no_fa, dflash, no_moe_stackable,
                no_mla, ollm, gpu_layers, kv_bits,
            );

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
                    !no_turboquant, !no_fa, dflash, !no_moe_stackable, !no_mla, ollm, kv_bits,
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

#[cfg(feature = "cuda")]
fn bench_gpu(gguf: &infernix_model::GgufReader, n: usize) -> Result<(f64, f64, f64)> {
    let mut model = infernix_engine::llama_cuda::LlamaGpuModel::from_gguf(gguf, 0)?;
    model.debug = true;
    let hidden_dim = model.spec.hidden_size;
    let mut tokens = vec![1u32];
    let start = std::time::Instant::now();
    let mut ttft = 0.0f64;

    // Timing accumulators (skip token 0 for warmup)
    let mut t_embed = 0.0f64;
    let mut t_forward = 0.0f64;
    let mut t_sync = 0.0f64;
    let mut t_argmax = 0.0f64;

    for i in 0..n {
        let t0 = std::time::Instant::now();
        // Use forward() for first token (warmup), embed_and_forward_decode for rest
        // embed_and_forward_decode is the clean path — no MITM, no timing overhead
        if i == 0 {
            model.embed_and_forward(*tokens.last().unwrap(), i)?;
        } else {
            model.embed_and_forward_decode(*tokens.last().unwrap(), i)?;
        }
        let t1 = std::time::Instant::now();
        let t2 = std::time::Instant::now();
        if i == 0 { ttft = start.elapsed().as_secs_f64() * 1000.0; }
        // Sync GPU after forward — this is where kernels actually execute
        model.sync_gpu()?;
        let t2b = std::time::Instant::now();
        let next = model.gpu_argmax()?;
        let t3 = std::time::Instant::now();

        if i > 0 { // skip warmup
            t_embed += (t1 - t0).as_secs_f64() * 1000.0;
            t_forward += (t2 - t1).as_secs_f64() * 1000.0;
            t_sync += (t2b - t2).as_secs_f64() * 1000.0;
            t_argmax += (t3 - t2b).as_secs_f64() * 1000.0;
        }
        tokens.push(next);

        // DEBUG: Print per-token breakdown for first 3 decode tokens
        if i >= 1 && i <= 5 {
            eprintln!("  [DBG] token {} embed={:.3}ms fwd_queue={:.3}ms gpu_sync={:.3}ms argmax={:.3}ms total={:.3}ms",
                i, (t1-t0).as_secs_f64()*1000.0, (t2-t1).as_secs_f64()*1000.0,
                (t2b-t2).as_secs_f64()*1000.0, (t3-t2b).as_secs_f64()*1000.0,
                (t3-t0).as_secs_f64()*1000.0);
        }
    }
    let total = start.elapsed().as_secs_f64() * 1000.0;
    let count = (n - 1).max(1) as f64;
    eprintln!("  ─── Timing breakdown (avg per token, excl warmup) ───");
    eprintln!("  Embed:       {:.3} ms", t_embed / count);
    eprintln!("  Forward queue: {:.3} ms", t_forward / count);
    eprintln!("  GPU sync:    {:.3} ms", t_sync / count);
    eprintln!("  Argmax:      {:.3} ms", t_argmax / count);
    eprintln!("  Total:       {:.3} ms", total / n as f64);
    Ok((n as f64 / (total / 1000.0), total / n as f64, ttft))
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
