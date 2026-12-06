<p align="center">
  <img src="docs/assets/banner.svg" alt="inx — a GGUF inference engine in Rust" width="100%">
</p>

<p align="center">
  <b>One binary. Every GGUF. GPU, CPU, ARM, phones and a LAN of them.</b><br>
  A drop-in for <code>llama.cpp</code> and <code>vLLM</code> — written in Rust, with its own CUDA kernels.
</p>

<p align="center">
  <a href="https://github.com/Mr-DS-ML-85/Inx-Infernix/releases"><img alt="version" src="https://img.shields.io/badge/version-0.2.6--beta.1-8a2f1d"></a>
  <a href="https://github.com/Mr-DS-ML-85/Inx-Infernix/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Mr-DS-ML-85/Inx-Infernix/ci.yml?branch=master&label=tests"></a>
  <img alt="GGUF" src="https://img.shields.io/badge/GGUF-all%2025%20types%20%2B%20Unsloth%20UD-4b5563">
  <img alt="platforms" src="https://img.shields.io/badge/runs%20on-GPU%20%C2%B7%20CPU%20%C2%B7%20ARM%20%C2%B7%20Android-4b5563">
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-4b5563">
</p>

<p align="center">
  <a href="https://mr-ds-ml-85.github.io/Inx-Infernix/">Measurements</a> ·
  <a href="#measurements-and-where-they-come-from">Benchmarks</a> ·
  <a href="docs/FASTER_INFERENCE.md">Go faster</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/FEATURE_GAP.md">Feature matrix</a> ·
  <a href="docs/flags.md">Flags</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

# inx

A GGUF inference engine written in Rust: one binary for an NVIDIA card, a
CPU-only server, a Raspberry Pi or an Android phone, with its own CUDA kernels
compiled at runtime — no C++, no Python, no cuBLAS. `cargo build` is the whole
toolchain.

```
cargo build --release --features cuda        # or: cargo build --release
./target/release/inx run -m model.gguf -p "The capital of France is" -n 64
```

**This is the stable branch.** The Qwen3.8-Flash-Next work — a 125B MoE on an
8 GB card — lives on
[`qwen3.8_flash_exp`](https://github.com/Mr-DS-ML-85/Inx-Infernix/tree/qwen3.8_flash_exp)
and is a beta: 12.7 tok/s decode at full routing, the chunked tensor-core prompt
path still refuses that model, and its flags differ from this README. Everything
below describes `master`.

## What it is, and what it is not

It reads every GGML weight format directly — all 25 types, Unsloth Dynamic
packs with 15 types mixed inside one tensor, split files, separate MTP heads,
vision projectors — and runs the same file on a GPU, a CPU, or a GPU with the
layers that do not fit left on the host. It speaks the llama.cpp flags (`-ngl`,
`-c`, `-ub`, `-ctk`, `-ot`, `--grammar`) and serves an OpenAI-compatible API
with tools, streaming and structured output.

It is **not** a training stack, it does not need a Python environment, and it
does not beat llama.cpp everywhere: dense GPU prompts on the 0.5B model and
dense CPU batches of 4–8 are still losses, listed with numbers below.

## Measurements, and where they come from

Every number in this file is one machine unless it says otherwise: **RTX 4060
8 GB (PCIe 4.0 ×8), Ryzen 7 7700, 29 GB DDR5, Linux**. Baseline is llama.cpp
`llama-server` / `llama-bench` CUDA build 1574 (`6afa9a31`), measured 2026-11-03/04
on the same box, same GGUF files, same flags (`-np`, `-c`, `-ngl 99`, `-fa on`);
throughput = generated tokens ÷ wall time, 128 tokens per request, greedy.

| Workload | Model | inx | llama.cpp | |
|---|---|---:|---:|---:|
| Serving, 64 users (GPU) | Qwen3.5-0.8B Q4_K_M | 2,453 tok/s | 1,108 | 2.21× |
| Serving, 32 users (GPU) | Qwen3.5-0.8B Q4_K_M | 2,330 tok/s | 1,071 | 2.18× |
| Serving, 64 users (GPU) | Qwen2.5-0.5B Q2_K | 5,866 tok/s | 3,608 | 1.63× |
| Serving, 8 users (GPU) | Qwen3.5-0.8B Q4_K_M | 1,137 tok/s | 847 | 1.34× |
| Single-stream decode (GPU) | Qwen3.5-0.8B Q4_K_M | 326 tok/s | 276 | 1.18× |
| Single-stream decode (GPU) | Qwen2.5-0.5B Q2_K | 473 tok/s | 399 | 1.18× |
| Prompt, ~800 tokens (GPU) | Qwen3.5-0.8B Q4_K_M | 11,341 tok/s | 9,679 | 1.17× |
| 35B MoE decode on 8 GB | Ornith-1.5-35B Q4_K_M | 56–59 tok/s | 54.2 (best `-ncmoe`) | 1.05× |
| 35B MoE prompt, 6.9k tokens | Ornith-1.5-35B Q4_K_M | 2.7 s | 3.9 s | 1.44× |
| Serving, 8 users (CPU only) | Qwen3.5-0.8B Q4_K_M | 257 tok/s | 201 | 1.28× |
| Returning 2.3k-token prompt (CPU) | Qwen2.5-0.5B Q2_K | 28 ms (`--cache-ram`) | re-prefill | — |
| **Dense CPU decode** | Qwen2.5-0.5B Q2_K | **120 tok/s** | **142** | **0.85×** |

The last row is a loss, and it stays in the table. So do these: dense GPU prompts
on the 0.5B model (~0.84–1.03×) and dense CPU batches of 4–8 (~0.6×). They are
the current work items, not footnotes.

<p align="center">
  <img src="docs/assets/chart-benchmarks.svg" alt="inx ÷ llama.cpp per workload: 2.21x, 2.18x, 1.17x, 1.34x, 1.05x, and 0.85x on dense CPU decode" width="100%">
</p>

## How it gets those numbers

- **Batched decode for every model type**, including Gated-DeltaNet hybrids
  (Qwen3.5) that llama.cpp serves one sequence at a time: one pass over the
  weights for up to 64 requests, on int8 tensor cores, with a CUDA graph per
  batch width. On a bandwidth-bound box that trades per-stream tokens for
  aggregate wall time — throughput where the GPU is compute-bound, not latency.
- **Hand-written kernels** that read every GGUF format directly: dp4a and
  int8-MMA GEMMs, FlashAttention-2-shaped prompt attention, a WY-form DeltaNet
  chunk scan.
- **MoE on a small card**: a VRAM hot-expert cache with next-layer prefetch,
  misses computed on the CPU from RAM at the same time (`--defer-misses`), MTP
  drafting split between GPU and CPU, prompts streamed through the pool in 4–8k
  chunks.
- **Less repeated work**: radix prefix caches in VRAM and host RAM, recurrent
  state checkpoints for hybrid models, speculative decoding (MTP plus five
  n-gram drafters).

Per-format numbers, the KV-cache study and the full tables:
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Make your inference faster

| Your situation | Use | Effect (measured) |
|---|---|---|
| Many users / an agent server | `serve --parallel 32` | up to 2.2× llama-server |
| Dense model bigger than VRAM | `--pof auto` + `--spec-type draft-mtp,ngram-simple` | Qwen3.8-27B on 8 GB: 3.9 → 12.2 tok/s (code edits) |
| MoE bigger than VRAM | `--gpu-expert --defer-misses --mtp-shared --prefill-chunk 4096` | Ornith-35B 56–59 tok/s on 8 GB |
| Output repeats the input (code, JSON) | `--spec-type ngram-simple` (or `ngram-map-k`) | several tokens per weight pass, lossless |
| Long context, little memory | `--kv-type int4` / `--kv-cache opusedge --opusedge-ghost 2` | 4× smaller KV; 90 % evicted at +8 % PPL |
| CPU only | `-ngl 0 --parallel 8`, a native-kernel quant | 1.28× llama-server at 8 users |
| Agents re-sending history | keep the prefix cache on (default) | first token 0.5–3.5 s instead of ~38 s |

Step-by-step guide per hardware: [docs/FASTER_INFERENCE.md](docs/FASTER_INFERENCE.md).

## Quick Start

Ornith-35B / Qwen3.5-MoE on an 8 GB card, as an agent backend (prefix cache on, tools,
262K context with a 1.6 GB int4 KV cache, experts shared between VRAM and RAM):

```bash
inx serve Ornith-1.5-35B-Q4_K_M.gguf -c 262000 --kv-type int4 --gpu-expert \
    --pin-experts-mb 20000 --defer-misses --expert-q4k --prefill-chunk 4096
```

Do not pass `--no-prefix-cache` to an agent server: every turn would re-prefill the
whole conversation. `usage.prompt_tokens_details.cached_tokens` reports the reuse.

```bash
# Build (GPU; drop --features cuda for a CPU-only build)
cargo build --release --features cuda -p infernix-api

# Pull + run any HF GGUF (Ollama-style short names)
./target/release/inx run qwen2.5:0.5b
./target/release/inx run falcon-h1:0.5b
./target/release/inx run olmoe:1b
./target/release/inx run llama3.2:1b
./target/release/inx run smollm2:360m
./target/release/inx run tinyllama:1.1b
./target/release/inx run mistral:7b
./target/release/inx run gemma2:2b

# Or by direct path (one-shot with -p; in the REPL, paste multi-line text or wrap it in """ ... """)
# The model is positional or -m/--model, for run and serve alike. Replies stream token by token.
./target/release/inx run /path/to/model.gguf --temp 0 -n 64

# OpenAI-compatible REST server (GPU picked automatically, same flags as run)
./target/release/inx serve qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
curl -fsS http://127.0.0.1:8080/v1/models | jq

# No GPU, a laptop or a phone: the same commands on the CPU backend
./target/release/inx run unsloth/Qwen3.5-0.8B-MTP-GGUF:Q4_K_M -ngl 0

# Pool machines: every other device runs `inx worker --dist-token SECRET`
./target/release/inx serve model.gguf --peers 192.168.1.20:50052 --dist-token SECRET

# Benchmark (llama-bench compatible) and perplexity
./target/release/inx bench falcon-h1-0.5b/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf -p 512 -n 128
./target/release/inx perplexity model.gguf -f text.txt -c 2048 --kv-type k8v4
```

```bash
# Images (Qwen3.5 / 3.6 / 3.8, Ornith): run, or serve with OpenAI image_url parts
inx run Qwen3.8-27B-UD-Q2_K_XL.gguf --mmproj mmproj-F16.gguf --image photo.jpg -p "Describe it"
inx serve Qwen3.8-27B-UD-Q2_K_XL.gguf --mmproj mmproj-F16.gguf
```

## What's new

Full list: [CHANGELOG.md](CHANGELOG.md).

- 🧪 **Qwen3.8-Flash-Next (beta branch)** — the 125B `qwen4exp` MoE on an 8 GB card:
  ~10 tok/s decode, 262k context, up from 6.5 tok/s and a 32768 clamp. Work continues on
  [`qwen3.8_flash_exp`](https://git.furylogic.com/Mr-DS-ML-85/Infernix/src/branch/qwen3.8_flash_exp).
- 🖼️ **Images** — `--mmproj` + `--image` for Qwen3.5 / 3.6 / 3.8-family vision (Unsloth, Qwen and
  Ornith `mmproj` GGUFs), text model on GPU or CPU, in `run` and in `serve` (OpenAI `image_url`). Ornith-35B on an 8 GB
  card reads a scanned newspaper: prompt 2.4 s, decode 39 tok/s.
- 🦥 **Unsloth GGUFs, all of them** — Dynamic (UD) quants that mix 15 weight types per tensor,
  split files, the separate `MTP/` head, `general.sampling.*` defaults, `-ot` expert placement,
  and IQ1–IQ4 run natively on the CPU (no 4× widening).
- 🧩 **Structured output** — GBNF, full JSON Schema (`$ref`, `anyOf`, patterns, formats) and
  regex, on GPU and CPU, including batched serving.
- ⚡ **Serving** — `serve --parallel` up to 64 streams (Qwen3.5-0.8B: 2,453 tok/s vs
  llama-server 1,108), CPU continuous batching, a host-RAM prompt cache (6.7 s → 28 ms on a
  returning 2.3k-token prompt), enforced `--api-key`.
- 🚀 **Speculation** — MTP and five n-gram drafters (`ngram-simple`, `-map-k`, `-map-k4v`,
  `-mod`, `-cache`) on GPU and CPU.
- 🧠 **Long context on small machines** — `--context-shift`, OpusEdge KV eviction with an int4
  ghost tier (90 % of the KV evicted at +8 % perplexity), quantized KV everywhere.

## Feature matrix: inx vs llama.cpp vs vLLM

✅ = available · 🟡 = partial · ❌ = not yet

| Feature | inx GPU | inx CPU | llama.cpp | vLLM |
|---|:---:|:---:|:---:|:---:|
| Every GGML weight type incl. IQ1–IQ4, MXFP4 | ✅ | ✅ | ✅ | 🟡 |
| Split GGUF, separate MTP GGUF, `-ot` | ✅ | ✅ | ✅ | ❌ |
| Images (`--mmproj`, Qwen-VL family; `run` + `serve`) | ✅ | ✅ | ✅ | ✅ |
| GBNF / JSON Schema / regex | ✅ | ✅ | ✅ | ✅ |
| Continuous batching (`--parallel`) | ✅ | ✅ | ✅ | ✅ |
| Prefix cache across requests | ✅ radix (VRAM) | ✅ host RAM | ✅ | ✅ |
| MTP / n-gram speculation | ✅ | ✅ | ✅ | ✅ |
| EAGLE-3 / DFlash drafters | ❌ | ❌ | ✅ | ✅ |
| Context shift | ❌ | ✅ | ✅ | ❌ |
| Quantized KV (int8 / k8v4 / int4 KIVI) | ✅ | ✅ | ✅ | 🟡 |
| KV eviction (OpusEdge + ghost tier) | ✅ | ✅ | ❌ | ❌ |
| MoE experts across RAM / VRAM / network | ✅ | ✅ | 🟡 | ❌ |
| Distributed pipeline over LAN (any OS, phones) | ✅ | ✅ | 🟡 RPC | 🟡 |
| LoRA, embeddings endpoint, `/metrics` | ❌ | ❌ | ✅ | ✅ |
| Multi-GPU tensor parallel | ❌ | — | 🟡 | ✅ |
| Language / runtime deps | Rust only | Rust only | C++ | Python + C++ |

---

## Install

Prebuilt binaries for **v0.2.4** are on the
[releases page](https://git.furylogic.com/Mr-DS-ML-85/Infernix/releases) (with `SHA256SUMS`):

| Binary | Runs on | Backend |
|---|---|---|
| `inx-linux-x64-cuda` | Linux x86-64 + NVIDIA GPU (CUDA driver; no toolkit needed) | GPU, falls back to CPU |
| `inx-linux-x64-cpu` | any Linux x86-64 (fully static) | CPU (AVX2 / AVX-512 / VNNI picked at runtime) |
| `inx-linux-arm64` | Raspberry Pi 4/5, ARM servers, Jetson CPU (static) | CPU (NEON / sdot) |
| `inx-linux-armv7` | 32-bit ARM Linux (static) | CPU (scalar) |
| `inx-android-arm64` | Android 64-bit, Termux from F-Droid (static PIE) | CPU (NEON / sdot) |
| `inx-android-armv7` | Android 32-bit, Termux from F-Droid (static PIE) | CPU (scalar) |

```bash
chmod +x inx-linux-x64-cuda && ./inx-linux-x64-cuda run unsloth/Qwen3.5-0.8B-MTP-GGUF:Q4_K_M
```

Building from source for Linux, Windows, macOS, ARM and Android (and the Termux
troubleshooting table): [docs/BUILDING.md](docs/BUILDING.md). Old NVIDIA cards
(Kepler / Maxwell, e.g. GT 710 on CUDA 11.4): the NVRTC target comes from the device's
compute capability and pre-Pascal GPUs load a dp4a-free Q4_K kernel; setup notes in
[docs/GT710_Ubuntu26_CUDA11.4_Setup.md](docs/GT710_Ubuntu26_CUDA11.4_Setup.md).

| Platform | GPU (CUDA) | CPU backend | Distributed worker |
|---|:---:|:---:|:---:|
| Linux x86-64 | ✅ | ✅ | ✅ |
| Linux ARM64 / ARMv7 | — | ✅ | ✅ |
| Android (Termux, F-Droid) | — | ✅ | ✅ |
| macOS (Apple Silicon / Intel), build from source | — | ✅ | ✅ |
| Windows x86-64, build from source | ✅ | ✅ | ✅ |

## Documentation

| Topic | Doc |
|---|---|
| Making inference faster, per hardware | [docs/FASTER_INFERENCE.md](docs/FASTER_INFERENCE.md) |
| Benchmarks, per-format and KV-cache numbers | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| CPU backend, ARM, phones | [docs/CPU_BACKEND.md](docs/CPU_BACKEND.md) |
| OpenAI server for agents (tools, prefix cache, `--parallel`) | [docs/SERVING.md](docs/SERVING.md) |
| Distributed inference over a LAN | [docs/DISTRIBUTED.md](docs/DISTRIBUTED.md) |
| Quantization, Unsloth UD, KV cache | [docs/QUANTIZATION.md](docs/QUANTIZATION.md) |
| Architecture and supported models | [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) |
| llama.cpp / vLLM port status, CUDA kernels | [docs/PORTING.md](docs/PORTING.md) |
| Building (Linux, Windows, macOS, ARM, Android) | [docs/BUILDING.md](docs/BUILDING.md) |
| UAIA — the inference spec inx implements | [docs/UAIA.md](docs/UAIA.md) |
| Changelog | [CHANGELOG.md](CHANGELOG.md) |

## Roadmap

### Shipped in v0.2.4
- [x] Image input: `--mmproj` / `--image` and `serve` `image_url`, Qwen3-VL merger, M-RoPE image positions (GPU + CPU)
- [x] Unsloth GGUFs: split files, MTP sidecar, `general.sampling.*`, `-ot`, native IQ1–IQ4 on CPU
- [x] GBNF, full JSON Schema and regex constrained decoding (GPU + CPU)
- [x] CPU `serve --parallel`, host-RAM prompt cache (`--cache-ram`), `--context-shift` / `--keep`
- [x] CPU speculation (MTP, n-gram) and the four new n-gram drafters
- [x] OpusEdge ghost tier / EB-AR / CAL on the CPU; stream perplexity with a KV policy
- [x] `--api-key` enforced; flag audit harness; ~70 boolean flags fixed

### Next
- [ ] EAGLE-3 drafter (sidecar GGUF), DFlash / DFlash2, DSpark, EAGLE-4 (from the paper)
- [ ] TurboQuant KV cache
- [ ] GPU context shift and GPU host-RAM prompt cache
- [ ] Vision tower on the GPU (images encode on the CPU today, 12–15 s)
- [ ] LoRA adapters, embeddings endpoint, `/metrics`, logprobs


Earlier phases (mmvq port, batched forward, KV quantization, arch coverage, distributed) and
the design rules: [docs/ROADMAP_PHASES.md](docs/ROADMAP_PHASES.md).

## License

MIT — see [LICENSE](LICENSE).

## Built On

Algorithms are ported, not code copied. References:
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — kernel patterns, mmvq template, GGUF, tokenizer tables, RPC
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) — the chunked (WY) delta-rule algorithm
- [exo](https://github.com/exo-explore/exo) — LAN discovery and memory-weighted ring partitioning
- Strata — verify-window graph with a doorbell, streamed MoE prefill ring
- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention, continuous batching
- [cudarc](https://github.com/coreylowman/cudarc) — pure-Rust CUDA driver bindings
- [tokenizers](https://github.com/huggingface/tokenizers) — sidecar `tokenizer.json` BPE
