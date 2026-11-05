<p align="center">
  <img src="docs/assets/banner.svg" alt="inx — pure-Rust LLM inference engine" width="100%">
</p>

<p align="center">
  <b>One binary. Every GGUF. GPU, CPU, ARM, phones and a LAN of them.</b><br>
  A drop-in for <code>llama.cpp</code> and <code>vLLM</code> — written in Rust, with its own CUDA kernels.
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-whats-new">What's new</a> ·
  <a href="#-feature-matrix-inx-vs-llamacpp-vs-vllm">Feature matrix</a> ·
  <a href="#-live-performance--rtx-4060-8gb">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="#-roadmap">Roadmap</a>
</p>

# inx — Reference Implementation of UAIA

> **UAIA** (Unified AI Inference Architecture) is to AI inference what CUDA is
> to compute: a single, layered, vendor-neutral contract that hardware
> backends, model architectures, and serving frontends can all target.
> **`inx`** is the reference implementation — pure Rust, custom CUDA kernels,
> zero C/C++/Python deps. The CLI is drop-in for both `llama.cpp` and `vLLM`.

📖 **Read the spec:** [`UAIA_SPECIFICATION.md`](UAIA_SPECIFICATION.md) (v0.1.0 draft)
📊 **Published conformance reports:** [`conformance/`](conformance/)
🦀 **ABI crate (zero deps):** [`crates/uaia/`](crates/uaia/)

```
┌──────────────────────────────────────────────────────────────────────┐
│  L6  Serving Frontend     OpenAI / Anthropic / Ollama / gRPC         │
│  L5  Orchestration        continuous batch • prefix cache • LoRA     │
│  L4  Model Runtime        Llama • Qwen • Gemma • Phi • MoE • Mamba   │
│  L3  Compute Primitives   GEMV • flash attn • RoPE • RMSNorm         │
│  L2  Memory + KV Cache    PagedAttention • block alloc • prefix dedup│
│  L1  Hardware Backend     CUDA • ROCm • Metal • Vulkan • WebGPU • CPU│
└──────────────────────────────────────────────────────────────────────┘
            UAIA — published spec, mechanical conformance tests
                  inx — reference implementation (Apache-2.0 / MIT)
```

**The win condition isn't "inx beats vLLM."** It's *"inx and vLLM both publish
UAIA-CORE conformance reports, and a user can swap them under one bench
harness without rewriting clients."* That's the CUDA-of-inference story.

---

## Why this matters now

Every modern inference engine — vLLM, llama.cpp, TensorRT-LLM, MLX, Ollama,
TGI, SGLang — reinvents the same six layers from scratch. Hardware vendors
end up writing one backend per engine. Model architectures get ported N
times. Users can't swap engines without rewriting clients.

UAIA defines that stack **once**, with:

- A **published spec** ([UAIA_SPECIFICATION.md](UAIA_SPECIFICATION.md)) with
  four conformance levels (CORE/STD/FULL/EXT).
- An **ABI crate** ([crates/uaia](crates/uaia/)) with the trait surface.
  Zero heavy deps — adopters don't inherit our CUDA / tokio / axum choices.
- A **mechanical conformance check** (`inx conformance`) that produces TOML
  reports anyone can reproduce by running the same command.
- An **external-endpoint probe** (`inx conformance --against <url>`) that
  benches any OpenAI-compatible engine — vLLM, llama-server, Ollama, TGI,
  SGLang — under the same harness.

Without UAIA, "X tok/s on vLLM" and "Y tok/s on llama.cpp" aren't comparable
numbers — they measure different things on different hardware with different
prompts. UAIA fixes that with one harness, one schema, one definition of
`decode_real`, and one definition of `% of DRAM ceiling`.

---

## What `inx` is

The reference implementation. Pure-Rust LLM inference engine — custom CUDA
kernels, zero C/C++/Python deps, llama.cpp + vLLM ported into Rust where
useful.

[![Rust](https://img.shields.io/badge/Rust-1.82+-CE422B?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.0+-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)
[![Build](https://img.shields.io/badge/build-passing-success?style=for-the-badge&logo=github)](#)
[![Status](https://img.shields.io/badge/status-active%20development-orange?style=for-the-badge)](#)

[![Pure Rust](https://img.shields.io/badge/Pure%20Rust-100%25-orange?logo=rust)](https://www.rust-lang.org/)
[![No cuBLAS](https://img.shields.io/badge/No%20cuBLAS-✓-success)](#)
[![No cuDNN](https://img.shields.io/badge/No%20cuDNN-✓-success)](#)
[![No Python](https://img.shields.io/badge/No%20Python-✓-success)](#)
[![No C++](https://img.shields.io/badge/No%20C%2B%2B-✓-success)](#)
[![CUDA Graphs](https://img.shields.io/badge/CUDA%20Graphs-enabled-blue)](#)
[![Custom NVRTC Kernels](https://img.shields.io/badge/NVRTC%20Kernels-30%2B-blueviolet)](#)

[![llama.cpp parity](https://img.shields.io/badge/llama.cpp_port-mmvq%20%7C%20SPM%20%7C%20K--quants-informational)](#llamacpp--vllm-port-progress)
[![vLLM parity](https://img.shields.io/badge/vLLM_port-PagedAttention%20%7C%20chunked%20prefill-informational)](#llamacpp--vllm-port-progress)
[![Arches](https://img.shields.io/badge/architectures-Llama%20%7C%20Qwen%20%7C%20Mistral%20%7C%20OLMoE%20%7C%20Mamba2-purple)](#supported-architectures)
[![Quants](https://img.shields.io/badge/quants-all%2025%20GGML%20weight%20types-yellow)](#quantization-support)

## ✨ What's new

Full list: [CHANGELOG.md](CHANGELOG.md).

- 🖼️ **Images** — `--mmproj` + `--image` for Qwen3.5 / 3.6 / 3.8-family vision (Unsloth, Qwen and
  Ornith `mmproj` GGUFs), text model on GPU or CPU. Ornith-35B on an 8 GB card reads a scanned
  newspaper: prompt 2.4 s, decode 39 tok/s.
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

## 🧭 Feature matrix: inx vs llama.cpp vs vLLM

✅ = available · 🟡 = partial · ❌ = not yet

| Feature | inx GPU | inx CPU | llama.cpp | vLLM |
|---|:---:|:---:|:---:|:---:|
| Every GGML weight type incl. IQ1–IQ4, MXFP4 | ✅ | ✅ | ✅ | 🟡 |
| Split GGUF, separate MTP GGUF, `-ot` | ✅ | ✅ | ✅ | ❌ |
| Images (`--mmproj`, Qwen-VL family) | ✅ | ✅ | ✅ | ✅ |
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

## 📦 Install

Prebuilt binaries for **v0.2.3** are on the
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

## ⚡ Live Performance — RTX 4060 8GB

Measured with `inx bench <model> -p {512,2048} -n 128` (decode = `tg128 decode_real`,
prefill = the batched prompt pass; % = share of the per-token DRAM-bandwidth ceiling).

| Model | Quant | Decode tok/s | % of ceiling | Prefill pp512 | Prefill pp2048 |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | Q4_K_M | 486 | 76% | 12,370 | 11,030 |
| Llama-3.2-1B-Instruct | Q4_K_M | 271 | 86% | 6,270 | 5,560 |
| Llama-3.2-1B-Instruct | Q8_0 | 178 | 92% | 4,850 | 4,500 |
| Qwen3-1.7B | Q8_0 | 123 | 91% | 3,380 | 3,150 |
| Mistral-7B-Instruct-v0.3 | Q4_K_M | 52 | 87% | 1,114 | 1,025 |
| Qwen3.5-2B (DeltaNet hybrid) | Q4_K_M | 155 | 82% | 3,690 | 3,290 |
| OLMoE-1B-7B (MoE 8/64) | Q4_K_M | 283 | 92% | 4,190 | 3,815 |
| Ornith-1.5-35B (MoE 8/256, VRAM expert cache) | Q4_K_M | 45–52² | — | ≈1,800 (7.6K-token prompt)³ | ≈1,500 (30K)³ |

- **Prefill** runs on int8 tensor cores (`mma.m16n8k32`, MMQ-style: Q8_1 activations ×
  int8-unpacked GGUF weights, scales applied per 32 MACs) with FlashAttention-2-shaped
  causal attention. Qwen3.5 runs the DeltaNet recurrence as a batched scan; MoE prefill
  groups (token, expert) pairs per expert into 64-row tiles of one grouped GEMM.
- **Every weight format batches its prompt.** Q4_0 / Q4_1 / Q5_1 / Q2_K / Q3_K / Q5_K /
  IQ* projections run the dp4a decode-in-kernel GEMV once per column of a prompt chunk
  (tensor-core GEMM for wide chunks), so long prompts — tool schemas, agent histories —
  no longer fall back to one token at a time. Qwen3.5-0.8B, 728-token prompt (`inx bench
  -p 728`): Q4_0 8,600 tok/s, Q2_K 8,390, Q3_K_M 7,590, Q5_K_M 5,920 (was 280 tok/s on the
  per-token fallback: a 2.6 s cold tool-call prompt is now 82 ms).
- **Ornith prefill** streams each layer's routed experts through the VRAM pool once per
  prompt chunk (`--prefill-chunk`), so short prompts are PCIe-bound (~20 GB of experts per
  chunk on an 8 GB card) and long prompts get faster per token.
- ³ **Long prompts (Ornith, `--prefill-chunk 4096`)**: ~7.6K tokens in 4.2 s, ~30K tokens in
  19.8 s with an f16 KV cache (24.0 s int4 / int8; token counts estimated from the text
  size). Prefill attention is one block per
  head with a two-stage `cp.async` K/V pipeline and `ldmatrix` V fragments; quantized
  caches are dequantized into the same f16 shared tiles in the kernel. The DeltaNet
  layers prefill in 16-token chunks on 3xTF32 tensor cores (WY form of the delta rule).
- **Correctness**: Llama-3.2-1B and TinyStories match an independent numpy reference
  token for token (`scripts/llama_numpy_ref.py`); batched-vs-per-token prefill logits
  stay inside the kernel noise floor (`INFERNIX_PREFILL_VERIFY=1`).
- ² **Ornith on 8 GB** decode is bound by expert-cache misses: about 20% of the experts fit
  in VRAM and 13–18% of lookups miss. Measured on a coding prompt, 512 tokens: 35.8 tok/s
  at `-c 262000` int4 with the plain cache, 43.7 with `--defer-misses`, 51.0 with
  `--defer-misses --expert-q4k` at `-c 131072`. The mechanisms (earlier numbers are the
  mean over 4 chat prompts × 200 tokens; the synthetic `inx bench` decode is a degenerate
  repeat loop whose hit rate swings with any numeric change):
  - *Next-layer prefetch* (always on, bit-exact): the next layer's router applied to
    this layer's FFN input predicts its top-8 with 81% overlap; up to 2 predicted
    experts per layer are staged through a pinned ring and DMA'd on a background
    thread while the current layer computes. Hit rate 77% → 87%, 45.1 → ~49 tok/s.
  - *Shared CPU/GPU experts* (`--defer-misses`): misses the admission filter does
    not want in VRAM are computed on the host from RAM while the GPU runs the
    resident experts; admitted ones are promoted over PCIe at the same time.
    ~52 tok/s. Host experts use Q8_K activations, so output is close to but not
    bit-identical with the all-GPU path.
  - *Q4_K experts* (`--expert-q4k`, lossy): Q6_K routed experts requantized to Q4_K at
    load, so ~13% more fit in VRAM: 45.7 → 51.0 tok/s at `-c 131072` (int4 KV).
  - *Zero-copy experts* (`--zero-copy-experts`): the GPU kernels read missing experts
    straight from page-locked RAM, so a token routes with no host sync per layer. On
    PCIe 4.0 x8 it reaches 18 tok/s against 45 for `--defer-misses`; it is for PCIe 5 /
    x16 hosts. It runs without a decode CUDA graph: a captured graph produced corrupt
    tokens after long prefills.
  - *MTP* (`--spec-type draft-mtp`, `--mtp-shared`) is correct (0.8–0.94 accepted per
    round) but does not pay on this card: two verified tokens route to ~2× the distinct
    experts, so a verify costs ~1.9× a decode step; the adaptive gate pauses it. It pays
    where the experts fit in VRAM. The drafter's own expert pool (`--mtp-expert-mb`) is
    reserved before the trunk pool is sized.

### Qwen3.8-27B (dense, 16.5 GB) on the same 8 GB card: `--pof` + speculation

A dense 27B reads all ~16 GB of weights per token, and on this box that is set by
bandwidth, not software: RTX 4060 VRAM 272 GB/s, DDR5 58 GB/s (measured), PCIe 4.0 x8
13.4 GB/s pinned (measured). Streaming the off-GPU weights over PCIe every token
(VUGVA-style) would cap decode at ~1.4 tok/s, so `--pof` instead computes the first
layers on the host in place and keeps the rest on the GPU; speculation then makes each
pass over the weights yield several tokens.

```bash
inx serve Qwen3.8-27B-Q4_K_M.gguf --pof auto -c 16384 \
    --spec-type draft-mtp,ngram-simple --mtp-gpu --mtp-depth 3
```

| Qwen3.8-27B Q4_K_M, RTX 4060 + Ryzen 7 7700 DDR5 | tok/s |
|---|---:|
| `--pof auto`, plain decode (23 GPU layers, 41 host layers) | 3.9 |
| + MTP, story prompt (`inx run`) | 4.2–5.2 |
| serve, prose, temperature 0.6 | 5.2–7.5 |
| serve, code edit (output repeats the context), temperature 0.6 | **12.2** |

- **Batched CPU kernels**: Q4_K / Q6_K (AVX-512 VNNI) read each weight once for up to 8
  token rows, so a 4-token verify costs the same ~1 ms per FFN matrix as 1 token.
- **MTP on a split model**: the host layers snapshot their DeltaNet state before a verify
  and replay only the accepted columns (tested exact against plain steps). The BF16 nextn
  head is requantized to Q8_0 at load (0.45 GB of VRAM instead of 1.7 GB).
- **Context lookup** (`--spec-type ngram-simple`): drafts copied from the request's own
  history (the file being edited, the command shown), fused with MTP drafts.
- **Sampling stays exact**: every draft is a point mass, so verifying under the request's
  own sampler is lossless; speculation runs for `temperature > 0` too, and serve chains
  rounds without a plain step in between.
- **Gate**: rounds must beat plain decode measured with speculation off; it pauses the
  head when they do not (Ornith-35B, where two tokens route to different experts) and
  retries every 128 tokens.
- **Not yet**: time to first token. The host layers prefill at ~25 tok/s, so a 1.3K-token
  prompt takes ~70 s; streaming those layers through the GPU for prefill (where compute,
  not PCIe, dominates) is next. This fine-tune's MTP head accepts ~1 of 3 drafts.

## 🎯 Goals

```
┌─────────────────────────────────────────────────────────────────┐
│  Beat llama.cpp 2× on CPU            ████████░░░░░░░░░░░░  ~45% │
│  Beat vLLM 1.5× on GPU               ██████░░░░░░░░░░░░░░  ~35% │
│  100% HuggingFace arch coverage      ████░░░░░░░░░░░░░░░░  ~15% │
│  98% GPU utilization                 █████████████░░░░░░░  ~65% │
│  Pure Rust, zero foreign-lang deps   ████████████████████  100% │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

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

## 💻 CPU backend (no GPU, `-ngl 0`) and ARM

The same binary runs on a machine with no CUDA device (or with `-ngl 0`); a build
without `--features cuda` is CPU-only:

```bash
cargo build --release -p infernix-api                        # CPU-only build
inx run qwen3.5-2b.gguf -ngl 0                               # chat REPL (/clear, /exit)
inx serve qwen3.5-2b.gguf -ngl 0 --port 8080                 # OpenAI API on the CPU
inx bench qwen3.5-2b.gguf -ngl 0 -p 256 -n 64                # llama-bench style pp / tg
```

- One session keeps its KV cache between turns and requests; hybrid models snapshot their
  DeltaNet state at the conversation boundary, so a follow-up turn only prefills the new
  message (serve reports it in `cached_tokens`).
- Weights stay quantized and are used straight from the memory-mapped GGUF (no second
  copy in RAM). Native SIMD kernels for Q4_K, Q6_K, Q8_0, Q2_K, Q3_K, Q5_K, Q4_0, Q4_1,
  Q5_0, Q5_1 and every IQ type (IQ1_S … IQ4_XS, exact int8 codes), all used as stored;
  only F16 / BF16 and odd widths are converted to Q8_0 at load (`INX_IQ_WIDEN=1` also
  widens IQ types: 2–4× the RAM, up to 2× faster where it fits). Attention and the DeltaNet recurrence run on all cores.
  Qwen3.5-0.8B generation (tok/s): Q4_0 53.0, Q5_0 53.0, Q3_K_M 50.0, Q5_K_M 49.5,
  Q8_0 47.2.

`inx bench -ngl 0 -p 256 -n 64`, Ryzen 7 7700 (AVX-512 VNNI, DDR5):

| Model | Quant | pp256 tok/s | tg64 tok/s |
|---|---|---:|---:|
| Qwen2.5-0.5B-Instruct | Q4_K_M | 508 | 72 |
| Qwen3.5-0.8B | Q4_K_M | 310 | 60 |
| Qwen3-1.7B | Q8_0 | 172 | 23 |
| Qwen3.5-2B | Q4_K_M | 149 | 31 |

Decode on the larger two is at the DRAM bandwidth limit. The static musl builds (Linux
static, ARM, Android) carry a small large-block cache over musl's allocator, which otherwise
maps and unmaps buffers every token (~100 mmap/munmap pairs per token); with it the static
x86 build decodes Qwen3.5-0.8B at 63–73 tok/s instead of 45–51, within ~5% of glibc. AVX2 laptops and AVX-512
laptops (Intel 11th gen) pick their kernel tier automatically (`--cpu-isa` to override).

`inx bench` on the CPU follows llama-bench: pp is a fresh prompt, tg decodes from an empty
context, `--reps N` repeats both after one warm-up and reports median ± sd, and `-t N` sets
the worker threads (shared with `run` and `serve`). The banner shows the threads actually
used, the build commit and peak RAM; `-o json` adds per-run values, CPU clocks and the
hottest thermal zone. The model argument resolves like `run` (path, short name, or
`owner/repo[:QUANT]`, downloaded on first use). The table above predates this: its tg
column was measured after the prompt.

Build instructions for Linux, Windows, macOS, ARM64 Linux and Android (static PIE for
Termux): [docs/BUILDING.md](docs/BUILDING.md). CI (x86 tests, ARM NEON tiers under qemu, a
CUDA smoke test on a GT710) and tag-driven releases: [docs/CI.md](docs/CI.md).

**ARM (phones, Raspberry Pi, Apple, Graviton).** AArch64 builds run NEON kernels for
Q4_K, Q6_K and Q8_0 (multi-row, like the x86 ones) in two tiers: `sdot` on cores with the
dot-product extension (Cortex-A55/A75/A76+, Apple M, Graviton 2+), and baseline NEON
(`smull` + `sadalp`) on older ARMv8.0 cores (Cortex-A53/A57/A72/A73, e.g. Snapdragon
680). The tier comes from the hardware itself, not a chip table: unless the OS reports
the dot product, one `sdot` is executed under a temporary SIGILL handler, so vendor
kernels that hide the feature (e.g. Helio G80 phones) still get it. Both tiers are
verified against the scalar reference under `qemu-aarch64` on Cortex-A53, A55, A76 and
newer models; `inx bench` prints which tier is in use. Cores with i8mm (Cortex-A510 /
A710 / X2 and later, e.g. Galaxy S23 and A56, Neoverse V1/N2, Apple M2+) also run prompt
processing through `smmla`, two weight rows by two tokens per instruction, detected the
same way; results are bit-identical to the `sdot` path (`--cpu-isa dotprod` turns it
off). Phone speed-ups are not measured yet. ARM Linux takes
a plain static binary, Android a static PIE with 64-byte TLS; both recipes and a Termux
troubleshooting table are in [docs/BUILDING.md](docs/BUILDING.md).

First phone numbers (v0.2.1, Qwen3.5-0.8B Q4_K_M, CPU): Galaxy S23 Ultra pp512 50.3 /
tg128 10.7 tok/s (REPL 16 tok/s), Galaxy A56 63.6 / 7.9, Galaxy A13 (Helio G80, 32-bit
Android on a 64-bit kernel, arm64 binary) pp128 17.7 / tg32 5.2. Decode uses about a sixth
of the phones' memory bandwidth, so the CPU kernels are the next target; GPU and NPU
backends are deferred. Why, and what each vendor's GPU/NPU would need:
[docs/MOBILE_ACCELERATORS.md](docs/MOBILE_ACCELERATORS.md).

**Release binaries** (v0.2.0): Linux x64 (CUDA, and a static CPU-only build), Linux
arm64 / armv7, Android arm64 / armv7 (Termux from F-Droid).

**Formats, checked.** `scripts/check_dequant.py` compares every tensor type's decoder in
a GGUF against gguf-py's reference (zero error on Q2_K…Q8_0 so far). End to end on
Qwen3.5-0.8B: Q3_K_M and up answer correctly on both backends; Q2_K degenerates into
repeating the prompt on CPU and GPU alike — the 0.8B model does not survive 2-bit.
Downloads (`inx pull`, `inx run user/repo:QUANT`) show size, %, speed and ETA, and resolve
DNS themselves where the C library cannot (static builds on Android).

## 🤖 Serving for agents (OpenAI-compatible)

`inx serve` is meant to sit behind coding agents (opencode, Cline, Claude-Code-style
harnesses) as well as chat clients:

- **Chat templates** are the model's own Jinja, rendered in Rust. `tojson` matches HF /
  Python byte for byte (insertion-ordered keys, `", "` / `": "`), so tool schemas reach
  the model in the layout it was trained on.
- **Tokenizers** use llama.cpp's full `tokenizer.ggml.pre` → split-regex table; an unknown
  name is a loud warning, never a silent GPT-2 fallback. (Qwen3.5 / Ornith declare
  `qwen35`; the fallback once split `list_dir` into `list`,`_`,`dir`, and the model wrote
  tool names like `list_Dir`.)
- **Tool calls**: Hermes `<tool_call>{json}` and Qwen3-Coder XML (`<function=..>
  <parameter=..>`), streamed as OpenAI `tool_calls`, parallel calls included;
  `reasoning_content` is split from `content`.
- **Prefix cache**: each turn reuses the previous turn's KV and recurrent state (message
  checkpoints for hybrid models). `usage.prompt_tokens_details.cached_tokens` reports the
  reuse; `stream_options.include_usage` adds a usage chunk to streams.
- **Concurrent requests** (`--parallel N --paged-kv`, llama-server `-np`): each request
  gets its own paged KV slot, requests join and leave between steps (continuous
  batching), and every decoding one advances in one batched pass over the weights. A new
  prompt is prefilled in chunks (`--parallel-prefill-chunk`, default 256 tokens)
  interleaved with the decode steps, so running streams keep flowing. Measured on an
  RTX 4060 with Qwen2.5-0.5B, a stream decoding while a 1,200-token prompt arrived stalled
  for at most 33 ms (172 ms unchunked); the new request's first token came at 0.20 s
  (0.17 s unchunked). Outputs are identical either way. Needs the generic layer stack
  (not yet the hybrid Qwen3.5 forward).
- `max_completion_tokens` and `max_tokens` are both accepted; `chat_template_kwargs`
  (e.g. `{"enable_thinking": false}`) and `reasoning_effort` reach the template.
- **Speculation** (`--spec-type draft-mtp,ngram-simple`) works for sampling requests and
  pays most where agents spend their output: reproducing code they were shown.
- `INFERNIX_DEBUG_PROMPT=<file>` appends every rendered prompt to a file.

Measured with an opencode-shaped harness (8K tokens of tool definitions, real file tools):
8 steps with 0 malformed calls and 90–98% of each turn's prompt from the cache (first token
in 0.5–3.5 s instead of ~38 s); a fact from the system prompt recalled at 35K and 70K
tokens.

## 🌐 Distributed inference (any OS: Linux, macOS, Windows, Android)

Two ways to pool machines, both driven by `inx worker` nodes that keep their own copy of
the GGUF and a shared `--dist-token` (or `INX_DIST_TOKEN`):

```bash
# every other device
inx worker --dist-token SECRET            # 0.0.0.0:50052, announces itself on the LAN
```

**1. MoE across machines — expert parallelism (`--expert-peers`).** For models like
Ornith-35B, or a MoE larger than the head's RAM: the CUDA head keeps the trunk
(attention, DeltaNet, router, shared experts) and its VRAM hot-expert cache with every
usual flag; each worker holds a memory-weighted share of every MoE layer's routed experts,
still quantized. A miss on a remote expert sends the 8 KB activation and gets the 8 KB
weighted result back, while the head computes its own misses (Expert Deferral, implied).

```bash
inx serve Ornith-1.5-35B-Q4_K_M.gguf --gpu-expert --kv-type int4 -c 131072 \
    --expert-peers 192.168.1.20:50052,192.168.1.21:50052 --dist-token SECRET
```

Measured on one machine (head + a local worker holding experts 128..255 of every layer,
9.75 GB): 13.8 tok/s against 13.3 single-node with the same flags, and the same reasoning
for the first ~70 greedy tokens before a summation-order difference flips a near-tie. Over
a real network each MoE layer adds one round trip per token for layers whose misses land
remotely, so wired Ethernet matters. Prefill still reads every expert through the head's
memory map.

**2. Dense and hybrid models — pipeline parallelism (`--peers` / `--discover`).**
exo-style ring: one hidden row per token crosses each hop. `run` (one-shot or chat REPL),
`serve` (the OpenAI API, streaming and tool calls) and `bench` all drive it:

```bash
inx run   model.gguf --peers 192.168.1.20:50052,192.168.1.21:50052 --dist-token SECRET
inx serve model.gguf --discover 3 --dist-token SECRET --port 8080   # find workers by UDP broadcast
inx bench model.gguf --peers 192.168.1.20:50052 --dist-token SECRET -p 128 -n 64
```

- **LAN only for now.** Workers authenticate with the shared token over plain TCP;
  activations are not encrypted, so never expose a worker port to the internet. RDMA,
  Wi-Fi/WAN latency, Matrix-style federation and what "private" can mean on other
  people's hardware: [docs/FEDERATION_RDMA.md](docs/FEDERATION_RDMA.md).
- **Layers by speed, capped by memory.** Every node measures its quantized-GEMV
  throughput at start (~0.1 s, past the CPU cache) and the ring hands out layers in
  proportion to it, each node capped at what its memory holds (`--dist-mem-gb` to set
  the offer). A phone gets a few layers instead of an equal share. `INX_DIST_SPLIT=memory`
  restores the plain memory split.
- **Prefix reuse across turns and requests**, hybrid models included: the head and every
  worker snapshot their DeltaNet state at the conversation boundary (protocol v2), so a
  follow-up turn prefills only the new message (2-node ring, Qwen3.5-0.8B: 139 of 180
  prompt tokens reused; a repeated 728-token tool prompt 3.0 s → 0.66 s).
- **No silent stalls.** The head's links time out (`--dist-timeout-s`, default 180) and
  a lost worker is reconnected with backoff and the history replayed.
- Stages keep their weights in GGUF block form. Measured: 2-node ring on one host,
  Qwen3.5-0.8B Q4_0: pp128 307 tok/s, tg 43.6 tok/s.

**Design notes.** From exo: coordinator-free LAN discovery and memory-weighted
partitioning (`--dist-mem-gb`; MemAvailable on Linux/Android, `sysctl` on macOS, CIM on
Windows). From llama.cpp RPC: a plain TCP worker per device — but stateful (its layers or
experts stay resident), so a token is one round trip per stage/layer, not per op; plus an
authenticated handshake and a model-fingerprint check, which upstream RPC lacks. RDMA: the
transport is a trait (`dist::proto::Link`) and workers report InfiniBand / RoCE / soft-RoCE
devices; activations use TCP with Nagle off until a verbs transport lands.

**Not yet**: GPU pipeline stages (workers run on the CPU), an RDMA transport, and
throughput numbers from real phones / homelab boxes over Wi-Fi.

## 🏗️ Architecture

```
infernix-core      ←  shared types + error
infernix-tensor    ←  CUDA wrapper + 30+ custom NVRTC kernels
infernix-model     ←  GGUF reader (mmap), SPM/BPE tokenizers, Jinja templates, HF downloader
                      (progress, DNS fallback)
infernix-engine    ←  forward(), KV cache, MoE + expert cache, Mamba2, DeltaNet, ArchVariant,
                      OpusEdge, speculation (MTP, context lookup)
                      cpu_session / cpu_moe / cpu_q8 / cpu_neon — CPU backend: x86 AVX2 /
                        AVX-512 / VNNI and ARM NEON (sdot + baseline) kernels
                      dist/ — workers, pipeline ring (run / serve / bench), expert
                        parallelism, LAN discovery, speed probe, snapshots
infernix-api       ←  CLI + OpenAI-compatible REST server
infernix-py        ←  optional Python bindings (feature-gated)
```

**Zero C/C++/Python in the live build.** `cudarc` is a thin pure-Rust binding to CUDA driver + NVRTC — no cuBLAS, no cuDNN, no NCCL, no TensorRT.

## 📋 Supported Architectures

[![Llama](https://img.shields.io/badge/Llama_1%2F2%2F3%2F3.x-✓-success)](#)
[![Qwen](https://img.shields.io/badge/Qwen2%2F2.5%2F3-✓-success)](#)
[![Qwen3-5 MoE](https://img.shields.io/badge/Qwen3--5_MoE_Ornith-✓-success)](#)
[![Mistral](https://img.shields.io/badge/Mistral%2FTinyLlama%2FVicuna-✓-success)](#)
[![OLMoE](https://img.shields.io/badge/OLMoE_MoE-✓-success)](#)
[![Falcon-H1](https://img.shields.io/badge/Falcon--H1_Mamba2_hybrid-✓-success)](#)
[![Phi3](https://img.shields.io/badge/Phi3_(4k)-routed;_LongRoPE_refused-yellow)](#)
[![Gemma2](https://img.shields.io/badge/Gemma2-✓_(Gemma1_routed,_Gemma3_pending)-success)](#)
[![DeepSeek-V2/V3](https://img.shields.io/badge/DeepSeek--V2%2FV3-Phase_9-lightgrey)](#)
[![Mamba1/RWKV](https://img.shields.io/badge/Mamba1%2FRWKV%2FJamba-Phase_9-lightgrey)](#)
[![Vision](https://img.shields.io/badge/Vision-Qwen--VL_mmproj_✓-success)](#)

**Coverage report:** [`docs/arch_coverage.md`](docs/arch_coverage.md) — every
text-generation and embedding architecture in [`model_arches.json`](model_arches.json)
(184 HF `model_type`s, 895k Hub models) mapped to its GGUF arch and its status here.
Regenerate with `python3 scripts/arch_coverage.py`.

**No silent wrong output.** Before building the generic dense graph, the loader
checks what the GGUF itself declares — RoPE pairing, norm kind, ALiBi, partial
rotary, RoPE scaling, FFN activation, embedding/residual/logit scales — and that
**every tensor in the file is consumed**. Anything the forward does not implement
is refused at load with the missing feature named, instead of decoding garbage.

- **RoPE pairing per arch** — NORM (adjacent-pair: llama, mistral, mixtral, granite,
  internlm2, …) vs NEOX (split-half: qwen, gemma, phi, …). NORM arches get their Q/K
  rows de-interleaved once at load, so every RoPE kernel stays NEOX at zero runtime cost.
- **Llama-3.1+ `rope_freqs`** and linear RoPE scaling — applied on every KV path
  (f16, f32, paged, int8/int4).
- **MoE flavor** (Mixtral vs OLMoE renormalization, DeepSeek expert-weights-scale)
- **Q/K-norm shape** (per-head Qwen3 vs full-vec OLMoE)
- **Hybrid recurrent** (Falcon-H1 Mamba2; Qwen3.5 / Qwen3-Next Gated DeltaNet)
- GEGLU FFN (Gemma 1/2), with Gemma-2 softcaps and sliding-window attention.
- Looped layer stacks (`<arch>.num_loops`, Nanbeige 4.2): the physical layers run
  `num_loops` times through a logical→physical layer map, with KV per logical layer
  and the output norm between passes. Nanbeige-4.2-3B matches the numpy reference.
- Refused at load until implemented: LayerNorm decoders
  (GPT-NeoX, Falcon, Phi-2, StableLM, Command-R), ALiBi (BLOOM, MPT), shared-expert
  MoE in the dense path (Qwen2-MoE, GLM-4-MoE), LongRoPE (Phi-3 128k), YaRN.

## 🎨 Quantization Support

**Weights.** Every GGML weight type runs on the GPU in its own bits — nothing is
widened to F32 or re-quantized at load. Formats with a native mmvq kernel use it;
every other type stays in its GGUF block format and is decoded inside a dp4a GEMV
(`gemv_dq8_f32_<fmt>`: the 32-weight group is unpacked to int8 codes and dotted
with the pre-quantized Q8_1 activations; the f16 tensor-core GEMM serves prefill).
The CPU decoder and both GPU paths are checked against gguf-py for all 25 types
(`cargo test -p infernix-tensor --features cuda`). The load log prints one
`[weights]` line per GGUF type and the path it takes.

| Weight types | Decode path |
|---|---|
| Q4_K, Q6_K, Q8_0, Q5_0 | native mmvq (dp4a) |
| Q2_K, Q3_K, Q5_K, Q4_0, Q4_1, Q5_1 | dp4a decode-in-kernel |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS | dp4a decode-in-kernel |
| TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 | dp4a decode-in-kernel |
| F32 / F16 / BF16 | F32 GEMV |
| GPTQ / AWQ / FP8 safetensors | planned |

MoE experts run in any of these formats without requantization to Q4_K:
- on the GPU (`gemv_dq8_id_f32_<fmt>`), VRAM-resident or through the
  `--gpu-expert` pool;
- on the host (`--cpu-moe` / `--n-cpu-moe` / `-ot exps=CPU`). Q4_K/Q6_K and the K-quants
  use SIMD kernels there, IQ types their int8-code kernels; the remaining formats use a
  generic decoder that is correct but slower.

Prompts in every one of these formats take the batched prefill path (`gemv_dq8` per
column for chunks of up to 8, the f16 tensor-core GEMM above that). The dense CPU
backend (`-ngl 0`, workers) runs Q4_K / Q6_K / Q8_0 / Q2_K / Q3_K / Q5_K / Q4_0 / Q4_1 /
Q5_0 / Q5_1 and IQ1–IQ4 natively (unpack once per block, int8 dot, up to 8 token rows per
weight read; host MoE experts use the same kernels) and converts F16 / BF16 to Q8_0 at load.

**Unsloth Dynamic (UD) GGUFs.** UD quants pick a type per tensor and per layer (a
Qwen3.8-27B UD-Q2_K_XL mixes IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
Q2_K…Q8_0); each tensor runs in its own format on both backends. Split files open from any
shard, the separate `MTP/mtp-*.gguf` head is merged at load (`--mtp-model` or automatic with
`--spec-type draft-mtp`), and `general.sampling.*` supplies default sampling.

OLMoE experts re-encoded (PPL / decode tok/s): Q4_K 28.95 / 251, IQ4_NL 29.07 /
178, Q5_1 29.41 / 158, MXFP4 30.83 / 178.

dp4a vs the earlier float decode, Qwen2.5-0.5B re-encoded (decode tok/s): IQ4_NL
228 → 289, Q4_0 249 → 288, MXFP4 227 → 290, Q5_1 235 → 274; Nanbeige-4.2-3B IQ4_XS
31.0 → 46.6. PPL (`inx perplexity`, 1,023 tokens): Q8_0 32.97, Q5_1 33.37,
IQ4_NL 38.35, Q4_1 38.97, Q4_0 41.92, MXFP4 54.56.

**KV cache.** `--kv-type f16|int8|k8v4|int4` (also `--cache-type-k/-v`, so
`-ctk q8_0 -ctv q4_0` selects `k8v4`).
- `int4` keys are quantized per channel over 32-token groups (KIVI), with an f16
  ring for the open group. That holds the outlier key channels of Qwen2-family
  models, which per-token 4-bit keys cannot.
- `int4` values, and the values of `k8v4`, use 32-value groups after a randomized
  Hadamard rotation per head.
- `k8v4` keeps keys at int8.

PPL (f16 / int8 / k8v4 / int4):

| Model | f16 | int8 | k8v4 | int4 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 32.96 | 33.64 | 33.64 | 32.56 |
| Llama-3.2-1B | 39.89 | 39.80 | 40.20 | 39.77 |
| Qwen3-1.7B | 23.96 | 23.99 | 23.97 | 24.10 |
| Mistral-7B | 12.97 | 12.97 | 12.93 | 12.95 |
| Qwen3.5-2B | 22.43 | 22.47 | 22.63 | 22.71 |
| OLMoE-1B-7B | 29.02 | 29.10 | 28.89 | 29.05 |

int4 KIVI costs 38,912 B/position on OLMoE vs 36,864 B for the earlier per-token
int4, and `--radix-cache` falls back to the single-entry prefix cache with it
(prefix reuse rounds down to a whole 32-token group); `k8v4` keeps radix.

**Decode attention** splits long contexts across position slices (split-K, merged
by a small combine kernel; graph-safe since slice ranges come from the on-device
position), and the int4 / k8v4 kernels are warp-cooperative (one warp per
position, lanes across head_dim, coalesced rows). OLMoE decode, average over the
whole generation (`inx run -n N --ignore-eos`):

| KV | 400 tokens | 2,000 tokens | 6,000 tokens |
|---|---:|---:|---:|
| f16 | — | 195 → 228 | 128 → 175 |
| int8 | 224 → 230 | 180 → 227 | 112 → 192 |
| k8v4 | 218 → 228 | 165 → 232 | 96 → 204 |
| int4 | 224 → 228 | 162 → 222 | 90 → 183 |

Prompts with an int8 / k8v4 / int4 cache now go through the batched prefill
(tensor-core projections and MoE, per-column quantized attention) instead of one
full forward per prompt token: an 8k-token OLMoE prompt takes 14-19 s, down from
45 s (f16: 7 s).

## 🔧 llama.cpp + vLLM Port Progress

Each row is a port from upstream into this repo:

### llama.cpp

| llama.cpp source | Rust port location | Status |
|---|---|---|
| `ggml/src/ggml-cuda/mmvq.cu` (Q4_K) | `tensor/src/cuda.rs` `GEMV_Q4K_MMVQ_KERNEL` | ✅ ported, default |
| `ggml/src/ggml-cuda/mmvq.cu` (Q5_0) | `tensor/src/cuda.rs` `gemv_q5_0_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (Q6_K) | `tensor/src/cuda.rs` `gemv_q6k_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (Q8_0) | `tensor/src/cuda.rs` `gemv_q8_0_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (`mul_mat_id`, MoE) | `tensor/src/cuda.rs` `gemv_q4k_mmvq_id_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (`has_fusion`, gate+up SwiGLU) | `gemv_q4k_mmvq_gate_up_silu_mul_f32` | ✅ |
| `ggml/src/ggml-cuda/quantize.cu` (Q8_1 activation) | `tensor/src/cuda.rs` `QUANTIZE_Q8_1_KERNEL` | ✅ |
| `ggml/src/ggml-cuda/ssm-conv.cu` + `ssm-scan.cu` (Mamba2) | `tensor/src/cuda.rs` `MAMBA_KERNEL` | ✅ |
| `ggml/src/ggml-quants.c` `dequantize_row_*` (all 25 weight types) | `tensor/src/ggml_quant.rs` (CPU) + `gq_deq32` (CUDA) | ✅ checked vs gguf-py |
| `ggml/src/ggml-cuda/vecdotq.cuh` `get_int_b2` (unaligned int read) | `tensor/src/cuda.rs` inline `get_int_b2` | ✅ |
| `src/llama-vocab.cpp` `llm_tokenizer_spm` + session | `model/src/tokenizer.rs` `SpmTokenizer` | ✅ ported |
| `src/llama-vocab.cpp` pre-tokenizer name → regex table (all families) | `model/src/tokenizer.rs` `pretokenizer_regexes` | ✅ |
| `src/models/falcon-h1.cpp` | wired in `forward()` | ✅ |
| `src/models/mamba-base.cpp` (mamba2 build) | wired in `forward()` | ✅ |
| `src/models/qwen3.cpp` per-head Q/K norm | `arch_variant.qk_norm_per_head` + `gpu_rms_norm_per_head` | ✅ wired |
| `src/models/gemma2.cpp` (sandwich norm + softcap + ISWA) | `arch_variant` flags, wired in `forward()` | ✅ |
| `src/models/phi3.cpp` longrope | `arch_variant.rope_long_factors` set, **wiring pending** | 🟡 |
| `src/models/qwen35moe.cpp` (gated DeltaNet + MoE) | `engine/src/llama_cuda.rs` qwen35 path (Ornith) | ✅ |
| `ggml/src/ggml-cuda/gated-delta-net-mma.cu` (chunked DeltaNet, algorithm) | `cuda.rs` `gdn_chunk_tf32_qwen35` (16-token chunks, 3xTF32) | ✅ |
| `src/models/deepseek2.cpp` (MLA) | clean Phase-9 reject | ⏳ |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (2-stage cp.async, ldmatrix) | `cuda.rs` `prefill_fa2_f16_*` / `prefill_fa2_q_*` (prefill) | ✅ prefill; decode 🟡 |
| `common/sampling.cpp` (top-k/p, min-p, repeat, typical) | `api/src/main.rs` `SamplingArgs` | ✅ basics |
| `common/grammar.cpp` (GBNF) + `json-schema-to-grammar` | `engine/src/gbnf.rs`, `engine/src/json_schema.rs` | ✅ |
| `tools/mtmd` (Qwen3-VL projector, M-RoPE image positions) | `engine/src/vision.rs` | ✅ qwen3vl_merger |
| `common/arg.cpp` (llama.cpp CLI flags) | clap structs, every flag audited by `scripts/flag_audit.py` | 🟡 |

### vLLM

| vLLM source | Rust port location | Status |
|---|---|---|
| `vllm/core/block/block_table.py` (PagedAttention) | `engine/src/block_allocator.rs` (CPU side) | 🟡 partial |
| `vllm/v1/core/scheduler.py` (continuous batching) | `engine/src/scheduler.rs` | 🟡 |
| `vllm/model_executor/layers/mamba/mamba_mixer2.py` | `cuda.rs` `MAMBA_KERNEL` (semantic match) | ✅ |
| `vllm/spec_decode/ngram_proposer.py` | `engine/src/ngram_spec.rs` `context_lookup` (+ MTP fusion) | ✅ |
| `vllm/v1/sample/sampler.py` | `api/src/main.rs` sampling chain | 🟡 |
| `vllm/entrypoints/openai/serving_chat.py` (OAI) | `api/src/server.rs` | 🟡 |

## 🛠️ Custom CUDA Kernels (NVRTC, no cuBLAS)

All kernels are Rust string constants compiled at runtime via NVRTC:

| Kernel | Purpose | BW % of peak |
|---|---|---|
| `gemv_q4k_mmvq_q8_1_f32` | Q4_K decode GEMV | ~70% peak (port of llama.cpp mmvq) |
| `gemv_q4k_mmvq_gate_up_silu_mul_f32` | Fused gate+up + SwiGLU | ~70% peak |
| `gemv_q4k_mmvq_id_q8_1_f32` | MoE expert-indirect Q4_K | ~70% peak |
| `gemv_q5_0_mmvq_q8_1_f32` / `gemv_q5_0_lmhead` | Q5_0 GEMV / LM head | ~70-88% peak |
| `gemv_q6k_mmvq_q8_1_f32` | Q6_K decode | ~70% peak |
| `gemv_q8_0_mmvq_q8_1_f32` | Q8_0 decode | ~70% peak |
| `quantize_q8_1_f32_blocks` | Q8_1 activation pre-quant (1 launch/FFN) | ~95% peak |
| `gemv_bigrows_256_*` | Many-rows-per-warp persistent GEMV | ~30% peak (fallback) |
| `lm_head_persistent` | LM head specialized | 70-88% peak |
| `flash_attn_decode_pos_f32` | Flash-attn decode (graph-compatible) | — |
| `prefill_fa2_f16_d{128,256}` / `prefill_fa2_q_d{128,256}` | Prefill attention: one block per head, cp.async K/V pipeline, `ldmatrix.trans` V; int4 / k8v4 / int8 dequantized in-kernel | — |
| `gdn_chunk_tf32_qwen35` | DeltaNet prefill, 16-token chunks on 3xTF32 MMA | — |
| `moe_gate_up_silu_q4k_ids` / `moe_down_q{4,6}k_ids` | All routed experts of a layer per launch | — |
| `moe_resolve_ptrs` + `*_ptrs` | Zero-copy experts (VRAM slot or mapped host slab per expert) | — |
| `flash_attn_decode_q4kv` / `_k8v4` | int4 KIVI / k8v4 decode, warp per position | k8v4 ≈ DRAM-bound |
| `attn_split_combine_{q,f16}` | Merge split-K decode slices (undoes V rotation) | — |
| `gemv_dq8_f32_<fmt>` / `gemv_dq8_id_f32_<fmt>` | dp4a GEMV for every other GGML type (dense / MoE) | — |
| `rope_f32` / `fused_rope_store_k_f32` | RoPE + KV-store fused | — |
| `rms_norm_f32` / `fused_residual_rmsnorm_f32` | Norms (per-vec + per-head) | — |
| `fused_silu_mul_f32` | SwiGLU fallback | — |
| `ssm_conv_step_f32` / `ssm_scan_step_f32` / `mamba2_gate_f32` | Mamba2 single-step | — |
| `moe_topk_softmax_f32` / `moe_scale_accum_f32` | MoE routing (with norm_w + scale) | — |
| `copy_embedding_f16` | Token embed lookup | — |

## 🧪 Roadmap

### Done since v0.2.3
- [x] Image input: `--mmproj` / `--image`, Qwen3-VL merger, M-RoPE image positions (GPU + CPU)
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
- [ ] Vision tower on the GPU; images in `serve` (OpenAI `image_url`)
- [ ] LoRA adapters, embeddings endpoint, `/metrics`, logprobs

### Phase 1 — mmvq port (✅ COMPLETE)
- [x] P1.1 Q8_1 activation pre-quant kernel
- [x] P1.2 Q4_K mmvq (nwarps=2)
- [x] P1.3 Fused gate+up SwiGLU
- [x] P1.4 Q5_0 + Q6_K mmvq
- [x] P1.5 Q4_K MoE mmvq (mul_mat_id)
- [x] Q8_0 mmvq

### Phase 2 — Throughput unlock (🟡 IN PROGRESS)
- [x] **P2.1 Batched mmvq (ncols 1..8)** — Q4_K / Q6_K / Q5_0 / Q8_0 kernels, `gemv_dq8` per column for every other format
- [x] **P2.2 Batched forward path** — N-column forward for prefill and speculative verify
- [x] **P2.3 N-gram speculative decode** — context lookup (`ngram-simple`) fused with MTP, exact under sampling
- [x] **Batched CPU GEMM** — Q4_K / Q6_K / Q8_0 multi-row kernels (prefill, verify, `--pof`)
- [x] **P2.4 Batched prefill** — tensor-core GEMM + FA2 attention; every GGUF format (`bench` pp fixed)
- [x] Native CPU kernels for Q2_K / Q3_K / Q5_K / Q4_0 / Q4_1 / Q5_0 / Q5_1 (x86 AVX2, ARM NEON)
- [x] **VRAM hot-expert cache** (`INX_GPUEXPERT=1`) — top-k routed experts in VRAM, LRU slots; Ornith-1.5-35B decode **33.5 → 60.3 tok/s** (1.8×, arch-agnostic)

### Phase 3 — KV + attention (IN PROGRESS)
- [x] KV cache int8 / k8v4 / int4 (`--kv-type`, `-ctk/-ctv`), rotated int4
- [x] PagedAttention block table (`--paged-kv`), radix prefix cache (`--radix-cache`)
- [x] OpusEdge KV eviction with int4 ghost tier (`--kv-cache opusedge`)
- [x] Tensor-core prefill attention for f16 / int8 / k8v4 / int4 caches
- [ ] FA-3 / WMMA tensor-core attention decode

### Phase 4 — Arch coverage (ONGOING)
- [x] Gemma2 (GEGLU + sandwich norm + softcap + ISWA) — validated on gemma-2-2b-it
- [ ] Wire Phi3 longrope
- [ ] Mixtral MoE end-to-end test
- [ ] Llama4 use_kq_norm post-RoPE
- [ ] DeepSeek-V2/V3 MLA (Phase 9)
- [ ] Mamba1 / RWKV6/7 / Jamba (Phase 9)

### Phase 5 — Beyond 800 tok/s
- [ ] EAGLE-3 speculative (see Next)
- [x] MTP (NextN drafter, `--spec-type draft-mtp` / `--mtp-shared`) — correct; gated off where it does not pay
- [x] Continuous batching + chunked prefill (`serve --parallel N`, generic layer stack)
- [ ] Multi-GPU tensor parallel
- [x] Distributed pipeline parallel (`inx worker`, `--peers` / `--discover`) — quantized CPU stages, reconnect
- [x] MoE expert parallelism over the network (`--expert-peers`) with the GPU expert cache
- [x] Partial offload `--pof N|auto` for dense models (Qwen3.8-27B on 8 GB), MTP + lookup on the split
- [x] CPU backend for run / serve / bench; NEON kernels for AArch64 (sdot + baseline tiers)
- [x] Distributed `serve` / `bench` / REPL on the ring, speed-weighted split, hybrid prefix snapshots, link timeouts
- [x] Release binaries: Linux x64 (CUDA / CPU), Linux arm64 / armv7, Android arm64 / armv7
- [x] Expert parallelism re-validated in the REPL and `serve` (Ornith-35B + a worker holding 1/5 of the experts)
- [ ] GPU-streamed prefill for `--pof` host layers (time to first token)
- [x] i8mm (`smmla`) prefill kernels on ARM (Q4_K / Q6_K / Q8_0, bit-identical to sdot)
- [ ] Measured i8mm numbers from phones / Pi / homelab
- [ ] GPU pipeline stages, RDMA verbs transport

## 🤝 Design Rules

1. **Pure Rust.** No `cc =`, no `cmake`, no `bindgen`, no `pyo3` in the live build. `pyo3` is a feature-gated optional dep.
2. **No cuBLAS/cuDNN/NCCL/TensorRT.** Every kernel is hand-written CUDA-C compiled via NVRTC at runtime.
3. **All-in-one file when wiring matters.** Tokenizer dispatch lives in one file because cross-file wiring was the historic bug surface.
4. **Bit-identical correctness gates every kernel ship.** Greedy decode must match the reference path before a new kernel is enabled by default.
5. **Measured numbers only.** No ™ TFLOPS™ marketing — `infernix bench` is the source of truth.

## 📜 License

MIT — see [LICENSE](LICENSE).

## 🙏 Built On

Algorithms are ported, not code copied. References:
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — kernel patterns, mmvq template, GGUF, tokenizer tables, RPC
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) — the chunked (WY) delta-rule algorithm
- [exo](https://github.com/exo-explore/exo) — LAN discovery and memory-weighted ring partitioning
- Strata — verify-window graph with a doorbell, streamed MoE prefill ring
- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention, continuous batching
- [cudarc](https://github.com/coreylowman/cudarc) — pure-Rust CUDA driver bindings
- [tokenizers](https://github.com/huggingface/tokenizers) — sidecar `tokenizer.json` BPE
