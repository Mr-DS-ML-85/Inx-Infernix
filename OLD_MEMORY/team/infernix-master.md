---
name: Infernix — Complete Build Record
description: What we're building, how, what's done, what's broken, what's not implemented, platform compatibility (Windows vs Linux)
type: project
---

# Infernix — Complete Build Record

## What We're Building

**Infernix** — a modular AI inference engine that combines llama.cpp simplicity, Ollama ease, and vLLM throughput. Designed for a single RTX 4060 8GB GPU with NVMe SSD offload capability.

**Core goal:** Run ANY HuggingFace model (text, image, video, audio, TTS, STT, embedding, vision) through a single OpenAI-compatible API, with automatic backend selection, KV cache compression, and SSD offload when VRAM runs out.

**Target user:** Developer who wants to pull any model and use it immediately without configuration.

## How We're Building It

### Architecture
```
API Layer (FastAPI)
├── OpenAI-compatible: /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/images/generations, /v1/audio/*, /v1/videos/generations, /v1/music/generations
├── Ollama-compatible: /api/chat, /api/generate, /api/tags
├── Anthropic-compatible: /v1/messages
└── Admin: /health, /metrics, /v1/admin/*

InfernixEngine (central orchestrator)
├── Scheduler — queue + batch formation (interactive/throughput/balanced)
├── ExecutionPlanner — auto-select backend, devices, quantization
├── Backends (6)
│   ├── Lite — CPU, llama.cpp + transformers fallback
│   ├── Turbo — GPU, vLLM + transformers fallback, continuous batching
│   ├── Hybrid — CPU+GPU split when model > VRAM
│   ├── OpenVINO — Intel CPU/GPU/NPU
│   ├── Distributed — multi-node, NCCL, RDMA, tensor/pipeline parallel
│   └── MLX — Apple Silicon (M1-M5)
├── ModelManager — pull/list/remove/inspect from HuggingFace
├── Quantization
│   ├── TurboQuant — KV cache compression (PolarQuant + QJL, 3.5 bits)
│   └── MoE Stackable — expert-aware KV caching for MoE models
├── Speculative Decoding
│   └── DFlash — block diffusion draft + verify (unstable)
├── OLLM — SSD offload (layer streaming from NVMe)
├── MultimodalRegistry — OCR, image, video, TTS, music, STT, embedding
├── OOM Guard — monitors GPU/RAM, kills model before OOM
└── Memory — KV cache with prefix sharing, LRU/LFU/FIFO eviction

CLI (Click)
└── serve, pull, run, run-any, list, remove, inspect, bench, config

SDK
├── InfernixClient (sync HTTP)
├── InfernixAsyncClient (async HTTP)
└── EngineBuilder (fluent API)
```

### Backend Selection Logic
```
if openvino_enabled → OpenVINO
if distributed or multi-GPU → Distributed
if model_size > gpu_vram × 0.9 → Hybrid (CPU+GPU split)
if cuda_available → Turbo (vLLM/transformers)
else → Lite (llama.cpp/transformers CPU)
```

### Model Type Detection (`model_utils.py`)
Detects from `config.json`:
- `causal-lm` — text generation (GPT, LLaMA, Qwen)
- `embedding` — BERT, sentence-transformers
- `seq2seq` — T5, BART
- `speech-to-text` — Whisper
- `text-to-speech` — SpeechT5, Bark, MMS-TTS
- `vision-encoder` — CLIP, SigLIP
- `visual-qa` — LLaVA, Qwen-VL (falls back to causal-lm if vision deps missing)
- `image-generation` — Stable Diffusion, FLUX (via diffusers)

## What's Done (2026-05-17)

| Component | Status | Notes |
|-----------|--------|-------|
| 6 backends | ✅ Working | All use `model_utils.py` for type detection |
| TurboQuant | ✅ Fixed | Shape mismatch bug fixed (multi-dim KV) |
| MoE Stackable | ✅ Fixed | Was compressing identical data per expert, now shares |
| DFlash | ✅ Fixed | Threshold 0→0.1, fallback on failure, wired into engine |
| OLLM SSD offload | ✅ Working | Auto-detects NVMe, initializes on startup |
| OpenAI-compatible API | ✅ Working | All standard endpoints |
| Ollama-compatible API | ✅ Working | /api/chat, /api/generate, /api/tags |
| Anthropic-compatible API | ✅ Working | /v1/messages |
| CLI | ✅ Working | serve, pull, run, run-any, list, remove, inspect, bench, config |
| SDK | ✅ Working | InfernixClient, EngineBuilder |
| OOM Guard | ✅ Working | Standalone utility, monitors GPU/RAM |
| Model type detection | ✅ Working | Detects from config.json, merges nested configs |
| `_build_prompt` | ✅ Fixed | Uses `tokenizer.apply_chat_template()` in all 6 backends |
| Parameter estimation | ✅ Working | Calculates from config when not provided |
| Tests | ✅ 118 passing | 2 skipped (removed agent tests) |
| Graphify knowledge graph | ✅ Done | 1106 nodes, 2034 edges, 62 communities |

## What's NOT Implemented / Broken

### Not Yet Tested (8GB VRAM sequential plan)
| Model | Size | Task | Status |
|-------|------|------|--------|
| all-MiniLM-L6-v2 | 200MB | Embeddings | ✅ Tested, works |
| mms-tts-eng | 500MB | TTS | ❌ Not tested |
| whisper-tiny | 500MB | STT | ❌ Not tested |
| PaddleOCR | CPU | OCR | ❌ Not tested |
| Qwen2.5-3B-Instruct | 3GB | Text gen | ❌ Not tested |
| sd-turbo | 4GB | Image gen | ❌ Not tested |
| musicgen-small | 3GB | Music | ❌ Not tested |
| Qwen2-VL-2B | 4GB | Vision LM | ❌ Not tested |
| Wan2.1-T2V-1.3B | 7GB | Video | ❌ Not tested |

### Known Limitations
1. **DFlash is a stub** — uses `model.generate()` as draft, not actual block diffusion. The real DFlash needs a specifically trained draft model per target model.
2. **vLLM streaming is character-level** — `text_chunk = completion.text[i:i+1]` slices by character, not token. Produces wrong text chunks.
3. **`prompt_tokens` always 0** in turbo backend `decode()` — no actual token counting.
4. **Thread-based streaming leaks** — if async generator isn't fully consumed (client disconnect), background thread never joins.
5. **`asyncio.get_event_loop()` deprecated** — used throughout backends, should be `get_running_loop()`.
6. **Hybrid backend `device_map` uses `"cuda"` string** — should be `"auto"` for multi-GPU.
7. **OpenVINO backend hard-fails at `initialize()`** — should defer to `load_model()` like other backends.
8. **MLX backend lies about being loaded** — sets `_loaded = True` when `mlx_lm` isn't available.
9. **No streaming test coverage** — `test_api.py` only tests non-streaming responses.

### Removed (user decision)
| Component | Why Removed |
|-----------|-------------|
| GUI (PySide6) | User said "remove skills,agents or dissect it cause it wont work as expected" |
| Skills system | Removed entirely |
| Autonomous agent | Removed entirely |
| A2A/ACP CLI | Removed (code exists, not exposed) |
| MCP CLI | Removed (client code exists at `infernix/agents/mcp/client.py`) |
| `/v1/models/pull` API | CLI-only for security |
| `DELETE /v1/models/{id}` API | CLI-only for security |

## Library Compatibility — Windows vs Linux

### Works on Both
| Library | Version | Purpose |
|---------|---------|---------|
| torch | 2.6.0+cu124 | GPU inference, model loading |
| transformers | 5.8.1 | Model loading, tokenization |
| sentence-transformers | latest | Embedding models |
| diffusers | latest | Image/video/audio generation |
| fastapi | latest | API server |
| uvicorn | latest | ASGI server |
| click | latest | CLI framework |
| rich | latest | CLI formatting |
| httpx | latest | HTTP client |
| pydantic | latest | Request/response validation |
| numpy | latest | TurboQuant, MoE compression |
| huggingface-hub | latest | Model downloading |
| safetensors | latest | Model weight format |

### Linux Only (NOT available on Windows)
| Library | Purpose | Why Not on Windows |
|---------|---------|-------------------|
| `triton` | GPU kernel compilation (flash attention, linear attention) | No Windows build exists |
| `causal-conv1d` | Fast causal convolution for Mamba/SSM models | Build fails: `bare_metal_version` NameError on Python 3.13 |
| `flash-attn` | FlashAttention-2/3 GPU kernels | Requires Linux + CUDA toolkit |
| `flash-linear-attention` | Fast linear attention (Gated Delta Networks like Qwen3.5) | Depends on triton |

### Windows Workarounds Applied
| Issue | Workaround | File |
|-------|-----------|------|
| `fla` imports crash on Windows | Block `fla` and `triton` modules at import time | `infernix/backends/model_utils.py` |
| `torch_dtype` deprecation warning | Suppress via `warnings.filterwarnings` in CLI | `infernix/cli/main.py` |
| `torchvision` version mismatch | Install `torchvision-0.21.0+cu124` matching torch | pip install |
| CPU-only torch installed | Install CUDA torch `2.6.0+cu124` | pip install |

### Impact on Models
| Model | Works on Windows? | Notes |
|-------|-------------------|-------|
| Qwen3.5-0.8B | ✅ Yes (slow path) | Loads via standard torch, not GDN fast path |
| Qwen2.5 | ✅ Yes | Standard transformers |
| LLaMA, Mistral, Phi | ✅ Yes | Standard transformers |
| DeepSeek V3/R1 | ⚠️ Partial | MoE Stackable works, but no flash attention |
| Mamba models | ❌ No | Requires causal-conv1d |
| Any model needing triton | ❌ No | Must use Linux |

## Hardware Requirements

### Minimum (current dev machine)
- GPU: NVIDIA RTX 4060 8GB
- RAM: 16GB+ recommended
- Storage: NVMe SSD for OLLM offload
- OS: Windows 11 Pro
- Python: 3.13
- CUDA: 12.4

### Recommended for Production
- GPU: RTX 4090 24GB or A100 40GB
- RAM: 32GB+
- Storage: NVMe SSD 500GB+
- OS: Ubuntu 22.04 LTS (full library support including triton/flash-attn)
- Python: 3.11 or 3.12 (not 3.13 — better library compat)
- CUDA: 12.1+

## Key Files Reference

| File | Purpose |
|------|---------|
| `infernix/engine.py` | Central orchestrator |
| `infernix/backends/model_utils.py` | Shared model type detection + loading |
| `infernix/backends/turbo/backend.py` | GPU backend (vLLM/transformers) |
| `infernix/backends/lite/backend.py` | CPU backend (llama.cpp/transformers) |
| `infernix/backends/hybrid/backend.py` | CPU+GPU split backend |
| `infernix/backends/distributed/backend.py` | Multi-node backend |
| `infernix/backends/openvino/backend.py` | Intel backend |
| `infernix/backends/mlx/backend.py` | Apple Silicon backend |
| `infernix/quantization/quantization.py` | TurboQuant KV compression |
| `infernix/quantization/moe_stackable.py` | MoE-aware expert caching |
| `infernix/speculative/dflash.py` | DFlash speculative decoding |
| `infernix/ollm/ssd_offload.py` | SSD offload via OLLM |
| `infernix/multimodal/registry.py` | Multimodal model registry |
| `infernix/multimodal/universal.py` | Universal model runner |
| `infernix/api/server.py` | FastAPI server |
| `infernix/cli/main.py` | Click CLI |
| `infernix/core/config.py` | TOML configuration |
| `infernix/core/types.py` | Core data types |
| `infernix/model_manager/manager.py` | Model pull/list/remove |
| `infernix/scheduler/scheduler.py` | Request scheduling |
| `infernix/planner/planner.py` | Execution planning |
| `tests/test_core.py` | Core unit tests |
| `tests/test_api.py` | API endpoint tests |
| `tests/test_sdk.py` | SDK tests |
| `configs/default.toml` | Default configuration |
| `graphify-out/graph.html` | Interactive knowledge graph |
| `graphify-out/graph.json` | GraphRAG-ready graph data |
