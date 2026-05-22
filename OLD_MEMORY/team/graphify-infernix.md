---
name: Infernix Knowledge Graph
description: Full knowledge graph of the Infernix project — 1106 nodes, 2034 edges, 62 communities, god nodes, paths between subsystems
type: project
---

## Graph Summary

Generated 2026-05-17 via /graphify on `C:\Users\Irfan\infernix`.
- **1106 nodes, 2034 edges, 62 communities**
- **Corpus**: 84 files · ~40,305 words (78 code, 6 docs)
- **Token reduction**: 5.8x fewer tokens per query vs naive context

## God Nodes (highest connectivity)

| Node | File | Role |
|------|------|------|
| InfernixEngine | engine.py | Central orchestrator — all subsystems flow through it |
| RequestContext | core/types.py | Input type for every generation request |
| ModelSpec | core/types.py | Model metadata (params, layers, context, quant) |
| InfernixConfig | core/config.py | TOML config with 10 sections |
| EngineBuilder | sdk/builder.py | Fluent API for constructing InfernixEngine |
| MoEStackableCompressor | quantization/moe_stackable.py | Expert-aware KV cache compression |
| TokenOutput | core/types.py | Per-token streaming output type |
| MultimodalRegistry | multimodal/registry.py | OCR, image, video, TTS, music, STT dispatch |
| QuantFormat | core/types.py | Enum: fp16, int8, int4, turboquant, gguf |
| GenerationResult | core/types.py | Non-streaming generation result |

## Key Subsystem Paths

### User Request → Token Generation (full path)
```
API (/v1/chat/completions)
  → InfernixEngine.generate()
    → Scheduler.submit() — queue + batch formation
    → ExecutionPlanner.plan() — select backend, devices, quant
    → Backend.load_model() — load via turbo/lite/hybrid/OV/distributed/MLX
    → Backend.stream_tokens() — generate tokens
      → KVCache — prefix caching, LRU eviction
      → TurboQuant — compress KV to 3.5 bits
      → MoEStackable — expert-aware compression (MoE models only)
    → TokenOutput — per-token yield to client
```

### TurboQuant Compression Pipeline
```
TurboQuantCompressor.compress_kv()
  → Stage 1: PolarQuant — rotate + quantize to 2-3 bit integers
  → Stage 2: QJL — 1-bit sign correction on residual
  → Result: 3.5 bits per KV element (down from 16)
  → 4.6x compression ratio at negligible quality loss
```

### MoE Stackable (stacks on TurboQuant)
```
MoEStackableCompressor.compress_layer_kv()
  → Track active experts per token
  → Compress KV only for active experts
  → Cache shared experts separately (reuse across requests)
  → LRU eviction when cache full
  → Combined: TurboQuant_ratio × sparsity_ratio (e.g. 4.5x × 32x = 144x for DeepSeek V3)
```

### DFlash Speculative Decoding
```
SpeculativeDecoder.generate()
  → Draft: DFlashDrafter.draft_block() — block diffusion draft
  → Verify: _verify_candidates() — target model checks draft tokens
  → Accept/Reject — acceptance_threshold=0.1
  → Fallback: single-token generation on failure
```

### Backend Selection Logic
```
ExecutionPlanner.plan():
  if openvino_enabled → OpenVINO
  if distributed or multi-GPU → Distributed
  if model_size > gpu_vram × 0.9 → Hybrid (CPU+GPU split)
  if cuda_available → Turbo (vLLM/transformers)
  else → Lite (llama.cpp/transformers CPU)
```

### API Compatibility Layers
```
OpenAI:    POST /v1/chat/completions, /v1/completions, /v1/embeddings
Ollama:    POST /api/chat, /api/generate, GET /api/tags
Anthropic: POST /v1/messages
```

## Surprising Cross-Community Connections

1. **OLLM ↔ TurboQuant** — SSD offloading and KV compression solve VRAM limits from different angles, share `kv_cache` concept
2. **DFlash ↔ Execution Planner** — Speculative decoding and backend selection never coordinate
3. **Plugin System ↔ Backend Base** — Both define extension points with different registration patterns
4. **SDK Client ↔ API Server** — Mirror types defined independently
5. **Web Terminal ↔ Agent System** — Tool and orchestrator wiring is implicit

## Suggested Exploration Questions

1. How does the Execution Planner select between Turbo, Hybrid, and Lite backends?
2. What happens to the KV cache when TurboQuant + MoE Stackable are both enabled?
3. How does DFlash speculative decoding interact with the existing scheduler?
4. What is the path from a user request to token generation across all subsystems?
5. How does OLLM decide which layers to offload to SSD?

## Known Errors & Platform Issues

### Windows-only Issues
| Issue | Library | Impact |
|-------|---------|--------|
| `triton` not available | flash-linear-attention, causal-conv1d | Qwen3.5 fast path disabled — falls back to torch implementation |
| `fla` blocked at import | flash-linear-attention | Gated Delta Network layers use standard torch attention |
| `causal-conv1d` build fails | causal-conv1d | Python 3.13 + Windows = `bare_metal_version` NameError |
| `torch_dtype` deprecation warning | transformers 5.8.1 | Harmless, suppressed in CLI |
| `torchvision` version mismatch | torchvision | Fixed by installing `torchvision-0.21.0+cu124` matching torch 2.6.0+cu124 |

### Linux-only Libraries (not on Windows)
| Library | Purpose | Status on Windows |
|---------|---------|-------------------|
| `triton` | GPU kernel compilation (flash attention, linear attention) | Not available — no Windows build |
| `causal-conv1d` | Fast causal convolution for Mamba/SSM models | Build fails on Windows (no CUDA toolkit detection) |
| `flash-attn` | FlashAttention-2/3 GPU kernels | Not available — requires Linux + CUDA toolkit |
| `flash-linear-attention` | Fast linear attention kernels (Gated Delta Networks) | Imports fail because it depends on triton |

### Current Workarounds
- `model_utils.py` blocks `fla` and `triton` imports on Windows so Qwen3.5 loads via standard torch path
- Warning filters suppress `torch_dtype` deprecation in CLI (`serve` and `run` commands)
- `torch` installed as CUDA version (`2.6.0+cu124`) for RTX 4060 GPU support

### Backend Bugs Found & Fixed
| Bug | File | Fix |
|-----|------|-----|
| `_build_prompt` hardcoded `<\|role\|>` template | All 6 backends | Uses `tokenizer.apply_chat_template()` now |
| Hybrid `total_mem` (wrong attr) | hybrid/backend.py | Changed to `total_memory` |
| TurboQuant shape mismatch on multi-dim KV | quantization/quantization.py | Reshape scale/zero_point to prefix shape |
| MoE compresses identical data per expert | quantization/moe_stackable.py | Compress once, share across experts |
| DFlash acceptance threshold=0.0 | speculative/dflash.py | Changed to 0.1, proper rejection logic |
| DFlash not integrated in engine | engine.py | Wired into engine with fallback |
| OLLM init in dead code | engine.py | Moved out of unreachable property |
| Nested config not merged | model_manager/manager.py | Merges text_config/vision_config into top level |
| /v1/pull and DELETE exposed via API | api/server.py | Removed — CLI-only for security |

## Thin Communities (12, omitted from report)

| Community | Nodes | Content |
|-----------|-------|---------|
| 50 | 2 | Cache package init + re-exports |
| 51 | 2 | Core runtime abstractions init |
| 52 | 2 | Main package init |
| 53 | 2 | Logging package init + re-exports |
| 54 | 1 | curl_examples.sh |
| 55 | 1 | Generic __init__.py |
| 56 | 1 | HTML tag stripping utility |
| 57 | 1 | HTML to markdown converter |
| 58 | 1 | GPU Manager |
| 59 | 1 | Plugin System |
| 60 | 1 | TOML Configuration |
| 61 | 1 | Distributed Configuration |

These are isolated nodes — either single-file modules or utility functions with no cross-references.

## Files

- `graphify-out/graph.html` — interactive visualization (open in browser)
- `graphify-out/graph.json` — raw graph data (GraphRAG-ready)
- `graphify-out/GRAPH_REPORT.md` — full audit report
