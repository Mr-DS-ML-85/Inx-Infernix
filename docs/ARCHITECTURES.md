[← README](../README.md)

# Architecture and supported models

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

**Coverage report:** [`docs/arch_coverage.md`](arch_coverage.md) — every
text-generation and embedding architecture in [`model_arches.json`](../model_arches.json)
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
