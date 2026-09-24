# Model-Architecture Port — llama.cpp → vLLM → sglang

Date: 2026-09-17. Sources: `research/inference-engines/{llama.cpp,vllm,sglang}`.

## What is now in the repo

**`crates/infernix-engine/src/arch_registry.rs`** — the exhaustive catalog, generated
directly from llama.cpp source:

| Source | Extracted |
|---|---|
| `llama.cpp/src/llama-arch.cpp` `LLM_ARCH_NAMES` | **151 GGUF arch names** (excl. clip/unknown) |
| `llama.cpp/src/llama-model.cpp::llama_model_rope_type` | per-arch **RoPE kind**: None / Norm / Neox / MRope / IMRope |
| `llama.cpp/src/models/*.cpp` (155 files) | per-arch **FeatureSet**: moe, mtp_nextn, ssm_linear, rwkv, mla, swa, indexer, partial_rope |
| support tier | T0 (runs today) / T1 (one primitive missing) / T2 (non-causal stacks) |
| vLLM `models/registry.py` (206 classes) | **70 HF-only arches** with no GGUF counterpart (`VLLM_ONLY_HF_ARCHES`) |

5 unit tests lock the catalog (`cargo test -p infernix-engine --lib arch_registry`).

## Current engine coverage (T0, ~85 arches)

`ArchVariant::from_arch` in `llama_cuda.rs` already handles:
- Dense llama-clones (~50): llama, qwen2/3, mistral, phi2/3, gemma, starcoder, internlm2, exaone, granite, jais, ernie4-5, nemotron, …
- MoE clones: mixtral-style (arctic, dbrx, dots1, hunyuan-moe, grovemoe, …) with softmax→top-k→renormalize
- Sigmoid-MoE: glm4-moe, cohere2moe, afmoe (gating func honored from GGUF)
- Hybrid SSM/attention: qwen35moe / qwen3next (GDN + DeltaNet, IM-RoPE, MTP NextN head)
- falcon-h1 (Mamba2 hybrid, un-rejected 2026-09-17 — see below)
- Gemma2/3/4: sandwich norms + softcaps + embed-scale + SWA
- DeepSeek 1–3.2: MoE + shared experts + MLA (mla.rs)
- Vision mRoPE: qwen2vl/3vl/3vlmoe

## Prefill-vs-decode divergence audit (2026-09-17)

Audited the generic path after the falcon-h1 fix: `forward()` (prefill)
and `forward_decode()` now run the **identical per-layer op sequence**
(rms-norm → qkv → rope → kv-store → attention → o-proj → mamba2 →
post-norm → ffn), including the Mamba2 mixer at both sites. The only
remaining divergence is *which kernel* computes kv_len (host arg in
prefill, pos_buf on-device in decode) — both derive pos+1. Bug class
closed structurally; the qwen35moe path was e2e-verified separately.

## Port backlog (T1 — by missing primitive)

| Primitive needed | Arches blocked | Reference file (llama.cpp/src/models/) |
|---|---|---|
| **RWKV token-shift / WKV7 kernels** | rwkv6, rwkv7, arwkv7, rwkv6qwen2 | rwkv6-base.cpp, rwkv7-base.cpp |
| **Mamba1-style scan** (dt via dt_rank projection, B/C via ssm_x) | mamba, mamba2(pure), jamba, nemotron-h(+moe), lfm2(+moe), granite-hybrid, plamo2, bailingmoe3, minimax-01, maple, delta-net-base, kimi-linear | mamba-base.cpp, mamba2.cpp |
| ~~falcon-h1~~ DONE 2026-09-17: Mamba2 chain (conv+scan+gate) validated 7/7 kernel suite; fixed missing gpu_mamba2 call in forward_decode + recurrent-state reset on rollback_to(0). | | |
| **MLA absorb (deepseek v3.2+/v4 DSA sparse attn + indexer)** | deepseek32(v4?), deepseek2ocr, glm-dsa, kimi-k3, deepseek4, dflash | deepseek32.cpp (713L), deepseek4.cpp (1502L) |
| **SWA (sliding-window attention) in decode path** | mistral3/4, cohere2, gemma SWA layers, granite-swa, spark2-5 | gemma2.cpp |
| **Sigmoid-MoE generalization** (already partly done) | bailingmoe3, hy-v3/v4, step35, minimax-m3 | hy-v3.cpp |
| **Squared-ReLU FFN / LayerNorm FFN / special activations** | dbrx (LayerNorm), openai-moe (SwiGLU-OAI), apertus, bitnet | — |
| **Embedding-only / encoder heads** | gemma-embedding, llama-embed, pangu-embed, paddleocr | bert.cpp, t5.cpp |

## vLLM-only (safetensors) backlog — 70 arches

`VLLM_ONLY_HF_ARCHES` in arch_registry.rs. Highest-value first:
1. **gpt-oss (GptOssForCausalLM)** — MoE + sinks, huge user base
2. **TeleChat2/3, TeleFLM** — simple llama clones, trivial port via llama_safetensors.rs
3. **MiniMax-M1/M2/M3, LongcatFlash** — hybrid linear attention
4. **Bamba, Zamba2** — Mamba-hybrid
5. **OPT, GPTBigCode, Persimmon, Solar** — legacy dense, easy
6. **Phi4MM/Phi4Flash/Phi4Multimodal** — multimodal
7. **Sarvam-MLA/MoE** — MLA variant

## T2 (separate stacks, later)

BERT-family encoders, T5 encoder-decoder, CLIP/wavtokenizer/vision towers, TTS heads.
These don't run through the causal LlamaGpuModel path at all.

## How to wire an arch from this catalog

1. GGUF model drops with `general.architecture = X`
2. `arch_registry::lookup("X")` → RopeKind + FeatureSet + tier
3. If T0: `ArchVariant::from_arch` match arm sets flags (see existing arms)
4. If T1: implement the missing primitive (table above), flip tier to T0, add test
5. Every arch gets: loader arm + forward verification against llama.cpp's
   `models/<name>.cpp` as the ground-truth reference
