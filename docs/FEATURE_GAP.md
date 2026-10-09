# Feature gap: infernix vs 12 engines, plus a combined design

Date: 2026-10-09. Sources:
- Engines: `research/inference-engines/*` (llama.cpp, vLLM, SGLang, mini-sglang, FlashInfer, LightLLM, Strata, HyperQwen, colibri, ds4, FreeToken, ik_llama.cpp). Their READMEs and design docs were read for algorithms only; no code was copied.
- Formats: `research/compatbility_list.md`.
- Architectures: `model_arches.json`, already reduced in `docs/arch_coverage.md`.

Nothing in this file is a measured claim unless it names a run.

---

## 1. What each engine is best at, and where it falls short

| Engine | Strength worth taking | Weakness to avoid |
|---|---|---|
| llama.cpp | Widest hardware and quant coverage (every GGUF type, CPU/CUDA/Metal/Vulkan/ROCm). GBNF grammars, server slots, embeddings and rerank endpoints, multimodal, MTP. | Single-sequence-first design. Server batching is slot-based, not paged. Prefix reuse is per slot, not shared. |
| vLLM | PagedAttention, continuous batching, chunked prefill, automatic prefix caching, CUDA graphs. Almost every HF quant (GPTQ/AWQ/compressed-tensors/FP8/NVFP4). Speculative decoding (n-gram, suffix, EAGLE, MTP, DFlash). Multi-LoRA, structured output, tool and reasoning parsers, P/D disaggregation. | Heavy Python stack with slow cold start. GGUF is second-class. Poor on a single 8–16 GB consumer card. No CPU expert offload. |
| SGLang | RadixAttention (shared prefix tree), HiCache (GPU→host→disk KV tiers), a separate checkpoint pool for Mamba/linear-attention state, overlap scheduling, deterministic mode, piecewise CUDA graphs. | Same datacenter bias as vLLM. Complex. |
| mini-sglang | The same core (radix + chunked prefill + overlap) in a small codebase. Best reference for porting the scheduler. | Few models and features. |
| FlashInfer | Paged and ragged attention kernels, cascade attention (shared-prefix attention computed once), POD (prefill+decode in one kernel), sorting-free top-p/top-k sampling. | A kernel library, not an engine. |
| LightLLM | Token-level KV (page = 1), Pre³ constrained decoding, a past–future scheduler that admits requests by predicted output length. | Narrow model set. |
| Strata | VRAM expert cache plus CPU in-place experts. Resident-window KV streaming, K8V4/Hadamard q4 KV. Auto prefill chunking and expert streaming, conversation checkpoints, session files, an adaptive expert tier with a learned profile. Low-RAM mmap modes, elastic VRAM with idle unload. Prometheus metrics, Responses API, MCP. | Qwen-MoE centric. |
| HyperQwen | int8 embed/lm_head, fp16 recurrent state, W4A8 int8 GEMMs. Draft vocab from model output, split-KV verify attention, sort-free top-k, context-lookup drafting with a long verify block, a prefix cache that handles hybrid layers. | Single model family. |
| colibri | Disk-streamed experts, a cache that learns, router-lookahead prefetch, O_DIRECT reads across several SSDs. `plan`/`tune` with byte-drift gating, persistent KV, graceful degradation (DEGRADE_ZERO). | Throughput is bounded by the SSD. |
| ds4 | Disk KV cache, batched sessions, MTP with adaptive depth, exact (distribution-preserving) sampling under speculation, tool-call replay, RDMA tensor parallelism. | DeepSeek-specific. |
| FreeToken | Bandwidth-adaptive CPU/GPU MoE split (q* policy from a measured `bench bw`), live pool resizing, its own weight format, semantic-anchor checkpoints, double-buffered prefill. | Young; few models. |
| ik_llama.cpp | Better low-bit quants (IQ2_K…IQ6_K, `_R4` row-interleaved), fused MoE kernels, strong CPU paths. | Forked GGUF types that upstream readers reject. |

## 2. Where infernix stands

### Already at or ahead of the field
- **MoE on a consumer card.** GPU expert cache, CPU experts, joint VRAM budgeting of KV against the expert pool, and `--mtp-shared` (GPU/CPU split MTP). Comparable to Strata and FreeToken.
- **KV eviction.** OpusEdge: per-layer residency tables, an int4 ghost tier, a decayed heavy-hitter score, the MTP lookahead oracle, and layer profiles. No other engine here combines all four.
- **Radix prefix cache with recurrent checkpoints** for hybrid models. Same idea as SGLang radix plus its mamba checkpoint pool, at page size 1.
- **One shared flag pool** across run/serve/bench, and real token streaming.

### Gaps, ranked by impact for homelab → datacenter use

| # | Gap | Who does it well | Why it matters |
|---|---|---|---|
| G1 | **Continuous batching / multi-sequence serve.** Serve runs one sequence at a time. | vLLM, SGLang, mini-sglang | The largest throughput gap. Every multi-user or agent setup queues. |
| G2 | **Native GPU kernels for every GGUF type** (see §4). | llama.cpp, ik_llama.cpp | Today Q2_K/Q3_K/Q5_K/Q4_0/Q4_1/Q5_1/IQ2_XS get re-quantized to Q5_0 at load, and other IQ FFN types fall back to F32. A Q2_K or IQ file loses its size advantage. |
| G3 | **Encoder / embedding models** (BERT family, ModernBERT, nomic, Qwen3-embedding pooling) and `/v1/embeddings` + rerank. | llama.cpp, vLLM | About 228k Hub models; essential for self-hosted RAG. |
| G4 | **HF safetensors quant formats**: GPTQ, AWQ, compressed-tensors, FP8. | vLLM, SGLang | Most quantized checkpoints outside GGUF. |
| G5 | **Structured output** (JSON schema / GBNF, constrained decoding). | llama.cpp, vLLM, LightLLM | Tool calling and agents depend on it. |
| G6 | **Hierarchical KV** (host RAM and disk tier under radix), session save/restore. | SGLang HiCache, ds4, Strata, colibri | Long agent sessions survive restarts and VRAM pressure. |
| G7 | **More speculative modes**: n-gram/prompt lookup, suffix trees, EAGLE heads, adaptive depth. | vLLM, HyperQwen, ds4 | Free speedup on code and RAG, where output copies input. |
| G8 | **CUDA graphs for decode** across all paths, plus overlap scheduling. | vLLM, SGLang | Launch overhead dominates small models. |
| G9 | **Operations**: Prometheus metrics, idle unload, elastic VRAM, multi-model routing. | Strata, llama.cpp | Required for a "finished product". |
| G10 | **Multi-LoRA**, multimodal, tensor/pipeline parallelism. | vLLM, llama.cpp, ds4 | Later; datacenter tier. |

## 3. The combined design ("apple approach")

Rule: take each engine's best mechanism, then fix the weakness that engine has in our setting. Each subsection follows **take → problem → solution**.

### 3.1 Two run modes, picked from the hardware: throughput vs constrained
- **Take:** continuous batching, chunked prefill and overlap scheduling (SGLang); the past-future admission rule (LightLLM); the expert cache, CPU experts and bandwidth split (Strata, FreeToken, ours).
- **Problem:** batching and expert offload pull against each other. A batch of B sequences routes to up to B x top-k distinct experts per layer, so on a card where experts live in RAM, a bigger batch multiplies PCIe traffic instead of amortising it.
- **Solution (decided 2026-10-09):** keep them as separate modes rather than one compromise scheduler.
  - **Throughput mode** (good hardware: the whole model, experts included, fits in VRAM). Continuous batching with chunked prefill. Dense and MoE models are both batched; experts run as grouped GEMMs.
  - **Constrained mode** (experts do not fit). Single-sequence decode with every MoE expert optimisation we have: the GPU expert cache, CPU experts, `--mtp-shared`, the joint KV/expert VRAM budget and `--expert-q4k`.
  - The mode is chosen automatically at load from the VRAM plan, and a shared-pool flag can override it.
  - Constrained mode may still batch up to a small cap. That cap is applied only while measured tokens/s rises, which is the FreeToken q* rule.

### 3.2 KV: prefix cache or OpusEdge, chosen by the user
- **Take:** the radix tree we already have (SGLang); HiCache tiers (SGLang); disk KV (ds4/colibri); OpusEdge eviction (ours).
- **Problem:** radix assumes KV is exact and immutable, while OpusEdge evicts tokens and demotes them to int4. Combined, a cached prefix could be reused after some of its tokens were dropped.
- **Solution (decided 2026-10-09):** the two are **alternative user options**, not layered.
  - **Prefix cache** (default for serving and agents) reuses shared prompts.
  - **OpusEdge** (`--kv-cache opusedge`) gives long single contexts in little VRAM.
  - Selecting one turns the other off for that model, so the conflict above cannot happen.
  - HiCache-style host/disk tiers apply to the prefix-cache mode. OpusEdge keeps its own ghost tier.

### 3.3 Weights: per-tensor format as the unit
- **Take:** llama.cpp's full GGUF ladder, ik_llama.cpp's `_R4` interleaving, vLLM's HF quant loaders, HyperQwen's int8 embed/lm_head.
- **Problem:** every engine decides support per file. Unsloth UD and mixed GGUFs put five types in one model, so "this file is IQ2_XS" is never true.
- **Solution:**
  - Every weight is a `(tensor, QuantFormat, layout)` triple.
  - A **kernel dispatch registry** (the existing `KernelDispatch`) answers "native GEMV? native GEMM? fused MoE?" per format.
  - The loader picks, per tensor, the cheapest path that keeps the bits:
    1. a native kernel;
    2. if none exists, a **lossless or upward** repack (for example IQ→Q4_K only when it is not larger and PPL is checked);
    3. F16 only as a last resort.
  - The loader logs one line per format with its count and chosen path, so silent F32 fallback cannot happen.
  - HF GPTQ/AWQ/compressed-tensors map onto the same formats. GPTQ/AWQ int4 with group 128 is close to Q4_0/Q4_1 with zero points, so one W4 GEMV with group scale and zero point covers both.

### 3.4 MoE: Strata cache + colibri prefetch + FreeToken split
- **Take:** Strata's VRAM expert cache with a learned profile; colibri's router-lookahead prefetch and SSD streaming; FreeToken's live CPU/GPU split.
- **Problem:**
  - Each engine tunes one tier (VRAM, RAM, or SSD) and assumes the model fits in the next tier down.
  - Static splits go stale when context grows and KV takes VRAM.
- **Solution:**
  - A three-tier expert residency: VRAM, then RAM, then SSD (O_DIRECT, several disks).
  - Promotion is driven by router-lookahead prefetch (layer L+1 router run on layer L's hidden state).
  - The joint VRAM budgeter (already in place for KV vs experts) is re-solved when KV grows, shrinking the expert pool live rather than failing.

### 3.5 Speculation: one verifier, many drafters
- **Take:** MTP (ours, ds4 adaptive depth); n-gram/prompt lookup (vLLM, HyperQwen); suffix trees (vLLM); EAGLE (vLLM/SGLang); exact sampling (ds4).
- **Problem:** each engine hard-wires one drafter. The best drafter changes per request: prompt lookup wins on code edits, MTP wins on free text.
- **Solution:**
  - Drafters share one tree-verify path.
  - A per-request bandit picks the drafter and the depth from the running acceptance rate.
  - Verification uses exact rejection sampling, so output distribution is unchanged.

### 3.6 API and operations: llama.cpp surface + Strata ops
- Endpoints: OpenAI chat/completions/embeddings/rerank and Responses, Anthropic, Ollama.
- GBNF and JSON-schema constrained decoding, using a token-mask cache in the style of Pre³ / xgrammar.
- Prometheus `/metrics`, idle unload, `inx plan`/`inx tune` (colibri) that writes a validated flag set.
- All of it lives in the shared flag pool.

## 4. Model format gap vs `research/compatbility_list.md`

Legend:
- **N** native GPU kernel
- **R** loads, but is re-quantized at load (bits change)
- **F** loads, but falls back to F32/F16 (VRAM blow-up)
- **—** not readable

### GGUF types

| Type | Reader | Dense GPU | MoE-expert GPU | List tier | Action |
|---|---|---|---|---|---|
| F32 / F16 / BF16 | ✓ | N | N | 0 | — |
| Q8_0 | ✓ | N | N | 0 | — |
| Q4_K | ✓ | N | N | 0 | — |
| Q6_K | ✓ | N | N | 0 | — |
| Q5_0 | ✓ | N | N | 0 | — |
| Q5_K, Q4_0, Q4_1, Q5_1 | ✓ | R → Q5_0 | N | 0 | Native dense GEMV (same block math the expert path already has) |
| Q2_K, Q3_K | ✓ | R → Q5_0 | N | 0 | Native dense GEMV. Today a 2.6 bpw file costs 5.5 bpw in VRAM. |
| IQ2_XS | ✓ | R → Q5_0 | N | 0 | Native dense GEMV |
| IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ4_NL, IQ4_XS | ✓ | dispatch-dependent | **F** | 0 | Native codebook GEMV for each. IQ4_XS/IQ4_NL first: they are the common UD types. |
| IQ1_M | — | — | — | 0 | Add type 29 and its kernel |
| TQ1_0 / TQ2_0 (ternary) | — | — | — | 2 | Add types; ternary GEMV |
| MXFP4 | — | — | — | 1 | Add type. gpt-oss ships in it. |
| NVFP4 | — | — | — | 1 | Add type; dequant kernel first, Blackwell FP4 MMA later |
| ik types (IQ2_K…IQ6_K, `_R4`) | — | — | — | 2 | After upstream types |

Notes on the table:
- "Dense GPU" is from `detect_ffn_format` and the compatibility check in `llama_cuda.rs`.
- "dispatch-dependent" means the dense dispatcher maps these formats, but `KernelDispatch` decides at run time whether a native kernel exists. A per-format load log (§3.3) will settle each cell.

### Containers and HF quant schemes

| Item | State | List tier | Action |
|---|---|---|---|
| safetensors F32/F16/BF16 | reader exists (`infernix-model/src/safetensors.rs`, `llama_safetensors.rs`) | 0 | Verify end to end on one llama-family model |
| safetensors FP8 (E4M3, per-tensor/channel scale) | the reader's dtype enum has no F8 entry; the core `DType::F8E4M3` and `gemv_fp8.cu` exist | 0 | Wire F8 into the reader, then into dispatch |
| GPTQ / AWQ / compressed-tensors (`quantization_config`) | not handled (no match in the source) | 1 | One W4 group GEMV with zero points (§3.3); read `g_idx` act-order |
| bitsandbytes NF4 | — | 2 | NF4 is a 16-entry codebook, like IQ4_NL. Reuse that kernel. |
| EXL2 / EXL3 | — | 2 | Later |
| ONNX / TensorRT / CoreML / AQLM / QuIP# | — | 3 | Out of scope for now |

## 5. Architecture coverage plan

`docs/arch_coverage.md` already maps every HF `model_type` to its GGUF arch and status: 184 text-gen/embedding architectures covering 894,925 Hub models. The largest unserved groups:

| Group | Hub models (approx.) | Archs | Missing primitive | Port source (algorithm only) |
|---|---:|---|---|---|
| BERT-family encoders | ~200k | bert, distilbert, roberta, xlm-roberta, camembert, nomic_bert, modernbert, eurobert | Bidirectional attention, LayerNorm, absolute/ALiBi/RoPE positions, pooling (CLS/mean/last), `/v1/embeddings` | llama.cpp `bert`/`modern-bert` graphs; vLLM pooling models |
| LayerNorm decoders | ~25k | gpt_neox, stablelm, phi, falcon, bloom (+ALiBi), cohere/cohere2, nemotron (squared ReLU) | LayerNorm and parallel attention/FFN in the dense path | llama.cpp `models/*.cpp` |
| Gemma 3/4 family | ~24k | gemma3, gemma3_text, gemma4, gemma3n | Validation only: SWA pattern, dual RoPE bases, QK-norm | llama.cpp gemma3 |
| MLA | ~3k | deepseek_v2/v3/v32, glm4_moe_lite, glm_moe_dsa | Latent KV attention, absorbed weights | vLLM/SGLang MLA; llama.cpp deepseek2 |
| MoE variants | ~4.5k | qwen2_moe and glm4_moe (shared experts, router bias), gpt_oss (SwiGLU-OAI + sinks + MXFP4), minimax_m2, dbrx | Shared experts, score bias, attention sinks | llama.cpp |
| SSM hybrids | ~4k | lfm2, lfm2_moe, nemotron_h, granitemoehybrid, jamba | Short conv / Mamba2 layers in the hybrid path we already run for Qwen3.5 | llama.cpp, SGLang mamba pool |
| NoPE layers | ~0.5k | llama4, exaone4 | Per-layer RoPE skip | llama.cpp |
| Seq2seq | ~70k | t5, mt5, bart, marian, … | Encoder-decoder with cross-attention | Phase 9; last |

Per the "universal, not arch-specific" rule, each row is one **shared primitive** added to the generic path. It is not a per-model file. LayerNorm, shared experts and NoPE unlock their whole row at once.

## 6. Proposed order

Each step is verified before the next, against the numpy reference or a PPL run, with no unverified perf claims.

1. **Format correctness first (G2):**
   - Per-tensor format load log.
   - Native dense GEMV for Q5_K/Q4_0/Q4_1/Q5_1/Q2_K/Q3_K (expert kernels already exist).
   - Native IQ4_XS/IQ4_NL/IQ3_S/IQ2 codebook GEMV.
   - Add IQ1_M/MXFP4/TQ types to the reader.
2. **Generic-path primitives:** LayerNorm, shared experts + router bias, NoPE, attention sinks. This unlocks about 30k Hub models across 15+ archs.
3. **Encoder + pooling + `/v1/embeddings` + rerank (G3).** About 200k models.
4. **Throughput mode: continuous batching for hardware where the model fits (G1, §3.1).**
5. **HF quant loaders: FP8 safetensors, then GPTQ/AWQ/compressed-tensors (G4).**
6. **Constrained decoding (G5), drafter bandit with prompt lookup (G7), host/disk KV tiers (G6), metrics and ops (G9).**
7. **MLA, SSM hybrids, MXFP4/NVFP4 kernels, then seq2seq.**
