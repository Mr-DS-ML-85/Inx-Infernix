# Feature gap: infernix vs 12 engines, plus a combined design

Date: 2026-10-09 (updated after the third fix pass). Sources:
- Engines: `research/inference-engines/*`: llama.cpp, the llama-cpp-fable fork,
  vLLM, SGLang, mini-sglang, FlashInfer, LightLLM, Strata, HyperQwen, colibri,
  ds4 and FreeToken. Read for algorithms only; no code was copied.
- Formats: `research/compatbility_list.md`.
- Architectures: `model_arches.json`, already reduced in `docs/arch_coverage.md`.
- Spec: `UAIA_SPECIFICATION.md` (this repo is its reference implementation).

Nothing here is a measured claim unless it names a run. PPL figures use
`inx perplexity <model> -f ~/infernix-logs/ppl/corpus.txt -c 2048` (1,023 tokens),
measured after the LM-head fix of 2026-10-09 (see `KNOWN_ISSUES.md` item 11).

---

## 1. What each engine is best at, and where it falls short

| Engine | Size, language | Strength worth taking | Weakness to avoid |
|---|---|---|---|
| llama.cpp | ~880k lines, C++/CUDA | Every GGUF type, every backend (CUDA/Metal/Vulkan/ROCm/CPU). GBNF, server slots, embeddings/rerank, multimodal, MTP. | Single-sequence first; slot batching, not paged; per-slot prefix reuse. |
| llama-cpp-fable (thecodacus fork) | llama.cpp + ~30 commits | **TurboQuant KV** (turbo2/3/4: Walsh–Hadamard rotation + Lloyd–Max codebook, Q pre-rotated, output inverse-rotated) with a fused MMA FA decode; **MoE expert cache** (hot experts in VRAM, cold on CPU, computed concurrently); pinned mmap weights; overlapped expert uploads; qwen4exp MTP head. | Fork-only GGUF types; KV needs 128-aligned heads. |
| vLLM | ~1.4M lines, Python | PagedAttention, continuous batching, chunked prefill, APC, CUDA graphs, every HF quant, many drafters (`v1/spec_decode/`: n-gram via KMP over the reversed context, suffix trees, EAGLE, Medusa, DFlash), structured output via xgrammar/outlines/guidance bitmasks with rollback. | Python stack, slow cold start, GGUF second-class, weak on 8–16 GB cards, no CPU expert offload. |
| SGLang | ~1.9M lines, Python + Rust router | RadixAttention, HiCache (GPU → host → disk), Mamba/SWA state pools (`mem_cache/`), overlap scheduling, deterministic mode, piecewise CUDA graphs. | Datacenter bias, complexity. |
| mini-sglang | ~8k lines, Python | The SGLang core, readable: prefill-first scheduler with a per-step token budget, chunked requests re-queued, worst-case output reservation (no preemption), radix match + lock at admission, overlap loop (schedule batch N+1 while N's tokens are processed). | Few models. |
| FlashInfer | ~7.7M lines, CUDA/Python | Paged and ragged attention, cascade attention (shared prefix once), POD prefill+decode, sorting-free top-p/top-k sampling. | Kernel library, not an engine. |
| LightLLM | ~120k lines, Python | Token-level KV; **past–future admission**: sort running requests by remaining output, peak = max_i(rem_i·i + Σ len[0..i]), remaining estimated from an EMA of real output lengths (max_tokens only when busy). Admits more than worst-case reservation, still no preemption. | Narrow model set. |
| Strata | ~300k lines, C++/CUDA/SYCL | VRAM expert cache + CPU in-place experts; KV streaming with a resident window; **q4_0 KV with Hadamard rotation** and **K8V4** (int8 K + rotated int4 V; better than 4-bit KV on long documents); conversation checkpoints; Prometheus; Responses API; MCP. | Qwen-MoE centric. |
| HyperQwen | ~13k lines, Python | int8 embed/lm_head, fp16 recurrent state, W4A8, model-output draft vocab, split-KV verify attention, context-lookup drafting with long verify blocks, hybrid-layer prefix cache. | Single family. |
| colibri | ~220k lines, C/Python | Disk-streamed experts, learned cache, `PILOT` router-lookahead prefetch, **cache-aware routing** (`CACHE_ROUTE`, arXiv 2412.00099: keep true top-J, fill ranks J..K with resident experts inside top-M, report agreement/KL), `plan`/`tune` with byte-drift gating. | SSD-bound. |
| ds4 | ~320k lines, C/CUDA | Disk KV store, batched sessions, MTP with adaptive depth, exact (distribution-preserving) speculative sampling, tool replay, RDMA TP, SSD streaming. | DeepSeek-specific. |
| FreeToken | ~110k lines, Python/Triton | Bandwidth-adaptive hybrid MoE decode: GPU computes hits + ≤K freshly fetched experts while the CPU computes the overflow misses (`layers/moe.py::_decode_hybrid`, capture-safe), `ft bench bw` to choose the split; double-buffered layer streaming for prefill. | Young. |

## 2. Where infernix stands

### At or ahead of the field
- **MoE on a consumer card**: GPU expert cache, CPU experts, joint KV/expert
  VRAM budget, router-lookahead prefetch, `--defer-misses`, `--mtp-shared`.
- **KV eviction**: OpusEdge (per-layer residency, int4 ghost tier, heavy hitters,
  MTP oracle, layer profiles). The ghost tier is now visible to prefill too.
- **Radix prefix cache with recurrent checkpoints** for hybrid models.
- **Weight formats**: every GGML type runs on the GPU in its own bits (new this pass).
- **KV quantization**: int8, `k8v4` (new) and rotated, group-scaled int4.
- **One shared flag pool** across run/serve/bench; real streaming.

### Gaps, ranked by impact (status after this pass)

| # | Gap | Status | Who does it well |
|---|---|---|---|
| G1 | Continuous batching / multi-sequence serve | Open | vLLM, SGLang, mini-sglang, LightLLM |
| G2 | GPU kernels for every GGUF type | **Done**: dp4a decode for every non-mmvq type, dense and MoE experts | llama.cpp |
| G3 | Encoders / embeddings / rerank | Open | llama.cpp, vLLM |
| G4 | HF safetensors quants (GPTQ/AWQ/FP8) | Open | vLLM, SGLang |
| G5 | Structured output | Open (GBNF flags exist, no token-mask engine) | vLLM (xgrammar), LightLLM |
| G6 | Host/disk KV tiers, sessions | Open | SGLang HiCache, ds4, Strata |
| G7 | More drafters (n-gram, suffix, EAGLE) | Open | vLLM, HyperQwen, ds4 |
| G8 | CUDA graphs on every path | Partial | vLLM, SGLang |
| G9 | Metrics, idle unload, multi-model | Open | Strata, llama.cpp |
| G10 | LoRA, multimodal, TP/PP | Open | vLLM, llama.cpp, ds4 |
| G11 | 4-bit KV that survives Qwen keys | **Done**: int4 = KIVI keys + rotated int4 values (Qwen2.5-0.5B 32.56 vs f16 32.96) | KIVI, fork TurboQuant, Strata |
| G12 | Looped layers (`num_loops`) | **Done** (Nanbeige 4.2 matches the numpy reference) | llama.cpp |
| G13 | Long-context decode attention | **Done**: split-K (flash-decoding) + warp-cooperative int4/k8v4; f16/int8 per-lane kernels remain | llama.cpp fattn-vec, FlashDecoding |
| G14 | Quantized-KV prefill | **Improved**: batched chunker with per-column quantized attention (2-3× f16); a tiled quantized prefill attention is next | llama.cpp fattn |

## 3. The combined design ("apple approach")

Rule: take each engine's best mechanism, then fix the weakness that engine has in
our setting. Each subsection follows **take → problem → solution**.

### 3.1 Two run modes: throughput vs constrained (decided 2026-10-09)
- **Take:** mini-sglang's prefill-first, token-budgeted scheduler with chunked
  requests and the overlap loop; LightLLM's past–future admission; Strata,
  FreeToken and fork expert caches for the constrained side.
- **Problem:** a batch of B sequences routes to up to B×top-k distinct experts, so
  batching multiplies PCIe traffic when experts live in RAM.
- **Solution:**
  - **Throughput mode** (the whole model fits in VRAM): continuous batching.
    Admission uses LightLLM's peak formula over the paged pool, with EMA output
    lengths, so no preemption is needed. Experts run as grouped GEMMs.
  - **Constrained mode** (experts do not fit): single-sequence decode with the
    expert cache, CPU experts, `--defer-misses`, `--mtp-shared`.
  - The mode comes from the load-time VRAM plan; a flag can override it.

### 3.2 KV: prefix cache or OpusEdge, chosen by the user (decided 2026-10-09)
- **Done:** OpusEdge and the prefix/radix cache are exclusive; with
  `--kv-cache opusedge` prefix reuse is off.
- **Next:** HiCache-style host/disk tiers under the prefix cache; OpusEdge keeps
  its own ghost tier.

### 3.3 KV precision: rotate, then quantize (new this pass)
- **Take:** the fork's TurboQuant rotation, Strata's q4_0 groups and K8V4.
- **Problem:** Qwen keys carry a large constant bias in a few channels; per-head
  int4 either keeps the bias and loses everything else, or (rotated) smears it
  into noise. Measured: Qwen2.5-0.5B int4 PPL 195.7 vs 32.96 f16.
- **Solution:** int4 = 32-value groups + a randomized Hadamard rotation (inside
  the store and attention kernels, Q rotated, output inverse-rotated); `k8v4` =
  int8 keys + rotated int4 values for key-sensitive models (33.64 = int8).
- **Then (2026-10-10):** int4 keys are quantized per channel over 32-token groups
  (KIVI) with an f16 ring for the open group; the bias channels get their own
  scale/min, so Qwen2.5-0.5B int4 is 32.56. Values stay rotated int4.

### 3.4 Weights: per-tensor format as the unit (implemented)
- Every weight is a `(tensor, format)` pair; the loader logs one `[weights]` line
  per GGUF type and path. Formats with a native mmvq kernel use it; every other
  type stays in its GGUF bytes and is decoded in-kernel (`gemv_dq_f32_<fmt>` for
  decode, the f16 tensor-core prefill GEMM for prompts). Correctness for all 25
  types is pinned to gguf-py.
- **Done:** dp4a decode for every non-mmvq type (`gemv_dq8_f32_<fmt>`: each
  32-weight group unpacked to int8 codes plus per-16 (d, m), dotted with the
  pre-quantized Q8_1 activations). IQ2_XS 33 → 175 GB/s, IQ4_XS 137 → 267,
  Q4_0 172 → 385; MoE experts use the expert-indexed twin.
- **Next:** GPTQ/AWQ as one W4 group GEMV with zero points.

### 3.5 MoE: three tiers, cache-aware routing as an opt-in
- **Take:** Strata VRAM cache, colibri PILOT prefetch and CACHE_ROUTE, FreeToken's
  concurrent CPU/GPU split, the fork's hot/cold overlap.
- **Problem:** Ornith on 8 GB still misses ~30% of experts.
- **Solution:** VRAM → RAM → SSD residency with router-lookahead promotion;
  `--defer-misses` already overlaps CPU misses with GPU hits. Add colibri's
  cache-aware routing as an explicit, measured, off-by-default flag that
  reports agreement and KL against true top-K.

### 3.6 Speculation: one verifier, many drafters
- Drafters share one verify path: MTP (have), vLLM's KMP n-gram/prompt lookup
  (a few dozen lines, no model), suffix trees, EAGLE. A per-request bandit picks
  drafter and depth from acceptance; verification uses exact rejection sampling
  (ds4) so the output distribution is unchanged.

### 3.7 API and operations
- OpenAI chat/completions/embeddings/rerank/Responses, Anthropic, Ollama.
  Constrained decoding through a token bitmask with rollback (xgrammar model).
  Prometheus `/metrics`, idle unload, `inx plan`/`inx tune`.

## 4. Model format status vs `research/compatbility_list.md`

Legend: **N** native kernel · **D** kept in its bits, decoded in-kernel (`ggml_quant`) · **—** not readable.

### GGUF types

| Type | Reader | Dense GPU | MoE-expert GPU | List tier |
|---|---|---|---|---|
| F32 / F16 / BF16 | ✓ | N (F16/BF16 widened to F32) | — | 0 |
| Q8_0, Q4_K, Q6_K, Q5_0 | ✓ | N (mmvq) | N (Q4_K, Q6_K) | 0 |
| Q5_K, Q4_0, Q4_1, Q5_1, Q2_K, Q3_K | ✓ | D (dp4a) | D (dp4a) | 0 |
| IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S, IQ4_NL, IQ4_XS | ✓ | D (dp4a) | D (dp4a) | 0 |
| IQ1_M | ✓ | D (dp4a) | D (dp4a) | 0 |
| TQ1_0 / TQ2_0 | ✓ | D (dp4a) | D (dp4a) | 2 |
| MXFP4 | ✓ | D (dp4a) | D (dp4a) | 1 |
| NVFP4 | ✓ | D (dp4a; no FP4 MMA yet) | D (dp4a) | 1 |
| Q1_0 / Q2_0 | ✓ | D (dp4a) | D (dp4a) | — |
| ik types (IQ2_K…IQ6_K, `_R4`) | — | — | — | 2 |

Measured on Qwen2.5-0.5B re-encoded per format (PPL / decode path): Q8_0 32.97 N,
Q5_1 33.37 D, IQ4_NL 38.35 D (38.67 when the same weights run as Q8_0), Q4_1
38.97 D, Q4_0 41.92 D, MXFP4 54.56 D.

### Containers and HF quant schemes

| Item | State | List tier |
|---|---|---|
| safetensors F32/F16/BF16 | reader exists; end-to-end check pending | 0 |
| safetensors FP8 | reader has no F8 dtype; core type + `gemv_fp8.cu` exist | 0 |
| GPTQ / AWQ / compressed-tensors | not handled | 1 |
| bitsandbytes NF4 | — (16-entry codebook like IQ4_NL; reuse that decoder) | 2 |
| EXL2/EXL3, ONNX, TensorRT, CoreML, AQLM, QuIP# | — | 2–3 |

## 5. Architecture coverage plan

`docs/arch_coverage.md` maps every HF `model_type` to its GGUF arch and status
(184 text-gen/embedding architectures, 894,925 Hub models). Largest unserved
groups, each one shared primitive in the generic path:

| Group | Hub models | Missing primitive | Port source (algorithm) |
|---|---:|---|---|
| BERT-family encoders | ~200k | bidirectional attention, LayerNorm, pooling, `/v1/embeddings` | llama.cpp bert/modern-bert; vLLM pooling |
| LayerNorm decoders | ~25k | LayerNorm, parallel attn/FFN | llama.cpp models |
| Gemma 3/4 | ~24k | SWA pattern, dual RoPE bases, QK-norm validation | llama.cpp gemma3 |
| MLA | ~3k | latent KV, absorbed weights | vLLM/SGLang MLA |
| MoE variants | ~4.5k | shared experts, router bias, attention sinks | llama.cpp |
| SSM hybrids | ~4k | short conv / Mamba2 in the hybrid path | llama.cpp, SGLang mamba pool |
| NoPE layers | ~0.5k | per-layer RoPE skip | llama.cpp |
| Looped layers (Nanbeige 4.2) | — | **done** | llama.cpp nanbeige |
| Seq2seq | ~70k | encoder-decoder, cross-attention | last |

## 6. UAIA conformance view

| Level | Requirement | State |
|---|---|---|
| CORE | Q4_K gemv, flash decode, rope, rms_norm, llama | ✅ |
| STD | Q4_K/Q5_K/Q6_K/Q8_0/F16; llama, qwen2, qwen3, gemma2, mixtral, olmoe; n=2 spec; OpenAI frontend | ✅ formats (Q5_K now in-kernel), ✅ arches except a mixtral end-to-end check |
| FULL | Falcon-H1 ✅, MLA ❌, continuous batching with preemption ❌, prefix cache ✅, LoRA ❌, SWA/softcap ✅, longrope ❌ | partial |
| EXT | multi-GPU, multimodal, AWQ/GPTQ/FP8 | ❌ |

## 7. Order of work

1. ~~Format correctness and dp4a speed (G2)~~ done.
2. Generic-path primitives: LayerNorm, shared experts + router bias, NoPE,
   attention sinks.
3. Encoders + pooling + `/v1/embeddings` + rerank (G3).
4. Throughput mode: continuous batching (G1, §3.1).
5. HF quants: FP8 safetensors, then GPTQ/AWQ (G4).
6. Constrained decoding (G5), n-gram/suffix drafters + bandit (G7), host/disk KV (G6), metrics (G9).
7. MLA, SSM hybrids, FP4 MMA kernels, seq2seq.
