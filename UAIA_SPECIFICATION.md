# UAIA — Unified AI Inference Architecture

**Specification, version 0.1.1 (Draft)**

v0.1.1 adds: the weight-format registry (§2.7), KV-cache encodings and the
eviction/sharing rule (§2.8), run modes for L5 (§2.9), looped layer stacks in
L4 (§2.10), and two conformance checks (format decode suite, KV quality report).
All additions are additive; no v0.1.0 ABI changed.

A vendor-neutral, layered architecture for AI model inference. Designed to be
to inference what CUDA is to compute: a single contract that every hardware
vendor, every model architecture, and every serving frontend can target,
without being owned by any single vendor.

This document is the spec. The crate `inx` (workspace `infernix-rs`) is the
reference implementation. Anyone can implement UAIA — alternative backends
(Vulkan, Metal, WebGPU, ROCm), alternative frontends (gRPC, OpenAI-compat,
Anthropic-compat), and alternative model runtimes (Llama, Mamba, RWKV, MLA)
can all sit at their respective UAIA layer and interoperate.

---

## 1. Scope and Non-Goals

### In scope

- Single-host inference of decoder-only and encoder-decoder transformer models,
  state-space models, and hybrids.
- Quantized and dense weight formats: every GGML weight block type (§2.7),
  plus F16, BF16 and F32.
- Streaming token generation with measurable per-token latency.
- Multi-user batched serving with continuous batching.
- Hardware backends: CUDA, ROCm/HIP, Metal, Vulkan, WebGPU, CPU-SIMD.

### Out of scope (v0.1)

- Training. UAIA is inference-only.
- Distributed inference across hosts (planned for v0.2 as the Sharding layer).
- Multimodal vision encoders (planned for v0.3 as the Encoder layer).

### Why UAIA exists

CUDA is closed: NVIDIA-only, no formal spec, ABI is a moving target controlled
by one vendor. The result is that every consumer of LLM inference (vLLM,
llama.cpp, TensorRT-LLM, MLX, Ollama, TGI, SGLang) re-invents the same
six-layer stack from scratch. UAIA defines that stack ONCE so:

1. **Hardware vendors** ship one UAIA backend, get every UAIA frontend for free.
2. **Model architectures** are written against the Compute layer once, work on
   every backend.
3. **Serving frontends** target the public ABI, not a specific engine's API.
4. **Users** can swap engines without rewriting clients.

---

## 2. Architecture — Six Layers

UAIA defines six layers, each with a published ABI. An implementation MAY
combine layers internally; MUST expose the published ABI at each conformance
point.

```
┌──────────────────────────────────────────────────────────┐
│ L6  Serving Frontend                                     │  HTTP / gRPC / stdin
│     OpenAI-compat • Anthropic-compat • Ollama-compat     │
├──────────────────────────────────────────────────────────┤
│ L5  Orchestration                                        │  scheduler, batcher
│     Continuous batching • prefix cache • LoRA hot-swap   │
├──────────────────────────────────────────────────────────┤
│ L4  Model Runtime                                        │  per-arch forward
│     Llama/Qwen/Gemma/Phi • MoE • Mamba • MLA • RWKV      │
├──────────────────────────────────────────────────────────┤
│ L3  Compute (Tensor) Primitives                          │  GEMM, GEMV, attn
│     Quantized matmul • Flash attention • RoPE • RMSNorm  │
├──────────────────────────────────────────────────────────┤
│ L2  Memory + KV Cache                                    │  paged / contiguous
│     Block allocator • cache quantization • prefix dedup  │
├──────────────────────────────────────────────────────────┤
│ L1  Hardware Backend                                     │  device + kernels
│     CUDA • ROCm • Metal • Vulkan • WebGPU • CPU-SIMD     │
└──────────────────────────────────────────────────────────┘
```

### L1 — Hardware Backend (`uaia::HardwareBackend`)

Owns a single device, manages raw memory, dispatches kernel launches. Vendor
code lives here.

ABI:

```rust
trait HardwareBackend {
    fn device_info(&self) -> DeviceInfo;
    fn alloc(&self, n_bytes: usize, align: usize) -> Result<DevicePtr>;
    fn free(&self, ptr: DevicePtr);
    fn copy_h2d(&self, src: &[u8], dst: DevicePtr, n: usize) -> Result<()>;
    fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8], n: usize) -> Result<()>;
    fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, n: usize) -> Result<()>;
    fn dispatch(&self, kernel: &Kernel, args: &[KernelArg], grid: Grid) -> Result<()>;
    fn sync(&self) -> Result<()>;
    fn measured_dram_bw_gbs(&self) -> f64;  // for ceiling math, must be honest
}
```

Required conformance: `device_info`, `alloc/free`, copies in all directions,
`dispatch`, `sync`. Optional: `measured_dram_bw_gbs` (without it the bench
falls back to a vendor spec sheet number — and is marked unverified).

### L2 — Memory + KV Cache (`uaia::CacheBackend`)

Block allocator for KV cache, prefix cache, model weight residency. Sits on
top of L1.

```rust
trait CacheBackend {
    fn alloc_kv_block(&self, layer: u32, n_tokens: u32) -> Result<BlockId>;
    fn store_kv(&self, block: BlockId, slot: u32, k: TensorView, v: TensorView) -> Result<()>;
    fn read_kv(&self, blocks: &[BlockId]) -> Result<KvView>;
    fn dedup_prefix(&self, prompt_hash: u64) -> Option<Vec<BlockId>>;
    fn evict_lru(&self, n_bytes: usize) -> Result<()>;
}
```

This is where paged attention lives. A simple contiguous KV is one implementation;
PagedAttention is another.

### L3 — Compute (Tensor) Primitives (`uaia::ComputeBackend`)

The core math kernels. Every model arch above this layer goes through these.

```rust
trait ComputeBackend {
    fn gemv_quant(&self, w: QuantWeight, a: TensorView, out: TensorMut, fmt: QuantFormat) -> Result<()>;
    fn flash_attn_decode(&self, q: TensorView, k_cache: CacheView, v_cache: CacheView,
                          out: TensorMut) -> Result<()>;
    fn rope(&self, q: TensorMut, k: TensorMut, theta: f32, pos: u32) -> Result<()>;
    fn rms_norm(&self, x: TensorMut, w: TensorView, eps: f32) -> Result<()>;
    fn fused_silu_mul(&self, gate: TensorMut, up: TensorView) -> Result<()>;
    fn softmax(&self, x: TensorMut) -> Result<()>;
    fn embed_lookup(&self, table: TensorView, ids: &[u32], out: TensorMut) -> Result<()>;
    fn argmax(&self, logits: TensorView) -> Result<u32>;
    fn sample(&self, logits: TensorView, params: &SamplingParams) -> Result<u32>;
}
```

Required for **Inference Core conformance**. Extension primitives (Mamba2 SSM,
MLA, paged attention) live in feature trait extensions.

### L4 — Model Runtime (`uaia::ModelRuntime`)

Per-architecture forward pass. Wires L3 primitives into a coherent
transformer/SSM/hybrid graph.

```rust
trait ModelRuntime {
    fn architecture(&self) -> ArchId;     // "llama", "qwen2", "gemma2", "olmoe", ...
    fn forward_decode(&mut self, token: u32, pos: u32) -> Result<TensorView>;  // logits
    fn forward_prefill(&mut self, tokens: &[u32]) -> Result<TensorView>;
    fn capture_decode_graph(&mut self) -> Result<()>;
    fn replay_decode_graph(&mut self) -> Result<TensorView>;
    fn arch_variant(&self) -> &ArchVariant;
}
```

### L5 — Orchestration (`uaia::Scheduler`)

Request scheduler. Continuous batching, preemption, prefix cache hits.

```rust
trait Scheduler {
    fn submit(&mut self, req: Request) -> Result<RequestId>;
    fn step(&mut self) -> Result<SchedulerStep>;     // one decode iteration
    fn cancel(&mut self, id: RequestId) -> Result<()>;
    fn stats(&self) -> SchedulerStats;
}
```

### L6 — Serving Frontend (`uaia::ServingFrontend`)

Wire protocol adapters. OpenAI `/v1/chat/completions`, Anthropic Messages,
Ollama `/api/chat`. Routes wire-protocol requests into L5.

### 2.7 Weight-format registry (normative, v0.1.1)

A weight tensor is a sequence of rows; a row is a sequence of fixed-size blocks.
The unit of decoding is the **32-weight group**: every block type below covers a
whole number of groups, so a conforming `gemv_quant` MAY walk any format in
groups of 32. Formats are identified by their GGUF `ggml_type` id.

| ggml_type | Name | Weights / block | Bytes / block |
|---:|---|---:|---:|
| 0 | F32 | 1 | 4 |
| 1 / 30 | F16 / BF16 | 1 | 2 |
| 2 / 3 | Q4_0 / Q4_1 | 32 | 18 / 20 |
| 6 / 7 | Q5_0 / Q5_1 | 32 | 22 / 24 |
| 8 | Q8_0 | 32 | 34 |
| 10–14 | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | 256 | 84, 110, 144, 176, 210 |
| 16 / 17 / 22 | IQ2_XXS / IQ2_XS / IQ2_S | 256 | 66 / 74 / 82 |
| 18 / 21 | IQ3_XXS / IQ3_S | 256 | 98 / 110 |
| 19 / 29 | IQ1_S / IQ1_M | 256 | 50 / 56 |
| 20 / 23 | IQ4_NL / IQ4_XS | 32 / 256 | 18 / 136 |
| 34 / 35 | TQ1_0 / TQ2_0 | 256 | 54 / 66 |
| 39 / 40 | MXFP4 / NVFP4 | 32 / 64 | 17 / 36 |
| 41 / 42 | Q1_0 / Q2_0 | 128 / 64 | 18 / 18 |

Rules:

1. **Bit fidelity.** An implementation MUST NOT silently widen a weight to a
   larger format or re-quantize it to a different one at load. Doing so is
   allowed only behind an explicit, user-visible option, and the load report
   MUST name the format each tensor runs in.
2. **Exact decode.** The dequantized value of every weight MUST equal the GGML
   reference decoder's value up to f32 rounding. The IQ codebooks
   (`iq2xxs/iq2xs/iq2s/iq3xxs/iq3s/iq1s` grids and `ksigns_iq2xs`) are part of
   the format definition and MUST be used bit-exactly.
3. **Activation precision.** A GEMV MAY quantize its activation to int8 per 32
   values (Q8_1-style: scale = max|x|/127) for dp4a/MMA; the format conformance
   check below tolerates that rounding.
4. **Per-tensor, not per-file.** A model file MAY mix formats freely; conformance
   is per format, never "this file is IQ2_XS".

### 2.8 KV-cache encodings (normative, v0.1.1)

| Name | Keys | Values |
|---|---|---|
| `f16` | f16 | f16 |
| `int8` | int8, one f16 scale per (token, kv head) | same |
| `k8v4` | as `int8` | int4, one f16 scale per 32 values, after a randomized Hadamard rotation of each head |
| `int4` | int4 per **channel**: one (scale, min) f16 pair per channel per 32-token group; the open group is held in f16 until complete (KIVI) | as `k8v4` |

- The Hadamard rotation is `y = H·D·x / √n` with `D` a fixed ±1 diagonal and
  `n = head_dim` (a power of two); the query is rotated the same way, or the
  attention output inverse-rotated, so attention is unchanged up to rounding.
- An implementation that offers a KV encoding MUST report its perplexity
  against `f16` on the conformance text (see §3, check 5).

**Eviction vs sharing.** A KV policy that evicts or demotes individual tokens
(e.g. OpusEdge) and a cache that shares KV blocks between requests (prefix /
radix cache) are **mutually exclusive per model instance**. An evicted or
demoted token in a shared block would silently change another request's
attention. Likewise, encodings that quantize across tokens (`int4` keys) MUST
NOT share a partially filled token group between requests; a prefix cache MAY
reuse only whole groups.

### 2.9 L5 run modes (normative, v0.1.1)

An L5 scheduler declares one of two modes per loaded model:

- **Throughput mode**: all weights are resident in device memory. Continuous
  batching with chunked prefill; admission MUST guarantee that the KV of every
  admitted request fits at its predicted peak (preemption is optional).
- **Constrained mode**: some weights (typically MoE experts) live in host memory
  or on disk. Batching multiplies distinct-expert traffic, so the scheduler MAY
  run a single sequence and MUST report the expert-cache hit rate.

The mode is chosen from the load-time memory plan and MAY be overridden.

### 2.10 Looped layer stacks (L4, v0.1.1)

A model MAY declare `<arch>.num_loops = L > 1`: the physical layer stack runs L
times per token, logical layer `i` executing physical layer `i mod n_layer` with
its **own** KV cache. Unless `<arch>.skip_loop_final_norm` is true, the output
norm is applied to the residual stream between passes. KV sizing, paging and
eviction count logical layers; weights are not duplicated.

### 2.11 Decode attention partitioning (L3, informative, v0.1.1)

An L3 decode-attention primitive MAY split one sequence's positions into
slices, computed in parallel and merged with the log-sum-exp rule
(`m = max mᵢ`, `l = Σ e^{mᵢ-m} lᵢ`, `o = Σ e^{mᵢ-m} oᵢ / l`). The result MUST
equal the unsplit attention up to floating-point reassociation, and slice
bounds MUST be derived from the device-side sequence length so a captured
execution graph stays valid as the sequence grows. A token-evicting KV policy
that needs the global softmax per key (heavy-hitter mass) MAY require one slice.

---

## 3. Conformance Levels

A UAIA implementation declares one or more conformance levels. The `inx
conformance` CLI command verifies a claim.

### Level 1 — **UAIA-CORE**

L1 + L2 + L3 + L4 with `forward_decode` working on at least one ArchVariant.
Bench harness can measure `tg{N}_decode_real` and compute `% of DRAM ceiling`.

Minimum primitives required:
- `gemv_quant` for Q4_K (covers the 80% case)
- `flash_attn_decode` for decode (Q_len=1)
- `rope`, `rms_norm`, `embed_lookup`, `argmax`
- One ArchVariant: `llama` (covers Llama 2/3, Mistral, similar)

### Level 2 — **UAIA-STD**

Level 1 plus:
- Quantized formats: Q4_K, Q5_K, Q6_K, Q8_0, F16
- ArchVariants: llama, qwen2, qwen3, gemma2, mixtral (MoE), olmoe (MoE)
- L5 Scheduler with single-stream + n=2 spec decode
- L6 OpenAI-compat frontend

### Level 3 — **UAIA-FULL**

Level 2 plus:
- Hybrid arches: Falcon-H1 (Mamba2 + transformer)
- MLA: DeepSeek V2/V3
- Continuous batching with preemption
- Prefix cache
- LoRA hot-swap
- Sliding-window attention, attention softcap, longrope

### Level 4 — **UAIA-EXT**

Level 3 plus vendor extensions:
- Multi-GPU TP/PP (Sharding layer, v0.2)
- Multimodal encoders (v0.3)
- Training-aware quantization (AWQ, GPTQ, fp8)

### Conformance verification

Every implementation MUST pass:

1. **Correctness gold suite** — 24 prompts × 6 ArchVariants × 3 seeds, output
   token IDs match reference within argmax-tie-break tolerance.
2. **Bench harness** — `tg{N}_decode_real` with mean ± stddev + p50/p95/p99.
3. **DRAM ceiling check** — measured `% of ceiling` reported.
4. **No estimation** — every published number must be measured. No
   "Estimated +X tok/s" lines.
5. **Format decode suite (v0.1.1)** — for every weight format the
   implementation claims (§2.7), decode random blocks and compare with the
   GGML reference decoder (`gguf-py` `quants.dequantize` is acceptable): CPU
   decode exact to f32 rounding; device GEMV within 2·10⁻³ (f16/f32
   activations) or 2·10⁻² (int8 activations) of Σ|w·x|. `inx` ships the vectors
   as `crates/infernix-tensor/tests/fixtures/ggml_decode_ref.bin`
   (`scripts/ggml_decode_ref.py`).
6. **KV quality report (v0.1.1)** — for every KV encoding offered (§2.8),
   perplexity next to `f16` on the same text and context.

---

## 4. Reference Implementation: `inx`

The crate `inx` (this workspace) is the reference implementation of UAIA v0.1.
Current conformance state:

| Level | Status |
|---|---|
| UAIA-CORE | ✅ Conformant — Q4_K mmvq, flash_attn_decode, rope, rms_norm, llama arch |
| UAIA-STD  | ⚠️ Partial — all required formats run on the GPU (dp4a decode for every non-mmvq type, dense and MoE experts, §2.7); llama, qwen2, qwen3, gemma2 (softcap + SWA), olmoe verified; mixtral routed but not verified end to end |
| UAIA-FULL | ⚠️ Partial — Falcon-H1 ✅, prefix cache ✅ (radix, with recurrent checkpoints), SWA/softcap ✅; MLA, longrope, LoRA and continuous batching with preemption pending |
| UAIA-EXT  | ❌ Not started — multi-GPU/multimodal/AWQ/GPTQ/FP8 pending |

v0.1.1 sections in `inx`:
- §2.7: all 25 GGUF types; MoE experts in any of them on the GPU, through the
  VRAM expert pool, or on the host.
- §2.8: all four KV encodings, `int4` with KIVI keys; prefix reuse rounds down
  to whole 32-token groups.
- §2.10: looped stacks (Nanbeige 4.2 matches the reference).
- §2.11: split-K decode for f16, int8, k8v4 and int4.

Status as of 2026-10-10; see `docs/FEATURE_GAP.md` §6 and `KNOWN_ISSUES.md`.

The bench `inx bench` IS the conformance reporter. Its output, with
`tok/s`, `% of DRAM ceiling`, and `[flags] live/accepted` lines, is the
canonical UAIA conformance report format.

---

## 5. Mapping to Existing Engines

Other inference engines can be described in UAIA terms:

| Engine | L1 backend | L3 compute | L4 arches | L5 sched | L6 frontend |
|---|---|---|---|---|---|
| llama.cpp | CUDA, Metal, Vulkan, CPU | mmvq, mmq, fattn | broad (40+ arches) | none | minimal HTTP |
| vLLM | CUDA, ROCm | Triton, CUTLASS | broad (Hugging Face) | continuous batch | OpenAI-compat |
| TensorRT-LLM | CUDA only | TensorRT engines | curated set | continuous batch | TRT-LLM-IS |
| MLX | Metal only | mlx-c | curated set | minimal | minimal |
| **inx** | CUDA (Vulkan/Metal/ROCm planned) | custom Rust+NVRTC, all GGML weight types | growing | single stream + MTP spec decode, radix prefix cache | OpenAI/Anthropic/Ollama-compat |

Each row is a UAIA implementation today — they just don't have a shared name
or trait surface. UAIA gives them one.

---

## 6. Governance

UAIA v0.1 is published by the `inx` project under Apache-2.0 / MIT dual
license, the same as Rust itself. The intent is to make the spec
contributor-friendly and non-proprietary.

To become a real industry standard, v1.0 should be governed by a foundation
similar to:

- Khronos (OpenCL, Vulkan)
- Linux Foundation (PyTorch, ONNX)
- Apache Software Foundation

That requires:

1. **Three independent implementations**, each passing UAIA-STD conformance.
2. **Vendor-neutral working group** — currently `inx` is the only voice; needs
   at least one each from {NVIDIA, AMD, Intel, Apple, Qualcomm} or independent
   maintainers credentialed in that space.
3. **A trademark policy** — UAIA is a name, not a product. Implementations are
   "UAIA-conformant" or "UAIA-STD-conformant", not "the UAIA engine".

This is a 12-24 month effort minimum. v0.1 is the seed.

---

## 7. Versioning and Stability

- **v0.x** — pre-stable. ABI may break between minor versions. Conformance
  level definitions may add primitives.
- **v1.0** — stable. The L1-L6 ABIs are frozen for the lifetime of the major
  version. Conformance levels frozen.
- Within a major version, only additive changes are allowed at the ABI.
- A new major version requires the consortium working group sign-off (when
  one exists).

---

## 8. Comparison with CUDA, OpenCL, oneAPI, SYCL, ROCm

| Property | CUDA | OpenCL | SYCL/oneAPI | ROCm/HIP | **UAIA** |
|---|---|---|---|---|---|
| Scope | general compute | general compute | general compute | general compute | **AI inference only** |
| Vendor | NVIDIA only | Khronos consortium | Intel + others | AMD | open, vendor-neutral |
| Layer | L1 (hardware) | L1 | L1 + L2 | L1 | **L1 through L6** |
| Spec | closed, NVIDIA controls | open | open | open | open |
| Reference impl | NVIDIA driver | various | DPC++/AdaptiveCpp | ROCm | **`inx`** |
| Conformance | none, NVIDIA-only | yes (Khronos) | yes | none | **yes, this doc** |

The closest analog is **Khronos OpenCL/Vulkan model**: open spec, vendor-neutral
governance, multiple implementations. UAIA targets the same model but at the
AI-inference altitude.

---

## 9. How to Adopt UAIA

For an existing engine to claim UAIA conformance, the engine maintainers:

1. Map their internal API to the L1-L6 ABIs in `crates/uaia`.
2. Implement the conformance traits (or expose adapters).
3. Run `inx conformance --against <engine-endpoint>` and publish the report.
4. Add a line to README: *"UAIA-CORE conformant (v0.1)"* or higher.

Conformance is self-asserted, but the report is mechanically reproducible —
anyone can re-run it. Just like Khronos OpenCL.

---

## 10. Open Questions for v1.0

These are unresolved in v0.1 and need consortium input before v1.0:

- **Tensor type system** — currently `TensorView` is workspace-internal; the
  v1.0 ABI should commit to a stable in-memory layout (likely f16/bf16 row-major
  plus quantized block formats).
- **Async streaming protocol** — L6 streams via SSE; should v1.0 require
  HTTP/2 server-push, gRPC streams, or both?
- **Multi-tenant isolation** — for hosted serving, what isolation guarantees
  does L5 owe the user? (cgroup-style memory? per-request VRAM caps?)
- **Quantization metadata** — is AWQ scale-zp ABI-stable? GPTQ?

---

## Appendix A — Filing format for conformance reports

A UAIA conformance report is a TOML document with this schema:

```toml
[implementation]
name = "inx"
version = "0.1.0"
license = "MIT OR Apache-2.0"
url = "https://github.com/example/inx"

[hardware]
device = "NVIDIA GeForce RTX 4060"
vram_mb = 8188
measured_dram_bw_gbs = 232.0

[uaia.conformance]
level = "CORE"            # CORE | STD | FULL | EXT
date = "2026-06-19"
inx_bench_version = "0.1.0"

[[benchmark]]
model = "qwen2.5-0.5b-q4_k_m"
arch = "qwen2"
n_prompt = 32
n_gen = 128
decode_real_tps = 283.3
decode_real_ms_mean = 3.53
decode_real_ms_stddev = 0.20
p50_ms = 3.49
p95_ms = 3.95
p99_ms = 3.97
pct_of_dram_ceiling = 47.0
```

Reports for each implementation go in `conformance/<impl>-<date>.toml` in the
spec repo.

---

**End of UAIA Specification v0.1.1 (Draft).**

Comments, PRs, and conformance reports welcome at the `inx` repository.
