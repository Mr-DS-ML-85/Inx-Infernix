# SGLang Optimizations for Infernix-rs

## Executive Summary

SGLang is the third pillar of the Apple approach for infernix-rs — we already synthesized
**llama.cpp** (GGUF + fused CUDA kernels + broad HW coverage) and **vLLM** (PagedAttention +
continuous batching + block scheduler). SGLang adds a fourth, distinct axis: **structured
prefix reuse, zero-overhead scheduling, and disaggregated prefill/decode**. SGLang's public
benchmarks show 3.1–6.4× higher throughput than vLLM at equivalent latency on long-prefix
workloads, so anything we lift here directly translates to more concurrent Ornith-class
sessions on an 8 GB RTX 4060.

This doc catalogs every SGLang optimization worth adopting, marks what infernix already has,
what is missing, and gives a file-level implementation plan aligned with the existing
`crates/infernix-engine/` layout.

---

## 1. RadixAttention — Prefix-Sharing KV Cache via Radix Tree

### What SGLang Does
- The KV cache is indexed by a **radix tree** keyed on token IDs, not just per-request prefix.
- Any incoming request that shares any prefix (system prompt, few-shot example, tool schema,
  document chunk) with a prior request re-uses the existing physical KV blocks — zero recompute
  for that span.
- The tree is **evicted LRU** at page (block) granularity so hot prefixes stay resident.
- Tree lookups happen in the scheduler on every step, so newly-arriving requests inherit any
  cache added by earlier siblings mid-batch.
- Reference: SGLang paper §3, `python/sglang/srt/mem_cache/radix_cache.py`.

### What Infernix Already Has
`crates/infernix-engine/src/kv_cache.rs` implements a **radix trie** used for prefix reuse,
and `block_allocator.rs` has the paged blocks + refcount + CoW that a radix tree needs
under it. So the machinery is 60% there.

### What's Missing
1. **Multi-request tree, not per-request**: current trie is populated per request, not shared
   across a request pool.
2. **LRU eviction at the page level**: current allocator evicts free blocks; radix nodes are
   not tracked in an LRU list.
3. **Scheduler awareness**: `scheduler.rs::step()` does not query the shared radix tree
   before deciding whether to prefill vs re-use.
4. **Block-hash intern**: SGLang hashes each block's tokens and merges equal-payload blocks
   across requests. Ours does not — two sessions sending the same system prompt allocate
   separate physical pages.

### Implementation Plan

**File: `crates/infernix-engine/src/kv_cache.rs` (MODIFY)**
- Promote the per-request `RadixTrie` to a `Arc<Mutex<GlobalRadixTree>>` owned by the engine.
- Add `insert(token_ids, block_ids)` and `match_prefix(token_ids) -> (matched_len, blocks)`.
- Store a `last_touch: u64` (monotonic tick) on every leaf for LRU.

**File: `crates/infernix-engine/src/block_allocator.rs` (MODIFY)**
- Add `evict_lru(n_blocks_needed) -> Vec<BlockId>` that walks the radix LRU list and frees
  cold leaves until `n_blocks_needed` are free.
- Bump `last_touch` on every allocation and every match_prefix hit.

**File: `crates/infernix-engine/src/scheduler.rs` (MODIFY)**
- In `admit_request()`: call `global_radix.match_prefix(req.prompt_ids)` before allocating
  blocks. Record the (matched_len, prefix_blocks) on the sequence.
- In `build_prefill_batch()`: skip the matched span for that sequence, prefill only the
  tail. Attach the reused block IDs to the sequence's block_table.

### Expected Impact
- **Multi-turn chat**: system prompt + prior turns are re-used every turn. Ornith-9B ~800 tok
  system prompt → 800 * 40 layers * (K+V) * head_dim * 4 B saved per turn per session.
- **Batch throughput**: 2–4× on document-QA and few-shot workloads.
- **VRAM**: 30–60% reduction in effective KV usage at high concurrency.

---

## 2. Zero-Overhead Scheduler (Overlap Prefill + Decode CPU Work)

### What SGLang Does
- The scheduler runs on the CPU **in a separate thread** and prepares batch metadata,
  attention masks, and block tables **while the GPU is still executing the previous step**.
- Achieves near-zero CPU stall between decode iterations: measured `<50 µs` scheduler
  overhead per decode step at batch=64.
- File: `python/sglang/srt/managers/scheduler.py` (`_main_loop` + `_batch_result_loop`).

### What Infernix Already Has
`scheduler.rs` runs synchronously inside the engine loop. It builds the next batch after
the GPU finishes.

### What's Missing
1. **Async scheduler thread** with a bounded channel for `(BatchDescriptor, WeightsView)`.
2. **Double-buffered CUDA streams** — one stream runs the model, the other stream H2D-copies
   the next batch's block table + position IDs + query lengths.
3. **Predictive admission**: while step N executes, the scheduler already picks the winners
   for step N+1.

### Implementation Plan

**File: `crates/infernix-engine/src/scheduler.rs` (MODIFY)**
- Split `step()` into `plan(state) -> BatchDescriptor` (CPU) and `execute(batch, backend)`
  (GPU, calls Backend::forward_batch).
- Add a `tokio::sync::mpsc::channel::<BatchDescriptor>(2)` — a producer task runs `plan()`,
  a consumer task drives the GPU.

**File: `crates/infernix-engine/src/engine.rs` (MODIFY)**
- Spawn two tokio tasks: `plan_loop()` and `execute_loop()`. Use a `Notify` to wake the
  planner when a new request arrives or a step completes.

**File: `crates/infernix-engine/src/backends/turbo.rs` (MODIFY)**
- Accept the second CUDA stream in `forward_batch()`. Copy block_table + pos_ids on stream 2
  ahead of the compute stream 1. Sync stream 1 waits on stream 2 event before kernel launch.

### Expected Impact
- **Decode-throughput ceiling** raised by 15–25% at batch=16+ (measured gain in vLLM PR#3550
  that ported this from SGLang).
- **Time-to-first-token unchanged** — this optimizes steady-state decode only.

---

## 3. FlashInfer Kernel Integration Pattern

### What SGLang Does
- SGLang uses **FlashInfer** (Zihao Ye's kernel library) as its attention backend by default.
- FlashInfer provides:
  - **Batch prefill kernel** with variable sequence lengths (jagged tensors).
  - **Batch decode kernel** with paged KV cache indexing.
  - **Fused RoPE + KV append** kernel (no separate append pass).
  - **Cascade attention** — one query, many prefixes shared across a batch.
- `sgl-kernel/` is SGLang's own Rust/C++ crate that wraps FlashInfer + custom kernels.

### What Infernix Already Has
`crates/infernix-tensor/src/cuda.rs` has `flash_attn_f32` and `flash_attn_decode_f32` inline
kernels — decent, but they don't do paged KV, jagged prefill, or cascade attention.

### What's Missing
1. **Paged decode kernel** — decode kernel reads V/K via a block-table indirection (not
   contiguous). This is the single biggest gap; without it we can't share PagedAttention
   blocks between requests.
2. **Jagged prefill** — one kernel launch handles a batch where each sequence has a
   different prefix length.
3. **Cascade attention** — critical for multi-turn chat where every request shares the same
   system prompt: compute attention against the shared prefix ONCE, then reduce with each
   request's tail.

### Implementation Plan

**File: `crates/infernix-tensor/src/cuda/kernels/paged_flash_attn.cu` (NEW)**
```cuda
// One warp per query token. K/V read via block table.
// Template: HEAD_SIZE, BLOCK_SIZE, GROUP_SIZE (GQA), IS_CAUSAL.
__global__ void paged_flash_attn_decode(
    float* out,                    // [B, H, D]
    const float* q,                // [B, H, D]
    const void*  k_cache,          // [num_blocks, KH, D, BLOCK_SIZE]  (quantized)
    const void*  v_cache,
    const int*   block_tables,     // [B, max_blocks]
    const int*   context_lens,     // [B]
    QuantFormat kv_fmt, ...
);
```
Reuse the `HostQWeight3D` layout the qwen35moe path already uses for KV — that layout is
close to FlashInfer's `[num_blocks, num_heads, head_dim, block_size]`.

**File: `crates/infernix-tensor/src/cuda/kernels/cascade_attn.cu` (NEW)**
- Compute `softmax(Q @ K_shared^T) @ V_shared` once for the shared prefix.
- Per-request: compute suffix attention, merge with the shared partial using the online
  softmax rescale trick (identical math to Flash-Attention v2's block merge).

**File: `crates/infernix-engine/src/llama_cuda.rs` (MODIFY)**
- Add a `use_paged_attn: bool` on `LlamaModel` gated on `--kv-cache-strategy paged`.
- Route decode to `paged_flash_attn_decode` when set.

### Expected Impact
- **Paged decode** unlocks radix cache reuse (§1) at the kernel level — otherwise we still
  have to copy shared blocks to a contiguous scratch region.
- **Cascade attention** on 500-tok system prompt + batch=32: ~2× decode throughput.

---

## 4. Structured Output — Constrained Decoding via Grammar Compilation

### What SGLang Does
- Integrates **xgrammar** (compiled context-free grammars → per-step token bit-masks).
- Supports JSON schema, regex, EBNF grammar, and choice constraints natively in the sampler.
- The bit-mask is a `[vocab_size]` uint32 array; sampler ANDs it into the logits before top-k.
- File: `python/sglang/srt/constrained/xgrammar_backend.py`.

### What Infernix Already Has
`crates/infernix-engine/src/sampler.rs` supports temperature, top-k, top-p, min-p,
typical-p, penalties. **No** grammar / schema / regex constraint.

### What's Missing
1. Grammar parser (JSON schema → GBNF).
2. Push-down automaton stepper that emits a token mask.
3. Sampler hook to intersect the mask before sampling.
4. Wire `response_format: {type: "json_schema", schema: {...}}` in the OpenAI-compat API.

### Implementation Plan

**Crate: `crates/infernix-constrain/` (NEW)**
- Port the algorithmic core of `llama.cpp/common/json-schema-to-grammar.cpp` (algorithm
  only — write our own Rust code). Emits a `Grammar` tree.
- Add `Automaton::next_mask(state) -> BitVec<u32>` for the step transition.
- 3 core files: `grammar.rs`, `json_schema.rs`, `automaton.rs`.

**File: `crates/infernix-engine/src/sampler.rs` (MODIFY)**
- Add `pub constraint: Option<Box<dyn TokenConstraint>>` on `SamplingParams`.
- Before `top_k_top_p_sample`, call `constraint.mask(&mut logits, current_state)` which
  sets disallowed tokens to `-inf`.
- After a token is chosen, call `constraint.advance(token_id)`.

**File: `crates/infernix-api/src/server.rs` (MODIFY)**
- Parse OpenAI `response_format` in `ChatCompletionRequest`.
- Build a `Grammar` and attach to `RequestContext` as `constraint: Option<Grammar>`.

### Expected Impact
- **Feature parity** with SGLang / vLLM / Outlines for JSON mode. Enables tool-calling
  models (Ornith, Qwen-Agent) to emit valid `<tool_call>{...}</tool_call>` blocks reliably.
- **Latency cost**: ~1–3% per token from the mask AND (well under Python overhead of the
  same feature in vLLM).

---

## 5. Speculative Decoding — EAGLE-2 / EAGLE-3

### What SGLang Does
- Bundles a draft model (usually a 1-layer transformer trained on the target's hidden
  states) and a **tree-verification** scheduler.
- Draft proposes a tree of candidate continuations (typically 63 nodes over 5 depths).
- Target verifies the tree in a single forward pass; SGLang picks the deepest path where
  every draft token matched the target's argmax (or matched within top-k in relaxed mode).
- File: `python/sglang/srt/speculative/eagle_worker.py`.

### What Infernix Already Has
`crates/infernix-engine/src/dflash.rs` (block diffusion draft, experimental — draft uses
random weights, per the CLAUDE.md).

### What's Missing
1. Real draft-model loader (EAGLE weights are safetensors alongside the target GGUF).
2. Tree-verification batched forward — needs an attention kernel that accepts a
   `tree_mask: [num_draft_tokens, num_draft_tokens]` (upper-triangular within each branch).
3. Path selector (accept longest matching branch).

### Implementation Plan

**File: `crates/infernix-engine/src/eagle.rs` (NEW)**
- `struct EagleDraft { hidden_head: Linear, emb: Embedding, ... }`
- `draft_tree(hidden_state: &Tensor) -> DraftTree { tokens: [63], parents: [63] }`
- Depth = 5 by default, tunable.

**File: `crates/infernix-tensor/src/cuda/kernels/tree_attn.cu` (NEW)**
- Same as decode flash-attn but with an additional `tree_mask` argument that zeros scores
  between tokens on different branches.

**File: `crates/infernix-engine/src/backends/turbo.rs` (MODIFY)**
- Add `verify_tree(draft: &DraftTree, kv: &mut KvCache) -> AcceptedPath`.
- Accept: longest prefix of the tree where target argmax matches draft token id.

### Expected Impact
- EAGLE-2 on Llama-3-8B: **2.5–3.2× speedup** in the SGLang paper. On Ornith-9B expect
  similar because the arch is very Llama-like.
- Draft model overhead: ~5% of target FLOPs.

---

## 6. Chunked Prefill (Bounded Prefill-Batch Latency)

### What SGLang Does
- Long prefills (e.g. 8k-tok RAG context) block decode requests because they hog the GPU.
- Solution: split the prefill into chunks of `chunk_size` (default 8192), and interleave
  each chunk with the decode batch. Decode requests see max ~30 ms tail latency instead of
  seconds.
- File: `python/sglang/srt/managers/scheduler.py::_get_new_batch_prefill`.

### What Infernix Already Has
Full-prefill only. `scheduler.rs` schedules prefill separately from decode. Long prompts
starve decode.

### What's Missing
1. `PrefillChunkState { remaining: usize, cursor: usize }` on the sequence.
2. Scheduler that mixes decode + partial-prefill in one batch (needs kernel support for
   mixed batch — see §3 jagged prefill).
3. Position offset tracking (RoPE positions must continue where the last chunk left off).

### Implementation Plan

**File: `crates/infernix-engine/src/scheduler.rs` (MODIFY)**
- In `build_batch()`: if any sequence has `Prefill` state and `remaining > chunk_size`,
  emit only `chunk_size` tokens for it and set `state = Prefill(remaining - chunk_size)`.
- Append decode sequences after the prefill chunk to fill the batch budget.

**File: `crates/infernix-tensor/src/cuda/kernels/paged_flash_attn.cu` (MODIFY §3 file)**
- Support mixed `query_lens` (decode = 1, prefill chunk = up to `chunk_size`) in one launch.

### Expected Impact
- **Time-between-tokens (TBT)** for concurrent decode requests: from >1000 ms to <50 ms
  during a long prefill.
- **Total throughput**: neutral to slightly negative (~5%), but latency SLO is transformed.

---

## 7. Overlap Scheduling (Compute + Communication Overlap)

### What SGLang Does
- Multi-GPU: overlap tensor-parallel all-reduce with compute using two CUDA streams.
- Single-GPU: overlap sampling + logit compute with the next step's embedding lookup.
- SGLang's `_pipeline_bubble` metric measures the exposed bubble; target < 1%.

### What Infernix Already Has
Single-GPU only. Sampler runs after logits, serially.

### What's Missing
- Fused embed-and-forward already exists (`embed_and_forward_graph`) — but sampling and the
  next-step embedding lookup are still serial.

### Implementation Plan

**File: `crates/infernix-engine/src/backends/turbo.rs` (MODIFY)**
- After logits compute on stream 0, launch `sample_gpu` on stream 1 and simultaneously
  start next embedding lookup on stream 0. Sync when block-table for next step lands.

### Expected Impact
- Decode throughput +5–8% at batch=1, +2–3% at batch=32 (sampling parallelizes with the
  batched embed).

---

## 8. Cache-Aware Router (Rust)

### What SGLang Does
- Ships a **Rust load balancer** (`sgl-router`) that fronts multiple SGLang workers.
- Routes each request to the worker whose radix tree has the **longest matching prefix** for
  the request's tokens — maximizes KV cache reuse across a fleet.
- Fallback strategies: shortest queue, round-robin.
- File: `sgl-router/src/router.rs` in SGLang tree.

### What Infernix Already Has
Single-process only. No router.

### What's Missing
Everything — this is a separate binary. But most of infernix is single-node targeted at a
4060, so this is deferred.

### Implementation Plan (Deferred, Post-Stabilization)
- **Crate: `crates/infernix-router/` (NEW)** — axum reverse proxy.
- Each worker exports `/prefix-stats` returning the top-K hot prefixes (hash + block count).
- Router keeps a `HashMap<PrefixHash, WorkerId>` and picks the worker with the longest
  matching hash chain.

### Expected Impact
- Only relevant at 2+ GPU deployments. Skip for MVP.

---

## 9. Disaggregated Prefill / Decode

### What SGLang Does
- **Prefill workers** and **decode workers** on separate GPUs. Prefill produces the KV cache,
  ships it over NVLink / RDMA to a decode worker, which runs the autoregressive loop.
- File: `python/sglang/srt/disaggregation/` — three transport backends (nvshm, mooncake, ib).
- Rationale: prefill is compute-bound (long sequences), decode is memory-bandwidth-bound
  (batch of 1-token queries). Separating them keeps each worker at 100% util.

### What Infernix Already Has
Nothing — this is a multi-GPU-only optimization.

### What's Missing
Everything. This is out of scope for the single-4060 MVP. Documented for the roadmap when
inx gains multi-GPU support.

### Implementation Plan (Roadmap, Not Now)
- Extend `Backend` trait with `hand_off_kv(seq_id, target_worker) -> Result<()>`.
- Use `crates/infernix-transport/` (roadmap crate) for the wire protocol.

---

## 10. Expert Parallelism Load Balancer (EPLB) — MoE

### What SGLang Does
- For MoE models like DeepSeek-V3, SGLang tracks per-expert utilization over a rolling
  window and **rebalances experts across GPUs** to avoid stragglers.
- File: `python/sglang/srt/eplb/`.

### What Infernix Already Has
Single-GPU only. qwen35moe path does not track per-expert stats.

### What's Missing
This is a multi-GPU-only feature. Not applicable to a single 4060 running Ornith-35B (which
already fits with 25 layers offloaded).

### Implementation Plan (Deferred)
- Instrument `moe_topk_sigmoid_f32` + `moe_topk_softmax` to atomically increment a
  per-expert counter in a device-resident histogram buffer.
- Add a stats endpoint the router queries.

---

## 11. Torch.compile + CUDA Graph Capture (SGLang Style)

### What SGLang Does
- Every decode-only forward pass is captured into a **CUDA graph** at every distinct batch
  size (typical: 1, 2, 4, 8, 16, 32, 64).
- The graph is replayed on subsequent steps with just parameter updates — eliminates the
  kernel-launch overhead entirely (which is ~15% of decode time at batch=1).
- SGLang caches these graphs in `python/sglang/srt/model_executor/cuda_graph_runner.py`.

### What Infernix Already Has
`embed_and_forward_graph` exists but is captured lazily per (batch_size, seq_len) pair and
sometimes falls back to eager mode. See `llama_cuda.rs::run_gpu_decode`.

### What's Missing
1. **Pre-warm** graphs at engine startup for a curated set of batch sizes (1, 2, 4, 8, 16, 32).
2. **Bucketed capture** — round the effective batch size up to the nearest captured graph
   (waste up to (bucket - actual) query slots to hit a hot graph).
3. **Graph invalidation on model swap** — currently we can leak stale graphs when the
   backend hot-swaps.

### Implementation Plan

**File: `crates/infernix-engine/src/backends/turbo.rs` (MODIFY)**
- On `load_model()` completion, call `warmup_graphs(&[1, 2, 4, 8, 16, 32])`.
- In `forward_batch()`: `bucket = next_pow2(effective_batch).min(64)`; pad batch with
  no-op queries to reach `bucket`; execute the captured graph for `bucket`.

**File: `crates/infernix-engine/src/llama_cuda.rs` (MODIFY)**
- Add `graph_cache: HashMap<(u32, QuantFormat), CudaGraphExec>` on LlamaModel.
- Add `invalidate_graphs()` called on `unload_model()`.

### Expected Impact
- Batch=1 decode: 15–20% faster (kernel launch overhead removed).
- Batch=32 decode: 3–5% faster.

---

## 12. Batch Invariance (Deterministic Decode)

### What SGLang Does
- The `batch_invariant_ops` package guarantees that a request's outputs do not depend on
  what else was in the batch — critical for reproducibility, testing, and regression
  detection.
- Achieved by pinning reduction order in softmax / all-reduce / GEMM.

### What Infernix Already Has
No such guarantee. Softmax reduction order depends on thread block layout.

### What's Missing
1. Deterministic reduction in `softmax_f32` and `flash_attn_decode_f32` (single-warp
   reduction, no cross-block sum).
2. A `--deterministic` CLI flag that enables the invariant path.

### Implementation Plan

**File: `crates/infernix-tensor/src/cuda/kernels/softmax_deterministic.cu` (NEW)**
- Force serial-warp reduction, no block-level atomics.
- ~15% slower but bit-exact across batch compositions.

### Expected Impact
- Enables `cargo test` snapshots on generation output.
- Debugging: `-c 2048 --deterministic --seed 42` gives reproducible tok streams for bisecting
  regressions.

---

## 13. Cache-Aware Load Balancing Within a Batch

### What SGLang Does
- The scheduler groups requests with **similar prefix lengths** into the same batch to
  minimize wasted work in the attention kernel (short sequences don't have to wait behind
  long ones).
- File: `python/sglang/srt/managers/schedule_policy.py`.

### What Infernix Already Has
FCFS + KV-fit filter in `scheduler.rs`. No length-aware bucketing.

### What's Missing
Simple grouping heuristic — sort candidates by `context_len`, group into buckets of ±25%.

### Implementation Plan

**File: `crates/infernix-engine/src/scheduler.rs` (MODIFY)**
- Add `policy: SchedulePolicy` (FCFS | LengthBucketed | LongestPrefix).
- LengthBucketed: sort admission candidates by ctx_len desc, take the first N that fit
  within ±25% of the head candidate's ctx_len.

### Expected Impact
- **Prefill throughput** +10–20% on heterogeneous workloads.
- **Long-context tail latency** neutral to +5% (long requests still hit the same absolute
  latency).

---

## 14. FP8 KV Cache (Ada / Hopper)

### What SGLang Does
- Optional FP8 (E4M3) KV cache on Hopper/Ada. 2× VRAM density vs FP16 with <0.3 pp accuracy
  loss on GSM8K.
- Requires FP8 attention kernel and a small per-block dequant to FP16 at read time.
- File: `python/sglang/srt/layers/attention/fla/fp8_kv.py`.

### What Infernix Already Has
Q8_0 and Q4_K KV compression stubs exist under TurboQuant (`turboquant.rs`) but neither is
production-wired yet. FP8 support requires SM 8.9+ (Ada = 4060 is 8.9 — supported).

### What's Missing
1. FP8 (E4M3) quantize/dequantize kernels (Q8 already exists — trivial delta).
2. Wire `--kv-cache-format fp8` to the KV allocator so it stores FP8 instead of FP16.
3. FlashAttn kernel with FP8 K/V loading + FP16 accumulator.

### Implementation Plan

**File: `crates/infernix-tensor/src/cuda/kernels/fp8_kv.cu` (NEW)**
- `quantize_kv_fp8_e4m3(fp16_in, fp8_out, len)` — simple bit-truncation for the E4M3 format
  (5-bit exponent, 2-bit mantissa in E5M2 or 4/3 in E4M3).
- `dequantize_fp8_e4m3(fp8_in, fp16_out, len)` — 256-entry LUT.

**File: `crates/infernix-engine/src/kv_cache.rs` (MODIFY)**
- Add `KvFormat::Fp8`.
- Route KV writes through the quantize kernel when set.

### Expected Impact
- 2× effective KV capacity → 2× effective concurrent sessions at same VRAM.
- 0.2 pp accuracy loss on standard benchmarks.

---

## 15. DP-Attention (Data-Parallel Attention Only)

### What SGLang Does
- On multi-GPU: split the batch across GPUs for **attention only** (each GPU sees a batch
  slice), but keep FFN weights replicated (tensor-parallel).
- Rationale: attention is memory-bound per-batch; FFN is compute-bound. Different
  parallelism strategies help each.

### What Infernix Already Has
Single-GPU. N/A.

### What's Missing
Deferred — multi-GPU roadmap.

---

## 16. Sparse Attention Backends (Native FLA / Lightning / Radix Attention)

### What SGLang Does
- Optional attention backends: FlashAttention-2, FlashAttention-3, FLA (Flash Linear Attn
  for Mamba/DeltaNet), Lightning Attention (linearized attention for RWKV-style hybrids).
- Chooses backend per-model automatically.
- File: `python/sglang/srt/layers/attention/backend_registry.py`.

### What Infernix Already Has
FlashAttention v2 style in `flash_attn_f32`. Delta-net path in `llama_cuda.rs` (LinearGdn
alternating layers of Ornith / Qwen3.5).

### What's Missing
Backend registry pattern. Currently the attention kernel is picked by an if-ladder in
`llama_cuda.rs`. A registry would make adding FLA/Lightning trivial.

### Implementation Plan

**File: `crates/infernix-engine/src/attention_backend.rs` (NEW)**
```rust
pub trait AttentionBackend: Send + Sync {
    fn supports(&self, layer_kind: LayerKind) -> bool;
    fn decode(&self, ctx: &mut AttnCtx) -> Result<()>;
    fn prefill(&self, ctx: &mut AttnCtx) -> Result<()>;
}

pub enum LayerKind { Standard, LinearGdn, DeltaNet, SlidingWindow, Sink }

// Concrete impls: FlashAttnV2, PagedFlashAttn, DeltaNetBackend, LinearGdnBackend
```

### Expected Impact
- Refactor benefit only. Enables clean addition of §14 (FP8 KV) and §3 (paged) without
  further ballooning `llama_cuda.rs`.

---

## Cross-Reference to Existing Docs

| SGLang Topic | Cross-Ref |
|---|---|
| RadixAttention (§1) | `kernel-dispatch-system.md` §Cache reuse; `master-optimization-reference.md` #370, #382, #385 |
| Zero-Overhead Scheduler (§2) | `vllm_optimizations.md` §Continuous Batching; #306, #310, #314 |
| FlashInfer kernels (§3) | `llamacpp_optimizations.md` §Flash Attention; #322, #323 |
| Structured output (§4) | `master-optimization-reference.md` #240 (constrained decoding) |
| EAGLE speculative (§5) | `master-optimization-reference.md` #253, #268 |
| Chunked prefill (§6) | `vllm_optimizations.md` §Chunked Prefill; #454, #457 |
| Overlap scheduling (§7) | #468–#471 |
| Cache-aware router (§8) | Roadmap §Multi-GPU |
| Disaggregated prefill/decode (§9) | #455 |
| EPLB (§10) | #281, #282 (routing/gating) |
| CUDA graph capture (§11) | `llamacpp_optimizations.md` §CUDA Graphs |
| Batch invariance (§12) | New — testing infra |
| Length-bucketed scheduling (§13) | #304 |
| FP8 KV (§14) | `vllm_optimizations.md` §FP8; #131, #405 |
| DP-Attention (§15) | Roadmap §Multi-GPU |
| Attention backend registry (§16) | Refactor |

---

## Prioritized Adoption Order for infernix-rs (Single 4060)

**Tier 1 — Ship Now (highest ROI, single-GPU):**
1. §11 CUDA graph pre-warm + bucketing (a few dozen lines, +15% batch=1 decode)
2. §4 Structured output / JSON schema (unlocks tool-calling Ornith usage)
3. §14 FP8 KV cache (Ada-class 4060, doubles concurrent sessions)
4. §6 Chunked prefill (transforms tail latency, no throughput regression)

**Tier 2 — Substantial Effort, Substantial Payoff:**
5. §1 Global radix tree + LRU (major KV re-use, multi-turn chat)
6. §3 Paged flash-attn kernel (unblocks §1 at kernel level)
7. §2 Async scheduler thread (+15–25% steady-state decode)
8. §5 EAGLE speculative decoding (2–3× on Ornith)

**Tier 3 — Refactor & Foundations:**
9. §16 Attention backend registry (clean split)
10. §13 Length-bucketed scheduling (heterogeneous workloads)
11. §12 Batch invariance flag (dev/test)

**Deferred — Multi-GPU / Fleet:**
12. §7 Compute/comm overlap (only meaningful at TP > 1)
13. §8 Cache-aware router
14. §9 Disaggregated prefill/decode
15. §10 EPLB
16. §15 DP-Attention

---

## What SGLang Does That We Deliberately Skip

- **Python control plane**: SGLang runs the scheduler and tokenizer in Python. We keep both
  in Rust. Costs SGLang ~30–50 µs per request in overhead we don't pay.
- **PyTorch dependency**: SGLang requires torch for the model runner. We keep our
  handwritten CUDA kernels — smaller binary, no torch startup cost, no version conflicts.
- **`torch.compile`**: SGLang's decode path is compiled by inductor. We instead use raw
  CUDA graphs (§11) which are simpler and give comparable speedups on decode.
- **xgrammar as a C++ dependency**: We will implement grammar/schema compilation in pure
  Rust (§4). Slower to build, but avoids a C++ toolchain requirement for infernix users.

---

## Notes on the Apple Approach

SGLang confirms our thesis:
- **Zero-overhead scheduler + RadixAttention** are the two biggest wins over vLLM.
- **Structured output** is the biggest missing feature in llama.cpp.
- **CUDA graphs** are the biggest missing single-GPU optimization in both.

Adopting Tier 1 + Tier 2 gives us **all three axes** — llama.cpp's kernel efficiency,
vLLM's batching, SGLang's cache reuse + scheduling — without inheriting any of their
runtime dependencies. That's the whole point of the Rust rewrite.
