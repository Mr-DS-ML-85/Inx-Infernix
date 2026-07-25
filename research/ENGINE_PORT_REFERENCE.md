# Engine Port Reference

Port-grade notes on llama.cpp, vLLM and SGLang, read directly from the cloned
trees in `research/`. Every claim carries a `file:line` citation so it can be
re-checked without re-reading the whole codebase, and without spawning agents.

**Rule:** this file records *algorithms and decision logic*, never verbatim
source. Numeric constants that are part of a file format or a wire protocol are
reproduced exactly because they must match; kernel bodies are described, not
copied.

## Pinned upstream commits

| tree | commit | date |
|---|---|---|
| `research/llama.cpp` | `fd41bf65a2e0013b1ecafa832f8ce6f18b1753e8` | 2026-07-21 |
| `research/vllm` | `6e96891ba00d3d61a1eaa9c95bdd8d2663b183bd` | 2026-07-21 |
| `research/sglang` | `604b1507d249c0b89a8a0137d22b214c6d919e12` | 2026-07-21 |

Re-verify line numbers against these commits before trusting a citation.

---

# Part 1 — llama.cpp: quantized matmul dispatch

## 1.1 The dispatch ladder

`ggml_cuda_mul_mat` (`ggml/src/ggml-cuda/ggml-cuda.cu:1812-1852`) picks exactly
one of five paths, in this order. First predicate that fires wins.

1. **Hadamard shortcut** — if op param 1 is `GGML_HINT_SRC0_IS_HADAMARD` and the
   FWHT op accepts, use it (`:1815-1818`).
2. **cuBLAS forced** — if `src0` is a compute-buffer view whose allocation is
   larger than its logical size (`bad_padding_clear`), or `src1`/`dst` are not
   f32 (`:1823-1828`). The reason is specific and worth keeping: MMQ and MMVQ
   both read padding past the logical tensor end and require it zeroed, but
   zeroing a *view* would corrupt the parent tensor. inx does not have views
   over compute buffers, so this branch has no analogue.
3. **MMVF** — f16/bf16 vector kernel, `ggml_cuda_should_use_mmvf` (`:1833`).
4. **MMF** — f16/bf16 tile kernel (`:1839`).
5. **MMVQ** — quantized vector kernel, batch-size gated (`:1843`).
6. **MMQ** — quantized tile kernel using tensor-core MMA (`:1847`).
7. Fall through to cuBLAS (`:1851`).

MoE goes through `ggml_cuda_mul_mat_id` (`:1854`), which runs the same MMQ test
but passes the real expert count as `n_experts` (`:1884`).

## 1.2 The decision that explains the prefill gap

`ggml_cuda_should_use_mmq` (`mmq.cu:240-351`):

- Supported quant list is broad: Q1_0, Q4_0/1, Q5_0/1, Q8_0, MXFP4, NVFP4,
  Q2_K..Q6_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S, IQ4_XS/NL (`:247-274`).
- Then `mmq.cu:280-282`:

  > if `turing_mma_available(cc)` -> return true, unconditionally.

**RTX 4060 is Ada, cc 8.9, so `turing_mma_available` is true.** MMQ is therefore
always selected for quantized matmul on the target GPU. llama.cpp never touches
cuBLAS for Q4_K prefill on this card. The `ne11 < MMQ_DP4A_MAX_BATCH_SIZE`
threshold at `:293` is dead code on Ada; it only governs pre-Turing NVIDIA parts.

`ggml_cuda_should_use_mmvq` (`mmvq.cu:280+`) gates the *vector* path on small
`ne11`. The per-type thresholds shown are CDNA-tuned (`:284-320`); the NVIDIA
default is `ne11 <= MMVQ_MAX_BATCH_SIZE`.

So the real ladder on a 4060 for a Q4_K weight is:

```
ne11 <= 8   ->  MMVQ  (vector, dp4a, one Q8_1 activation column per lane group)
ne11 >  8   ->  MMQ   (tile, m16n8k16 int8 tensor-core MMA, stream-K)
```

### Where inx stands

inx implements the MMVQ half and **not** the MMQ half.

- `gpu_gemv_q4k_mmvq_ncols` (`crates/infernix-engine/src/llama_cuda.rs:5519`)
  accumulates up to `MMVQ_MAX_NCOLS = 8` pre-quantized Q8_1 activation columns
  against a single DRAM read of the weights. The kernel body is
  `gemv_q4k_mmvq_ncols_f32` (`crates/infernix-tensor/src/cuda.rs:4590`); the
  weight decode at `:4616-4635` genuinely happens once per block and is reused
  across all `ncols` columns at `:4638-4643`.
- `gpu_gemv_q4k_mmvq_n2` (`:5484`) is the 2-column special case.
- There is no tensor-core int8 GEMM anywhere in the tree.

**But the missing MMQ kernel is not the primary cause of the measured prefill
gap.** `generate_with_eos` prefills with a plain per-token loop
(`llama_cuda.rs:9061-9073`):

> for each prompt token: set embedding, call `self.forward(i)`

One full forward pass per prompt token, using the decode path. The batched
`ncols` kernel is never reached from prefill at all.

The arithmetic confirms it. Measured decode is 4.77 ms/tok; 512 x 4.77 ms =
2.44 s, against a measured pp512 wall time of 512 / 222.6 = 2.30 s. Prefill is
running the decode graph 512 times, and that alone accounts for essentially the
entire number.

Weight-bandwidth analysis says the same thing from the other side: a 0.5B Q4_K_M
model is roughly 400 MB of weights, so 64 chunk-passes would move 25.6 GB, about
95 ms at ~270 GB/s effective — 4 percent of the 2.30 s. Prefill is **not**
bandwidth-bound. It is bound by doing 512 sequential single-token forwards.

So the ordered fix is:

1. **Batched multi-token forward** (task #9, T-PrefBatch). Process N tokens per
   forward call. This alone converts 512 forwards into 512/N, and the existing
   `ncols` kernels already serve N up to 8.
2. **Raise `MMVQ_MAX_NCOLS`** past 8 once a batched forward exists to feed it.
   The cap is a per-thread register array, `float tmp[MMVQ_MAX_NCOLS]` at
   `cuda.rs:4609`, not anything fundamental.
   **Tried, measured, reverted — see "Step 2 result" below.**
3. **MMQ with tensor cores**, only after 1 and 2 are in and re-measured. At that
   point the workload is finally shaped like a GEMM and MMA can pay off.

Doing step 3 first would be building a fast kernel that nothing calls.

### Step 1 result — measured

Implemented as `forward_prefill_chunk` + the shared `prefill_prompt` entry point
in `llama_cuda.rs`. N = `PREFILL_MAX_N` = 8, per-token tail for the remainder.

`inx bench qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512`, RTX 4060:

| prefill path | pp512 tok/s | ms/tok | % of per-token DRAM ceiling |
|---|---|---|---|
| per-token (`INFERNIX_NO_PREFILL_BATCH=1`) | 218.1 | 4.58 | 36% |
| batched N=8 | 683.7 | 1.46 | 112% |

**3.14x.** The ceiling column is the load-bearing part: the ceiling is derived
from the weight bytes a *single-token* pass must move, so a batched pass reading
112 percent of it is direct physical evidence that one weight load is now serving
several columns. A timing artifact could not exceed that number.

The gap between 3.14x and the theoretical 8x is launch-bound work the batch does
not amortize: RoPE, KV store and attention stay per-column (they are position-
dependent and causal), and `gpu_fused_residual_rmsnorm` launches with
`grid=(1,1,1)` so it must run once per column. Folding that norm into a
rows-batched kernel indexed by `blockIdx.x` is the next cheap win.

A follow-up folded the per-column `fused_residual_rmsnorm` into a rows-batched
kernel (one block per row, `grid=(n,1,1)`), taking pp512 from 683.7 to **727.3
tok/s** at 118 percent of the per-token ceiling. Numerics were bit-identical
before and after, which is the check that matters: the rows kernel reproduces the
n separate launches exactly rather than approximating them. Cumulative **3.33x**.

### Step 2 result — negative, recorded so nobody retries it

Raising `MMVQ_MAX_NCOLS` 8 -> 16 (and `PREFILL_MAX_N` with it) does **not** help
on this model and card. Measured, same bench, steady-state runs:

| `MMVQ_MAX_NCOLS` | chunk N | pp512 tok/s |
|---|---|---|
| 8 | 8 | 726 (704.6 / 725.9 / 725.8) |
| 16 | 16 | 717 - 739 |
| 16 | 8 | 660 |

Width sweep at `MMVQ_MAX_NCOLS=16`: N=2 343, N=4 493, N=6 598, N=8 660, N=12 692,
N=16 717. The curve is saturating well before 8 — prefill stops being launch-bound
around there, so halving the chunk count again buys almost nothing.

Meanwhile the wider cap taxes *every* launch. `tmp[MMVQ_MAX_NCOLS]` has to be
indexed by fully unrolled compile-time constants to stay in registers; index it
with a runtime bound and nvcc spills it to local memory. So the cross-warp
reduction is unrolled over the full `MMVQ_MAX_NCOLS`, not the live `ncols`, and a
16-wide cap makes an 8-column chunk pay for 8 dead lanes. That is the 726 -> 660
row above, and it is why the best 16-wide result only ties the 8-wide one.

Getting both would need llama.cpp's approach: compile-time specializations
(`template<int ncols_dst>`) with a dispatch on the live width, so an 8-column
chunk runs 8-wide code. Since 16-wide at its best merely ties 8-wide, there is no
payoff to chase. **Left at 8.** Revisit only if a future change makes prefill
launch-bound again.

### Numerical status of the batched path

The batched path is not bit-identical to the per-token path, and should not be
expected to be: per-token takes the fused QKV / fused gate-up / fused
down+residual kernels, batched goes through `gemv_*_mmvq_ncols_f32` uniformly.
Both quantize activations to Q8_1 identically, so the difference is accumulation
order plus occasional Q8_1 rounding-boundary flips that compound across 24
layers.

Two measurements establish that this is float noise and not a bug
(`INFERNIX_PREFILL_VERIFY=1`, 68-token prompt, vocab 151936):

1. **The delta does not depend on N.** Chunk widths 1, 2, 4 and 8 all produce
   max|d| = 0.419180 — identical to the last printed digit. At N=1 the column
   packing, strides and multi-column kernel indexing are inert, so a packing bug
   would have to show up as N-dependence. It does not.

2. **The delta sits in the same regime as the engine's own pre-existing kernel
   disagreement.** `INFERNIX_NO_MMVQ=1` switches the per-token path onto the
   unified `gemv_bigrows_256_f32` family — a second, independently written and
   already-shipping implementation of the same math:

   | pair | max abs | rms | top-1 |
   |---|---|---|---|
   | mmvq vs no-mmvq (both pre-existing) | 0.290 | 0.0602 | agree |
   | mmvq vs batched N=8 | 0.419 | 0.0933 | agree |
   | no-mmvq vs batched N=8 | 0.423 | 0.0907 | agree |

   All three are mutually roughly equidistant against a logit scale of |max| =
   10.28. The batched path is a third point at a comparable distance from both,
   not a corrupted derivative of either.

Practical consequence, stated plainly: under greedy decode the batched and
per-token paths agree on the first token but drift apart later in a generation
(observed around token 30 of 80). Both outputs stay fluent and on-topic. This is
the same class of drift the engine already accepts between its two existing GEMV
paths — it is just newly visible because the A/B is now easy to run.

## 1.3 MMQ kernel structure

Constants (`mmq.cuh:8-118`):

| name | value | meaning |
|---|---|---|
| `MMQ_DP4A_MAX_BATCH_SIZE` | 64 | max batch for the dp4a fallback when fp16 tensor cores exist |
| `MMQ_ITER_K` | 256 | K elements consumed per outer iteration |
| `MMQ_ITER_K_FP4` | 512 | same, for the FP4 types |
| `MMQ_NWARPS` | 8 | warps per block |
| `MMQ_TILE_NE_K` | 32 | K-extent of one shared-memory tile |
| `MMQ_TILE_Y_K` | `MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI8_1` | y-tile stride, includes room for the Q8_1 scale words |

The tile K-extent is deliberately decoupled from warp size (`mmq.cuh:108-112`)
so the same code compiles for 32-lane NVIDIA and 64-lane AMD warps. Quantized
data in K is always a multiple of 32.

### Per-type shared-memory budget

`MMQ_DP4A_TXS_*` macros (`mmq.cuh:362-371`) give the `tile_x_sizes` for each
quant as a triple `{qs, dm, sc}` — quantized payload, per-block scale/min pairs,
and (for the K-quants) the 6-bit sub-scale bytes. Q4_K is
`{I*32 + I, I*32/QI4_K, I*32/8 + I/8}` (`:369`). The `+ I` terms are the
skew padding that avoids shared-memory bank conflicts on the row stride; every
type pays it.

### The inner loop

`mul_mat_q_process_tile` (`mmq.cuh:818-891`) is the whole algorithm:

1. Zero an accumulator held entirely in registers:
   `float sum[J*I / (nwarps*warp_size)]` (`:847`). Register-resident
   accumulation is why the kernel is compute-bound rather than
   shared-memory-bound.
2. Loop over K in steps of `blocks_per_iter = ITER_K / qk` (`:845, :851`).
3. `load_tiles(...)` stages the *weight* tile into shared memory (`:852`).
4. Stage the first half of the activation tile, `__syncthreads`, `vec_dot(...,
   0)`, `__syncthreads` (`:853-867`).
5. Stage the second half at offset `sz`, `__syncthreads`, `vec_dot(...,
   MMQ_TILE_NE_K)`, `__syncthreads` (`:869-883`).
6. `write_back(...)` — to `dst` normally, or to `tmp_fixup` when this block only
   computed a partial tile (`:886-890`).

Steps 4 and 5 are a hand-rolled double buffer: the weight tile is loaded once
per outer iteration and consumed twice, halving weight traffic relative to a
naive one-tile-per-vec_dot loop.

`load_tiles`, `vec_dot` and `write_back` are selected at compile time per
`(type, J, fallback)` (`:829-831`). That is the same idea as inx's
model-conditional kernel loading (task #30/#59), except llama.cpp resolves it
in the C++ type system at build time rather than at model-load time.

### Stream-K partitioning

`mmq.cuh:894` cites arXiv 2301.03598. Blocks are assigned equal-sized *ranges of
K* rather than whole output tiles, so a block may start mid-tile and finish
mid-tile. Partial results go to `tmp_fixup` (`:887`) and a second, much smaller
kernel (`:1137-1271`) reduces them into `dst`. This is what keeps every SM busy
when the output tile count does not divide evenly by the SM count — the usual
failure mode of a naive tiled GEMM on a small GPU like a 4060 (24 SMs).

The fixup kernel launches with half the threads of the main kernel
(`__launch_bounds__(nthreads/2, 1)`, `:1138`) and accumulates with `+=` into
`dst` (`:1239, :1271`) rather than overwriting.

## 1.4 Port plan for inx

To close the prefill gap the ordered work is:

1. **Q8_1 activation tiling in the MMQ layout.** Not the same as the existing
   MMVQ Q8_1 buffer: MMQ wants `block_q8_1_mmq` with the scale words interleaved
   at `MMQ_TILE_Y_K` stride (`mmq.cuh:118, :849`).
2. **A `load_tiles` for Q4_K** producing the `{qs, dm, sc}` layout of
   `MMQ_DP4A_TXS_Q4_K` (`mmq.cuh:369`) with the anti-bank-conflict skew.
3. **`vec_dot` on `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`.** This is
   the piece with no existing analogue in inx. cudarc can launch it via NVRTC;
   the PTX mnemonic is available on sm_75+.
4. **Register-resident accumulate + double-buffered y-tile** exactly as
   `:851-884`.
5. **Stream-K + fixup** last. It is a scheduling optimization on top of a working
   tiled GEMM; a plain tile-per-block version is correct, just leaves SMs idle.

Steps 1-4 alone should move pp512 by an order of magnitude. Step 5 is the final
20-30 percent on a low-SM-count card.

---

# Part 2 — vLLM: scheduling and prefix cache

## 2.1 The one abstraction that unifies four features

`vllm/v1/core/sched/scheduler.py:425-432` states the invariant plainly. Every
request carries two numbers:

- `num_computed_tokens` — how far the KV cache has been filled
- `num_tokens_with_spec` = `len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`

Each step the scheduler hands out token allowances so that `num_computed_tokens`
catches up to `num_tokens_with_spec`. The source comment notes this single
formulation covers chunked prefill, prefix caching, speculative decoding, and a
future "jump decoding" optimization.

This is the design insight worth taking, more than any individual kernel. inx
currently treats prefill and decode as two different code paths
(`llama_cuda.rs:8956` generate = prefill loop then decode loop). Under vLLM's
model there is no distinction: a step schedules N tokens for a request, and
N happens to equal the whole prompt, or a chunk of it, or 1, or `1 + num_spec`.

## 2.2 Scheduling loop

`schedule()` at `:434-...`:

- `token_budget = self.max_num_scheduled_tokens` (`:441`), which defaults to
  `scheduler_config.max_num_batched_tokens` (`:114`).
- **Running requests are scheduled first** (`:465-467`), draining budget, then
  waiting requests (`:665`). Prioritizing running over waiting is what bounds
  tail latency: an in-flight decode never starves behind a new long prompt.
- Per request, `num_new_tokens = request.num_tokens - num_computed_tokens`
  (`:498-502`, `:835`), then clamped three times:
  1. `long_prefill_token_threshold` if set (`:503-504`, `:855-857`)
  2. `token_budget` (`:505`, `:869`)
  3. model-specific limits, e.g. `_mamba_block_aligned_split` for hybrid
     recurrent models (`:535-537`)
- If chunked prefill is **disabled** and the request does not fit the remaining
  budget, scheduling stops rather than partially admitting it (`:861-867`).
- Preemption returns budget: `token_budget += num_scheduled_tokens.pop(...)`
  (`:581`).

### CUDA-graph-preserving padding

`:837-853` is subtle and directly relevant to the Tier-1 CUDA graph work. When
spec decode is on and a decode request would be scheduled with exactly 1 token,
vLLM inflates it to `1 + num_spec_tokens` so the batch shape stays uniform and
the captured full-graph replay remains valid. If the padded size does not fit
the budget it declines to schedule at all (`:851-852`) — *"prefer to not
schedule than schedule un-padded"*. Shape stability is treated as more valuable
than one extra request per step.

The lesson for inx: pick the graph bucket first, then pad the batch up to it.
Do not capture a graph per observed batch size.

## 2.3 Prefix cache: chained block hashing

`vllm/v1/core/kv_cache_utils.py:596-622`. Block hash is

```
H(block_i) = hash_fn( (H(block_{i-1}), tuple(token_ids_in_block_i), extra_keys) )
```

with `H(block_{-1})` replaced by a process-global `NONE_HASH` (`:617-618`).
`NONE_HASH` is 32 random bytes when `PYTHONHASHSEED` is unset, or a hash of the
seed when set (`:111-114`) — the randomization prevents cross-request hash
collisions from being attacker-controllable.

`extra_keys` carries anything that makes otherwise-identical tokens produce
different KV: LoRA id, multimodal inputs, cache salt.

Block metadata is `KVCacheBlock` (`:117-135`): `block_id`, `ref_cnt`,
`_block_hash`, and `prev_free_block`/`next_free_block` forming an intrusive
doubly-linked free list. The free list is what makes eviction O(1).

### vLLM chained hash vs SGLang radix tree

Both give prefix reuse. The tradeoff:

| | vLLM chained hash | SGLang radix tree |
|---|---|---|
| lookup | O(1) per block, dict | O(depth) tree walk |
| granularity | block (16 tokens typical) | token |
| partial block reuse | no | yes |
| eviction | LRU over free list | LRU over leaves |
| implementation | ~1 file | tree with refcounted nodes |

For inx the chained-hash form is the better first target: it is far simpler, and
at block size 16 the wasted-prefix tail averages 8 tokens, which is noise next
to a 512-token prompt. `crates/infernix-engine/src/radix_cache.rs` already
exists in the tree — it should be checked against this before more work goes in.

---

# Part 3 — SGLang: graph capture and CPU/GPU overlap

## 3.1 CUDA graph bucket ladder

`_generate_decode_cuda_graph_batch_sizes`
(`python/sglang/srt/server_args.py:4191-4222`). The default non-spec ladder is

```
[1, 2, 4, 8, 12] + range(16, 257, 8) + range(272, 512, 16) + range(512, max_bs+1, 32)
```

(`:4201-4206`). With spec decode on, the low end is denser because padding a
small batch wastes proportionally more work (`:4209-4215`):

```
range(1, 9, 1) + range(10, 33, 2) + range(40, 65, 4) + range(72, 257, 8) + range(272, max_bs+1, 16)
```

`max_bs` is always appended if missing (`:4219-4220`), and
`--disable-cuda-graph-padding` degenerates to every integer (`:4197-4198`).

The shape of the ladder is the point: **fine at the bottom, coarse at the top.**
Padding 3 to 4 wastes 25 percent; padding 500 to 512 wastes 2.4 percent. Uniform
bucketing would either explode capture count or waste badly at small batch.

`get_batch_sizes_to_capture` (`model_executor/runner/base_cuda_graph_runner.py:58-103`)
then filters the ladder by alignment: two-batch-overlap forces even sizes
(`:75-77`), tensor-parallel gather forces multiples of `attn_tp_size` (`:79-80`),
and everything is clamped to `req_to_token_pool.size` (`:94`). If the pool is
smaller than every ladder entry, the pool size itself is appended so at least one
graph gets captured (`:87-90`).

### For inx

inx is single-GPU with no TP, so the alignment filters collapse away. The
directly usable piece is the ladder shape plus the rule from vLLM 2.2: choose
bucket first, pad batch to it, never capture per observed size. For an 8 GB card
running one to a handful of concurrent requests, a ladder of
`[1, 2, 4, 8, 12, 16, 24, 32]` covers the realistic range at roughly 8 captures.

## 3.2 FutureMap — the zero-overhead scheduler

`python/sglang/srt/managers/overlap_utils.py:232-291`.

The problem: naively, iteration N+1's batch cannot be built until iteration N's
sampled token id is known, and that id lives on the GPU. A device-to-host copy
plus sync per step serializes CPU and GPU, and on small models the CPU work
(scheduling, batch assembly, sampling params) is comparable to the GPU forward.
This is exactly inx's decode profile: 4.77 ms/tok end-to-end where the graph
itself is far less.

The fix is to never move the token to the host at all. `FutureMap` keeps
GPU-resident buffers indexed by *request pool index* rather than batch position:

- `output_tokens_buf`, `new_seq_lens_buf`, both shape `(req_pool_size,)`
  (`:257-269`)
- forward writes into them via `publish` / `stash`; the next iteration reads via
  `resolve_forward_inputs` / `resolve_seq_lens_cpu` (`:233-234`)

So iteration N+1's input tensor is built as a *gather from a buffer slot that
iteration N will have written by the time the kernel runs*. The CPU enqueues
N+1 while N is still executing. No host round-trip, no sync.

Three implementation details that matter for a port:

1. **Slot 0 mirrors the KV padding row** (`:245-246`), so a CUDA-graph-padded
   batch whose extra entries all point at `req_pool_idx == 0` reads harmless
   values instead of garbage. This is what makes graph padding and the future
   map compose.
2. **Poisoned init under debug** (`:255-262`): buffers fill with `-1` so any
   gather from an unwritten row is caught immediately. Worth replicating — this
   class of bug is otherwise silent and produces plausible-looking wrong tokens.
3. **Pinned host mirror on a private stream** (`:270-281`): when sequence lengths
   genuinely are needed on the host, the D2H pull runs on a separate stream and
   is gated only on publish, keeping it off the schedule stream. The comment
   notes this recovers occupancy lost to a CUDA-only write-after-read barrier.

`FutureMap` is the single highest-leverage idea in SGLang for inx's decode path,
because inx's measured 4.77 ms/tok on a 0.5B model is dominated by exactly the
serialization this eliminates.

---

# Part 4 — Synthesis: what to port, in order

Ranked by measured gap on the target hardware (RTX 4060, 8 GB), not by how
interesting the technique is.

| # | Item | Source | Expected effect | Cost |
|---|---|---|---|---|
| 1 | Batched multi-token forward | own gap, see 1.2 | **DONE — pp512 218 -> 726 tok/s, 3.33x measured** | high |
| ~~2~~ | ~~FutureMap-style CPU/GPU overlap~~ | SGLang 3.2 | **measured moot: `decode_real` == `graph_raw`, CPU is already fully hidden (see 4.1)** | medium |
| 1b | Q5_0 gate/up kernel routing + mmvq fused gate+up | own gap, see 4.1 | **DONE — tg128 280 -> 408 (routing) -> ~430 tok/s (fused mmvq), +54% cumulative measured** | low |
| 1c | Lane-parallel decode attention (`_v2`) | own gap, see 4.1 | **DONE — kernel 10.46 -> 5.47 us (1.91x), tg128 ~437 -> ~463 tok/s, +5.9% measured (6/6 A/B pairs)** | low |
| 1d | 4 rows in flight in the Q5_0 LM head | own gap, see 4.1 | **DONE — kernel 456 -> 384 us (205 -> 244 GB/s, 90% of roof), +2.7% measured (5/6 A/B pairs), bit-exact** | low |
| 1e | Fuse the small-kernel soup (quantize_q8_1 into norms, add_f32, RoPE/cache-store) | own gap, see 4.1 | **PARTIAL — redundant launches removed: quantize_q8_1 108 -> 84/token (+0.85% measured, p ~ 0.015), Q/K/V bias 36 -> 12/token (~23 us/token of GPU time, end-to-end unresolved). Genuine fusion (quantize into norms, RoPE/cache-store) still open** | medium |
| 3 | CUDA graph bucket ladder + pad-to-bucket | SGLang 3.1 + vLLM 2.2 | removes per-launch CPU cost | medium |
| ~~4~~ | ~~Raise `MMVQ_MAX_NCOLS` past 8~~ | llama.cpp 1.2 | **tried: no gain, reverted (see 1.2 "Step 2 result")** | low |
| 5 | Unified token-budget scheduler | vLLM 2.1 | enables chunked prefill and continuous batching at once | medium |
| 6 | MMQ int8 tensor-core GEMM for Q4_K | llama.cpp 1.3 | the remaining prefill gap after 1+4 | high |
| 7 | Chained block-hash prefix cache | vLLM 2.3 | large win on repeated prefixes only | low |
| 8 | Stream-K partitioning for MMQ | llama.cpp 1.3 | final 20-30 pct of item 6 on a 24-SM card | medium |

Item 3 depends on nothing. Item 5 should land before 7 because the prefix
cache needs the scheduler's `num_computed_tokens` abstraction to express a
partial hit.

**Re-measure after item 1 before starting item 6.** The MMQ port is the most
expensive item on this list and its value depends entirely on where prefill
lands once it stops running the decode path per token.

## 4.1 Decode: the a-priori ranking was wrong, profile first

This table originally ranked FutureMap CPU/GPU overlap as the largest single
decode win. Measurement says it is worth nothing on this workload:

```
tg128 decode_raw  (GPU)   262.3 tok/s
tg128 graph_raw   (GPU)   280.2 tok/s
tg128 decode_real (user)  279.7 tok/s
```

`decode_real` (what a user experiences, including all host-side work) equals
`graph_raw` (pure GPU). There is no exposed CPU time left to hide, so a
scheduler that hides CPU time buys nothing. The decode gap was never
scheduling; it was DRAM efficiency.

Finding that required real per-kernel attribution rather than reasoning.
`ncu` is unusable here (`ERR_NVGPUCTRPERM`, needs a root modprobe config), so
use `nsys`, which needs no elevated permissions:

```
nsys profile -o /tmp/inxprof --force-overwrite true -t cuda \
     --cuda-graph-trace=node ./target/release/inx bench "$M" -p 0 -n 128
# if auto-import fails, the .qdstrm is still valid:
/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i /tmp/inxprof.qdstrm
nsys stats --report cuda_gpu_kern_sum /tmp/inxprof.nsys-rep
```

`-p 0` skips prefill so the profile is pure decode.

### What it showed (qwen2.5-0.5b-instruct-q4_k_m, 24 layers)

| kernel | % GPU | per token |
|---|---|---|
| `gemv_fused_gate_up_unified_f32` | 53.7 | 1.871 ms |
| `gemv_q5_0_lmhead` | 12.2 | 424 us |
| `flash_attn_decode_pos_f16kv` | 7.6 | 265 us |

Kernel totals summed to 3.48 ms/token against 3.57 ms measured, so the
attribution accounts for essentially all decode time.

Converting to bandwidth is what makes the result actionable. This model has
hidden 896, intermediate 4864, gate+up in Q5_0 (22 B per 32 weights), so
gate+up moves 5.99 MB/layer, 143.8 MB/token:

| kernel | bytes/token | time | achieved | % of 272 GB/s |
|---|---|---|---|---|
| fused gate+up | 143.8 MB | 1.871 ms | 77 GB/s | **28%** |
| `gemv_q5_0_lmhead` | 93.6 MB | 424 us | 220 GB/s | 81% |

Same card, same quant family, same run: one kernel reaches 81% of peak and
the dominant one reaches 28%. That gap is a property of the kernel, not the
hardware.

### Root cause

`gpu_fused_gate_up` has three tiers, and Q5_0 qualified for none:

1. mmvq fused gate+up (`gpu_gemv_q4k_mmvq_gate_up`) — gated `Q4_K` only.
2. `gemv_bigrows_256_gate_up_f32` — persistent grid, activation quantized once
   per block into shared memory. Implements `format_id` 0 (Q4_K, 144 B/256w)
   and 3 (Q6_K, 210 B/256w). Q5_0 is 176 B/256w with a scale every 32 weights,
   so it matches neither layout.
3. `gemv_fused_gate_up_unified_f32` — the legacy one-warp-per-row fallback.

Q5_0 fell to tier 3. The comment above tier 2 already records that this same
design was fixed for Q4_K, where it had been "41% of decode time at 28% peak
DRAM" — the identical symptom, diagnosed and fixed once, then left in place
for Q5_0.

### Fix and result

Decline fusion for Q5_0 and let the caller's existing fallback (two `gpu_gemv`
calls plus `gpu_silu_mul`) run, so both projections use the already-efficient
`gemv_q5_0_mmvq_q8_1_f32`. Fusion saves two launches; tier 3 gives up far more
bandwidth than those launches cost.

```
tg128 graph_raw    278.9 -> 407.5 tok/s
tg128 decode_real  279.9 -> 407.6 tok/s   (+45.6%)
% of memory-bound ceiling  46% -> 67%
```

Numerics: greedy output diverges between the fused and unfused paths, but a
third independent implementation (`INFERNIX_NO_MMVQ=1`) diverges from both.
Mutual divergence is the float-noise signature; a real bug would leave the new
path an outlier while the other two agreed. Autoregressive greedy decoding
amplifies any single logit flip into a completely different continuation, so
comparing generated TEXT past the first divergence is uninformative by
construction — compare implementations pairwise, or compare logits.

### Resolved: Q5_0 mmvq fused gate+up (was "Still open")

The follow-up shipped as `gemv_q5_0_mmvq_gate_up_silu_mul_nrows2_f32` in the
`gemv_q4k_mmvq` module — the mmvq fusion (quantize activation once, stream it
once against gate AND up, silu*mul inline), not the bigrows arm originally
sketched. Rationale: post-fix profiling showed the unfused route's cost was
duplicated activation work (`quantize_q8_1` at 132 launches/token,
`gemv_q5_0_mmvq` at 96), which is exactly what mmvq has_fusion removes; a
bigrows arm would have been a third dot-product implementation to validate.

Design notes: nwarps=2 (64 threads), NOT the dense Q5_0 kernel's nwarps=4 —
blocks_per_iter = 2*2*32/4 = 32, and gate/up cols on the models hitting this
path are small (Qwen2.5-0.5B: 896 cols → 28 q5_0 blocks), so at nwarps=4 half
the block would never see a q5_0 block. nrows_per_block=2 per the T25 pattern.

Measured against the acceptance bar (RTX 4060, qwen2.5-0.5b q4_k_m, tg128
graph_raw, 4 alternating A/B pairs): fused 421.6/432.1/430.1/433.2 (mean
429.3) vs unfused 407.1-423.3 (mean 413.9). Fused won every pair: **+3.7%
over unfused, +5.4% over the 407.5 bar, 279.9 → ~430 tok/s cumulative**
(+54% for the whole Q5_0 gate/up campaign). Correctness: greedy output is
byte-identical to the unfused path over 48 tokens — stronger than the
float-noise pairwise test needed for the routing fix.

A/B levers: `INFERNIX_NO_FUSED_Q5_0_MMVQ=1` → unfused mmvq;
`INFERNIX_FORCE_FUSED_Q5_0=1` → legacy one-warp-per-row kernel (278.9).

The general lesson: rank decode work by profile, not by architecture
literature. Two of the top three decode kernels here are not what any of the
three reference engines would have pointed at.

### Resolved: lane-parallel decode attention (`flash_attn_decode_pos_f16kv_v2`)

After the gate+up fix, `flash_attn_decode_pos_f16kv` was the #3 decode kernel
at 10.46 us median / 11.2% of decode GPU time while touching only ~33 KB of
KV — nowhere near bandwidth-bound. Cause: v1 gives one KV position to a whole
WARP per iteration, so every position pays a 5-step shfl reduction chain plus
two serial `expf`; grid is num_heads only (14 blocks on 24 SMs). Pure
dependent-chain latency.

v2 gives one KV position to each LANE: 32 positions retire per warp iteration
behind ONE `__shfl_xor_sync` max-reduce, ONE sum-reduce and 32 parallel
`expf`. V is then accumulated by broadcasting each lane's `p_j` with
`__shfl_sync` while lanes span `d` (coalesced). Same smem layout, signature
and cross-warp combine as v1, so the launcher only swaps the function name.

Two corrections were needed after the first working version, both found by
profiling rather than by reading the code:

1. **Position map.** The obvious "warp w owns the contiguous tile
   `[32w, 32w+32)`" is wrong for decode: at short contexts only `ceil(kv/32)`
   of the 8 warps have any work, so v2 initially measured *worse* than v1
   (21.47 us median). The fix is a warp-strided map,
   `j = warp + num_warps*(32*iter + lane)` — a complete partition of
   `[0, kv_len)` in which every warp is live from `kv_len >= num_warps`.
   That alone took the kernel to 8.74 us.
2. **Load width.** Both inner loops read f16 one `unsigned short` at a time.
   Widening K to `uint4` (8 halves/load, plus a second accumulator to break
   the serial FMA chain) and V to `unsigned int` (2 halves/load) took it to
   5.47 us. Guarded on `head_dim % 8 == 0` — a warp-uniform branch on a
   kernel arg, with the scalar loop kept as the general path. The V rewrite
   changes the `o_w` slot layout, so the `s_O` scatter is branched to match;
   getting that wrong is silent-wrong-output, which is why the numerical test
   below covers head_dim 128 (2 slots per lane) specifically.

Correctness: v2's greedy output diverges from v1 at token ~24 on the smoke
prompt, and the usual mutual-divergence triangle came back INCONCLUSIVE (an
unrelated FFN perturbation flipped nothing over the same horizon), so the
divergence could not be dismissed as float noise by text comparison. Settled
instead by `crates/infernix-tensor/tests/attn_decode_v2.rs`: an f64 CPU
online-softmax reference evaluated on the SAME f16 bits the kernels read, so
quantization error cancels and only summation order remains. Across
geometries (14q/2kv/64, 8/8/64, 8/2/128) x kv_len (1, 31, 32, 33, 255, 256,
257, 300) both kernels sit at 2e-8..9e-8 max abs error — the f32 rounding
floor — and v2 is within a small factor of v1 everywhere. A real indexing or
masking bug lands at O(0.1..1); the token-24 flip is noise.

Measured (RTX 4060, qwen2.5-0.5b q4_k_m, tg128 graph_raw, 6 alternating A/B
pairs, both orders): v2 mean 463.3 vs v1 mean 437.4, **v2 won 6/6, +5.9%**.
Kernel level, same build: **10.46 -> 5.47 us median (1.91x), 11.2% -> 5.7% of
decode GPU time.** Cumulative decode 279.9 -> ~463 tok/s.

A/B lever: `INFERNIX_NO_FA_V2=1` → v1. The launcher also falls back to v1 if
`flash_attn_decode_pos_f16kv_v2` is missing from the module, so a stale PTX
cache costs speed, never correctness.

### Resolved: 4 rows in flight in the Q5_0 LM head

With attention fixed, `gemv_q5_0_lmhead` became the #2 decode kernel (25.7%,
456 us median for 93.6 MB = 205 GB/s = 75% of roof) — notably *worse* than the
fused gate+up sitting right next to it at 87%. An earlier note in
llama_cuda.rs claimed 81%; the honest re-measurement is 75%.

Same root cause as the attention kernel, in different clothing: not enough
bytes in flight per warp.

1. `if (row >= rows) break;` gave the row loop an unknown trip count, so nvcc
   could neither unroll it nor software-pipeline row r+1's loads underneath
   row r's reduction. Hoisting the bound into an `r_end` computed before the
   loop restores both.
2. One row is only `22*num_blocks` bytes per warp — 616 B at cols=896 — and
   each row ends in a 5-step dependent shfl chain. Retiring FOUR rows per
   iteration with four independent accumulators quadruples in-flight bytes and
   lets the four reduction chains interleave. The four rows are adjacent in
   memory, so locality improves too.

Verification here is stronger and cheaper than for attention: the per-row
accumulation order is unchanged, so the result must be **bit-exact**, and
greedy output over 160 tokens is byte-identical. When a change is a pure
scheduling rearrangement, demand bit-identity — reserve the f64-reference
machinery for changes that genuinely reassociate sums.

Measured: kernel **456 -> 384 us median (205 -> 244 GB/s, 75% -> 90% of
peak)**; end to end tg128 graph_raw over 6 alternating A/B pairs in both
orders, 464.5 vs 452.5 mean, new won 5/6, **+2.7%**.

### Where decode stands after both fixes

Every large GEMV is now within 10-17% of the 272 GB/s roof — lmhead 90%,
gate+up 87%, Q6_K down_proj 83%, Q4_K 83%. There is no longer a single fat
kernel to fix. The remaining structural cost is the **small-kernel soup**:
`quantize_q8_1` (108 launches/token, ~110 us), `add_f32` (60/token, ~60 us),
`rms_norm` + `fused_residual_rmsnorm` (~124 us), the two RoPE/cache-store
kernels (~50 us) and `store_to_cache_pos` (~21 us) — together ~17% of decode
GPU time in kernels that each move almost nothing and run at the ~1 us
launch floor. That is a fusion problem (items K1/K5), not a bandwidth problem,
and it is the correct next target.

### Resolved: the redundant launches in the small-kernel soup

Two of the soup entries turned out to be pure redundancy rather than genuine
work, and kernel-count arithmetic found both. On Qwen2.5-0.5B q4_k_m only 12 of
24 layers take the fused-QKV path — `q4_k_m` stores `attn_v` as Q8_0 while q/k
are Q5_0 — which the profile confirms exactly: `gemv_fused_qkv_q5_0_bias` runs
12x/token and `gemv_q8_0_mmvq` runs 12x/token. The other 12 layers fell back to
three separate `gpu_gemv` calls, and that fallback was paying twice over.

**Q8_1 activation quantized three times.** Q, K and V all read the same normed
activation, but each `gpu_gemv` quantized it itself. The old total closes
exactly as 36 (QKV) + 24 (o_proj) + 24 (gate_up) + 24 (down) = 108 per token.
Splitting `gpu_gemv`'s mmvq fast path into `mmvq_eligible` + a prequant dispatch
lets a caller quantize once and run all three projections against it:

- `quantize_q8_1_f32_blocks` 108 -> 84 launches/token (measured 11,220
  instances = 129 decode steps x 84 + 384 prefill, was 14,040)
- tg128 474.57 -> 478.62 tok/s, **+0.85%**, 8 wins / 1 loss / 1 tie over 10
  alternating pairs in both orders, paired t = 3.01, p ~ 0.015
- greedy output byte-identical over 160 tokens

**Q/K/V bias added in three launches.** The three bias vectors total ~4.6 KB, so
each `add_f32` was almost pure launch overhead. `add_bias3_f32` flattens them
into one grid, 36 -> 12 launches/token:

- `add_f32` 9,924 -> 5,280 instances (graph portion 60 -> 24 per token; the
  remaining 24 are the o_proj residual adds), `add_bias3_f32` 0 -> 1,548
- GPU time for the two combined 9.585 ms -> 6.553 ms = ~23 us/token, ~1.1% of
  the 2107 us/token budget
- **end-to-end NOT resolved**: 9 wins / 7 losses over 16 alternating pairs,
  mean -0.6 tok/s, median +0.85, paired t ~ -0.2. Heavy background CPU load
  during that batch pushed the paired-diff sd to 16.4 (vs 4.3 in the quiet
  batch above), so a ~1% effect sits below the available resolution. Kept
  because it is bit-exact and strictly removes work — the wall-clock claim is
  left open rather than asserted, and should be re-measured on an idle machine.

The lesson both share: on a decode step at the launch floor, redundancy is
invisible in per-kernel timings and only shows up in *launch counts per token*.
Dividing instance counts by the token count and checking that the arithmetic
closes against the layer count is what located both.

## Deliberately not ported

- **cuBLAS / hipBLAS fallbacks.** inx is pure Rust by constraint; the fallback
  path in `ggml_cuda_mul_mat:1851` has no analogue and needs none, because MMQ
  covers every quant inx supports.
- **The `bad_padding_clear` branch** (`ggml-cuda.cu:1823`). inx has no views over
  compute buffers.
- **AMD-specific MMQ thresholds** (`mmq.cu:296-351`). Dead code on Ada.
- **torch.compile integration** (SGLang `:98-102`). No analogue in a Rust engine.

