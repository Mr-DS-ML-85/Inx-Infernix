# inx — Algorithm & Math Port Roadmap

**Companion to `ROADMAP.md`.** That file answers *what to build and when*.
This file answers *what is the actual math, and where does it go in this tree*.

Scope: full feature parity with **llama.cpp**, **vLLM** and **SGLang**, achieved
by porting the algorithms and the mathematics — never the source. Pure Rust,
NVRTC-compiled CUDA C kernel strings, zero third-party libraries, no cuBLAS, no
cuDNN, no CUTLASS, no Python, no C++ in this tree.

Written 2026-08-02. Supersedes the roadmap fragments in `ENGINE_PORT_REFERENCE.md`.

---

## 0. Attribution discipline (read before writing a line of code)

| Allowed | Not allowed |
|---|---|
| Reading a paper or a reference implementation to understand an algorithm | Copying source files, functions, or kernel bodies |
| Re-deriving the math and implementing it in Rust/NVRTC from the derivation | Translating a C++ function line-for-line |
| Matching on-disk **file-format constants** (GGUF magic, block layouts, quant superblock geometry) — these are wire formats, parity is mandatory | Matching internal identifiers, comment text, or code structure |
| Citing the upstream file/line in a Rust doc comment as a *reference* | Presenting ported work as independently invented |

Every algorithm below is stated as **math first**. If a section cannot be
implemented from its equations alone, the section is incomplete — fix the
section, do not go read the C++.

---

## 1. Measured baseline — the numbers this roadmap has to beat

**Model:** Ornith-1.0-9B Q4_K_M (`arch=qwen35`, n_embd 4096, 32 layers = 24 Gated-DeltaNet + 8 standard-attention, dense FFN 12288, vocab 248320)
**Hardware:** RTX 4060 8 GB, peak DRAM 272 GB/s
**Command:** `inx bench` pp512/tg128, 3 reps, `-c 4096`

| Metric | Measured | % of memory-bound ceiling |
|---|---|---|
| pp512 (prefill, dense 9B) | 39.1 → **130.9 tok/s** after D2 (§1.1). Reference implementations reach ~300-1000 on this GPU; the gap is §5.2. | 79 % |
| tg128 `decode_raw` (GPU only) | 38.8 tok/s, 25.78 ms, p95 26.38, p99 27.11 | 79 % |
| tg128 `graph_raw` | 39.7 tok/s, 25.18 ms, p95 26.12 | 80 % — **`captured=false`** |
| tg128 `decode_real` (what a user sees) | 40.2 tok/s, 24.90 ms, p95 26.14 | 81 % |
| TTFT | 1.4 ms | — |
| VRAM / RAM | 630 MB / 5739 MB | — |

Small-model reference on the same box: qwen2.5-0.5B Q4_K_M at ~30.4 tok/s in
`run` before this session's work; the 9B at 40.2 tok/s is the current headline.

### 1.1 Four defects found while auditing that output

These were confirmed by reading code, not guessed. **All four are now fixed** —
status per defect below. The measurements that follow each fix are from this
machine, after the fix, not projections.

---

**D1 — CUDA graphs are structurally disabled on the entire qwen35 family.** FIXED (`a2d0cd0`).

`crates/infernix-engine/src/llama_cuda.rs:10208`

```rust
// qwen35moe: no CUDA graph; embedding is host-dequant inside the forward.
if self.qwen35moe.is_some() {
    self.qwen_token = token;
    return self.forward(pos);
}
```

`embed_and_forward_graph` returns before it can ever reach
`capture_decode_graph`, so `graph_captured` stays `false` (set at the qwen35
constructor, `llama_cuda.rs:4412`) and pass 2 of the benchmark silently measures
the *same* code path as pass 1. The 39.7 vs 38.8 tok/s difference is run-to-run
noise, not a graph win. The feature table's claim "CUDA Graphs: wired
(always-on for decode forward)" is true for the generic Llama path and false
here.

Root cause is the token embedding: qwen35 dequantizes it on the host from
`Qwen35MoeData::tok_host`, and host work cannot be inside a capture region.
`capture_decode_graph` already handles the analogous CPU-MoE case at
`llama_cuda.rs:9991-9998` by pinning `graph_captured = true` with
`decode_graph = None`.

*Fix applied:* rather than moving the ~834 MB embedding table to the GPU (it
would consume most of the free VRAM on an 8 GB card), the step was split the way
the generic path already splits it — a host **prologue** holding the embedding
row dequant, the `pos_buf`/`pos4` uploads and the pos-0 recurrent-state reset,
and a pure-device **body** that opens with a device-to-device copy and is what
gets captured. Two further changes were required: the f32 KV branch took
`pos * kv_dim` and `pos + 1` as host-computed launch arguments (a graph bakes
those in, so every replay would write the same KV slot), swapped for the existing
`gpu_store_cache_graph` / `gpu_attn_decode_graph` pair that read `pos_buf`
on-device; and the `pos_buf` upload was gated on `kv_f16` and is now
unconditional.

*Measured result — no win on this model.* graph 25.47 ms/tok vs live
25.02 ms/tok, i.e. within noise. At 80 % of the memory-bound ceiling this model
is bandwidth limited, not launch limited, so removing launch overhead buys
nothing. The win is real on small models where the per-token step is short
enough for launch cost to matter (qwen2.5-0.5b: 2.38 → 2.07 ms/tok). Recorded as
a capability fix and an honest negative performance result.

*Related reporting fix:* `graph_active()` now reports `decode_graph.is_some()`
and the benchmark prints that instead of the `graph_captured` flag. The flag is
deliberately pinned true in the skip case (CPU-MoE, routed MoE, observability
modes) so the replay branch degrades to a no-op — printing it would have claimed
graphs were active on models running the live forward every step.

---

**D2 — `pp512` on qwen35 is 512 sequential decode steps, not a prefill.** FIXED (`c19f203`, `c769dba`).

`crates/infernix-engine/src/llama_cuda.rs:9572`

```rust
pub fn prefill_is_batched(&self) -> bool {
    self.qwen35moe.is_none()
        && std::env::var("INFERNIX_NO_PREFILL_BATCH").is_err()
        && self.prefill_batched_eligible()
}
```

and `prefill_batch_reject_reason` at `:9175`:
`if self.qwen35moe.is_some() { return Some("qwen35moe owns its own forward".into()); }`

This is why prefill (39.1) ≈ decode (38.8) in the table above. A batched prefill
reads each weight tile **once for N tokens** instead of once per token, so on a
memory-bound model prefill should be roughly N× decode, not equal to it. This is
the single largest speed defect currently known in the tree.

The reject list also disqualifies `multi-section RoPE` and `recurrent (conv/ssm)
state present` — both of which qwen35 has — so fixing the `is_some()` guard alone
would not have been sufficient. See §4.1.

*Fix applied:* a dedicated chunker, `forward_qwen35_prefill_chunk`, since the
generic one could never be shared (qwen35 owns its own forward and 24 of its 32
layers are recurrent). The split is between work whose cost is **weight** traffic
and work whose cost is **state** traffic:

| batched over all N columns | serial per column |
|---|---|
| every projection (GDN qkv/z/beta/alpha/out, standard q/k/v/o, dense FFN gate/up/down), both RMSNorms, the SwiGLU, both residual adds | the causal conv1d, the Gated-DeltaNet delta rule, RoPE, the KV store, attention |

One weight read serves N tokens; the serial half genuinely depends on position
$t-1$ and together touches only kilobytes of state. The serial sections reuse the
single-token kernels unchanged by copying one column into the existing per-token
scratch — 16–32 KB against the tens of MB the batching saves, and far safer than
twelve new view-taking kernel variants on a path where an index error is silent.

Only the last column runs the lm_head: prefill needs logits for the final
position only, and the head is ~834 MB.

*Measured result:* **pp256 40.0 → 128.8 tok/s (3.2x)**, then 130.3 tok/s after
folding the Gated-DeltaNet gate chain into one batched launch (§5.2). Decode
unchanged. **Correctness: 110 greedy tokens byte-identical** between the batched
and per-token paths (`INFERNIX_NO_QWEN_PREFILL_BATCH=1` selects the latter),
which is what confirms the recurrent state and KV cache end up in the same place.

*Why 3.2x and not 8x:* not the serial section — see §5.2, the `ncols` GEMM
kernel is the constraint.

---

**D3 — the reported TTFT measures neither prefill nor GPU execution.**

`crates/infernix-api/src/main.rs:3708-3713`

```rust
let start = std::time::Instant::now();      // <- initialised AFTER the prefill loop
for i in 0..n {
    if i == 0 {
        model.embed_and_forward(tok, i)?;
        ttft_ms = start.elapsed().as_secs_f64() * 1000.0;   // <- BEFORE sync_gpu()
    }
```

Two independent errors compounding:

1. `start` is created after the prefill block (which ends at `:3692`), so
   prefill is excluded — yet `main.rs:2937` prints
   `"TTFT (time to first token): {:.1} ms   (measured, includes prefill)"`.
2. The timestamp is taken *before* `model.sync_gpu()` at `:3717`. CUDA launches
   are asynchronous, so this measures the CPU-side launch cost of the forward,
   not the forward.

That is how a 25.78 ms/token model reports a 1.4 ms first token. Real TTFT for
this configuration is prefill (512 × 25.55 ms ≈ 13.1 s under D2) plus one decode
step. The label is the bug that matters most — a wrong number with a confident
caption is worse than no number.

*Fix:* start the clock before the prefill call and sample it after the first
`sync_gpu()`. Report prefill-inclusive and decode-only as two separate lines.

---

**D4 — the reported VRAM is the desktop baseline, taken after the model is freed.**

`main.rs:3659` `bench_gpu` owns `model` as a local; it is dropped on return at
`:3782`. The `nvidia-smi --query-gpu=memory.used` call is at `:2942`, i.e. after
`bench_gpu(...)` returned at `:2858`/`:3034`. 630 MB is the idle GPU, not this
process. Actual on-GPU footprint is ~5.2 GB, consistent with the auto-fit log
line reporting `free 2.35 GB` of 8 GB.

RAM 5739 MB is correct and expected — mmap'd GGUF pages.

*Fix:* sample `memory.used` (or better, `cuMemGetInfo` deltas around load, which
needs no subprocess) inside `bench_gpu` while the model is alive, and return it
in `BenchResult`.

---

### 1.15 The serving path is single-sequence and mutex-serialized

Found by audit 2026-08-03, and it is the largest gap between this engine and
vLLM/SGLang — larger than any kernel issue in this document.

Three facts, each verified in code:

1. `llama_cuda.rs` — `let cache_per_layer = max_seq_len * kv_dim;`
   The KV cache has **no sequence dimension**. It holds exactly one sequence.
2. `backends/turbo.rs:97` — `let mut model = self.model.lock().unwrap();`
   held for the whole of `generate()`. Concurrent requests are fully
   serialized.
3. Nothing resets the KV between requests. It works only because prefill always
   restarts at position 0.

Consequence: **N concurrent users get 1/N throughput each.** There is no
batching of any kind on the serving path. Every per-token cost — the full ~4.2 GB
of weight traffic — is paid once per user per token instead of once per batch.

This is also why the research modules are unreachable rather than merely unused.
External-reference counts, whole workspace:

| module | external refs | reachable from serve |
|---|---|---|
| `block_allocator.rs` | 5 (`engine.rs`, `scheduler.rs`, `kv_cache.rs`, py) | no |
| `scheduler.rs` | 1 (`engine.rs`) | no |
| `radix_cache.rs` | **0** | no |
| `spec_decode.rs` | **0** | no |
| `ngram_spec.rs` | **0** | no |

`engine.rs` owns a scheduler and an allocator, but the live path is
`turbo.rs::generate` → `model.generate_sampled(...)`, which bypasses both.

**The critical path to a complete engine**, in dependency order:

1. PagedAttention address map — **done** (§3.3).
2. Block tables sourced from `BlockAllocator`, one per sequence.
3. Batched multi-sequence decode: S sequences x 1 token in one forward.
4. Scheduler with a token budget (§4.2) driving the batch.
5. Replace the model mutex with a request queue feeding that scheduler.

Nothing else in this document — not MMQ, not split-K, not IQ quants — changes
the fact that a second concurrent user currently halves everyone's throughput.

### 1.2 Corrections to `bugs.md` (2026-06-30 audit) — now stale

`bugs.md` is otherwise accurate and its structural verdict still holds. Two of
its claims are now false and must not be carried into planning:

| `bugs.md` claim | Status as of 2026-08-02 |
|---|---|
| "Gated DeltaNet kernel not implemented" | **FALSE.** Implemented and executing. Validated live: 514 ops dumped across 32 layers, no NaN/inf/all-zero, `l_out` RMS growing smoothly 0.16 → 3.06. |
| "Qwen3.5 MoE is a Phase 9 reject, not integrated into the forward pass" | **FALSE.** Integrated and generating coherent text. Ornith-1.0-9B produces correct arithmetic reasoning at 40.2 tok/s. |

Independent numerical cross-checks performed on that dump, for the record:
per-head L2 normalisation predicted RMS 0.0654 from the closed form (unit norm
per head ⇒ section sumsq = n_heads) against 0.06634 measured; RoPE preserved RMS
exactly (1.27293 → 1.27293) while shifting the mean (0.01309 → 0.00502) at
pos=5, which is the correct signature.

Still-valid `bugs.md` findings, carried into §5 of this document as the
integration backlog: **L2 CacheBackend is a stub**, **L5 Scheduler is a stub**,
and BlockAllocator/PagedAttention, MLA, DFlash, NGram-spec and MoE-Stackable all
**exist as code but are not wired into the live forward**. Its bottom line stands
verbatim: *"The codebase has more research code than production code... priority
should be integration first, then performance optimization."*

### 1.3 `BUG_REPORT.md` (2026-07-23) — status

9 found, 9 resolved, no regressions observed. Its five recommendations remain
open and are folded into §7 as hardening work. The highest-value one is #4:
`#![deny(clippy::unwrap_used)]` on `infernix-engine` and `infernix-tensor`, which
would have caught BUG-002 and BUG-005 statically.

---

## 2. The Apple approach, stated precisely

Vertical integration is not a slogan here, it is a constraint that pays a
measurable dividend. Because inx owns the loader, the quantization format
reader, the kernel source, the compiler invocation, the scheduler and the HTTP
surface, it can specialize across boundaries that a library-assembled stack
cannot cross:

1. **Kernel specialization on the *loaded model*.** NVRTC compiles at load time,
   so `n_embd`, `n_head`, `head_dim`, `rope_dim` and the quant format are
   *compile-time constants*, not kernel arguments. Loop bounds unroll, register
   allocation tightens, and no dispatch branch survives into the hot path. A
   pre-compiled `.so` shipping a fat binary of generic kernels cannot do this.
   Already implemented (tasks #30, #55, #59) — this roadmap extends it, it does
   not introduce it.
2. **One IR from GGUF to launch.** No ONNX hop, no torch graph, no serialization
   boundary that forgets what the loader knew.
3. **Format-aware memory planning.** The allocator knows the quant block layout,
   so KV cache, activation scratch and weight residency are planned against one
   budget instead of three libraries each guessing.
4. **No dependency ratchet.** Every optimization is available on every platform
   the NVRTC path reaches, on this project's schedule.

The corresponding obligation: **inx must implement everything itself.** That is
what the rest of this document enumerates.

---

## 3. Attention — the math

### 3.1 Online-softmax flash attention (the shared foundation)

All three upstream engines reduce to this recurrence. Streaming over KV tiles
$j = 1..N$ with scores $S_j = QK_j^\top / \sqrt{d}$:

$$m_j = \max(m_{j-1},\ \mathrm{rowmax}(S_j))$$
$$\ell_j = e^{m_{j-1}-m_j}\,\ell_{j-1} + \mathrm{rowsum}\!\left(e^{S_j - m_j}\right)$$
$$O_j = e^{m_{j-1}-m_j}\,O_{j-1} + e^{S_j-m_j} V_j$$
$$O = O_N / \ell_N$$

with $m_0 = -\infty,\ \ell_0 = 0,\ O_0 = 0$. Never materializes the $N\times N$
score matrix; memory is $O(\text{tile})$.

**Status in tree:** implemented for F32 decode. **Gap:** no F16/BF16 tensor-core
variant (`wmma.m16n16k16`), and no shared-memory opt-in beyond the 48 KB default —
Ada's 100 KB per block requires an explicit `cudaFuncAttributeMaxDynamicSharedMemorySize`
call this codebase does not make.

### 3.2 Flash-Decoding / split-K over the KV axis

Decode has $Q$ of one row, so the parallelism must come from KV. Partition KV
into $S$ splits, run §3.1 independently per split to get $(O_s, m_s, \ell_s)$,
then combine:

$$m = \max_s m_s,\qquad \ell = \sum_s e^{m_s - m}\ell_s,\qquad O = \frac{1}{\ell}\sum_s e^{m_s - m} O_s$$

This is exact, not an approximation — the same rescaling identity as §3.1
applied across blocks rather than within one. Critical at long context on a
low-SM-count GPU: without it, decode attention on a 4060 leaves most SMs idle.

**Status:** not implemented. **Priority: P0** (see §8).

### 3.3 PagedAttention — the indirection, and why the math is unchanged

vLLM's contribution is an allocator result, not a new attention. KV is stored in
fixed blocks of $B$ tokens; a sequence holds a **block table** mapping logical
block index to physical block id. Logical position $j$ resolves to:

$$\text{slot}(j) = \text{block\_table}\!\left[\left\lfloor j/B \right\rfloor\right]\cdot B + (j \bmod B)$$

§3.1 runs untouched; only the gather changes. The payoff is fragmentation:
contiguous per-sequence KV wastes $O(\text{max\_len} - \text{cur\_len})$ per
sequence, paged wastes at most $B-1$ tokens total per sequence.

Copy-on-write for forked sequences (beam search, parallel sampling): blocks
carry a refcount; a write to a block with refcount > 1 allocates a copy first.

**Status:** the **address map is implemented and verified** on the live f16
decode path (`0ce36a5`, `INFERNIX_PAGED_KV=1`). The contiguous and paged kernels
share one `__device__` body with `block_table == nullptr` selecting the old map,
so they cannot drift.

Verification note worth keeping: an identity block table makes `slot(j) == j`, so
a kernel that ignored the table entirely would still pass — the same class of
false positive as testing RoPE at position 0. `INFERNIX_PAGED_SHUFFLE=1` reverses
the table, giving a consistent map that is nowhere equal to identity. Output is
byte-identical to the contiguous path over 110 greedy tokens under *both* tables.

Measured cost of the indirection, Ornith-1.0-9B: decode +0.7 %, prefill +2.5 %.
Only 8 of its 32 layers are attention, so a full-attention model pays more.

**Still open:** `block_allocator.rs` is not yet the source of the table — the
model installs one table for one sequence. Wiring the allocator, and then
multi-sequence block tables, is what turns this into continuous batching.

### 3.4 Multi-head Latent Attention (MLA)

DeepSeek-family compression. Instead of caching $K,V \in \mathbb{R}^{n\times d_h n_h}$,
cache a shared latent $c \in \mathbb{R}^{n \times d_c}$ with $d_c \ll d_h n_h$:

$$c_t = W^{DKV} h_t,\qquad k_t^C = W^{UK} c_t,\qquad v_t = W^{UV} c_t$$

Decoding absorbs $W^{UK}$ into $W^Q$ so the up-projection never runs per step:

$$q_t^\top k_s^C = (W^Q h_t)^\top W^{UK} c_s = \left((W^{UK})^\top W^Q h_t\right)^\top c_s$$

RoPE cannot be absorbed this way (it is position-dependent and does not commute
with the absorbed matmul), hence the decoupled split: a small RoPE-carrying head
dimension $d_r$ kept separately, concatenated with the compressed part.

Cache saving for DeepSeek-V3: $d_c + d_r = 512 + 64$ per token per layer versus
$2 \cdot 128 \cdot 128$ — roughly 14×.

**Status:** `mla.rs` exists, uses a naive $O(n^3)$ `matmul_abt` and a
power-iteration SVD, is **not wired**, and its stats overflow was fixed
(BUG-006). Needs a real kernel and a live path before it means anything.

### 3.5 Sliding-window / interleaved attention (Gemma-family ISWA)

Layer $\ell$ attends to $[\max(0, t - w), t]$ when $\ell \bmod k \neq 0$, and to
the full prefix otherwise. KV for windowed layers only needs $w$ slots — a ring
buffer, not a linear cache. Gemma-3 uses $k=6$, $w=1024$.

**Status:** flag parsed, **not wired** (`ROADMAP.md` task #34). Currently
allocates full KV for every layer, wasting VRAM on precisely the model class
that most needs it on 8 GB.

### 3.6 Gated DeltaNet (qwen35 hybrid) — implemented, documented for completeness

Linear-attention recurrence with a delta-rule update and a data-dependent gate.
Per step, with state $S_t \in \mathbb{R}^{d_k \times d_v}$:

$$\alpha_t = \sigma_{\text{softplus}}\!\left(W_\alpha h_t + b_{dt}\right)\cdot A$$
$$S_t = S_{t-1}\left(\mathrm{diag}(g_t)\right) + \beta_t\, k_t\left(v_t - S_{t-1}^\top k_t\right)^\top$$
$$o_t = S_t^\top q_t$$

$O(1)$ state per step regardless of context length, which is why 24 of the 9B's
32 layers cost no KV growth. The 8 standard-attention layers appear every
`full_attention_interval` and carry the long-range capability.

**Status:** implemented, validated, live. Remaining work is the fused kernel
(task #47) — currently the recurrence issues several launches per layer per
token.

---

## 4. Batching, scheduling, caching

### 4.1 Batched prefill (fixes D2)

Prefill of $L$ tokens processed $N$ at a time turns every GEMV into a GEMM of
$N$ columns. On a memory-bound model the weight read amortizes over $N$ tokens,
so arithmetic intensity rises ~linearly until the kernel becomes compute-bound.

Generic path already does this (`prefill_width()`, `PREFILL_MAX_N`). Three
things block qwen35, all listed in `prefill_batch_reject_reason`:

1. `qwen35moe.is_some()` — the arch owns its own forward and never got a batched
   variant written.
2. `use_rope_multi` — multi-section RoPE kernel is per-token only. Needs an
   `ncols` parameter; the section math is per-element and does not interact
   across the batch, so this is mechanical.
3. Recurrent state present — the **real** difficulty. The Gated-DeltaNet
   recurrence in §3.6 is sequential in $t$: $S_t$ depends on $S_{t-1}$. Batched
   prefill of a recurrent layer requires the **chunked parallel scan** form,
   where within a chunk of size $C$ the products are computed as a matrix
   operation and only chunk boundaries are sequential. That is a genuine kernel
   project, not a flag flip.

**Consequence for planning:** D2 splits into an easy half (the 8 standard-attn
layers batch immediately) and a hard half (24 recurrent layers need the chunked
scan). A hybrid prefill that batches attention layers and streams recurrent ones
is the correct first step and is worth doing before the scan lands.

### 4.1b MoE prefill: expert grouping over a WIDE chunk — the 28x item

The single largest measured gap in this engine. Prefill on Ornith-1.0-35B runs
at ~33-40 tok/s, the same rate as decode. A validated model says ~1130 tok/s is
available.

Why decode and prefill differ for MoE. Decode reads the 8 active experts of each
layer to produce ONE token — hopeless arithmetic intensity. Prefill over a chunk
of $N$ tokens can instead **group columns by expert**: read expert $e$'s weights
once and apply them to every column routed to $e$. The saving is governed by how
many distinct experts a chunk touches:

$$\mathbb{E}[\text{distinct}] = E\left(1 - e^{-NK/E}\right), \qquad E = 256,\ K = 8$$

Once $NK \gg E$ every expert is touched anyway, so the cost floors at "read all
experts once per chunk" and throughput scales linearly with $N$:

| chunk $N$ | draws $NK$ | distinct | predicted prefill |
|---|---|---|---|
| **8 (today)** | 64 | 57 | **40 tok/s** |
| 64 | 512 | 221 | 82 |
| 256 | 2048 | 256 | 283 |
| 512 | 4096 | 256 | 565 |
| **1024** | 8192 | 256 | **1130** |
| 2048 | 16384 | 256 | 2261 |

Expert weights: $256 \times 3 \times 512 \times 2048 \times 0.5625\,\text{B} =
453$ MB/layer, $\times 40 = 18.1$ GB; at ~20 GB/s host read that is 0.91 s to
touch all of them once, amortized over the chunk.

**The model is validated at the operating point we have**: it predicts 40 tok/s
at $N=8$ and the measured value is 33-40. That is why the 1130 figure at
$N=1024$ is worth building for rather than arguing about.

**Why grouping alone is not the fix.** At the current `PREFILL_MAX_N = 8` the
saving is only 12 % — 64 draws touch 57 distinct experts, so there is almost
nothing to reuse. The chunk width IS the variable; grouping at width 8 is close
to pointless. This was got wrong once already by holding $N$ fixed and concluding
the whole idea was low value.

**Design.** The blocker is loop order. Today it is `for chunk { for layer { … } }`
with the chunk capped at 8 by `MMVQ_MAX_NCOLS`. It needs to become, per
super-chunk of $M \approx 1024$ tokens:

```
for layer:
    for sub-chunk of 8 in M:      # GPU parts, unchanged, ncols kernel still caps at 8
        norm, projections, GDN/attention, shared expert
    expert FFN for ALL M columns, grouped by expert   # one weight read per expert
```

Two things make this safe: within a layer the expert FFN of every token is
independent given that layer's input, so grouping across $M$ changes no maths;
and the GDN recurrence plus KV writes stay in token order inside the sub-chunk
loop, exactly as now. Activation cost is trivial — $1024 \times 2048 \times 4 =
8$ MB.

Needs a batched expert entry point in `cpu_moe.rs` taking
`(expert_id, [(column, weight)])` instead of the current per-token top-8 call.
Verification is the same as every other step here: byte-identical greedy output
against `INFERNIX_NO_QWEN_PREFILL_BATCH=1`.

### 4.2 Continuous batching (vLLM) + zero-overhead scheduling (SGLang)

Per iteration: sequences that finished leave the batch, queued sequences join —
no waiting for the slowest member of a static batch.

Token budget per step $T$. Admission:

$$\sum_{s \in \text{running}} 1 \;+\; \sum_{s \in \text{prefill}} \min(L_s^{\text{rem}},\, T_{\text{chunk}}) \;\le\; T$$

subject to $\text{blocks\_free} \ge \sum_s \lceil (\text{len}_s+1)/B \rceil - \text{blocks\_held}_s$.

Under block pressure, preempt by recomputation (drop KV, re-prefill later) or by
swapping blocks to host RAM. Recomputation is usually cheaper on a 4060 —
PCIe 4.0 x8 swap of 5 GB costs more than re-running prefill.

SGLang's overlap contribution: run the CPU-side scheduler for step $i+1$
concurrently with the GPU executing step $i$, so scheduling never appears in the
critical path. Requires the sampler output of step $i$ to be consumed
asynchronously.

**Status:** `scheduler.rs` is a stub (`bugs.md` L5). BUG-007 confirmed its
preemption `pop_back().unwrap()` is guarded and safe. Everything above is unbuilt.

### 4.3 Chunked prefill

Split a long prefill into chunks of $T_{\text{chunk}}$ and mix each chunk into a
batch with in-flight decodes. Causal mask for chunk $[a,b)$ covers $[0,b)$ —
tokens attend to everything before them including earlier chunks, so this is
exact, not an approximation.

Why it matters: without it, one 8 K-token prefill blocks every decoding user for
the full prefill duration (head-of-line blocking). With it, TTFT for the long
request rises slightly while inter-token latency for everyone else stays flat.

**Status:** `--enable-chunked-prefill` parses to an env var (`main.rs:1555`),
consumed by nothing.

### 4.4 RadixAttention (SGLang) vs. hash-block prefix cache (vLLM)

Two designs for the same goal — reuse KV across requests sharing a prefix.

**vLLM:** each block gets `hash(block_tokens, parent_hash)`. A chained hash means
block $i$'s identity encodes the entire prefix, so a hit is provably a true
prefix match with no token comparison. Blocks live in a hash map; eviction is
LRU over refcount-zero blocks.

**SGLang:** a radix tree keyed on the token sequence. Each edge holds a token
run; each node holds the KV range for its run. Insert = longest-common-prefix
walk, splitting a node when a request diverges mid-edge. Matching is
finer-grained than block granularity, and the tree structure makes LRU eviction
naturally leaf-first (only refcount-zero leaves are evictable).

Radix is strictly more expressive; hash-block is simpler and composes trivially
with paged blocks. **Recommendation: implement the chained hash-block cache
first** (it needs §3.3 anyway), then layer radix matching on top if profiling
shows sub-block reuse matters for the target workload.

**Status:** `radix_cache.rs` exists, not wired. L2 CacheBackend is a stub.

### 4.5 CUDA graph bucket ladder

One `cuGraphLaunch` replaces $O(\text{layers} \times \text{kernels})$ launches.
Since a graph's shape is fixed at capture, capture a **ladder** of batch sizes
$\{1,2,4,8,16,32,64,...\}$ and pad the live batch up to the next rung. Padding
waste is bounded at < 2× and is almost always cheaper than per-kernel launch
overhead on a memory-bound decode.

**Status:** single-shape capture works on the generic path; **broken on qwen35
(D1)**; no ladder anywhere.

---

## 5. Quantization — the math

### 5.1 K-quant dequantization (format constants — parity mandatory)

Q4_K superblock, 256 weights: one f16 `d`, one f16 `dmin`, 8 packed 6-bit
(scale, min) pairs in 12 bytes, 256 4-bit quants.

$$w_i = d \cdot \text{sc}_{j(i)} \cdot q_i \;-\; d_{\min} \cdot m_{j(i)},\qquad j(i) = \lfloor i/32 \rfloor$$

Q6_K: 256 weights, 16 sub-blocks of 16, 8-bit scales, 6-bit quants split across a
4-bit plane and a 2-bit plane, single f16 superblock scale. $w_i = d \cdot \text{sc}_{j} \cdot q_i$.

**Status:** implemented for the decode set (Q4_K, Q5_0, Q6_K, Q8_0) — tasks #10–#14.

### 5.2 MMQ — quantized matmul without dequantizing to F32

Quantize the **activation** to Q8_1 per 32-block: store $(d_a, s_a)$ where
$s_a = d_a \sum_i q_i^{(a)}$. Then for a Q4_K weight block with per-sub-block
scale $\text{sc}$ and min $m$:

$$\sum_i w_i a_i = d\,\text{sc}\, d_a \sum_i q_i^{(w)} q_i^{(a)} \;-\; d_{\min} m\, s_a$$

The inner sum is exactly `__dp4a` (or `mma.m16n8k32` on Ada's INT8 tensor cores),
and the correction term is precomputed per block — that is why Q8_1 stores the
sum alongside the scale.

**Status:** dp4a path implemented, single-column and N-column (`ncols`) variants.

**Gap — and it is now the measured prefill bottleneck.** The `ncols` kernels are
a GEMV extended to N columns, not a tiled GEMM: one CUDA block per output row,
looping over columns. Weight traffic per block stays flat as `ncols` grows while
activation traffic scales with it — at `ncols=8` the ratio is 16:1 activation to
weight — and since every block reads the *same* activation, the reuse lives
across blocks where only L2 can serve it.

nsys, Ornith-1.0-9B prefill (2026-08-02):

```
gemv_q4k_mmvq_ncols_f32   46.7%  191.8 ms / 1296 calls   avg 148 us
gemv_q6k_mmvq_ncols_f32   17.4%   71.3 ms /  192 calls   avg 371 us
gemv_q6k_mmvq_q8_1_f32    11.3%   46.5 ms /  105 calls
gemv_q4k_mmvq_q8_1_f32    10.7%   44.1 ms /  648 calls
gdn_step_gda_qwen35_f32    8.5%   35.1 ms / 1104 calls   avg  32 us
```

The batched GEMMs are 64 % of prefill. Effective weight bandwidth across them is
~91 GB/s against ~177 GB/s for the single-column decode kernels on the same
weights — roughly half the per-byte efficiency of the path they replace. That is
what caps an 8x batch at 3.3x.

**Failed experiment, recorded so it is not repeated:** a two-output-rows-per-block
`ncols` variant (activation fragment loaded once, dotted against both rows'
weight fragments — bit-identical output, verified over 110 greedy tokens) was
**30 % slower**: 9.86 vs 7.61 ms/tok. Halving the grid and doubling the
per-thread accumulator array costs more in occupancy than the halved activation
traffic returns. Reverted. The row-per-block decomposition cannot be tuned out
of this.

The real fix is a proper tiled GEMM — stage weight and activation tiles in
shared memory, accumulate with `mma.m16n8k32` on Ada's INT8 tensor cores — which
is a different kernel, not a parameter of this one. That moves MMQ up to **P1**:
it unblocks prefill for every model, not just qwen35.

### 5.3 imatrix — importance-weighted quantization

Given per-channel importance $H_{ii}$ (accumulated as $\mathbb{E}[x_i^2]$ over a
calibration set), choose the scale minimizing weighted error:

$$d^\star = \arg\min_d \sum_i H_{ii}\,(w_i - d\,q_i)^2 \;\Longrightarrow\; d^\star = \frac{\sum_i H_{ii}\, w_i\, q_i}{\sum_i H_{ii}\, q_i^2}$$

Unweighted quantization is the $H_{ii} = 1$ special case. The quality gap at
Q3/Q2 is large enough that low-bit quants are effectively unusable without it.

**Status:** not implemented. Needed for the IQ family to be worth shipping.

### 5.4 IQ quants — lattice/codebook

IQ2/IQ3 encode groups of 8 weights as an index into a fixed codebook of sign-and-
magnitude patterns, plus a per-group scale. Decode is a table lookup, so the
kernel is a gather rather than a shift-and-mask. The codebooks are format
constants.

**Status:** not implemented (task #6). Highest value on an 8 GB card — IQ2_XXS
puts a 30B-class model in reach that Q4_K cannot fit.

### 5.5 FP8 KV cache

$$q = \mathrm{round}_{\text{E4M3}}(x / s),\qquad \hat{x} = q\cdot s,\qquad s = \frac{\max|x|}{448}$$

448 is E4M3 max-normal. **BUG-001 is the cautionary tale here:** the decoder must
special-case $\text{exp}=0$, where the implicit leading bit is 0, not 1:

$$\hat{x} = \begin{cases} (-1)^{\text{sgn}}\cdot \frac{m}{8}\cdot 2^{-6} & \text{exp}=0\ \text{(denormal)}\\[4pt] (-1)^{\text{sgn}}\cdot \left(1+\frac{m}{8}\right)\cdot 2^{\text{exp}-7} & \text{otherwise}\end{cases}$$

The original code used the second branch unconditionally, making every denormal
~8× too large — with no error, only subtly wrong output. Fixed; needs the
regression test recommended by `BUG_REPORT.md` #1.

**Status:** codec correct, **not wired to the live KV cache**. F16 KV is wired
(task #20).

### 5.5b INT8 KV cache — implemented and measured

Symmetric int8 with one f16 scale per (slot, kv_head):

$$s = \frac{\max_d |x_d|}{127}, \qquad q_d = \mathrm{round}(x_d / s), \qquad \hat{x}_d = q_d\, s$$

Coarser than llama.cpp's q8_0 (one scale per 32 values) and deliberately so: the
attention kernel already iterates one kv_head per block, so the scale is a single
broadcast load rather than one per 32 elements, and the row stays contiguous for
the wide-load path.

**Measured, Ornith-1.0-9B, pp2048/tg64 at ctx 8192:**

| | KV size | prefill | decode_raw | decode_real |
|---|---|---|---|---|
| f16 | 268.4 MB | 123.7 tok/s | 40.7 | 41.7 |
| int8 | 135.3 MB | 117.7 tok/s | 40.4 | 41.5 |

**It is a memory feature, not a speed feature — and slightly negative on speed.**
Prefill is 4.8 % slower (the store adds a per-head absmax reduction per token),
decode 0.5 % slower. That is expected once the ratio is written down: at
kv_len 2048 the KV read is 8 layers x 2048 x 1024 x 2 x 2 B ~= 67 MB against
~4.2 GB of weight traffic per token, i.e. **1.6 %** of the total. Halving 1.6 %
is unmeasurable. Weight and KV traffic only equalise around
$4.2\,\text{GB} / 32768\,\text{B} \approx 128\text{k}$ positions, so a decode
speed win needs contexts past ~100k.

What it does buy is exactly 2x the context: the 9B loads at `-c 100000`, where
f16 OOMs at ~50k.

**Quality — not lossless, unlike f16.** Against an f32-KV reference on a 1426
character greedy generation:

| | vs f32 reference |
|---|---|
| f16 | **byte-identical** (100 %) |
| int8 | diverges at char 816 (57.2 % common prefix) |

Greedy divergence compounds, so a single early token flip rewrites everything
after it and the common-prefix figure is harsh. The post-divergence text is
fluent and semantically equivalent, and a six-question factual battery
(arithmetic, capitals, geometry, chemistry) returned identical answers under
both. But no perplexity or benchmark accuracy was measured, so the honest claim
is "no degradation observed on short factual answers", **not** "no quality loss".

Follow-ups worth doing before this becomes a default: a real perplexity harness
(there is no `inx perplexity` subcommand), and per-32-block scales to see how
much of the divergence is the coarse scale granularity rather than 8 bits.

FP8 E4M3 KV remains a separate item — same halving, different codec, and the
denormal branch of §5.5 already exists and is correct.

### 5.6 AWQ / GPTQ / Marlin

- **GPTQ:** sequential per-column quantization with Hessian-based error
  compensation — after quantizing column $j$, propagate its error into the
  remaining columns via $\delta = -\frac{w_j - \hat w_j}{[H^{-1}]_{jj}} [H^{-1}]_{j,>j}$.
- **AWQ:** per-channel scaling $s_i$ applied before quantization to protect
  salient channels, chosen by grid search over activation magnitude statistics;
  folds into the preceding layernorm so it is free at inference.
- **Marlin:** a kernel layout (weight pre-shuffling + async global→shared copy
  pipelining), not a quantization scheme. Applicable to whatever 4-bit format is
  present.

**Status:** none implemented. GGUF-first is the right priority; these matter for
HF-checkpoint ingestion.

---

## 6. Sampling and constrained decoding — the math

Ordered by implementation cost, all cheap, all high user-visible value.

| Sampler | Rule |
|---|---|
| top-k | keep the $k$ largest $p_i$ |
| top-p | smallest prefix (sorted desc) with $\sum p \ge p_{\text{nucleus}}$ |
| min-p | keep $\{i : p_i \ge p_{\min}\cdot \max_j p_j\}$ — scale-relative, so it adapts to peaked vs flat distributions |
| typical-p | rank by $\bigl\lvert -\log p_i - H(p)\bigr\rvert$ ascending, keep until mass $\ge p$ |
| XTC | with probability $p_{\text{xtc}}$, drop all but the least-probable token whose $p_i > t$ |
| DRY | penalty $= \text{mult}\cdot \text{base}^{(\ell_{\text{match}} - \ell_{\text{allowed}})}$ for a repeated suffix of length $\ell_{\text{match}}$ |
| mirostat v2 | target surprise $\tau$; after each token, $\mu \leftarrow \mu - \eta(\,{-\log_2 p_{\text{chosen}}} - \tau)$; truncate to $\{i: -\log_2 p_i < \mu\}$ |

**Constrained decoding.** GBNF grammar compiles to a pushdown automaton; at each
step mask logits to tokens whose first byte can advance the current stack. The
expensive part is the per-token mask, so cache the mask per (state, stack-top).

**SGLang's jump-forward optimization:** when the compressed FSM has a state with
exactly one outgoing path spanning multiple tokens (e.g. after `{"name":` the
next characters are forced), emit those tokens *without* running the model. On a
strict JSON schema this routinely skips 30–50 % of the generated tokens — the
single largest structured-output win available, and it is pure control flow with
no kernel work.

**Status:** `grammar.rs` exists; jump-forward not implemented.

---

## 7. Speculative decoding — the exact math

### 7.1 Rejection sampling (the correctness core)

Draft model $q$, target model $p$, draft tokens $x_1..x_\gamma$. For each $i$ in
order, accept $x_i$ with probability

$$\min\!\left(1,\ \frac{p(x_i \mid \text{ctx})}{q(x_i \mid \text{ctx})}\right)$$

On the first rejection at position $i$, resample from the normalized residual

$$p'(x) = \frac{\max\bigl(0,\ p(x) - q(x)\bigr)}{\sum_{x'}\max\bigl(0,\ p(x') - q(x')\bigr)}$$

and discard $x_{i+1..\gamma}$. **This is provably distribution-preserving**: the
output distribution equals sampling from $p$ directly. Any implementation that
merely thresholds on agreement is *not* lossless and must not be described as
such.

Greedy ($T=0$) collapses to argmax equality, which is why the greedy case is
easy and the sampled case is where implementations go wrong.

Expected tokens per target forward, with per-token acceptance rate $\alpha$:

$$\mathbb{E}[\text{tokens}] = \frac{1-\alpha^{\gamma+1}}{1-\alpha}$$

At $\alpha=0.8, \gamma=4$: 3.36 tokens per target step. Net speedup is that
divided by the cost ratio $(1 + \gamma c_{\text{draft}}/c_{\text{target}})$.

### 7.2 Draft sources, cheapest first

1. **N-gram / prompt lookup** — no model. Search the context for the current
   suffix, propose the continuation that followed it. Free, and very effective
   on code and summarization where output echoes input. `ngram_spec.rs` exists,
   not wired.
2. **MTP heads** — extra prediction heads on the target model itself (DeepSeek-V3,
   GLM). No second model in VRAM. Task #64.
3. **EAGLE-3** — a small autoregressive head over the target's *hidden states*
   rather than its tokens, with a tree of candidates verified in one target
   forward. Highest acceptance rate of the three; needs tree-attention masking.
4. **Separate draft model** — simplest to reason about, worst VRAM cost. Not
   viable at 8 GB alongside a 9B target.

**Status:** `spec_decode.rs` and `ngram_spec.rs` exist, neither wired. `dflash.rs`
exists, not wired; its README claim of "6× lossless" is **paper-claimed, never
measured on this tree** and must not be repeated as a result. BUG-005 (OOV token
panic in `verify_block`) is fixed.

---

## 8. Execution order

Ordered by (measured impact) / (implementation cost), not by interest.

### P0 — correctness of what we report — DONE

| # | Item | Status |
|---|---|---|
| 0.1 | Fix D3 (TTFT) and D4 (VRAM) in `main.rs` | DONE `2d1c264`. TTFT now starts before prefill and stops after `sync_gpu`; reported as prefill + first-decode components. VRAM sampled inside `bench_gpu` with the model resident. |
| 0.2 | `#![deny(clippy::unwrap_used)]` on engine + tensor | Open. Would have caught BUG-002 and BUG-005 statically. |
| 0.3 | FP8 denormal regression test (`BUG_REPORT.md` #1) | Open. Guards the only CRITICAL bug found to date. |
| 0.4 | Health-endpoint integration test (`BUG_REPORT.md` #2) | Open. Cheap; BUG-004 was a silent production hazard. |

### P1 — the token-rate wins

| # | Item | Status / measured effect |
|---|---|---|
| 1.1 | qwen35 CUDA graph capture (D1) | DONE `a2d0cd0`. Capability fixed; **no speed win on this model** (bandwidth bound, not launch bound). Real on small models. |
| 1.2 | qwen35 batched prefill (D2) | DONE `c19f203` + `c769dba`. **pp256 40.0 → 130.3 tok/s (3.3x)**, output byte-identical. |
| **1.2b** | **MoE prefill: expert grouping over a wide chunk (§4.1b)** | **Largest measured gap. 33-40 tok/s today; validated model says ~1130 at chunk 1024 — a 28x. Needs the prefill loop order inverted to layer-outer and a batched expert entry point in `cpu_moe.rs`.** |
| **1.3** | **Tiled MMQ GEMM with shared-memory staging + `mma.m16n8k32` (§5.2)** | **Now the top perf item.** Profiling shows the `ncols` GEMV-extension is 64 % of prefill and runs at ~half the per-weight-byte efficiency of the single-column kernel. A two-rows-per-block variant was tried and was 30 % *slower* — the row-per-block decomposition cannot be tuned out of this. Unblocks prefill for **every** model, not just qwen35. |
| 1.4 | Split-K flash decode (§3.2) | Open. The 4060 has few SMs; decode attention under-occupies them. |
| 1.5 | Fused Gated-DeltaNet kernel (task #47) | Partially addressed — the gate chain is now one batched launch. `gdn_step` itself is 8.5 % of prefill at 32 us/call; a fused conv+step kernel is the remainder. |

### P2 — continuous batching — THE completeness gap (§1.15)

This block, not P1, is what "complete engine" means. Until 2.3 lands, a second
concurrent user halves everyone's throughput (§1.15). Strict dependency order.

| # | Item | Status |
|---|---|---|
| 2.0 | PagedAttention address map, verified against contiguous | **DONE** `0ce36a5` (§3.3) |
| 2.1 | Block tables sourced from `BlockAllocator`, allocated on demand | **DONE** `4343a08` |
| 2.2a | Multi-sequence paged attention + store primitives, verified vs host | **DONE** `9360b79` |
| 2.2b | Batched multi-sequence decode forward — S sequences x 1 token | next |
| 2.3 | Scheduler with token budget driving the batch (§4.2) — replaces the L5 stub | |
| 2.4 | Replace `turbo.rs`'s model mutex with a request queue feeding 2.3 | |
| 2.5 | Chunked prefill on top of 2.3 (§4.3) | |
| 2.6 | Chained hash-block prefix cache (§4.4) — needs 2.1 | |
| 2.7 | N-gram speculative decode with correct rejection sampling (§7.1, §7.2.1) | |
| 2.8 | Sliding-window ring-buffer KV for Gemma-family (§3.5) | |
| 2.9 | CUDA graph bucket ladder (§4.5) | |

### P3 — parity breadth (months)

| # | Item |
|---|---|
| 3.1 | Full sampler set: min-p, typical, XTC, DRY, mirostat v1/v2 (§6) |
| 3.2 | GBNF + jump-forward decoding (§6) |
| 3.3 | IQ1/IQ2/IQ3/IQ4 kernels + imatrix (§5.3, §5.4) |
| 3.4 | FP8 KV cache wired (§5.5) |
| 3.5 | Chunked parallel scan for recurrent prefill — completes D2 (§4.1) |
| 3.6 | MLA with a real kernel, wired (§3.4) |
| 3.7 | EAGLE-3 / MTP speculative heads (§7.2) |
| 3.8 | AWQ/GPTQ ingestion + Marlin-style layout (§5.6) |

### P4 — scale-out (later)

Multi-GPU TP/PP/EP, hierarchical GPU→CPU→disk cache, disaggregated
prefill/decode, LoRA hot-swap. Out of scope until P0–P2 are measured and
published.

---

## 9. Rules that apply to every item above

1. **Real measurements only.** No estimated speedups in any commit message,
   README, or doc. If it was not measured on this box, it does not get a number.
2. **A silently-wrong result is worse than a crash.** The qwen35 loader defect
   this session is the case study: the missing-tensor *error* was the harmless
   half; the empty `is_recr_per_layer` with `.unwrap_or(true)` — which would have
   misclassified all 32 layers as recurrent and produced plausible-looking wrong
   text — was the dangerous half. Prefer enums over `Option`, prefer a hard error
   over a defaulted fallback, and derive metadata keys from the file rather than
   hardcoding them.
3. **No overhead in the hot path.** Debug and observability gates get hoisted out
   of loops; a disabled MITM hook must cost one predictable branch and must never
   build a `format!` string.
4. **Test at pos > 0.** RoPE at position 0 has $\theta=0$ and is the identity;
   attention over a single KV entry returns $V$ exactly. Both look like dead
   kernels and are not.
5. **`launch()` returning `Ok` proves nothing.** CUDA launches are asynchronous;
   only synchronous configuration errors surface there. Never use it as a
   fallback trigger.
6. **Ported, never copied.** §0.
