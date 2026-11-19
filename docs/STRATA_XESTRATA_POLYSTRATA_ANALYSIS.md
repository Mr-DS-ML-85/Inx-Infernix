# Strata / PolyStrata / XeStrata — code analysis

Why these engines run Qwen3.8-Flash-Next (`qwen4exp`, 125B MoE) on a desktop while
infernix currently gets 3.3-4.3 tok/s decode and 315 ms/token prefill on the same model.
Read against our own run of the 70 GB IQ2_XS pack on RTX 4060 8 GB + 29 GB RAM.

Sources analysed (on disk under `/run/media/irfan/models/inference-engines/`):

| repo | role | size |
|---|---|---|
| `Strata` | the engine: CUDA/HIP, Qwen3.8-Flash-Next (`qwen4exp`) + DSv4 | 627k lines |
| `PolyStrata` | Strata's Qwen engine **unchanged** + a second engine (`src/poly`, 23k lines) for 11 other models, 2-GPU helper tier | 432k lines |
| `XeStrata` | Strata ported from CUDA to **SYCL/oneAPI** (Intel Arc, AMD RDNA2+, NVIDIA via contrib-llvm), adds image generation | 218k lines |

They are one design with three backends, not three designs: `PolyStrata/sycl` and
`XeStrata/src/kernels/xe` are the same kernels as `Strata/src/kernels/cuda`, and
`XeStrata` keeps a per-kernel parity test against the CUDA original
(`src/kernels/*_parity.cpp`, 30+ of them, with oracle vectors in `.inc` files).

---

## 1. The load-bearing idea: nobody holds the whole model

Their own numbers (`Strata/include/strata/core/expert_cache.hpp:1-22`,
`docs/HOW_IT_WORKS.md`):

> "663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms, on a token of ~53 ms …
> the pipeline hides 1.055 ms of 19.035 — the CPU work is 96% exposed because the
> residual chain is strictly serial. The only way past it is to stop reading those bytes."

Three tiers, and the token is a strict serial chain through 48 layers, so every tier is
on the critical path:

| tier | holds | code |
|---|---|---|
| VRAM | attention/GDN, hc (gated residual) weights, routers, shared experts, output head, MTP layer, KV + **expert cache** | `src/core/expert_cache.cpp` (920), `include/strata/core/expert_cache.hpp` |
| RAM | **all** 24,576 experts, page-locked, or only the hot ones (`--resident-budget-gib`) | `src/core/expert_source.cpp` (6614), `src/core/pinned.hpp` |
| SSD | the 28.8 GB PLE n-gram table, read a few rows/token; experts in mapped mode | `src/kernels/ngram.cpp`, `src/core/expert_source.cpp` |

Their measured ceiling: RTX 5070 12 GB, Ryzen 5 7600, 64 GB DDR5-5200 —
Q2_0 87-93 tok/s, IQ3_S ~52 tok/s (`docs/DETAILS.md:43-88`). "More VRAM matters more
than a faster GPU. Every extra GB holds about 700 more experts." (IQ3_S blob 1.38 MB.)

We are far outside that envelope: 42.28 GB of experts, 29 GB of RAM, 8 GB of VRAM. Our
per-token expert traffic is **1.05 GB** (480 experts × 2.18 MB), so at their 40 GB/s
host figure the floor would be ~26 ms/token (38 tok/s) — we are at ~300 ms.

## 2. Expert cache: profile ranking beats compulsory-miss filling

`include/strata/core/expert_cache.hpp:36-56` documents the measurement that justifies
the whole tier:

- compulsory-miss fill (first S distinct experts routed) → hit rate **h = 0.4864**
- profile ranked by routing frequency over a whole trace → **h = 0.6447** (10-fold
  leave-one-out `[0.6110, 0.6750]`), i.e. the CPU's linear-in-h drain drops ~4 ms/token
- `h_layer` held-out = **0.0456** — only 4.6% of (layer, token) pairs have all ten
  experts resident, so the three-way split (GPU group / CPU / promote) is not an
  optimisation, it is the design.

`profile.bin` (`STRP` magic) = `(layer, expert)` pairs ranked by routing frequency +
a frequency table, written by `tools/make_profile.py` from `--dump-routing trace.bin`;
the adaptive tier keeps updating it during the conversation
(`--expert-profile-save` exports what it learned). `src/core/expert_cache.cpp:163,232`
reads and ranks it. VRAM storage is CUDA VMM (`cuMemCreate`/`cuMemMap` segments,
`open_segmented`/`grow`/`shrink`, lines 397-550) so the pool can be resized while the
engine runs instead of being fixed at startup.

## 3. Router look-ahead: the prefetch that no scheduler can give you

`include/strata/core/expert_source.hpp:313-353` — `RouterLookahead` holds every layer's
`ffn_gate_inp` in BF16 on the host and, given **layer L's MoE input**, computes layer
**L+1's** top-k on the CPU (2560×512 matvec, microseconds) to warm exactly the bytes
layer L+1 will need:

- `submit(layer, x, n_tok, host_res)` never blocks; `depth_` (1-4 layers ahead).
- predicted experts that no cache holds are read with whole-blob `pread`s into the page
  cache by `STRATA_IO_PF_THREADS` (8) I/O threads, or copied straight into VRAM slots
  (`ForesightSwap`, `include/strata/core/foresight_swap.hpp`: a few extra slots per
  layer refilled on their own copy stream, used only when the copy has landed).
- `STRATA_IO_PF_GATE` scores the read-ahead every 16 decode windows and turns it off
  when the page cache has no room (<0.55) or it stops paying.
- `STRATA_COLD_OVERLAP=4`: an expert whose pages are all cached is computed **straight
  from the mmap** with no staging copy.

This is the piece infernix has no equivalent of at all: we discover layer L+1's experts
only after layer L+1's router runs, so on a 70 GB model every miss is an SSD stall in
the middle of the serial chain.

## 4. CPU expert pool: one activation, many experts, DRAM-bound

`include/strata/kernels/cpu/pool.hpp:1-32` and `src/kernels/cpu/pool.cpp` (1476 lines):

- a layer is ten experts against **one** activation; the pool keeps every physical core
  reading expert bytes (measured 42.55 GB/s on 6 cores, "tracking core count almost
  exactly" — DRAM-bound, not compute-bound).
- `ExpertJob.act` is **shared** across the whole batch (`s2_expert_vnni_q`), "which is
  what saves 480 redundant activation conversions per token". Our `cpu_gemv`
  (`crates/infernix-engine/src/cpu_moe.rs`) requantizes and walks one row at a time per
  expert, per expert — that is the compute-bound behaviour they designed away.
- `ExpertJobMulti` handles a verify window: one expert, `nt` tokens → bitwise equal to
  `nt` single-token jobs.
- kernels: `iq_avx512.cpp` / `iq_avx2.cpp` / `iq_avx1.cpp` / `kq_avx2.cpp` / `q2_avx2.cpp`
  / `tq_avx512.cpp`, each with a `*_parity.cpp` against the portable reference. Formats
  are the ones this model ships (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, Q2_0, IQ4_NL), plus a
  reformatted native pack (`expert_nibble.hpp`, 4-bit codes, `seal`ed cache) that is
  smaller and cheaper to decode than the GGUF bytes.
- completion protocol (`head` = `epoch|njobs|index` CAS, wait for `done == n` **and** all
  workers parked) — 20 lines of comment on a bug where a late worker claimed the next
  batch and the GPU deadlocked.

## 5. Verify windows: 2.4-3.2 tokens per weight pass

The model has one MTP block; `src/spec/` (1185 lines) + `src/kernels/cuda/verify_kernels.cu`
(1844) draft up to 3 tokens and verify them in **one** pass over all 48 layers. Because
the expert read is the token's dominant cost, this is close to a free multiplier
(README: "1.6-1.8x sooner", `docs/HOW_IT_WORKS.md`): the same 663 MB of expert bytes
serves 2-4 tokens. Grouped kernels (`s2_expert_grouped.cu`, 1411 lines;
`expdec_gu_kernel` in `iq_kernels.cu`, `docs/EXPERTDEC.md`) are then written for
*T rows against one expert blob*, and per-expert cost rises only ~40% from T=1 to T=4.

Our quant has **no MTP tensors** (no `blk.48`), so the equivalent for us is n-gram /
prompt-lookup drafting (infernix has `--spec-type ngram-simple`) plus, if ever needed,
the "draft from the CPU while the GPU verifies" split (`--mtp-shared`).

## 6. Qwen4exp-specific kernels (what the model actually needs)

`src/kernels/cuda/`, adapted from llama.cpp's `src/models/qwen4exp.cpp`:

| kernel | for |
|---|---|
| `gr.cu` (3790), `fused_gr.cu`, `native_gr_norm.cu`, `native_gr_postops.cu` | the **hyper-connection** residual: grouped RMS per stream, low-rank down/up gate, `2*sigmoid(inject/hc)` scatter (`build_hc_mix`/`build_hc_combine`) |
| `ple.cu`, `native_ple_postops.cu`, `ngram.cpp` (1765) | the PLE n-gram block: hash → `get_rows` on the 28.8 GB table (mmap + async `pread` prefetch of the next token's 16 rows), per-stream dot → signed sqrt → sigmoid, dilated causal conv |
| `qsa.cu`, `qsa_select.cu` (3146), `qsa_decode_attn.cu`, `qsa_prompt_attn.cu`, `native_qsa_indexer.cu`, `native_qsa_score.cu` | the **QSA indexer**: 4 heads × 128 dim, block-pooled scores, top-k selection (top_k 2048), then attention only over selected blocks |
| `native_gdn.cu`, `fused_gdn.cu`, `gdn.cu` | GDN/DeltaNet layers (36 of 48), sigmoid-gated norm |
| `iq_kernels.cu` (7095), `native_mmvq.cu` (4005) | dequant-GEMV for the i-quants, including the grouped expert kernels |
| `native_router.cu`, `router_top10.cu`, `route_prior.cu` | router + top-10 with prior |
| `kv_stream.cu`, `kv_q4.cu`, `kv_q8.cu` | KV from RAM above 64K, int8/int4 KV |

Geometry is compiled in: `src/core/geometry.hpp` `kCompiledGeometry` (`idx_key_dim 128`,
`idx_q_heads 4`, `idx_block 4`, `H 2560`, `FF 640`) and mismatching packs are refused
rather than mis-indexed.

## 7. Backend differences

- **Strata**: CUDA (primary) + HIP (`STRATA_USE_HIP`), plus a `sycl/` tree; Windows/Linux;
  multi-GPU (`src/split/`) with "every layer on every card, attention and recurrent heads
  split" (`src/split/src/model.hpp:1`), and a peer expert tier (`PeerExperts`/`RemoteExperts`)
  = another GPU's VRAM used purely as more expert slots (`docs/DISJOINT_EXPERT_CACHE.md`:
  +15.5% generation, 81.5 → 94.1 tok/s, when duplicate slots are avoided).
- **PolyStrata**: keeps Strata's Qwen engine byte-for-byte and adds `src/poly/` (engine.cpp
  4697, kernels.cu 3985, 23k total) for GLM 5.3 Flash / DSv4 Flash / LFM2.5 / Flint /
  Qwen3.6 / Gemma 4 etc. It also upstreams engine work: `DISJOINT_EXPERT_CACHE`,
  adaptive `--adapt-async`, cgroup-aware RAM accounting.
- **XeStrata**: CUDA → SYCL/Level Zero, `src/kernels/xe/*.cpp` (20k lines) with
  `cuda_intrinsics.hpp` compatibility layer, XMX (Intel) / WMMA (RDNA3+) / tensor cores
  (NVIDIA) / dp4a fallback (`dp4a_gemm.cpp`, `mma_gemm.cpp`), subgroup-size specialisation
  per device (`device_caps.hpp`). Measured: B70 24 GB, i7-14700, DDR4-3200 35.5 GB/s →
  73-74 tok/s (IQ3_XXS, 4K). Both projects state their floor for this model: **12 GB of VRAM
  or more** (XeStrata: "less works, but slower"; PolyStrata: "12 GB or more", 32 GB+ RAM,
  ~80 GB disk). Our box (8 GB / 29 GB) is *below* their documented floor, which is the
  honest explanation for 3.6 tok/s against their 52-93.

## 8. Gap analysis against infernix (measured today)

Our run of `kaban-baku/Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-GGUF`
(42.28 GB experts, 28.8 GB PLE mmap'd, 3.74 GB trunk):

```
[gpuxpert] pinned 71 expert slabs = 20893 MB of a 20000 MB budget
[gpuxpert] ON — 299 slots = 651 MB VRAM (bundle 2.18 MB/expert, top-10 routing)
[gpuxpert] access=38400 hit=0.0% evict=0 promoted=0.0 MB misses: host=38400
[24 tokens in 25.1s | prompt 57 tokens + first token 18.73s | decode 3.6 tok/s]
```

| mechanism | Strata | infernix today |
|---|---|---|
| VRAM expert cache | profile-ranked + adaptive swaps, VMM grow/shrink | FIFO/epoch slots, 651 MB-2.3 GB, **hit 0.0%** (299 slots vs 24,576 experts) |
| RAM tier | hot experts pinned **by profile rank**; rest mmap'd | 20.9 GB pinned **by layer order** (first 71 slabs) — no hotness ordering |
| router look-ahead prefetch | yes (1-4 layers, 8 I/O threads, gated) | none |
| CPU expert kernel | 64-weight AVX-512 decode, mask signs, `dpwssd` sub-scales, DRAM-bound 42.55 GB/s (IQ2_XXS 45-50 GB/s) | shared ActQ + multi-expert MR, **11.56 GB/s** measured today (was 2.17) → still compute-bound, ~4x short of DRAM |
| tokens per weight pass | 2.4-3.2 (MTP verify window) | 1.0 (no MTP block in this quant) |
| qwen4exp QSA indexer | full (select/top-k/blocks) | absent — dense attention (correct below block granularity, O(ctx) cost) |
| batched prefill | 1K-2K tok/s | **disabled for qwen4exp** → 3.2 tok/s, 57 tokens in 19 s |
| PLE table | mmap + async prefetch + oracle parity tests | mmap + synchronous row read per token (fine, 1.4 KB) |

Ranked by (speed gain ÷ effort) for our box:

1. **Batched prefill for the hc/PLE path** — the biggest user-visible win: 19 s → ~1-2 s
   to first token, and prefill is where an agent's cost actually sits. Needs the hc mix /
   PLE block / hc combine to take `n` columns (the ops are per-stream 1-D math, so this is
   `grid.y = n_tokens` plus an input-embedding matrix instead of a vector).
2. **A DRAM-bound host expert kernel** — multi-token/multi-expert against one shared
   quantized activation, AVX-512 VNNI for IQ2_XXS/IQ4_NL (they are 2.7 GB/s today,
   the DRAM ceiling here is ~30 GB/s → 3.6 tok/s becomes ~20-30 tok/s once the CPU half
   is bandwidth-bound).
3. **Hotness-ranked RAM pinning + profile** — pin the experts the routing actually uses
   (`--dump-routing` equivalent + a `(layer, expert)` heat table), not the first N slabs;
   halves the SSD traffic on our 42 GB/29 GB mismatch.
4. **Router look-ahead prefetch** (2560×512 matvec on the host for layer L+1, `pread` the
   missing blobs) — removes the SSD stall from the serial chain.
5. Expert-cache admission by frequency instead of FIFO epoch (we already compute
   `key_freq` in `GpuExpertCache::defer_miss`; the pool is simply too small to show it).
6. QSA indexer — only pays above ~8K context, and correctness below block granularity is
   untouched by leaving it dense.
7. MTP/ngram drafting — no MTP tensors in this quant; `--spec-type ngram-simple` is the
   available 1.2-1.8× on repetitive text.

Steps 1-3 are where the 3.6 tok/s actually lives; 4-5 are the difference between
"usable" and "Strata-like" once 1-3 land.

---

## 9. The kernel-level reason they are faster (measured, not inferred)

Sections 1-8 are the architecture. This one is the arithmetic: reading
`Strata/src/kernels/cpu/iq_avx512.cpp` against our
`crates/infernix-engine/src/cpu_kq.rs` shows the host expert dot product is where the
remaining 4x hides, and it is four separable techniques, not one.

### 9.1 Our first bug was not an algorithm, it was a missing attribute

`iq_dot32_avx2` and `iq_codes_avx2` had no `#[target_feature(enable = "avx2")]`. Without
it every `_mm256_*` intrinsic compiles to an out-of-line call into a std shim and nothing
around it vectorises. Measured with the `host_expert_bench` harness (IQ2_XXS 640x2560
gate/up + IQ4_NL down, 40-expert working set, 16 threads):

```
before:  2.17 GB/s | 350.67 ms per 480-expert token | ceiling 2.9 tok/s
after : 11.56 GB/s |  65.70 ms per 480-expert token | ceiling 15.2 tok/s
single-thread gate GEMV: 0.21 GB/s -> 2.51 GB/s
```

Real model, same config: **decode 3.6 -> 7.4 tok/s**, first token 18.7 s -> 12.8 s. The
attribute is now on both functions (`cpu_kq.rs:552`), with the measurement in the doc
comment so nobody removes it again.

### 9.2 What `iq_avx512.cpp` does that we still do not

| technique | Strata | ours |
|---|---|---|
| lane width | **64 values** per `__m512i` (`Fmt<16>::decode`, 4 chunks per 256-weight block) | 32 per `__m256i` |
| signs | one `__mmask64` from `sign_mask_from_idx()`: `_mm256_popcnt_epi32` parity, `_mm256_cvtepi32_epi8` — **no table** | `KSIGNS_IQ2XS[...]` table load + 4x `_mm256_sign_epi8` per 64 values |
| activation negation | `_mm512_mask_sub_epi8(yv, m, zero, yv)` — one masked subtract | two `sign_epi8` (one for codes, one for activations) |
| sub-scales | folded into the integer MAC: `_mm512_dpwssd_epi32(acc, maddubs(g, ys), scales4(...))` | `acc += sc[0]*s0 + sc[1]*s1` in f32, per 32 weights |
| grid lookup | `_mm512_i32gather_epi64` where `cpu_gather_fast()`, else a `_mm512_set_epi64` chain | 4 `_mm256_setr_epi64x` per 32 |
| prefetch | `_mm_prefetch(blk + 2048)`, default 2048 B, "+2-3% gate/up time on IQ3_S decode" | none |
| tokens per decode | template `row_dot_x<TY, NT>`, one decode for NT activations | one activation per call |

Their own measured note (iq_avx512.cpp:297) is the target number: *"one-token IQ2_XXS
rows 33 -> 45-50 GB/s (16 threads, DRAM-sized)"* on Zen 5, and *"the rows are read at
~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the pool is memory-bound"*.
Our Ryzen 7 7700 (Zen 4) has the same AVX-512 subset except VPOPCNTDQ costs more and
`i32gather` is microcoded — which is exactly why they keep the scalar
`_mm512_set_epi64` chain as an option and why the gather must stay behind a CPU check.

### 9.3 The pool, not the kernel, is the other half

`pool.cpp` (1476 lines) with `pool_affinity_linux.hpp` / `numa_pool.hpp`: persistent
workers pinned one per core, jobs of the form (contiguous row range, shared activation),
a completion protocol of `head = epoch|njobs|index` plus a parked-workers check.
Infernix dispatches through rayon in 64-row chunks, ~96 times per token. Measured today:
`INX_SPINPOOL=1` made the same run **3x worse** (150 ms -> 450 ms/token, GPU util 2 %,
`nvidia-smi` showing 210 MHz) because the spinning workers starve the thread that feeds
CUDA. Do not turn the spin pool on for the hybrid path; the fix is affinity plus one
dispatch per layer, as they do.

### 9.4 What the GPU half is doing while the CPU half runs

Phase profile we added under `INX_PROF` (48 layers, IQ2_XS pack, `--gpu-expert
--defer-misses`, hit 0.0 %):

```
[prof phases tok=61] attn=6.28ms ffn=134.89ms
[prof tok=61] total=143.33ms | moe=17.71ms (sync+d2h) | gpu_attn+shexp+other=125.62ms
```

Attention is 4-6 ms; the FFN sub-block is ~135 ms. With every expert deferred, that is
~65-100 ms of host expert work plus the shared expert / router / hc-mix on the GPU, and
the two do overlap (the host task is spawned before the GPU launch), but the host half is
still compute-bound, so the overlap only hides the smaller side. Strata's ordering here
is the same one we already have (`HostTask`, `cache.overlap`, `next_hint`); what we lack
is that their host half is DRAM-bound, so the overlap actually shortens the token.

### 9.5 Ranked, with the numbers this box actually produced

1. **AVX-512 IQ2_XXS / IQ4_NL row kernel** (9.2): 11.56 -> 25-40 GB/s expected, i.e.
   65 ms -> 20-30 ms of host expert time, decode 7.4 -> ~12 tok/s. Pure kernel work,
   verifiable against the generic path with the test we added
   (`cpu_moe::gq_tests::row_kernel_matches_generic`).
2. **One dispatch per layer, worker affinity** (9.3): removes the remaining rayon
   park/wake per 64 rows; worth a few ms and it is what makes (1) scale past 8 threads.
3. **Multi-token (`NT`) rows for prefill**: their prefill is 1,000-2,000 tok/s because one
   weight decode feeds many activations; ours is per-token (6.8 tok/s, 512 tokens = 76 s).
   Bigger user-visible win than decode, since TTFT is what an agent pays.
4. **n-gram / prompt-lookup drafting** (`--spec-type ngram-simple`): the 1.6-1.8x they get
   from MTP is not available to us (this pack has no `blk.48` MTP tensors) but the same
   verify-window machinery works on n-gram drafts for repetitive output.

### 9.6 What was implemented from this (and what it bought)

| change | effect |
|---|---|
| `#[target_feature(enable = "avx2")]` on `iq_dot32_avx2` / `iq_codes_avx2` | host expert kernels 2.17 → 11.56 GB/s; decode 3.4 → 7.4 tok/s |
| `iq_row_dot` (row-level AVX2 loop, scale inline) | removes the per-32 call overhead of the generic path |
| `iq2xxs_row_dot_avx512` (64-wide, mask signs, `dpwssd` sub-scales) | 11.56 → 16.9-17.7 GB/s; single-thread gate rows 2.5 → 5.2 GB/s |
| deferred experts on `host_expert_sum` (one shared activation, multi-expert) instead of `cpu_expert_chain` per expert, **spawned before** the GPU launches and joined after | the CPU and GPU halves of a layer finally run at the same time; one 8 KB H2D per layer instead of one per expert |

Measured after: **decode 6.7 tok/s, first token 13.2 s** (was 3.4 tok/s / 18.7 s).

Where the remaining 143 ms/token goes (per-layer instrumentation, `INFERNIX_DBG_DECODE_HOST=1`):

```
per MoE layer: sync+ids 372 us, host-task wait 2640 us  (48 layers -> 127 ms)
phase totals : attn 2.3 ms, ffn 143.6 ms, hc_mix 0.76 ms
```

The host task is 2.64 ms for 13 MB of expert bytes = **4.9 GB/s**, while the same
kernels reach 17.7 GB/s in `host_bw_bench`. Inside the task, gate/up is 0.4-1.7 ms and
down 0.3-2.3 ms with spikes, so the gap is not the kernel — it is in-situ conditions:
the slabs are a read-only mmap of a 42 GB file (page faults + TLB misses, half of it
outside the 29 GB page cache) and the GPU is streaming at the same time. Strata avoids
both by having every expert **pinned in anonymous RAM** and by reading resident slabs
straight from their pool; `--pin-experts-mb` here pins the first N slabs *by layer
order*, which routing does not follow (4,824 major faults / 10 s measured).

Two experiments rule out the easy explanations and are worth recording: raising
`--pin-experts-mb` 20000 → 24000 changed nothing (6.1 vs 6.4 tok/s), and SSD reads during
decode were ~70 MB/s (11 MB/token), i.e. not the bound. The next lever is pinning by
hotness plus `MADV_WILLNEED` on the router's prediction for layer L+1 — gaps 3 and 4 of
section 8, still open.

### 9.7 Two findings that cost more than any kernel

**The deferred host half must not be a detached task.** It was spawned through
`HostTask`, whose `spawn` transmutes `Box<dyn FnOnce() + Send + 'a>` into `'static` so
rayon can `spawn` it. That override of the borrow checker is not merely "tightly
scoped": on later layers the callee received a **pointer where the Q8_K stride
belonged** (`act_stride = 140729851560048`, `act.len() = 2920`), reading activation rows
from nowhere. The invariant "joined before the borrows die" held — `live` tasks never
exceeded 1 — so the corruption came from the transmuted closure itself, not from a
race. The fix is not a longer-lived allocation: it is to stop lying to the compiler.
The host sum now runs **inline, after the resident launches are queued**. The GPU work
is already in the queue, so the overlap is identical, and it measured *faster* than the
spawned version (7.8 vs 6.7 tok/s): no rayon worker competing with the thread that
feeds CUDA, the same effect that made `INX_SPINPOOL` a 3x loss earlier.

**`MADV_WILLNEED` on the predicted experts is a loss here.** Layer L+1's top-k is
already predicted on the GPU during layer L's sync (`pred_ids`, one extra `memcpy_dtoh`
in the error-checked sync), and the deferred path used to drop that hint on the floor.
Wiring it to `madvise(MADV_WILLNEED)` over the predicted slabs — the host analogue of
Strata's router look-ahead — measured **8.4 tok/s off, 7.7 tok/s on**: the 42 GB pack is
mostly page-cached already, so the readahead spends bandwidth the experts are using. It
stays behind `INX_PF=1` until the working set is larger than RAM.

Final measured state on this box (63-token prompt, `--gpu-expert --defer-misses
--expert-q4k`, 200+ decoded tokens):

| | before this session | now |
|---|---|---|
| decode | 3.4 tok/s | **8.7 tok/s** |
| first token | 18.7 s | **10.1 s** |
| MoE layer ffn | ~135 ms | **109 ms** |
| GPU cache | hit 0 %, nothing promoted | hit **58.6 %**, 27 GB promoted over a 250-token run |

The remaining 109 ms is 48 x ~2.3 ms of host expert GEMV at ~5.5 GB/s, against
17.7 GB/s for the same kernels in `host_bw_bench`. That is now the only number
worth attacking, and section 9.6 says where it goes: hotness-ranked pinning and a
pinned (anonymous) copy of the hot set, which is what Strata's pool gives it for free.

### 9.8 What the three codebases actually hand you (and what they get wrong)

Read in full: `XeStrata/src/kernels/cpu/iq_avx512.cpp` + `pool.hpp`/`pool_cores.hpp`,
`Strata/src/qwen35/q36_kernels.cuh` + `q36_engine.cu`, `native_ple_postops.cu`,
`native_qsa_indexer.cu`, `gr.cu`, and `Strata/src/core/layer.cpp` (the qwen4exp driver).

**Their mechanisms, in the order they matter for this model.**

1. `pool.hpp` — one worker per PHYSICAL core, pinned, host loop on its own core;
   jobs are `(expert, row range)` against ONE shared activation; `head` is
   `epoch | njobs | index` so a sleeper cannot claim from the next batch. Their
   ledger: 42.55 GB/s on 6 cores, **26.9 GB/s inside the host loop** — the 1.35x is
   placement, not arithmetic. Copied: `cpu_affinity.rs` + `expert_pool()` in
   `cpu_moe.rs` (7 pinned workers on this 8-core box, measured 17.7 → **19.3 GB/s**,
   and the in-situ path went 109 → **75.8 ms/layer** on the run where placement was
   the only change).
2. `iq_avx512.cpp` `row_dot<TY,NT>` — 64 values per `__m512i`, sign mask from the
   7-bit indices (`ksigns_iq2xs`, not popcount parity — cheaper), sub-scales folded
   into `dpwssd`, `_mm_prefetch(blk + 2048)` at the default distance. Per-core we are
   at parity (5.34 vs their ~4.9 GB/s/(core·ns/block)); their win is scaling.
3. `gu_rows` — gate and up for the same row computed back to back, `silu(g)*u`
   written straight out, no f32 g/u vectors. Copied into
   `cpu_moe::qwen4exp_moe_layer` (one function, two dispatches, shared activation,
   `xq_stride == 0` meaning "this layer has one activation").
4. `q36_kernels.cuh` — the Qwen3.6 decode fusions (`k_add_rms`, `k_group`, the
   quantize+store pair in one warp). Their value here is the *pattern* (one launch
   where the shared kernels take three) rather than the code, because our remaining
   109 ms is host time, not launch time.

**Their issues, which we should NOT copy.** (a) `q8k_bytes(n) = (n/256)*292` is
computed with a truncating division in every one of the three trees — correct only
while `n % 256 == 0`; Qwen3.8-Flash-Next's expert intermediate is 640, so that
formula loses the last 128 columns and shifts every weight row. Ours had the same
bug in six places and it produced `"000000000000"` instead of `"Paris"`; fixed with
`q8k_row_bytes` (ceil) + `CpuQuantFormat::row_bytes` (per-format block granularity),
`partial_q8k_block_is_not_dropped` as the regression test. (b) the CPU expert path is
specialised per *format family*, not per *model geometry*: nothing there knows that
gate/up are IQ2_XXS with a 2.5-block intermediate. (c) their completion protocol is
documented as having been wrong twice (issue #29) — a plain batch barrier is what a
decode layer actually needs.

**Measured, this box, 63-token prompt, `--gpu-expert --defer-misses --expert-q4k`:**

| | session start | now |
|---|---|---|
| decode | 3.4 tok/s | **8.2-8.7 tok/s** |
| first token | 18.7 s | **10.1-12.5 s** |
| MoE ffn / layer | ~135 ms | **109-122 ms** (75.8 ms with placement alone) |
| output | `000000000…` | `"Paris"` |

### 9.9 Prefill: measured, and the one change that would actually move it

`INX_SPECIALIZED_EXPERT=1`, 101-token prompt, `-c 2048`:

| prefill | TTFT | per prompt token |
|---|---|---|
| prefetch off | 18.11 s | 179 ms |
| `INX_PF=1` | 17.21 s | 170 ms |

So prefill costs essentially the **decode cost per token with zero reuse** (179 vs 134 ms),
which is the whole problem: each prompt token reads 10 experts per layer = 13.5 MB,
and 101 tokens read 1.36 GB per layer while only ~512 distinct experts (691 MB) exist
in it. Batching by expert — Strata's `ExpertJobMulti` / `row_dot<TY,NT>`, one weight
decode applied to `nt` activations — halves the bytes and removes most of the fault
traffic, so ~2x on TTFT is available from that pattern alone. It needs the layer's
(token, expert) pairs collected before the FFN (the router already produces them per
token on the GPU) and an NT variant of `qwen4exp_moe_layer`. Not implemented.

Prefetch is worth ~5% during prefill and costs ~9% at decode (the pack is page-cached
once warmed), so it stays `INX_PF=1` until it can be gated on the prefill phase.

### 9.10 Ported kernels (pure Rust / CUDA, not prose)

`crates/infernix-engine/src/cpu_kq.rs`
- `iq2xxs_row_dot_avx512_nt<NT>` — XeStrata `iq_avx512.cpp` `row_dot<IQ2_XXS,NT>`:
  grid gathers, sign mask and scales hoisted out of the token loop, `dpwssd` per
  token. (Their `ksigns_iq2xs` table is replaced by the packed-parity mask, same
  64-bit result, one vector op.)
- `iq4nl_row_dot_avx2_nt<NT>` — `row_dot<IQ4_NL,NT>`: the codebook decode of a
  32-value block happens once, applied to `NT` activations.

`crates/infernix-engine/src/cpu_moe.rs`
- `dot_product_nt<NT>` — their per-format dispatch (`supported_row` equivalent),
  falling back to `NT` single-token dots for formats without a wide kernel.
- `qwen4exp_expert_nt<NT>` — `gu_rows<NT>` + per-token Q8_K + `dot_rows<NT>` for
  this model's geometry (IQ2_XXS gate/up `ffn x cols`, IQ4_NL down
  `hidden x ffn`, `ffn = 640` = 2.5 Q8_K blocks).
- Tests: `multi_token_matches_single_token` (batched vs NT single-token calls,
  the same bit-for-bit check they run under `STRATA_Q36_VERIFY=1`);
  `nt_expert_bench` (`--ignored`).

**Measured here (one expert, 1.77 MB, 4 tokens):**

| | µs/token | weight GB/s |
|---|---|---|
| 4 tokens one at a time | 369.7 | 4.78 |
| 4 tokens, NT=4 | **160.7** | 2.75 |

**2.30x per token.** Since the FFN is ~85 % of prefill time (225-302 ms of a
240-340 ms token), wiring this into the prompt loop is worth roughly
18 s -> 9-10 s TTFT at 100 tokens. The wiring, precisely: prefill must iterate
LAYERS over a token chunk (router for all chunk tokens first, then per-layer
(token, expert) buckets fed to `qwen4exp_expert_nt`), instead of iterating tokens
and calling the single-token host path 48 times each.

### 9.11 Copied from the 2026-11 Strata pull (`c77572806`)

New module `crates/infernix-engine/src/prefill_q36.rs` — pure Rust, tested, no GPU
required to decide any of it:

- **`pick` / `t75_pick`** — a faithful port of `include/strata/prefill/fused_tile_rule.hpp`
  `fused_tile::pick`, which chooses the fused prompt-expert `ww` (2 = 128 routed
  rows, 4 = 64) from the card class and the launch's routed rows per expert, with
  their measured constants (`159.9 / 112.0 / 119.9 / 5.8 / 56.0`) and every branch
  in their order: sm_121 from 65,536 rows, staged on sub-80-SM sm_86/sm_120 from
  any size, sm_120 80+ SMs at 159.9 or the 100-149 SM mid line at 112, sm_120
  40-79 SMs with the band dropped, the wide (Q6_K/Q8_0) and K-quant lines, then
  the 56..112 band. `Card::from_cc` reproduces their `s86_class`.
- **`group_routes`** — the launch tables their `RoutedPairKernel` / `RoutedDownKernel`
  read (`ts`, `tiles`, `off`): routed rows bucketed by expert, then cut into
  `ww * 64`-row tiles with per-expert bounds.
- **`swiglu_scaled`** — `swiglu_scaled_kernel` (`src/prefill/moe_helpers.cu`):
  the expert's gate/up dequant scales applied as SwiGLU reads them, deleting the
  separate scale pass ("the products scale_gu_rows stored, without the pass that
  stored them").

Their header's claim — "a pure function of the card class and the launch's routed
rows, so the rule can be tested without a GPU" — holds here: `picks_match_stratas_rule`
asserts every branch against their published picks (5070 band dropped, PRO 5000
mid line, GB10's 65,536 threshold, A4000 staged, A6000 wide, K-quant 5.86 floor,
Turing's no-upper-end rule). `grouping_reads_each_expert_once_per_tile` asserts
1,000 routed rows over 512 experts produce strictly fewer weight reads than rows.
138 tests pass.

## Port verdict: `--resident-budget-gib` (LFU RAM expert cache)

XeStrata's RAM-budget mechanism was ported (LFU with an epoch tiebreak, a TinyLFU
admission bar, a hard byte budget, per-slab `Arc` hand-off to the slice kernels —
`crates/infernix-engine/src/ram_expert.rs`) and measured on Flash-Next,
`--gpu-expert --defer-misses`, 24 tokens, `--kv-type int4`, `INX_OVERLAY` of the
`ffn_down` Q2_0 set (routed set 36.6 GB):

| `INX_EXPERT_RAM_MB` | off | 4000 | 8000 | 14000 | never admit (`INX_RAM_ADMIT=255`) |
|---|---|---|---|---|---|
| median ms/token | **77.3** | 112.8 | 104.5 | 103.1 | 77.5 |
| tok/s | **12.9** | 8.9 | 9.6 | 9.7 | 12.9 |

It is a **loss at every budget**, and a small budget is the worst case (copy a
lot, hold little). Three measured facts explain it:

1. `free -g` during a run: 29 total, 21 `buff/cache`, 23 available. The routed set
   is 36.6 GB, so the page cache is *already* the best available approximation of
   the hot set, and every anonymous byte held here is a byte taken from it — and
   unlike a file page, anonymous memory cannot be dropped when the page cache is
   needed back, so the kernel evicts *more* of the set.
2. `MADV_POPULATE_READ` (default) already faults a resident slab in with one
   syscall, so a page-cache hit costs no trap. Residency therefore saves nothing
   that could pay for the `memcpy` on admission.
3. The control that isolates the kernel path — `INX_RAM_ADMIT=255`, which never
   copies and feeds the shared `cpu_gate_up_multi_slices` /
   `cpu_gemv_multi_slices` tail straight from the mmap — measures 77.5 ms against
   the layout-specialised path's 77.3 ms. The slice kernels are not the cost;
   the copies are.

XeStrata ships the same mechanism at 10.0–11.1 → 17.2 tok/s with a 36 GiB budget,
because their box has 96 GB of RAM for a routed set that fits inside it with room
to spare. Same code, opposite result: **the variable is RAM capacity relative to
the routed set, not the cache policy.** This is the second independent measurement
pointing at the same ceiling (the first being the B70 budget table itself), and it
is why the next structural move is fewer bytes per expert (IQ1_S on gate/up),
not another cache.
