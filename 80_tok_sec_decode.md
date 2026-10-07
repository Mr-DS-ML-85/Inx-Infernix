# Plan: 80 tok/s decode on Ornith-1.5-35B (RTX 4060 + Ryzen 7 7700)

Goal: **80 tok/s at ~96% GPU utilization** on
`/home/irfan/.infernix/models/ornith1.5-35B/Ornith-1.5-35B-Q4_K_M.gguf`.

## Why this file exists

Long-running optimization effort — this file is the state of the investigation so
it survives context resets. Update it as numbers change.

## Hardware / model facts (measured, do not re-derive)

| item | value |
|---|---|
| GPU | RTX 4060, sm_89, 8 GB, **272 GB/s** peak, CUDA 13.1 |
| CPU | Ryzen 7 7700, 8C/16T (SMT on), Zen 4, **DDR5 dual-channel ≈ 83 GB/s theoretical, ~65–75 GB/s practical** |
| model | qwen35moe, 41 layers (30 GDN/10 std attn + shared), vocab 248320, 256 experts × top-8, embed 2048, 2 KV heads |
| expert weights | **19.5 GB host RAM** (CPU-offloaded — cannot fit VRAM, so routed MoE MUST run on CPU) |
| active expert bytes/token | **609 MB** (gate Q4_K + up Q4_K + down Q6_K) |
| non-expert bytes/token (GPU) | ~1.4 GB → GPU roofline ≈ 190 tok/s, i.e. GPU alone is never the wall |
| DRAM ceiling reported by bench | 131 tok/s (BW-bound, 2.01 GB/token) |

## Baseline (INX_PROF=1, `-p 64 -n 4`, 2026-09-25)

```
[prof tok] total≈29-31ms | moe≈25ms (sync+d2h=6.7 cpu_experts=18.3 h2d=0.3) | gpu_attn+shexp+other=4.0ms
cpu_experts breakdown: gate=5.9 up=5.0 swiglu=0.6 down=5.9
decode_real ≈ 30-33 ms/tok  →  30-33 tok/s
GPU busy (nsys): 12.2% of span; 87,584 cuLaunchKernel; **0 cudaGraphLaunch**
```

Effective CPU expert BW: 609 MB / 18.3 ms = **33 GB/s ≈ 40% of theoretical,
~50% of practical**. Target: 80–90% of practical peak (60–65 GB/s).

## Budget to reach 80 tok/s (12.5 ms/tok)

| bucket | now | target | how |
|---|---|---|---|
| CPU experts | 18.3 | **9–10** | prefetch+unroll, 8 pinned physical threads (SMT off), huge pages, contiguous streams, pipelined phases |
| sync+D2H | 6.7 | **1–2** | one packed D2H, pinned host buf, fewer full-stream syncs, overlap shared-expert GPU work with CPU MoE |
| GPU | 4.0 | **3.0–3.5** | re-enable CUDA graphs for routed MoE, fuse quantize_q8_1 into GEMV, ncu ≥80% DRAM on top kernels |
| **total** | ~30 | **~13–15 single-stream** | ⇒ 65–77 tok/s single-stream |
| + batching (B≥2) | — | **<12.5 effective** | weight bytes ÷ B; only real path to 80+ sustained |

Single-stream hard floor: 609 MB at practical peak (70 GB/s) = 8.7 ms + GPU ≈ 3 ms
≈ 12 ms ⇒ **~80 tok/s is at the edge for one stream; batching B≥2 is the
reliable route to 80–90 tok/s at high GPU util.**

## Research: what gets 80–90% DRAM utilization

Calibration: theoretical peak is unreachable (refresh/page misses) — best software
hits **70–90% of theoretical**; NVIDIA guidance "70–80% theoretical is very good".
State goals as % of *measured* STREAM/MLC peak.

### CPU (this is where 609 MB/token goes)
1. **Software prefetch + loop unroll** in dequant GEMV (`prefetcht0` 4–8 blocks
   ahead). llama.cpp `unroll+prefetch` on quantized dots: **+32% TG**.
2. **Thread topology beats thread count** — AMD STREAM guidance: SMT OFF,
   under-populate per CCX, pin. We run 16 rayon threads on 8 cores today → use
   **8 pinned physical cores** and A/B.
3. **Huge pages** (THP / MADV_HUGEPAGE / MAP_HUGETLB) for the 19.5 GB slabs —
   4 KB pages = ~5M TLB entries, a classic silent BW killer.
4. **One contiguous stream per core** — SIMD-aware weight packing so blocks of
   consecutive output channels are contiguous (Arm/llama.cpp kernel papers).
5. **Multi-striding** (arXiv 2412.16001) — don't stripe rows so each thread
   walks a stride; give each thread a contiguous range (or 2 concurrent ranges).
6. **Don't drain the pipe** at phase boundaries (gate→up→swig→down barriers;
   DRAM idles during swig). Pipeline across experts.
7. **Cut bytes** (only linear lever): down is Q6_K → Q4_K = −14% bytes/token;
   all-Q4 = 609→~500 MB (quality cost, measure ppl).
8. **Batch** amortizes weight bytes ÷ B — structural lever for 80+.

### GPU
- Attainable reference points: batch-1 FP16 GEMV at **95% of roofline**
  (decode-roofline), **99.6% measured BW** (membound, ncu-profiled); fused INT4
  moved 7.1 MB vs 27.5 MB FP16.
- NVIDIA ILP table: `elements/thread` 1→4 took BW util **25%→82% at 50%
  occupancy**. Rules: grid ≫ #SMs, 16B vector loads, unroll, if top ncu stall is
  `long_scoreboard` and BW <80% → register prefetch.
- Our structural blocker first: routed-MoE is **hard-disabled from CUDA graphs**
  (`qwen35_graph_eligible()` returns false when `!d.routed.is_empty()`,
  llama_cuda.rs:7044) → 0 graph launches, 3,650 kernel launches/token,
  12.2% GPU busy. Fix that before micro-optimizing kernels.
- Fuse `quantize_q8_1_f32_blocks` (15,792 launches × 1.1 µs) into the GEMV.
- ncu target per kernel: `dram__throughput.avg.pct_of_peak_sustained_elapsed ≥ 80%`.

## Work log (append results here)

- **2026-09-25** phase timers added to all CPU-MoE dispatch branches
  (repacked / spin-pool / plain rayon) in `cpu_moe_qwen` — first
  `INX_PROF` breakdown obtained (gate/up/swig/down above).
- **2026-09-25** nsys profile of `bench -p 64 -n 8` → `/tmp/opencode/dec.nsys-rep`:
  0 cudaGraphLaunch, 87.6k launches, kernel share: gdn 19.9%, gemv_q4k 19.2%,
  gemv_q6k 17.0%, gemv_q4k_ncols 11.8%, moe_topk_softmax 6.5%, gemv_f32 5.3%,
  quantize_q8_1 3.7%, rms_norm 3.4%.
- **NEXT** step: prefetch + 8 pinned physical threads in `cpu_moe.rs`, A/B with
  `INX_PROF=1 ./target/release/inx bench <ornith> -p 64 -n 4`.

## Commands

```bash
# profile CPU/GPU split per token
INX_PROF=1 ./target/release/inx bench /home/irfan/.infernix/models/ornith1.5-35B/Ornith-1.5-35B-Q4_K_M.gguf -p 64 -n 4

# spin-pool A/B
INX_SPINPOOL=1 INX_PROF=1 ... 

# profile GPU
nsys profile --force-overwrite=true -t cuda,osrt --sample=none -o /tmp/opencode/dec \
  ./target/release/inx bench /home/irfan/.infernix/models/ornith1.5-35B/Ornith-1.5-35B-Q4_K_M.gguf -p 64 -n 8
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum /tmp/opencode/dec.nsys-rep

# tests before commit
cargo test -p infernix-engine --features cuda
cargo test -p infernix-model
cargo test -p infernix-api
```

## Not committed yet

- PTX binding + ASCII-patched em-dash + tests (earlier session).
- MTP wiring for `run` / `bench` (earlier session).
- This file + phase timers + any perf changes below.

## Phase: CUDA-graph decode (target 80 tok/s) — research done 2026-09-25

State: `INX_GPUEXPERT=1` decode = 60.3 tok/s (16.6 ms/tok). Per-token profile:
`moe sync+d2h = 10.68 ms` (GPU busy absorbed by 40× `ctx.sync()`+ids D2H),
`other (host launch overhead) = 6.06 ms` (GPU idle). `capture_decode_graph`
skips capture (`captured=false`) because the sync inside `gpu_moe_cached`
returns `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`. DRAM ceiling 133 tok/s;
80 tok/s = 12.5 ms = need to kill ≥4 ms of the 6 ms host gap → full graph.

### Research findings (CUDA docs, NVIDIA blogs, vLLM, llama.cpp, PyTorch best-practices)

1. **Host nodes are graph-legal**: `cudaLaunchHostFunc` IS supported during
   stream capture (becomes a host node); `cudaStreamAddCallback` is NOT.
   Host-node body must not call CUDA APIs (`cudaErrorNotPermitted`) but may
   do pure CPU work on pinned memory. Combined with captured memcpy nodes:
   `kernels → cudaMemcpyAsync D2H (pinned) → host node (resolve) →
   cudaMemcpyAsync H2D (pinned) → kernels`. Pageable async memcpy behaves
   synchronously → forbidden during capture; staging must be pinned.
2. **Conditional nodes** (CUDA 12.4+, we have 13.1; IF/ELSE+SWITCH in 12.8):
   condition set **by a kernel** via `cudaGraphSetConditional`; bodies may
   contain kernel/empty/child/memset/memcpy/conditional nodes → a device
   miss-flag could gate an H2D promote branch inside the graph.
3. **vLLM**: PIECEWISE mode keeps graph-incompatible ops eager, graphs the
   rest; MoE routing kept fully on device (all weights resident) so FULL
   graphs work. NVIDIA PyTorch best-practices doc: for dynamic control flow
   → (1) GPU-native alternative, (2) custom kernel doing the logic on GPU,
   (3) partial capture with outside-graph selection. i.e. industry answer =
   **move the host decision to the device**, or split around it.
4. **llama.cpp**: batch-1 stream capture per token; when params change,
   `cudaGraphExecUpdate` instead of recapture; each CPU↔GPU transition is a
   paid "graph split" (issue #22926: one extra CPU transition cost 1.5–3×
   prefill) — they minimize splits rather than put host work in graphs.
5. OLCF/NVIDIA CUDA-Graphs slides: graph nodes = kernels + **CPU function
   nodes + memcpy/memset + child graphs** — heterogeneous execution is
   first-class.

### Options

| # | Design | Expected | Risk/effort |
|---|--------|----------|-------------|
| A | **GPU-resident slot table**: move `slot_for` LRU to a device kernel (dense expert-id→slot array + per-layer tick counters); zero host work in forward → capture 1 full-token graph. Misses: eager warmup + post-replay miss flag → promote + replay token (full-token replay is safe: KV position p overwritten with same-or-correct values, sampling stays outside). | 16.6 → ~11 ms → **~90 tok/s** | med–high (device LRU kernel, capture unblock, miss path) |
| B | **Host node in graph**: keep host LRU; capture D2H → `cudaLaunchHostFunc` → H2D between kernels, pinned staging; promote via conditional node or always-copy (2 MB/layer too costly) → still needs miss machinery. | ~14–15 ms → ~65–70 tok/s (GPU stalls behind 40 host nodes) | medium; strictly worse than A |
| C | **Piecewise graphs** (vLLM style): per-layer 2 sub-graphs (attn+router / expert chain), host resolves between replays using event record/wait nodes. | ~13–14 ms → ~70–75 tok/s | low; may not reach 80 |
| D | Micro: Q6_K/Q4_K `_w` mmvq for down projection (currently `gpu_gemv_bigrows_w` ~30% peak). | +1–2 ms back | low; do after A |

**Recommendation**: A primary (only design that reaches 80+ with margin),
D as follow-up. B/C are fallbacks if device-LRU proves too complex.

### Work log (append results here)

- **2026-09-25** CUDA-graph research completed (see above).
- **NEXT**: implement Option A → bench → then deferred CLI unification.
