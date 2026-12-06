# Beating Basalt on Ada (sm_89): what actually transfers

Basalt is pulled: `8667cc8a`, clean, up to date. All engines refreshed except
TensorRT-LLM (aborted mid-pull).

## The opening: Basalt's overlap engine is Hopper/Blackwell-only

Basalt's decode chain is built on **PDL (programmatic dependent launch)** —
`include/basalt/kernels/pdl.hpp`:

```cuda
__device__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
```

`sm_89` (Ada, your 4060) is **below 900**. On Ada both `pdl_wait()` and
`pdl_launch_dependents()` compile to nothing, and `launch_pdl` degrades to a
plain `<<<>>>`. The whole "each stage's weight reads begin during the previous
stage's tail" design — which is how `dec_moe`, `mid_chain`, `hc_fused`,
`dense_tc` are written — does nothing on your card.

**So on Ada, Basalt runs its kernel chain with the same serialisation infernix
has.** That is the gap you can reclaim: the mechanism is free to copy, the
hardware advantage it was tuned for is absent on both sides.

## What does transfer (all sm_89-safe)

### 1. No per-layer host sync — the mapped-doorbell CPU pool

`src/models/qwen4exp/kernels/native_moe.cu:141` `dm_combine4_kernel`:

```cuda
if (cpu) {
    st_release_gpu(cpu_seen, ring | 0x80000000u);
    while (*cpu_done < ring) __nanosleep(64);   // one thread, whole grid waits on a shared word
    __threadfence_system();
}
```

Mechanism: the CPU pool computes its experts into **pinned host memory**; the
combine kernel reads those rows *in place* over PCIe and spin-waits on one
mapped `uint32` counter. No queue drain, no D2H of the result, no host round
trip in the critical path. `__nanosleep` is sm_70+, mapped host memory is
universal — **this works on Ada**.

infernix instead does `cpu_moe_qwen` (`llama_cuda.rs:18331`) → `ctx.sync()` (a
`cuStreamSynchronize` on the compute stream) → D2H → CPU GEMV → H2D accumulate,
once per routed layer. That bubble is the structural difference.

### 2. Mixed activation formats, decided per weight

`include/basalt/models/qwen4exp/decode/layer.hpp` allocates **three** activation
images per layer and says why:

> BOTH quantized images are produced for every layer, because WHICH ONE A WEIGHT
> WANTS IS A PROPERTY OF THE WEIGHT and the pack mixes them by layer —
> `attn_qkv` alone is IQ4_XS on 13 layers, Q3_K on 18, Q4_K on 4 and S2 on 1.

infernix quantizes one Q8_1 image and feeds every mmvq from it. On a pack that
mixes IQ2_XXS / IQ4_NL / Q2_0 / Q4_K that is the wrong activation contract for
some kernels. Cheap to fix: quantize to the format each weight's kernel wants.

### 3. On-device tier plan

`dec_moe.cuh` `dm_group()` groups routed entries by tier (VRAM / peer / CPU)
**inside the kernel**, writing a `DmPlan` the same launch consumes. The host
never sees the routing decision. infernix routes on the host after a D2H.

### 4. Arena-carved buffers

`gdn_buffers_bytes()` / `gdn_buffers_init()` carve every layer buffer from one
arena at load; `Qwen35HcScratch` does the same. No per-token allocation on
either side — parity here, not a gap.

### 5. MTP + suffix drafting

Basalt: `src/models/qwen4exp/decode/mtp/` (draft up to 7, verify in one sweep)
and `src/spec/suffix_drafter.cpp`. infernix has `mtp.rs`, `mtp_step`,
`forward_qwen35_verify`, and now `crates/infernix-core/src/suffix_draft.rs`.
Nothing arch-specific.

## What does NOT transfer (skip it)

| Basalt mechanism | Why it is unavailable |
|---|---|
| PDL chain (`pdl.hpp`) | `griddepcontrol` needs sm_90+ |
| NVFP4 planes (`nvfp4_planes.cu`) | needs Blackwell tensor cores + a new dtype |
| MXFP8 layers (`inkling2`) | sm_100 feature |
| 2-CTA TMA Q8_0 planes | Blackwell TMA |
| CUDA graph replay | measured **2.9× slower** on MoE with an expert cache |

## Ranked plan for infernix on Ada

1. **Mapped-doorbell CPU expert pool.** Replace `sync → D2H → CPU → H2D` with:
   pinned host output rows + one mapped `u32` doorbell + in-place reads by the
   accumulate kernel. This is the single biggest structural win and it is pure
   sm_89. Gate with the existing greedy-parity test.
2. **Per-weight activation formats.** Quantize Q8_K / Q8_0 / bf16 per layer to
   match each weight's kernel. Fixes a precision gap *and* removes
   format-mismatch slowdowns on mixed packs like UD-IQ2_XS.
3. **On-device tier plan.** Move expert grouping into a device kernel so the
   router result never comes back to the host.
4. **Spec decode on by default under `--temp 0`** (already fixed this session:
   `--spec` / `--spec-type ngram-*` now engage, `--gpu-expert` implies
   `--defer-misses`).

## Measurement

Every claim above is checked with `INX_PROF=1 inx run …`, which prints
`total | moe (sync+d2h / cpu_experts / h2d+add) | gpu_attn+shexp+other`.
Success for item 1 is `sync+d2h` and `h2d+add` collapsing toward zero while
`cpu_experts` stays flat.

---

# Verified against Basalt `c1de4a28` + measured on this box (2026-12-06)

Basalt pulled to `c1de4a28` first; everything below is read from that tree and
measured with `INX_PROF=1` / `nsys` on the 4060.

## The claim in item 1 holds — Basalt really has no per-layer stream drain

`dm_combine4_kernel` (`src/models/qwen4exp/kernels/native_moe.cu:196`) has one
thread wait on a mapped `cpu_done` word while the rest of the grid waits on
`cpu_seen`, then every thread reads the CPU rows **in place** out of pinned host
memory (`__ldcv`) and forms the weighted sum on the device. No D2H of the expert
result, no `cudaStreamSynchronize` in the loop.

The activation goes the other way over mapped memory too:
`dm_mix_publish_kernel` copies `xq`/`x` into host-mapped buffers and rings
`seq_m`; the CPU pool polls `seq_m` (`dec_moe_host.cuh`). So the handshake is
two mapped words in both directions.

infernix still does, per routed layer (`gpu_moe_cached_inner` + `cpu_moe_qwen`):
`ctx.sync()` → `ids` D2H → slot resolve → `x` D2H → host GEMV → `acc` H2D.
48 layers × 1 stream drain = 48 drains per token. That is the structural gap,
and it is confirmed, not assumed.

## Where a token actually goes now (accurate routing, no tail-skip)

`INX_PROF=1`, `--gpu-expert 2600 --defer-misses`, `-c 8192 --kv-type int4`,
n=64, warm: **12.7 tok/s, 78 ms/token**

| term | ms/token | share |
| --- | ---: | ---: |
| host expert GEMV (`cpu_experts`) | 36–40 | **48 %** |
| `ctx.sync` + D2H (`sync+d2h`) | 21 | **27 %** |
| GPU attention + shexp + routed chain | 16–18 | **22 %** |

The GPU is *never* the long pole. The host half reads ~130 expert bundles
(2.18 MB each ≈ 285 MB) per token at ~7.6 GB/s — page-cache/DRAM speed — and the
card idles for it.

## nsys: half the wall clock is the driver thread, not the GPU

`nsys profile --stats=true`, 40 tokens:

| CUDA API | calls | total | per token |
| --- | ---: | ---: | ---: |
| `cuStreamSynchronize` | 1,922 | **749 ms (33 %)** | 48 syncs |
| `cuMemcpyHtoDAsync` (pageable expert slabs) | 33,425 | 556 ms | 836 copies |
| `cuLaunchKernel` | 213,225 | 431 ms | **5,331 launches** |
| `cuMemcpyDtoHAsync` | 7,391 | 178 ms | 185 copies |

GPU kernel time 1,310 ms; H2D DMA 1,530 ms (19.8 GB); D2H 9.6 ms. Kernels and
copies are near-serialised, so neither the SMs nor the copy engine ever
saturates — which is exactly the "CPU busy, GPU idle, never both" profile.

`gemv_q8_0_mmvq_q8_1_f32` 454 ms / 16,710 launches is the routed-per-expert
chain: 4 launches per expert per layer because `gpu_moe_experts_fused` is gated
on Q4_K/Q6_K (`fused_ok`), so an IQ2_XS pack never gets the grouped launch.

## The 19.7 headline was partly a routing bug (now fixed)

`--tail-skip N` zeroed ranks with `kx >= tail` instead of `kx >= n_used - tail`,
so **N=1 discarded ranks 1..9 — nine of ten experts**, not one. The published
"inverted curve" (0 `12.0` … 1 `17.3` … 7 `13.3`) is monotone in *how much
routing was thrown away*, and "1 is both the fastest and the most accurate" was
backwards. Fixed; `--tail-skip 1` now drops one expert (tail_skipped 11,010 → 25
per token over 64 tokens).

Honest numbers on this box, this pack, `-c 8192 --kv-type int4`:

| config | decode |
| --- | ---: |
| full routing, pool 2054 MB (944 slots), hit 67 % | **12.7–12.9 tok/s** |
| full routing, pool 2074 MB (953 slots), hit 70 % | 12.8–12.9 |
| full routing, pool 1887 MB (867 slots), hit 63 % | 11.1–13.6 |
| `--tail-skip 1` (before the fix, 9/10 dropped) | 15.7–17.1 |
| `INX_NO_HINT=1` (no prefetch) | 3.8 |

Run-to-run spread on identical flags is 6.0 → 12.5 tok/s: the routed set is
42 GB against 29 GB of RAM, so whether the hot slabs survived in the page cache
dominates every other effect. Any single sample is ±5 tok/s.

## Ranked fixes that remain (measured or bounded)

1. **Mapped-doorbell CPU pool** (Basalt item 1) — removes the 21 ms of
   per-layer drain and, more importantly, lets the 36 ms host GEMV overlap the
   17 ms GPU chain instead of alternating with it. Bound: `max(36,17)` ≈ 40 ms
   → ~22–25 tok/s. This is the only change that reaches the old headline at
   full accuracy.
2. **One pinned H2D per pool per layer.** 33,425 pageable copies per 40 tokens
   block the driver thread (556 ms) and stage through a bounce buffer. Gather a
   layer's missed slabs into the prefetcher's pinned ring, issue 3 copies, and
   the host thread stops blocking.
3. **Grouped expert GEMM for IQ formats** — `fused_ok` only accepts Q4_K/Q6_K,
   so this pack runs 4 launches/expert. 5,331 launches/token is ~11 ms of pure
   API time before any kernel runs.
4. **Pool size is still the cheapest tok/s**: 867 slots 11.1, 944 12.7,
   953 12.8–12.9. It tops out at 2074 MB on an 8 GB card at `-c 8192 int4`.
