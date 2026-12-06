# Survey: the five proposed mechanisms, against 40 pulled engines (2026-12-06)

All engines in `/run/media/irfan/models/inference-engines` pulled before this
survey (TensorRT-LLM aborts mid-pull as it has all session; Betelgeuse has
diverged and cannot fast-forward). Every claim below is a file I opened, not a
summary of a README.

The priority column comes from `INX_PROF` / `nsys` on this box, not from taste:
on Qwen3.8-Flash-Next UD-IQ2_XS, 78 ms/token = host expert GEMV 36-40 ms (48 %)
+ `ctx.sync`/D2H 21 ms (27 %) + GPU 17 ms (22 %). Anything that does not touch
one of those three numbers is not on the path to 20 tok/s.

| # | Mechanism | Touches | Verdict |
|---|---|---|---|
| 1 | Basalt mapped-doorbell CPU pool | 27 % + the 48/17 serialisation | **do first** |
| 2 | F16 activations end-to-end | part of the 22 % | later — see numbers |
| 3 | INT4 tensor-core GEMM | 0 % today | **shape is wrong**, see below |
| 4 | WMMA tensor-core attention | attention is 4 ms/token = 5 % | skip |
| 5 | Persistent decode kernel | needs 1 + 3 first | the endgame |
| 6 | Grouped expert GEMM for IQ | 5,331 launches/token ≈ 11 ms | **do second** |

## 1. Basalt's non-sync, non-D2H handshake — real, portable to sm_89

`basalt/src/models/qwen4exp/kernels/native_moe.cu:196` (`dm_combine4_kernel`):

```cuda
st_release_gpu(cpu_seen, ring | 0x80000000u);   // one thread, whole grid waits on a word
while (*cpu_done < ring) __nanosleep(64);
```

then every thread reads the CPU's rows **in place** from pinned host memory with
`__ldcv` and forms the weighted sum on the device. The activation goes out over
mapped memory too: `dm_mix_publish_kernel` copies `xq`/`x` into host-mapped
buffers and rings `seq_m` (`dec_moe_host.cuh`), which the pool polls.

So the contract is two mapped `u32` words and two mapped buffers. No
`cudaStreamSynchronize`, no result D2H, no `cudaMemcpy` in the layer loop.
`__nanosleep` is sm_70+, mapped host memory is universal — **nothing here needs
sm_90**. The same pattern is in `Strata` (54 hits), `PolyStrata` (47) and
`project-maya` (41), i.e. it survived four rewrites of the same lineage.

infernix does the opposite per routed layer: `ctx.sync()` → `ids` D2H → resolve
→ `x` D2H → host GEMV → `acc` H2D. 48 layers, 48 stream drains, 5 API round
trips each. This is the 21 ms and most of the missing overlap.

## 2. F16 activations end-to-end — cheap in bytes, expensive in surface

The activation is 2,560 f32 = 10 KB/token. Halving it saves 5 KB of a 10 KB
transfer and nothing else on this model: the per-token bytes are 460 expert
slabs × 2.18 MB = 1 GB of **weights**, of which the host copies ~285 MB. The
activation is a rounding error. What it *does* touch is the dp4a decode path
(`gemv_dq8_body<fmt>` quantizes to Q8_1 today) and the whole attention/DeltaNet
chain.

Engines that made this switch have a use for it that this box does not: `vllm`,
`sglang`, `flashinfer` (174 files with `nvcuda::wmma`) and `TensorRT-LLM` keep
activations f16/BF16 because they are **compute-bound** at batch > 1. On a
1 token/step, PCIe+RAM-bound MoE, f16 activations buy under 2 %.

Verdict: not a bottleneck lever here. Worth it only as part of item 5, where
the whole chain is one kernel and the activation stays in registers/smem.

## 3. "INT4 tensor-core GEMM via mma.m16n8k32" — that instruction shape does not exist

Across all 40 engines the `mma.sync` shapes actually emitted are:

```
5571  mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32      (FP8)
 242  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32          (INT8 — basalt)
   1  mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32          (INT4)
```

INT4 has **no `m16n8k32` form** in PTX; it is `m16n8k64` for `s4`/`u4`
(`mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`, sm_80+) or `m8n8k32`. So
"INT4 via m16n8k32" cannot be written; the two real choices on Ada are

* `m16n8k64.s4.s4.s32` — needs the IQ2_XS slabs repacked from GGML blocks into
  64-wide int4 tiles **plus** per-32-group scales applied after the mma. That is
  a new packed format and a converter, i.e. the same class of work as
  `--repack` already does for Q4_K.
* `m16n8k32.e4m3.e4m3` (FP8) — what 5,571 call sites in this tree chose. Ada has
  FP8 tensor cores at 2× the int8 rate; basalt's own Blackwell `nvfp4` path is
  the same idea one generation on.

Either way it addresses the **resident** experts' GEMV, which is inside the
17 ms GPU term (~5 ms of it, since `gemv_q8_0_mmvq_q8_1_f32` is 454 ms/40 tokens).
The 48 % host term is untouched by it. Do it after items 1 and 6, and pick the
FP8 shape unless the pack is being repacked anyway.

## 4. WMMA tensor-core attention — measurably not worth it

Attention + DeltaNet + mixers is `attn=4.27 ms` of a 78 ms token (8 %), and the
decode attention kernel itself is `flash_attn_decode_q4kv` = 15.8 µs × 48 layers
= 0.76 ms/token (nsys: 468 instances, 7.4 ms over 40 tokens). Converting it to
f16 WMMA can win at most ~1 ms/token = 1.3 %, and it risks the int4-KV
correctness that this branch spent a session on.

For contrast, the engines that have heavy WMMA attention kernels (`flashinfer`
174 files, `llamAmpere` 27, `TensorRT-LLM` 21) are prefill/batched-decode
engines: with 64 columns in flight the attention flops dominate. Single-stream
decode on a MoE is a bandwidth problem. Skip.

## 5. Persistent decode kernel — the endgame, gated on 1 and 6

`flashinfer` (132 files), `TensorRT-LLM` (24), `vllm` (20), `Strata` (17),
`basalt` (14) all have persistent decode kernels: one launch holds the SMs for
the whole layer stack and pulls work from a device-side queue.

infernix cannot do that yet for a structural reason nsys makes visible:
**213,225 launches for 40 tokens**, and between them 48 host round trips per
token for the router result. A persistent kernel needs those round trips to
become device-side (item 1) and the per-expert chain to become one grouped
launch (item 6) before "one launch per token" is even expressible.

Order: 1 → 6 → 5. Doing 5 first would mean a kernel that spins while the host
is still resolving slots — i.e. the same stalls, now inside a kernel where nsys
can no longer see them.

## 6. Grouped expert GEMM for IQ formats — do this second

`gpu_moe_experts_fused` exists but `fused_ok` requires
`FfnFormat::Q4_K`/`Q6_K`, so on this IQ2_XS pack every resident expert runs the
per-expert chain: `gemv_dq8_id_f32_<fmt>` ×3 + `fused_silu_mul` +
`moe_scale_accum` = 5 launches per expert per layer, ~30 of the 111 launches a
layer issues.

* `gemv_dq8_id_f32_<c>` indexes one expert (`ids[k_idx]`) and its body uses only
  `blockIdx.x` — verified in `GEMV_DQ_KERNEL` (3 uses of `blockIdx.x`, none of
  `.y`). A grouped wrapper is therefore mechanical: `ids[blockIdx.y]`, output at
  `y + blockIdx.y*rows`, grid `(row_blocks, n_used)`.
* The only new requirement is per-slot gate/up/output scratch
  (`n_used × n_ff × 4 B` = 25 KB, and `n_used × n_embd × 4 B` = 100 KB), which
  is 125 KB of the budget — the pool line reports 672 MB free after allocation.
* `moe_scale_accum_f32` then becomes one launch over `k` instead of one per
  expert, giving **4 launches per layer instead of 30**.

Reference implementations of the same idea, in increasing order of complexity:
`basalt moe_grouped_s2` (sorts (token, expert) pairs, then one grouped kernel per
format), `Strata`/`PolyStrata` (53/54 files), and the Triton `grouped_gemm` in
`sglang`/`vllm`/`flashinfer` (238/102/59 files) for the batched-verify shape.

## What was actually changed this session

| change | file | measured |
|---|---|---|
| `--tail-skip N` no longer zeroes ranks 1..9 (was `kx >= tail`, now `kx >= n_used - tail`) | `llama_cuda.rs` | tail_skipped 11,010 → 1,612 / 64 tok; output unchanged |
| shared-expert overlap hook is consumed on non-Q4_K packs, queued before the layer's drain | `llama_cuda.rs` | GPU has work queued across the sync; no regression (12.7 tok/s) |
| full-routing baseline re-measured and documented | `README.md`, `ANALYSIS_*.md` | 12.7 tok/s, 78 ms/token, split 48/27/22 |

`INX_PREFETCH_K` 8/6/4 and `INX_IQ_VNNI` were swept three times; results swung
3.7 → 12.9 tok/s between identical runs because the 42 GB routed set no longer
fits the 29 GB box's page cache after enough runs. Those knobs need a
`drop_caches` + median-of-5 protocol to be decided, and were left at their
committed defaults rather than tuned on confounded data.

## Landed: grouped expert GEMM for IQ formats (`INX_IQ_GROUPED=1`)

Implemented this session, because item 6 is the only entry on the list that
needs no new format and no new VRAM.

* `crates/infernix-tensor/src/cuda.rs` — `gemv_dq8_gid_f32_<fmt>`: the same
  `gemv_dq8_body<fmt>` the per-expert kernel runs, with `ids[blockIdx.y]`
  selecting the pool slot and the output/activation advanced by
  `y_stride` / `xq_stride` per rank. Emitted for every non-F32 GGML type, so
  IQ2_XS, IQ4_NL, Q2_K, Q3_K, Q5_K and the rest all get it.
* `crates/infernix-engine/src/llama_cuda.rs` — `gpu_gemv_bigrows_grouped` and
  `gpu_moe_experts_fused_iq`: quantize the activation once → grouped gate →
  grouped up → SwiGLU over the flat `n_used*n_ff` → one
  `quantize_q8_1_f32_blocks` over the intermediates → grouped down → one
  `moe_weighted_sum_add_f32`. It reuses `moe_mx` (f32 + Q8_1 scratch) and
  `moe_eout_buf`, all already sized `n_used × n_ff` / `n_used × n_embd`, so the
  path allocates **zero** new bytes.
* It composes with `--defer-misses`: a deferred rank is a negative slot id,
  which the grouped GEMV returns on and `moe_weighted_sum_add_f32` skips, so the
  host half joins exactly as before. (The Q4_K fused path cannot do this — it
  bails on `deferred.is_empty()` — which is why the first version of this
  change measured no launch reduction at all.)

Measured, `nsys`, 64 tokens, same flags, `--tail-skip 0`:

| | launches | decode |
|---|---:|---:|
| per-expert chain (default) | 353,696 | 7.8 tok/s |
| `INX_IQ_GROUPED=1` | **334,650 (−19,046, −5.4 %)** | 7.9 tok/s |

Output is byte-identical (`cmp` on 24 greedy tokens: `Paris. Paris is located in
the north-central part of the country…`). The win is ~300 launches/token ≈
0.6 ms/token, so it is a rounding error next to the host GEMV — which is the
honest verdict on the whole "launches are slow" hypothesis: 5,331 launches per
token cost ~11 ms of API time, but removing 5 % of them cannot move a 78 ms
token that spends 36 ms on the CPU and 21 ms waiting.

Left opt-in because the 64-token numbers above were taken on a box whose page
cache no longer holds the 42 GB routed set (7.8 tok/s against 12.7 earlier in
the same session), so the speed delta is inside the noise. Flip the default once
it has a `drop_caches` + median-of-5 run behind it.

---

# Kernel launching: what the literature says, and what was built

## What the web says (sources read, not paraphrased from memory)

* **Persistent kernel vs megakernel vs CUDA graph** — one grid sized to the
  hardware, blocks pull work from a queue; a megakernel additionally fuses the
  whole forward pass so intermediates never round-trip to HBM between ops.
  A graph replay removes only the *host* cost; the megakernel also removes the
  on-GPU launch boundaries. (ai-infrastructure.net/persistent-kernels-megakernels,
  theorempath.com/topics/megakernels)
* **Cooperative launch is mandatory for in-kernel barriers** — `grid.sync()`
  requires `cudaLaunchCooperativeKernel`, and the grid must fit co-resident:
  `multiProcessorCount × cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
  (NVIDIA CUDA Programming Guide, Cooperative Groups)
* **AutoMegaKernel** does exactly this for Llama decode: one
  `cudaLaunchCooperativeKernel`, one threadblock per SM, warp-specialised
  Loader/Consumer/Storer/Controller roles, whole forward pass in one launch,
  token-for-token identical to HuggingFace greedy. (emergentmind.com/topics/
  automegakernel-amk)
* **Mirage Persistent Kernel** is the reference compiler for the same idea,
  reporting 1.2–6.7× latency. (github.com/mirage-project/mirage)
* **The counter-result matters most here:** Together AI deleted their
  megakernels — `torch.compile` + **CUDA Graphs + Programmatic Dependent Launch**
  recovered 98 % of the megakernel's speed on H100, and on MoE models a single
  launch config (one register budget, one warp count) made the megakernel
  *slower* than separate kernels. (agentspulse.github.io/tutorials/
  megakernel-vs-cuda-graphs)

That last point decides the design for this card. PDL is `sm_90+`; the 4060 is
`sm_89`, so half of Together's recipe (the part that overlaps consecutive
kernels) does not exist here — which is the same finding
`ANALYSIS_ADA_VS_BASALT.md` reached about Basalt's `pdl_wait()`. A hand-written
megakernel is then the only way to get the intra-token overlap, and it is
exactly what a MoE with a **host** expert pool cannot express: the host is part
of the graph.

## What was built: the mapped doorbell (`INX_DOORBELL=1`)

Basalt's handshake, ported — the piece a persistent kernel would need anyway.

* `crates/infernix-tensor/src/cuda/kernels/kepler_gemv_q4k_mmvq.cu` —
  `moe_doorbell_publish` copies activation + ids + routing weights + the next
  layer's predicted ids into a page-locked, device-mapped host buffer and rings
  one `u32` after `__threadfence_system()`; `moe_add_mapped_spin` is the reverse
  direction (one thread waits on the host's word, the block reads the pool's
  rows in place).
* `crates/infernix-tensor/src/cuda.rs` — **`host_register_mapped`**: a
  read-write `cuMemHostRegister`. The existing `host_register_readonly` tries
  `CU_MEMHOSTREGISTER_READONLY` first, which is correct for an expert slab the
  GPU only reads and wrong for a buffer the device writes. Nothing rejects those
  stores at launch; the run just goes undefined.
* `crates/infernix-engine/src/llama_cuda.rs` — `struct Doorbell`, the publish
  and a host spin with a 250 ms budget that degrades to the old `ctx.sync()`
  rather than hanging. The deferral path also takes `x` and `w` from the mapped
  buffer instead of issuing two more D2H copies.

### Measured (final — the kernel actually loads)

`moe_doorbell_publish` first landed in
`cuda/kernels/kepler_gemv_q4k_mmvq.cu`, which is the **pre-Pascal simulation**
variant; the module this GPU loads is `GEMV_Q4K_MMVQ_KERNEL`, a raw string in
`cuda.rs`. Until that was noticed the symbol was not found, the code took its
documented fallback, and the "win" below looked like +48 % — it was run-to-run
variance. Two lessons, both kept in the code: the fallback is what kept it
correct, and a warning in the log is not the same as a measurement.

All-GPU path (`--defer-misses false`, so the comparison is bit-exact):

| | decode | output |
|---|---:|---|
| sync + D2H (default) | **13.6 tok/s** | `Paris. Paris is located in the north-central…` |
| `INX_DOORBELL=1` | **14.8 tok/s (+9 %)** | **bit-identical** (`cmp`) |

Deferral recipe (the README's tuned flags):

| | decode |
|---|---:|
| sync + D2H (default) | 12.8 / 13.0 tok/s |
| `INX_DOORBELL=1` | **10.5 tok/s — a loss** |

The mechanism works in both cases (per 24 tokens `cuStreamSynchronize` 1,155 →
768, D2H 4,305 → 2,785), and the difference is the whole lesson: on the deferral
recipe the host already has ~35 ms of its own GEMV per token to hide the round
trip behind, so the publish kernel and the spin are pure added cost. The
doorbell only pays where the host has nothing else to do — the all-resident
path, +9 %.

## Two findings worth keeping

1. **The doorbell is a residency-dependent win: +9 % all-resident, −18 % when
   the host pool is the pole.** Keep it opt-in and gate it on "the host has no
   experts to compute", not on a flag the user has to know about.
   Deferred experts are computed on the host with Q8_K activations and resident
   ones on the GPU with Q8_1, so which experts missed changes the arithmetic.
   Comparing token text between two runs is therefore *not* a correctness test
   for this engine unless `--defer-misses false`. An afternoon went into a
   "regression" that was this. **Test bit-exactness on the all-GPU path only.**
2. **The launch count was never the problem.** 5,331 launches/token is ~11 ms of
   API time in a 75 ms token, and the grouped IQ chain that removes 5 % of them
   moved nothing. What the doorbell removes is *round trips*, and they only cost
   when the host has nothing else to do — i.e. when the experts are all resident.

## What a persistent kernel would have to do here (design, not built)

1. Host pool runs **one layer behind**: the GPU publishes ids and spins at the
   combine (`moe_add_mapped_spin`) instead of the host spinning on the router.
   That is what converts `host 35 ms + GPU 18 ms` into `max(35, 18)`.
2. The expert chain becomes **one cooperative launch per layer** —
   grid = `SMs × cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `grid.sync()`
   between gate/up → SwiGLU+quantize → down → weighted sum. That is 48 launches
   per token instead of ~1,300, and it is the only place a megakernel helps on
   `sm_89`, because PDL cannot overlap the boundaries for us.
3. Only then does "one launch for the whole stack" become expressible.
