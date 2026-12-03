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
