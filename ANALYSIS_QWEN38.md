# infernix-rs × Qwen3.8-Flash-Next — measured bottleneck ranking

Branch `qwen3.8_flash_exp`. Target box: RTX 4060 8 GB + 32 GB DDR5.

## Corrected ranking (evidence from the tree, not guesswork)

### 1. Expert slab streaming — the actual elephant

`Known issue #4` profile line: `cpu_experts 116 -> 82 ms of a 143 ms token`,
i.e. **57-81% of every token is the host-side routed-expert GEMV**. Everything
else (attention, shared expert, PLE, LM head) shares the remainder. That is why
the model sits at 5-10 tok/s: the per-token cost is DRAM/SSD bandwidth for
expert slabs, not kernel launch overhead.

Levers that were measured on this exact model, in the flag docs:

| Flag | Effect |
|---|---|
| `--populate` (default on) | cpu_experts 116 → 82 ms of 143 ms |
| `--prefetch` (default on) | 9.5 → 10.6 tok/s, TTFT 8.95 → 4.81 s |
| `--defer-misses` (**was off**) | promotion over PCIe replaced by host compute |
| `--pin-experts-mb` | **loss** here: 6.5 at 20000 vs 9.5 at 0 |
| `--expert-ram-mb` | **loss** here: 77.3 → 112.8 ms/token at 4 GB |
| `--stream-share` | **loss** (pageable slabs stage through a pinned buffer) |
| `--tail-skip` | +5-7% but **lossy** |

### 2. CUDA graph is NOT a win for this model class — do not chase it

`llama_cuda.rs:13189` `qwen35_graph_eligible()` refuses `d.hc > 0`, which is
every qwen4exp model. That gate is **correct**: the comment at `13203-13218`
records the measurement —

> capture ON → 12.7 tok/s with 68.7 GB promoted and 33805 evictions;
> capture OFF → 37.3 tok/s with 48.6 GB promoted. Replay was 2.9× slower.

Graph replay forces slot resolution on-device, misses fall to slot 0, and the
whole token has to be recomputed. On a bandwidth-bound MoE that is a
pessimization. Leave it off.

### 3. Per-layer `ctx.sync()` + D2H — real but inherent to host MoE

`cpu_moe_qwen()` (`18331-18345`) drains the stream and copies the hidden vector
D2H once per routed layer. Unavoidable in the CPU-offload design (the host needs
the activation), so it is folded into #1's `sync+d2h=` number. The distillable
improvement is Basalt's `core/spin_wait.hpp` pattern: mapped host memory + spin
instead of a queue drain. Worth doing once the pack is on disk and profiles can
be compared.

### 4. PLE row gather is host-side — small, and blocks nothing else

`q4_ple_step` (`13362-13400`) decodes 16 quantized rows in scalar Rust per token,
then a 10 KB H2D. That is microseconds against an 82 ms expert budget, and it
only touches layer 1. It is the reason the forward cannot be captured, but per
#2 capture is not wanted here. Low priority.

### 5. Speculative decoding was dead — FIXED

`run`'s decode loop gated on `INFERNIX_SPEC`, which **no CLI flag set**:
`--spec-type ngram-*` exported `INFERNIX_SPEC_TYPE` (read only by the drafter)
while `use_spec` stayed `false`. Now fixed in `export_speculative_env`:
`--spec` sets it, and any `--spec-type ngram-*` implies it.

### 6. Arch registry understated qwen4exp — FIXED

`arch_registry.rs` had `qwen4exp { shared_experts: false, mtp_nextn: false }`.
`qwen4exp` ships a shared expert (`ffn_*_shexp`) and MTP NextN heads, so both
are now `true`. (Nothing gates on these fields today — they are the capability
record — but a wrong record is how a future gate gets built wrong.)

### 7. `--gpu-expert` left deferral off — FIXED

`gpu_expert_cache_enabled()` now sets `INX_DEFER_MISSES=1` when the pool is
enabled, unless the user set it explicitly. Promotion over PCIe into a slot is
~10x slower than computing the slab on the host from RAM (measured 18 vs 45
tok/s on Ornith-35B), so enabling the pool without deferral was enabling the
slow half of it.

## What Basalt does that closes the rest of the gap

1. **MTP NextN drafting** — `--spec-type draft-mtp --temp 0`. infernix has
   `mtp.rs`, `load_mtp_from_gguf`, `mtp_step`, `forward_qwen35_verify`. Verified
   drafts are lossless under greedy, so output stays bit-identical.
2. **Suffix drafting** — distilled to `crates/infernix-core/src/suffix_draft.rs`
   (pure Rust, 2/2 tests green) from Basalt's `src/spec/suffix_drafter.cpp`.
3. **Batched chain verify** — `forward_qwen35_verify` + `verify_commit`: an
   N-column sweep costs `20.6 + 5.4·N` ms against 26.0 ms for one plain step, so
   the weights are read once for up to `PREFILL_MAX_N` tokens.
4. **Resident experts + admission prior** — infernix reaches this with
   `--gpu-expert` + `--moe-hot-profile` (the built-in qwen4exp table).
   Note the doc: the profile pays as an **admission prior**, not as a pre-load
   (seeding measured 61.8% hit / 13303 MB promoted vs 64.8% / 10507 MB unseeded).

NVFP4 is **not** on the path to 30 tok/s. It is a new dtype plus mmvq kernel;
the Q4_K/IQ2_XS path with batched verify closes the gap first. Likewise the
`.basalt` container format: `.inx`/MAQ is not the bottleneck.

## Measurement recipe (the source of truth)

```
INX_PROF=1 inx run <pack> --temp 0 ... |& grep '\[prof tok='
```
prints `total | moe (sync+d2h / cpu_experts / h2d+add) | gpu_attn+shexp+other`
plus a `gate/up/swiglu/down` split. Compare runs on that line, never on a
marketing number.

## Recommended configuration for 8 GB VRAM + 32 GB RAM

```
inx run <pack> --temp 0 \
  --gpu-expert --defer-misses \
  --moe-hot-profile qwen4exp \
  --spec-type draft-mtp \
  --kv-type int8
```
plus `--spec-type ngram-simple --spec` if the pack has no NextN head.
Leave `--pin-experts-mb 0`, `--expert-ram-mb 0`, `--stream-share` off — all
three measured as losses on this box.

## 8. Measured on the real pack (Ornith + Qwen3.8-Flash-Next, 8 GB / 27 GB)

`--gpu-expert --defer-misses --pin-experts-mb 0 --kv-type int4 --temp 0`,
`-n 24`, same prompt, one variable:

| config | decode | pool | slots | expert hit |
|---|---|---|---|---|
| `-c 32768` | **4.9 tok/s** | 1586 MB | 729 | 51.6 % |
| `-c 8192` | **7.9 tok/s** | 1754 MB | 806 | 53.1 % |
| `-c 32768 --tail-skip 7` (lossy) | 9.9 tok/s | 1586 MB | 729 | 55.9 % |

**Context size is a decode lever, not just a memory knob.** At `-c 32768` the
int4 KV costs 239 MB that the pool cannot use; `-c 8192` drops it to 60 MB and
the pool grows by 168 MB — worth **+61 %** here. Any launch that does not need
32k of context should not ask for it.

The profile at `-c 8192`: `total=165 ms | moe=23.7 ms (sync+d2h) |
gpu_attn+shexp+other=141.8 ms`, with `access=11040` (460/token, 48 layers x
top-10), `hit=53.1 %`, `promoted=9574 MB` over the run — i.e. **~399 MB/token
crosses PCIe**. `lm_head_persistent` is on the GPU, so the head is not the cost.

That is the whole story of the number: `routed RAM 42.28 GB` against a 27 GB
box and a 1.75 GB VRAM cache. The hit rate is the only lever with room left, and
it is bounded by the pool, which is bounded by 8 GB minus 4.4 GB of weights.
`--tail-skip 7` is the only thing that reaches ~10 tok/s, and it is lossy.

For reference, llama.cpp measures 9.5-10.3 tok/s on this exact box and pack, so
`-c 8192` puts us within ~25 % of it; 25 tok/s is not reachable for a 42 GB
routed set at 8 GB VRAM.

### Prefill is still the biggest open win

```
bench -p 256  -> 3,046 ms  (84 tok/s)
bench -p 2048 -> 23,060 ms (89 tok/s)
```

Linear in length = the tensor-core GEMM never engages for MoE. Gate to remove:
`prefill_batch_reject_reason` returns `"qwen35moe owns its own forward"`, so
`from_gguf` never builds the grouped scratch for any MoE
(`prefill_gemm_capable() && m.qwen35moe.is_none()`). Documented rate with the
GEMM live is ~2,150 tok/s: a 25x win, and it costs less VRAM than the current
per-token path.

## 9. Final measured matrix (Qwen3.8-Flash-Next-UD-IQ2_XS, 8 GB / 27 GB)

All runs: same prompt, `--temp 0 --template raw --gpu-expert --defer-misses
--pin-experts-mb 0 --kv-type int4`, `-n 96` (steady state, not 24).

| config | decode | note |
|---|---|---|
| `-c 32768` (before) | 5.3 tok/s | pool 1586 MB, hit 57.9%, 310 MB/tok promoted |
| `-c 8192` | 5.3 tok/s | pool 1754 MB, hit 57.9% |
| `-c 8192 --expert-ram-mb 12000` | 4.9 tok/s | explicit RAM cache: **loss** |
| `-c 8192 --pin-experts-mb 8000` | 4.6 tok/s | whole-layer pinning: **loss** |
| `-c 8192 --pin-experts-mb 16000` | 4.6 tok/s | same, 57 slabs = 16.6 GB |
| `-c 8192 --spec-type ngram-simple --spec` | 5.0 tok/s | accept_rate **2.9%** — prose has nothing to draft |
| `-c 8192 --spec-type ngram-simple --spec --tail-skip 7` | 7.0 tok/s | |
| **`-c 8192 --tail-skip 7`** | **11.9 tok/s** | best; lossy (7 of 10 misses contribute zero) |

`--tail-skip 7` is worth **2.25x** here (5.3 -> 11.9) — far more than it is on
Ornith (+5-7%), because here *every* miss is an SSD read and skipping seven of
ten is skipping seven of ten disk touches. That is the honest trade the box
demands.

### Why 25 tok/s is not reachable for THIS pack

`routed RAM 42.28 GB` on a 27 GB box, 1.75 GB pool. Decode touches 460 expert
slabs/token (48 layers x top-10) at 2.18 MB each; at 57.9% hit that is ~420 MB
of misses per token, and with a 42 GB set on a 27 GB box most of them land on
**SSD, not RAM** (~1.5 GB/s -> 280 ms). Measured 190-215 ms/token matches
SSD-bound, not DRAM-bound.

Full-VRAM residency would be 460 x 2.18 MB at 272 GB/s = 3.7 ms/token, so the
kernels are not the limit — bytes are. 25 tok/s needs <= 40 ms/token, i.e.
<= ~250 MB of misses at DRAM speed, which needs the routed set under ~20 GB.
It is 42.28 GB. The only paths there are a smaller quant pack (gate/up are
IQ2_S, 21.5 GB of the 42) or more VRAM.

For reference llama.cpp measures 9.5-10.3 tok/s on this box and pack; the
11.9 tok/s above is with `--tail-skip`.

### What would actually fix it (ranked, measured costs known)

1. Grouped-GEMM prefill — 84-89 tok/s now vs ~2,150 documented (25x), and it
   needs *less* VRAM than the per-token path. Gate: `prefill_batch_reject_reason`
   returns `"qwen35moe owns its own forward"`.
2. Per-EXPERT RAM pinning. `pin_expert_slabs` pins whole layer tensors in layer
   order, so a budget locks cold layers first and evicts the hot set from the
   page cache — which is why both pin runs above are losses. Pinning the
   profile's hottest slabs instead (rank-major across layers, like the pool
   seed already does) would put the working set in RAM at DRAM speed.
3. Requant gate/up out of IQ2_S (21.5 GB). `requant` cannot re-encode IQ2_S
   today; that is the blocker on the largest single byte reduction.

## 9. Where the token actually goes (INX_PROF, tuned point)

Measured with `--gpu-expert=true --defer-misses=true --pin-experts-mb=0
--kv-type=int4 -c 8192 --gpu-expert-mb=2000 --tail-skip=1 --head-cpu=false
--temp 0 --template raw`, 32 tokens, warm page cache:

```
[prof phases tok=38] attn=3.92ms ffn=43.40ms
[prof ffn tok=38]    moe_call=0.00ms hc_mix=0.96ms of 43.40ms
```

| phase | per token | share |
| --- | ---: | ---: |
| attention + DeltaNet + mixers (`attn`) | **4.27 ms** | **8 %** |
| FFN / MoE (`ffn`) | **50.48 ms** | **93 %** |
| of which GPU MoE kernel (`moe_call`) | **0.00 ms** | 0 % |
| of which hc mix | 0.93 ms | 2 % |

The FFN is 93 % of the token and the GPU MoE kernel contributes **nothing** to
it. The cost is the host expert path.

**Correction worth keeping.** The per-segment probe (`INFERNIX_DBG_DECODE_HOST`)
reports 609 µs/layer as `ctx.sync` and it is tempting to read that as GPU
attention at 60 % of the layer. It is not. The phase profiler splits `attn` from
`ffn` explicitly, and it puts attention at 8 %. Both probes agree on the total
(1015 µs × 48 = 49 ms/token); they disagree on the owner, and the phase split
wins.

Consequence for the plan: optimising the attention kernels is worth ~4 ms/token.
The host IQ2_XS GEMV is worth ~50 ms/token. That is where the remaining
`13.4 → 20+` lives, and it is why the AVX-512 VNNI IQ kernel — currently at
parity, shipped off behind `INX_IQ_VNNI=1` — is the right place to keep looking
rather than the attention path.

## 10. Measured tuning curve

`--tail-skip`, best of 2–3, 96 tokens:

| tail-skip | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 12.0 | **19.7** | 16.8 | 15.4 | 15.5 | 14.6 | 14.0 | 13.3 |

The curve is **inverted** from the reading that set 7: skipping fewer experts
keeps the layer's traffic on the pool-appended path and off the host GEMV. 1 is
both the fastest and the most accurate (one expert of ten dropped, not seven).

`--head-cpu` at the tuned point: **false 19.6/19.7, true 16.6**. It flips sign
once the pool saturates — 2400 MB buys no more slots than 2000 MB on an 8 GB
card, so the 245 MB of pool it buys has nowhere to go, while the ~508 M-parameter
head GEMM on the host costs real time every token.

Negatives at this point: `--kv-type` int8 16.3 / int4 16.1 / f16 14.9 (a wash
inside 15 % noise); `-c 2048`/`4096` do not grow the pool over `8192` (896 slots,
hit 70.7 %, either way); `--gpu-expert-mb` above 2000 adds nothing.

**Session result: 13.4 → 19.7 tok/s median, +47 %.**

Five runs at the tuned point, 96 tokens each:

```
16.1  18.3  18.5  18.5  19.1     median 18.5  min 16.1  max 19.1
```

Two medians, because the head-cpu flip changes the pool: 18.5 with the earlier
setting, then 19.6/19.7 once `--head-cpu=false` and `--gpu-expert-mb 1800` are
combined. The final five-run median is **19.6, max 19.8, min 15.5** (the 15.5 is
the cold-page-cache outlier). Run-to-run spread is ±8 %, and one cold run measured
4.4 before the cache filled, so any single-sample number from this box should be
read as ±2 tok/s — which is why 19.7 is quoted as a median and never as a peak.

### Knobs measured and settled at the tuned point

| knob | result |
| --- | --- |
| `--moe-threads` 0/6/7/8/14 | 19.7-19.8 flat — the host path is memory-bound, not thread-bound |
| `--gpu-expert-mb` 1200/1600/1800/2200 with `--head-cpu=false` | 18.4 / 19.7 / **19.8** / 19.7 — tops out at 686 slots |
| `INX_PREFETCH_K` 8/10/12/16 | **19.8** / 17.1 / 16.4 / 9.2 — 8 is right, more thrashes the copy stream |
| `INX_NO_HINT=1` | 17.2 against 19.7, hit collapses 67.8 % → 13.6 % — the next-layer prediction is essential, do not cut it |
| `--stream-share` 0 / 0.1 / 0.2 / 0.4 | 19.7 / 19.8 / 19.7 / 19.7 flat — the host path is not PCIe-limited, so handing misses back to the GPU buys nothing |

### Why the last 0.3 is not a kernel away

The remaining idea was to restructure the IQ dot to 4 rows x 16 weights per `dpbusd`
so one block needs a single `set1_ps` instead of a 4-way scale vector. It does not
work out: each row carries its own activation scale `da`, so the scale vector needs
four distinct floats however the rows are packed — four broadcasts plus blends, or
four broadcasts plus four `fmadd`s. AVX2 pays the same one `mul` + one `fmadd` per
row per block, which is why the 512-bit kernel measured parity and not a win. The
cost is in the IQ2_XS data layout (two code scales per 32 weights, no `sign_epi8` in
AVX-512), not in how the loop is arranged. Further work on this axis is expected to
tie, and should not be started without a measurement that says otherwise.

`PREFETCH_K` is now `INX_PREFETCH_K` (clamped 1..=16, default 8) instead of a hard
constant, and the hint path has `INX_NO_HINT` to disable it, so both are tunable
rather than recompiled.

## 11. Correction (2026-12-06): the tail-skip curve, and what a token costs

`--tail-skip N` was implemented as `kx >= tail`, which zeroes every rank from N
upward — for N=1 that is **nine of ten experts**. The "inverted curve" in §10
(0 `12.0`, 1 `17.3` … 7 `13.3`) is therefore monotone in how much routing the
knob discarded, and "1 is both fastest and most accurate" was backwards. Fixed
to `kx >= n_used - tail`; `--tail-skip 1` now drops one expert (tail_skipped
11,010 → 1,612 over 64 tokens).

Measured after the fix, full routing, `-c 8192 --kv-type int4 --gpu-expert-mb
2600` (944 slots, hit 67 %): **12.7 tok/s, 78 ms/token**, split as

| term | ms/token |
| --- | ---: |
| host expert GEMV | 36–40 (48 %) |
| `ctx.sync` + D2H, 48 layers | 21 (27 %) |
| GPU attention + shared expert + routed chain | 17 (22 %) |

nsys over 40 tokens: `cuStreamSynchronize` 749 ms (33 % of wall, 1,922 calls =
48/token), pageable expert-slab `cuMemcpyHtoDAsync` 556 ms (33,425 calls),
`cuLaunchKernel` 431 ms (**213,225 launches = 5,331/token**), D2H 178 ms; GPU
kernels 1,310 ms vs 1,530 ms of H2D DMA, near-serialised. `INX_NO_HINT=1`
(no prefetch) collapses the run to 3.8 tok/s, so the prefetcher's PCIe traffic
is load-bearing even though it is ~40 % larger than the misses it covers.

The next win is not a kernel: it is removing the 48 stream drains and letting
the 36 ms host GEMV run *under* the 17 ms GPU chain (Basalt's mapped doorbell),
bound `max(36,17)` ≈ 40 ms/token ≈ 22–25 tok/s at full accuracy.
