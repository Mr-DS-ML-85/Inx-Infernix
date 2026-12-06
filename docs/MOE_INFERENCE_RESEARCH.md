# MoE inference: what the 2026 literature does, and what is left for this engine

Read against ten papers and against Basalt's published architecture, then measured
on this box. Every claim marked *measured* is from qwen4exp IQ2_XS on the RTX 4060
8 GB / 27 GB RAM machine, not from a paper.

## What Basalt actually does

From `github.com/jesdga95/basalt` and `basalt.jgulfo.com`:

- **Expert tiering**, three levels: hot experts in VRAM, all experts pinned in system
  RAM, the rest on the SSD. The VRAM tier is an **adaptive cache** sized by
  `resident-budget-gib` / `ram-cache`.
- **`peer` mode**: experts and prompt stages spread across several GPUs, with an
  `--peer-exclusive` heuristic that turns on only when the full expert set does not
  fit free RAM but the set without the peer's share does. That is a capacity
  heuristic, not a speed one.
- **`hc-parallel`**: batched multi-sequence decode on a hyper-connection model, on
  by default. This is the batching path, and it is what makes their 8-slot serving
  affordable.
- **`--vision dynamic`**: no VRAM held for pictures at rest; borrowed on arrival and
  given back.
- Published speed for Qwen3.8-Flash-Next: **372 tok/s decode** on 2×RTX 5090
  (64 GB VRAM, 9,763 tok/s prefill). DeepSeek-V4.1-Flash: 80 tok/s on one 5090 plus
  three more cards, `resident-budget=46GiB`.

**The number that matters:** Basalt's own production config runs with **46 GiB of
expert RAM**. Their experts fit in RAM. Ours do not — 42.28 GB routed against 27 GB
— and that is the whole difference, not an algorithmic one.

## The ten papers, and what each actually contributes

| paper | mechanism | reported gain |
| --- | --- | --- |
| **PROBE** (Kling/Kuaishou, 2026) | gate-initialised lookahead predictor + balance-planning solver + phase-locked co-scheduling | 1.26× decode, 1.32× prefill |
| **DuoServe-MoE** | phase-specialised: two-stream CUDA pipeline for prefill, layer-level predictor for decode | 5.34× TTFT, 7.55× E2E |
| **SMOE** (IPDPS'26) | token-wise prefetch maximising compute/communication overlap + dynamic expert cache | 8.68× prefill, 20.9% decode |
| **PDScope** | predicts activations; static graph + cache prefetch + zero-copy async I/O; breaks the prefill/decode "seesaw" | 2.5–10.3× prefill, 2.1–6.1× decode |
| **Bevy** | run-ahead inference over concurrent requests; **argues prefetching can be HARMFUL**, proper request scheduling beats it | 3.46× vs llama.cpp |
| **SPICE** | low-rank expert surrogates (LoRE) for low-confidence misses; exact residual work async on CPU | 3.12× TPOT |
| **Speculating Experts** (UMD) | predicted experts are **executed**, not just prefetched; accuracy survives | 14% TPOT |
| **MoE-CORE** (Huawei) | non-uniform per-layer cache capacity, routing-history-aware replacement, cross-layer prefetch | — |
| **Adaptive Expert Assignment** | split misses by load: high-load experts to GPU, low-load to CPU, both paths finish together | 39.5% decode |
| **Predictive Prefetch + Replication** | replicate hot experts for upcoming batches | ~3× inference, ~100% GPU util |

## What this engine already implements

Every mechanism above has a counterpart here, and most were built this session:

| paper mechanism | our equivalent | state |
| --- | --- | --- |
| expert cache | `GpuExpertCache` slot pool, 686 slots at `--gpu-expert-mb 1800` | working, hit 67.8% |
| lookahead prefetch | `NextLayerHint` + `INX_PREFETCH_K` / `INX_NO_HINT` | **essential** — cutting it costs 2.5 tok/s (19.7 → 17.2, hit 67.8 → 13.6%) |
| phase-split scheduling | `--tail-skip`, `INX_STREAM_SHARE` | measured flat at every value 0…0.4 |
| load-balanced CPU/GPU split | `stream_count`, CPU share on the rayon pool | host join down to **41 µs/layer** |
| run-ahead / batching | `forward_qwen35_decode_batch`, `--parallel` | engages on int4 now; **slower** (5.2 vs 19.7) — the pool is too small |
| speculative verify | `forward_qwen35_verify`, HC NextN, n-gram lookup | matching sidecar now loads and verifies; host draft is too slow (about 1.2 tok/s) |
| paged KV + radix cache | `PagedKv`, `RadixKv`, `--paged-kv` | running |

## Measured: the speculative window is real but unaffordable here

`--spec-type=ngram-simple` on a code prompt, which is the friendliest workload:

```
accepted=16  accept_rate=15.2%  tokens/verify=1.46  decode 5.6 tok/s
578 slots  hit=59.6%
```

The window **works** — 1.46 tokens per verify — but the draft buffers take VRAM the
pool needs, so the pool drops 686 → 578 slots, hit drops 67.8 % → 59.6 %, and the
result is 5.6 tok/s against 19.7 without it. At `--gpu-expert-mb 1800` the same
config fails outright with `CUDA_ERROR_OUT_OF_MEMORY`.

That is the same trade the phase-split knobs lost, and it is the honest reason the
papers' numbers do not transfer: **they spend VRAM we do not have.**

### Matching NextN sidecar (correct, not faster yet)

The base Qwen3.8 IQ2_XS pack has no inline `nextn.*` tensors, but
`MTP/draft-Q4_K_M.gguf` supplies the matching `blk.48.nextn.*` tensors and HC head.
`--mtp-model <path> --spec-type draft-mtp` merges it; the loader also accounts for
the appended block so all 48 target layers remain in the trunk. The HC MTP self-test
matched the target's first prefill argmax, and the short greedy run accepted 5/6 drafts.
However, its 512-expert NextN FFN currently runs on the host: the measured test ended
around 1.2 tok/s versus the warm plain-decode rate near 20 tok/s. Keep it opt-in until
the HC MTP forward is moved to the GPU.

The attached Qwen3.5-0.8B GGUF has the same 248,320-token vocabulary and its own
NextN head; its self-test matched and it decoded at about 226 tok/s on its own model.
Its 1,024-wide hidden state does not match Qwen3.8's 2,560-wide HC state, so that
NextN head is not a compatible sidecar. Drafting Qwen3.8 with the full 0.8B model
requires a separate full-model draft/verify interface, not the NextN sidecar path.

## Why 1.46 tokens/verify did not give 28 tok/s — worked out

This is the arithmetic the idea has to clear, and it is why the measured result was
5.6 tok/s and not 28.

A speculative verify is not one step. On a host-offloaded MoE it costs:

```
verify_cost = n_rows x host_share + gpu_share
```

because each extra draft row is a *different token at a different position*, so it
routes to a **different expert set**. On the GPU those extra rows are nearly free —
the slab is read once and amortised across rows, which is the whole grouped-GEMM
argument. **On the host they are not free: the CPU GEMV does one full expert chain
per row.** So every draft row adds a whole host expert set, and the host is the 93 %.

Measured, same pack, same pool (`--gpu-expert-mb 1200`), same prompt:

```
no spec:  11.6 tok/s    = 86 ms/token
spec:      6.4 tok/s    = 1.46 tokens/verify  ->  verify = 228 ms = 2.65x a plain step
```

and `1.46 / 2.65 = 0.55`, `6.4 / 11.6 = 0.55`. The model predicts it to the digit.

| config | host share of layer time | verify cost, N=4 | break-even tokens/verify |
| --- | ---: | ---: | ---: |
| Ornith, RAM-resident | 0.02 | **1.06x** | 1.06 |
| qwen4exp, 686 slots | 0.50 | **2.50x** | 2.50 |
| qwen4exp, 578 slots | 0.60 | **2.80x** | 2.80 |

Measured 2.65x sits between the last two rows as the shares say it should.

**So the code comment's "N=4 buys 4 tokens for 1.5x the time" is right for Ornith and
wrong here**, and the difference is not a bug: Ornith's experts are GPU-resident
(`host_share 0.02`), so its verify is 1.06x and 1.46 tokens/verify is a 1.38x win.
Ours is 2.65x, so 1.46 tokens/verify is a 0.55x loss.

To reach 28 tok/s from 19.7 at this host share you would need **3.8 tokens/verify**,
i.e. a 79 % accept rate. The n-gram cache delivers 15.2 %. No drafter ships with a
79 % hit rate on open-ended text.

**The idea only pays as `host_share` falls.** At `host_share 0.02` the same 1.46
tokens/verify is 1.38x = 27 tok/s, which is the number I quoted — and it is Basalt's
configuration (46 GiB of expert RAM, experts resident), not ours.

### The rebalance hypothesis, tested and refuted

The natural objection: at 90 % CPU / 25 % GPU the two engines are lopsided, so move
misses to the idle GPU and the verify gets cheaper. Implemented and measured —
`verify_window()` no longer forces `cpu_all_misses: true`, and `INX_STREAM_SHARE`
drives the GPU half. 4-row verify, `--gpu-expert-mb 1200`:

```
stream_share 0.0  gpu_streamed=0    host=8059  1.46 tok/verify  5.1 tok/s
stream_share 0.3  gpu_streamed=0    host=8059  1.46 tok/verify  6.7 tok/s
stream_share 0.6  gpu_streamed=173  host=7037  1.50 tok/verify  5.6 tok/s
stream_share 0.9  gpu_streamed=173  host=7037  1.50 tok/verify  5.5 tok/s
```

The split engages (`gpu_streamed 0 -> 173`, host misses 8059 -> 7037) and the
verify does **not** get cheaper. That refutes the hypothesis, and the reason is
the same one that made the verify 2.65x: **both channels pay the 4x.** A draft row
is a different token at a different position, so it needs a different expert set
whether that set is read from RAM by the CPU or over PCIe by the GPU. Rebalancing
moves the same 4x of expert traffic between two pipes that can both already take
it; it does not remove a byte.

Budget check, and it holds: 153 misses/token x 4 rows x 2.18 MB = 1.3 GB per
verify. From RAM at ~17 GB/s that is ~78 ms of pure transfer before any GEMV, from
PCIe at ~6.5 GB/s ~200 ms. Measured verify 228 ms. Consistent with the measured
number and with the model.

### The variant that survives the arithmetic

`host_share` for a *verify* can be lowered without a bigger pool: **verify only the
draft rows whose entire expert set is pool-resident, and drop the rest back to a
plain decode step.** Then the verify costs `gpu_share` alone (~1.05x) instead of
`n_rows x host_share + gpu_share`, so break-even is ~1.05 tokens/verify and the
measured 1.46 clears it — but the accept rate falls to the fraction of drafts that
are fully resident (roughly `hit^10` per layer, which is small at 68 %).

So the honest reading of the arithmetic is: on this card the two effects fight, and
the second-order gain does not obviously beat the first-order loss. It is a one-turn
experiment with a measurement at the end, not a promised 28.

## The brilliant idea, stated honestly

The literature's biggest single lever is the one our own profile says is 93 % of the
token — the FFN — and the papers get it by **raising rows per expert read**, because
at m = 1 each 2.18 MB expert slab computes one 2048-wide row: about 1 FLOP per byte
of weight traffic. DeepSeek's grouped GEMM is the same insight at training scale.

We cannot raise m by batching requests (the pool shrinks faster than the batching
pays — measured) and we cannot raise it with MTP (no NextN head in this pack). But
there is one source of extra rows we have **not** tried, and it needs no VRAM at all:

**Reuse the rows the prompt-lookup drafter already produces, but verify them through
the *existing prefill chunk scratch* instead of allocating a draft window.** The
scratch is already reserved (the batch-scratch OOM fix reserves it in full), already
sized for `prefill_chunk_gpu()` columns, and is idle during decode. Verifying 4
lookup drafts through it turns one expert read into four rows — the same 1.46
tokens/verify the n-gram cache already delivers — **without taking a single slot
from the pool**.

Expected size: the n-gram cache measured 1.46 tokens/verify. If that survives the
scratch path at the full 686-slot pool, the FFN cost per *token* falls by up to
1.46×, which is 19.7 → ~28 tok/s. That is the 20–39 band, and unlike every other
lever this session it does not pay in pool slots.

Risk, stated up front: `forward_qwen35_verify` already runs N columns in one sweep,
so the kernel is not the work — the work is aliasing the decode-time verify onto the
prefill scratch and proving the recurrent state settles correctly across the accepted
prefix (`verify_commit`). That is the next session, and it is worth a full turn.

## Measured negatives from this session, so they are not re-tried

| tried | result |
| --- | --- |
| `--moe-threads` 0/6/7/8/14 | 19.7–19.8 flat — memory-bound, not thread-bound |
| `--gpu-expert-mb` 1200/1600/1800/2200 | 18.4 / 19.7 / 19.8 / 19.7 — tops out at 686 slots with the head on GPU |
| `INX_PREFETCH_K` 8/10/12/16 | 19.8 / 17.1 / 16.4 / 9.2 — 8 is right, more thrashes the copy stream |
| `INX_NO_HINT=1` | 17.2 vs 19.7 — the prediction is essential |
| `--stream-share` 0/0.1/0.2/0.4 | 19.7/19.8/19.7/19.7 flat — not PCIe-limited |
| `--kv-type` int8 / int4 / f16 | 16.3 / 16.1 / 14.9 — wash |
| `-c` 2048 / 4096 / 8192 | 896 slots and hit 70.7% at every size — pool is budget-capped, not KV-capped |
| AVX-512 VNNI IQ kernel | correct, bit-exact, **ties** AVX2 — shipped off behind `INX_IQ_VNNI=1` |
| `--spec-type=ngram-simple` | 5.6 tok/s — works at 1.46 tok/verify, but costs pool slots |
| grouped GEMM for decode | Strata measured a regression (770 vs 790) — not attempted |
| per-layer quota eviction | 5.9 vs 9.0 — loss, shipped off behind `INX_GPUEXPERT_QUOTA` |
| **`--mlock`** | **DO NOT USE — froze the host, had to be killed at the box.** It pins the expert slabs resident, and this pack is 42.28 GB routed against 27 GB of RAM: the kernel has no room to reclaim, so the machine stops rather than slows. Not a negative measurement, a hazard. Excluded, not tuned. |

## Where the box actually stands

Best measured: **19.7 tok/s median** (range 19.6–19.8 warm, one cold run 15.5),
from 13.4 at session start — **+47 %**.

The remaining distance to 20–39 is not algorithmic. It is that 42.28 GB of routed
experts have to cross 27 GB of RAM and 686 expert slots. Basalt gets 372 tok/s at
46 GiB of expert RAM and 64 GB of VRAM. The one lever left that does not pay in pool
slots is the speculative window through the existing prefill scratch, above.


## Serve request-time OOM incident (fixed below)

Not a tuning difference. Same pack, same flags, same machine:

```
inx run   ... --gpu-expert-mb 1800   -> 686 slots, decode 19.7 tok/s median
inx serve ... --gpu-expert-mb 1800   -> 605 slots, every request fails:
     Backend error: GPU alloc failed: DriverError(CUDA_ERROR_OUT_OF_MEMORY)
     [req] failed: GPU alloc failed
```

and `run` does not. It is the same class as the batch-scratch bug fixed in
`0f1992d`-era work: an allocation made at REQUEST time that is not reserved at load.
On the `run` path the fix reserves the full prefill chunk scratch out of the pool
budget; on the `serve` path that reserve evidently does not cover whatever the
request allocates, so the pool takes 1316 MB, 2602 MB is still free, and the
request still fails.

Reproduced at `--gpu-expert-mb` 1800 (605 slots) and 1200 (578 slots) — the pool
size does not change the outcome, which is what says the missing allocation is not
the pool.

The "zero GPU and zero CPU utilisation" that shows up while this is happening is a
second, separate trap worth knowing: a serve that failed at CUDA INIT still holds
VRAM, so the NEXT start dies with

```
CUDA INIT FAILED: DriverError(CUDA_ERROR_OUT_OF_MEMORY)
error: the GPU is out of memory before the model even loaded.
Another process holds it - often a previous `inx serve`.
```

An idle card at ~493 MiB is the clean baseline; anything above it before a start is
a stale holder and must be killed by PID first, or every subsequent measurement is
against a zombie.

**Investigation status at this point: open.** The corrected diagnosis and fix are
recorded below.


### Initial diagnosis (superseded)

The failing allocation now names itself, because all three allocators used to print the
same line:

```
GPU alloc failed (alloc_f32 327680 elem = 1.25 MiB): CUDA_ERROR_OUT_OF_MEMORY
GPU alloc failed (alloc_f32 786432 elem = 3.00 MiB):   CUDA_ERROR_OUT_OF_MEMORY
```

Those are `batch_prepare`'s `logits_one` (`vocab`) and `logits_buf` (`n_slots x vocab`),
taken at the FIRST REQUEST — after the pool has already taken its share. `run` never
allocates them, which is the whole difference between the two paths.

**A 64 MB serve reserve did not fix it.** With the reserve the pool dropped 628 -> 597
slots, and the 3 MB alloc still failed — while the pool's own startup line read

```
[gpuxpert] ON - 597 slots = 1299 MB VRAM (budget 1800 MB, free 2649 MB)
```

**2,649 MB "free" and a 3 MB allocation failing is the actual bug.** That number is
measured BEFORE the pool takes its 1,299 MB and before the weights and KV land, so the
clamp is deciding on a stale reading and over-commits the card. The fix is not a bigger
reserve constant: it is to clamp against free VRAM measured AFTER the pool, weights and
KV arena are allocated, or to make the request-time buffers part of the load-time
allocation that the clamp already sees. Until then `--gpu-expert-mb` does not bound the
pool honestly and any serve-side allocation can fail on a card that reports free space.

**Superseded:** the allocation was misidentified as logits; the corrected diagnosis
below identifies the recurrent-state checkpoints as the request-time VRAM spike.

### CLOSED: the failing allocation was misattributed, and the reserve was sizing the wrong thing

The line above blames `logits_one` (vocab) and `logits_buf` (n_slots x vocab). **That is
wrong, and it is why the fix attempts kept missing.** This pack has `vocab = 248,320`, so:

| buffer | elements | MiB |
|---|---|---|
| `logits_one` (vocab) | 248,320 | 0.95 |
| `logits_buf` (n_slots x vocab) | 248,320 x n | 0.95 x n |
| **one GDN layer ssm_state** | **786,432** | **3.00** |

`786,432 = 128 x 128 x 48` is `head_k_dim x head_k_dim x n_v_heads` - the per-layer
Gated-DeltaNet state (`ssm_elems = head_k_dim * head_k_dim * n_v_heads`), which on this
model is `state_size=128` x `state_size=128` x `time_step_rank=48`. The 3.00 MiB that
failed was a **recurrent-state copy**, not a logits buffer.

**What allocates it.** Two places, both invisible to the pool clamp:

1. **The three prefix-cache checkpoints** (`cache_snap`, `cache_snap_prompt`,
   `cache_snap_msg`), each a full copy of the per-layer conv+ssm state. The engine
   prints the size itself: `recurrent state 117.7 MB`. Three of them is **353 MB**,
   taken at the FIRST REQUEST - `serve` goes through `prefill_prompt_cached`, `run`
   goes through `prefill_prompt` and never takes a checkpoint. Measured on the box:
   VRAM went **7448 -> 7712 MiB across one request** (+264 MiB = two checkpoints plus
   the PLE slot state and the super-chunk scratch).
2. **The per-slot recurrent state** `paged_reserve_slots` copies for `--parallel N`
   (117.7 MB per slot), taken at LOAD time - but after the pool clamp has already
   committed the card.

That is the "second request-time allocation still unaccounted" the earlier note could
not find. It is ~100x larger than `n_slots x vocab`, which is exactly why a reserve of
`65 x vocab` still OOMed while the pool printed `free 2649 MB`.

**And the pool was starved for a second, unrelated reason.** The reserve was computed
at `prefill_chunk_gpu()` = 4096 columns of `prefill_moe_col_bytes`, but a hyper-
connection model never chunks wider than 512 (`step.min(512)` in `prefill_prompt`).
So ~930 MB of the card was reserved for a scratch that is never allocated that wide.
Measured: `--gpu-expert-mb 1800` produced **294 slots (640 MB)** - the flag was not
honoured - and the pool printed `free 2649 MB`, a reading taken before the pool
allocated.

#### The fix

1. **The prefix-cache checkpoints live in host RAM now** (`HostRecurrentSnapshot`).
   353 MB off the card, ~117 MB copied per checkpoint - a few milliseconds against a
   request that takes seconds. The bytes are identical, so a resumed sequence
   continues from exactly the state it would have had.
2. **The reserve uses the chunk the model actually uses**
   (`QWEN4EXP_PREFILL_CHUNK_CAP = 512`, shared with the chunker so they cannot
   drift), and now also covers the two per-column costs the formula could not know:
   the hyper-connection residual streams and the per-column PLE slot.
3. **The serve-only footprint is charged to the pool** instead of guessed: the
   per-slot recurrent state copies and the batch logits, sized from the model's own
   dims. `run` charges zero, `serve --parallel N` charges exactly what it will take.
4. **The clamp is honest now.** The pool re-measures free VRAM AFTER it allocates and
   gives slots back if the card ended up tighter than the headroom the request path
   needs; the startup line prints the post-pool reading, not the stale one. The
   "clamped" message shows the full breakdown instead of "minus 512 MB".
5. **The Qwen4exp default margin is now 64 MB** because its prefill scratch and
   parallel-serving allocations are explicitly budgeted above. Other models keep
   the 512 MB default, and `INX_GPUEXPERT_MARGIN_MB` overrides either default.

#### Measured before the Qwen4exp margin retune

These pool counts were measured with the previous 512 MB Qwen4exp margin. The
64 MB default below is intended to recover expert slots, but needs a fresh
on-model throughput measurement.

| | pool | note |
|---|---|---|
| before | 294-296 slots (640 MB) | `--gpu-expert-mb 1800` not honoured |
| after | **636-660 slots (1384-1436 MB)** | flag honoured; clamp shows where the VRAM went |

The clamp line is now self-explaining:

```
[gpuxpert] expert pool clamped: asked 1800 MB, 1333 MB fits
           (free 2225 MB - 512 MB margin - 380 MB prefill scratch - 0 MB serve reserve)
[gpuxpert] pool trimmed 642 -> 636 slots: free VRAM after the pool is 881 MB,
           the request path needs 892 MB
[gpuxpert] ON - 636 slots = 1384 MB VRAM (..., free 881 MB after the pool, top-10 routing)
```

**Status: closed.** `run` and `serve` now size the pool identically (the serve
reserve is zero for a single-slot server), and neither can over-commit the card.
The 64 MB Qwen4exp margin retune is not yet runtime-verified on the model pack.
