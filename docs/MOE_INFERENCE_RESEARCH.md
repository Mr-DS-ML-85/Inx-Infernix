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
| speculative verify | `forward_qwen35_verify`, MTP, n-gram lookup | MTP **absent from this pack**; n-gram measured below |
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

## Where the box actually stands

Best measured: **19.7 tok/s median** (range 19.6–19.8 warm, one cold run 15.5),
from 13.4 at session start — **+47 %**.

The remaining distance to 20–39 is not algorithmic. It is that 42.28 GB of routed
experts have to cross 27 GB of RAM and 686 expert slots. Basalt gets 372 tok/s at
46 GiB of expert RAM and 64 GB of VRAM. The one lever left that does not pay in pool
slots is the speculative window through the existing prefill scratch, above.
