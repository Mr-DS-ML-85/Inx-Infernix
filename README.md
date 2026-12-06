<p align="center">
  <img src="docs/assets/banner.svg" alt="inx — a GGUF inference engine in Rust" width="100%">
</p>

<p align="center">
  <b>One binary. Every GGUF. GPU, CPU, ARM, phones and a LAN of them.</b><br>
  A drop-in for <code>llama.cpp</code> and <code>vLLM</code> — written in Rust, with its own CUDA kernels.
</p>

<p align="center">
  <a href="https://github.com/Mr-DS-ML-85/Inx-Infernix/releases"><img alt="version" src="https://img.shields.io/badge/version-0.2.6--beta.1-8a2f1d"></a>
  <a href="https://github.com/Mr-DS-ML-85/Inx-Infernix/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Mr-DS-ML-85/Inx-Infernix/ci.yml?branch=qwen3.8_flash_exp&label=tests"></a>
  <img alt="GGUF" src="https://img.shields.io/badge/GGUF-all%2025%20types%20%2B%20Unsloth%20UD-4b5563">
  <img alt="platforms" src="https://img.shields.io/badge/runs%20on-GPU%20%C2%B7%20CPU%20%C2%B7%20ARM%20%C2%B7%20Android-4b5563">
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-4b5563">
</p>

<p align="center">
  <a href="https://mr-ds-ml-85.github.io/Inx-Infernix/">Measurements</a> ·
  <a href="#where-a-token-goes">Token budget</a> ·
  <a href="#qwen38-flash-next-experimental">Qwen3.8-Flash-Next</a> ·
  <a href="#make-your-inference-faster">Go faster</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/flags.md">Flags</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

# inx

A GGUF inference engine written in Rust: one binary for an NVIDIA card, a
CPU-only server, a Raspberry Pi or an Android phone, with its own CUDA kernels
compiled at runtime — no C++, no Python, no cuBLAS. `cargo build` is the whole
toolchain.

```
cargo build --release --features cuda        # or: cargo build --release
./target/release/inx run -m model.gguf -p "The capital of France is" -n 64
```

**Status:** beta, and this branch is the Qwen3.8-Flash-Next work — a 125B MoE on
an 8 GB card. The batched tensor-core prompt path still refuses that model, and
the decode numbers are one box, not a promise. For the stable feature set use
`master`.

## What it is, and what it is not

It reads every GGML weight format directly — all 25 types, Unsloth Dynamic
packs with 15 types mixed inside one tensor, split files, separate MTP heads,
vision projectors — and runs the same file on a GPU, a CPU, or a GPU with the
layers that do not fit left on the host. It speaks the llama.cpp flags (`-ngl`,
`-c`, `-ub`, `-ctk`, `-ot`, `--grammar`) and serves an OpenAI-compatible API
with tools, streaming and structured output.

It is **not** a training stack, it does not need a Python environment, and it
does not beat llama.cpp everywhere: dense GPU prompts on the 0.5B model and
dense CPU batches of 4–8 are still losses, listed with numbers below.

## Measurements, and where they come from

Every number in this file is one machine unless it says otherwise: **RTX 4060
8 GB (PCIe 4.0 ×8), Ryzen 7 7700, 29 GB DDR5, Linux**. Baseline is llama.cpp
`llama-server` / `llama-bench` CUDA build 1574 (`6afa9a31`), same GGUF files,
same flags, greedy, 128 tokens per request.

| Workload | Model | inx | llama.cpp |
|---|---|---:|---:|
| Serving, 64 users | Qwen3.5-0.8B Q4_K_M | 2,453 tok/s | 1,108 |
| Single-stream decode | Qwen3.5-0.8B Q4_K_M | 326 tok/s | 276 |
| Prompt, ~800 tokens | Qwen3.5-0.8B Q4_K_M | 11,341 tok/s | 9,679 |
| 35B MoE decode on 8 GB | Ornith-1.5-35B Q4_K_M | 56–59 tok/s | 54.2 |
| Serving, 8 users (CPU only) | Qwen3.5-0.8B Q4_K_M | 257 tok/s | 201 |
| Dense CPU decode | Qwen2.5-0.5B Q2_K | 120 tok/s | **142** |

The last row is a loss, and it stays in the table. So does this one:

**Qwen3.8-Flash-Next on this box runs at 12.7 tok/s at full routing**, not the
19.7 this README quoted until 2026-12-06. That figure came from `--tail-skip`,
which had an inverted test: `N=1` discarded nine of ten experts, not one. The
bug is fixed and the honest split of a 78 ms token is 48 % host expert GEMV,
27 % per-layer synchronisation and 22 % GPU — measured, not estimated, in
[`ANALYSIS_ADA_VS_BASALT.md`](ANALYSIS_ADA_VS_BASALT.md). Identical flags span
6–13 tok/s between runs, because a 42 GB routed set does not fit in 29 GB of RAM.

## Where to go next

- [Make it faster](docs/FASTER_INFERENCE.md) — per-hardware flags, each with the
  measurement that justifies it.
- [Feature matrix](docs/FEATURE_GAP.md) — inx vs llama.cpp vs vLLM, including the
  rows where inx is behind.
- [Every flag](docs/flags.md) — 217 on this branch, 199 on `master`.
- [Qwen3.8-Flash-Next notes](ANALYSIS_QWEN38.md) · [engine survey](docs/ENGINE_SURVEY_ADA_PORT.md) ·
  [changelog](CHANGELOG.md) · [releases](../../releases)

<p align="center">
  <img src="docs/assets/chart-benchmarks.svg" alt="inx ÷ llama.cpp per workload: 2.21x, 2.18x, 1.17x, 1.34x, 1.05x, and 0.85x on dense CPU decode" width="100%">
</p>

## How it gets those numbers

Four things, each of which the other engines in the survey skip:

- **Batched decode for every model type**, including Gated-DeltaNet hybrids
  (Qwen3.5) and hyper-connection models (Qwen3.8 Flash-Next), which llama.cpp
  serves one sequence at a time: one pass over the weights for up to 64
  requests, on int8 tensor cores, with a per-slot GDN/PLE recurrent state so
  concurrent sequences never bleed. Verified on `qwen4exp` at `--parallel 2/4`.
  On a bandwidth-bound box this trades per-stream tokens for aggregate wall
  time — throughput where the GPU is compute-bound, not latency.
- **Hand-written kernels** that read every GGUF format directly: dp4a and
  int8-MMA GEMMs, FlashAttention-2-shaped prompt attention, a WY-form DeltaNet
  chunk scan.
- **MoE on a small card**: a VRAM hot-expert cache with next-layer prefetch,
  misses computed on the CPU from RAM at the same time (`--defer-misses`), MTP
  drafting split between GPU and CPU, prompts streamed through the pool in 4–8k
  chunks.
- **Less repeated work**: radix prefix caches in VRAM and host RAM, recurrent
  state checkpoints for hybrid models, and speculative decoding (MTP plus five
  n-gram drafters).

Per-format numbers, the KV-cache study and the full tables:
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Where a token goes

<p align="center">
  <img src="docs/assets/chart-token-budget.svg" alt="One 78 ms token: 48 percent host expert GEMV, 27 percent per-layer sync and D2H, 22 percent GPU" width="100%">
</p>

The card is never the long pole. The host reads ~285 MB of expert weights per
token at RAM speed and the GPU waits for it; the remaining gap is 48 stream
drains per token, one per routed layer. That is what the mapped doorbell
(`INX_DOORBELL=1`) and the grouped IQ expert chain (`INX_IQ_GROUPED=1`) attack.

## How the decode rate got here

<p align="center">
  <img src="docs/assets/chart-decode-history.svg" alt="Decode rate per fix: 6.1, 7.3, 8.4, 9.6, then 12.7 tok/s at full routing; the 19.7 figure crossed out" width="100%">
</p>

The 19.7 figure this README carried until 2026-12-06 is drawn crossed out on
purpose. `--tail-skip N` tested `kx >= tail`, so `N=1` discarded the last **nine**
of ten experts; the "inverted tuning curve" it produced was just a record of how
much routing each setting threw away. Fixed to `kx >= n_used - tail`. At full
routing the rate is 12.7 tok/s, and identical flags span 6–13 tok/s between runs
because a 42 GB routed set does not fit in 29 GB of RAM.

## Qwen3.8-Flash-Next (experimental)

**Architecture:** GGUF `arch = qwen4exp`. 48 trunk layers (36 Gated DeltaNet + 12 Qwen Sparse
Attention), 512 routed experts, top-10 + 1 shared, expert intermediate **640**, output embedding
from a 51B-parameter n-gram table (`ple_layer_ids = [2]`) kept in host memory, vocab 248,320,
native 262,144-token context. This is the architecture that Qwen3.8-Flash-Next publishes ahead of
the production Qwen4 line.

**Measured on this machine** (RTX 4060 8 GB, Ryzen 7 7700, 29 GB DDR5, `UD-IQ2_XS`, 57-token
prompt, greedy, 40 tokens out):

| config | decode tok/s | TTFT |
|---|---|---|
| v0.2.4 defaults (`--pin-experts-mb 20000`, prefetch off, pinned workers) | 6.5–7.6 | ~12.9 s |
| branch defaults before this session's fixes | 6.0–6.1 | 7.3–9.7 s |
| + `Q2_0` experts routed to their row kernel | 7.3 | 7.3 s |
| + `ffn_down` requantized to Q2_0 (`requant` overlay) | 8.4 | 7.5 s |
| + `MADV_POPULATE_READ` on prefetched slabs | 8.6–9.6 | 6.0–6.3 s |

The last three rows are this session's work and they compound: the pack ships 28 `Q2_0` tensors
that were silently falling through to the generic `decode32` loop (~1.5 GB/s) — routing them to
`q2_0_row_dot_avx512` took the unmodified model from 6.1 to 7.3 tok/s, and the 24 `IQ4_NL`
`ffn_down_exps` slabs (11.3 → 5.7 GB) added the rest. The routed set is now 36.6 GB against 29 GB
of RAM, so most expert bytes are page-cache hits and the cost is the fault path itself
(`cpu_experts` 116 → 82 ms with bulk population).

**Reference point (XeStrata's own numbers, `docs/DETAILS.md` in their tree):** decode depends on how much
of the expert set a machine can hold, not on the kernel. On a 32 GB Arc Pro B70 + i7-14700 + 96 GB RAM
they measure **24.3 tok/s** for this model with a 66 GiB expert RAM budget and **10.0–11.1 tok/s** with
no RAM budget (`--mmap-experts`, experts read through the OS file cache). The 20–30 tok/s figures
circulating for Qwen3.8-Flash-Next belong to that first machine; an 8 GB / 29 GB box saturates at
roughly what that same engine reports for the no-budget case, which is where inx is now.

### Throughput now: 12.7 tok/s at full routing (11-13 across runs)

> **Correction (2026-12-06).** The 19.7 tok/s figure below was measured with
> `--tail-skip 1`, and `--tail-skip` had an inverted test (`kx >= tail` instead
> of `kx >= n_used - tail`): N=1 discarded **nine of ten** experts, not one. So
> 19.7 was bought by throwing away 90 % of the routed FFN, and the "inverted
> curve" below is monotone in how much routing it skipped — "1 is the fastest
> and the most accurate" was backwards. With the test fixed, `--tail-skip 1`
> drops one expert and the honest number at full routing is **12.7 tok/s**
> (medians of 2 runs x 4 configs; single runs span 6-17 tok/s because a 42 GB
> routed set on 29 GB of RAM makes page-cache residency dominate). See
> [ANALYSIS_ADA_VS_BASALT.md](ANALYSIS_ADA_VS_BASALT.md) for the nsys breakdown:
> 48 stream drains and 836 pageable expert-slab H2D copies per token, host GEMV
> 48 % of the token, GPU 22 %.

Five runs, 96 tokens, warm page cache:

```
18.6  19.7  19.8  19.7  19.7     median 19.7   range 19.6-19.8
```

The **exact flags that reach it** — this is the recipe, every value measured, not a default:

```sh
INX_PF_BUDGET=64 inx run -m Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-00001-of-00003.gguf \
    --gpu-expert --defer-misses --pin-experts-mb 0 \
    --head-cpu false --tail-skip 1 \
    -c 8192 --kv-type int4 --gpu-expert-mb 1800 \
    --temp 0 --template raw -p "..." -n 96
```

What each value is worth, in the order it moved the number:

| flag | value | gain | why |
| --- | --- | --- | --- |
| `INX_PIN` (env, now default on) | `1` | 7.7 → **13.1** | 16 unpinned workers shared 8 physical cores through SMT siblings, and the GPU-launching thread sat in the same scrum. Pinned 7 workers / 7 physical cores, core 0 to the launcher. +70 %. |
| `--tail-skip` | `0` (full routing) | 12.7 tok/s | Skipping the last N ranks drops their contribution. `--tail-skip 1` used to zero ranks 1..9 (a bug, now fixed); at full routing the host GEMV is 48 % of the token and skipping is the only thing that reached ~17, at the cost of the model's maths. |
| `--head-cpu` | `false` | 17.6 → **19.6** | It **flips sign** once the pool saturates. It was correct when the card had pool slack (+245 MB ≈ +206 experts, GPU 25 %→55 %), but 2400 MB buys no more slots than 2000 MB on an 8 GB card, so the 245 MB has nowhere to go while the ~508 M-parameter head GEMM on the host costs every token. |
| `--gpu-expert-mb` | `1800` | → **19.8** | Tops out at 686 slots with the head on GPU (`1200` brings 18.4). |

**Do not add** — each measured, each a loss or a wash:

| flag | result |
| --- | --- |
| **`--mlock`** | **HAZARD — froze the host, killed at the box.** The pack is 42.28 GB routed against 29 GB RAM, so pinning the slabs leaves the kernel no room to reclaim and the machine stops instead of slowing. Never on an over-RAM pack. |
| `--moe-threads` 0/6/7/8/14 | 19.7–19.8 flat — memory-bound, not thread-bound |
| `INX_PREFETCH_K` 10/12/16 | 17.1 / 16.4 / 9.2 — 8 is right, more thrashes the copy stream |
| `INX_NO_HINT=1` | 17.2 vs 19.7, hit 67.8 % → 13.6 % — the next-layer prediction is essential |
| `--stream-share` 0/0.1/0.2/0.4 | 19.7–19.8 flat — not PCIe-limited |
| `--spec-type ngram-*` | 5.6 tok/s at 1.46 tokens/verify — see below |
| `--kv-type` int8/int4/f16, `-c` 2048…8192 | wash |

`run` invocation (minimum that works):

```
inx run -m Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-00001-of-00003.gguf \
    --gpu-expert --defer-misses --pin-experts-mb 0 --kv-type int4 \
    --temp 0 -p "The capital of France is" -n 40
```

### NextN/MTP status on this pack

The base IQ2_XS pack has no inline NextN tensors, but a matching Qwen4exp head is available as
`MTP/draft-Q4_K_M.gguf`. Attach it explicitly:

```sh
inx run -m Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-00001-of-00003.gguf \
  --mtp-model /path/to/MTP/draft-Q4_K_M.gguf --spec-type draft-mtp --mtp-depth 1 \
  --temp 0 -p "The capital of France is" -n 16
```

The HC-aware host NextN path is correctness-tested: on the RTX 4060 it matched the target's first
greedy prediction and accepted 5 of 6 drafts in the short test. It is **not a speed win yet**:
that Qwen4exp MTP block has 512 routed experts and currently runs on the host, measuring about
1.2 tok/s end to end on that test. The HC NextN GPU kernel path is still needed before recommending
this sidecar for throughput.

The Qwen3.5-0.8B MTP GGUF also passes its own NextN self-test and shares the 248,320-token
vocabulary, but its hidden width is 1,024 versus Qwen3.8's 2,560. Its NextN head cannot be attached
to Qwen3.8; using the full 0.8B model as a separate draft model requires a separate draft/verify
backend, which `draft-simple` does not currently provide.

A speculative verify is not one step. On a host-offloaded MoE it costs

```
verify_cost = n_rows x host_share + gpu_share
```

because each draft row is a different token at a different position, so it routes to a **different
expert set**. On the GPU that is nearly free — the slab is read once and amortised, the whole
grouped-GEMM argument. **On the host it is not: the CPU GEMV runs a full expert chain per row.**
Measured, same pool, same prompt:

```
no spec  11.6 tok/s = 86 ms/token
spec      6.4 tok/s = 1.46 tokens/verify -> verify 228 ms = 2.65x a plain step
```

and `1.46 / 2.65 = 0.55`, `6.4 / 11.6 = 0.55` — the formula predicts the measurement to the digit.
Rebalancing misses onto the idle GPU does not help: `--stream-share 0.6` does engage
(`gpu_streamed 0 → 173`, host misses `8059 → 7037`) and the verify stays 5.6, because **both
channels pay the 4×**. Budget confirms it: 153 misses × 4 rows × 2.18 MB = 1.3 GB per verify,
~78 ms from RAM at 17 GB/s, ~200 ms over PCIe at 6.5 GB/s, measured 228 ms.

The same code on **Ornith** (`host_share 0.02`, experts resident) is a **1.38× win** at the identical
1.46 tokens/verify. The mechanism is not broken; the experts are not where it needs them.

`--pin-experts-mb` is the classic way to lose 40 % of this model's speed on this box: 20 GB
locked leaves ~8 GB of page cache for the 36.6 GB routed set (measured 6.5 → 9.5 tok/s).
`-c 32768` instead of 262k returns 1.7 GB of KV VRAM to the expert pool. Why the numbers are
what they are, which upstream levers we already have, and what would move the needle:
[docs/SPEEDUP_RESEARCH.md](docs/SPEEDUP_RESEARCH.md).

**262,144-token context:** `-c 262144 --kv-type int4 --n-hot-expert 900` (KV 1.91 GB int4). The
default expert-pool reservation used to force a 32768 clamp; a 900 MB pool frees the 1.91 GB.

**What was done to get here, and why the flags are non-obvious:**
- `--pin-experts-mb` locked the first N expert slabs by layer order; the locked cold pages evicted
  the hot ones from the page cache. With a 42 GB expert set over 29 GB of RAM that cost the whole
  gap between 6.5 and 9.5 tok/s — keep it **0** unless the set fits RAM.
- Router look-ahead prefetch is **on by default** here (`INX_PF=0` off): 9.5 → 10.6 tok/s,
  TTFT 8.95 → 4.81 s. It is off on `master` because the layer-order lock above gave it nowhere to land.
- Worker core pinning is **off by default** (`INX_PIN=1` to enable): the pinned workers starve the
  thread that feeds CUDA (10.6 vs 11.8 tok/s).
- Host experts still read ~730 MB/token from RAM at ~8 GB/s, and the GPU idles at ~28 % because
  the routed experts are host-computed. The next steps are splitting the routed set between CPU and
  GPU per layer (PCIe 4.0 ×8 costs ~49 ms H2D for the whole 730 MB, against 82 ms of host time) and
  a tensor-core prefill for this model (the `qwen4exp` hyper-connection path is still per-token).
- Requantize with `requant -m shard2.gguf -o down-q2_0.gguf --only ffn_down_exps --to q2_0` and run
  with `INX_OVERLAY=down-q2_0.gguf`; the source GGUF is never modified and the overlay is deletable.

Also ported to pure Rust from the Strata / PolyStrata / XeStrata pull (`prefill_q36.rs`): their
128-vs-64-row expert-tile pick, the expert grouping tables, and a scale-during-SwiGLU, all tested
against their published picks.

## Make your inference faster

| Your situation | Use | Effect (measured) |
|---|---|---|
| Many users / an agent server | `serve --parallel 32` | up to 2.2× llama-server |
| Dense model bigger than VRAM | `--pof auto` + `--spec-type draft-mtp,ngram-simple` | Qwen3.8-27B on 8 GB: 3.9 → 12.2 tok/s (code edits) |
| MoE bigger than VRAM | `--gpu-expert --defer-misses --mtp-shared --prefill-chunk 4096` | Ornith-35B 56–59 tok/s on 8 GB |
| Output repeats the input (code, JSON) | `--spec-type ngram-simple` (or `ngram-map-k`) | several tokens per weight pass, lossless |
| Long context, little memory | `--kv-type int4` / `--kv-cache opusedge --opusedge-ghost 2` | 4× smaller KV; 90 % evicted at +8 % PPL |
| CPU only | `-ngl 0 --parallel 8`, a native-kernel quant | 1.28× llama-server at 8 users |
| Agents re-sending history | keep the prefix cache on (default) | first token 0.5–3.5 s instead of ~38 s |
| Same system prompt / chat history, MoE on `qwen4exp` | `serve --paged-kv --radix-cache` | 298-token prompt re-sent: TTFT **27.4 s → 4.3 s** (33× at 8 output tokens), output byte-identical |

`--pof` / `-ngl N` runs the layers that do not fit on the host with the quantized CPU kernels.
On the Qwen3.5 / 3.6 / 3.8 hybrid family it accepts both DeltaNet weight layouts: the split
`attn_qkv` + `attn_gate` and `ssm_beta` + `ssm_alpha` tensors, and the merged `attn_qkv_gate` /
`ssm_beta_alpha` that bartowski / Unsloth UD quants ship. Rows are self-contained byte runs in
every GGUF block format, so the merged form is sliced as stored — byte-identical to the split
weights — and the GPU side does the same (also under full offload). `--linear-layout split|merged`
forces one form; `auto` (the default) prefers split when both are present.

Step-by-step guide per hardware: [docs/FASTER_INFERENCE.md](docs/FASTER_INFERENCE.md).

### Two mechanisms measured on the host-MoE path (both opt-in)

**`INX_DOORBELL=1` — the mapped handshake instead of a stream drain.** A routed
layer needs the activation, the router's ids and the routing weights on the
host. The default path gets them with `cuStreamSynchronize` plus three
`cuMemcpyDtoHAsync` calls, 48 times per token; nsys bills the syncs at 33 % of
the wall clock. With the doorbell a single kernel copies them into page-locked
host memory the device address space already contains and rings one `u32`, and
the host spins on that word with a plain load — Basalt's
`dm_mix_publish_kernel` protocol. `moe_add_mapped_spin` is the reverse
direction, for the pipelined loop.

| path | default | `INX_DOORBELL=1` | output |
|---|---:|---:|---|
| all experts resident (`--defer-misses false`) | 13.6 tok/s | **14.8 (+9 %)** | bit-identical |
| host pool active (`--defer-misses true`) | 12.8–13.0 tok/s | 10.5 — a loss | — |

It pays only where the host has nothing to hide the round trip behind: with
~35 ms of host GEMV per token the publish kernel and the spin are added cost.
Gate it on residency, not on the user knowing the flag.

**`INX_IQ_GROUPED=1` — one launch per projection for IQ packs.** The fused
expert chain required `Q4_K`/`Q6_K`, so an IQ2_XS pack ran five launches PER
EXPERT (5,331 launches/token). `gemv_dq8_gid_f32_<fmt>` puts the routing rank in
`grid.y` of the same `gemv_dq8_body`, giving grouped gate → up → SwiGLU →
quantize → down → one weighted sum, in zero extra VRAM (it reuses the existing
`moe_mx` / `moe_eout_buf` scratch) and composing with `--defer-misses`, which
the Q4_K path cannot do. Measured: 353,696 → 334,650 launches over 64 tokens
(−5.4 %), output byte-identical. Launches were never the bottleneck — 5,331 of
them is ~11 ms of a 75 ms token — so read this as headroom, not as a win.

The launch-count and residency findings, the megakernel/persistent-kernel
literature and why PDL does not apply to `sm_89`:
[docs/ENGINE_SURVEY_ADA_PORT.md](docs/ENGINE_SURVEY_ADA_PORT.md).

## Environment variables

The **complete flag list for both branches** (199 on `master`, 217 here, with the
18 branch-only ones marked) is [`docs/flags.md`](docs/flags.md).

**Every** tunable has a CLI flag now, and anything without a dedicated one can be set with
`--set NAME=VALUE` (repeatable), so no shell assignment is ever needed:

```bash
inx run -m model.gguf --prof --tail-skip 7 --set INX_RAM_ADMIT=255   # == INX_PROF=1 INX_TAIL_SKIP=7 ...
```

`--set` accepts only `INX_*` / `INFERNIX_*` names (a typo fails loudly instead of doing nothing),
normalises `true/false` to `1/0`, and is applied **before** the mapped flags so an explicit `--set`
wins. Defaults below are what this branch ships — the notes say which ones were measured and where
they helped, because several are counter-intuitive.

### Scheduling, prefetch and page faults (host MoE path)

| var | flag | default | effect |
|---|---|---|---|
| `INX_PF` | `--prefetch` | `1` | Router look-ahead prefetch: warm the slabs the *next* layer's router predicted while layer L computes. Measured Flash-Next: 9.5 → 10.6 tok/s, TTFT 8.95 → 4.81 s. `INX_PF=0` disables. |
| `INX_POPULATE` | `--populate` | `1` | Use `MADV_POPULATE_READ` on each prefetched slab: one syscall faults the range in inside the kernel instead of ~320 trap-per-page faults. Measured Flash-Next `cpu_experts` 116 → 82 ms when the routed set is page-cache resident. `0` uses `MADV_WILLNEED` only. |
| `INX_PF_TOUCH` | — | off | Also touch one byte per page after advising. Measured *worse*: it blocks the decode thread for the whole slab. |
| `INX_PIN` | — | `0` | Pin MoE workers to physical cores. Measured worse on Flash-Next (starves the thread feeding CUDA: 11.8 → 10.6 tok/s); a win for pure-CPU hosting. |
| `INX_MOE_THREADS` | `--moe-threads` | `0` | Rayon threads for the host MoE GEMV; `0` = all cores. |
| `INX_SPINPOOL` | `--spinpool` | unset | MoE worker spin pool size instead of Rayon's default. Measured harmful on this box. |
| `INX_CPU_ISA` | `--cpu-isa` | `auto` | Host kernel tier: `scalar`, `avx2`, `avx512`, `avx512-vnni`; ARM: `neon`, `dotprod`. A tier the CPU lacks falls back to the best one below it. |
| `INX_IQ512` | `--iq512` | `1` | 512-bit IQ2_XXS/IQ4_NL row kernels (17 GB/s vs 11.5 AVX2). `0` forces the AVX2 ones. |
| `INX_Q20` | `--q20-kernel` | `1` | 512-bit Q2_0 row kernel (`vpermb` + `vpmultishiftqb`, 3 instructions per block). `0` falls back. |
| `INX_TILED_GEMM` | — | `1` | Tiled host expert GEMV. |
| `INX_REPACK` | `--repack` | off | Rewrite Q4_K expert slabs into the x8 CPU layout at load (host path only). |
| `INX_RAYON_DIAG` | `--rayon-diag` | off | Which Rayon threads actually ran the GEMV. |

### Where the expert weights live

| var | flag | default | effect |
|---|---|---|---|
| `INX_DEFER_MISSES` | `--defer-misses` | off | Expert Deferral: compute cache-missing experts on the host from RAM instead of promoting 2 MB over PCIe (~10× slower than DDR5). The default for a MoE bigger than VRAM. |
| `INX_PIN_EXPERTS_MB` | `--pin-experts-mb` | `0` | Page-lock routed-expert slabs so H2D promotion is DMA. Keep **0** when the routed set does not fit: the lock is taken by layer order and locked cold slabs evict the hot ones (Flash-Next, 42 GB of experts on 29 GB RAM: 6.5 tok/s at 20000 vs 9.5 at 0). |
| `INX_GPUEXPERT` | `--gpu-expert` | off | Stage the top-k routed experts in VRAM instead of host RAM. Only wins when the model does not fit VRAM (1.8× on an 8 GB card with a 35B MoE). |
| `INX_GPUEXPERT_MB` | `--gpu-expert-mb` | auto | VRAM budget for that cache. |
| `INX_DOORBELL` | — | off | Mapped handshake for a routed layer: one kernel copies activation/ids/weights into page-locked mapped host memory and rings a `u32` the host spins on, instead of `cuStreamSynchronize` + 3 D2H. **+9 % all-resident, −18 % with the host pool active** — gate on residency. |
| `INX_IQ_GROUPED` | — | off | Grouped IQ expert chain: routing rank in `grid.y` (`gemv_dq8_gid_f32_*`), 4 launches per layer instead of ~30 for non-Q4_K packs. −5.4 % launches/token, output byte-identical. |
| `INX_GPUEXPERT_ADMISSION` | — | auto | Admission policy for the VRAM expert cache (`lfu` = least-frequently-used victim). TinyLFU admission is what keeps the pool useful; on an IQ pack it used to be discarded entirely — see the CHANGELOG. |
| `INX_STREAM_SHARE` | `--stream-share` | `0` | Decode CPU/GPU miss split: fraction of each layer's VRAM misses streamed to scratch slots and computed on the GPU while the host computes the rest. `0` keeps every miss on the host (measured better on a 2-bit pack: the H2D source is pageable, so the copy stages through a pinned buffer *and* pays the same page faults). |
| `INX_STREAM_SLOTS` | — | `n_used + 2` | SCRATCH slots reserved beside the expert pool for that split (13 MB). |
| `INX_TAIL_SKIP` | `--tail-skip` | `0` (off) | XeStrata's `STRATA_ROUTE_TAIL_SKIP`: a **missed** expert routed at this rank or lower contributes zero — not read, not computed (weights are not renormalised, so the answer changes slightly). `7` measured **+5–7 %** decode here (median 82.8/75.7 → 75.9/70.6 ms), matching upstream's +7.5 % on an RTX 4070; upstream also reports KL 0.0053 and HumanEval 77 → 79 of 82. Opt-in because it is lossy. |
| `INX_ZERO_COPY_EXPERTS` | `--zero-copy-experts` | off | Read cache-missing experts straight out of page-locked host RAM inside the GPU kernels. Wins only on PCIe 5 ×16; measured 18 vs 45 tok/s on PCIe 4.0 ×8. |
| `INX_ODIRECT_MB` | `--odirect-mb` | `0` | O_DIRECT expert-slab cache for the deferred host path. Scattered O_DIRECT reads run 3–5× faster than buffered on NVMe (1.1 → 3.4–5.0 GB/s), but it bypasses the page cache, so budget roughly what you want resident. |
| `INX_MLOCK` | `--mmap-mode mlock` | off | `mlock` the whole mapping. |
| `INX_CACHE_RAM_MB` | `--cache-ram-mb` | auto | Host KV/weight cache budget for the CPU backend. |
| `INX_OVERLAY` | `--overlay` | unset | Attach a requantization overlay GGUF written by the `requant` tool; tensors are matched by name and the source file is never modified. `INX_OVERLAY=experts-q2_0.gguf inx run -m model.gguf …` |
| `INX_MOE_HOT` | `--moe-hot-profile` | built-in | Betelgeuse's hot-expert profile (`profile-qwen4exp.bin`, top-72 experts/layer from an offline trace) as an **admission prior**: a profiled expert is promoted on its first miss instead of waiting to outvote the victim. Loading it (1296 pre-loads) measured hit 61.8 % vs 64.8 % unseeded, so the slots are NOT pre-filled by default; `INX_MOE_HOT_SEED=1` restores that (helps only a cold start). `off` / a path to load their binary or a text file. |
| `INX_MOE_HOT_ROUNDS` | `--moe-hot-rounds` | slots/layers | Cap of profiled experts per layer the prior covers; 0 disables it. |
| `INX_PLE_SSD` | `--ple-ssd` | on | The qwen4exp n-gram table (28.8 GB, 320M rows x 160) is read with `O_DIRECT` + an in-RAM row LRU instead of page-faulting its mmap; measured 77.8 % row-gather hit on 32 tokens with 0.3 MB read from the SSD. Applies ONLY to that table (`per_layer_token_embd.weight`). |
| `INX_PLE_CACHE_MB` | `--ple-cache-mb` | 256 | RAM for the n-gram row cache above (2.9M rows of 90 B at 256 MB); 0 = no cache. |
| `INX_OVERRIDE_TENSOR` | `--override-tensor` | unset | llama.cpp `-ot`: `<regex>=<buffer>[,...]`, e.g. `\.ffn_.*_exps\.=CPU` or `=CUDA0`. |
| `INX_EXPERT_Q4K` | `--expert-q4k` | off | **Lossy**: requantize Q6_K routed experts to Q4_K at load. |
| `INX_EXPERT_MAQ` | `--expert-maq` | unset | Serve routed experts from a `.maq` archive instead of the GGUF. |
| `INX_MAQ_CACHE_MB` | `--maq-cache-mb` | auto | RAM cache for decompressed `.maq` superblocks. |
| `INX_EXPERT_RAM_MB` | — | unset (off) | LFU RAM cache of hot expert slabs, i.e. XeStrata's `--resident-budget-gib`. **Measured loss on 29 GB RAM: 77.3 ms/token off, 112.8 at 4 GB, 104 at 8–14 GB.** The anonymous cache steals page cache from a 36.6 GB working set, and `MADV_POPULATE_READ` already removed the faults residency would save, so it pays only where RAM exceeds the routed set (XeStrata's 96 GB box: 10 to 17 tok/s). `INX_RAM_ADMIT` = misses before a slab is copied in (default 2, 255 = never). |
| `INX_MAQ_PARTS` | — | auto | `:`-separated `.maq` parts that live on different filesystems; otherwise parts are discovered as `model-000NN-of-0000N.maq` siblings. |

### Attention, prefill and GEMM

| var | flag | default | effect |
|---|---|---|---|
| `INX_ATTN_QB` | — | `16` | Query rows per attention block. |
| `INX_GQA_SPLITS` | — | auto | How the decode GQA kernel splits heads across blocks. |
| `INX_ATTN_SPLIT_MUL` | — | auto | Multiplier for the split-K attention reduction. |
| `INX_FA_ACC16` | — | off | f16 attention accumulation (faster, small accuracy cost). |
| `INX_PREFILL_GEMM_N` | `--prefill-gemm-n` | auto | Prefill GEMM column tile. |
| `INX_PREFILL_D4` | — | `1` | 4-row-deep prefill path for 128-wide tensors. |
| `INX_UBATCH` | `--ubatch` | auto | Micro-batch size for prefill. |
| `INX_BATCH_GEMV_MAX` | — | auto | Row count above which a batched GEMV becomes a GEMM. |
| `INX_BATCH_LEGACY` | — | off | Old batched MoE forward (A/B only). |
| `INX_SPLITK_MUL` / `INX_NO_GEMM_SPLITK` | — | auto / off | Tune or disable split-K GEMM. |
| `INX_GEMM_ROW_TILE` / `INX_NO_SMALL_TILE` | — | auto / off | Row tile size for the tiled GEMM. |
| `INX_NO_GATEUP_FUSE` / `INX_NO_SWIGLU_Q8` / `INX_NO_SHEXP_OVERLAP` / `INX_NO_GQA_DECODE` / `INX_NO_BATCH_GRAPH` / `INX_NO_IQ4_FAST` | — | off | Kill switches for each fused fast path; all are A/B hooks, not knobs. |

### KV cache, context and ropes

| var | flag | default | effect |
|---|---|---|---|
| `INX_KV_CACHE` | `--kv-cache` | `full` | `full` or `opusedge` (telemetry-scored KV eviction: native SSM/DeltaNet Δ, RMS-drift, router importance). Lossy — check with `inx perplexity`. |
| `INX_OE_BUDGET` | `--opusedge-budget` | ctx/8 | KV tokens kept resident. |
| `INX_OE_POLICY` | `--opusedge-policy` | `auto` | `selkv`, `denseevic`, `gakv`, `moe`, `smsa`, `heavy`, `random`, `recency`. |
| `INX_OE_CAL` | `--opusedge-cal` | `auto` | Contextual Accuracy Locking tier: `code`, `reasoning`, `chat`, `summarize`, `off`, `S_k`. |
| `INX_OE_SINK` / `INX_OE_RECENT` | `--opusedge-sink/-recent` | `4` / `64` | Protected attention sinks and rolling window. |
| `INX_OE_LAYERS` | `--opusedge-layers` | `flat` | `pyramid`, `inverse`, `split`. |
| `INX_OE_GHOST` | `--opusedge-ghost` | off | Demote evicted tokens to int4 instead of deleting them. |
| `INX_OE_DECAY` | `--opusedge-decay` | `1.0` | Heavy policy: per-token attention-mass decay. |
| `INX_OE_PRIMITIVES` / `INX_OE_DELTA_AR_K` / `INX_OE_ORACLE` / `INX_OE_SNAPSHOT` | `--opusedge-*` | off | `delta-ar`, `eb-ar`; MTP lookahead oracle weight; JSONL eviction audit log. |
| `INX_CACHE_TYPE_K` / `INX_CACHE_TYPE_V` | `--kv-type` | `f16` | `f16`, `int8`, `int4`. Flash-Next at 262,144 tokens: 1.91 GB int4. |
| `INX_CONTEXT_SHIFT` / `INX_N_KEEP` | `--context-shift`, `--keep` | off | Rolling context: drop the oldest tokens and keep the first N. |
| `INX_ROPE_FREQ_BASE`, `INX_ROPE_FREQ_SCALE`, `INX_ROPE_SCALE`, `INX_ROPE_SCALING` | `--rope-*` | model | RoPE overrides. |
| `INX_YARN_ORIG_CTX`, `INX_YARN_EXT_FACTOR`, `INX_YARN_ATTN_FACTOR`, `INX_YARN_BETA_FAST`, `INX_YARN_BETA_SLOW` | `--yarn-*` | model | YaRN overrides for contexts beyond the trained window. |

### Prefix cache, MTP and speculative decoding

| var | flag | default | effect |
|---|---|---|---|
| `INX_NO_PREFIX_CACHE` | `--no-prefix-cache` | off | Prefill every prompt from scratch. |
| `INX_RADIX_CACHE` | `--radix-cache` | off | SGLang-style radix prefix cache in a paged pool, with recurrent-state checkpoints for hybrid models. |
| `INX_RADIX_CKPTS` / `INX_CTX_CKPTS` / `INX_CKPT_MIN_STEP` | `--radix-ckpts`, `--ctx-ckpts` | auto / auto / auto | Checkpoint counts and minimum spacing. |
| `INX_MTP_MODEL` | `--mtp-model` | auto | Separate GGUF holding the MTP/NextN layer; auto-found in `MTP/` beside the model. |
| `INX_MTP_SHARED` | `--mtp-shared` | off | GPU drafts and verifies the anchor column; the CPU computes draft-column expert misses concurrently. |
| `INX_MTP_EXPERT_MB` | `--mtp-expert-mb` | auto | VRAM budget for the drafter's own expert pool. |
| `INX_MTP_DRAFT_VOCAB` | `--mtp-draft-vocab` | auto | Draft vocab size. |
| `INX_SPEC_NGRAM_K` | `--spec-ngram-k` | auto | Context window the n-gram drafter matches against. |
| `INX_SPEC_PROF` | — | off | Per-token speculative acceptance profile. |

### Distributed

| var | flag | default | effect |
|---|---|---|---|
| `INX_PEERS` | `--peers` | unset | Layer/pipeline peers (`inx worker` addresses). |
| `INX_EXPERT_PEERS` | `--expert-peers` | unset | Expert-parallel peers, each holding a share of every MoE layer; implies `--defer-misses`. |
| `INX_DIST_TOKEN` | `--dist-token` | unset | Shared secret for distributed nodes. Prefer the env var to keep it out of `ps`. |
| `INX_DISCOVER`, `INX_DIST_TIMEOUT_S`, `INX_DIST_SPLIT`, `INX_DIST_MEM_GB`, `INX_DIST_TOKEN` | `--discover` etc. | — | Peer discovery and memory-weighted split control. |

### Diagnostics

`INX_PROF` (per-token profile: `sync+d2h`, `cpu_experts`, `h2d+add`, `gpu_attn+shexp`), `INX_STAGE`
(layer-stage timings), `INX_DBG`, `INX_DUMP` (tensor dumps), `INX_GGML_REF` (compare against a ggml
reference), `INX_BENCH` (bench tracing), `INX_POOL_DBG`, `INX_HC_PARALLEL` (`0` refuses batched multi-sequence decode on
`qwen4exp`; default-on, verified correct at 2/4 slots), `INX_HC_PREFILL` (`0` opts out of
the chunked prefill path), `INX_GPUEXPERT_DEBUG_LIVE` (per-token expert
cache hit/miss), `INX_MQD_MAXN`, `INX_NO_MQD`, `INX_VALIDATE_MOE_BATCH=<n>`, `INX_VALIDATE_BATCH`,
`INX_VALIDATE_PAGED`, `INX_VALIDATE_NCOLS`, `INX_DISCOVER`, `INX_IMAGE_MIN_TOKENS`,
`INX_IMAGE_MAX_TOKENS`, `INX_MMPROJ_F32`, `INX_GDN_BF`, `INX_GDN_WY`, `INX_Q8_ALLFMT`,
`INX_IQ_WIDEN`, `INX_FORCE_CPU`, `INX_NO_BATCH_GRAPH`, and the `INX_TEST_*` fixture paths.

## Quick Start

Ornith-35B / Qwen3.5-MoE on an 8 GB card, as an agent backend (prefix cache on, tools,
262K context with a 1.6 GB int4 KV cache, experts shared between VRAM and RAM):

```bash
inx serve Ornith-1.5-35B-Q4_K_M.gguf -c 262000 --kv-type int4 --gpu-expert \
    --pin-experts-mb 20000 --defer-misses --expert-q4k --prefill-chunk 4096
```

Do not pass `--no-prefix-cache` to an agent server: every turn would re-prefill the
whole conversation. `usage.prompt_tokens_details.cached_tokens` reports the reuse.

```bash
# Build (GPU; drop --features cuda for a CPU-only build)
cargo build --release --features cuda -p infernix-api

# Pull + run any HF GGUF (Ollama-style short names)
./target/release/inx run qwen2.5:0.5b
./target/release/inx run falcon-h1:0.5b
./target/release/inx run olmoe:1b
./target/release/inx run llama3.2:1b
./target/release/inx run smollm2:360m
./target/release/inx run tinyllama:1.1b
./target/release/inx run mistral:7b
./target/release/inx run gemma2:2b

# Or by direct path (one-shot with -p; in the REPL, paste multi-line text or wrap it in """ ... """)
# The model is positional or -m/--model, for run and serve alike. Replies stream token by token.
./target/release/inx run /path/to/model.gguf --temp 0 -n 64

# OpenAI-compatible REST server (GPU picked automatically, same flags as run)
./target/release/inx serve qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
curl -fsS http://127.0.0.1:8080/v1/models | jq

# No GPU, a laptop or a phone: the same commands on the CPU backend
./target/release/inx run unsloth/Qwen3.5-0.8B-MTP-GGUF:Q4_K_M -ngl 0

# Pool machines: every other device runs `inx worker --dist-token SECRET`
./target/release/inx serve model.gguf --peers 192.168.1.20:50052 --dist-token SECRET

# Benchmark (llama-bench compatible) and perplexity
./target/release/inx bench falcon-h1-0.5b/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf -p 512 -n 128
./target/release/inx perplexity model.gguf -f text.txt -c 2048 --kv-type k8v4
```

```bash
# Images (Qwen3.5 / 3.6 / 3.8, Ornith): run, or serve with OpenAI image_url parts
inx run Qwen3.8-27B-UD-Q2_K_XL.gguf --mmproj mmproj-F16.gguf --image photo.jpg -p "Describe it"
inx serve Qwen3.8-27B-UD-Q2_K_XL.gguf --mmproj mmproj-F16.gguf
```

## What's new

Full list: [CHANGELOG.md](CHANGELOG.md).

- 🧪 **Qwen3.8-Flash-Next (beta branch)** — the 125B `qwen4exp` MoE on an 8 GB card:
  ~10 tok/s decode, 262k context, up from 6.5 tok/s and a 32768 clamp. Work continues on
  [`qwen3.8_flash_exp`](https://git.furylogic.com/Mr-DS-ML-85/Infernix/src/branch/qwen3.8_flash_exp).
- 🖼️ **Images** — `--mmproj` + `--image` for Qwen3.5 / 3.6 / 3.8-family vision (Unsloth, Qwen and
  Ornith `mmproj` GGUFs), text model on GPU or CPU, in `run` and in `serve` (OpenAI `image_url`). Ornith-35B on an 8 GB
  card reads a scanned newspaper: prompt 2.4 s, decode 39 tok/s.
- 🦥 **Unsloth GGUFs, all of them** — Dynamic (UD) quants that mix 15 weight types per tensor,
  split files, the separate `MTP/` head, `general.sampling.*` defaults, `-ot` expert placement,
  and IQ1–IQ4 run natively on the CPU (no 4× widening).
- 🧩 **Structured output** — GBNF, full JSON Schema (`$ref`, `anyOf`, patterns, formats) and
  regex, on GPU and CPU, including batched serving.
- ⚡ **Serving** — `serve --parallel` up to 64 streams (Qwen3.5-0.8B: 2,453 tok/s vs
  llama-server 1,108), CPU continuous batching, a host-RAM prompt cache (6.7 s → 28 ms on a
  returning 2.3k-token prompt), enforced `--api-key`.
- 🚀 **Speculation** — MTP and five n-gram drafters (`ngram-simple`, `-map-k`, `-map-k4v`,
  `-mod`, `-cache`) on GPU and CPU.
- 🧠 **Long context on small machines** — `--context-shift`, OpusEdge KV eviction with an int4
  ghost tier (90 % of the KV evicted at +8 % perplexity), quantized KV everywhere.

## Feature matrix: inx vs llama.cpp vs vLLM

✅ = available · 🟡 = partial · ❌ = not yet

| Feature | inx GPU | inx CPU | llama.cpp | vLLM |
|---|:---:|:---:|:---:|:---:|
| Every GGML weight type incl. IQ1–IQ4, MXFP4 | ✅ | ✅ | ✅ | 🟡 |
| Split GGUF, separate MTP GGUF, `-ot` | ✅ | ✅ | ✅ | ❌ |
| Images (`--mmproj`, Qwen-VL family; `run` + `serve`) | ✅ | ✅ | ✅ | ✅ |
| GBNF / JSON Schema / regex | ✅ | ✅ | ✅ | ✅ |
| Continuous batching (`--parallel`) | ✅ | ✅ | ✅ | ✅ |
| Prefix cache across requests | ✅ radix (VRAM) | ✅ host RAM | ✅ | ✅ |
| MTP / n-gram speculation | ✅ | ✅ | ✅ | ✅ |
| EAGLE-3 / DFlash drafters | ❌ | ❌ | ✅ | ✅ |
| Context shift | ❌ | ✅ | ✅ | ❌ |
| Quantized KV (int8 / k8v4 / int4 KIVI) | ✅ | ✅ | ✅ | 🟡 |
| KV eviction (OpusEdge + ghost tier) | ✅ | ✅ | ❌ | ❌ |
| MoE experts across RAM / VRAM / network | ✅ | ✅ | 🟡 | ❌ |
| Distributed pipeline over LAN (any OS, phones) | ✅ | ✅ | 🟡 RPC | 🟡 |
| LoRA, embeddings endpoint, `/metrics` | ❌ | ❌ | ✅ | ✅ |
| Multi-GPU tensor parallel | ❌ | — | 🟡 | ✅ |
| Language / runtime deps | Rust only | Rust only | C++ | Python + C++ |

---

## Install

Prebuilt binaries for **v0.2.4** are on the
[releases page](https://git.furylogic.com/Mr-DS-ML-85/Infernix/releases) (with `SHA256SUMS`):

| Binary | Runs on | Backend |
|---|---|---|
| `inx-linux-x64-cuda` | Linux x86-64 + NVIDIA GPU (CUDA driver; no toolkit needed) | GPU, falls back to CPU |
| `inx-linux-x64-cpu` | any Linux x86-64 (fully static) | CPU (AVX2 / AVX-512 / VNNI picked at runtime) |
| `inx-linux-arm64` | Raspberry Pi 4/5, ARM servers, Jetson CPU (static) | CPU (NEON / sdot) |
| `inx-linux-armv7` | 32-bit ARM Linux (static) | CPU (scalar) |
| `inx-android-arm64` | Android 64-bit, Termux from F-Droid (static PIE) | CPU (NEON / sdot) |
| `inx-android-armv7` | Android 32-bit, Termux from F-Droid (static PIE) | CPU (scalar) |

```bash
chmod +x inx-linux-x64-cuda && ./inx-linux-x64-cuda run unsloth/Qwen3.5-0.8B-MTP-GGUF:Q4_K_M
```

Building from source for Linux, Windows, macOS, ARM and Android (and the Termux
troubleshooting table): [docs/BUILDING.md](docs/BUILDING.md). Old NVIDIA cards
(Kepler / Maxwell, e.g. GT 710 on CUDA 11.4): the NVRTC target comes from the device's
compute capability and pre-Pascal GPUs load a dp4a-free Q4_K kernel; setup notes in
[docs/GT710_Ubuntu26_CUDA11.4_Setup.md](docs/GT710_Ubuntu26_CUDA11.4_Setup.md).

| Platform | GPU (CUDA) | CPU backend | Distributed worker |
|---|:---:|:---:|:---:|
| Linux x86-64 | ✅ | ✅ | ✅ |
| Linux ARM64 / ARMv7 | — | ✅ | ✅ |
| Android (Termux, F-Droid) | — | ✅ | ✅ |
| macOS (Apple Silicon / Intel), build from source | — | ✅ | ✅ |
| Windows x86-64, build from source | ✅ | ✅ | ✅ |

## Documentation

| Topic | Doc |
|---|---|
| Making inference faster, per hardware | [docs/FASTER_INFERENCE.md](docs/FASTER_INFERENCE.md) |
| Benchmarks, per-format and KV-cache numbers | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| CPU backend, ARM, phones | [docs/CPU_BACKEND.md](docs/CPU_BACKEND.md) |
| OpenAI server for agents (tools, prefix cache, `--parallel`) | [docs/SERVING.md](docs/SERVING.md) |
| Distributed inference over a LAN | [docs/DISTRIBUTED.md](docs/DISTRIBUTED.md) |
| Quantization, Unsloth UD, KV cache | [docs/QUANTIZATION.md](docs/QUANTIZATION.md) |
| Architecture and supported models | [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md) |
| llama.cpp / vLLM port status, CUDA kernels | [docs/PORTING.md](docs/PORTING.md) |
| Building (Linux, Windows, macOS, ARM, Android) | [docs/BUILDING.md](docs/BUILDING.md) |
| UAIA — the inference spec inx implements | [docs/UAIA.md](docs/UAIA.md) |
| Changelog | [CHANGELOG.md](CHANGELOG.md) |

## Roadmap

### Shipped in v0.2.4
- [x] Image input: `--mmproj` / `--image` and `serve` `image_url`, Qwen3-VL merger, M-RoPE image positions (GPU + CPU)
- [x] Unsloth GGUFs: split files, MTP sidecar, `general.sampling.*`, `-ot`, native IQ1–IQ4 on CPU
- [x] GBNF, full JSON Schema and regex constrained decoding (GPU + CPU)
- [x] CPU `serve --parallel`, host-RAM prompt cache (`--cache-ram`), `--context-shift` / `--keep`
- [x] CPU speculation (MTP, n-gram) and the four new n-gram drafters
- [x] OpusEdge ghost tier / EB-AR / CAL on the CPU; stream perplexity with a KV policy
- [x] `--api-key` enforced; flag audit harness; ~70 boolean flags fixed

### Next
- [ ] EAGLE-3 drafter (sidecar GGUF), DFlash / DFlash2, DSpark, EAGLE-4 (from the paper)
- [ ] TurboQuant KV cache
- [ ] GPU context shift and GPU host-RAM prompt cache
- [ ] Vision tower on the GPU (images encode on the CPU today, 12–15 s)
- [ ] LoRA adapters, embeddings endpoint, `/metrics`, logprobs


Earlier phases (mmvq port, batched forward, KV quantization, arch coverage, distributed) and
the design rules: [docs/ROADMAP_PHASES.md](docs/ROADMAP_PHASES.md).

## License

MIT — see [LICENSE](LICENSE).

## Built On

Algorithms are ported, not code copied. References:
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — kernel patterns, mmvq template, GGUF, tokenizer tables, RPC
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) — the chunked (WY) delta-rule algorithm
- [exo](https://github.com/exo-explore/exo) — LAN discovery and memory-weighted ring partitioning
- Strata — verify-window graph with a doorbell, streamed MoE prefill ring
- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention, continuous batching
- [cudarc](https://github.com/coreylowman/cudarc) — pure-Rust CUDA driver bindings
- [tokenizers](https://github.com/huggingface/tokenizers) — sidecar `tokenizer.json` BPE
