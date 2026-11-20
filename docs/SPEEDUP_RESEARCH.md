# Making `qwen4exp` faster: what the other engines do, and what this box allows

Written after a round of upstream research (Nov 2026) plus our own measurements on
the 8 GB / 29 GB box. Two questions: **why is the first token slow**, and **can
decode go faster than ~13 tok/s**.

## 1. First, the launch command decides more than the code does

The single most expensive flag mistake on this model is `--pin-experts-mb`. Our own
measurement, interleaved A/B/A, 93-token prompt, per-token medians:

| configuration | ms/token | decode |
|---|---|---|
| `--pin-experts-mb 20000` (20.9 GB locked) | 112.8 | ~7 tok/s |
| `--pin-experts-mb 0`, `INX_EXPERT_RAM_MB` unset | **77.3** | **~13 tok/s** |
| `--expert-ram-mb 4000` (control, never admit) | 77.5 | ~13 tok/s |

20.9 GB of *pinned* expert slabs on a 29 GB machine leaves ~8 GB for the page
cache that the remaining 15 GB of the routed set has to come from. The pinning
does not make the experts faster; it makes everything else slower. `--pin-experts-mb 0`
is the documented default for a reason.

The second one is `--prefill-chunk`. A chunk wider than the default (512) reserves
its grouped-expert scratch out of the expert pool **for the whole process**, and the
pool cannot grow later:

```
--prefill-chunk 4096: expert pool clamped: asked 1478 MB, 1169 MB fits  -> 563 slots
default            : 1335 slots = 2905 MB
```

Pool size is not much of a decode lever by itself (2126 vs 2524 MB moved decode
10.0 -> 10.1 tok/s), but halving it is worth ~4 points of hit rate, which is.

**Fast launch for this box** (the same numbers as the README table):

```bash
./inx run -m <shard-1> -c 32768 --kv-type int4 \
  --gpu-expert --defer-misses --pin-experts-mb 0 \
  --temp 0
```

`-c 32768` instead of `-c 262000` frees 1.67 GB of KV (1911.6 MB int4 at 262k ->
239 MB at 32k) and that VRAM goes straight into the expert pool. Use 262k only
when you actually need the context; the flag is there, it is not free.

## 2. What upstream does, and which parts we already have

| engine | mechanism | status here |
|---|---|---|
| llama.cpp `-ot "exps=CPU"` / `--n-cpu-moe N` / `--cpu-moe` | experts in RAM, computed on the CPU; attention + shared expert + KV stay on the GPU; `--fit on` picks the split | **have it**: the host path (`HostQWeight3D` + `host_expert_sum`), `--gpu-expert` decides the VRAM half |
| llama.cpp `--override-tensor` "surgical" offload ([recipe](https://github.com/Forge-the-Kingdom/inference-serving-recipes/blob/main/recipes/llama.cpp/surgical-moe-ot-offload.md)) | offload only *some* layers' expert FFNs, keep the rest on the GPU | **have it**: `GpuExpertCache` promotes by frequency, so the hot set is chosen per expert, not per layer |
| Betelgeuse `--moe-direct-io` + `io_uring` + hot profile | O_DIRECT expert reads, 4 KiB stride, top-72 experts/layer from an offline trace | **ported**: `moe_hot.rs` (built-in table + `--moe-hot-profile`), as an **admission prior** — see §3 |
| Strata / XeStrata `--resident-budget-gib` | RAM tier of expert slabs with an LFU epoch cache | **ported and measured a loss**: 112.8 ms/token at 4 GB vs 77.3 off (`ram_expert.rs`, `--expert-ram-mb`) |
| vLLM GDN tracking issue [#27225](https://github.com/vllm-project/vllm/issues/27225) | optimised GDN prefill/decode kernels, GDN prefix cache, in-kernel checkpoint stores | the win there is TRTLLM/Triton kernels we cannot use; the *idea* (one fused GDN step, no per-layer host syncs) is what `gdn_z_gate_n` and the chunk trunk already do |
| ik_llama.cpp [#1932](https://github.com/ikawrakow/ik_llama.cpp/issues/1932) | one batched multi-seq pass with a seq->row map instead of a per-token loop (state bleed at `-np >= 3`) | **have it**: per-slot GDN + PLE state, `--parallel 4` verified bleed-free |
| MTP / next-token drafting | 1.2x on Gemma-4 26B-A4B (n-max 2), 2.6x with QAT | `--mtp-shared` measured **225 vs 258 tok/s** on the 0.8B drafter; pays only on a slow decoder. `qwen4exp` ships no NextN head, so there is nothing to draft with |

## 3. Hot profile as an admission prior, not pre-loaded slots

Betelgeuse seeds the VRAM pool from `profile-qwen4exp.bin` (our model, top-72
experts/layer, 86.5 % decode coverage from a 60-step trace) **before the first
token**. Ported verbatim, that measured a *loss* here:

| | hit rate | promoted | decode |
|---|---|---|---|
| seed 1296 experts (top-27/layer) | 61.8 % | 13303 MB | 9.2 tok/s |
| no seed | **64.8 %** | **10507 MB** | **12.3 tok/s** |

The reason is structural: our pool has an adaptive admission filter (TinyLFU), so a
static prior occupies slots that the filter then has to evict, and the real hot set
is promoted anyway. What survives from the idea is the prior itself — a profiled
expert is now **admitted on its first miss** instead of waiting to outvote the
victim (`INX_MOE_HOT`, `--moe-hot-profile`, `--moe-hot-rounds`). The slot-filling
variant stays available behind `INX_MOE_HOT_SEED=1` because it does help a cold
start (7.6 -> 9.2 tok/s in the first run, before the page cache warms).

## 4. The 28.8 GB n-gram table: SSD rows, not mmap pages

`qwen4exp`'s `per_layer_token_embd.weight` is 320,001,536 rows x 160 (IQ4_NL,
28.8 GB). One decode token gathers 16 rows of 90 bytes for one layer — 1440 useful
bytes out of 16 unrelated 4 KiB pages of a 28.8 GB file.

Through the mmap, every first touch is a page fault that competes with the expert
slabs for RAM, and this crate has measured that cost elsewhere: ~1.5-2 us per fault,
187k faults per token was the entire `cpu_experts` budget before
`MADV_POPULATE_READ`. So the table now goes through `ple_ssd.rs` **and nothing
else does**:

* `O_DIRECT` reads of the enclosing page(s), so the page cache is never polluted;
* an in-RAM LRU of raw rows (`--ple-cache-mb`, default 256 MB = 2.9M rows);
* measured on a 32-token generation: **576 gathers, 77.8 % hit, 0.3 MB read from
  the SSD**. The rows recur because n-gram triples repeat within a generation.

On decode speed this is **neutral** (A/B/A x3, 48 tokens, warm page cache: 12.1/12.6
tok/s with the cache against 12.8/12.1 through mmap) and it leaves the expert pool's
hit rate untouched (57.7 % either way) — 16 rows per token is small enough that mmap's
page-cache pressure does not show. Kept on because it costs nothing measurable and
keeps a 28.8 GB file out of the page cache entirely.

`--ple-ssd=false` restores the mmap path; that is the reference to compare against.

## 5. Why this box stops at ~13 tok/s (and the 20-30 tok/s claims are real, elsewhere)

Community reports for **this exact model class** (Qwen3.8-Flash-Next, 2-bit, 8-12 GB
VRAM + 16-24 GB RAM) land where we are:

| source | hardware | decode |
|---|---|---|
| [vramneeded.com MoE offload guide](https://vramneeded.com/guides/moe-expert-offload/) | Qwen3.8-Flash-Next Coder 3.5 BPW, 8 GB + 24 GB, `-ot exps=CPU` | **~8 tok/s** |
| [Strata on a 32 GB Mac M4](https://huggingface.co/blog/moe-expert-streaming) | M4, 32 GB unified | **13.5 tok/s** |
| this engine, `--pin-experts-mb 0` | RTX 4060 8 GB + 29 GB DDR4 | **11.8-15.1 tok/s** |
| Betelgeuse README | RTX 3060 12 GB + 16 GB | 22 tok/s, *warm repeated workload*, 35.48 GB expert pack |
| [XeStrata DETAILS](STRATA_XESTRATA_POLYSTRATA_ANALYSIS.md) | B70 + 96 GB RAM, `--resident-budget-gib 66` | 24.3 / 23.5 tok/s |

The pattern is RAM, not kernels: 24.3 tok/s at a 66 GiB resident budget, 17.2 at
36 GiB, 10.0-11.1 with no budget. Our routed set is **36.6 GB** against 29 GB of
RAM, so we sit in the "no budget" row and measure the same ~10-15 tok/s.

The arithmetic that sets the ceiling: one token reads ~1.0-1.5 GB of expert weights
that are *not* in VRAM. AVX-512 row kernels run at 17 GB/s from RAM, so ~60-90 ms of
the ~77-90 ms token is irreducible Rust CPU compute on the host share. Raising the
VRAM hit rate is the only lever that shortens it, and VRAM is 8 GB.

## 6. What would actually move it, in order of expected value

1. **Shrink the routed set below RAM.** 36.6 GB -> under 29 GB makes every host
   read a page-cache hit for the whole run. `ffn_down_exps` is already an IQ4_NL ->
   Q2_0 overlay (`requant -o ov-down-q20.gguf`, 11.32 -> 5.66 GB). The remaining
   target is `gate/up` IQ2_S (21.50 GB at 2.5 bpw); IQ2_XXS is 2.06 bpw, which
   saves only ~3.8 GB and still leaves 32.8 GB — so it does **not** cross the line
   on its own, and `requant` can only re-encode IQ4_NL sources today.
2. **Get the KV out of the way.** `-c 32768` instead of 262k returns 1.67 GB to the
   pool (measured pool not to be a lever at the margin, but 1169 -> 2905 MB is).
3. **`--tail-skip 7`** (lossy, XeStrata's `STRATA_ROUTE_TAIL_SKIP`): +5-7 % decode,
   median 82.8/75.7 -> 75.9/70.6 ms. Off by default; check the output at `--temp 0`.
4. **Concurrency, not latency.** `--parallel 4` gives ~2.3x aggregate throughput on
   the qwen35 family; on this model per-stream decode falls 11.3 -> 1.3-2.9 tok/s
   because the routed set exceeds RAM, so use it to serve several users, not to make
   one answer faster.
5. **Prefill.** 5.25 s to first token on a 53-token prompt is bytes, not compute: a
   53-token prompt routes ~530 expert slots over 512 experts, i.e. *the whole
   36.6 GB expert set* is touched, at ~7 GB/s warm page cache. No kernel fixes that;
   only a smaller expert set or a bigger RAM budget does. Chunking at >= prompt
   length already guarantees each slab is read once.

## 7. How to check any of this yourself

```bash
# interleaved A/B/A, medians, never sequential
./inx bench <shard-1> --gpu-expert --defer-misses --pin-experts-mb 0 -p 93 -n 128

# where the time goes inside a token
./inx run <shard-1> --gpu-expert --pin-experts-mb 0 --prof ...

# the PLE row cache does what it says
./inx run <shard-1> --gpu-expert --pin-experts-mb 0 ... 2>&1 | grep "PLE rows"
#   -> "[qwen4exp] PLE rows: 576 row gathers, hit 77.8% ... 0.3 MB read from the SSD"
#   -> "--ple-cache-mb 1024" to trade RAM for hit rate, "--ple-ssd=false" for mmap
```
