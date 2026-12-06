# Changelog

All notable changes to `inx`. Release notes for tagged versions live in
[`docs/releases/`](docs/releases/). Numbers are measured on an RTX 4060 8 GB + Ryzen 7 7700
(DDR5) unless stated otherwise.

## [0.2.6-beta.1] — Qwen3.8-Flash-Next

Full notes: [`docs/releases/v0.2.6-beta.1.md`](docs/releases/v0.2.6-beta.1.md).
73 commits since `v0.2.5-beta.1`.

- **`--tail-skip` was inverted — the 19.7 tok/s figure was a bug.** It tested
  `kx >= tail`, so N=1 zeroed ranks 1..9: nine of ten experts, not one. Fixed to
  `kx >= n_used - tail`. Full-routing decode on the reference box is
  **12.7 tok/s / 78 ms per token** (host expert GEMV 48 %, per-layer sync+D2H
  27 %, GPU 22 %); identical flags span 6–13 tok/s because the 42 GB routed set
  does not fit 29 GB of RAM.
- **`INX_DOORBELL=1`**: Basalt's mapped handshake in place of the per-layer
  stream drain — one kernel publishes activation/ids/weights into page-locked
  device-mapped host memory and rings a `u32` the host spins on, plus
  `moe_add_mapped_spin` for the reverse direction. All-resident **13.6 → 14.8
  tok/s (+9 %), output bit-identical**; a loss when the host pool is the pole
  (12.8 → 10.5). Adds `host_register_mapped` (read-write pin).
- **`INX_IQ_GROUPED=1`**: grouped expert chain for non-Q4_K packs
  (`gemv_dq8_gid_f32_<fmt>`, routing rank in `grid.y`) — five launches per layer
  instead of five per expert, no new VRAM, composes with `--defer-misses`.
  353,696 → 334,650 launches per 64 tokens, output byte-identical.
- Shared-expert overlap hook is consumed on IQ packs too (it was wired only into
  the Q4_K fused path, leaving the card idle across each layer's drain).
- Batched prefill for the `qwen4exp` trunk (hyper-connection kernels over
  `ncols_gemm`, bit-exact vs batch-1); per-slot PLE state; batched decode
  verified at `--parallel 2/4`.
- MTP: default draft depth 4, zero-hidden-slot and truncation fixes.
- Route-tail skip, Q2_0 AVX-512 row kernel + `requant` overlay,
  `MADV_POPULATE_READ` on prefetched slabs: 6.1 → 9.6 tok/s on the unmodified
  pack. LFU RAM cache, per-layer quota eviction and the O_DIRECT slab cache all
  measured negative on this box and ship off.
- `requant` IQ2_XXS E8 encoder (CPU + CUDA), IQ4_NL → Q2_0/Q2_K on the GPU,
  `--list` census; MAQ v2 (superblocks, solid streams, zstd, `.maq` model file).
- Every env var is a CLI flag, plus `--set`; `docs/flags.md` regenerated.
- `serve` and `run` converge on one margin (420 slots) and the pool clamp no
  longer under-reserves by 256 MB.
- Fixes: Q8_K stride truncation panicked every token (`inter` 640 is 2.5 blocks);
  ARM/Android builds failed on an unguarded `is_x86_feature_detected!`.
- CI: GitHub Actions mirroring the Gitea pipeline (`test`, `arm`) without the
  GPU job, and a GitHub-native release publisher. `memory/` and `.claude/` are
  no longer tracked.

## [Unreleased]

- **Merged (UD) DeltaNet tensors, including `--pof`** (`--linear-layout` / `INX_LINEAR_LAYOUT`).
  bartowski / Unsloth UD quants fuse the linear-attention projections into one weight instead of
  the split `attn_qkv` + `attn_gate` and `ssm_beta` + `ssm_alpha` pairs — `attn_qkv_gate`
  (qkv 10240 | gate 6144) and `ssm_beta_alpha` (48 | 48) on the 27B. Both loaders now resolve
  per layer (split when present, else the merged rows; `split` / `merged` force one form) and
  slice the **stored bytes**: quant blocks run along the input dim, so an output row is
  self-contained and the slice is numerically identical to the split tensors — no dequant, no
  loss. The GPU path already did this; the CPU front behind `--pof` / `-ngl N` still demanded
  the split names and died with `Tensor not found: blk.0.attn_qkv.weight`. Verified on RadixArk
  DaisyRose-27B UD-IQ2_XS with `-ngl 40 -c 512 --kv-type int4` (24 host + 40 GPU layers).
- **Betelgeuse's hot-expert profile, as an admission prior** (`moe_hot.rs`,
  `--moe-hot-profile` / `INX_MOE_HOT`). The 48×72 table from their
  `moe_hot_profile.h` loads by default for `qwen4exp` (their binary
  `profile-qwen4exp.bin` loads as-is too); a profiled expert is promoted on
  its **first miss** instead of waiting to outvote the TinyLFU victim.
  Loading the profile into VRAM slots instead measured **worse** (61.8 % hit,
  13303 MB promoted vs 64.8 % / 10507 MB unseeded) — the stale seeds get
  evicted and the real set is promoted anyway — so pre-filling the pool is
  `INX_MOE_HOT_SEED=1` (it does help a cold start: 7.6 → 9.2 tok/s).
- **The 28.8 GB n-gram table reads through an SSD row cache, not mmap pages**
  (`ple_ssd.rs`, `--ple-ssd` / `INX_PLE_SSD`, `--ple-cache-mb` /
  `INX_PLE_CACHE_MB`). The PLE gather (16 rows of 90 B per token, in 16
  unrelated pages of a 320M-row file) now issues one aligned `O_DIRECT` read
  per miss and keeps a 256 MB LRU of raw rows. Measured on 32 tokens:
  **576 gathers, 77.8 % hit, 0.3 MB read from the SSD**, page cache never
  polluted. Applies only to `per_layer_token_embd.weight`; expert slabs keep
  their own paths. `--ple-ssd=false` is the mmap reference.
- **`--radix-cache` now actually reuses prefixes on `qwen4exp`** — 298-token prompt
  re-sent through `serve --paged-kv --radix-cache`: TTFT **27.4 s → 4.3 s**
  (`cached_tokens 297`, output byte-identical to the cold run), 22.6 s → 0.69 s at
  `max_tokens 8`. The cache looked enabled but never hit: the lookup stops one token
  short of the prompt so the last token can produce logits, while a hybrid model may
  only resume at a recurrent checkpoint, and the only checkpoint was written at the
  full length (`token match 297, rec=true, reused 0`). The prompt now prefills its last
  token in two steps with a checkpoint at the boundary. Also fixed the checkpoint
  budget: it was sized from placeholder state buffers, so 32 x 112 MB snapshots were
  allowed and the first cache hit OOM'd an 8 GB card; it is now bounded by free VRAM.
  `--paged-kv` (block-table KV, prerequisite) and `--radix-cache` are documented in
  `docs/SPEEDUP_RESEARCH.md` §6b. Restoring the per-slot `q35_slot_state` copies as well
  was measured **wrong** (same prompt, different text) and is deliberately not done.
- **Measured verdicts for the two new levers**: the PLE SSD row cache is decode-neutral
  (12.1/12.6 vs 12.8/12.1 tok/s, A/B/A x3, expert hit rate 57.7 % either way) and the
  hot-profile prior raises the pool hit rate early (61.5/62.3 % vs 53.1/52.9 % at equal
  access counts, host misses 102 vs 117 per token) without a decode delta separable from
  page-cache warming.
- **`docs/SPEEDUP_RESEARCH.md`**: upstream comparison (llama.cpp `-ot
  exps=CPU`, Strata/XeStrata budgets, vLLM GDN tracking, Betelgeuse
  `--moe-direct-io`) mapped onto what this engine already does, the measured
  13 tok/s ceiling explanation (36.6 GB routed set vs 29 GB RAM, ~1 GB of
  host expert reads per token), and the flag mistakes that cost 40 %
  (`--pin-experts-mb 20000`, `--prefill-chunk 4096` shrinking the pool 1335 →
  563 slots).
- **`scripts/gen_flags.py`**: `docs/flags.md` (201 flags) is now generated
  from `inx run|bench|serve --help`, `--check` for CI.
- **Batched multi-sequence decode (`--parallel`) works on `qwen4exp` and is
  default-on** (`INX_HC_PARALLEL=0` opts out). Verified with distinct
  concurrent prompts at 2 and 4 slots — France→Paris, Germany→Berlin,
  Italy→Rome, Spain→Madrid, zero cross-sequence bleed. Two real defects were
  fixed, both visible from llama.cpp's design (per-sequence rows in
  `llama_memory_recurrent`, predecessors via `get_prev_tokens` from the KV
  cells, and the ik_llama.cpp #1932 warning against position-keyed single
  state): (1) **PLE state is now per-slot** (`PleSlotState { hist, conv,
  tokens }`, one per concurrent sequence) instead of one `Vec<u32>` +
  one device row keyed on an absolute position; (2) **the PLE dilated-conv
  history was wiped every token** — `ple_hist` was zeroed at the start of each
  single-token forward, so the per-token path computed `w[0]·x` only and
  disagreed with both the chunk path and upstream; it now resets at position 0.
  Measured on this box (57-token prompts, f16 paged KV): serial 11.3/12.2 tok/s;
  `--parallel 2` 5.0/3.3 tok/s per stream (wall 13.0 s vs ~16.8 s serial);
  `--parallel 4` 1.3–2.9 tok/s per stream, all correct. Parallelism improves
  aggregate wall time but per-stream decode falls — the box is bandwidth-bound
  (routed set 36.6 GB > 29 GB RAM). Also: a failing detokenizer no longer
  silently turns a reply into empty `text` (one-shot `[tokenizer]` warning;
  the empty `choices[].text` on this model was the reasoning/content split —
  at 6–16 tokens the reply is still inside `reasoning_content`).

- **Batched prefill for `qwen4exp` (step 3 of 5) — the chunk path runs on the
  hyper-connection model and is ON by default** (`INX_HC_PREFILL=0` opts out).
  The 48-layer trunk previously rejected `hc > 0`; now the stream mix/combine is
  batched and the PLE gather runs per token over the chunk, so `qwen4exp` gets
  the chunked prefill the whole `--parallel` family was written for.
  Measured interleaved A/B/A (93-token prompt, time to first token):
  **17–19% faster prefill** (12.5 → 15.1 tok/s median), identical generated text.
  Five faults had to be fixed, each invisible alone: the batched hc-norm read its
  `[hc][n_embd]` gamma with the token offset (`gamma[base+i]` ran 40 MB past the
  tensor); the Q8_1 GEMM scratch was sized for the widest layer input, not the
  10240-wide stream stack; the mix quantized into the 8-column shared buffer;
  `ncols_capable` rejects F32 so `ssm_beta`/`ssm_alpha`/the inject matrices had
  no kernel (`ncols_proj` now falls back to the tensor-core GEMM); and all three
  chunk GDN paths hardcoded SiLU z-gating where `qwen4exp` needs sigmoid
  (`build_norm_gated`, `qwen4exp.cpp:683`). `--prefill-verify` reports
  `max|d|` 7.0 on 57 tokens / 0.53 on 5 (top-1 agrees) — the residual grows to
  rms ~147 over 48 layers so per-layer kernel-order noise compounds; it is not
  width-dependent (`--prefill-chunk 1` shows the same) and both paths answer
  identically on every prompt measured. Batched *multi-sequence decode*
  (`--parallel`) is still refused for `hc > 0` — that trunk with `multi_pos` set
  is untested on a hyper-connection model. `hc_batch` test + `INX_HC_SELFTEST`
  still 0e0. See `docs/BATCHED_PREFILL_QWEN4EXP.md`.

- **`docs/flags.md`: the complete flag reference, on every branch** — 199 flags on `master`, 217 on
  this branch (a strict superset), grouped by the same headings `--help` uses, with the value shape,
  which commands accept each one, and the measured note where a flag is counter-intuitive. Generated
  from the built binary's `--help` output plus a `git show` set difference of
  `crates/infernix-api/src/main.rs`, so it cannot drift from reality the way hand-written tables do.
  README links it from the environment-variable section. The two `opt/*` branches get their own
  version instead of a copy: they predate the unified `Tunables` and have 20 unique `#[arg]` flags
  driven by `infernix.toml`/`FlagOverrides`, so their file documents that CLI and points at this
  branch for the current one.

- **Flags for the four env vars that actually moved the numbers** are listed below with the RAM-cache,
  pool and NaN-router findings from the same session.

- **Long-prompt crash with `--gpu-expert --kv-type int4` fixed.** An all-NaN router row (`e == INT_MAX`,
  the top-k kernel's "nothing won" sentinel) reached the eager path, which aborted the whole run with
  `expert id 2147483647 out of range`. Observed once on a ~2 900-token prompt at layer 4; not
  reproducible at 683 tokens, so it is data-dependent. That expert is now pointed at the resident
  zero slab (contributing nothing), counted as `nan_router` in the `[gpuxpert]` report, and warned
  once — the same tolerance the replay path already had. Degraded token instead of a dead request.
- **Bigger VRAM expert pool is not a lever (measured).** The pool is clamped to
  `free VRAM - 512 MB - prefill reserve`: `--prefill-chunk 4096/1024/512` buys a 2126/2524/2518 MB
  pool and hit 59.4/63.2/62.5%, and decode stays flat at 10.0/10.0/10.1 tok/s. An earlier
  2200 -> 6200 MB sweep looked like +11%, but every one of those runs was clamped to ~2.2-2.5 GB,
  so that was page-cache drift, not the pool — the same trap interleaved A/B/A exists to catch.
, so none of them has to be
  remembered or typed as an env assignment: `--tail-skip <rank>`, `--overlay <path>`,
  `--prefetch[=false]`, `--populate[=false]`. They appear in `--help` of `run`, `serve` and `bench`
  (all three flatten `Tunables`) and were each verified end to end:
  `--tail-skip 7` -> `tail_skipped=3248` (run) and `tail_skipped=18417` (bench);
  `--overlay` with no env var -> 8.6 tok/s, the same as `INX_OVERLAY`;
  `--populate=false` -> `cpu_experts` 85 -> 112 ms; `serve` answered a chat completion with all four set.
- **`--prefetch=false` did nothing whenever an expert pool was active.** The off switch lived in
  `prefetch_host`, which the `prefetch()` branch never reaches when a background prefetcher exists,
  so on every `--gpu-expert` run the flag was silently ignored (`prefetched` 4982 either way).
  `prefetch()` now checks it first: `prefetched` 4982 -> **0** with the flag.
- Env booleans now accept what the CLI writes: `false`/`off`/`no`/`0` all mean off (`env_off`), so
  `--prefetch=false` and `--populate=false` mean what their help says.

- **Route-tail skip** (`INX_TAIL_SKIP`, XeStrata's `STRATA_ROUTE_TAIL_SKIP`): a missed expert routed at
  rank >= N contributes zero instead of being read from RAM and computed. Measured here on
  Qwen3.8-Flash-Next, interleaved A/B, 32 tokens: median **82.8 / 75.7 -> 75.9 / 70.6 ms**
  (5-7 %, `tail_skipped=4785`), and 11.4 vs 7.6 tok/s decode on a 67-token prompt. Off by default
  because it is lossy (weights are not renormalised); upstream's own figures are +7.5-24.5 %,
  KL 0.0053, HumanEval 77 -> 79 of 82.
- **Reference measurement for the "20-30 tok/s" expectation**: XeStrata's `docs/DETAILS.md` reports
  24.3 tok/s for this model on a 32 GB Arc Pro B70 + 96 GB RAM **with a 66 GiB expert RAM budget**,
  and **10.0-11.1 tok/s with no RAM budget** on the same machine. inx on an 8 GB RTX 4060 + 29 GB
  RAM measures 8.2-14.2 tok/s depending on page-cache state -- the same regime, on a quarter of the
  memory. The remaining gap is a RAM-capacity question (their `--resident-budget-gib`, an LFU RAM
  cache of expert slabs), not a kernel one: our `--pin-experts-mb` is the same idea with a
  layer-order policy, which is why it measures worse than leaving it off.

- **An admitted expert miss was never promoted on IQ packs.** `gpu_moe_hybrid` was the only
  consumer of the TinyLFU verdict in `admit_mask`, and it requires Q4_K/Q6_K slabs, so on a
  2-bit pack the filter's answer was dropped on the floor: `promoted` stayed **0** for a whole
  run and the VRAM expert pool only ever held the slabs router-prefetch happened to land there
  (56 % hit, never improving, the rest computed on the host — the 4060 then sits at ~28 % while
  the CPU runs the MoE). The eager path now promotes admitted misses itself: `promoted` 0 →
  **20,587**, hit 56 → **61 %** on Qwen3.8-Flash-Next.
- **Decode CPU/GPU miss split** (`INX_STREAM_SHARE`, `INX_STREAM_SLOTS`): a layer's VRAM misses
  can now be divided between the engines — the host pool computes its share from RAM while the
  decode thread copies the other share into scratch slots (allocated beside the pool, never
  admitted) and the same per-expert launches compute them on the GPU. Both halves overlap instead
  of one engine idling. **Measured off by default**: on a 2-bit pack the H2D source is pageable,
  so a streamed miss stages through a pinned buffer *and* pays the page faults the host GEMV
  would have paid — 2.6 streamed misses/layer cost more than the 0.8 ms of host work they
  replace. The flag stays for packs whose H2D path is DMA (page-locked experts).
- **`--parallel N` now says which condition failed.** The refusal printed one sentence naming
  every possible cause at once; `batch_decode_reject_reasons()` reports the actual ones, e.g. for
  Qwen3.8-Flash-Next: *"this architecture has no batched forward (qwen4exp/qwen35 chunk path
  ineligible)"* + *"KV cache is not f16"*.

- **Q2_0 experts now use their own row kernel** (`cpu_moe::vec_dot_gq_q8_k`): linear 2-bit
  formats went straight into the generic `decode32` loop (~1.5 GB/s), so the 28 `Q2_0` expert
  tensors this pack already ships — every 640-wide `ffn_down_exps` plus `ffn_down_shexp` — were
  the slowest thing in the token. Routing them to `q2_0_row_dot_avx512` took Flash-Next from
  **6.1 to 7.3 tok/s** with no re-quantization at all, and it is why the earlier IQ4_NL -> Q2_0
  overlay *lost* 27 % instead of winning: the conversion halved the bytes and then halved the
  throughput of the half that remained.
- **`INX_POPULATE` (default on)**: prefetched expert slabs are populated with
  `MADV_POPULATE_READ` instead of `MADV_WILLNEED` — one syscall faults the whole slab inside the
  kernel, rather than ~320 trap-per-page faults on the caller. With the routed set at 36.6 GB
  against 29 GB of RAM most expert bytes are page-cache hits, so the fault path *is* the
  bottleneck: `cpu_experts` **116 -> 82 ms**, 143 -> 105 ms per token. Flash-Next decode
  **7.3 -> 8.6-9.6 tok/s**.
- **`ffn_down_exps` requantized to Q2_0** with the overlay path (24 tensors, 11.32 -> 5.66 GB in
  31 s on the GPU). Together with the two fixes above, Flash-Next goes **6.1 -> 8.6-9.6 tok/s**
  (+45 %) on this box, and the host expert set drops 42.3 -> 36.6 GB.
- **README: full environment-variable reference** (`## Environment variables`), grouped by
  scheduling/faults, weight placement, attention/GEMM, KV/context, prefix-cache/MTP/distributed,
  diagnostics — with the measured note on each flag that turned out counter-intuitive.

- **GPU requantizer + GGUF overlay** (`requant` bin, `crates/infernix-model/src/bin/requant.rs`,
  kernels in `crates/infernix-tensor/src/cuda/kernels/requant_q2k.cu`): IQ4_NL -> f32 -> Q2_0/Q2_K
  entirely in VRAM (13.2 GB/s PCIe measured on this box). 471.9 MB of `blk.0.ffn_down_exps`
  becomes 235.9 MB in 2.06 s, 2.000x, and the device bytes are **identical to the CPU
  encoder's** on 1 M blocks (88,080,384 bytes compared). Overlay loads with `INX_OVERLAY=<path>`
  (`GgufReader::merge_sidecar_override`), so the source pack is never modified and the lossy
  step is one deletable file. This is paper section 7.1 (requantization), not 7.2 (MAQ).
- `ggml_quant::quantize_row_q2_k` / `quantize_row_q2_0` with round-trip tests. Q2_K lands at
  **0.958x of the best achievable 4-level per-16 affine fit** (it beats the reference fitter);
  Q2_0 is the only 2-bit format that divides Qwen3.8-Flash-Next's 640-wide expert rows.
  Both use `round_ties_even` to match the kernel's `__float2int_rn`.

- **Fixed a crash in the Qwen3.8-Flash-Next host MoE path**: the Q8_K row stride
  was computed as `inter / QK_K` (truncating), which gives 2 blocks for the
  model's 640-wide expert intermediate that needs 3 — every token panicked with
  `range end index 876 out of range for slice of length 584`. Four sites fixed
  (`q8k_row_bytes` everywhere). The model decodes correctly again.



- **MAQ v2 format**: a superblock is one compressed stream with its own
  dictionary, restart point and CRC, ordered by execution (embedding, `blk.N`,
  output) and carrying `layer_id`; microblocks record `decoded_off`, `raw_len`,
  `crc32`, `layer_id`, `expert_id`. Microblocks inside a solid superblock are not
  independently decodable - that is the documented ratio/access trade-off.
- MAQ `--solid none|tensor|layer|hybrid` picks the restart granularity (measured
  1.012x / 1.018x / 1.017x on the same 972 MB layer) and `--solid-max-mb` bounds a
  group so writer peak RAM is a constant (577 MB for 12 layers).
- MAQ codec set completed with **Zstandard**, plus `--codec-mode latency|size`,
  `--disk-mbps` and `--codec` to reproduce the paper's baselines.
- **`.maq` is a first-class model file**: `inx run -m model.maq` runs a 0.8B BF16
  model at 71.8 tok/s with output identical to the GGUF.
- Measured on `q35-0.8b-BF16` (1.558 GB): MAQ+zstd **1.302x** in 37 s, MAQ+lzma
  1.388x in 217 s, whole-file `zstd -19` 1.324x; zstd decode 623 MB/s; `verify`
  byte-exact in 2.5 s; `extract` rebuilds the GGUF byte-identically.
- Fixed: LZ4/zstd output caps (32/256 MB) silently failed on large solid
  superblocks; `maq verify --only` compared zero tensors and still printed OK; the
  engine MAQ branch had a borrow error that left releases unable to open `.maq`;
  the writer no longer holds all tensors at once (the OOM that crashed the box).



### Added
- **`q2_0_row_dot_avx512` + `q2_0_row_dot_avx512_nt`** — Q2_0 (64 weights in
  18 B, 2.25 bpw) gets a real kernel for the first time. `vpermb` replicates each
  code byte into the four lanes that consume its four bit pairs and
  `vpmultishiftqb` extracts them, so a 64-weight block decodes in 3 instructions.
  Measured **7.40 GB/s / 26.3 G weights/s** vs IQ4_NL's 5.42 GB/s / 9.6 G/s on the
  same byte count, byte-exact against the scalar decoder (`tests/q2_0_kernel.rs`).
  This matters because **28 tensors of this pack are already Q2_0** (every
  640-wide `ffn_down`) and previously fell through to the generic decoder.
  `INX_Q20=0` reverts. Layout verified against upstream ggml
  (`quantize_row_q2_0_ref`: `byte_index = j/4`, `bit_offset = (j%4)*2`).
- **Decode profile: the bottleneck is the working set, not the kernel.**
  `INX_PROF=1` puts `cpu_experts` at **138–148 ms of 166 ms** per token, with only
  **34 MB/token** of disk reads, i.e. the cold mmap path over a routed set of
  **42.3 GB against 29 GB RAM** (~3 ms/layer vs 0.06–0.11 ms warm). That is why
  the Q2_0 kernel moved decode only 5.9 → 6.1 tok/s: bytes per token is the lever.
- **APEX H1 measured** (`examples/apex.rs`, `docs/APEX_H1_RESULTS.md`):
  cosine similarity between the same expert in different layers is
  **0.0004–0.0017** (indistinguishable from independent random matrices) and
  `‖W_b − W_a‖/‖W_b‖ = 1.37–1.43`, with the residual singular spectrum flat
  (r16/σ_max = 0.86–0.95, rank-16 captures only 9 % of the energy). §3.3's
  `W = E_a + UVᵀ` needs a small correction; here the "shared" term explains none
  of the target, so `ρ ≈ 0` and there is no post-hoc APEX conversion. Testing APEX
  honestly needs its §7 training run, which produces a different model.

- **QFUSE ablation (`hgcec bench --qfuse`)**: the paper's §4 reversible modular
  unmixing (cross-field, cross-block `deltaP`, cross-expert `deltaRef`) and §5.2
  bitplanes, chosen per field by measured cost and inverted before byte
  comparison. Result on 33 fields of two real tensors: **identity wins 33/33**,
  mean residual gain **0.000 bits/symbol**; the flagship cross-expert transform is
  the *worst* (`d.hi` 2.001 → 2.536 bits, `scale.hi` 3.625 → 4.144). Bitplanes are
  never better and up to +1.044 bits/symbol (52 %) worse, as
  `Σ H(bit_j) ≥ H(symbol)` requires. Field separation alone still gives 1.0523x /
  1.0310x (+3.01 % over zstd -22), byte-exact. §6 fused execution is already how
  `iq2xxs_row_dot_avx512` works (17 GB/s) — rANS inside the kernel would be
  184–215x slower. See `docs/QFUSE_RESULTS.md`.

- **`infernix-hgcec` — the HGCEC paper implemented end to end** (`hgcec bench`):
  field-aware symbolization (§3.2), interaction graph with measured reference
  selection (§6.3), unary + pairwise Hamiltonian energies (§4), deterministic
  integer frequency tables (§5.2), byte-wise rANS (§5.3), tiled container with
  per-stream CRC (§9), byte-exact rebuild (§7.2). Measured: IQ4_NL `ffn_down_exps`
  **1.0523x** (zstd 1.0206x, **+3.01 %**), IQ2_S `ffn_gate_exps` **1.0310x**
  (zstd 1.0000x, +3.01 %), both byte-exact. The 3 % comes entirely from splitting
  the f16 scale bytes (high byte entropy 1.99–3.63 bits of 8), *not* from the
  Hamiltonian: the pairwise terms gain 0.006 bits/symbol against a 131 KB table,
  i.e. net zero. Decode is 89 MB/s, 191x below the 17 GB/s row kernel, so it is a
  storage layer, not an inference one. See `docs/HGCEC_RESULTS.md`; two bugs that
  would have faked the result (joint-vs-conditional entropy, block alignment) are
  written up there.

- **`docs/HGCEC_PHASE1.md`** — Phase-1 measurement for the Hamiltonian-Guided
  Conditional Entropy Coding proposal, done in the order the paper demands (no
  model trained before the dependencies are measured). Field-aware unary entropy,
  bias-corrected mutual information for the cross-expert / cross-layer / local
  interactions, and the §8.1 arithmetic on whether a Hamiltonian pays for itself.
  Headline: unary floor **1.023x** (IQ4_NL) and **1.018x** (IQ2_S), interaction
  terms **+0.005 … +0.029 bits/symbol** (0.06-0.57 % of the streams they touch),
  and per-expert Hamiltonian tables are 180x larger than what they save. A first
  pass "found" 2.32 bits of cross-expert MI — pure plug-in bias of a 1024x1024
  histogram on 200k samples; the correction is documented because it is the
  easiest way to fool yourself in this area.

- **IQ2_XXS encoder, CPU + CUDA, byte-identical.** `quantize_row_iq2_xxs`
  (`ggml_quant`) and `quantize_iq2_xxs_f32` (`requant_iq2xxs.cu`) map 256-wide
  rows onto the 256-entry E8 lattice at **2.0625 bpw**. The sign field is 7 bits
  because only even-parity patterns exist (`KSIGNS_IQ2XS[i] == i | 0x80` when
  `popcount(i)` is odd), so the search enumerates the 8 single-bit flips when the
  natural sign pattern is odd, scores grid words by `(v·g)²/|g|²`, then refines
  twice — once against the projection scale and once against the *realised*
  4-bit sub-scale `d·(0.5+s)/4` the decoder will use. Measured on Gaussian
  weights: **rel rms 0.3347**, against 0.355 for Q2_K on the same input at
  *more* bits (2.625), so the search is at the format's floor.
  `CudaContextWrapper::iq4nl_to_iq2_xxs` chains IQ4_NL dequant → E8 encode in
  VRAM; the test asserts the device bytes equal the CPU bytes over 1,081,344
  bytes. This is the conversion that keeps the fast kernel: IQ2_XXS is the only
  2-bit format with an AVX-512 row dot (`iq2xxs_row_dot_avx512`, 17 GB/s), so
  4.5 bpw → 2.0625 bpw cuts 54% of an expert slab's bytes *without* falling back
  to generic decode (the Q2_0 mistake, which was 27% slower at 2.00x).

- **`infernix-maq` — 7z-MAQ (model-aware quantized archive)**, Phases I-III of the
  research proposal: a lossless container for already-quantized weights where every
  block is independently compressed, CRC32-checked and 4096-byte aligned, so a single
  MoE expert slab is one read plus one decompress. Codecs RAW/LZ4/LZMA are chosen per
  tensor by measuring `decode_time + bytes/disk` on that tensor's own data, never by
  assumption. `maq convert|verify|extract|info|bench`. Measured on Flash-Next: the
  42 GB routed-expert set is at the entropy bound (LZ4 1.000, LZMA 1.000 for IQ2_XXS,
  0.996/1.011 for IQ4_NL), while routers compress 1.53-2.17x and the 10.95 MB GGUF
  header region 2.98x. Byte-exact reconstruction verified tensor by tensor.
  See `docs/7Z_MAQ_RESULTS.md`.
- `--odirect-mb` (`INX_ODIRECT_MB`): `O_DIRECT` expert-slab cache with aligned
  buffers and LRU eviction. The reads are 3.4-5.0 GB/s against 0.77 GB/s for mmap
  page faults, but the deferred path still copies slabs into a contiguous staging
  buffer, which costs more than it saves: 4.0-4.5 tok/s against 8.2-11.8. Opt-in.

## [0.2.5-beta.1] — 2026-11-18

### Added

**Qwen3.8-Flash-Next (`arch = qwen4exp`) — beta / pre-release.**
- The 125B hybrid MoE runs: 48 trunk layers (36 Gated DeltaNet + 12 Qwen Sparse Attention), 512
  routed experts top-10 + 1 shared, expert intermediate 640, the 51B n-gram embedding table served
  from host memory, `--gpu-expert` staging, expert deferral.
- Measured here (RTX 4060 8 GB, 29 GB DDR5, UD-IQ2_XS, 57-token prompt, greedy):
  **8.2–11.8 tok/s decode** (mean ~9.8), 4.7–5.7 s TTFT, **262,144-token context** with an int4 KV
  cache (`-c 262144 --kv-type int4 --n-hot-expert 900`).
- Pure-Rust ports from the Strata / PolyStrata / XeStrata pull (commit `c77572806`): `prefill_q36.rs`
  with their 128-vs-64-row expert-tile pick, expert grouping tables and scale-during-SwiGLU, plus
  `iq2xxs`/`iq4nl` multi-token row dots and a `qwen4exp_expert_nt` batch kernel (2.30× per token in
  the isolated bench, not yet wired into prefill).

### Changed

- `--pin-experts-mb` no longer helps when the routed experts exceed RAM. Locking the first N slabs by
  layer order evicts the hot ones from the page cache; on Flash-Next's 42 GB of experts over 29 GB of
  RAM that was 6.5 tok/s against 9.5 with the lock off. The flag's help text now says so.
- Router look-ahead prefetch (`MADV_WILLNEED` on the next layer's predicted experts) is **on by
  default** on this branch; `INX_PF=0` turns it off. 9.5 → 10.6 tok/s, TTFT 8.95 → 4.81 s.
- Worker core pinning is **opt-in** (`INX_PIN=1`). The placement rule still wins in the isolated
  bench (19.28 vs 17.7 GB/s) but starves the thread that feeds CUDA in the decoder (10.6 vs 11.8 tok/s).

### Known gaps to 20–30 tok/s

- ~850 MB/token of expert bytes read from RAM at ~7 GB/s (42 GB set vs 29 GB RAM). Next: requantize
  the IQ4_NL down projection to IQ2_XXS so the set fits RAM.
- The chunked (tensor-core) prefill path still refuses `hc > 0`; prompts run per-token.

- **LFU RAM cache of hot expert slabs: ported, measured, and it is a loss (`INX_EXPERT_RAM_MB`, off).**
  XeStrata's `--resident-budget-gib` is worth 10.0-11.1 -> 17.2 tok/s on their 96 GB box; the straight
  port onto 29 GB RAM with a 36.6 GB routed set inverts it. Flash-Next, median ms/token: **77.3** (off),
  112.8 (4 GB), 104.5 (8 GB), 103.1 (14 GB). The anonymous cache steals page cache from the working set
  it is meant to protect, and `MADV_POPULATE_READ` already made a resident mmap page fault-free, so
  residency has nothing to pay the copy-back with. The control (`INX_RAM_ADMIT=255`, never admit, which
  also routes the host path through the shared slice kernels rather than the layout-specialised ones)
  measures 77.5 ms, so the slice kernels are not the cost. `crates/infernix-engine/src/ram_expert.rs`
  (LFU with epoch tiebreak, admission bar, budget guard, 3 unit tests) stays as the experiment that
  pins the ceiling to **memory capacity, not a kernel**.

## [Unreleased]

### Added

**Qwen3.8-Flash-Next (experimental, branch `qwen3.8_flash_exp`)**
- The `qwen4exp` architecture runs: 48 trunk layers (36 Gated DeltaNet + 12 Qwen Sparse Attention),
  512 routed experts top-10 with 1 shared, expert intermediate 640, the 51B n-gram embedding table
  (`ple_layer_ids = [2]`) served from host memory, `--gpu-expert` staging, expert deferral.
  Measured on this box (RTX 4060 8 GB, 29 GB DDR5, UD-IQ2_XS): **8.2–11.8 tok/s decode**, 4.7–5.7 s
  TTFT at a 57-token prompt, **262,144 tokens of context** (`--kv-type int4`).
- Tagged pre-release `v0.2.5-beta.1`. Not for production: slower than a 16 GB card manages, and the
  batched (tensor-core) prompt path still excludes this model.

### Changed

- `--pin-experts-mb` no longer helps when the routed experts exceed RAM. Locking the first N slabs by
  layer order evicts the hot ones from the page cache; on Flash-Next's 42 GB of experts over 29 GB of
  RAM that was 6.5 tok/s against 9.5 with the lock off. The flag's help text now says so.
- Router look-ahead prefetch (`MADV_WILLNEED` on the next layer's predicted experts) is **on by
  default**; `INX_PF=0` turns it off. It measured a loss only while the layer-order lock above was
  starving the pages it needed.
- Worker core pinning is **opt-in** (`INX_PIN=1`). The placement rule still wins in the isolated
  bench (19.28 vs 17.7 GB/s) but starves the thread that feeds CUDA in the decoder (10.6 vs 11.8 tok/s).

## [0.2.4] — 2026-11-17

### Added

**Image input (multimodal)**
- `--mmproj <projector.gguf>` + `--image <file>`: Qwen3-VL / Qwen3.5 / 3.6 / 3.8 vision
  towers (`clip.projector_type = qwen3vl_merger`, the `mmproj-*.gguf` that Unsloth, Qwen and
  Ornith ship). Smart resize, 2-D RoPE ViT, 2x2 merger; image tokens take Qwen-VL (t, h, w)
  M-RoPE positions in the text model. Text model on the CPU or the GPU; the vision tower on
  the CPU. Multi-turn keeps the image's KV (prefix cache keyed by the image).
  Ornith-1.5-35B reads the llama.cpp test newspaper correctly ("MEN WALK ON MOON").
- Images in `serve`: OpenAI `image_url` content parts (base64 data URIs, several per request),
  GPU and CPU backends; image requests bypass the batched step.

**Unsloth / GGUF format features**
- Split GGUFs (`model-00001-of-00003.gguf`) open from any shard, all shards mapped.
- `--mtp-model` and automatic `MTP/mtp-*.gguf` sidecars (Unsloth's small quants ship the
  NextN layer separately); `general.alignment` honoured.
- `general.sampling.*` model defaults (temp / top_k / top_p / min_p / penalties) used for
  flags the command line does not set (llama.cpp precedence).
- `-ot` / `--override-tensor <regex>=CPU|CUDA0` (repeatable) for routed-expert placement.
- Native CPU kernels for IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS /
  IQ4_NL (exact int8 codes, AVX2 decode), dense and host-expert paths: 1/4–1/2 the RAM of the
  old widen-to-Q8_0 load (`INX_IQ_WIDEN=1` keeps that).

**Constrained decoding**
- GBNF grammars (`--grammar`, `--grammar-file`, `guided_grammar`, llama-server `grammar`).
- Full JSON Schema (`-j`, `--guided-json`, `response_format`, `json_schema`): properties,
  required, enum/const, `$ref` incl. recursion, anyOf/oneOf/allOf, arrays, string
  pattern/format/length — compiled to GBNF.
- Regex (`--guided-regex`, `guided_regex`) compiled to GBNF. All on GPU and CPU, incl.
  CPU `serve --parallel`.

**Speculative decoding**
- `--spec-type ngram-map-k | ngram-map-k4v | ngram-mod | ngram-cache` drafters (CPU + GPU).
- CPU speculation: `--spec-type draft-mtp / ngram-simple`, `--mtp-depth`,
  `--spec-draft-n-max`.

**CPU backend**
- `serve --parallel N` with batched decode across requests (dense, DeltaNet hybrids, MoE).
- Host-RAM prompt cache `--cache-ram N` (default 8192 MiB, llama.cpp `-cram`): a prompt that
  returns after unrelated requests reuses its KV (2.3k-token prompt 6.7 s -> 28 ms), also
  under `--parallel`.
- `-c` enforced; `--context-shift` + `--keep` (re-rotated keys, exact against a fresh
  prefill at layer 0).
- OpusEdge ghost tier (per-channel int4 keys), EB-AR, CAL on the CPU; stream perplexity with
  a KV policy. PPL at 90 % eviction: evict 42.1 -> heavy+ghost 28.5 (full 26.4).
- Qwen3.5-MoE (Ornith-35B) on the CPU; quantized KV (`-ctk/-ctv`); `--inx-prof` timing.

**Serving**
- `--api-key` enforced (`Authorization: Bearer` / `x-api-key`; `/health` open).
- `model` optional in requests, as llama-server.

**Tooling**
- `scripts/flag_audit.py`: runs every `run/bench/serve` flag on GPU and CPU against a no-flag
  baseline (catches flags that do nothing).
- `scripts/gguf_testfiles.py`: split / MTP-sidecar / metadata variants of any GGUF for tests.

### Changed
- README rewritten around why / where inx is faster (machine, models, llama.cpp build) and how
  to make inference faster; long sections moved to `docs/` (PERFORMANCE, CPU_BACKEND,
  SERVING, DISTRIBUTED, QUANTIZATION, ARCHITECTURES, PORTING, UAIA, FASTER_INFERENCE).
- GPU prefill: int8 tensor-core GEMM for every format (D4 epilogues, split-K), FA2 attention
  for head_dim 64/128, Gated-DeltaNet WY chunk scan on 3xBF16; MoE prefill in 4096-token
  chunks (Ornith 6.9k-token prompt 3.2 s vs llama.cpp 3.9 s).
- GPU decode: direct-load dp4a GEMV for word-decodable formats (up to 16 columns), GQA decode
  attention, shared-expert overlap with host experts.
- `serve --parallel` batched decode for every model stack, up to 64 streams on hybrids
  (Qwen3.5-0.8B: 2,453 tok/s at 64 streams vs llama-server 1,108).

### Fixed
- Bool flags: `--flag=false` turned switches on (presence checks) across ~70 readers.
- `--no-bias`, `--rope-interleaved`, `--rope-scale` / `--rope-freq-scale` (models without a
  scaling type) did nothing.
- GPU greedy decoding ignored `--repeat-penalty` / presence / frequency penalties.
- CPU ignored `--kv-q4/--kv-q8`, `--template`, `--in-prefix/--in-suffix`; CPU perplexity
  never applied a KV policy.
- `--paged-shuffle=true` never matched.

## Older releases

- [v0.2.4](docs/releases/v0.2.4.md) · [v0.2.3](docs/releases/v0.2.3.md) · [v0.2.2](docs/releases/v0.2.2.md) ·
  [v0.2.1](docs/releases/v0.2.1.md) · [v0.2.0](docs/releases/v0.2.0.md)
