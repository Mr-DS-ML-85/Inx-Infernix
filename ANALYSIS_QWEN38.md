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
