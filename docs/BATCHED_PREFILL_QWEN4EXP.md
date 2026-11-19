# Batched prefill for `qwen4exp` (Qwen3.8-Flash-Next): what is missing

Status: **steps 1–2 done, bit-exact on real weights**.
Step 1: the three batched kernels, verified by
`cargo test --release --features cuda -p infernix-tensor --test hc_batch -- --ignored`
(max diff 0e0). Step 2: `q4_hc_mix_batch` (batched `q4_hc_mix`, GEMVs via
`ncols_gemm` over the shared Q8_1 scratch) verified by the `INX_HC_SELFTEST=1`
oracle inside the per-token path — at `n_tok = 1` it must equal the batch-1 mix,
and it does, max abs diff **0.000e0** on real weights for every layer. Steps 3–5
(chunk integration, PLE, flipping the eligibility gate) are still open. This file is the spec, so the work can be picked up
without re-deriving the architecture. Every number below is measured on the RTX
4060 8 GB + Ryzen 7 7700 box with the `UD-IQ2_XS-Fast` pack, 477-token prompt,
`-n 1`, `--gpu-expert --defer-misses --kv-type int4` + the `ffn_down` Q2_0 overlay.

## The problem, measured

| what | number |
|---|---|
| prefill, 477 tokens | 53.3 s = **9.0 tok/s** |
| prefill, ~2 900 tokens | 331.8 s ≈ 8.7 tok/s |
| decode, same flags | 104 ms/token ≈ **10 tok/s** |
| prefill vs decode | **the same speed** — prefill is the decode loop run N times |

Ruled out by measurement (do not re-investigate):

- **KV type.** `--kv-type f16` is *slower* at 477 tokens (57.2 s vs 53.3 s), so
  the int4 attention kernel is not the prefill bottleneck.
- **Expert pool size.** `--prefill-chunk 4096/1024/512` gives a 2126/2524/2518 MB
  pool and 59.4/63.2/62.5 % hit; prefill and decode stay flat.
- **RAM cache.** `--expert-ram-mb` is a loss at every budget (see `ram_expert.rs`).
- **`--overlay` / `--tail-skip`.** Worth 1–2 % to prefill, not a multiplier.

Per-token cost breakdown at 477 tokens (`INX_PROF=1`), 48 trunk layers:
`moe=19 ms`, `gpu_attn+shexp+other=58–72 ms`, total ~105 ms. That 58–72 ms is 48
layers × ~1.4 ms of **weight reads** (GDN `wqkv`, attention projections, 2×
hyper-connection low-rank mixes, shared expert, router). At batch 1 those bytes
must be read per token; at batch N they are read once for N tokens. That is the
whole 20–50× that batching would buy — the arithmetic is not the problem.

## Why the existing batched path refuses this model

`qwen35_prefill_reject_reason()` (`llama_cuda.rs:9988`) returns on the first
line:

```rust
if d.hc > 0 { return Some("qwen4exp hyper-connection path is per-token only".into()); }
```

Everything else in the chunked path (`llama_cuda.rs:11400–11900`, per-weight
`ncols_gemm` over a whole chunk) already handles GDN, standard attention, the
shared expert and routed MoE. **Hyper-connections are the only gap.** The
residual is not one vector: it is `hc = 4` streams of `n_embd = 2560`, and every
sub-block reads a gated low-rank mixture of all four and scatters its output back
into all four.

Per-token reference math (`q4_hc_mix`, `llama_cuda.rs:12453`):

```
xn     = hc_norm(res, hc, eps)                        # hc streams -> n_embd
lo     = silu(down @ xn / hc)                         # n_embd -> 320 (hc_lr)
gate   = up @ lo                                      # 320 -> hc*n_embd
inject = inject_w @ xn                                # optional, n_embd -> n_embd
out    = hc_mix(xn, gate, hc)                         # gated combination, n_embd
   ... sub-block runs on `out`, writes `blk` ...
res   += hc_combine(blk)                              # scatter back into hc streams
```

## What has to be built

Four batched kernels plus glue. Each already exists in a batch-1 form, so this
is a port of the same arithmetic over an N-token axis, not new math:

1. `hc_norm_batch_f32` — `[N][hc][n_embd]` → `[N][n_embd]`, one block per token.
2. `hc_mix_batch_f32` — the gated combination over `[N][hc][n_embd]` with the
   `gate` output of the `320 -> hc*n_embd` projection.
3. `hc_combine_batch_f32` — scatter `[N][n_embd]` block outputs back into
   `[N][hc][n_embd]` with the learned mixing weights.
4. `ple_step_batch` — the PLE block on layer 2 only: host gather of 16 rows per
   token into one `[N][16*160]` staging buffer, batched GEMV for
   `ple_key`/`ple_value`, the per-head dilated conv over the chunk, then the
   same `res += gated + conv`.

The three GEMVs inside the mix (`down`, `up`, `inject`) need **no new kernel**:
`ncols_gemm` already runs a quantized weight against N activation columns, which
is exactly `W @ Xᵀ` for a chunk.

Scratch and VRAM, chunk = N tokens, `hc = 4`, `n_embd = 2560`:

| buffer | bytes |
|---|---|
| `res` streams `N·hc·n_embd·4` | 160 KB × N (4096 → 656 MB) |
| `xn`, `blk`, `out` `N·n_embd·4` | 40 KB × N (4096 → 168 MB) |
| `lo` `N·320·4` | 5 KB × N |
| `gate` `N·hc·n_embd·4` | 160 KB × N |

So a **chunk of 512–1024 tokens** (81–162 MB for the streams) is what fits
beside the ~2.5 GB expert pool on an 8 GB card; 4096 does not. Small chunks are
fine — the win comes from amortising the weight reads over ≥512 tokens, not from
one huge launch. Expected: 512-token chunks at ~5× the amortisation of today's
batch 1, i.e. **prefill 9 → 40–60 tok/s**, with 2 900-token prompts dropping from
5.5 minutes to well under a minute.

## Integration order (each step independently testable)

1. ~~`hc_norm_batch_f32` + `hc_mix_batch_f32` + `hc_combine_batch_f32`, with a
   unit test that batch-1 output equals the existing per-token kernels.~~
   Done: kernels are in `QWEN4EXP_OPS_KERNEL`, wrappers are
   `gpu_hc_{norm,mix,combine}_batch`, and the test reports max diff **0e0** on
   all three (bit-exact, `n_tok=5 hc=4 n_embd=1024`).
2. ~~Batched `q4_hc_mix` = (1) + three `ncols_gemm` calls. Test: N=4 chunk vs
   four batch-1 calls.~~ Done: `q4_hc_mix_batch` in `llama_cuda.rs`, verified by
   the `INX_HC_SELFTEST=1` runtime oracle (n_tok=1 must equal `q4_hc_mix`, max
   abs diff 0.000e0 on real weights). The GEMV->`ncols_gemm` swap plus the Q8_1
   scratch packing is exactly the risky part this oracle exercises.
3. Attention/GDN trunk in the chunk path driven by the batched mix, still
   per-token PLE (PLE runs on one layer; keep the host gather per token and it
   costs 1/48 of the trunk).
4. Batched PLE if it shows up in the profile.
5. Flip `qwen35_prefill_reject_reason()` to allow `hc > 0`, and only then
   `--parallel` becomes possible too (`batch_decode_reject_reasons` shares it).

Verification that matters: the same 477-token prompt must produce the same first
token as the per-token path (with `--temp 0`) and prefill must be timed against
the 53.3 s / 9.0 tok/s baseline above, interleaved A/B/A.

## Step 3 in detail (the remaining work, as located in the code)

The chunk trunk at `llama_cuda.rs:11376–11900` already has the shape hc needs: a
super-chunk residual `sup.hidden` [`m`][`n_embd`] paged into `b.hidden` `width`
columns at a time, and per layer `[A] norm -> projections -> sub-block -> add`.
Hyper-connections only change three things, all inside that loop:

1. **Residual storage.** `sup.hidden` (`[m][n_embd]`) becomes `sup.res`
   (`[m][hc][n_embd]`); at `m = 512, hc = 4, n_embd = 2560` that is 20.5 MB.
   Init is `hc` copies of the embedding row, exactly as the per-token path does
   (`q4 res init`, `llama_cuda.rs:12622`).
2. **Per sub-chunk, before `[A]`.** Replace the `sup.res -> b.hidden` copy with
   `q4_hc_mix_batch(n, n_embd, hc, eps, norm, down, up, res_slice, xn, lo, gate,
   &mut b.hidden, il)`. The mix output **is** the sub-block input, so `[A]`'s
   `gpu_rms_norm_rows_v(b.hidden -> b.norm)` must be replaced by a plain copy
   (`b.norm = mix_out`), and `b.hidden` zeroed afterwards — that turns the
   existing `b.hidden += sublayer(...)` accumulation into `b.blk`, the same trick
   the per-token path uses by repointing `hidden_ptr` at `hs.blk`.
3. **Per sub-chunk, after the sub-block.**
   `inject = ncols_gemm(layer.hc.*_inject, xn)` -> `[n][hc]`, then
   `gpu_hc_combine_batch(res_slice, b.blk, inject, n, n_embd, hc)`.

New batch buffers next to `b.norm` in `Qwen35Batch`: `xn`, `gate` [`width`][`hc·n_embd`],
`lo` [`width`][`hc_lr`], `inject` [`width`][`hc`] — at `width = 128` that is 5.2 MB,
1.6 MB and 0.5 KB. The FFN sub-block repeats 2–3 with the `ffn_*` triple.

**PLE (layer 2 only)** stays per token for now: stage `res[t]` into `hs.res`, run
`q4_ple_step`, copy back. One layer out of 48, so the copy cost is invisible next
to the trunk, and it avoids porting the dilated causal conv to a batch axis.

Gate for trying it without risking the default path: `INX_HC_PREFILL=1` in
`qwen35_prefill_reject_reason()`, so an incorrect chunk computes wrong logits but
the shipped path is untouched until first-token equality is proven against the
per-token path. Raise `width` only after that check passes at width 128.

## The same four flags on a model without hyper-connections

Measured on `Qwen3.5-0.8B.Q4_K_M` (517 MB, arch `qwen35`, built-in NextN head
`blk.24.nextn.*`) — the family where `qwen35_prefill_reject_reason()` returns
`None`, i.e. where these flags are supposed to work. Same `inx` binary, same box.

| flag | command | measured |
|---|---|---|
| baseline | `run -n 32` | **304 tok/s** decode |
| batched prefill | `serve` + 3 000-token prompt | 0.32 s ⇒ ~9 400 tok/s prefill |
| `--parallel 4` | 4 × 96-token requests, concurrent | all 4 in **0.54 s** |
| `--parallel 1` | same 4 requests | 0.33 / 0.63 / 0.93 / **1.24 s** (serialized) |
| ⇒ batched decode | | **2.3× aggregate throughput**, +64% per-request latency |
| `--parallel-prefill-chunk 0 vs 128` | 3 000-token prompt + a short one concurrently | short request 0.118 s vs 0.115 s |
| MTP `--mtp-shared --mtp-gpu --mtp-depth 3` | `run -n 256` | 225.3 tok/s, **accepted=11** |
| MTP depth 1 | same | 282.0 tok/s |
| no MTP | same | 258.7 / 304.0 tok/s |

Two conclusions worth keeping:

1. **The flags are not broken — they are gated.** `--parallel`,
   `--parallel-prefill-chunk`, `--prefill-cpu-share` and the batched MoE prefill
   all hang off the batched forward. On `qwen35` they do exactly what the help
   text promises. On `qwen4exp` the `hc > 0` early return makes all four inert,
   which is why the model shows none of these numbers.
2. **MTP is a latency lever, not a throughput lever**, and it needs a slow
   enough model to pay for itself: at 304 tok/s the drafter's extra forward
   passes cost 13–26% (225–282 vs 259–304 tok/s) even while accepting drafts
   (`accepted=11`). The payoff regime is a model whose decode is tens of tok/s,
   which is exactly `qwen4exp` — where the drafter currently needs its own
   batched path too.
