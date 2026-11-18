# APEX H1, measured on the real checkpoint

APEX is a *training* proposal, so nothing in it can be applied to a shipped
checkpoint without fine-tuning. What **can** be measured without training is its
load-bearing hypothesis — H1, §11 — and the quantity `ρ` from §5.3. Both are pure
linear algebra on the existing weights, so there is no excuse for guessing.

    ./target/release/examples/apex <model.gguf> 8 9 0 ffn_down_exps

It decodes two expert slabs to `f32` (640x2560), forms the residual
`R = W_{l2,e} - W_{l1,e}`, and runs power iteration with deflation to get the
singular spectrum of `R`. Rank-`r` residual capacity is only useful if that
spectrum decays — that decay is exactly what `r_{l,e}` in §3.3 purchases.

## H1 — cross-layer redundancy

| pair | cos(W_a, W_b) | ‖W_b − W_a‖ / ‖W_b‖ | residual energy at rank 1 / 8 / 16 |
|---|---|---|---|
| 8 → 9   | **0.0017** | **1.42** | 0.6 % / 4.7 % / 9.1 % |
| 30 → 31 | **0.0004** | **1.40** | 0.7 % / 4.9 % / 9.4 % |
| 8 → 20  | **−0.0002** | **1.43** | 0.6 % / 4.6 % / 8.9 % |
| 8 → 46  | **0.0004** | **1.37** | 0.7 % / 5.0 % / 9.6 % |

Three things are worth separating:

1. **The shared part is zero.** Cosine similarity between the same expert in two
   different layers is `0.0004–0.0017`, i.e. indistinguishable from two
   independent random matrices of this size. There is no shared transformation to
   put in a bank. §3.2's `a(l,e)` has nothing to assign to.
2. **The residual is bigger than the target.** `‖W_b − W_a‖ / ‖W_b‖ = 1.37–1.43`,
   so the residual carries ~2x the energy of the matrix it is supposed to
   correct (printed: total residual energy 1.87–2.06 of `‖W_b‖²`). §3.3's
   `W = E_a + UV^T` requires `UV^T` to be a *small* correction; here `E_a` is not
   an approximation of `W_{l,e}` at all — it is an independent random matrix.
3. **The spectrum is flat.** Singular values from r1 to r16 fall only to
   0.86–0.95 of σ_max, and rank-16 captures 9 % of the residual energy. A
   low-rank residual only pays when the spectrum decays fast; a flat spectrum
   means the required rank is essentially full.

## What that does to §5.3

`ρ = 1 − P_APEX/P_baseline` with `P_baseline = L·E·d_in·d_out` and
`P_APEX = E·d_in·d_out + Σ r_{l,e}(d_in+d_out)`.

To reach *any* useful quality bar the residual has to keep the part of `W_{l,e}`
that `E_a` does not explain, and from the numbers above it explains **none** of
it. In the limit where the residual must carry the whole matrix,
`r = d_in(d_out)/(d_in+d_out) = 512` for `640×2560`, and

    P_APEX/P_baseline -> (E·d² + 48·E·d²) / (48·E·d²) ≈ 1.02

i.e. **ρ ≈ 0, and negative after the bank's own storage.** Even the most
generous reading — pretend the bank is free and residuals only need rank 16 —
gives rank-16 residuals at 9 % captured energy, which is not a model any
quality-preserving check would accept.

## Why this is not a surprise, and not a defect of the paper

Nobody trained this checkpoint to have cross-layer shared experts. APEX §7
Stage 4 exists precisely to *train* the sharing into the model. The measurement
above says what everyone should expect from a checkpoint that was not trained
that way: independent experts per layer, cosine ≈ 0.

So the honest status of APEX on this artifact:

- **H1 fails by measurement on an untrained checkpoint** (cos ≈ 0.0004–0.0017,
  residual energy 1.87–2.06 × the target).
- **`ρ ≈ 0`** for any untrained-sharing variant, so §5.3's storage promise
  cannot be realised by post-processing. There is no "APEX conversion" for a
  GGUF, and this measurement is why.
- **To test APEX honestly requires §7's training run** (Stages 2–5): clustering
  experts by *functional* similarity on a calibration set, initialising a bank,
  then joint optimisation. That needs compute, data, and a training framework,
  none of which are present here, and it produces a *different model*, not a
  smaller copy of this one.
- §12.1 names this exact failure ("if unrelated layer transformations are forced
  to use the same shared expert, the model may lose representational capacity")
  and §12.6 warns the novelty is in the joint allocation, not in the individual
  pieces.

## What actually helps this box

The profile says where the time goes, and it is not the kernel:

| stage | ms/token | share |
|---|---|---|
| **cpu_experts** | **138–148** | **86 %** |
| sync + d2h | 16.3–17.2 | 10 % |
| gpu attention + shared expert | 5.8–6.0 | 3.6 % |
| hc_mix | 0.8 | 0.5 % |

Disk reads during decode: **34 MB/token** — so this is not I/O starvation. It is
the cold `mmap` fault path over a routed set of **42.3 GB against 29 GB of RAM**:
every token re-faults ~955 MB at ~6.7 GB/s, which is 143 ms. The warm LRU path
was measured at 0.06–0.11 ms/layer instead of ~3 ms.

So the arithmetic that matters is bytes per token, not GB/s of a kernel:

    tok/s ≈ 1 / (per_token_bytes / 6.7 GB/s)

Two levers, in order of certainty:

1. **Shrink the routed set until it fits in RAM.** At ~2.25 bpw everywhere the
   routed set is ~29 GB instead of 42.3 GB and stops being re-faulted. The Q2_0
   kernel written alongside this document (7.40 GB/s vs IQ4_NL's 5.42, 26.3 vs
   9.6 G weights/s, byte-exact against the scalar decoder) is what makes 2.25 bpw
   viable — 28 tensors of this pack are already Q2_0 and previously ran through
   the *generic* decoder at ~2 GB/s.
2. **Hold everything else still.** The kernel-side work is done; it is worth
   ~3 % until the working set changes, which is why the Q2_0 dispatch moved
   decode from 5.9 to 6.1 tok/s and not more.

APEX would be lever 1 with a bigger factor — if H1 held. It does not, on this
checkpoint, by four orders of magnitude on the cosine.
