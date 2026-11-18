# QFUSE — implemented and ablated on real weights

`hgcec bench --qfuse` now runs the paper's §4 and §5.2 machinery: reversible
modular unmixing (cross-field, cross-block, cross-expert) and bitplane
representation, each selected per field by measured cost, with the inverse
applied before byte comparison. Every field of every slab is tried; nothing is
estimated. Baseline column is the paper's own §10.5 item 1 ("field separation
only").

    ./target/release/hgcec bench <model.gguf> --only blk.0.ffn_down_exps --experts 3 --qfuse

## §10.5 ablation, all 33 fields, bits/symbol

**IQ4_NL (`blk.0.ffn_down_exps`, 4.50 bpw)**

| field | identity | delta1 | xor1 | deltaP16 | deltaRef | result |
|---|---|---|---|---|---|---|
| `lo` nibbles | **3.907** | 3.993 | 3.991 | 3.995 | 3.995 | identity |
| `hi` nibbles | **3.907** | 3.993 | 3.991 | 3.995 | 3.995 | identity |
| `scale.lo` | **7.998** | 8.000 | 8.000 | 8.000 | 8.000 | identity |
| `scale.hi` | **3.625** | 3.876 | 3.969 | 3.876 | 4.144 | identity |

**IQ2_S (`blk.3.ffn_gate_exps`, 2.56 bpw)**

| field | identity | delta1 | xor1 | deltaP | deltaRef | result |
|---|---|---|---|---|---|---|
| `grid.qs` | **7.852** | 7.999 | 7.999 | 7.999 | 7.999 | identity |
| `sign` | **8.000** | 8.000 | 8.000 | 8.000 | 8.000 | identity |
| `grid.qh` | **7.689** | 7.992 | 7.984 | 7.991 | 7.992 | identity |
| `sc.lo` / `sc.hi` | **3.423** | 3.811 | 3.833 | 3.881 | 3.886 | identity |
| `d.lo` | **7.993** | 8.000 | 8.000 | 8.000 | 8.000 | identity |
| `d.hi` | **2.001** | 2.450 | 2.314 | 2.508 | 2.536 | identity |

**Identity wins all 33/33 fields. Mean residual gain 0.000 bits/symbol.** The
worst transform is exactly the paper's flagship one, cross-expert `deltaRef`:
`d.hi` 2.001 → 2.536 bits (+27 %), `scale.hi` 3.625 → 4.144 (+14 %).

**§5.2 bitplanes, same streams**

| field | symbols | bitplanes | Δ |
|---|---|---|---|
| `d.hi` (IQ2_S) | 2.001 | 3.045 | **+1.044** |
| `sc.lo` / `sc.hi` | 3.423 | 3.785 | **+0.362** |
| `grid.qs` | 7.852 | 7.975 | +0.123 |
| `lo` / `hi` nibbles | 3.907 | 3.998 | +0.090 |
| `sign`, `d.lo`, `scale.lo` | 8.000 | 8.000 | 0.000 |

Bitplanes are never better here and are up to 52 % worse. This is not an
implementation artefact: for any source, `Σ_j H(bit_j) ≥ H(symbol)`, because the
marginal bit entropies ignore the joint. §5.2 can only help a *byte-oriented*
coder, and after §3.3 separation there is no such coder left to help.

## Why the unmixing fails, mechanistically

The transforms in §4 are bijections, so they cannot destroy information — they
can only move entropy into the joint. Prediction pays when `H(X) ≪ log₂ A` *and*
the predictor has information about `X`. Both conditions fail:

- Every high-entropy field is already at its alphabet bound: `sign` 8.000/8,
  `d.lo` 7.993/8, `scale.lo` 7.998/8, nibbles 3.9/4. These are uniform, i.e.
  independent — the modular difference of two independent uniforms is uniform.
  Quantization maps a continuous weight distribution onto a fixed grid, which is
  what drives symbols to maximum entropy in the first place.
- The one structured field (`scale.hi` 3.625/8, `d.hi` 2.001/8) holds its
  structure in the **marginal**, not in the transitions. Differencing it mixes a
  smooth f16 exponent into a modulo-256 difference and *adds* variance.

This is why §12.1 of the paper ("Limited Source Entropy") is the binding
constraint, not §12.2. The measurement in `HGCEC_PHASE1.md` predicted exactly
this: cross-expert MI 0.005–0.029 bits/symbol, tables 180× the saving.

## §6 fused execution: already achieved, and not by a compressor

Measured decode rates for the residual representation: **79–92 MB/s** single
thread against the in-tree **17 GB/s** AVX-512 row kernel — **184–215x** below.

More importantly, §6.1's premise ("avoid materializing the complete reconstructed
weight tensor") does not apply to this runtime. `iq2xxs_row_dot_avx512` and
`iq4nl_row_dot_avx512` already decode codebook indices, sign masks and nibbles
*inside* the GEMV loop and never write an `f32` weight anywhere — the packed IQ
format is the fused representation. QFUSE's fused execution has nothing to add
on top of that, and replacing the IQ decoder with rANS inside the kernel would
cost the 184× above. The one part of the paper that is architecturally right is
already shipped in Infernix, because it is what quantization *is*.

## Verdict

| QFUSE component | §10.5 measurement | verdict |
|---|---|---|
| §3.3 field separation | 1.0523x (IQ4_NL), 1.0310x (IQ2_S), **+3.01 % over zstd -22** | **works** |
| §4 reversible unmixing | 0.000 bits/symbol; identify beats all predictors in 33/33 fields | **fails** |
| §5.2 bitplane | 0.000 to +1.044 bits/symbol vs direct coding | **fails** |
| §5.3 entropy coding | 79–92 MB/s | storage only, not inference |
| §6 fused execution | IQ kernels already do this at 17 GB/s | **already done** |
| §8 byte-exactness | verified YES on both formats | **holds** |

The total stands at ~1.03–1.05x, and 100 % of it is the field split of §3.3 —
the same conclusion as `HGCEC_RESULTS.md`, reached through a completely
different mechanism (prediction residuals instead of conditional energy). Two
independent frameworks, one shared cause: the fields are near-uniform because
quantization already removed the redundancy, and the only redundancy left is in
the marginal distribution of the format's metadata bytes.

Practical consequence for this model: 45.95 GB → ~44.6 GB, not 16–20 GB. To go
below that the answer is not a better lossless coder, it is fewer bits per
weight (`QFmt::IQ2_32`, the 32-wide 2-bit block for `ffn_down` where `ne0 = 640`).
