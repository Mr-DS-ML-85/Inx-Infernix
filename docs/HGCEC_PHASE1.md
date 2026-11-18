# HGCEC — Phase 1 measurement on Qwen3.8-Flash-Next

The paper's §10 Phase 1 says, verbatim: *"No Hamiltonian model should be trained
until the existence of useful dependencies has been measured."* This file is that
measurement. All numbers are measured on the real pack
(`kaban-baku__Qwen3.8-Flash-Next-UD-IQ2_XS-Fast`, 74.75 GB), on the exact stored
bytes, with the plug-in estimator bias corrected (`(kx-1)(ky-1) / 2N ln2`).

## 1. Unary floor — what a field-aware coder could reach on its own

Sub-byte fields are the point of the paper's §3.2, so each field stream was
extracted rather than treating the bytes as opaque.

### IQ4_NL (`ffn_down_exps`, 640x2560x512, 18 B / 32 weights = **4.50 bpw**)

| stream | entropy |
|---|---|
| nibble, flat (alphabet 16) | **3.913 bits** (vs 4.0 available) |
| nibble, per-position (32 positions) | 3.836 bits mean (2.216 … 3.996) |
| packed byte (alphabet 256) | 7.804 bits (vs 8.0) |
| scale `d`, 16 bits per block | 14.691 bits |

Per 32 weights: 144 bits today, **140.8 bits** field-aware floor → **1.023x**
(1.05x if each of the 32 nibble positions gets its own model).

### IQ2_S (`ffn_gate_exps`, 2560x640x512, 82 B / 256 weights = **2.5625 bpw**)

| stream | entropy |
|---|---|
| grid index (10-bit, qs byte + 2 qh bits) | 9.828 bits |
| sign mask (8-bit) | 7.963 bits |
| sub-scale nibble | 3.934 bits |
| `d`, 16 bits per block | 12.446 bits |

Per 256 weights: 656 bits today, **644.7 bits** field-aware floor → **1.018x**.

## 2. Interaction terms — the paper's actual hypothesis

Net mutual information after bias correction (`0.0001–0.0005` bits of correction
per the sample sizes used, so these are not small-sample artifacts):

| interaction | stream | net MI | share of that stream's entropy |
|---|---|---|---|
| cross-expert, same layer (expert 0 vs 1) | IQ2_S qs | **+0.0271 bits** | 0.34 % |
| cross-layer (blk.3 vs blk.4, expert 0) | IQ2_S qs | **+0.0286 bits** | 0.36 % |
| cross-expert, same layer | IQ4_NL nibbles | **+0.0225 bits** | 0.57 % |
| cross-expert, same layer | type-42 bytes | **+0.0049 bits** | 0.06 % |
| local, adjacent symbol | IQ2_S qs | +0.0402 bits | 0.51 % |
| local, adjacent symbol | IQ4_NL nibbles | +0.0011 bits | 0.03 % |

A first pass reported **2.32 bits** of cross-expert MI on the 1024-symbol grid
index; that was the plug-in bias of a 1024x1024 histogram built from 200k
samples (`bias = 3.69 bits`), i.e. entirely artifact. Any HGCEC prototype must
correct for this or it will "discover" interactions that are not there — this is
the single easiest way to fool yourself in Phase 1.

## 3. Does the Hamiltonian pay for itself (§8.1 / §8.2)?

Take the best case, `ffn_gate_exps` (268.7 MB) with one shared 256x256 pairwise
table for all 512 experts:

- qs bytes are 39 % of the tensor; 0.34 % of those bytes = **0.36 MB saved**.
- one shared table: 65,536 x 2 B = **128 KB to store** (plus per-tensor reference
  index). Ratio ≈ 2.8x in favour.
- one table *per expert*: 512 x 128 KB = **65 MB stored** — the model is 180x
  larger than what it saves. Storing an independent Hamiltonian per expert is a
  guaranteed loss; only shared, sparse terms can be positive, and the ceiling on
  the whole pack is ≈ 0.3 % (≈ 0.25 GB of 74.75 GB).

## 4. Relation to what MAQ already measured

`7Z_MAQ_RESULTS.md` measured `zstd -22 --long=27` at 1.0204x on IQ4_NL and
1.0000x on IQ2_S. The unary floor here is 1.023x and 1.018x — the *same*
headroom, because zstd's FSE stage is already an entropy coder and the packed
byte (7.804 bits) is in fact a *better* context than treating the two nibbles
independently (2 x 3.913 = 7.826 bits). So field-aware unary coding adds nothing
on top of MAQ's existing codec; the only remaining delta is the ≤0.5 %
interaction term, which §3 above shows does not pay for its own parameters on
per-expert models and is marginal even when shared.

## 5. Verdict

On an already IQ-quantized pack, HGCEC as specified lands at **1.02–1.04x**, and
essentially all of that is the unary/field effect a byte entropy coder already
captures. The interaction graph — the paper's actual contribution — is worth
**0.06–0.57 %** of the streams it touches, i.e. ≈0.3 % of the model.

This is exactly the paper's §12.4 caveat ("if the source is already close to its
achievable entropy, only small additional savings may remain") and §12.3 ("weak
cross-tensor dependencies"), now with numbers instead of expectation. It does
*not* argue against HGCEC at bf16/fp16, where the measured headroom is
1.30–1.50x (this repo's own `q35-0.8b-BF16` → `.maq` measured **1.302x**): the
machinery is worth building *before* quantization, not after it.

Per the paper's own Phase 1 gate, no Hamiltonian training is warranted for this
input.
