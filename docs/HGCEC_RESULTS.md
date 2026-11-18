# HGCEC — implemented end to end, then judged

`crates/infernix-hgcec` is the paper's architecture, complete and running:
symbolization (§3.2), interaction graph with measured reference selection (§3.3,
§6.3), unary + pairwise Hamiltonian energies (§4), deterministic integer
probability tables (§5.2), byte-wise rANS (§5.3), the tiled container with a
CRC per stream (§9), and byte-exact reconstruction (§7.2). Nothing here is
estimated from a histogram: every number comes from encoding, decoding and
rebuilding the real bytes.

    ./target/release/hgcec bench <model.gguf> --only blk.0.ffn_down_exps --experts 3

## Results (real Flash-Next tensors, 3 expert slabs each)

| tensor | format | raw | HGCEC total | ratio | zstd -22 | HGCEC vs zstd | byte-exact |
|---|---|---|---|---|---|---|---|
| `blk.0.ffn_down_exps` | IQ4_NL 4.50 bpw | 471.86 MB | 448.42 MB | **1.0523x** | 1.0206x | **+3.01 %** | YES |
| `blk.3.ffn_gate_exps` | IQ2_S 2.56 bpw | 268.70 MB | 260.61 MB | **1.0310x** | 1.0000x | **+3.01 %** | YES |

Throughput: **encode 157 MB/s, decode 89 MB/s** (single thread) — **191x slower**
than the in-tree AVX-512 IQ2_XXS/IQ4_NL row kernel it would have to feed.

## Where the 3 % actually comes from

Not from the Hamiltonian. From §3.2 — splitting the block into the fields it
really stores:

| field | alphabet | entropy (bits) |
|---|---|---|
| `lo` / `hi` nibbles | 16 | 3.907 |
| `scale.lo` (f16 low byte) | 256 | 7.998 |
| **`scale.hi` (f16 high byte)** | 256 | **3.625** |
| **`d.hi` (IQ2_S f16 high byte)** | 256 | **1.990** |
| `sc.lo` / `sc.hi` (4-bit sub-scales) | 16 | 3.423 |
| `sign` masks | 256 | 8.000 |
| `grid.qs` | 256 | 7.851 |

The f16 high bytes are worth 2.0–3.6 bits against 8, and a byte-oriented coder
can never find that because they sit next to a uniform low byte. 4.4 bits saved
per 18-byte IQ4_NL block = **3.0 %** — the entire gain.

## What the Hamiltonian contributes

The pairwise interaction was selected by the bench's own objective in almost
every field, and then:

| | measured |
|---|---|
| `scale.lo`: unary → pairwise | 7.998 → 7.992 bits/symbol (ΔH = 0.006) |
| saving on the tensor | ≈ 0.03 % (≈ 140 KB) |
| cost of the 256x256 table | 131 KB per field, 528 KB per tensor |
| net | **≈ zero, sign arbitrary** |

Shared tables do not rescue it: 0.006 bits/symbol over the whole routed set is
~0.02 % of 74.75 GB, i.e. ~15 MB, for a model whose parameters are no smaller.
This is the same verdict as `HGCEC_PHASE1.md`, reached by building the thing
instead of by estimating: cross-expert / cross-layer MI is 0.005–0.029
bits/symbol, and the paper's §8.1 test ("the model must be smaller overall, not
merely achieve lower symbol cross-entropy") is failed by two orders of magnitude.

## Two bugs that would have produced a false answer

1. **Conditional vs joint entropy.** The first run summed the entropy of the
   joint (context, symbol) counts, which is `H(X,C) = H(C) + H(X|C)`. For 16
   uniform position contexts that is `+4 bits/symbol`, and it made *every*
   interaction look worse than a unary model (2x the unary value). Every model
   choice in that run was inverted, in the direction that would have "proved"
   interactions are useless for the wrong reason.
2. **Block alignment.** Splitting a tensor into equal slabs left a 6-byte
   remainder that no field covered, so the rebuild failed. The fix is a `tail`
   field; the general lesson is the paper's own §3.2: symbolization must be
   reversible for *every* byte, including the ones no block format describes.

## Verdict on the paper

- **Right, and productively so:** §3.2 (`"it must not assume that every
  quantization format is simply a sequence of independent four-bit integers"`).
  Following that rule alone beats the best general-purpose coder by 3.0 % on
  already-quantized weights, which MAQ's LZMA/LZ4/zstd engine could not do.
- **Wrong in its headline claim:** a learned Hamiltonian interaction model does
  not materially improve the probability model on quantized LLM weights. Measured
  ΔH is 0.006 bits/symbol and the table that encodes it costs what it saves. The
  paper's own §12.3/§12.4 anticipated this; the Phase-1 numbers and this
  implementation now confirm it quantitatively.
- **Wrong for inference:** 89 MB/s decode against 17 GB/s kernel bandwidth is a
  191x regression on the only path that matters (per-token expert streaming). It
  is fine for storage or prefill-time decompression, not for decode.

Net: HGCEC-as-specified is worth **~1.03–1.05x** here, of which the Hamiltonian
contributes ~0.000x. As a *lossless storage* layer that is not nothing — 74.75 GB
→ ~72.5 GB — but it is three orders of magnitude away from what the paper hopes
for, and it cannot be used while decoding tokens.
