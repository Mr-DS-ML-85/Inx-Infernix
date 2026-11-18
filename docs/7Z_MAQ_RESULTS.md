# 7z-MAQ — measured results on Qwen3.8-Flash-Next

Implements Phases I–III of the 7z-MAQ proposal (`crates/infernix-maq`): container,
per-block codec engine, selective decoder. The two design decisions the proposal
insists on are both honoured:

1. **No fixed codec.** Every block records its own codec; the converter samples
   each tensor, compresses the samples with RAW/LZ4/LZMA, decodes them, and picks
   the codec minimising `decode_time + compressed_bytes/disk_rate` for a block
   that will be decoded exactly once.
2. **No monolithic solid archive.** Blocks are independently compressed,
   CRC32-checked and (by default) 4096-byte aligned, so any block — an individual
   MoE expert slab, in particular — is one `pread` plus one decompress, with no
   stream state and no dependency on its neighbours.

Everything below is measured, not projected. Machine: Ryzen 7 7700, 29 GB RAM,
RTX 4060 8 GB, NVMe (ext4), model `kaban-baku__Qwen3.8-Flash-Next-UD-IQ2_XS-Fast`.

## 1. Compression ratio by tensor class (real Flash-Next tensors)

`maq bench <gguf> <pattern> --limit 4` measures the first 4 MB of each matched
tensor. Ratio = raw/compressed (higher is better).

| tensor class | example | raw | LZ4 | LZMA | LZ4 decode | LZMA decode |
|---|---|---|---|---|---|---|
| IQ2_XXS routed experts (gate/up) | `blk.46.ffn_gate_exps` | 4.2 MB | **1.000** | **1.000** | 2892 MB/s | — |
| IQ4_NL routed experts (down) | `blk.18.ffn_down_exps` | 3.1 MB | **0.996** | **1.011** | 3052 MB/s | 24 MB/s |
| shared expert (IQ2_XXS) | `blk.44.ffn_gate_shexp` | 1.3 MB | 0.996 | 1.000 | 3058 MB/s | — |
| IQ2_XS / IQ4_NL dense attn | `blk.11.attn_q` | 4.2 MB | 0.996 | 1.015 | 2968 MB/s | 24 MB/s |
| MoE router (f32) | `blk.42.ffn_gate_inp` | 4.2 MB | **1.534** | **2.171** | 1842 MB/s | 40 MB/s |
| GDN conv1d | `blk.14.ssm_conv1d` | 0.2 MB | **1.430** | **2.091** | 1905 MB/s | 39 MB/s |
| GGUF header region (vocab/tokenizer/metadata) | — | 10.95 MB | — | **2.98×** (→3.67 MB) | — | — |

**Result: H1 is true for non-quantized tensors and false for quantized weights.**
The routed expert set — 42.28 GB of the 46 GB model, the only thing the decode
path actually streams — is already at the entropy bound: LZ4 saves 0.4%, LZMA
inflates it. This agrees with *Approaching Shannon Bound with Lossless LLM Weight
Compression*: the redundancy they exploit lives in BF16/F32 weights, and IQ-quantized
blocks have almost none left. LZMA decodes those tensors at 24 MB/s, i.e. slower
than the drive (3.4–5.0 GB/s) and slower than RAM (~19 GB/s), so selecting LZMA on
an expert slab would be strictly harmful — the cost model rejects it, which is the
point of measuring instead of assuming.

What does compress is metadata: the 10.95 MB header region (248 k-token vocabulary,
tokenizer merges, tensor infos) becomes 3.67 MB.

## 2. End-to-end conversion of a real layer (lossless)

```
maq convert Qwen3.8-Flash-Next-...-00001-of-00003.gguf -o fn_layer.maq --only blk.0.
  → 25 tensors, 558 blocks in 9.1 s
    0.972 GB → 0.964 GB (1.008×)   raw=558 lz4=0 lzma=0
maq verify  ... --only blk.0.
  → OK: every tensor reconstructed byte for byte in 0.8 s
```

Every block landed on RAW, because the sampled experts/dense projections are
incompressible (see §1); the 0.8% win is the compressed header. Decoding a RAW
block is a memcpy: `maq info` reports 68 GB/s measured decode throughput, which is
the archive saying "there was nothing to decode".

Byte-exactness is checked three ways by the test suite: per-tensor payload
comparison against the source mapping (`gguf::verify`), CRC32 of every block at
decode time (`reader::read_block`), and full-file reconstruction (`reader::extract`,
which reproduces the header region plus zero padding to each tensor's original
offset).

## 3. Why this still matters for speed (the part the paper under-sells)

The proposal frames MAQ around storage ratio. Measured here, the ratio on the hot
path is 1.000 — but the *layout* is what the decoder needs:

* **Block = expert slab.** With `--block 1770000` one IQ2_XXS expert is exactly one
  block, so the router's top-10 maps onto 10 block ids. Selective access stops
  being a mode and becomes the natural unit.
* **4096-byte aligned blocks.** Every block offset is aligned, so each expert slab
  is directly `O_DIRECT`-readable: no over-read, no alignment-widening, no staging
  copy. Compare the measured read rates for the *same* slabs: buffered/mmap page
  faults **0.77 GB/s** (0.33 with `MADV_RANDOM`), `O_DIRECT` **3.40 GB/s** at
  1.8 MB and **5.04 GB/s** at 8.4 MB.
* **One index, no inference.** The archive states where every slab is, its codec,
  its uncompressed length and its CRC. The runtime does not have to infer block
  geometry from quantization type plus tensor shape, and a corrupted slab is
  detected before it reaches a kernel.
* **RAW blocks decode at 68 GB/s.** When a codec does not pay, MAQ stores the slab
  and the runtime's "decompress" is a memcpy — the same bytes on the same path,
  with the index on top.

## 4. What the measurement rules out

* **Whole-file compression of a quantized GGUF**: ratio ≈ 1.00 on 42 GB of the
  46 GB model; would burn hours of LZMA encoding for ~0.4% of LZ4 on the experts.
* **LZMA for expert slabs**: 24 MB/s decode against a 3.4–5.0 GB/s drive. The cost
  model in `codec::pick` never selects it for these tensors, and the trace above
  shows why.
* **One solid archive**: it would trade the only property that is worth anything
  here (single-expert selective reads) for a compression win that does not exist.

## 5. Next steps (ordered by expected effect)

1. **MAQ as the runtime's model format for the deferred path** — replace the
   mmap-plus-tensor-geometry inference with `MaqArchive::read_block(expert_block)`
   and `O_DIRECT` straight into a slab cache entry. This removes the staging copy
   that made the first `O_DIRECT` attempt a 4.0 tok/s loss.
2. **Router-driven prefetch** (proposal §5.1): issue block reads for the next
   layer's predicted experts while the current layer computes.
3. **MAQ-KV** (proposal §8) as a separate extension: the KV cache is the one place
   where the data is generated at runtime and *is* compressible, so it is the
   likelier home for a real ratio win.
4. Re-run §1 on a BF16/F16 model (e.g. the Q8_0 or F16 pack of the same model) to
   quantify how much of the archive win the quantized pack already spent.

## 6. Runtime integration (Phase IV) — measured, and it is a decode regression

Implemented: `--expert-maq <path>` (`INX_EXPERT_MAQ`), `--maq-cache-mb` (`INX_MAQ_CACHE_MB`).
The converter now puts **one block per expert** for any 3-D MoE tensor
(`block = n_bytes / shape[2]`), `MaqArchive::open_direct` reads blocks with
`O_DIRECT` from a shared fd (`pread` needs no lock, so all 3·nd reads are in
flight at once), and `host_expert_sum` has a dedicated MAQ path that calls new
`cpu_gate_up_multi_slices` / `cpu_gemv_multi_slices` kernels — one decoded slab per
expert, **no staging copy** (the thing that made the first `O_DIRECT` attempt lose).

Test archive: 12 layers of `blk.N.ffn_*`, 96 tensors, **18 516 blocks**, 10.3 GB,
all RAW. Output stays correct (`"Paris"`).

| layer state | fetch (8-10 experts) | layer total | cache |
|---|---|---|---|
| cold (block not in archive cache) | 6.6 ms → 3.8-4.9 ms with parallel reads | 5.6-7.5 ms | 0 hits / 30 misses |
| warm (all blocks cached) | **0.06-0.11 ms** | 0.62-1.47 ms | 12 057 hits / 6 759 misses, 3.77 GB read |

End to end, with 12 of 48 layers served by MAQ:

| config | decode | TTFT |
|---|---|---|
| mmap page cache (default) | **8.2-11.8 tok/s** | 4.7-5.7 s |
| 12 layers MAQ + `O_DIRECT`, 12 GB cache | 5.8-6.7 tok/s | 7.5-13.8 s |
| `--spec-type ngram-cache` on the mmap baseline | 7.5 tok/s | 6.7 s |

**Verdict: the container and the selective reader work; as a decode path on this
box MAQ is a regression, and the reason is not the format.** The hot set was
already resident in the page cache — 29 GB of RAM holding a 42 GB expert set with
top-10 routing — so mmap serves most expert slabs as a memory copy at ~19 GB/s,
while MAQ must either hit its own cache (parity: 0.06 ms fetch against 1.5 ms
layer time) or read the block from disk (~1.2 GB/s serialised, 3-4 GB/s with
depth). MAQ only wins once its cache is as warm as the page cache, and warming it
for 12 layers already costs 10.3 GB of reads.

Where the format does pay, and what to build next:

* **Cold start / tight RAM**: the page cache is not a policy — it is whatever the
  kernel had left. MAQ's `INX_MAQ_CACHE_MB` is. When the routed set exceeds RAM,
  mmap thrashes under the kernel's LRU while MAQ evicts by expert with CRC-checked
  blocks, which is the regime the proposal targets and this 29 GB box does not
  have (42 GB routed set, `--pin-experts-mb 0` already keeps decode stable).
* **One block per expert + 4096-alignment is the reusable part**: any future
  expert cache (VRAM slots, RAM tiers, remote nodes) can address an expert by
  block id and read it `O_DIRECT` without inferring geometry.
* **MAQ-KV** remains the unbuilt extension, and it is the one with real headroom:
  KV data is generated at runtime, is not quantized by the pack, and is the only
  large buffer whose entropy has not already been spent.

## 12. Format v2: execution-ordered superblocks (the proposal's §4.3/§4.4)

v1 got the storage layout wrong: every microblock was compressed on its own, which
is the *worst* end of the §12 trade-off (maximum random access, minimum dictionary
reach) and made "superblock" a label with no meaning. v2 implements the paper:

```
superblock  = one compressed stream, one dictionary, one restart point, one CRC
              (compressed in execution order: embedding, blk.0, blk.1, ... output)
microblock  = a logical record inside it (tensor fragment, expert slab, projection)
              decoded_off + raw_len + crc32 + layer_id + expert_id
```

A microblock inside a solid superblock is **not** independently decodable — that
is the point: reaching it costs one decode of its superblock, after which every
record in that superblock is a slice of the cached decoded buffer (§4.4, §5.2).
`--solid none` keeps the old per-microblock streams for workloads that want
finer random access.

Granularity is a flag, because §12 says it must be measured:

| `--solid` | restart unit | measured on `blk.0` (972 MB, IQ-quantized) |
|---|---|---|
| `none` | one per microblock (expert) | 1.012x, 1549 streams |
| `tensor` (default) | one per tensor (512 experts share a dictionary) | **1.018x**, 5 streams |
| `layer` | one per layer | 1.017x, 1 stream |
| `hybrid` | dense tensors solid, experts per-microblock | used for the 12-layer test below |

Solidity does buy ratio where there is redundancy to share: 1.012x → 1.018x on the
same bytes purely from the dictionary spanning a whole tensor.

## 13. Codec set completed: Zstandard added

§4.2 lists LZMA2 / Zstandard / LZ4 / RAW. v2 implements all four
(`--codec raw|lz4|zstd|lzma`, or measured per stream), plus `--codec-mode
latency|size` so the §10.1 baselines are reproducible:

* `latency` (default) minimises `decode_time + comp_bytes/disk_mbps`
* `size` minimises stored bytes (tie-break: faster decode)

On a real BF16 model (`q35-0.8b-BF16`, 1.558 GB) the codecs separate cleanly:

| codec | ratio | decode | encode time |
|---|---|---|---|
| LZ4 | 1.005x | ~3000 MB/s | 4 s |
| **Zstandard (lvl 12)** | **1.302x** | **623 MB/s** | 37 s |
| LZMA | 1.388x | 24 MB/s | 217 s |
| whole-file `zstd -19` (§10.1 #2) | 1.324x | — | — |

MAQ+zstd is 1.302x with 322 independent restart units; whole-file zstd is 1.324x
with one. That is the §12 trade-off in two lines, measured.

## 14. Correctness (§7.2), measured end to end

* `maq verify` — every one of 335 tensors byte-identical, 2.5 s (623 MB/s).
* `maq extract` — rebuilds the GGUF, **byte-identical to the source file**
  (`cmp` clean), 1.558 GB in 3.2 s.
* **`.maq` as the model file**: `inx run -m bf16_zstd.maq` loads, runs at
  71.8 tok/s (vs 77.8 from the GGUF), and produces the **identical 24-token
  output** as the GGUF — §13 Phase IV success criterion.

Bugs found and fixed while getting there (all silent before):

* LZ4/zstd decoders had fixed output caps (32 MB / 256 MB), so any solid
  superblock larger than that failed. The cap is now the index's decoded size.
* `maq verify --only a,b` compared nothing and printed "OK" — patterns are now
  comma-split and a zero-tensor comparison is a failure, not a pass.

## 15. Does less data actually decode faster? (the arithmetic, with our numbers)

`T_total = T_read + T_decompress + T_transfer + T_wait` (§3). For one byte of
weights stored at ratio *R* and decoded at *dec* MB/s from a disk at *disk* MB/s,
compression wins only when

```
(1 - 1/R) * dec > disk
```

Measured on this box (Ryzen 7 7700, NVMe at 4.7 GB/s raw / 5.0 GB/s O_DIRECT):

| codec | R | dec | wins when disk < | this box (4.7 GB/s) |
|---|---|---|---|---|
| LZ4 | 1.005 | 3000 MB/s | 15 MB/s | loses |
| Zstandard | 1.302 | 623 MB/s | **143 MB/s** | loses |
| LZMA | 1.388 | 24 MB/s | 6.7 MB/s | loses |

So the claim holds *in the regime the proposal targets* — network or HDD tiers
(§5.2 Tier 2/3) and cold start — but not on NVMe, where the disk already outruns
every lossless decoder we have. Decoding must also be parallel to help: our
runtime already decompresses one superblock per expert group across cores.

Two things would move the crossover: a decoder faster than 4.7 GB/s (threaded
zstd gets to ~4-5 GB/s on 8 cores, which would make compression a wash on NVMe
and a clear win on any slower tier), and more ratio per cycle than LZ-class
dictionary matching can give on IQ-quantized codes — which is exactly what the
Shannon-bound tile coding in §2.4 does and dictionary matching cannot.

## 16. Where the bytes actually are (why this pack cannot shrink)

Census of the Flash-Next pack (74.75 GB, 1224 tensors):

| dtype | bytes | share |
|---|---|---|
| IQ4_NL | 40.16 GB | 53.7% |
| IQ2_S | 21.50 GB | 28.8% |
| Q2_0 | 5.43 GB | 7.3% |
| IQ2_XXS | 3.46 GB | 4.6% |
| IQ4_XS | 1.25 GB | 1.7% |
| Q6_K | 1.11 GB | 1.5% |
| Q8_0 | 0.69 GB | 0.9% |
| F32/BF16 + rest | ~1.15 GB | 1.5% |

89% is IQ-quantized. Independent confirmation that this is at the entropy bound:
`xz -9` and `zstd -19 --long=27` reach **1.000x / 1.002x / 1.011x / 1.019x** on
sampled weight regions, and solid `zstd -22 --long=27` over a whole 216 MB expert
matrix reaches only **1.0079x** — the dictionary spanning all 512 experts finds
0.8% and no more. The compressible part of the pack is the ~1.15 GB of f32/bf16
and the metadata region (header region 2.98x in-container, routers/norms/conv1d
**2.199x** over 277 tensors).

Conclusion, stated the way §11 requires (hypothesis, then measurement):
H1 is **true** for non-quantized and metadata tensors and **false** for the
IQ-quantized expert weights of this pack; H2 is **true** (solid superblocks beat
independent microblocks by 0.6% on identical bytes while staying seekable); H3 is
**false on NVMe, true below ~143 MB/s**; H4/H5 hold structurally (selective fetch
by expert id, decoded-superblock cache) but cannot speed this decoder because the
hot set already lives in the page cache.

## Lossless ceiling on the real pack (measured per region, 32 MB slices)

Fresh-Next pack, 74.75 GB, sampled from each dominant dtype region and pushed
through the strongest coders available on this box:

| region (dtype) | size | zstd -22 --long=27 | xz -9e | bzip2 -9 | 7z PPMd o16 |
|---|---|---|---|---|---|
| **IQ2_S** gate/up | 21.50 GB | 1.0000x | 0.9999x | 0.9956x | 0.9834x |
| **IQ4_NL** down + PLE | 40.16 GB | 1.0204x | 1.0117x | 0.9996x | 0.9991x |
| **type-42** (IQ2_XS-like) down | 5.60 GB | 1.1019x | 1.0931x | 1.0494x | 1.0804x |
| **IQ2_XXS** | 3.46 GB | ~1.00x | ~1.00x | ~1.00x | ~1.00x |

Weighted best case for the whole pack: **74.75 GB -> ~73.4 GB (1.018x)**.
Three of four regions are *incompressible*: `xz` and PPMd, the two strongest
general coders, return 100.0 % / 98.3 %. This is not a codec choice, it is the
entropy bound of IQ-quantized weights — the literature puts the ceiling for
Q4_K GGUF tensors at 1.041-1.076x and lower for IQ types
([Practical Limits of Lossless Compression…](https://www.ijcaonline.org/archives/volume187/number120/rotem-ijca-2026-a71cdd2650e6.pdf),
[On the Compressibility of Quantized LLMs](https://arxiv.org/abs/2403.01384)).
Ratios of 1.8x+ reported elsewhere (`rANS` over int4) need a *uniform* int4
container; these tensors are already lattice codebooks at 2.06-4.5 bpw.

Consequence for the archive target: 45.95 GB -> 16-20 GB is **not a compression
question**. The lossless floor is ~73 GB for the pack. Only requantization
(§7.1, lossy, a separate tool + deletable overlay — never inside MAQ) can go
below it, and the largest tensor, `per_layer_token_embd.weight`
(28.80 GB, 4.5 bpw, 160-wide rows), has no 2-bit format in tree that divides
160, so it cannot shrink at all.

## Which 2-bit target actually fits which tensor (measured, Flash-Next)

| tensor | ne0 (row width) | current | 256-wide block divides ne0? | usable target |
|---|---|---|---|---|
| `ffn_gate_exps` / `ffn_up_exps` | 2560 | IQ2_S 2.5625 | yes | **IQ2_XXS 2.0625** |
| `ffn_down_exps` | 640 | IQ4_NL 4.50 | **no** (640/256 = 2.5) | none of the in-tree 256-wide formats |
| `per_layer_token_embd.weight` | 160 | IQ4_NL 4.50 | no | none |

Per routed expert slab (640x2560 x3): gate 525 KB + up 525 KB + down 943 KB =
**1.99 MB**, of which the 640-wide `down` is 47%. So a conversion of gate/up alone
buys ~8% per-token bytes, and the real prize is a **32-wide** 2-bit block
(10 bytes / 32 values = 2.5 bpw, the same E8 group promoted to a whole block)
which needs its own encoder, decoder and AVX-512 row dot. That is the next piece
of work; it cannot be done by reusing ggml's 256-wide IQ2_XXS layout, because
ggml requires the block to divide `ne0` and 640 = 2.5 x 256.
