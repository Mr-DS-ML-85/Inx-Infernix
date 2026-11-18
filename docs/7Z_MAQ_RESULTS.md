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
