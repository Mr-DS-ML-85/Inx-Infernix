[← README](../README.md)

# Quantization and KV cache

## 🎨 Quantization Support

**Weights.** Every GGML weight type runs on the GPU in its own bits — nothing is
widened to F32 or re-quantized at load. Formats with a native mmvq kernel use it;
every other type stays in its GGUF block format and is decoded inside a dp4a GEMV
(`gemv_dq8_f32_<fmt>`: the 32-weight group is unpacked to int8 codes and dotted
with the pre-quantized Q8_1 activations; the f16 tensor-core GEMM serves prefill).
The CPU decoder and both GPU paths are checked against gguf-py for all 25 types
(`cargo test -p infernix-tensor --features cuda`). The load log prints one
`[weights]` line per GGUF type and the path it takes.

| Weight types | Decode path |
|---|---|
| Q4_K, Q6_K, Q8_0, Q5_0 | native mmvq (dp4a) |
| Q2_K, Q3_K, Q5_K, Q4_0, Q4_1, Q5_1 | dp4a decode-in-kernel |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS | dp4a decode-in-kernel |
| TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 | dp4a decode-in-kernel |
| F32 / F16 / BF16 | F32 GEMV |
| GPTQ / AWQ / FP8 safetensors | planned |

MoE experts run in any of these formats without requantization to Q4_K:
- on the GPU (`gemv_dq8_id_f32_<fmt>`), VRAM-resident or through the
  `--gpu-expert` pool;
- on the host (`--cpu-moe` / `--n-cpu-moe` / `-ot exps=CPU`). Q4_K/Q6_K and the K-quants
  use SIMD kernels there, IQ types their int8-code kernels; the remaining formats use a
  generic decoder that is correct but slower.

Prompts in every one of these formats take the batched prefill path (`gemv_dq8` per
column for chunks of up to 8, the f16 tensor-core GEMM above that). The dense CPU
backend (`-ngl 0`, workers) runs Q4_K / Q6_K / Q8_0 / Q2_K / Q3_K / Q5_K / Q4_0 / Q4_1 /
Q5_0 / Q5_1 and IQ1–IQ4 natively (unpack once per block, int8 dot, up to 8 token rows per
weight read; host MoE experts use the same kernels) and converts F16 / BF16 to Q8_0 at load.

**Unsloth Dynamic (UD) GGUFs.** UD quants pick a type per tensor and per layer (a
Qwen3.8-27B UD-Q2_K_XL mixes IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
Q2_K…Q8_0); each tensor runs in its own format on both backends. Split files open from any
shard, the separate `MTP/mtp-*.gguf` head is merged at load (`--mtp-model` or automatic with
`--spec-type draft-mtp`), and `general.sampling.*` supplies default sampling.

OLMoE experts re-encoded (PPL / decode tok/s): Q4_K 28.95 / 251, IQ4_NL 29.07 /
178, Q5_1 29.41 / 158, MXFP4 30.83 / 178.

dp4a vs the earlier float decode, Qwen2.5-0.5B re-encoded (decode tok/s): IQ4_NL
228 → 289, Q4_0 249 → 288, MXFP4 227 → 290, Q5_1 235 → 274; Nanbeige-4.2-3B IQ4_XS
31.0 → 46.6. PPL (`inx perplexity`, 1,023 tokens): Q8_0 32.97, Q5_1 33.37,
IQ4_NL 38.35, Q4_1 38.97, Q4_0 41.92, MXFP4 54.56.

**KV cache.** `--kv-type f16|int8|k8v4|int4` (also `--cache-type-k/-v`, so
`-ctk q8_0 -ctv q4_0` selects `k8v4`).
- `int4` keys are quantized per channel over 32-token groups (KIVI), with an f16
  ring for the open group. That holds the outlier key channels of Qwen2-family
  models, which per-token 4-bit keys cannot.
- `int4` values, and the values of `k8v4`, use 32-value groups after a randomized
  Hadamard rotation per head.
- `k8v4` keeps keys at int8.

PPL (f16 / int8 / k8v4 / int4):

| Model | f16 | int8 | k8v4 | int4 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 32.96 | 33.64 | 33.64 | 32.56 |
| Llama-3.2-1B | 39.89 | 39.80 | 40.20 | 39.77 |
| Qwen3-1.7B | 23.96 | 23.99 | 23.97 | 24.10 |
| Mistral-7B | 12.97 | 12.97 | 12.93 | 12.95 |
| Qwen3.5-2B | 22.43 | 22.47 | 22.63 | 22.71 |
| OLMoE-1B-7B | 29.02 | 29.10 | 28.89 | 29.05 |

int4 KIVI costs 38,912 B/position on OLMoE vs 36,864 B for the earlier per-token
int4, and `--radix-cache` falls back to the single-entry prefix cache with it
(prefix reuse rounds down to a whole 32-token group); `k8v4` keeps radix.

**Decode attention** splits long contexts across position slices (split-K, merged
by a small combine kernel; graph-safe since slice ranges come from the on-device
position), and the int4 / k8v4 kernels are warp-cooperative (one warp per
position, lanes across head_dim, coalesced rows). OLMoE decode, average over the
whole generation (`inx run -n N --ignore-eos`):

| KV | 400 tokens | 2,000 tokens | 6,000 tokens |
|---|---:|---:|---:|
| f16 | — | 195 → 228 | 128 → 175 |
| int8 | 224 → 230 | 180 → 227 | 112 → 192 |
| k8v4 | 218 → 228 | 165 → 232 | 96 → 204 |
| int4 | 224 → 228 | 162 → 222 | 90 → 183 |

Prompts with an int8 / k8v4 / int4 cache now go through the batched prefill
(tensor-core projections and MoE, per-column quantized attention) instead of one
full forward per prompt token: an 8k-token OLMoE prompt takes 14-19 s, down from
45 s (f16: 7 s).
