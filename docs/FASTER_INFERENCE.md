[← README](../README.md)

# Making inference faster with inx

What limits speed depends on where the weights live. Find your situation, apply the flags,
then measure with `inx bench <model> -p 512 -n 128` (add `--inx-prof` for a per-phase split).
All numbers below were measured on the reference box: **RTX 4060 8 GB (PCIe 4.0 x8) + Ryzen 7
7700 (8 cores, AVX-512 VNNI) + DDR5**, Linux.

## 1. The model fits in VRAM

Nothing to do: every layer runs on the GPU with CUDA graphs, int8 tensor-core prefill and
fused decode kernels. Pick the format for speed:

| Format | Why |
|---|---|
| Q4_K_M, Q6_K, Q8_0, Q5_0 | native mmvq decode kernels, the fastest per byte |
| Q2_K … Q5_K, Q4_0/1, Q5_1, IQ* | direct-load dp4a kernels; smaller, a little slower per byte |

For many users at once see §5.

## 2. A dense model larger than VRAM

```bash
inx run Qwen3.8-27B-Q4_K_M.gguf --pof auto
```

`--pof auto` (partial offload) keeps as many layers on the GPU as fit and runs the rest on the
CPU in place, instead of streaming them over PCIe every token (which would cap a 16 GB model at
~1.4 tok/s on PCIe 4.0 x8). Then add speculation (§4): every pass over the weights yields
several tokens.

Both DeltaNet layouts load: the split `attn_qkv` + `attn_gate` / `ssm_beta` + `ssm_alpha`
tensors and the merged `attn_qkv_gate` / `ssm_beta_alpha` that bartowski / Unsloth UD quants
ship. `--linear-layout split|merged` forces one form if a file carries both.

| Qwen3.8-27B Q4_K_M | tok/s |
|---|---:|
| `--pof auto` | 3.9 |
| + MTP + context lookup, code edit, `serve` | **12.2** |

## 3. A MoE model larger than VRAM (Qwen3.5-MoE, Ornith-35B, Mixtral …)

Routed experts stay in RAM; a VRAM pool keeps the hot ones:

```bash
inx serve Ornith-1.5-35B-Q4_K_M.gguf --gpu-expert --defer-misses \
    --pin-experts-mb 20000 --prefill-chunk 4096 --mtp-shared
```

| Flag | What it does | Ornith-35B effect |
|---|---|---|
| `--gpu-expert`, `--n-hot-expert MB` | VRAM pool for hot experts | 33.5 → 60 tok/s decode vs all-host |
| `--defer-misses` | compute missing experts on the CPU from RAM instead of copying 2 MB over PCIe | +15–20 % |
| `--mtp-shared` | MTP drafts on the GPU, expert misses on the CPU | 52–55 → **56–59 tok/s** (llama.cpp best: 54.2) |
| `--prefill-chunk 4096`/`8192` | stream each expert layer once per chunk | 6.9k-token prompt 3.2 s / 2.7 s (llama.cpp: 3.9 s) |
| `--pin-experts-mb MB` | page-locked expert RAM, DMA copies | faster promotions |
| `--expert-q4k` (lossy) | Q6_K experts → Q4_K, 15 % more fit | +5–10 % |
| `-ot "\.ffn_.*_exps\.=CPU"` | llama.cpp-style expert placement | same as `--cpu-moe` |

## 4. Speculative decoding (any model, GPU and CPU)

```bash
--spec-type draft-mtp,ngram-simple --mtp-depth 3
```

- `draft-mtp`: models with an MTP / NextN head (Qwen3.5 / 3.8, Ornith; Unsloth's separate
  `MTP/mtp-*.gguf` is picked up automatically). Qwen3.5-0.8B on the CPU: 71.8 → 79.3 tok/s.
- `ngram-simple` / `ngram-map-k` / `ngram-cache`: drafts copied from the context: large wins
  when the output repeats the input (code edits, refactors, structured output).
- Lossless: the output is exactly what plain decoding gives, also when sampling.

## 5. Many users at once (serving)

```bash
inx serve model.gguf --parallel 32
```

All active requests advance in one batched pass over the weights. Measured vs llama-server
with the same `-np`, same GGUF, 128 tokens per request:

| Model, GPU | 1 | 8 | 32 | 64 concurrent |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B Q4_K_M — inx | 312 | 1,137 | 2,330 | **2,453 tok/s** |
| Qwen3.5-0.8B Q4_K_M — llama-server | 263 | 847 | 1,071 | 1,108 tok/s |
| Qwen2.5-0.5B Q2_K — inx | 424 | 1,725 | 4,468 | **5,866 tok/s** |
| Qwen2.5-0.5B Q2_K — llama-server | 382 | 1,741 | 2,993 | 3,608 tok/s |

Keep the prefix cache on for agents (each turn reuses the previous turn's KV); `--radix-cache`
keeps many conversations' prefixes; on the CPU `--cache-ram 8192` (default) keeps earlier
sequences in RAM: a returning 2.3k-token prompt 6.7 s → 28 ms.

## 6. Long context on little memory

- `--kv-type int8 | k8v4 | int4`: 2–4× less KV memory (int4 keys are KIVI per-channel, so
  Qwen-family outlier channels survive). Ornith runs 262K context with a 1.6 GB int4 cache.
- `--kv-cache opusedge --opusedge-budget N --opusedge-policy heavy --opusedge-ghost 2`: keep
  a budget of the KV and demote the rest to int4. 90 % evicted: perplexity +8 %.
- `--context-shift --keep N` (CPU): keep going past `-c` instead of stopping.

## 7. CPU only (laptop, server, ARM, phone)

```bash
inx serve model.gguf -ngl 0 --parallel 8
```

- Use a format with a native kernel: Q4_K, Q6_K, Q8_0, Q2_K–Q5_K, Q4_0/1, Q5_0/1, IQ1–IQ4.
  `INX_IQ_WIDEN=1` trades 2–4× the RAM for up to 2× faster IQ decode where it fits.
- `-t N` sets threads (default: all cores); the spin pool is on by default.
- `--parallel 8` batches requests: Qwen3.5-0.8B at 8 users 257 tok/s vs llama-server 201.
- Decode is bound by RAM bandwidth: a smaller quant is directly faster.

## 8. Measure, don't guess

```bash
inx bench model.gguf -p 512 -n 128 --reps 3      # llama-bench compatible
inx run model.gguf -p "..." --inx-prof           # per-phase timing (GPU and CPU)
scripts/bench/parallel_load.py 8080 32 128       # concurrent serving throughput
```
