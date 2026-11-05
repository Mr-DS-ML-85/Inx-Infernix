[← README](../README.md)

# Performance details

## ⚡ Live Performance — RTX 4060 8GB

Measured with `inx bench <model> -p {512,2048} -n 128` (decode = `tg128 decode_real`,
prefill = the batched prompt pass; % = share of the per-token DRAM-bandwidth ceiling).

| Model | Quant | Decode tok/s | % of ceiling | Prefill pp512 | Prefill pp2048 |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | Q4_K_M | 486 | 76% | 12,370 | 11,030 |
| Llama-3.2-1B-Instruct | Q4_K_M | 271 | 86% | 6,270 | 5,560 |
| Llama-3.2-1B-Instruct | Q8_0 | 178 | 92% | 4,850 | 4,500 |
| Qwen3-1.7B | Q8_0 | 123 | 91% | 3,380 | 3,150 |
| Mistral-7B-Instruct-v0.3 | Q4_K_M | 52 | 87% | 1,114 | 1,025 |
| Qwen3.5-2B (DeltaNet hybrid) | Q4_K_M | 155 | 82% | 3,690 | 3,290 |
| OLMoE-1B-7B (MoE 8/64) | Q4_K_M | 283 | 92% | 4,190 | 3,815 |
| Ornith-1.5-35B (MoE 8/256, VRAM expert cache) | Q4_K_M | 45–52² | — | ≈1,800 (7.6K-token prompt)³ | ≈1,500 (30K)³ |

- **Prefill** runs on int8 tensor cores (`mma.m16n8k32`, MMQ-style: Q8_1 activations ×
  int8-unpacked GGUF weights, scales applied per 32 MACs) with FlashAttention-2-shaped
  causal attention. Qwen3.5 runs the DeltaNet recurrence as a batched scan; MoE prefill
  groups (token, expert) pairs per expert into 64-row tiles of one grouped GEMM.
- **Every weight format batches its prompt.** Q4_0 / Q4_1 / Q5_1 / Q2_K / Q3_K / Q5_K /
  IQ* projections run the dp4a decode-in-kernel GEMV once per column of a prompt chunk
  (tensor-core GEMM for wide chunks), so long prompts — tool schemas, agent histories —
  no longer fall back to one token at a time. Qwen3.5-0.8B, 728-token prompt (`inx bench
  -p 728`): Q4_0 8,600 tok/s, Q2_K 8,390, Q3_K_M 7,590, Q5_K_M 5,920 (was 280 tok/s on the
  per-token fallback: a 2.6 s cold tool-call prompt is now 82 ms).
- **Ornith prefill** streams each layer's routed experts through the VRAM pool once per
  prompt chunk (`--prefill-chunk`), so short prompts are PCIe-bound (~20 GB of experts per
  chunk on an 8 GB card) and long prompts get faster per token.
- ³ **Long prompts (Ornith, `--prefill-chunk 4096`)**: ~7.6K tokens in 4.2 s, ~30K tokens in
  19.8 s with an f16 KV cache (24.0 s int4 / int8; token counts estimated from the text
  size). Prefill attention is one block per
  head with a two-stage `cp.async` K/V pipeline and `ldmatrix` V fragments; quantized
  caches are dequantized into the same f16 shared tiles in the kernel. The DeltaNet
  layers prefill in 16-token chunks on 3xTF32 tensor cores (WY form of the delta rule).
- **Correctness**: Llama-3.2-1B and TinyStories match an independent numpy reference
  token for token (`scripts/llama_numpy_ref.py`); batched-vs-per-token prefill logits
  stay inside the kernel noise floor (`INFERNIX_PREFILL_VERIFY=1`).
- ² **Ornith on 8 GB** decode is bound by expert-cache misses: about 20% of the experts fit
  in VRAM and 13–18% of lookups miss. Measured on a coding prompt, 512 tokens: 35.8 tok/s
  at `-c 262000` int4 with the plain cache, 43.7 with `--defer-misses`, 51.0 with
  `--defer-misses --expert-q4k` at `-c 131072`. The mechanisms (earlier numbers are the
  mean over 4 chat prompts × 200 tokens; the synthetic `inx bench` decode is a degenerate
  repeat loop whose hit rate swings with any numeric change):
  - *Next-layer prefetch* (always on, bit-exact): the next layer's router applied to
    this layer's FFN input predicts its top-8 with 81% overlap; up to 2 predicted
    experts per layer are staged through a pinned ring and DMA'd on a background
    thread while the current layer computes. Hit rate 77% → 87%, 45.1 → ~49 tok/s.
  - *Shared CPU/GPU experts* (`--defer-misses`): misses the admission filter does
    not want in VRAM are computed on the host from RAM while the GPU runs the
    resident experts; admitted ones are promoted over PCIe at the same time.
    ~52 tok/s. Host experts use Q8_K activations, so output is close to but not
    bit-identical with the all-GPU path.
  - *Q4_K experts* (`--expert-q4k`, lossy): Q6_K routed experts requantized to Q4_K at
    load, so ~13% more fit in VRAM: 45.7 → 51.0 tok/s at `-c 131072` (int4 KV).
  - *Zero-copy experts* (`--zero-copy-experts`): the GPU kernels read missing experts
    straight from page-locked RAM, so a token routes with no host sync per layer. On
    PCIe 4.0 x8 it reaches 18 tok/s against 45 for `--defer-misses`; it is for PCIe 5 /
    x16 hosts. It runs without a decode CUDA graph: a captured graph produced corrupt
    tokens after long prefills.
  - *MTP* (`--spec-type draft-mtp`, `--mtp-shared`) is correct (0.8–0.94 accepted per
    round) but does not pay on this card: two verified tokens route to ~2× the distinct
    experts, so a verify costs ~1.9× a decode step; the adaptive gate pauses it. It pays
    where the experts fit in VRAM. The drafter's own expert pool (`--mtp-expert-mb`) is
    reserved before the trunk pool is sized.

### Qwen3.8-27B (dense, 16.5 GB) on the same 8 GB card: `--pof` + speculation

A dense 27B reads all ~16 GB of weights per token, and on this box that is set by
bandwidth, not software: RTX 4060 VRAM 272 GB/s, DDR5 58 GB/s (measured), PCIe 4.0 x8
13.4 GB/s pinned (measured). Streaming the off-GPU weights over PCIe every token
(VUGVA-style) would cap decode at ~1.4 tok/s, so `--pof` instead computes the first
layers on the host in place and keeps the rest on the GPU; speculation then makes each
pass over the weights yield several tokens.

```bash
inx serve Qwen3.8-27B-Q4_K_M.gguf --pof auto -c 16384 \
    --spec-type draft-mtp,ngram-simple --mtp-gpu --mtp-depth 3
```

| Qwen3.8-27B Q4_K_M, RTX 4060 + Ryzen 7 7700 DDR5 | tok/s |
|---|---:|
| `--pof auto`, plain decode (23 GPU layers, 41 host layers) | 3.9 |
| + MTP, story prompt (`inx run`) | 4.2–5.2 |
| serve, prose, temperature 0.6 | 5.2–7.5 |
| serve, code edit (output repeats the context), temperature 0.6 | **12.2** |

- **Batched CPU kernels**: Q4_K / Q6_K (AVX-512 VNNI) read each weight once for up to 8
  token rows, so a 4-token verify costs the same ~1 ms per FFN matrix as 1 token.
- **MTP on a split model**: the host layers snapshot their DeltaNet state before a verify
  and replay only the accepted columns (tested exact against plain steps). The BF16 nextn
  head is requantized to Q8_0 at load (0.45 GB of VRAM instead of 1.7 GB).
- **Context lookup** (`--spec-type ngram-simple`): drafts copied from the request's own
  history (the file being edited, the command shown), fused with MTP drafts.
- **Sampling stays exact**: every draft is a point mass, so verifying under the request's
  own sampler is lossless; speculation runs for `temperature > 0` too, and serve chains
  rounds without a plain step in between.
- **Gate**: rounds must beat plain decode measured with speculation off; it pauses the
  head when they do not (Ornith-35B, where two tokens route to different experts) and
  retries every 128 tokens.
- **Not yet**: time to first token. The host layers prefill at ~25 tok/s, so a 1.3K-token
  prompt takes ~70 s; streaming those layers through the GPU for prefill (where compute,
  not PCIe, dominates) is next. This fine-tune's MTP head accepts ~1 of 3 drafts.

## 🎯 Goals

```
┌─────────────────────────────────────────────────────────────────┐
│  Beat llama.cpp 2× on CPU            ████████░░░░░░░░░░░░  ~45% │
│  Beat vLLM 1.5× on GPU               ██████░░░░░░░░░░░░░░  ~35% │
│  100% HuggingFace arch coverage      ████░░░░░░░░░░░░░░░░  ~15% │
│  98% GPU utilization                 █████████████░░░░░░░  ~65% │
│  Pure Rust, zero foreign-lang deps   ████████████████████  100% │
└─────────────────────────────────────────────────────────────────┘
```
