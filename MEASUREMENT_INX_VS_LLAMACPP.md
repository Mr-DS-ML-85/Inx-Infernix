# inx serve vs llama-server — measured side by side

**Date:** 2026-11-04
**Hardware:** RTX 4060 8 GB, Ryzen 7 7700, Linux 7.0.0-42-generic
**inx:** `target/release/inx 0.1.0`
**llama.cpp:** `research/inference-engines/llama.cpp/build/bin/llama-server`, version `0.7.0-dev` build 1574

## Method

Both servers were started on the same machine, one at a time, with identical settings:

- Context `-c 4096`, all layers on GPU (`-ngl 99` / `--backend auto`), 8 CPU threads
- OpenAI `/v1/completions`, `temperature: 0` (greedy)
- Metrics taken from each server's own `timings` object:
  - `prompt_per_second` for prefill (≈800-token prompt, `max_tokens: 1`)
  - `predicted_per_second` for decode (128 generated tokens)
- 3 repetitions; prefix cache defeated with a unique prompt suffix

## Results

| Model | Prefill llama.cpp | Prefill inx | Ratio | Decode llama.cpp | Decode inx | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B Q2_K | 17,656 tok/s | 18,204 tok/s | **1.03×** | 399 tok/s | 473 tok/s | **1.18×** |
| Qwen3.5-0.8B Q4_K_M | 9,679 tok/s | 11,341 tok/s | **1.17×** | 276 tok/s | 326 tok/s | **1.18×** |

Prefill for Qwen2.5 is the first (cold) repetition of each server; subsequent llama.cpp
repetitions were served from its prompt cache (prompt_n dropped to 1), so only clean
full-prefill reps are compared.

## Aggregate / concurrent throughput ("overall")

Each concurrency level sends N simultaneous `/v1/completions` requests (128 tokens
each) and reports total generated tokens ÷ wall time; best of 2 rounds.

| Model | Concurrency | llama.cpp tok/s | inx tok/s | Ratio |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Q2_K | 1 | 395 | 460 | 1.17× |
| Qwen2.5-0.5B Q2_K | 4 | 1,202 | 1,211 | 1.01× |
| Qwen2.5-0.5B Q2_K | 8 | 1,756 | 1,669 | 0.95× |
| Qwen3.5-0.8B Q4_K_M | 1 | 260 | 316 | 1.21× |
| Qwen3.5-0.8B Q4_K_M | 4 | 635 | 766 | 1.21× |
| Qwen3.5-0.8B Q4_K_M | 8 | 824 | 1,051 | 1.28× |

Token-weighted overall across all 12 runs: **1.08×**.

## Answer to "is it 2.2× faster?"

**No — not on this hardware with these models, including aggregate throughput.**
Measured speedup is:

- **~1.18× faster single-stream decode** on both models
- **~1.0–1.2× on prefill** (parity to +17%)
- **1.08× token-weighted overall** across concurrency 1/4/8
- At concurrency 8 the Qwen2.5-0.5B case is actually **0.95×** (llama.cpp ahead)

The 2.2× figure does not reproduce here. Anything near 2× would need a workload where
inx's advantages compound (MoE expert caching, speculative decoding, long-context prefill)
or a llama.cpp build with different offload/quant settings. The project's own README lists
"Beat llama.cpp 2× on CPU" as a ~45%-complete **goal**, not a result.

## Caveats

- llama.cpp build commit here is `6afa9a31` (build 1574), not the HEAD referenced in ROADMAP.
- Default sampling/template/BOS handling differs slightly between servers; prefill token
  counts were within ~1% on the long prompt.
- The 35B Ornith model was excluded: it depends on inx's VRAM expert-cache path and does not
  fit a 1:1 llama.cpp comparison on 8 GB.
- Single-stream only; no batching or concurrency comparison.
