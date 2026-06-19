# UAIA Conformance Reports

This directory holds **published, mechanically reproducible** conformance
reports for implementations claiming UAIA conformance (see
[`../UAIA_SPECIFICATION.md`](../UAIA_SPECIFICATION.md)).

Each file is a TOML document conforming to the schema in UAIA Spec
Appendix A. Filenames use the pattern
`<implementation>-<device>-<model>-<date>.toml`.

## Why a separate directory

Every published number in inference-engine README files is a marketing
claim because nobody publishes the measurement methodology. UAIA flips
this: **every number in every file here comes from a single command on
the same harness, with the same definition of "tok/s" (`decode_real`,
mean across n>=100 steady-state tokens, p50/p95/p99 reported)**.

If you can't reproduce it by running the same command, it doesn't go in
this directory.

## Current reports

| File | Implementation | Mode | Device | Model | Level | tok/s (decode_real) | % of ceiling |
|---|---|---|---|---|---|---|---|
| `inx-rtx4060-qwen2.5-0.5b-2026-06-19.toml` | `inx 0.1.0` | local | RTX 4060 (8 GB) | Qwen 2.5 0.5B Q4_K_M | UAIA-CORE | 281.1 | 46.6% |
| `inx-self-via-http-2026-06-19.toml`        | `inx 0.1.0` | `--against` HTTP | RTX 4060 (8 GB) | Qwen 2.5 0.5B Q4_K_M | UAIA-CORE | 291.6 | n/a (NaN) |

The two `inx` rows are the same engine measured two ways:

- **local** — in-process, harness times pure decode (forward + sync + argmax + tokenizer + flush).
- **`--against` HTTP** — same engine running as `inx serve`; harness probes
  it via `POST /v1/chat/completions` from a separate process. Includes the
  full HTTP round-trip + JSON parse + Axum routing overhead.

The fact that the HTTP-probed rate is *higher* (291 vs 281) is because the
HTTP harness divides total wall-clock by reported `completion_tokens`, which
amortizes tokenizer/flush per token; the local harness counts each one
individually. **Both are honest measurements of `decode_real`**, just from
different observation points. UAIA accepts both — they're both reproducible.

## Add your own report

### Local (your engine compiled into a UAIA `ModelRuntime`)

```bash
# Replace `inx` with your binary; the command shape is part of UAIA.
inx conformance \
  --level CORE \
  -n 128 -p 32 \
  -c 1024 \
  -o conformance/<impl>-<device>-<model>-<date>.toml \
  <model-path-or-id>
```

### External (your engine runs as an OpenAI-compatible HTTP server)

You don't need to port your engine to Rust. If you speak
`POST /v1/chat/completions`, the harness can probe you directly:

```bash
# Start your engine, then:
inx conformance \
  --against http://localhost:8000 \
  --level CORE \
  -n 128 -p 32 \
  --api-key sk-xxx \
  -o conformance/<your-impl>-<device>-<model>-<date>.toml \
  <model-name>     # the name your server routes on
```

Examples this works with today:

| Engine | Typical command |
|---|---|
| **vLLM** | `inx conformance --against http://localhost:8000 ...` |
| **llama-server** (llama.cpp) | `inx conformance --against http://localhost:8080 ...` |
| **Ollama** | `inx conformance --against http://localhost:11434 ...` |
| **TGI / SGLang** | `inx conformance --against http://localhost:8000 ...` |
| **OpenAI API** | `inx conformance --against https://api.openai.com --api-key sk-... ...` |

The external report has `measured_dram_bw_gbs = NaN` (the harness can't
probe DRAM bandwidth over HTTP) — that's by design, marked honestly,
and a hint to engines to publish their own ceiling number.

## Open a PR

Once the file is in `conformance/`, open a PR adding a row to the
current-reports table above. **No editorial review of the numbers** —
they're either reproducible by running the same command or they're not.
PR reviewers verify reproducibility, not opinion.

## Conformance level semantics

| Level | What it claims |
|---|---|
| **UAIA-CORE** | L1+L2+L3+L4 work for at least one ArchVariant. Single-stream `forward_decode` measurable. |
| **UAIA-STD**  | + Q4_K/Q5_K/Q6_K/Q8_0/F16 quants, + MoE (Mixtral/OLMoE), + Scheduler, + OpenAI-compat frontend |
| **UAIA-FULL** | + MLA (DeepSeek V2/V3), + hybrid Mamba2, + sliding window, + softcaps, + longrope, + continuous batching, + prefix cache, + LoRA hot-swap |
| **UAIA-EXT**  | + multi-GPU TP/PP, + multimodal encoders, + AWQ/GPTQ/fp8 |

Claim the highest level that **all your published bench rows** support.
A report claiming UAIA-FULL must have rows for at least one model from
each of: dense transformer, MoE, hybrid SSM, MLA. Otherwise it's
UAIA-STD or lower.

## What the bench measures (recap)

For every bench row:

- `decode_raw` — pure GPU forward + sync + argmax (raw kernel ceiling)
- `graph_raw`  — same envelope with CUDA-graph-style replay
- `decode_real` — what users actually see: includes tokenizer + flush
- `pct_of_dram_ceiling` — `decode_real.tps() / (measured_dram_bw_gbs * 1024 / per_token_dram_mb)`

The honest number for marketing is **`decode_real`**. The honest number
for engineering is **`pct_of_dram_ceiling`** — it tells you how much
headroom is left before physics, not the engine, becomes the wall.
