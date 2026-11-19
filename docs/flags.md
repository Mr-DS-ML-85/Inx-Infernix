# Flags

Every engine knob is a flag. This file covers **both branches**: `master` (**199** flags, this
branch) and `qwen3.8_flash_exp` (**217**, a superset). The 18 rows marked **branch** exist only on
`qwen3.8_flash_exp`; here they are documented for completeness and fail with
`unexpected argument` — the flags without that mark are the ones this branch accepts.

## Three ways to set a knob, in precedence order

1. **A dedicated flag** — `--tail-skip 7`, `--prof`. Same list as `inx <cmd> --help`.
2. **`--set NAME=VALUE`** (repeatable, `qwen3.8_flash_exp` only) — the universal escape hatch for the
   remaining `INX_*`/`INFERNIX_*` variables that have no flag: `--set INX_RAM_ADMIT=255`. Only
   `INX_*`/`INFERNIX_*` names are accepted, so a typo fails loudly instead of doing nothing;
   `true/false/on/off/yes/no` normalise to `1/0`; it is applied **before** the mapped flags, so an
   explicit `--set` wins over a flag default (`--prefetch --set INX_PF=0` ⇒ prefetch stays off).
3. **The environment variable itself** — still honoured. A flag just sets the variable, and only
   when it is not already set, which is why (2) can override (1).

`run`, `serve` and `bench` flatten the same `Tunables`, so nearly every flag works in all three;
the `where` column names exceptions only. Values in `<...>` are required, `[=...]` optional
(`--prefetch` alone means true, `--prefetch=false` disables). The tables below therefore cover the
model-serving commands; the other subcommands (`maq`, `requant`, `dist`, `pull`, `ls`, …) each have a
few flags of their own, listed by `inx <sub> --help`.

## Branch-only flags (`qwen3.8_flash_exp`)

| flag | what it is for |
|---|---|
| `--expert-maq` | Path to a .maq archive to serve routed-expert slabs from (random access, decompressed per block) instead of the GGUF mmap. Slower than mmap when the working set fits in page cache; the … |
| `--expert-ram-mb` | LFU RAM cache of hot expert slabs (XeStrata's --resident-budget-gib). MEASURED LOSS on this box: 77.3 -> 112.8 ms/token at 4 GB. Only pays where RAM exceeds the routed set; kept for that … |
| `--gpu-expert-mb` | VRAM budget (MB) for the hot-expert pool; 0/absent = auto (free VRAM after weights and KV, minus 512 MB). Clamped to what actually fits, and the clamp is logged. Measured on Flash-Next: … |
| `--hc-selftest` | qwen4exp only: at every hyper-connection layer, recompute the sub-block input with the batched (chunked-prefill) chain at n_tok=1 and print the difference against the per-token result. The … |
| `--iq512` | AVX-512 IQ2_XXS row kernel (default on). Off = AVX2 path, measured 11.6 -> 6.9 GB/s. |
| `--maq-cache-mb` | RAM (MB) of decompressed .maq superblocks to keep; 0 = no cache. |
| `--odirect-mb` | Budget (MB) for the O_DIRECT expert-slab cache used by the deferred host path; 0 = off (mmap page cache). O_DIRECT reads of scattered expert slabs run 3-5x faster than buffered ones on NVMe … |
| `--overlay` | Attach a requantization overlay GGUF from the `requant` tool; tensors match by name and the source pack is never modified. Biggest single win on a 2-bit pack whose ffn_down slabs are still … |
| `--pf-touch` | Eagerly touch prefetched pages so the fault happens on the prefetch thread instead of the compute thread; 0 = off. |
| `--populate` | Fault prefetched slabs with MADV_POPULATE_READ instead of MADV_WILLNEED (ON by default, `--populate=false` disables): one syscall per slab inside the kernel rather than ~320 trap-per-page … |
| `--prefetch` | Router look-ahead prefetch (ON by default, `--prefetch=false` disables): warm the slabs the next layer's router predicted while this layer computes. Measured Flash-Next: 9.5 -> 10.6 tok/s … |
| `--prof` | Per-token timing split (moe / sync+d2h / cpu_experts / h2d+add / gpu_attn+shexp+other) on stderr. |
| `--q20-kernel` | Route 2-bit Q2_0 expert tensors to the AVX-512 row kernel (default on when the CPU has it). Turning it off runs them through the generic decode loop at ~1.5 GB/s instead of 17, which is a … |
| `--ram-admit` | Misses a slab needs before --expert-ram-mb copies it in; 2 = default, 255 = never admit (isolates the slice-kernel path). |
| `--set` | Set an engine variable from the CLI (repeatable), e.g. `--set INX_RAM_ADMIT=255 --set INX_PROF=1` |
| `--stage` | Per-stage timing for the weight-staging paths (expert fetch, MAQ block reads, expert-ram hit rate); very chatty, one line per layer cluster. |
| `--stream-share` | Fraction of VRAM-miss experts copied into scratch slots and computed on the GPU instead of the host (0 = off, default). Measured on Flash-Next IQ packs: a loss, because the slabs are … |
| `--tail-skip` | LOSSY, XeStrata's STRATA_ROUTE_TAIL_SKIP, 0 = off: a routed expert at this rank or lower that MISSED the VRAM cache contributes zero instead of being read from RAM and computed (no … |

## All flags

### Options

| flag | value | where | description |
|---|---|---|---|
| `--api-key` | — | serve | API key required in `Authorization: Bearer <key>`. [--api-key] |
| `--backend` | — | serve | Backend: auto (GPU when CUDA is built in and a device is present, as `inx run` does), cpu, nvidia, openvino, distributed |
| `--cache-ram` | — | all | Host-RAM prompt cache across requests, MiB (default 8192, -1 = no limit, 0 = off). CPU backend: earlier sequences (KV and recurrent state) stay in RAM and the one sharing the longest prefix with a new prompt is swapped in. GPU … |
| `--cache-type-k` | — | all | K cache type. Allowed: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1. [llama.cpp -ctk/--cache-type-k / vLLM --kv-cache-dtype] |
| `--cache-type-v` | — | all | V cache type. Same allowed set as --cache-type-k. [llama.cpp -ctv/--cache-type-v] |
| `--chat-template` | — | run/serve | Inline Jinja chat-template string. [--chat-template] |
| `--chat-template-file` | — | run/serve | Jinja chat-template file. [--chat-template-file] |
| `--checkpoint-min-step` | — | all | Minimum tokens between checkpoints within one prompt (0 = no minimum). [llama.cpp -cms/--checkpoint-min-step] |
| `--concurrency` | — | bench | [default: 1] |
| `--context-shift` | — | all | Context shift on overflow: when generation reaches -c, drop half of the tokens after --keep and re-rotate the kept keys, then continue (CPU backend, attention-only models; recurrent state cannot shift). Without it generation … |
| `--cpu-moe` | — | all | Keep all MoE expert weights on CPU (format-agnostic, vLLM-style per-expert dispatch when the source format is per-expert; fused when source is fused). [llama-server -cmoe/--cpu-moe] |
| `--cpu-moe-f` | — | all | Force fused-layout CPU MoE storage (llama.cpp `*_exps` regex semantic). Use this when you want the engine to fuse per-expert source tensors into a single 3D slab on load, or to keep GGUF fused experts as-is on CPU |
| `--ctx-checkpoints` | — | all | Recurrent-state checkpoints kept for prefix reuse on hybrid models (CPU session; GPU radix cache pool). [llama.cpp -ctxcp/--ctx-checkpoints] |
| `--flash-attn` | — | all | Flash attention: on \| off \| auto. inx's attention kernels are always fused (flash-style), so on/auto describe it and off is refused. [llama.cpp -fa/--flash-attn] |
| `--frequency-penalty` | — | run/serve | Frequency penalty. [vLLM/OpenAI frequency_penalty] |
| `--gpu-layers` | — | all | Layers to offload to GPU. [llama.cpp --gpu-layers/-ngl/--n-gpu-layers] |
| `--gpu-memory-utilization` | — | all | Fraction of GPU VRAM the engine may use (0.0-1.0). [vLLM --gpu-memory-utilization] |
| `--grammar` | — | run/serve | GBNF grammar string. [llama.cpp --grammar / vLLM --guided-grammar] |
| `--grammar-file` | — | run/serve | GBNF grammar file. [llama.cpp --grammar-file] |
| `--guided-json` | — | run/serve | JSON schema for constrained decoding. [vLLM --guided-json] (`--json-schema` / `-j` lives on SamplingArgs and is the primary spelling.) |
| `--guided-regex` | — | run/serve | Regex for constrained decoding. [vLLM --guided-regex] |
| `--hf` | — | all | Download a GGUF from this HF repo (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF). [llama.cpp -hf] |
| `--hf-file` | — | all | Quant tag / GGUF filename to pick inside --hf repo (e.g. Q4_K_M) |
| `--hf-token` | — | all | Hugging Face access token. [llama-server -hft/--hf-token] Also reads from the `HF_TOKEN` env var if unset on the CLI |
| `--host` | — | serve | Bind host. Default matches llama-server: `127.0.0.1` (`common_params.hostname`) |
| `--ignore-eos` | — | run/serve | Don't stop generation on EOS. [llama.cpp --ignore-eos] |
| `--image` | — | run | Image for the first prompt (needs --mmproj). [llama.cpp --image] |
| `--in-prefix` | — | run | String prepended to each user turn. [llama.cpp --in-prefix] |
| `--in-suffix` | — | run | String appended to each user turn. [llama.cpp --in-suffix] |
| `--inx-prof` | — | all | Per-phase GPU/CPU timing for the forward path (the `INX_PROF=1` output: total / moe / sync+d2h / cpu_experts / h2d+add per token) |
| `--jinja` | — | run/serve | Use the model's embedded Jinja chat template (GGUF tokenizer.chat_template) |
| `--keep` | — | all | Tokens at the start of the context a --context-shift keeps (-1 = half). [llama.cpp -k/--keep] |
| `--kv-f16` | — | all | Shorthand for `--kv-type f16` (the default) |
| `--kv-q4` | — | all | Shorthand for `--kv-type int4` |
| `--kv-q8` | — | all | Shorthand for `--kv-type int8` |
| `--kv-type` | — | all | KV cache element type: `f32`, `f16` (default), `int8` or `int4`. |
| `--load-mode` | — | all | Model loading: auto \| none \| mmap \| mlock \| mmap+mlock \| dio. mlock locks the weights in RAM; none/dio read them into memory (no direct I/O path: plain reads, as llama.cpp falls back to). [llama.cpp -lm/--load-mode] |
| `--log-disable` | — | all | Disable all info logs (matches llama.cpp `--log-disable`) |
| `--min-p` | — | run/serve | Min-p sampling threshold relative to the top token. [--min-p / vLLM min_p] |
| `--mlock` | — | all | Lock the model in RAM (= --load-mode mmap+mlock). [llama.cpp --mlock] |
| `--mmap` | — | all | Memory-map model file. [llama.cpp --mmap, default ON] |
| `--multiple-model` | — | serve | Serve several models from one server, one resident at a time: a request's `model` picks it, loading it (and unloading the previous one) when needed. `all` = every GGUF under the models directory; `a.gguf,qwen3.5:0.8b,...` = … |
| `--n-cpu-moe` | — | all | Keep MoE expert weights of first N layers on CPU. [llama-server -ncmoe/--n-cpu-moe] |
| `--n-hot-expert` | — | all | VRAM budget (MB) for the routed-expert hot cache. |
| `--no-context-shift` | — | all | [llama.cpp --no-context-shift] (the default, accepted) |
| `--no-mmap` | — | all | Disable mmap. [llama.cpp --no-mmap] |
| `--paged-block` | — | all | Positions per KV block when `--paged-kv` is on. Power of two |
| `--paged-kv` | — | all | PagedAttention KV cache (vLLM-style block table indirection). |
| `--presence-penalty` | — | run/serve | Presence penalty. [vLLM/OpenAI presence_penalty] |
| `--reasoning` | — | serve | Reasoning mode: on\|off\|auto. [llama-server -rea/--reasoning] |
| `--reasoning-format` | — | serve | Reasoning format: `none`, `deepseek-legacy`, or `deepseek` (default). Per llama.cpp arg.cpp:3163 — note `auto` is NOT valid here (use `--reasoning auto` instead) |
| `--repeat-last-n` | — | run/serve | Tokens to look back for penalties (-1 = whole ctx, 0 = off). [--repeat-last-n] |
| `--repeat-penalty` | — | run/serve | Repetition penalty (1.0 = disabled). [--repeat-penalty / vLLM repetition_penalty] |
| `--repetitions` | — | bench | Number of repeats (median ± sd reported, after one warm-up). [llama-bench --repetitions] |
| `--rope-freq-base` | — | all | RoPE base frequency (default: the model's). [llama.cpp --rope-freq-base] |
| `--rope-freq-scale` | — | all | RoPE frequency scale (overrides --rope-scale). [llama.cpp --rope-freq-scale] |
| `--rope-scale` | — | all | Context extension factor (scale = 1/N). [llama.cpp --rope-scale] |
| `--rope-scaling` | — | all | RoPE scaling: none \| linear \| yarn (default: the model's metadata). [llama.cpp --rope-scaling] |
| `--seed` | — | run/serve | RNG seed (-1 = random). [llama.cpp -s/--seed / vLLM seed] |
| `--served-model-name` | — | serve | Served model name reported by /v1/models. [vLLM --served-model-name] |
| `--spec-type` | — | all | Spec types, comma-separated: `none\|draft-simple\|draft-eagle3\|draft-mtp\|ngram-simple\|ngram-map-k\|ngram-map-k4v\|ngram-mod\|ngram-cache`. [llama-server --spec-type] |
| `--system` | — | run | System prompt |
| `--temp` | — | run/serve | Sampling temperature (<=0 = greedy argmax). [llama.cpp --temp / vLLM temperature] |
| `--template` | — | run/serve | Built-in template override: chatml\|llama3\|gemma\|mistral\|raw (legacy convenience) |
| `--tokenizer` | — | serve | Tokenizer file path (tokenizer.json). Long-only: `-t` is llama.cpp `--threads` (RuntimeArgs) |
| `--top-k` | — | run/serve | Top-k sampling; keep the k highest-logit tokens (0 = disabled). [--top-k] |
| `--top-p` | — | run/serve | Top-p / nucleus sampling. [--top-p / vLLM top_p] |
| `--typical` | — | run/serve | Locally-typical sampling (1.0 = disabled). [--typical] |
| `--ubatch-size` | — | all | Physical batch: most prompt tokens per forward call. CPU prompt chunk (default 512, as llama.cpp); on the GPU it caps the prefill chunk only when given (a 512 cap made routed-MoE prompts with host experts stream every expert once … |
| `--verify-moe` | — | all | Which MoE implementation the batched/verify path uses. |
| `--yarn-attn-factor` | — | all | YaRN magnitude on cos/sin (default 0.1·ln(factor)+1). [llama.cpp --yarn-attn-factor] |
| `--yarn-beta-fast` | — | all | YaRN low correction dim (default 32). [llama.cpp --yarn-beta-fast] |
| `--yarn-beta-slow` | — | all | YaRN high correction dim (default 1). [llama.cpp --yarn-beta-slow] |
| `--yarn-ext-factor` | — | all | YaRN extrapolation mix (default 1 with yarn). [llama.cpp --yarn-ext-factor] |
| `--yarn-orig-ctx` | — | all | YaRN: context the model was trained on (default: metadata, else its context length). [llama.cpp --yarn-orig-ctx] |

### Expert cache (MoE)

| flag | value | where | description |
|---|---|---|---|
| `--cpu-isa` | — | all | Instruction set for the host MoE kernels: auto (default, best this CPU has) \| scalar \| avx2 \| avx512 (AVX-512BW, no VNNI) \| avx512-vnni; on ARM: neon (no sdot) \| dotprod (no i8mm). A tier the CPU lacks falls back to the best … |
| `--defer-misses` | `DEFER_MISSES` | all | Expert Deferral: compute cache-missing experts on the host from RAM instead of promoting 2 MB over PCIe (PCIe is ~10x slower than DDR5). |
| `--dist-mem-gb` | — | all | Memory (GB) this node offers to a distributed ring (default: MemAvailable on Linux/Android, total RAM on macOS/Windows). |
| `--dist-timeout-s` | — | all | Seconds the head waits for a distributed worker's reply before treating it as lost (reconnect + replay). Default 180; 0 = wait forever. A phone that sleeps or leaves Wi-Fi otherwise stalls generation indefinitely. |
| `--dist-token` | — | all | Shared secret for distributed nodes (--peers, --discover, --expert-peers, inx worker). Prefer the INX_DIST_TOKEN env var to keep it out of `ps`. |
| `--expert-maq` **branch** | — | all | Path to a .maq archive to serve routed-expert slabs from (random access, decompressed per block) instead of the GGUF mmap. Slower than mmap when the working set fits in page cache; the point is fitting a bigger model. |
| `--expert-peers` | — | all | Expert parallelism over the network: comma-separated `inx worker` addresses that each hold a memory-weighted share of every MoE layer's routed experts. A miss on a remote expert sends its 8 KB activation and gets the weighted … |
| `--expert-q4k` | `EXPERT_Q4K` | all | LOSSY: requantize Q6_K routed experts to Q4_K at load. ~13% less expert traffic and ~15% more resident experts in the same VRAM. Off by default - costs accuracy. |
| `--expert-ram-mb` **branch** | — | all | LFU RAM cache of hot expert slabs (XeStrata's --resident-budget-gib). MEASURED LOSS on this box: 77.3 -> 112.8 ms/token at 4 GB. Only pays where RAM exceeds the routed set; kept for that case and for the control it provides. |
| `--gpu-expert` | `GPU_EXPERT` | all | Enable routed-expert offload: stage the top-k experts in VRAM instead of host RAM. Off by default - only helps when the model does not fit in VRAM (measured 1.8x on an 8 GB card with a 35B MoE). Size it with --n-hot-expert. |
| `--gpu-expert-mb` **branch** | — | all | VRAM budget (MB) for the hot-expert pool; 0/absent = auto (free VRAM after weights and KV, minus 512 MB). Clamped to what actually fits, and the clamp is logged. Measured on Flash-Next: pool size is NOT a lever (2126 vs 2524 MB … |
| `--iq512` **branch** | — | all | AVX-512 IQ2_XXS row kernel (default on). Off = AVX2 path, measured 11.6 -> 6.9 GB/s. |
| `--maq-cache-mb` **branch** | — | all | RAM (MB) of decompressed .maq superblocks to keep; 0 = no cache. |
| `--mmproj` | — | all | Multimodal projector GGUF (llama.cpp --mmproj): the vision tower for image input. Supported: qwen3vl_merger (Qwen3.5 / 3.6 / 3.8, Ornith, Unsloth mmproj-F16/BF16). Images run on the CPU; the text model on CPU or GPU. |
| `--moe-threads` | — | all | Rayon threads for the host MoE GEMV; 0 = all cores. |
| `--mtp-expert-mb` | — | all | VRAM budget (MB) for the MTP drafter's own expert pool, kept separate so drafting never evicts the trunk's hot experts. |
| `--mtp-model` | — | all | Separate GGUF holding the MTP / NextN layer (Unsloth's `MTP/mtp-<model>-Q4_0.gguf` for quants that ship without it); merged into the model at load. Found automatically in `MTP/` beside the model when --spec-type draft-mtp is on … |
| `--odirect-mb` **branch** | — | all | Budget (MB) for the O_DIRECT expert-slab cache used by the deferred host path; 0 = off (mmap page cache). O_DIRECT reads of scattered expert slabs run 3-5x faster than buffered ones on NVMe (1.1 -> 3.4-5.0 GB/s here); the cache … |
| `--overlay` **branch** | — | all | Attach a requantization overlay GGUF from the `requant` tool; tensors match by name and the source pack is never modified. Biggest single win on a 2-bit pack whose ffn_down slabs are still 4.5 bpw: requant -m shard2.gguf -o … |
| `--override-tensor` | — | all | llama.cpp -ot: `<regex>=<buffer>[,...]`, e.g. `\.ffn_.*_exps\.=CPU` keeps every routed-expert slab in host RAM (Unsloth's recommended MoE setup), `blk\.[0-9]\.ffn_.*_exps=CPU` only layers 0-9; `=CUDA0` keeps matches in VRAM. inx … |
| `--parallel` | — | all | serve: concurrent requests (llama-server -np), 2..8, or up to 64 on models whose batch step runs on the tensor-core GEMM (qwen35 family). Each gets its own paged KV slot and all active ones advance together through one batched … |
| `--parallel-prefill-chunk` | — | all | serve --parallel: prompt tokens a new request prefills per scheduler step (chunked prefill), so streams already decoding keep producing tokens while a long prompt is admitted; default 256. With nothing decoding the whole prompt … |
| `--pf-touch` **branch** | — | all | Eagerly touch prefetched pages so the fault happens on the prefetch thread instead of the compute thread; 0 = off. |
| `--pin-experts-mb` | — | all | Page-lock routed-expert slabs so promotion H2D is DMA instead of a host-blocking staged copy. Budget in MB;0=off. Costs physical RAM. Keep 0 when the routed experts do not fit: the lock is taken by layer order, and locked cold … |
| `--populate` **branch** | `POPULATE` | all | Fault prefetched slabs with MADV_POPULATE_READ instead of MADV_WILLNEED (ON by default, `--populate=false` disables): one syscall per slab inside the kernel rather than ~320 trap-per-page faults. Measured on Flash-Next: … |
| `--prefetch` **branch** | `PREFETCH` | all | Router look-ahead prefetch (ON by default, `--prefetch=false` disables): warm the slabs the next layer's router predicted while this layer computes. Measured Flash-Next: 9.5 -> 10.6 tok/s and TTFT 8.95 -> 4.81 s. |
| `--prefill-chunk` | — | all | Prompt chunk (tokens) for routed-MoE prefill with --gpu-expert; default 4096. Each chunk streams every expert layer once, so wider chunks move fewer bytes per prompt, but each extra token of width reserves ~130 KB of VRAM from … |
| `--prefill-cpu-share` | — | all | Routed-MoE prompt chunks up to 1024 tokens: the host computes, from RAM and alongside the GPU, the non-resident experts few tokens route to (no PCIe copy). auto (default) balances both sides per layer; 0 = off; or a fixed … |
| `--q20-kernel` **branch** | — | all | Route 2-bit Q2_0 expert tensors to the AVX-512 row kernel (default on when the CPU has it). Turning it off runs them through the generic decode loop at ~1.5 GB/s instead of 17, which is a 20-40%% decode loss on a pack with Q2_0 … |
| `--ram-admit` **branch** | — | all | Misses a slab needs before --expert-ram-mb copies it in; 2 = default, 255 = never admit (isolates the slice-kernel path). |
| `--repack` | `REPACK` | all | Rewrite Q4_K expert slabs into the x8 CPU layout at load (host path only). |
| `--spinpool` | — | all | Size of the MoE worker spin pool; 0 = Rayon default. |
| `--stream-share` **branch** | — | all | Fraction of VRAM-miss experts copied into scratch slots and computed on the GPU instead of the host (0 = off, default). Measured on Flash-Next IQ packs: a loss, because the slabs are pageable so the copy stages through a pinned … |
| `--tail-skip` **branch** | — | all | LOSSY, XeStrata's STRATA_ROUTE_TAIL_SKIP, 0 = off: a routed expert at this rank or lower that MISSED the VRAM cache contributes zero instead of being read from RAM and computed (no renormalisation). Measured Flash-Next: +5-7% … |
| `--validate-moe-batch` | — | all | Self-check the batched MoE forward: run one routed layer as N single-token calls vs one batched call, report divergence and speedup. Needs --gpu-expert. |
| `--zero-copy-experts` | `ZERO_COPY_EXPERTS` | all | Decode reads cache-missing experts straight from page-locked host RAM inside the GPU kernels (needs --pin-experts-mb covering all experts), so a token routes with no host sync. Wins only when PCIe is fast relative to host RAM … |

### KV cache

| flag | value | where | description |
|---|---|---|---|
| `--kv-cache` | — | all | KV cache policy: full (default) \| opusedge. OpusEdge keeps a telemetry-scored subset of the KV (native SSM/DeltaNet Δ, RMS-drift Δ_proxy, MoE router importance) in a pool of --opusedge-budget tokens; evicted tokens free real … |
| `--no-prefix-cache` | `NO_PREFIX_CACHE` | all | Disable prefix reuse between requests (every prompt is prefilled from scratch). For A/B checks. |
| `--opusedge-budget` | — | all | OpusEdge: KV tokens kept resident (default ctx/8, the paper's 87.5% eviction point). CAL scales it per task tier. |
| `--opusedge-cal` | — | all | OpusEdge Contextual Accuracy Locking tier: auto (classify the prompt) \| code \| reasoning \| chat \| summarize \| off \| <S_k number>. |
| `--opusedge-decay` | — | all | Heavy policy: per-token decay of each position's attention mass (1.0 = H2O cumulative, e.g. 0.95 = exponential moving average / attention momentum). |
| `--opusedge-delta-ar-k` | — | all | Delta-AR: history tokens each query attends to (default budget/2). |
| `--opusedge-ghost` | — | all | Ghost tier: demote evicted tokens to int4 (keys per-channel, values per-token) instead of deleting them; capacity per layer = this multiple of the layer budget (0 = off). Needs the f16 KV cache. |
| `--opusedge-layers` | — | all | Layer-asymmetric eviction: how the budget is spread over depth. flat (default) \| pyramid (more KV in lower layers, PyramidKV) \| inverse (more in upper layers) \| split (bottom third: 0.3x budget under recency; upper layers … |
| `--opusedge-oracle` | — | all | MTP lookahead oracle weight (models with an MTP/NextN head; heavy policy): the drafter's attention one position ahead is added to every layer's heavy-hitter score. 0 = off. |
| `--opusedge-policy` | — | all | OpusEdge retention policy: auto (from the model's signals) \| selkv \| denseevic \| gakv \| moe \| smsa \| heavy (H2O attention mass; see --opusedge-decay) \| random \| recency. |
| `--opusedge-primitives` | — | all | Extra OpusEdge primitives, comma-separated: delta-ar (top-K Δ attention routing), eb-ar (entropy-buffered budget). |
| `--opusedge-recent` | — | all | OpusEdge protected rolling window of recent tokens. Default 64. |
| `--opusedge-sink` | — | all | OpusEdge protected initial tokens (attention sinks / system prompt). Default 4. |
| `--opusedge-snapshot` | — | all | OpusEdge Reasoning Snapshot: JSONL audit log of every eviction decision. |
| `--paged-shuffle` | `PAGED_SHUFFLE` | all | Shuffle paged block order to spread physical pages. |
| `--radix-cache` | `RADIX_CACHE` | all | SGLang-style radix prefix cache: KV of earlier requests (system prompts, other conversations, shared documents) is kept in a paged pool and reused by any later request that starts with it; least-recently-used prefixes are evicted … |
| `--radix-ckpts` | — | all | Recurrent-state checkpoints the radix cache keeps for hybrid models (default: as many as fit in 512 MB, 2..64). |

### MTP / NextN drafter

| flag | value | where | description |
|---|---|---|---|
| `--mtp-depth` | — | all | Drafts per round (1..4). Each extra draft chains the module on its own post-norm output; measured on Ornith-35B: 0.63-0.79 / 0.71-0.84 / 0.84-0.94 accepted per round at depth 1 / 2 / 3. |
| `--mtp-gpu` | `MTP_GPU` | all | Run the drafter on the GPU: draft 25 ms -> 2 ms. Same graph, same weights, dims derived from the GGUF. |
| `--mtp-headtop5` | `MTP_HEADTOP5` | all | Log the drafter's top-5 logits (pulls the logit row to the host). |
| `--mtp-reset` | `MTP_RESET` | all | Reset the drafter KV each round instead of truncating to the committed prefix. Debug switch for cache desync. |
| `--mtp-selftest` | `MTP_SELFTEST` | all | Assert the drafter reproduces the trunk argmax on a warm slot - the oracle that caught the stub-norm bug. |
| `--mtp-shared` | `MTP_SHARED` | all | Shared GPU/CPU MTP: implies --spec-type draft-mtp, --mtp-gpu and --defer-misses. GPU drafts and verifies the anchor column plus every VRAM-resident expert; the CPU computes the draft columns' expert misses from RAM concurrently … |
| `--mtp-verify` | `MTP_VERIFY` | all | Verify drafts against the trunk (on = correct, off = draft and hope). |
| `--prefill-verify` | `PREFILL_VERIFY` | all | Debug: after a batched prefill, recompute the prompt per token (mmvq on and off) and print how far the final logits differ. |
| `--spec-draft-n-max` | — | all | Max drafts per n-gram chain verify. |

### Kernel selection / numerics

| flag | value | where | description |
|---|---|---|---|
| `--allow-experimental-arch` | `ALLOW_EXPERIMENTAL_ARCH` | all | Allow architectures still marked experimental. |
| `--f32-down` | `F32_DOWN` | all | Force f32 down-projections. |
| `--force-fused-q5-0` | `FORCE_FUSED_Q5_0` | all | Force the fused Q5_0 mmvq path. |
| `--force-giant-kernels` | `FORCE_GIANT_KERNELS` | all | Force the many-rows-per-warp GEMV kernels. |
| `--fused-down` | `FUSED_DOWN` | all | Fuse the down-projection residual add into the GEMV. |
| `--kernel-quiet` | `KERNEL_QUIET` | all | Suppress per-kernel compile logs. |
| `--load-all-kernels` | `LOAD_ALL_KERNELS` | all | Compile every kernel module, not only the ones this model uses. |
| `--mmvq-nwarps` | — | all | Warps per mmvq block. |
| `--no-bias` | `NO_BIAS` | all | Ignore bias tensors when present. |
| `--no-fa-v2` | `NO_FA_V2` | all | Disable the FA2 decode attention kernel. |
| `--no-fused-ffn` | `NO_FUSED_FFN` | all | Disable the fused FFN path. |
| `--no-fused-q5-0-mmvq` | `NO_FUSED_Q5_0_MMVQ` | all | Disable the fused Q5_0 mmvq gate/up kernel. |
| `--no-graph` | `NO_GRAPH` | all | Never capture or replay CUDA graphs (bisect harness). |
| `--no-mmvq` | `NO_MMVQ` | all | Disable the mmvq quantized GEMV fast path. |
| `--no-n2-batch` | `NO_N2_BATCH` | all | Disable the 2-token batched decode path. |
| `--no-nrows2` | `NO_NROWS2` | all | Disable the 2-rows-per-warp mmvq variant. |
| `--no-prefill-batch` | `NO_PREFILL_BATCH` | all | Disable batched prefill. |
| `--no-qwen-graph` | `NO_QWEN_GRAPH` | all | Disable graph capture for the qwen35 MoE path only. |
| `--no-qwen-prefill-batch` | `NO_QWEN_PREFILL_BATCH` | all | Disable batched prefill for qwen35 only. |
| `--prefill-n` | — | all | Columns per prefill chunk, clamped to the kernel maximum (8). |
| `--rope-interleaved` | `ROPE_INTERLEAVED` | all | Interleaved (IM) RoPE pair layout instead of split-half. |

### Diagnostics

| flag | value | where | description |
|---|---|---|---|
| `--bench-trace` | `BENCH_TRACE` | all | Extra bench tracing. |
| `--cpu-oracle` | `CPU_ORACLE` | all | Run the CPU oracle beside the GPU path and compare. |
| `--cpu-trace` | `CPU_TRACE` | all | Trace the CPU reference forward. |
| `--dbg` | `DBG` | all | General engine debug chatter. |
| `--debug-mamba` | `DEBUG_MAMBA` | all | Trace Mamba/SSM state transitions. |
| `--debug-mitm` | `DEBUG_MITM` | all | MITM GPU-vs-CPU comparison at every op; prints the first divergence. |
| `--debug-tokens` | `DEBUG_TOKENS` | all | Verbose token and layer tracing. |
| `--dim-probe` | `DIM_PROBE` | all | Probe and print inferred tensor dims. |
| `--dump-act` | `DUMP_ACT` | all | Dump activations to disk. |
| `--gpu-expert-debug-live` | `GPU_EXPERT_DEBUG_LIVE` | all | Print expert-cache hit/miss per token. |
| `--hc-selftest` **branch** | `HC_SELFTEST` | all | qwen4exp only: at every hyper-connection layer, recompute the sub-block input with the batched (chunked-prefill) chain at n_tok=1 and print the difference against the per-token result. The oracle for the batched prefill work; … |
| `--inspect-all` | `INSPECT_ALL` | all | inspect: dump every tensor instead of a sample. |
| `--mitm` | `MITM` | all | Dump activations for offline comparison. |
| `--n2-debug` | `N2_DEBUG` | all | Trace the 2-token batched path. |
| `--prof` **branch** | `PROF` | all | Per-token timing split (moe / sync+d2h / cpu_experts / h2d+add / gpu_attn+shexp+other) on stderr. |
| `--rayon-diag` | `RAYON_DIAG` | all | Print Rayon thread-pool diagnostics. |
| `--set` **branch** | — | all | Set an engine variable from the CLI (repeatable), e.g. `--set INX_RAM_ADMIT=255 --set INX_PROF=1` |
| `--stage` **branch** | `STAGE` | all | Per-stage timing for the weight-staging paths (expert fetch, MAQ block reads, expert-ram hit rate); very chatty, one line per layer cluster. |
| `--trace-launch` | `TRACE_LAUNCH` | all | Log every kernel launch. |
| `--validate-kernels` | `VALIDATE_KERNELS` | all | Numerically validate every compiled kernel at startup. |

### Distributed

| flag | value | where | description |
|---|---|---|---|
| `--discover` | — | all | Listen this many seconds for workers announcing themselves on the LAN (UDP broadcast, port 50051) and add them to the ring |
| `--peers` | — | all | Worker addresses (`host:port`, comma-separated) that join this run's layer ring. Layers are split by each node's offered memory |


## How this file was generated

The per-flag descriptions and command lists come from the built binary, not from
memory:

```bash
./target/release/inx run   --help > /tmp/h_run.txt
./target/release/inx serve --help > /tmp/h_serve.txt
./target/release/inx bench --help > /tmp/h_bench.txt
# then parsed into (group, flag, value, help) and merged across the three
```

The branch split is a set difference over `crates/infernix-api/src/main.rs`, so
it is exact rather than a guess:

```bash
for b in master qwen3.8_flash_exp; do
  git show $b:crates/infernix-api/src/main.rs \
    | grep -oE '"[a-z0-9][a-z0-9-]*" =>' | sed 's/" =>//;s/"//g' | sort -u
done            # 199 on master, 217 on qwen3.8_flash_exp, 0 master-only
```

Re-run both after adding a flag; a flag without a row here is a documentation
bug, and a row without a flag is worse.
