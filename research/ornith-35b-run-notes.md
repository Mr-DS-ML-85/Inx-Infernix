# Ornith-1.5-35B on this box — research summary

Searched 2026-10-16 via SearchOS against ggml-org/llama.cpp docs (build.md,
multimodal.md, tools/server/README.md), AtomicChat's local-run guide, and
HuggingFace/ModelScope model cards. All claims below are from those sources.

## The model

`Ornith-1.5-35B-A3B` (DeepReinforce, released 2026-08-19, MIT license).

| Spec | Value |
|---|---|
| Total params | 34.7 B |
| Active per token | ~3 B — 8 of 256 routed experts + 1 shared expert |
| Architecture | MoE, hybrid attention: 30 linear-attention + 10 full-attention layers |
| Layers | 40 |
| Context | 262,144 native, extensible to 1 M |
| Modalities | Text **and image** |
| Reasoning | thinking block on by default, switchable off |
| Q4_K_M size (official) | 21.7 GB |

The A3B naming is the whole story: **speed follows the 3B, memory follows the
35B.** Every expert must be resident because the router picks a different eight
of 256 on each token. The hybrid attention matters too — only 10 of 40 layers
keep a real KV cache, so context cost grows far slower than a typical 35B.

Local file `/run/media/irfan/models/Ornith-1.5-35B-Q4_K_M.gguf` is 21,713,462,848
bytes, matching the official ornith-ai Q4_K_M exactly (there are three
publishers of a file called Q4_K_M: ornith-ai 21.7 GB, bartowski 21.9 GB,
AtomicChat 21.2 GB — same label, different sizes).

`/run/media/irfan/models/mmproj-Ornith-1.5-35B-BF16.gguf` (902 MB) is the
multimodal projector, shared by all quants.

## Hardware reality (corrected)

My first read of this box was wrong in two ways:

- **There is a GPU**: NVIDIA GeForce RTX 4060, 8 GB. (`nvidia-smi` lists it.)
- **The model is on NVMe** (`/dev/nvme0n1p5`, ext4), not a slow external disk.
- CPU: Ryzen 7 7700, 16 threads. CUDA 13.1 toolkit installed at
  `/usr/local/cuda-13.1` with `nvcc` on PATH.

RAM: 29 GB total, 18 GB used, **~10 GB free**.

### The memory arithmetic

| Path | Requirement |
|---|---|
| Whole model on the 4060 | 21.7 GB > 8 GB VRAM — impossible |
| `--cpu-moe` (all experts in RAM) | ~20 GB free RAM needed, ~93% of weights are experts |
| Available now | ~10 GB free |

So a straight `--cpu-moe` run needs ~10 GB more RAM than is free. Options, in
order of preference:

1. **Free RAM**, then `--cpu-moe`. Needs ~20 GB free.
2. **`--n-cpu-moe N`** — put the first N layers' experts in RAM, the rest in
   VRAM. Splits the requirement; tunable to whatever RAM we can free.
3. `--cpu-moe` + accept swap. Slow, and NVMe swap at 35 B weights is painful.

## Flag mapping (this matters)

`--no-mmap` **no longer exists** in current llama.cpp. Loading mode is now:

```
-lm, --load-mode MODE   auto | none | mmap | mlock | mmap+mlock | dio
```

- `auto` — mmap unless a device does not support it (default)
- `none` — no mmap, read the whole file into RAM — **this is the old
  `--no-mmap`**, and it requires the full 21.7 GB resident in RAM
- `mlock` — same RAM requirement, plus pinned so the OS cannot page it out

`--cpu-moe` is unchanged: `-cmoe, --cpu-moe`, env `LLAMA_ARG_CPU_MOE`. With
mmap on, llama.cpp emits an explicit warning:

> `tensor overrides to CPU are used with mmap enabled — consider using
> --no-mmap for better performance`

That warning is about mmap paging expert tensors back in on each access, which
on NVMe is far less of a problem than the same warning on a spinning disk or
network mount.

KV cache quantisation, both flags independently:

```
-ctk, --cache-type-k TYPE   f32 f16 bf16 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1
-ctv, --cache-type-v TYPE   (same set)
```

Multimodal (both llama-server and llama-mtmd-cli):

```
-m model.gguf --mmproj mmproj-Ornith-1.5-35B-BF16.gguf
--no-mmproj-offload     keep the projector on CPU instead of offloading to GPU
```

`llama-server` serves vision through the OpenAI-compatible
`/v1/chat/completions` route, so two agents can share one server with image
content blocks and no separate binary.

## Build

`ggml-org/llama.cpp` was already cloned at
`/home/irfan/Desktop/infernix-rs/research/inference-engines/llama.cpp`
(commit 6afa9a31) but had never been built — no `build/`, no binaries.

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_NATIVE=ON \
  -DGGML_LTO=ON \
  -DGGML_FAST_MATH=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_CURL=OFF

cmake --build build --config Release -j "$(nproc)" \
  --target llama-server llama-mtmd-cli llama-cli
```

Configure picked `CMAKE_CUDA_ARCHITECTURES=89-real`, matching the 4060, and
`-march=native` for the 7700. Targets are the three that matter: `llama-server`
(both agents share one instance), `llama-mtmd-cli` (vision verification
without a server), `llama-cli`.

## What to do about the two-agent split

`--cpu-moe` keeps every expert on the CPU, which costs ~10–20x decode per
offloaded layer per the CPU-MoE analysis. Running two agents against one server
amortises that cost — one weight set, two contexts. That is the right shape for
capify's page-agent (outer, intent) and main-agent (inner, action) split, and
it is why a single shared `llama-server` is preferable to two processes.
