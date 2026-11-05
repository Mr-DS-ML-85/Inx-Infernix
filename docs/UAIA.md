[← README](../README.md)

# UAIA — the specification inx implements

> **UAIA** (Unified AI Inference Architecture) is to AI inference what CUDA is
> to compute: a single, layered, vendor-neutral contract that hardware
> backends, model architectures, and serving frontends can all target.
> **`inx`** is the reference implementation — pure Rust, custom CUDA kernels,
> zero C/C++/Python deps. The CLI is drop-in for both `llama.cpp` and `vLLM`.

📖 **Read the spec:** [`UAIA_SPECIFICATION.md`](../UAIA_SPECIFICATION.md) (v0.1.0 draft)
📊 **Published conformance reports:** [`conformance/`](../conformance/)
🦀 **ABI crate (zero deps):** [`crates/uaia/`](../crates/uaia/)

```
┌──────────────────────────────────────────────────────────────────────┐
│  L6  Serving Frontend     OpenAI / Anthropic / Ollama / gRPC         │
│  L5  Orchestration        continuous batch • prefix cache • LoRA     │
│  L4  Model Runtime        Llama • Qwen • Gemma • Phi • MoE • Mamba   │
│  L3  Compute Primitives   GEMV • flash attn • RoPE • RMSNorm         │
│  L2  Memory + KV Cache    PagedAttention • block alloc • prefix dedup│
│  L1  Hardware Backend     CUDA • ROCm • Metal • Vulkan • WebGPU • CPU│
└──────────────────────────────────────────────────────────────────────┘
            UAIA — published spec, mechanical conformance tests
                  inx — reference implementation (Apache-2.0 / MIT)
```

**The win condition isn't "inx beats vLLM."** It's *"inx and vLLM both publish
UAIA-CORE conformance reports, and a user can swap them under one bench
harness without rewriting clients."* That's the CUDA-of-inference story.

---

## Why this matters now

Every modern inference engine — vLLM, llama.cpp, TensorRT-LLM, MLX, Ollama,
TGI, SGLang — reinvents the same six layers from scratch. Hardware vendors
end up writing one backend per engine. Model architectures get ported N
times. Users can't swap engines without rewriting clients.

UAIA defines that stack **once**, with:

- A **published spec** ([UAIA_SPECIFICATION.md](../UAIA_SPECIFICATION.md)) with
  four conformance levels (CORE/STD/FULL/EXT).
- An **ABI crate** ([crates/uaia](../crates/uaia/)) with the trait surface.
  Zero heavy deps — adopters don't inherit our CUDA / tokio / axum choices.
- A **mechanical conformance check** (`inx conformance`) that produces TOML
  reports anyone can reproduce by running the same command.
- An **external-endpoint probe** (`inx conformance --against <url>`) that
  benches any OpenAI-compatible engine — vLLM, llama-server, Ollama, TGI,
  SGLang — under the same harness.

Without UAIA, "X tok/s on vLLM" and "Y tok/s on llama.cpp" aren't comparable
numbers — they measure different things on different hardware with different
prompts. UAIA fixes that with one harness, one schema, one definition of
`decode_real`, and one definition of `% of DRAM ceiling`.

---
