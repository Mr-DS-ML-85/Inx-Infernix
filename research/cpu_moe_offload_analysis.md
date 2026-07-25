# `--cpu-moe` Implementation Analysis: llama.cpp vs vLLM

**Date:** 2026-06-21
**Sources:**
- `/home/irfan/Desktop/llama.cpp/common/arg.cpp:2336-2357` (CLI)
- `/home/irfan/Desktop/llama.cpp/common/common.h:1035-1043` (regex)
- `/home/irfan/Desktop/llama.cpp/src/llama-model-loader.cpp:1155-1190` (loader integration)
- `/home/irfan/Desktop/vllm/vllm/model_executor/offloader/{base,uva,prefetch}.py`
- `/home/irfan/Desktop/vllm/vllm/model_executor/layers/fused_moe/cpu_fused_moe.py`

**Why this doc:** For the inx Qwopus-3.6-on-4060 path, the routed-MoE block is 18.7 GB. To run on an 8 GB card, those expert weights must live on CPU RAM. This analysis captures how both reference engines solve that problem, so inx's eventual `--n-cpu-moe` wiring is designed correctly.

---

## 1. llama.cpp — pattern-driven buffer-type override (~25 LOC of feature code)

### Pattern definition (`common/common.h:1035`)

```cpp
const char * const LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";

inline std::string llm_ffn_exps_block_regex(int idx) {
    return string_format("blk\\.%d%s", idx, LLM_FFN_EXPS_REGEX);
}

inline llama_model_tensor_buft_override llm_ffn_exps_cpu_override() {
    return { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() };
}
```

- One regex matches every routed-MoE expert tensor in any layer: `blk.<N>.ffn_{up,down,gate,gate_up}_<ch|>exps.weight`
- Per-layer regex variant for the `--n-cpu-moe N` form (first N layers)

### CLI registration (`common/arg.cpp:2336-2357`)

```cpp
add_opt(common_arg(
    {"-cmoe", "--cpu-moe"},
    "keep all Mixture of Experts (MoE) weights in the CPU",
    [](common_params & params) {
        params.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
    }
).set_env("LLAMA_ARG_CPU_MOE"));

add_opt(common_arg(
    {"-ncmoe", "--n-cpu-moe"}, "N",
    "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU",
    [](common_params & params, int value) {
        if (value < 0) throw std::invalid_argument("invalid value");
        for (int i = 0; i < value; ++i) {
            static std::list<std::string> buft_overrides;  // string-lifetime owner
            buft_overrides.push_back(llm_ffn_exps_block_regex(i));
            params.tensor_buft_overrides.push_back({
                buft_overrides.back().c_str(),
                ggml_backend_cpu_buffer_type()
            });
        }
    }
).set_env("LLAMA_ARG_N_CPU_MOE"));
```

Both flags ultimately produce **`std::vector<llama_model_tensor_buft_override>`** where each entry is `{ regex_pattern, buffer_type }`.

### Loader integration (`src/llama-model-loader.cpp:1155-1183`)

For every tensor being loaded:

```cpp
ggml_backend_buffer_type_t buft = nullptr;

if (tensor_buft_overrides) {
    std::string tensor_name = tn.str();
    for (const auto * overrides = tensor_buft_overrides;
         overrides->pattern != nullptr; ++overrides) {
        std::regex pattern(overrides->pattern);
        if (std::regex_search(tensor_name, pattern)) {
            if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                // when overriding to a CPU buffer, consider the extra buffer types
                // (e.g. AVX2/AVX-512-optimized CPU bufts via select_weight_buft)
                buft = select_weight_buft(hparams, t_meta, op, buft_list_cpu);
                if (use_mmap) {
                    LLAMA_LOG_WARN(
                        "tensor overrides to CPU are used with mmap enabled — "
                        "consider using --no-mmap for better performance\n");
                }
            } else {
                buft = overrides->buft;
            }
            break;
        }
    }
}

if (!buft) {
    buft = select_weight_buft(hparams, t_meta, op, buft_list);  // default device
}
```

Each tensor gets tagged with a buffer type *at load time*. From that point on, the **GGML backend scheduler handles everything** — when the forward graph executes, ops consume their tensors from whatever device owns them, and the scheduler inserts the necessary cross-device copies.

### Why this is elegant

- **No MoE-specific forward code**. The MoE routing kernel still runs on GPU; experts compute on whichever device their weights live on; the scheduler handles marshaling.
- **One regex** describes a class of tensors universally.
- **Per-layer granularity** for free (`blk\.N\.` prefix).
- **Composable with other overrides**: you could put expert layer 0–10 on GPU 0, 11–20 on GPU 1, 21+ on CPU.
- **mmap interaction**: warns user — on mmap the OS pages tensor data; when GGML wants to read it the page may need to be brought back into RAM each time. `--no-mmap` is recommended for offload.

### Cost / limitations

- **CPU MoE compute is slow** — uses GGML's CPU SIMD path (AVX2/AVX-512). For a 256-expert top-8 MoE, you're running 8 small GEMVs per token on CPU. Bandwidth: ~50–100 GB/s on modern desktop DDR5 vs 3.35 TB/s HBM. Decode slows by ~10–20× per layer that's offloaded.
- **PCIe transfer of intermediate activations** for cross-device hops (router → expert → output). For a 7B-equivalent active model, ~2 KB per token per layer over PCIe.
- **Net effect on Qwopus 3.6 / RTX 4060**: estimated 5–15 tok/s decode (vs 200+ if model fit on GPU). Workable for usage; not "production fast."

---

## 2. vLLM — generic offloader + specialized CPU MoE kernel (~500 LOC)

vLLM splits the problem into **two abstraction layers**:

### Layer A — generic offloader (`vllm/model_executor/offloader/`)

```python
def create_offloader(offload_config):
    if offload_config.offload_backend == "auto":
        if prefetch.offload_group_size > 0:
            backend = "prefetch"
        elif uva.cpu_offload_gb > 0:
            backend = "uva"
        else:
            return NoopOffloader()
    ...
```

Two backends:

#### UVA — Unified Virtual Addressing (`offloader/uva.py`)

- Parameters live in **pinned CPU memory**
- CUDA gets **UVA pointers** that the GPU dereferences directly via PCIe
- Zero-copy from the API standpoint; PCIe-bound in reality
- Falls back to `torch.func.functional_call`-based on-demand transfers when UVA isn't available

```python
class UVAOffloader(BaseOffloader):
    def __init__(self, cpu_offload_max_bytes, cpu_offload_params):
        self.cpu_offload_max_bytes = cpu_offload_max_bytes
        self.cpu_offload_bytes = 0
        self.cpu_offload_params = cpu_offload_params or set()
        self.pin_memory = should_pin_memory()
        self.uva_offloading = (
            is_uva_available()
            and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        )
```

Selective offload via `cpu_offload_params: set[str]` — name segments that filter which params are eligible.

#### Prefetch backend (`offloader/prefetch.py`)

- Async **group-based prefetching**: stages a group of layers' params from CPU→GPU ahead of compute
- Hides PCIe transfer behind ongoing GPU work
- Better for very large models where pure UVA would saturate PCIe

### Layer B — specialized CPU MoE kernel (`fused_moe/cpu_fused_moe.py`)

Two implementations selected at construction time:

#### `SGLFusedMOE` — sgl-kernel CPU path

Wraps `fused_experts_cpu` from `vllm._custom_ops`:

```python
return fused_experts_cpu(
    x,                                  # hidden state
    layer.w13_weight,                   # combined gate+up
    layer.w2_weight,                    # down
    topk_weights, topk_ids,             # router output
    False,                              # inplace
    CPUQuantMethod.UNQUANT,             # quantization mode
    None, None, None, None,             # scale/zero/block parameters
    None, None, None, None,             # extra knobs
    True,                               # is_vnni — Intel AVX-512 VNNI
)
```

`is_vnni=True` enables Intel's **VNNI INT8 dot-product** instructions — significantly faster than naive float matmul for quantized weights.

#### `CPUFusedMOE` — torch-native fallback

```python
def __init__(self, layer):
    use_grouped_gemm, isa = self.check_grouped_gemm(layer)
    if use_grouped_gemm:
        self.forward_method = self.forward_grouped_gemm
        self.init_moe_grouped_gemm(layer=layer)
    else:
        self.forward_method = self.forward_torch
        self.init_moe_torch(layer=layer)
```

- **Grouped GEMM path**: launches one big batched matmul per layer instead of one matmul per expert. Much faster on CPU.
- **Plain torch fallback**: when ISA doesn't support grouped GEMM.

### Integration in `unquantized_fused_moe_method.py`

```python
self.cpu_fused_moe = cpu_fused_moe.CPUFusedMOE(layer)
...
# In forward:
return self.cpu_fused_moe(
    layer, x,
    use_grouped_topk, top_k,
    router_logits, renormalize,
    ...
)
```

The MoE layer detects "I'm on CPU" and dispatches to the CPU op. Hidden state crosses PCIe; expert outputs cross PCIe back.

---

## 3. Comparison table

| Aspect | llama.cpp | vLLM |
|---|---|---|
| **Configuration** | `--cpu-moe` (all) or `--n-cpu-moe N` (first N layers) | `--cpu-offload-gb N` + `cpu_offload_params` name filter |
| **Granularity** | Per-layer-index regex (`blk\.N\.ffn_*_exps`) | Byte budget + per-parameter-name filter |
| **Mechanism** | Tensor-tagged-by-device + GGML backend scheduler auto-routes | UVA pointers OR async prefetch + specialized CPU MoE forward op |
| **CPU compute** | GGML CPU backend (existing SIMD matmul, INT8 dp4a) | `fused_experts_cpu` with VNNI + grouped GEMM |
| **Forward path** | Backend scheduler inserts copies transparently | Explicit `cpu_fused_moe(...)` call site |
| **mmap interaction** | Warns user; recommends `--no-mmap` | Pinned memory via `should_pin_memory()` |
| **LOC for feature** | ~25 (arg + regex + loader block) | ~500 (UVA + prefetch + CPU MoE + integration) |
| **Routed-MoE specificity** | Pattern-driven; could match ANY tensor | Generic for any param; MoE-specific kernel is separate |
| **Quantization aware** | Yes — GGML formats handled natively on CPU | Yes — `CPUQuantMethod` enum + VNNI INT8 |
| **Strengths** | Tiny, composable, transparent | Fast (VNNI + grouped GEMM), flexible (UVA OR prefetch) |
| **Weaknesses** | CPU matmul slower than vLLM's specialized path | Much more code; harder to reason about cross-device transfers |
| **Best fit** | Embedded engines, GGUF, single binary | Production serving, large clusters, batched workloads |

---

## 4. What this means for inx

### Architectural choice

**inx should take llama.cpp's approach.** Reasons:

1. inx is GGUF-native and Rust+CUDA — the GGML pattern fits naturally.
2. The pattern-driven loader has 25 LOC of public surface; vLLM's offloader is 500+ and assumes PyTorch.
3. inx already has `--cpu-moe` and `--n-cpu-moe` parsed (post-llama.cpp-flag-audit). The CLI work is done; the engine wiring isn't.
4. UVA on consumer NVIDIA cards is supported on Linux but not as performant as on data-center hardware (Blackwell + IBM-style coherent interconnects); for Qwopus on a 4060 the simpler "expert weights stay on CPU, transfer activations across PCIe" model is fine.

### Required changes in inx

**Phase 1 — Storage routing** (the easy half):
- `Qwen35MoeLayer` already has `ffn_*_shexp` fields (shared expert on GPU) but NOT routed expert fields
- Add `ffn_routed_experts: ExpertStorage` with two variants:
  - `OnGPU(Vec<CudaSlice<u8>>)` — when --cpu-moe was not set / layer index ≥ n_cpu_moe
  - `OnCPU(Vec<Vec<u8>>)` — when offloaded, raw GGUF bytes in pageable host memory
- Loader walks `arch_variant.n_cpu_moe` (already parsed): for layer index `< n_cpu_moe`, route routed-expert tensors to host memory.

**Phase 2 — CPU MoE forward kernel** (the harder half):
- Need a CPU equivalent of `gemv_q4k_mmvq_id_q8_1_f32` (the moe routed-expert GEMV) — dequant-on-the-fly or pre-dequant + f32 matmul.
- Reuse Rust's `std::arch::x86_64::*` SIMD: AVX2 for baseline; AVX-512 + VNNI when available.
- Per-token: router runs on GPU → top-k expert IDs + weights download to host → CPU runs each selected expert's gate-up-silu·mul + down → quantize activation back to f16 → upload to GPU for residual add.

**Phase 3 — Marshaling**:
- Pre-allocated **pinned-memory staging buffer** for hidden-state download (4 KB/token for hidden_size=2048 f16). Pin via `cudarc::driver::sys::cuMemHostAlloc` with `cudaHostAllocPortable`.
- Async copy: `cudaMemcpyAsync` overlapped with the previous layer's CPU compute via a "shadow stream."
- Top-k expert IDs (8 ints) download is negligible; the activation is the cost.

### Estimated effort

| Phase | LOC | Sessions | Notes |
|---|---|---|---|
| 1 — Storage routing | ~200 | 1 | Extends `Qwen35MoeLayer`, loader detects `n_cpu_moe`, CPU bytes held alongside GPU buffers. |
| 2 — CPU MoE kernel (AVX2 baseline) | ~400 | 1–2 | Rust SIMD; gate-up-silu-mul + down GEMV for Q4_K experts. |
| 2.5 — AVX-512 VNNI optimization (optional) | ~300 | 1 | 2–3× speedup; behind a runtime CPU-features check. |
| 3 — Marshaling + async overlap | ~250 | 1 | Pinned memory, async stream, overlap previous-layer CPU work with current-layer GPU compute. |
| **Total** | **~850–1150** | **3–4 sessions** | After this lands, Qwopus 3.6 runs on 4060 at ~5–10 tok/s (PCIe-bound). |

### Open questions

- **CPU matmul performance**: 256 experts × top-8 = 8 small GEMVs/token + ~4 GEMVs (gate, up, down, gate_inp_shexp) per layer × 40 layers = 480 CPU GEMVs/token. At 50 GB/s DDR5 BW with ~0.5 GB of active expert weights per token, that's ~10 ms/token just for memory traffic. Realistic target: 5–8 tok/s.
- **Quant format choice for routed experts**: Q4_K is most space-efficient; the dequant-on-CPU work matters. For an MVP we can convert routed experts to Q8_0 at load time (simpler CPU GEMV) at the cost of +2× CPU RAM (would still fit Qwopus 3.6 in 32+ GB system RAM).
- **`--n-cpu-moe 65` semantics on a 40-layer model**: llama.cpp clamps to `max(value, n_layer)` implicitly via the per-layer regex loop only producing entries for indices < `value`. inx should do the same — clamp gracefully.

---

## 5. Concrete next steps (3-session plan)

Adding to the qwen35moe roadmap as **session I** (`--n-cpu-moe`), `J` (CPU MoE kernel), `K` (marshaling). These sit between Session F (orchestration) and end-to-end inference.

1. **Session I — Storage routing for CPU-MoE.** Extend `Qwen35MoeLayer` + loader. After this: Qwopus 3.6 weights fit on 4060 at load time. Forward still errors with "CPU MoE forward not yet wired."

2. **Session J — AVX2 CPU MoE GEMV (Q4_K baseline).** Pure Rust SIMD. After this: forward path can run end-to-end on the 4060, slow but correct.

3. **Session K — Pinned-memory marshaling + async overlap.** Hide PCIe latency behind concurrent CPU expert compute. After this: Qwopus 3.6 at 5–10 tok/s decode on 4060 with Q4_K experts on CPU.

VNNI optimization (3× CPU speedup → 15–30 tok/s decode) is a separate task post-MVP.

---

**Last updated:** 2026-06-21 (initial analysis)
**Status:** ready for Sessions I/J/K implementation
