# Infernix-RS Implementation Plan
## From 55 tok/s to 720 tok/s — World's Fastest AI Inference Engine

**Current State (May 2026):**
- CUDA backend functional on RTX 4060 (llama_cuda.rs, 1132 lines)
- 55 tok/s single-token generation (target: 720 tok/s = 13x improvement)
- Partial implementations: DFlash (speculative decoding), TurboQuant (KV cache compression), MoE Stackable
- Stub backends: MLX, OpenVINO, Distributed
- PyO3 bindings exist but incomplete
- Build currently broken (1 compilation error in llama_cuda.rs)

**Performance Gap Analysis:**
- cuBLAS GEMV overhead: ~40% of time
- No CUDA graph capture: ~20% overhead
- KV cache not compressed at runtime: memory bottleneck
- No speculative decoding active: missing 3-5x gain
- Single-stream, no overlap: missing 1.5-2x
- FP32 logits/head: should be FP16

---

## PHASE 1: FIX BUILD — Get to Green (1-2 days)

**Current Errors (with `--features cuda`):**

Error 1 — `GgufReader` not in scope (line 98):
```
error[E0425]: cannot find type `GgufReader` in this scope
  --> crates/infernix-engine/src/llama_cuda.rs:98:29
```
The `GgufReader` import is behind `#[cfg(feature = "cuda")]` (line 18) but `detect_ffn_format()` at line 98 is NOT behind the cfg gate. Also, without `--features cuda`, only this error appears.

Error 2 — Missing method `gpu_embedding` (line 1089):
```
error[E0599]: no method named `gpu_embedding` found for mutable reference `&mut LlamaGpuModel`
  --> crates/infernix-engine/src/llama_cuda.rs:1089:31
```
`generate()` at line 1089 calls `self.gpu_embedding(...)` but only `gpu_embedding_into()` exists (line 845). The `gpu_embedding` method that returns a `CudaSlice<f32>` was never implemented.

Error 3 — Borrow checker conflict (lines 1050-1051):
```
error[E0502]: cannot borrow `self.embed_buf` as mutable because it is also borrowed as immutable
  --> crates/infernix-engine/src/llama_cuda.rs:1050:44
error[E0502]: cannot borrow `*self` as mutable because it is also borrowed as immutable
  --> crates/infernix-engine/src/llama_cuda.rs:1051:9
```
`forward_gpu()` calls `self.gpu_embedding_into(tok, &mut self.embed_buf, ...)` then `self.forward(&self.embed_buf, ...)` — but `gpu_embedding_into` takes `&self` while `&mut self.embed_buf` borrows a field of `self`. Classic partial-borrow conflict.

**Files to Modify:**

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/llama_cuda.rs` | Wrap `detect_ffn_format`, `FfnFormat`, and `weights_per_block` (lines 91-123) inside `#[cfg(feature = "cuda")]` block, OR move the `GgufReader` import outside the cfg gate | 10 min |
| `crates/infernix-engine/src/llama_cuda.rs` | Implement `gpu_embedding()` method (line ~845) that allocates a temp CudaSlice and calls `gpu_embedding_into` internally. Or refactor `generate()` decode loop (line 1089) to use `gpu_embedding_into` with a reusable buffer. | 20 min |
| `crates/infernix-engine/src/llama_cuda.rs` | Fix borrow conflict in `forward_gpu()` (line 1050): split `self` references by storing `embed_buf` pointer before calling `forward()`, or refactor `forward_gpu` to use `gpu_embedding_into` with a local buffer, or change `forward()` to take raw slice pointer instead of `&CudaSlice`. | 30 min |
| `crates/infernix-engine/src/llama_cuda.rs` | Fix enum variant naming warnings: `Q4_K` → `Q4K` etc. (line 93) or add `#[allow(non_camel_case_types)]` | 5 min |
| `crates/infernix-engine/Cargo.toml` | Verify `cuda` feature flag is properly defined and propagated | 5 min |

**Verification:**
```bash
cargo build --release --features cuda   # should succeed
cargo build --release                    # should succeed (cuda-gated code excluded)
cargo test --release                     # all tests pass
```

**Dependencies:** None. This is the prerequisite for everything else.

---

## PHASE 2: PERFORMANCE OPTIMIZATION — CUDA Backend (2-3 weeks)

Target: 55 tok/s → 300+ tok/s on RTX 4060

### L1: CUDA Graph Capture (55 → 120 tok/s)

**Concept:** Record the entire forward pass as a CUDA graph, replay it with different inputs each iteration. Eliminates kernel launch overhead (~5-10μs per kernel × 50+ kernels = 250-500μs saved per token).

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/llama_cuda.rs` | Add `graph: Option<CudaGraph>` field to `LlamaGpuModel`. Record graph after first forward pass. Replay graph for subsequent tokens. | 3 days |
| `crates/infernix-tensor/src/cuda.rs` | Add `CudaGraphWrapper` with `capture()`, `replay()`, `update_params()` methods. Wrap cudarc graph API. | 1 day |
| `crates/infernix-engine/src/llama_cuda.rs` | Separate prefill (variable seq_len) from decode (fixed graph). Prefill uses normal launch; decode uses graph replay. | 1 day |

**Key Implementation Details:**
- Use `cudaStreamBeginCapture` / `cudaStreamEndCapture` via cudarc
- Graph params: all buffer pointers become graph parameters (updateable without re-record)
- Handle KV cache pointer changes: use `cudaGraphExecKernelNodeSetParams`
- First token warmup: capture graph on token 1, replay on tokens 2+

### L2: Kernel Fusion (120 → 180 tok/s)

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-tensor/src/cuda.rs` | Fuse RMSNorm + Quantize into single kernel (eliminate intermediate buffer write+read) | 2 days |
| `crates/infernix-tensor/src/cuda.rs` | Fuse RoPE + KV cache write into single kernel | 1 day |
| `crates/infernix-tensor/src/cuda.rs` | Fuse SiLU + ElementwiseMul (gate_proj × up_proj activation) into single kernel | 1 day |
| `crates/infernix-tensor/src/cuda.rs` | Fuse dequantize + GEMV for quantized formats (Q4_K, Q5_K, Q6_K) — avoid materializing FP16 weights | 3 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Replace sequential kernel calls with fused kernel calls in forward pass | 2 days |

**CUDA Kernel Files to Create:**
```
kernels/fused_rmsnorm_quant.cu
kernels/fused_rope_cache.cu
kernels/fused_silu_mul.cu
kernels/fused_dequant_gemv_q4k.cu
kernels/fused_dequant_gemv_q5k.cu
kernels/fused_dequant_gemv_q6k.cu
```

### L3: FP16 Compute Pipeline (180 → 240 tok/s)

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/llama_cuda.rs` | Change all scratch buffers from `CudaSlice<f32>` to `CudaSlice<half::f16>` | 2 days |
| `crates/infernix-tensor/src/cuda.rs` | Add FP16 kernel variants for all operations | 2 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Keep weight loading as-is (quantized), convert to FP16 at dequantize time | 1 day |
| `crates/infernix-engine/src/llama_cuda.rs` | Change logits output to FP16, convert to FP32 only for sampling | 0.5 day |

**Why:** RTX 4060 has 15.7 TFLOPS FP32 but 126 TOPS INT8 tensor cores. FP16 compute = 2x throughput on memory-bound operations.

### L4: Speculative Decoding with DFlash (240 → 480 tok/s)

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/dflash.rs` | Implement DFlash draft model forward pass (block diffusion) | 3 days |
| `crates/infernix-engine/src/dflash.rs` | Implement tree attention verification kernel | 2 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Integrate DFlash into main decode loop: draft K tokens → verify in one pass → accept/reject | 2 days |
| `crates/infernix-engine/src/dflash.rs` | Implement draft model weight loading (small 2-layer transformer) | 1 day |
| New: `kernels/tree_attention.cu` | Tree attention CUDA kernel for parallel verification | 2 days |

**Expected Speedup:** 3-5x on draft acceptance rate of 70-80% (DFlash paper claims 6x).

### L5: KV Cache TurboQuant (480 → 600+ tok/s)

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/turboquant.rs` | Port CPU Walsh-Hadamard + Lloyd-Max to CUDA kernels | 2 days |
| `crates/infernix-tensor/src/cuda.rs` | Add `compress_kv_cache_gpu()` and `decompress_kv_cache_gpu()` | 2 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Integrate TurboQuant into KV cache write path (compress on store) and read path (decompress on attention) | 2 days |
| `crates/infernix-engine/src/moe_stackable.rs` | Integrate MoE Stackable sparsity mask with TurboQuant (only compress active expert KV) | 1 day |

**Impact:** 3.5 bits/element (vs 32-bit) = 9x memory reduction → larger batch sizes → higher throughput.

### L6: Continuous Batching + PagedAttention (600 → 720 tok/s)

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/kv_cache.rs` | Implement PagedAttention with block-level KV management | 2 days |
| `crates/infernix-engine/src/block_allocator.rs` | Integrate with CUDA memory pool (pre-allocate VRAM blocks) | 1 day |
| `crates/infernix-engine/src/scheduler.rs` | Multi-sequence batching: batch multiple requests in single forward pass | 2 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Support batch dimension in all kernels (batch_size > 1) | 2 days |
| New: `kernels/paged_attention.cu` | PagedAttention CUDA kernel (paged KV access pattern) | 2 days |

**Phase 2 Total Effort:** ~35 engineering days

---

## PHASE 3: MLX BACKEND — Mac M3 Support (2 weeks)

**Goal:** Native Apple Silicon inference via MLX framework. Target: 80+ tok/s on M3 Max.

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/backends/mlx_backend.rs` | Full rewrite: implement `Backend` trait with real MLX inference | 5 days |
| New: `crates/infernix-mlx/` crate | Rust FFI bindings to MLX C++ API via `mlx-rs` or manual bindgen | 3 days |
| `crates/infernix-engine/Cargo.toml` | Add `mlx` feature flag, optional dependency on `mlx-rs` | 0.5 day |
| New: `crates/infernix-mlx/src/array.rs` | MLX array wrapper (zero-copy on UMA) | 1 day |
| New: `crates/infernix-mlx/src/ops.rs` | MLX operations: matmul, rms_norm, rope, attention, silu | 2 days |
| New: `crates/infernix-mlx/src/quant.rs` | MLX quantized ops (4-bit, 8-bit) for GGUF quant formats | 2 days |
| `crates/infernix-model/src/gguf.rs` | Add MLX array loading path (zero-copy mmap → MLX array) | 1 day |
| `crates/infernix-engine/src/backends/mlx_backend.rs` | Implement KV cache, continuous batching on MLX | 2 days |
| New: `python/infernix_mlx/` | Python package for MLX-specific model downloading | 1 day |

**Key Architecture:**
- Unified Memory Architecture (UMA): mmap GGUF → pointer → MLX array (zero copy)
- No CPU↔GPU transfer: M3 GPU reads same memory as CPU
- Metal shader kernels for fused ops
- Use MLX's built-in quantization (mlx_quantize)

**Dependencies:** Phase 1 complete. macOS ARM64 build target.

---

## PHASE 4: OPENVINO BACKEND — Intel i5 Support (2 weeks)

**Goal:** CPU inference on Intel with AMX/AVX-512. Target: 30+ tok/s on i5-13400.

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/backends/openvino.rs` | Full rewrite: implement `Backend` trait with OpenVINO runtime | 5 days |
| New: `crates/infernix-openvino/` crate | Rust bindings to OpenVINO C API via `openvino-rs` or manual bindgen | 3 days |
| `crates/infernix-engine/Cargo.toml` | Add `openvino` feature flag | 0.5 day |
| New: `crates/infernix-openvino/src/core.rs` | OpenVINO Core wrapper (device detection, model compilation) | 1 day |
| New: `crates/infernix-openvino/src/model.rs` | Model loading: GGUF → ONNX → OpenVINO IR conversion pipeline | 3 days |
| New: `crates/infernix-openvino/src/infer.rs` | Inference request/response, async execution | 2 days |
| `crates/infernix-engine/src/backends/openvino.rs` | Integrate TurboQuant for KV cache on CPU | 1 day |
| New: `crates/infernix-openvino/src/convert/` | GGUF → ONNX converter (extract weights, build graph) | 3 days |

**Key Architecture:**
- AMX (Advanced Matrix Extensions) for INT8 GEMM on P-cores
- AVX-512 for E-cores
- OpenVINO's automatic device mapping (CPU/GPU/NPU)
- INT8 weight quantization via OpenVINO NNCF
- GGUF → ONNX → OpenVINO IR pipeline (or direct GGUF loading via custom loader)

**Dependencies:** Phase 1 complete. Intel OpenVINO SDK installed.

---

## PHASE 5: MULTI-GPU + RDMA DISTRIBUTED (3 weeks)

**Goal:** Scale across multiple GPUs and machines. Target: 1000+ tok/s on 4x RTX 4090.

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/distributed.rs` | Implement real TCP peer communication (replace stubs) | 3 days |
| New: `crates/infernix-engine/src/distributed/transport.rs` | TCP/UCX/RDMA transport abstraction | 3 days |
| New: `crates/infernix-engine/src/distributed/rdma.rs` | RDMA verbs wrapper (libibverbs FFI) | 4 days |
| New: `crates/infernix-engine/src/distributed/allreduce.rs` | Ring AllReduce, Tree AllReduce, NCCL-style algorithms | 3 days |
| `crates/infernix-engine/src/llama_cuda.rs` | Multi-GPU: tensor parallel forward pass (split GEMV across GPUs) | 3 days |
| New: `crates/infernix-engine/src/distributed/pipeline.rs` | Pipeline parallel scheduler (micro-batching, 1F1B schedule) | 2 days |
| New: `crates/infernix-engine/src/distributed/expert.rs` | MoE expert parallelism (route tokens to expert GPUs) | 2 days |
| `crates/infernix-engine/src/backends/distributed.rs` | Full Backend trait implementation | 2 days |
| New: `crates/infernix-engine/src/distributed/discovery.rs` | mDNS/UDP peer discovery, health monitoring | 1 day |
| New: `kernels/allreduce.cu` | NCCL-style AllReduce CUDA kernels (ring, tree) | 2 days |

**RDMA Integration:**
- `libibverbs` FFI for InfiniBand/RoCE
- Zero-copy RDMA write for activation transfer between GPUs
- Fallback to SoftRDMA (io_uring + kernel bypass) for Ethernet
- GPU Direct RDMA: GPU memory → RDMA NIC → remote GPU (no CPU involvement)

**Multi-GPU Strategies:**
1. **Tensor Parallel (TP):** Split attention heads across GPUs. Best for single-layer latency.
2. **Pipeline Parallel (PP):** Assign layer ranges to GPUs. Best for large models.
3. **Expert Parallel (EP):** Route MoE experts to different GPUs. Best for MoE models.
4. **Combined TP+PP:** 2-way TP × 2-way PP = 4 GPUs.

**Dependencies:** Phase 2 complete (CUDA kernels needed). Optional: UCX, libibverbs, NCCL.

---

## PHASE 6: SDK — Python + Rust (2 weeks)

**Goal:** Developer-friendly SDKs. Python parity with vLLM API. Rust crate for embedding.

### Python SDK

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-py/src/lib.rs` | Expand PyO3 bindings: streaming, batch inference, model management | 3 days |
| New: `python/infernix/__init__.py` | Python package: `from infernix import Engine` | 1 day |
| New: `python/infernix/engine.py` | High-level Python API: `engine = Engine(model="..."); engine.generate(...)` | 2 days |
| New: `python/infernix/streaming.py` | Async streaming: `async for token in engine.stream(prompt):` | 1 day |
| New: `python/infernix/openai_api.py` | OpenAI-compatible API client (drop-in replacement) | 1 day |
| New: `python/infernix/benchmark.py` | Benchmarking utilities: tok/s, latency percentiles, memory usage | 1 day |
| New: `python/pyproject.toml` | Package config with maturin build | 0.5 day |
| `crates/infernix-py/Cargo.toml` | Add streaming, async, benchmark features | 0.5 day |

**Python API Design:**
```python
import infernix

# Simple usage
engine = infernix.Engine(model="llama-3-8b-q4_k.gguf", backend="cuda")
result = engine.generate("Hello world", max_tokens=100)
print(result.text)  # "Hello! How can I help..."

# Streaming
for token in engine.stream("Tell me a story"):
    print(token, end="", flush=True)

# Batch
results = engine.batch(["prompt1", "prompt2", "prompt3"])

# OpenAI-compatible server
engine.serve(host="0.0.0.0", port=8000)
```

### Rust SDK

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/src/lib.rs` | Public API: `pub use` all user-facing types | 1 day |
| `crates/infernix-core/src/lib.rs` | Document all public types with rustdoc | 1 day |
| New: `examples/basic.rs` | Basic usage example | 0.5 day |
| New: `examples/streaming.rs` | Streaming example | 0.5 day |
| New: `examples/multi_gpu.rs` | Multi-GPU example | 0.5 day |
| New: `examples/custom_backend.rs` | Custom backend example | 0.5 day |
| `Cargo.toml` | Add `infernix` re-export crate (umbrella crate) | 0.5 day |
| New: `README.md` | Comprehensive README with benchmarks, examples | 1 day |
| New: `benches/inference.rs` | Criterion benchmarks: single token, prefill, throughput | 1 day |

**Rust API Design:**
```rust
use infernix::prelude::*;

let engine = InfernixEngine::builder()
    .model("model.gguf")
    .backend(BackendType::Cuda)
    .build()?;

let result = engine.generate("Hello", GenerateOptions::default()).await?;
println!("{}", result.text);

// Streaming
let mut stream = engine.stream("Hello", StreamOptions::default()).await?;
while let Some(token) = stream.next().await {
    print!("{}", token?);
}
```

**Dependencies:** All phases complete. PyO3 already in workspace.

---

## CROSS-CUTTING CONCERNS

### Benchmarking Infrastructure

| File | Change | Effort |
|------|--------|--------|
| New: `benches/tok_per_sec.rs` | End-to-end tok/s benchmark (prelude + decode) | 1 day |
| New: `benches/kernel_profiling.rs` | Per-kernel timing with CUDA events | 1 day |
| New: `tools/profile.sh` | Nsight Systems/Compute profiling script | 0.5 day |
| New: `tools/bench_compare.py` | Compare against llama.cpp, vLLM, TensorRT-LLM | 1 day |

### Testing

| File | Change | Effort |
|------|--------|--------|
| `crates/infernix-engine/tests/` | Integration tests for each backend | 2 days |
| `crates/infernix-tensor/tests/` | Unit tests for all CUDA kernels | 2 days |
| New: `tests/accuracy.rs` | End-to-end accuracy tests (compare output vs reference) | 1 day |

### CI/CD

| File | Change | Effort |
|------|--------|--------|
| New: `.github/workflows/build.yml` | CI: build + test on Linux (CPU only) | 1 day |
| New: `.github/workflows/cuda.yml` | CI: build + test with CUDA (self-hosted runner) | 1 day |
| New: `.github/workflows/release.yml` | Release: build wheels for Linux/macOS/Windows | 1 day |

---

## TIMELINE SUMMARY

| Phase | Description | Effort | Target Perf | Dependencies |
|-------|-------------|--------|-------------|--------------|
| **1** | Fix Build | 1-2 days | N/A | None |
| **2** | CUDA Optimization (L1-L6) | ~35 days | 720 tok/s | Phase 1 |
| **3** | MLX Backend (M3) | ~14 days | 80+ tok/s | Phase 1 |
| **4** | OpenVINO Backend (Intel) | ~14 days | 30+ tok/s | Phase 1 |
| **5** | Multi-GPU + RDMA | ~21 days | 1000+ tok/s | Phase 2 |
| **6** | SDK (Python + Rust) | ~14 days | N/A | Phases 2-5 |
| **—** | Benchmarks + Tests + CI | ~10 days | N/A | All |

**Critical Path:** Phase 1 → Phase 2 (L1-L4) → Phase 5 → Phase 6
**Parallel Track:** Phase 3 + Phase 4 can run in parallel with Phase 2

**Total Estimated Effort:** ~14-16 weeks for full implementation
**MVP (Phase 1 + 2 only):** ~5 weeks → 720 tok/s on RTX 4060

---

## RISK REGISTER

| Risk | Impact | Mitigation |
|------|--------|------------|
| CUDA graph capture breaks with dynamic shapes | High | Separate prefill (dynamic) from decode (graph) |
| DFlash draft model quality too low | High | Fall back to EAGLE-3 or Medusa speculative decoding |
| cudarc API limitations | Medium | Pin to working version, maintain patches |
| RDMA requires specific hardware | Medium | Graceful fallback to TCP → SoftRDMA |
| OpenVINO GGUF conversion complex | Medium | Use ONNX intermediate format |
| MLX Rust bindings immature | Medium | Use C FFI directly via bindgen |

---

## PERFORMANCE BREAKDOWN (Expected)

**RTX 4060 (8GB VRAM, Llama-3-8B Q4_K):**

| Optimization | Cumulative tok/s | Gain |
|--------------|------------------|------|
| Current baseline | 55 | 1.0x |
| + CUDA Graphs | 120 | 2.2x |
| + Kernel Fusion | 180 | 3.3x |
| + FP16 Pipeline | 240 | 4.4x |
| + DFlash Speculative | 480 | 8.7x |
| + TurboQuant KV | 600 | 10.9x |
| + PagedAttention + Batching | 720 | 13.1x |

**4x RTX 4090 with TP:**
| Setup | tok/s |
|-------|-------|
| Single 4090 | ~1000 |
| 4x 4090 TP | ~3500 |

---

## IMMEDIATE NEXT STEPS

1. **TODAY:** Fix the `GgufReader` import error in `llama_cuda.rs` (Phase 1)
2. **THIS WEEK:** Implement CUDA graph capture (L1) — biggest single gain
3. **NEXT WEEK:** Fuse RMSNorm+Quant and SiLU+Mul kernels (L2)
4. **WEEK 3:** FP16 pipeline conversion (L3)
5. **WEEK 4-5:** DFlash speculative decoding (L4)
