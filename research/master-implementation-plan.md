# Infernix Master Implementation Plan
## The World's Fastest AI Inference Engine — From 55 tok/s to 720+ tok/s

---

## PHASE 1: BUILD FIX + CORE PERFORMANCE (This Week — Eid Deadline May 27)

### P1.1 Fix Build Errors (3 errors)
- `gpu_embedding()` → `gpu_embedding_into()` call fix
- Borrow checker: split borrows for `&self` and `&mut self.embed_buf`
- Same borrow fix for `self.forward()`

### P1.2 Quantized Q/K/V/O Projections (optimize.md Cat 14 #115)
- Keep weights in GGUF quantized format (don't dequant to f32)
- Use existing gemv_quant kernels for Q5_0/Q8_0
- Expected: 55 → 75 tok/s

### P1.3 Quantized LM Head (optimize.md Cat 14 #152)
- Load token_embd in Q4_K_M format (519MB → 130MB)
- Use gemv_q4k kernel for output projection
- Expected: 75 → 110 tok/s

---

## PHASE 2: CUDA KERNEL OPTIMIZATIONS (Week 2)

### P2.1 Concurrent Q/K/V Streams (llama.cpp #17621)
- Q, K, V projections on 3 separate CUDA streams
- 24 SMs / 3 streams × ~7 SMs each = fits RTX 4060
- Expected: +20% (110 → 130 tok/s)

### P2.2 Fused RMSNorm+Mul+Add (llama.cpp PR #14800)
- Single kernel: RMSNorm → Scale → optional Add
- Eliminate 2-3 kernel launches per layer

### P2.3 Fused QKV Projection + RoPE + Cache Write
- Single kernel: quantized GEMV for Q, K, V + RoPE rotation + KV cache store
- Eliminates 72 launches/token (3 × 24 layers)

### P2.4 CUDA Graphs (vLLM design doc)
- Record kernel sequence, replay with single CPU command
- PIECEWISE mode (attention stays eager, everything else in graph)
- Saves ~0.5ms launch overhead

---

## PHASE 3: DISTRIBUTED INFERENCE (Week 3-4)

### P3.1 Transport Layer
```rust
// crates/infernix-distributed/src/transport.rs
pub trait Transport: Send + Sync {
    async fn send(&self, rank: usize, data: &[u8]) -> Result<()>;
    async fn recv(&self, rank: usize, buf: &mut [u8]) -> Result<usize>;
    async fn rdma_write(&self, rank: usize, addr: u64, rkey: u32, data: &[u8]) -> Result<()>;
    async fn all_reduce(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<()>;
    async fn all_to_all(&self, send: &[Vec<f32>], recv: &mut [Vec<f32>]) -> Result<()>;
}
```

### P3.2 RDMA Backend
- Add `rdma-sys` + `async-rdma` as optional dependencies
- Implement RdmaTransport over libibverbs
- Support Soft-RoCE (RXE) for development, hardware RoCE/IB for production
- GPUDirect RDMA for GPU-to-NIC zero-copy

### P3.3 Collective Operations
- Ring AllReduce (bandwidth-optimal for large tensors)
- Tree AllReduce (latency-optimal for small messages)
- AllToAll for MoE expert parallelism
- P2P send/recv for pipeline parallelism

### P3.4 Tensor Parallelism
- Split attention heads across GPUs (column parallel QKV)
- Split FFN across GPUs (column parallel gate+up, row parallel down)
- AllReduce after each row-parallel operation

### P3.5 Pipeline Parallelism
- Split layers across GPUs
- 1F1B micro-batch schedule
- P2P activation transfer between stages

### P3.6 Disaggregated Prefill-Decode
- Separate GPU pools for prefill and decode
- RDMA KV cache transfer from prefill to decode GPUs
- Independent scaling of prefill/decode capacity

---

## PHASE 4: MULTI-GPU (Week 3-4, parallel with P3)

### P4.1 GPU Topology Detection
- NVML API: nvmlDeviceGetTopologyNearestGpus
- Detect NVLink vs PCIe vs Sys connections
- Auto-select communication strategy

### P4.2 P2P Memory Access
- cudaDeviceEnablePeerAccess for NVLink-connected GPUs
- PCIe P2P for same-主板 GPUs
- Fallback to host-staged copies

### P4.3 Multi-GPU Engine
- Multiple CudaDevice instances (one per GPU)
- Per-GPU streams with cross-GPU events
- Load balancing across GPUs

---

## PHASE 5: SDK (Week 4-5)

### P5.1 Pure Rust SDK (infernix-sdk)
- Builder pattern: Infernix::builder().model("x.gguf").backend(Cuda).build()
- Chat API: engine.chat("Hello"), engine.chat_with(messages)
- Streaming: engine.chat_stream("Hello") → Stream<Item=Result<String>>
- Embeddings: engine.embed("text"), engine.embed_batch(&texts)
- Error handling: InfernixError enum with specific variants
- Prelude module for one-line imports
-
### P5.2 HTTP API (for non-Rust clients)
- OpenAI/Ollama/Anthropic compatible endpoints
- SSE streaming for chat completions
- curl/httpx/any OpenAI client works automatically

---

## PHASE 6: BACKENDS (Week 5-6)

### P6.1 MLX Backend (for MacBook M3)
- metal-rs bindings
- Unified memory architecture optimization
- MLX compute shaders for attention/FFN

### P6.2 OpenVINO Backend (for Intel i5 8th gen)
- openvino-rs bindings
- INT8 quantized inference on CPU
- NPU offload for supported Intel chips

### P6.3 Vulkan Backend (cross-platform GPU)
- vulkano or ash bindings
- SPIR-V compute shaders
- Works on NVIDIA, AMD, Intel, Apple (MoltenVK)

---

## PHASE 7: ADVANCED FEATURES (Week 6+)

### P7.1 OLLM SSD Offload
- NVMe streaming for models exceeding VRAM
- Layer-by-layer loading with prefetching
- LRU eviction for least-recently-used layers

### P7.2 Multimodal Support
- Vision encoder (ViT/SigLIP) for VLMs
- Audio tokenizer (EnCodec) for TTS/STT
- Diffusion scheduler for image/video gen

### P7.3 OOM Guard
- Monitor GPU memory via NVML
- Automatic model kill before OOM
- Graceful degradation to CPU offload

### P7.4 DFlash Stable
- Train draft model on target model's hidden features
- GPU-accelerated block diffusion
- Tree attention verification
- Expected: 6x acceleration (arXiv 2602.06036)

---

## CRATE STRUCTURE (target)

```
infernix-rs/
├── crates/
│   ├── infernix-core/          # Types, config, errors
│   ├── infernix-tensor/        # CPU + CUDA tensor ops
│   ├── infernix-model/         # Model loading (GGUF, safetensors)
│   ├── infernix-engine/        # Central orchestrator
│   ├── infernix-distributed/   # NEW: RDMA transport, collectives, TP/PP
│   ├── infernix-api/           # HTTP server (OpenAI/Ollama/Anthropic)
│   └── infernix-py/            # Python SDK (PyO3)
```

---

## FEATURE FLAGS (target)

```toml
[features]
default = ["cpu"]
cpu = []
cuda = ["dep:cudarc"]
metal = ["dep:metal-rs"]
vulkan = ["dep:vulkan-rs"]
openvino = ["dep:openvino-rs"]
rdma = ["dep:rdma-sys", "dep:async-rdma"]
soft-rdma = ["rdma"]
distributed = ["rdma", "cuda"]
multi-gpu = ["cuda"]
dflash-unstable = []
all = ["cuda", "rdma", "distributed", "multi-gpu", "dflash-unstable"]
```

---

## PERFORMANCE TARGETS

| Phase | Optimization | Expected tok/s | Cumulative |
|-------|-------------|----------------|------------|
| Current | Baseline | 55 | 55 |
| P1.2 | Quantized Q/K/V/O | +36% | 75 |
| P1.3 | Quantized LM head | +47% | 110 |
| P2.1 | Concurrent streams | +18% | 130 |
| P2.2 | Fused RMSNorm | +5% | 136 |
| P2.3 | Fused QKV+RoPE+cache | +10% | 150 |
| P2.4 | CUDA Graphs | +3% | 155 |
| P7.4 | DFlash stable | +400% | 620+ |
| Final | All optimizations | | 720+ |
