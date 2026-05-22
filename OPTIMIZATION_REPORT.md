# infernix-rs Optimization Report — Path to 600 tok/s
**Date:** 2026-05-22
**Current:** 119.5 tok/s (Qwen2.5-0.5B, seq-len 64, RTX 4060)
**Target:** 600+ tok/s

---

## Current State Analysis

### What's Working
1. CUDA graphs captured at pos=2, replay works
2. cudarc patches for graph capture mode (4 patches)
3. Q4_K GEMV kernel with dp4a + __ldg()
4. Fused residual+RMSNorm kernel
5. Fused SiLU+mul kernel
6. Pre-allocated buffers (zero alloc in hot path)
7. Quantized FFN weight loading (gate_proj_q, up_proj_q, down_proj_q)
8. Graph-compatible H2D/D2D memcpy (device_ptr_unchecked)

### Current Kernel Launch Pattern (per layer, dense FFN)
```
[1]  rms_norm_into          — 1 launch
[2]  gemv_f32 (Q proj)      — 1 launch
[3]  gemv_f32 (K proj)      — 1 launch
[4]  gemv_f32 (V proj)      — 1 launch
[5]  rope (Q)               — 1 launch
[6]  rope (K)               — 1 launch
[7]  store_to_cache (K)     — 1 launch
[8]  store_to_cache (V)     — 1 launch
[9]  attention_decode        — 1 launch
[10] gemv_f32 (O proj)      — 1 launch
[11] fused_residual_rmsnorm — 1 launch
[12] gemv_quantized (gate)  — 1 launch
[13] gemv_quantized (up)    — 1 launch
[14] fused_silu_mul         — 1 launch
[15] gemv_quantized (down)  — 1 launch
[16] add (residual)         — 1 launch
= 16 launches per layer × 24 layers = 384 launches + 2 (final norm + LM head) = 386 total
```

### Bottleneck Breakdown (from performance analysis)
- **56% bandwidth utilization** — need ~85%+ for 600 tok/s
- **19% kernel launch overhead** — 386 launches × ~5µs = ~1.9ms per token
- **Q/K/V projections are f32 GEMV** — not quantized (huge bandwidth waste)
- **Attention projections not quantized** — f32 weights = 4x larger than Q4_K

---

## Optimization Priority List

### TIER 1: HIGHEST IMPACT (Expected 3-5x speedup combined)

#### 1. Quantize Attention Projections (Q/K/V/O) — Expected 2-3x
**Current:** Q/K/V/O projections use f32 GEMV (dequantized at load time)
**Problem:** For Qwen2.5-0.5B with hidden_dim=896:
- Q proj: 896×896 = 802K weights × 4 bytes = 3.2MB
- K proj: 896×128 = 115K weights × 4 bytes = 460KB
- V proj: 896×128 = 115K weights × 4 bytes = 460KB
- O proj: 896×896 = 802K weights × 4 bytes = 3.2MB
- **Total: 7.3MB per layer × 24 = 175MB** vs 44MB if Q4_K

**Fix:** Load Q/K/V/O in quantized format (Q4_K/Q8_0) and use quantized GEMV kernels.
- This alone could double throughput by reducing memory traffic 4x for attention projections.
- llama.cpp loads ALL weights quantized, only dequantizes in registers during GEMV.

**Implementation:**
- In `load_weight_f32()`, also load quantized version (like FFN weights)
- Add `q_proj_q`, `k_proj_q`, `v_proj_q`, `o_proj_q` to `GpuLayerWeights`
- Use `gpu_gemv_quantized_into()` for Q/K/V/O projections

#### 2. Fused QKV Projection — Expected 1.3-1.5x
**Current:** 3 separate GEMV launches for Q, K, V
**Problem:** Each launch has ~5µs overhead. 3 launches = 15µs overhead.
**Fix:** Single kernel that computes Q, K, V simultaneously.
- llama.cpp uses concurrent CUDA streams (GGML_CUDA_GRAPH_OPT=1)
- Better: fuse into single kernel (like `persistent_ffn.cu` approach)
- Concatenate Q/K/V weights at load time, single GEMV, split output

**Implementation:**
- Load Q/K/V weights concatenated: [q_proj | k_proj | v_proj] as single quantized buffer
- Single GEMV kernel writes to qkv_buf
- Split qkv_buf into q_buf, k_buf, v_buf (or just use offsets)

#### 3. Concurrent CUDA Streams for Independent Operations — Expected 1.2-1.3x
**Current:** All operations on single stream (sequential)
**Problem:** Q, K, V projections are independent but run sequentially
**Fix:** Run Q, K, V on separate CUDA streams in parallel
- llama.cpp does this with `GGML_CUDA_GRAPH_OPT=1`
- Each stream handles one projection
- Sync before attention (which needs all three)

**Implementation:**
- Create 3 additional non-blocking streams (already have `create_stream()`)
- Launch Q proj on stream 0, K proj on stream 1, V proj on stream 2
- Event sync before attention kernel
- **CAUTION:** Graph capture may not support multi-stream (llama.cpp notes this limitation)

#### 4. Register-Only Q4_K GEMV (No Shared Memory) — Expected 1.3-1.5x
**Current:** `gemv_q4k_f32` in `gemv_quant.cu` pre-quantizes input to Q8 in shared memory
**Problem:** For Qwen2.5-0.5B hidden_dim=896, shared memory = 896 bytes per block
- This limits occupancy (shared memory is the limiter on RTX 4060)
- GEMV has NO data reuse — shared memory staging adds overhead for zero benefit
- The research (Vijay Kodamalla) proves: "don't tile without reuse"

**Fix:** Use `gemv_q4k_f32_reg` variant (already in gemv_quant.cu!) that does Q8 conversion in registers
- Zero shared memory for Q8 staging
- Only 128 bytes shared memory for warp reduction
- Each thread reads input from L2 cache (already cached for small models)
- This is the approach llama.cpp uses (simplest kernel wins)

**Implementation:**
- Switch `gpu_gemv_quantized_into()` to use `gemv_q4k_f32_reg` instead of `gemv_q4k_f32`
- Or: make it configurable via flag

### TIER 2: MEDIUM IMPACT (Expected 1.2-1.5x speedup combined)

#### 5. Fused RoPE with Q/K Projections — Expected 1.1-1.2x
**Current:** Separate RoPE kernel launches for Q and K
**Problem:** 2 extra kernel launches per layer = 48 launches
**Fix:** Fuse RoPE into the Q/K GEMV kernel (compute RoPE inline after dot product)
- Or: fuse RoPE into the fused QKV kernel

#### 6. Fused Store-to-Cache with RoPE — Expected 1.1x
**Current:** RoPE(Q), RoPE(K), store_to_cache(K), store_to_cache(V) = 4 launches
**Fix:** Fuse RoPE + store into single kernel per head
- After computing K projection, apply RoPE and store to cache in one pass

#### 7. Fused Attention + O-Projection — Expected 1.1x
**Current:** attention_decode writes to scratch, then O-projection reads from scratch
**Fix:** Fuse attention output directly into O-projection GEMV
- Avoids writing/reading scratch buffer to/from HBM

#### 8. Fused Down-Projection + Residual + Norm — Expected 1.15x
**Current:** gemv_quantized(down) → add(residual) → rms_norm → next layer
**Fix:** Already have `fused_residual_rmsnorm` — extend to include down-projection output
- llama.cpp fuses: residual add + RMSNorm in single kernel (already done)
- Can also fuse: down-projection output + residual + norm in one kernel

#### 9. Persistent FFN Kernel (Already Exists!) — Expected 1.2-1.3x
**Current:** `persistent_ffn.cu` exists but may not be wired up
**Fix:** Use persistent FFN kernel for dense FFN path
- Combines gate+up+silu+mul+down+residual in single kernel launch
- Eliminates 5 kernel launches per layer = 120 launches saved

### TIER 3: LOWER IMPACT BUT WORTH DOING

#### 10. Warp-Level Reduction (No Shared Memory) — Expected 1.05-1.1x
**Current:** All GEMV kernels use shared memory for block-level reduction
**Fix:** For 256-thread blocks (8 warps), use warp-level shuffle reduction only
- Eliminates __syncthreads() overhead
- For small hidden_dim (896), warp reduction may be sufficient

#### 11. Vectorized Memory Loads (float4/int4) — Expected 1.05-1.1x
**Current:** Scalar loads for input activation
**Fix:** Use float4/int4 vectorized loads (already done in gemv_f32.cu but not in quantized kernels)
- Reduces load instruction count 4x
- Better memory coalescing

#### 12. Software Prefetch for Next Block — Expected 1.05x
**Current:** Reference kernel in gemv_q4k.cu has prefetch, but active kernel doesn't
**Fix:** Prefetch next Q4_K block's metadata (d, dmin, scales) while computing current block
- Hides memory latency by overlapping compute and memory access

#### 13. CUDA Graph Parameter Update (Not Full Recapture) — Expected 1.05x
**Current:** CUDA graph captured once at pos=2, replayed for all subsequent positions
**Problem:** KV cache pointers change per position (though currently using pos_buf)
**Fix:** Use `cudaGraphExecUpdate` to update only changed parameters
- Already partially done (pos_buf is updated via H2D memcpy)

#### 14. Flash Attention for Decode — Expected 1.1-1.2x
**Current:** Custom attention_decode kernel
**Fix:** Implement FlashInfer-style decode attention
- Tiled with online softmax
- Optimized for Q_len=1 (decode phase)
- llama.cpp has `fattn-vec.cuh` for this

#### 15. Pre-Quantize Input to Q8 Once Per Token — Expected 1.1x
**Current:** Each quantized GEMV kernel independently quantizes input to Q8
**Problem:** For FFN: gate_proj, up_proj both read same input → quantize twice
**Fix:** Pre-quantize input to Q8 once, pass Q8 buffer to both gate and up projections
- Saves one full read of input activation per FFN layer

### TIER 4: ADVANCED OPTIMIZATIONS

#### 16. 2pack Strategy for GEMV — Expected 1.1-1.15x
**Current:** Each warp processes one Q4_K block per iteration
**Fix:** Each warp processes two blocks (16 threads per half-warp)
- Halves loop trip count
- Better warp utilization (already ~99% but reduces instruction overhead)
- From research: 2pack is the fastest custom variant (22µs vs 20µs upstream)

#### 17. Stream-K Flash Attention — Expected 1.1x
**Current:** Standard tiled attention
**Fix:** Stream-K load balancing for attention
- Better SM utilization for small batch sizes
- llama.cpp has this in `fattn-mma-f16.cuh`

#### 18. Kernel Fusion via NVRTC JIT — Expected 1.1x
**Current:** Pre-compiled PTX loaded at startup
**Fix:** JIT compile fused kernels tailored to model dimensions
- Can fuse multiple operations into single kernel at runtime
- torch.compile approach (vLLM uses this)

#### 19. Mixed-Precision Quantization — Expected 1.05-1.1x
**Current:** All FFN weights use same quantization format
**Fix:** Use higher precision for sensitive layers, lower for others
- First/last layers: Q6_K or Q8_0
- Middle layers: Q4_K or Q4_0
- llama.cpp supports mixed quantization

#### 20. KV Cache Quantization (TurboQuant) — Expected 1.1-1.2x
**Current:** KV cache stored as f32
**Fix:** Quantize KV cache to INT8 or use TurboQuant (3.5 bits)
- Reduces KV cache memory 4-8x
- Allows larger batch sizes or longer sequences
- Already have TurboQuant infrastructure

---

## Engine-Specific Techniques Found

### From llama.cpp
1. **Kernel fusion patterns:** GEMV fusion (gate+up together), RMS norm fusion, softcap fusion
2. **Concurrent CUDA streams:** Q/K/V on separate streams (env flag GGML_CUDA_GRAPH_OPT=1)
3. **CUDA graph with parameter update:** Recapture only when graph changes, update KV params
4. **MMVQ vs MMQ switching:** Use MMVQ for batch=1, MMQ for larger batches
5. **Flash Attention variants:** fattn-vec (decode), fattn-mma (prefill), fattn-wmma (legacy)
6. **TopK-MoE fusion:** Fused softmax + top-k + sparse matmul for MoE models

### From vLLM
1. **PagedAttention:** KV cache in fixed-size pages, eliminates fragmentation
2. **Triton attention backend:** Performance-portable kernels across GPU vendors
3. **Persistent kernels:** Kernel never exits, polls for work (zero launch overhead)
4. **CUDA graph interactions:** Graph capture with variable launch grids
5. **torch.compile + Inductor:** Automatic kernel fusion via deep learning compiler

### From Ollama/LM Studio
1. **Flash Attention:** Ollama uses llama.cpp's Flash Attention
2. **GPU offloading:** Layer-by-layer GPU offloading for models exceeding VRAM
3. **CUDA 12 optimizations:** LM Studio uses CUDA 12 llama.cpp runtime (~27% speedup)
4. **Model quantization:** Q4_K_M is the sweet spot for quality/speed

### From CUDA Optimization Research
1. **Persistent kernels:** Launch once, poll for work (eliminates all launch overhead)
2. **Kernel fusion:** Fuse adjacent kernels to reduce HBM roundtrips
3. **CUDA graphs:** Capture + replay eliminates per-launch overhead
4. **Cooperative groups:** Inter-block synchronization for persistent kernels
5. **__ldg() texture cache:** Read-only data loads through texture cache (already used)
6. **cp.async:** Hardware double-buffering for async memory loads
7. **Warp specialization:** Different warps handle different tasks (producer/consumer)

---

## Implementation Roadmap

### Phase 1: Quick Wins (Expected: 119 → 250-300 tok/s)
1. Switch to register-only Q4_K GEMV (`gemv_q4k_f32_reg`)
2. Quantize attention projections (Q/K/V/O)
3. Use persistent FFN kernel for dense layers

### Phase 2: Kernel Fusion (Expected: 300 → 400-500 tok/s)
4. Fused QKV projection (single kernel)
5. Fused RoPE + store-to-cache
6. Pre-quantize input to Q8 once per FFN block

### Phase 3: Advanced (Expected: 500 → 600+ tok/s)
7. Concurrent CUDA streams for Q/K/V
8. Flash Attention for decode
9. 2pack GEMV strategy
10. KV cache quantization

---

## Bandwidth Analysis

**RTX 4060:** 272 GB/s memory bandwidth
**Qwen2.5-0.5B Q4_K weights:** ~225MB total (estimated)

Current utilization: 56% = ~152 GB/s effective
Target utilization: 85% = ~231 GB/s effective

**Math:**
- 225MB / 231 GB/s = 0.97ms per token (weights only)
- + attention (KV cache read): ~0.1ms
- + kernel launch overhead: ~0.1ms (with CUDA graphs)
- **Total: ~1.17ms per token = ~855 tok/s theoretical max**
- **Realistic target: 600 tok/s (70% of theoretical)**

---

## NEW RESEARCH FINDINGS (2026-05-22)

### Critical Insight: For Small Models, Launch Overhead > Memory Bandwidth

From the "Memory Wall Disappears" article (ai.rs, March 2026):
- SmolLM2-135M on RTX 5090: **301 kernel launches per forward pass**
- Each launch costs ~2.5µs driver overhead = **750µs pure launch tax**
- Total per-token time was 792µs — **95% was launch overhead!**
- After kernel fusion (301 → ~180 launches): **750 → 1,255 tok/s** (67% improvement)
- After more fusion (→ ~120 launches): **1,508 tok/s**

**This matches infernix-rs exactly:** 386 launches × ~5µs = ~1.9ms launch overhead per token.
At 119.5 tok/s, each token takes ~8.4ms. Launch overhead is ~23% of total time.

### FlashFormer: Whole-Model Kernel (MIT, May 2025)
- Runs **entire forward pass in a single kernel launch**
- Uses metaprogramming, shared pipelined buffer, fast synchronization
- Eliminates ALL kernel launch overhead for the entire model
- For Llama models, single-batch decode
- Paper: arxiv.org/html/2505.22758v1

### QKV Fusion CUDA (Silvia Chen)
- Fuses Q/K/V projections into **single GEMM pass** with:
  - Fused bias
  - Fused RoPE
  - Fused KV-cache writeback in epilogue
- **1.31x speedup** on A100 (540 → 710 tok/s, batch=1)
- **40% fewer kernel launches**, **18% less peak memory**
- Uses CUTLASS-based tiling

### Gate/Up Projection Fusion (from ai.rs article)
- Each warp computes **both gate and up dot products** in single pass
- Input loaded to shared memory ONCE, two dot products computed
- SwiGLU applied inline (in registers, never written to global memory)
- **Eliminates gate_out and up_out intermediate buffers entirely**
- For 1536-dim FFN: eliminates ~470MB of memory traffic per forward pass

### Fused MoE Dispatch (Triton, March 2026)
- 5 kernel launches instead of 24+ (naive) or 768+ (DeepSeek-V3)
- Block-scheduled grouped GEMM: precompute mapping from blocks to experts
- Fused gate+up GEMM: both projections from shared A-tile loads, SiLU in registers
- Faster than Stanford's Megablocks at inference batch sizes

### AI-Generated Kernels (Stanford CRFM, May 2025)
- LLMs can generate CUDA kernels **beating expert-optimized PyTorch**
- Key optimizations found by AI: memory access patterns, tiling, fusion
- **Conv2D + ReLU + MaxPool fused kernel: 290% of PyTorch, 189% of torch.compile()**
- Shows that fusion is the #1 optimization strategy

### cuDNN Backend Fusion Support (NVIDIA)
- cuDNN v9.9+ supports fused prologue/epilogue for:
  - LayerNorm + activation
  - RMSNorm + activation
  - MatMul + bias + activation
- Can use cuDNN for fused operations instead of custom kernels

### Key Takeaway for infernix-rs
The biggest wins come from **reducing launch count**, not optimizing individual kernels:
1. **Fuse everything possible** — each fusion saves 1 launch + 1 HBM roundtrip
2. **Whole-layer kernels** — combine attention + FFN into fewer launches
3. **Gate+Up fusion** — compute both SwiGLU inputs in single pass over shared input
4. **RoPE + cache writeback** — fuse into QKV projection epilogue
5. **Quantize attention projections** — 4x bandwidth reduction for Q/K/V/O

---

## Key References
- llama.cpp CUDA backend: `ggml/src/ggml-cuda/mmvq.cu`, `vecdotq.cuh`
- llama.cpp kernel fusion: PR discussions in ggml-org/llama.cpp#17621
- Q4_K GEMV deep dive: github.com/vijay-kodamalla/gemv-q4_k-optimization
- vLLM Triton backend: vllm.ai/blog/2026-03-04-vllm-triton-backend-deep-dive
- CUDA graphs in llama.cpp: developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/
- Persistent kernels: ai-hpc.github.io/.../03-Persistent-Kernels/
- FlashInfer: github.com/flashinfer-ai/flashinfer
- 600+ optimization techniques: aussieai.com/blog/llm-inference-optimization
