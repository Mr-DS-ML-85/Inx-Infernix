# INFFERNIX — MASTER RESEARCH & IMPLEMENTATION PLAN
## The Complete Blueprint to Build the Fastest Inference Engine in the World
## Deadline: Qurbani Eid 2026-05-27
## Current: 55.4 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — Target: 777 tok/s

---

## TABLE OF CONTENTS

1. Executive Summary
2. Hardware Targets & Performance Ceilings
3. Architecture Overview
4. Research Sources & References
5. Phase 0: Build Fix (MUST DO FIRST)
6. Phase 1: DP4A Inline Dequant (THE KEY OPTIMIZATION)
7. Phase 2: Kernel Fusion
8. Phase 3: CUDA Graphs & Execution Optimization
9. Phase 4: PagedAttention v2
10. Phase 5: Serving Infrastructure (Continuous Batching, Chunked Prefill)
11. Phase 6: KV Cache Optimization
12. Phase 7: Speculative Decoding
13. Phase 8: MoE & MLA Support
14. Phase 9: Multi-GPU (TP/PP/EP)
15. Phase 10: Cross-Platform Backends
16. Phase 11: Advanced Optimizations
17. Phase 12: WebGPU Browser Backend
18. Complete Optimization Catalog (695+ techniques)
19. Competitive Analysis
20. Research Papers & Sources

---

## 1. EXECUTIVE SUMMARY

Infernix is a pure Rust modular AI inference engine targeting performance
parity with llama.cpp while adding features from vLLM (PagedAttention,
continuous batching) and novel techniques (TurboQuant, MoE Stackable).

Current state: 55.4 tok/s on Qwen 0.5B Q4_K_M (RTX 4060, 8GB VRAM)
Theoretical peak: 777 tok/s (only 7% utilization — massive room for improvement)
Key bottleneck: 3 build errors blocking all work
Deadline: Qurbani Eid 2026-05-27

### The 3 Critical Insights

1. DP4A INLINE DEQUANT (from llama.cpp)
   Don't dequantize weights then multiply. Multiply IN quantized space.
   8x less memory traffic, 2x more compute throughput.
   This single optimization could take us from 55 → 250+ tok/s.

2. PAGEDATTENTION v2 (from vLLM)
   Paged KV cache eliminates memory fragmentation.
   4x throughput improvement for multi-user serving.
   Single-pass online softmax (v2) is 2x faster than v1.

3. KERNEL DISPATCH SYSTEM (Infernix original)
   Format-aware kernel registry. Load only kernels needed for the model.
   Mixed precision support. Template-based generation.

---

## 2. HARDWARE TARGETS & PERFORMANCE CEILINGS

### Primary Target: NVIDIA RTX 4060 (8GB VRAM, Ada Lovelace, SM 8.9)
```
Memory bandwidth: 272 GB/s
FP32 compute: 15.1 TFLOPS
INT8 compute (dp4a): 121 TOPS
Tensor Core: 121 TFLOPS (FP16)

Qwen 0.5B Q4_K_M (350 MB):
  Theoretical max TG: 272 / 0.35 = 777 tok/s (memory-bound)
  Current: 55 tok/s → 7% of peak

Qwen 3B Q4_K_M (1.8 GB):
  Theoretical max TG: 272 / 1.8 = 151 tok/s

DeepSeek-V3 671B (AWQ 4-bit, ~340 GB):
  Needs OLLM SSD offload — not for this hardware
```

### Secondary Targets
```
Father's Intel i5 8th Gen (CPU only):
  AVX2, 4C/8T, ~40 GB/s RAM bandwidth
  Target: 10-20 tok/s for Qwen 0.5B Q4_K_M

Friend's MacBook M3 (Metal):
  Unified memory, ~100 GB/s bandwidth
  Target: 50-80 tok/s for Qwen 0.5B Q4_K_M

Browser (WebGPU):
  Target: 30-60 tok/s for Qwen 0.5B Q4_K_M on Chrome
```

### Performance Ladder
```
55 tok/s  (current, has 3 build errors)
100 tok/s (fix build + re-add fused gate+up)
150 tok/s (DP4A inline dequant)
250 tok/s (all DP4A formats + quantized LM head)
350 tok/s (CUDA Graphs + concurrent streams)
450 tok/s (fused kernels + register-only GEMV)
550 tok/s (Flash Attention FP16 WMMA)
777 tok/s (theoretical bandwidth ceiling)
```

---

## 3. ARCHITECTURE OVERVIEW

### Workspace Crates
```
infernix-core      — Types, config, errors (zero heavy deps)
infernix-tensor    — Custom tensor library (CPU + CUDA backends)
infernix-model     — Model loading (GGUF, safetensors), tokenization
infernix-engine    — Central orchestrator (Backend + Scheduler + KV Cache)
infernix-api       — Axum HTTP server (OpenAI/Ollama/Anthropic compatible)
infernix-py        — Python bindings via PyO3
```

### Key Design Patterns
```
Backend trait:  async_trait Backend { generate(), stream_tokens(), load_model() }
Feature-gated:  #[cfg(feature = "cuda")] behind Cargo feature
Inline CUDA:    Kernel source as const &str in cuda.rs
                Pre-compiled .ptx in src/cuda/kernels/ preferred
                NVRTC compilation as fallback
Quantization:   Follow llama.cpp as primary reference
                Q4_K block layout: 144 bytes/block
                dp4a integer dot product for GEMV
```

### CUDA Kernel Inventory
```
Kernel                        File           Purpose
softmax_f32                   cuda.rs        Warp-shuffle softmax
rms_norm_f32                  cuda.rs        RMSNorm
rope_f32                      cuda.rs        Rotary position embedding
dequant_q4_k_f32              cuda.rs        Q4_K dequantization
flash_attn_f32                cuda.rs        Tiled attention (online softmax)
flash_attn_decode_f32         cuda.rs        Decode-optimized (Q_len=1)
fused_residual_norm_rope      cuda.rs        Fused residual+RMSNorm+RoPE
fused_silu_mul                cuda.rs        Fused SwiGLU gate
persistent_ffn_swiglu         cuda.rs        FFN with SwiGLU
gemv_q4k_f32                  cuda.rs        Q4_K GEMV with dp4a
gemv_f32                      cuda.rs        f32 GEMV for small projections
gemv_quant                    cuda/kernels/  Unified quantized GEMV
```

---

## 4. RESEARCH SOURCES & REFERENCES

### Internal Research Documents
```
research/rdma-distributed-inference.md    — RDMA architecture (async-rdma + rdma-sys)
research/sdk-design.md                    — Pure Rust SDK (no Python/PyO3)
research/master-implementation-plan.md    — 11-phase build plan
research/kernel-dispatch-system.md        — Format-aware kernel dispatch
research/master-optimization-reference.md — 50 optimizations (vLLM + llama.cpp)
research/llamacpp-webgpu-analysis.md      — WebGPU backend analysis
```

### Key Papers
```
"Llamas on the Web" (arXiv:2605.20706v1, May 2026)
  — LlamaWeb: WebGPU backend for llama.cpp
  — 16 devices, 8 vendors, 23 weight formats
  — Register dequant for GEMV, shared mem dequant for GEMM
  — Static memory planning, template-based kernel gen
  — 29-33% less memory, 45-69% faster decode than WebLLM

"DFlash" (arXiv:2602.06036, Feb 2026)
  — Block diffusion speculative decoding
  — ⚠️ UNSTABLE — use EAGLE-3 instead

"FlashAttention-3" (2024)
  — Hopper WMMA, warp specialization, FP8
  — Not applicable to RTX 4060 (Ada Lovelace)

"MLA" (ACL 2025)
  — Multi-head Latent Attention (DeepSeek-V2/V3)
  — 92% KV reduction, 0.5% quality loss

"TurboQuant" (ICLR 2026)
  — PolarQuant + QJL for 3-bit KV cache
  — <0.5% perplexity loss

"EAGLE-3" (2025)
  — Lightweight draft transformer, 3-4x speedup
  — RECOMMENDED over DFlash

"SmoothQuant" (2024)
  — W8A8 with per-channel scaling
  — Viable on RTX 4060 (INT8 tensor cores)
```

### Key Projects Studied
```
llama.cpp    — CUDA kernels, DP4A, Flash Attention, GGUF, all backends
vLLM         — PagedAttention, continuous batching, CUDA Graphs, TP/PP/EP
FlashInfer   — Ragged tensor, paged KV, block sparse attention
SGLang       — RadixAttention, prefix caching
TensorRT-LLM — FP4/MXFP4, kernel fusion
MLC-LLM      — TVM codegen, WebGPU
LlamaWeb     — WebGPU backend for llama.cpp
```

---

## 5. PHASE 0: BUILD FIX (MUST DO FIRST)

### Status: 🔧 In Progress
### Impact: BLOCKING — nothing works without this

### Current Build Errors (3)
```
Error 1: cudarc type mismatch in launch() return type
Error 2: stale fingerprint issue (incremental compilation)
Error 3: unused import or type error in rewrite path
```

### Fix Strategy
```bash
# Step 1: Clean build
cargo clean

# Step 2: Fix errors one by one
# Step 3: Verify build
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda

# Step 4: Run benchmark to confirm 55.4 tok/s preserved
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```

### Verification
```
Build: cargo build --release --features cuda  → 0 errors
Perf: 55.4 tok/s on Qwen 0.5B Q4_K_M
MITM: INFERNIX_DEBUG_MITM=1 passes all checks
```

---

## 6. PHASE 1: DP4A INLINE DEQUANT — THE KEY OPTIMIZATION

### Status: 📋 Planned
### Impact: +4-8x (55 → 250+ tok/s)
### Priority: HIGHEST

### The Insight (from llama.cpp)
```
WRONG (what most engines do):
  Load Q4_K weights → DEQUANT to FP32 → cuBLAS GEMM → result
  Memory: 782 MB/token (dequantized to f32)
  Compute: FP32 FMA (32 FLOPS/cycle)

RIGHT (llama.cpp way):
  Load Q4_K weights → DP4A dot product IN QUANTIZED SPACE → result
  Memory: 98 MB/token (stays packed)
  Compute: INT8 dp4a (64 OPS/cycle — 2x faster)
  8x less memory traffic, 2x more compute throughput
```

### Implementation Plan
```
For each quantization format, implement vec_dot kernel:
  1. Load 4 consecutive quantized weights as packed INT32
  2. Load FP32 activations, convert to INT8 via per-block scale
  3. Use __dp4a for 4-element dot product accumulation
  4. Final result converted back to FP32 via accumulated scales

Kernels to implement:
  gemv_q4_0   — Q4_0 × Q8_1 → INT32 via dp4a
  gemv_q4k    — Q4_K × Q8_1 → INT32 via dp4a (2pack strategy)
  gemv_q5_0   — Q5_0 × Q8_1 → INT32 via dp4a
  gemv_q5k    — Q5_K × Q8_1 → INT32 via dp4a
  gemv_q6k    — Q6_K × Q8_1 → INT32 via dp4a
  gemv_q8_0   — Q8_0 × Q8_1 → INT32 via dp4a
  gemv_q2k    — Q2_K × Q8_1 → INT32 via dp4a
  gemv_q3k    — Q3_K × Q8_1 → INT32 via dp4a
  gemv_fp16   — FP16 × FP16 → FP32 via FFMA (no tensor cores)
  gemv_fp32   — FP32 × FP32 → FP32 via FFMA
```

### Activation Pre-Quantization
```
Before GEMV: quantize activations to Q8_1 format
  Per-block: max_abs → scale → INT8 values
  Store: {scale: f16, values: [i8; 32]} per block
  One kernel launch, reused for all projections
```

### Key: 2pack Strategy (from llama.cpp mmvq.cu)
```
Each thread pair processes 2 block columns.
  Thread 0: processes column 2k
  Thread 1: processes column 2k+1
  Both share the same activation Q8 block.
  Reduces memory reads for activations by 2x.
```

### Verification
```
MITM: Compare DP4A output vs CPU dequant+matmul
  Mean Squared Error < 1e-7
Perf: Should see 55 → 150+ tok/s immediately
```

---

## 7. PHASE 2: KERNEL FUSION

### Status: 📋 Planned
### Impact: +20-42%
### Priority: HIGH

### Fusion Targets

#### 7a. Fused Gate+Up SwiGLU (RE-ADD)
```
Was at 53.6 tok/s, lost in rewrite.
Single kernel reads x once, computes both gate_proj and up_proj,
applies SiLU to gate, multiplies, writes once.
Impact: +26% (proven)
```

#### 7b. Fused RMS Norm
```
y = x * rsqrt(mean(x^2) + eps) * weight
Single kernel pass using warp-level reduction.
Impact: +5-10%
```

#### 7c. Fused Residual + RMSNorm + RoPE
```
Already implemented (fused_residual_norm_rope).
Verify it's being used correctly in forward pass.
```

#### 7d. Fused QKV Projection
```
If Q/K/V use same format: single kernel, 3 outputs.
Shares Q8 activation quantization across all 3.
Impact: eliminates 48 launches/token (2×24 layers)
```

#### 7e. GEMV + Post-Op Fusion
```
Fuse bias add, SiLU/GELU, scaling into GEMV kernel.
Each warp computes one output element, applies activation in-kernel.
No intermediate global memory write.
```

---

## 8. PHASE 3: CUDA GRAPHS & EXECUTION OPTIMIZATION

### Status: 🔧 In Progress (was disabled due to NaN bug)
### Impact: +5-15%
### Priority: MEDIUM (not the main bottleneck at 55 tok/s)

### 5 CUDA Graph Modes
```
NONE              — No graphs, pure eager (debug only)
PIECEWISE         — Graphs for sub-graphs BETWEEN attention ops
FULL              — Entire forward pass as one graph
FULL_DECODE_ONLY  — Full graph ONLY for uniform decode batches
FULL_AND_PIECEWISE — Full for decode, piecewise for everything (DEFAULT)
```

### Implementation Strategy
```
Start with PIECEWISE (safest):
  - Capture graphs for non-attention operations
  - Attention runs eager (not graph-compatible)
  - Most flexible mode

Upgrade to FULL_AND_PIECEWISE:
  - Full graph for uniform decode batches (all seq_len=1)
  - Piecewise for prefill/mixed batches
  - Best overall performance

Graph capture:
  - During warmup runs (first forward pass)
  - Different batch sizes captured separately
  - Cached and replayed for matching batches
```

### NaN Bug Fix
```
Previous issue: pos was baked as constant in graph
Fix: parameterized pos slot OR piecewise capture at attention boundary
```

---

## 9. PHASE 4: PAGEDATTENTION v2

### Status: 📋 Planned
### Impact: 4x throughput (multi-user serving)
### Priority: HIGH for serving, MEDIUM for single-user

### Design
```
KV cache stored in fixed-size blocks (16 tokens each).
Non-contiguous in GPU memory.
Block table maps logical → physical blocks.

K cache: [num_blocks, num_kv_heads, head_size/x, block_size, x]
V cache: [num_blocks, num_kv_heads, head_size, block_size]

Single-pass online softmax (v2):
  1. Query loaded into shared memory
  2. Outer loop: iterate over blocks
  3. Inner loop: read key vectors
  4. QK dot product with cross-thread-group reduction
  5. Online softmax: track qk_max, exp_sum
  6. Value dot product with normalized logits
  7. Warp → block reduction for final output
```

### Rust Implementation
```rust
pub struct PagedKVCache {
    k_cache: CudaBuffer<f16>,  // or Q8/Q4
    v_cache: CudaBuffer<f16>,
    block_size: usize,         // default 16
    free_blocks: Vec<usize>,
    block_tables: HashMap<SeqId, Vec<usize>>,
}
```

---

## 10. PHASE 5: SERVING INFRASTRUCTURE

### Status: 📋 Planned
### Impact: Multi-user throughput
### Priority: HIGH for production

### 5a. Continuous Batching
```
Scheduler runs every iteration.
Can ADD/REMOVE requests mid-batch.
No padding waste, GPU always busy.

Algorithm:
  1. Check finished requests → free KV blocks
  2. Check waiting queue → allocate KV blocks
  3. Add to running batch
  4. Execute one forward pass
  5. Repeat
```

### 5b. Chunked Prefill
```
Split long prompts into chunks (512 tokens).
Process one chunk per iteration, interleave with decode.
Bounds iteration time, predictable decode latency.
```

### 5c. Prefix Caching (Hash-based, vLLM style)
```
Cache KV blocks by content hash.
hash(parent_hash, block_tokens, extra_hashes)
O(1) lookup per block (HashMap).
Only full blocks cached.
LRU eviction from free queue.
```

### 5d. Disaggregated Prefill-Decode
```
Separate prefill (compute-bound) and decode (memory-bound).
KV cache transfer between instances.
Via RDMA for production, shared memory for local.
```

---

## 11. PHASE 6: KV CACHE OPTIMIZATION

### Status: 📋 Planned
### Impact: 2-4x memory savings
### Priority: HIGH

### 6a. KV Cache Quantization
```
FP16 → Q8_0: 2x compression, minimal quality loss
FP16 → Q4_0: 4x compression, some loss on long contexts
FA kernels consume quantized K directly (dequant in shared memory)
```

### 6b. KV Cache Eviction
```
H2O: Keep heavy hitters (highest cumulative attention scores)
SnapKV: One-shot selection during prefill
StreamingLLM: First K tokens + recent window (attention sink)
```

### 6c. TurboQuant (Infernix original)
```
PolarQuant + QJL for 3-bit KV cache.
Lloyd-Max codebook + bit-packing.
<0.5% perplexity loss.
```

### 6d. MLA (Multi-head Latent Attention)
```
DeepSeek-V2/V3 native: c_KV = W_DKV * x (512 dim vs 32768)
56x KV cache reduction.
MHA2MLA retrofit for Llama/Qwen with 0.3-0.6% data fine-tuning.
```

---

## 12. PHASE 7: SPECULATIVE DECODING

### Status: ⚠️ DFlash UNSTABLE
### Impact: 2-4x speedup
### Priority: MEDIUM

### Recommended: EAGLE-3
```
Dedicated lightweight draft transformer (1-2 layers).
Feature injection from multiple target model layers.
Tree verification with tree attention mask.
3-4x speedup. Stable and well-tested.
```

### Also Good: Lookahead Decoding
```
N-gram pool with Jacobi iteration.
No draft model needed. 1.5-2.5x speedup.
```

### Also Good: Medusa
```
Multiple MLP prediction heads.
Tree attention verification. 2.2-3.6x speedup.
```

### DFlash (⚠️ UNSTABLE)
```
Block diffusion speculative decoding (arXiv:2602.06036).
Claims 6x lossless acceleration.
Very recent (Feb 2026), experimental.
KEEP as --dflash flag with explicit "unstable" warning.
DO NOT use in production.
```

---

## 13. PHASE 8: MoE & MLA SUPPORT

### Status: 📋 Planned
### Impact: Enable DeepSeek-V3, Mixtral, Qwen3-MoE
### Priority: MEDIUM

### MoE Support (MUL_MAT_ID pattern)
```
Router → top-K → dispatch each (token, expert) pair
One warp per (token, expert), AtomicAdd for accumulation
Expert batching: all tokens for one expert in one GEMM
```

### MoE Stackable (Infernix original)
```
Track active experts, cache only active expert KV.
32x sparsity for MoE models.
Stacks with TurboQuant for 20x+ combined compression.
```

### MLA Implementation
```
Low-rank joint KV decomposition.
c_KV = W_DKV * x (512 dim vs 32768 full MHA)
Absorb W_UK into W_Q for efficient decode.
92% KV reduction with 0.5% quality loss.
```

---

## 14. PHASE 9: MULTI-GPU (TP/PP/EP)

### Status: 📋 Planned
### Impact: Scale to larger models
### Priority: LOW (not needed for 0.5B on single GPU)

### Tensor Parallelism
```
Column parallel: W = [W1 | W2], each GPU holds shard
Row parallel: W = [W1; W2], all-reduce for complete output
Communication: NCCL over NVLink/PCIe
```

### Pipeline Parallelism
```
Split by layers across nodes.
Micro-batching for pipeline overlap.
```

### Expert Parallelism
```
Each GPU holds subset of MoE experts.
All-to-all for token routing.
```

---

## 15. PHASE 10: CROSS-PLATFORM BACKENDS

### Status: 📋 Planned
### Priority: MEDIUM (Metal for friend, CPU for father)

### 10a. Metal Backend (Apple Silicon — friend's MacBook M3)
```
Metal compute shaders in MSL.
Unified memory: zero-copy CPU↔GPU.
Quantized GEMV/GEMM for all formats.
Flash Attention Metal kernel.
ubatch-size controls Metal encoder workload.
```

### 10b. CPU Backend (Intel i5 8th Gen — father's laptop)
```
AVX2 (256-bit): vectorized dot products, 8x FP32 or 32x INT8
VNNI: _mm256_dpbusd_epi32 for INT8 dot products
Tiled matmul for cache locality
mmap for model loading
```

### 10c. Vulkan Backend (Cross-platform GPU)
```
SPIR-V shaders with specialization constants.
Works on NVIDIA, AMD, Intel, ARM Mali.
Pipeline caching for shader compilation warmup.
Can be faster than ROCm on some AMD GPUs.
```

### 10d. ROCm Backend (AMD GPUs)
```
Port of CUDA via HIP.
No DP4A equivalent → __builtin_amdgcn_sdot4 or FP32 fallback.
MFMA for flash attention.
```

---

## 16. PHASE 11: ADVANCED OPTIMIZATIONS

### 11a. Flash Attention FP16 WMMA
```
Tensor core path: wmma::mma_sync for FP16 matrix multiply.
Head sizes 64, 80, 128, 256.
FP16 accumulation (faster but less precise).
2-4x faster than f32 path.
RTX 4060 has FP16 tensor cores → viable!
```

### 11b. Quantized LM Head
```
Currently: 519 MB f32 = 24% of total
Q4_K: ~65 MB (8x reduction)
Q8_0: ~130 MB (4x reduction)
Previous test: Q8_0 was 43% slower (buggy test, needs re-test)
```

### 11c. Concurrent Q/K/V Streams
```
3 projections on 3 CUDA streams.
Same input x, independent GEMV operations.
Coordinated via CUDA events.
Impact: +10-15% (from llama.cpp research)
```

### 11d. SmoothQuant W8A8
```
Per-channel scaling: s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
Fuse scale into LayerNorm.
INT8 × INT8 matmul (2x faster than FP16 on tensor cores).
RTX 4060 has INT8 tensor cores → viable!
```

### 11e. Adaptive Quantization (Mixed Precision Per Layer)
```
Importance matrix: per-weight importance from calibration.
Auto-adaptive: first/last layers at Q6_K/Q8_0, middle at Q4_K.
Best quality/size tradeoff.
```

### 11f. Early Exit
```
Confidence-based exit: if softmax entropy < threshold, stop.
Layer freezing: skip remaining layers for easy queries.
10-30% speedup for simple queries.
```

### 11g. Sliding Window Attention
```
Each token attends only to previous W tokens.
Mistral, Gemma 2, Phi-3 use this.
Reduces KV cache memory for long sequences.
```

---

## 17. PHASE 12: WebGPU BROWSER BACKEND

### Status: 📋 Planned
### Priority: LOW (after native is fast)

### Based on LlamaWeb (arXiv:2605.20706v1)

### Key Design Principles
```
1. Static memory planning (ALL memory at startup)
   - Arena pattern for kernel parameters
   - Pre-allocated intermediate buffers
   - No dynamic allocation during inference

2. Template-based kernel generation
   - One kernel template per operation type
   - Format-specific dequant at compile time
   - Device-specific tuning parameters
   - Pipeline caching after first compilation

3. Register dequant for GEMV (NOT shared memory)
   - GEMV is memory-bound
   - Shared memory tiling is bad for GEMV
   - Dequantize directly into registers
   - Same kernel supports ALL quant formats

4. Shared memory dequant for GEMM (prefill)
   - GEMM is compute-bound
   - Dequant into shared memory
   - Reuse across output elements
```

### Browser Targets
```
Chrome (Dawn):  Best performance, most stable
Safari (WebKit): Strict memory limits (<500 MB on iOS)
Firefox (wgpu):  50x slower than Chrome — deprioritize
Safety checks:   5-42% overhead, minimal for decode
```

### Performance Expectations
```
WebGPU vs CUDA:   CUDA 2.5x faster decode (tensor cores)
WebGPU vs Metal:  Metal 1.5x faster decode
WebGPU vs Vulkan: WebGPU WINS on some configs!
  Apple GPU: 59% faster prefill, 45% faster decode
  AMD GPU: WebGPU 3x faster prefill
```

---

## 18. COMPLETE OPTIMIZATION CATALOG

### 695+ Techniques Across 67 Categories

### Performance-Critical (implement first)
```
Category 25: MatMul/GEMM (11 techniques)
Category 37: Attention Optimization (43 techniques)
Category 53: Kernel Optimizations (10 techniques)
Category 21: Activation Function Optimizations (9 techniques)
Category 22: Normalization Optimization (5 techniques)
Category 24: FFN Optimization (13 techniques)
Category 26: Positional Encoding (8 techniques)
Category 29: Decoding Algorithms (15 techniques)
Category 31: Speculative Decoding (14 techniques)
Category 33: Mixture-of-Experts (6 techniques)
Category 41: KV Cache (16 techniques)
Category 42: KV Cache Memory Reduction (17 techniques)
Category 36: Orchestration & Serving (9 techniques)
```

### Memory & Quantization
```
Category 13-18: All quantization types (60+ techniques)
Category 50: Sparsity (8 techniques)
Category 51: Memory Utilization (12 techniques)
Category 3: Model Compression (7 techniques)
Category 20: Parameter/Weight Sharing (7 techniques)
Category 58: Low-Rank Matrix (5 techniques)
```

### Architecture & Scheduling
```
Category 35: Ensemble Multi-LLM (11 techniques)
Category 46: Prefill Optimizations (9 techniques)
Category 47: Parallel Programming (18 techniques)
Category 39: Long Context (4 techniques)
Category 40: Caching (10 techniques)
Category 60: Next-Gen Architectures (8 techniques)
```

### Arithmetic & Low-Level
```
Category 55: Computation Optimizations (16 techniques)
Category 56: Arithmetic Optimizations (12 techniques)
Category 62: Loop Optimizations (20 techniques)
Category 63: Low-Level Coding (13 techniques)
Category 52: Numerical Representation (6 techniques)
```

---

## 19. COMPETITIVE ANALYSIS

### vs llama.cpp
```
Their strengths:
  - DP4A inline dequant (THE key optimization)
  - CUDA kernel fusion (fused RMS norm, gate+up SwiGLU)
  - Concurrent Q/K/V streams
  - 20+ quantization formats
  - Flash Attention WMMA
  - CUDA Graphs
  - Metal backend (first-class)
  - mmap model loading

Our advantages:
  - Pure Rust (safety, no C++ UB)
  - Modular architecture (easy to add backends)
  - PagedAttention v2 (llama.cpp doesn't have this)
  - Continuous batching (llama.cpp server is basic)
  - TurboQuant (novel KV compression)
  - MoE Stackable (novel sparsity)
  - Kernel dispatch system (format-aware)
  - WebGPU backend (LlamaWeb-style)
```

### vs vLLM
```
Their strengths:
  - PagedAttention v2 (gold standard)
  - Continuous batching (iteration-level scheduling)
  - CUDA Graphs (5 modes)
  - Tensor/Pipeline/Expert Parallelism
  - Fused MoE kernels
  - torch.compile integration
  - Prefix caching (hash-based)
  - Disaggregated prefill-decode

Our advantages:
  - Pure Rust (no Python overhead)
  - Single-binary deployment
  - Works on consumer GPUs (8GB VRAM)
  - CPU/Metal/Vulkan/WebGPU backends
  - TurboQuant + MoE Stackable
  - Format-aware kernel dispatch
  - No torch dependency
```

### vs WebLLM/Transformers.js
```
Their strengths:
  - Browser-native
  - Easy to use

Our advantages (LlamaWeb-style):
  - 29-33% less memory
  - 45-69% faster decode
  - 177,691 compatible models (vs 400)
  - 23 weight formats (vs 6)
  - Static memory planning
  - Template-based kernel generation
```

---

## 20. RESEARCH PAPERS & SOURCES

### Papers Read
```
[1] "Llamas on the Web" (arXiv:2605.20706v1, May 2026)
    — WebGPU backend for llama.cpp, 16 devices, 8 vendors
[2] "FlashAttention" (Dao et al., NeurIPS 2022)
    — IO-aware attention, online softmax
[3] "FlashAttention-3" (2024)
    — Hopper WMMA, warp specialization, FP8
[4] "Flash-Decoding" (Dao et al., 2023)
    — Decode-optimized attention
[5] "MLA" (ACL 2025)
    — Multi-head Latent Attention (DeepSeek-V2/V3)
[6] "TurboQuant" (ICLR 2026)
    — PolarQuant + QJL for 3-bit KV cache
[7] "DFlash" (arXiv:2602.06036, Feb 2026)
    — Block diffusion speculative decoding ⚠️ UNSTABLE
[8] "EAGLE-3" (2025)
    — Lightweight draft transformer, 3-4x speedup
[9] "SmoothQuant" (Xiao et al., 2024)
    — W8A8 with per-channel scaling
[10] "GPTQ" (Frantar et al., 2023)
     — Gradient-based post-training quantization
[11] "AWQ" (Lin et al., 2026)
     — Activation-aware weight quantization
[12] "QLoRA" (Dettmers et al., 2023)
     — NF4 quantization for fine-tuning
[13] "vLLM" (Kwon et al., 2023)
     — PagedAttention, continuous batching
[14] "SGLang" (2024)
     — RadixAttention, prefix caching
```

### Source Code Studied
```
llama.cpp:    ggml-cuda/mmvq.cu, vecdotq.cuh, mmq.cuh, fattn-mma-f16.cu
vLLM:         vllm/attention/backends/, vllm/worker/, vllm/core/
FlashInfer:   flashinfer/csrc/gemv/, flashinfer/csrc/group_gemm/
LlamaWeb:     ggml-webgpu.cpp, shader-lib.cpp
```

### Community Resources
```
llama.cpp Discussion #17621: CUDA optimizations
llama.cpp PR #16715: GEMV fusion
llama.cpp PR #14800: Fused RMS Norm
llama.cpp PR #20644: NVFP4 dp4a kernel
vLLM design docs: CUDA Graphs, DBO, Prefix Caching
```

---

## IMPLEMENTATION ORDER (by impact)

```
WEEK 1 (before deadline):
  1. Fix 3 build errors                          [BLOCKING]
  2. Re-add fused gate+up SwiGLU                  [+26%]
  3. DP4A inline dequant for Q4_K                 [+4-8x]
  4. Concurrent Q/K/V streams                     [+10-15%]

WEEK 2 (after deadline):
  5. DP4A for all formats (Q5_K, Q6_K, Q8_0, etc)
  6. Quantized LM head (Q4_K or Q8_0)
  7. Fused RMS norm kernel
  8. CUDA Graphs (PIECEWISE mode)

WEEK 3:
  9. Flash Attention FP16 WMMA
  10. PagedAttention v2
  11. Continuous batching
  12. Prefix caching

WEEK 4:
  13. EAGLE-3 speculative decoding
  14. KV cache quantization (Q8/Q4)
  15. Chunked prefill
  16. MoE support (MUL_MAT_ID)

MONTH 2:
  17. MLA (low-rank KV)
  18. TurboQuant (3-bit KV)
  19. Metal backend (MacBook M3)
  20. CPU backend (father's laptop)

MONTH 3+:
  21. Tensor/Pipeline Parallelism
  22. WebGPU backend
  23. Vulkan backend
  24. ROCm backend
  25. Advanced optimizations (early exit, SmoothQuant, etc.)
```

---

## BUILD & TEST COMMANDS

```bash
# Build
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda

# Benchmark
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32

# Debug (MITM)
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 2

# Per-token timing
INFERNIX_DEBUG_TOKENS=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```
