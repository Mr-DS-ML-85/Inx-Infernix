# llama.cpp CUDA Optimizations — Assessment for infernix-rs

## Executive Summary

llama.cpp's CUDA backend has 138 files with highly optimized kernels. infernix-rs already implements many core concepts but has gaps. This document maps each optimization area to what infernix-rs has vs what's missing.

---

## 1. Custom CUDA GEMV Kernels (No cuBLAS)

### llama.cpp Approach
- **File**: `ggml/src/ggml-cuda/mmvq.cu` + `vecdotq.cuh`
- **Architecture**: Templated kernel parameterized on quantization type, output columns, fusion support
- **Key design**: 16 threads per warp handle Q4_K block (not 32), leaving 16 idle but minimizing instruction count
- **dp4a usage**: Two dp4a calls per iteration — one for weighted dot product, one for sum of q8_1 values
- **Formula**: `scale * Σ(q4 * q8) - min_scale * Σ(min * q8)`
- **Warp dispatch**: `nwarps` varies by architecture (4 for generic, 8 for RDNA4 with Q4_K)
- **Small-K optimization**: Increases `rows_per_block` when blocks_per_row is small
- **Dedicated MoE kernel**: `mul_mat_vec_q_moe` with one warp per token

### infernix-rs Status: ✅ IMPLEMENTED (recently optimized)
- **File**: `crates/infernix-tensor/src/cuda.rs` + `cuda/kernels/gemv_quant.cu`
- **Has**: Warp-cooperative dp4a, 2pack strategy, Q4_K support
- **Has**: Unified kernel for Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K
- **Missing**: Architecture-specific `nwarps` tuning (currently fixed)
- **Missing**: Small-K optimization for small projection matrices
- **Missing**: Dedicated MoE GEMV kernel

### Key Insight from Research
> "At arithmetic intensity = 2, instruction count is everything." The upstream llama.cpp kernel wins with 4.78M instructions vs 7.33M for the best custom variant. The 2pack strategy adds 2.55M extra instructions from indexing overhead.

**Recommendation**: The recently optimized kernel is good. For further gains, simplify indexing to reduce instruction count toward llama.cpp's 4.78M target.

---

## 2. Flash Attention

### llama.cpp Approach
- **Files**: `fattn.cu`, `fattn-tile.cu`, `fattn-vec.cuh`, `fattn-wmma-f16.cu`, `fattn-mma-f16.cuh`
- **Multiple variants**: Tile-based, vector-based, WMMA-based, MMA-intrinsic-based
- **Key design**: 128 threads per block, warp-per-column structure
- **Online softmax**: Running max tracking with exponential rescaling
- **Q preprocessing**: Q quantized to q8_1 in shared memory when K is quantized
- **Tiled computation**: K×Q dot products in tiles of 128 rows
- **V accumulation**: FMA with softmax weights, maintaining D/2 accumulators per thread
- **Cross-warp reduction**: Shared memory for inter-warp max and sum
- **Split-K support**: When gridDim.y > 1, normalization deferred to merge kernel
- **Head dimensions**: Supports 40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576
- **GQA/MQA**: K can have extra dimensions (RoPE packed), V has smaller native head size
- **Attention sinks**: Special handling for sink tokens
- **Logit softcapping**: Optional tanh-based softcapping

### infernix-rs Status: ⚠️ PARTIAL
- **File**: `crates/infernix-tensor/src/cuda.rs`
- **Has**: `flash_attn_f32` — tiled attention with online softmax
- **Has**: `flash_attn_decode_f32` — decode-optimized path (Q_len=1)
- **Missing**: WMMA/MMA tensor core paths (only f32, no f16 accumulation)
- **Missing**: Q8_1 quantized Q path (Q always f32)
- **Missing**: Split-K support for large head dimensions
- **Missing**: Logit softcapping
- **Missing**: Attention sinks
- **Missing**: GQA/MQA optimized paths
- **Missing**: Head dimensions beyond 128

### Key Gap
The f32-only path misses significant performance. llama.cpp's WMMA path uses tensor cores for 4-8x speedup on attention.

**Recommendation**: Add f16 accumulation path with WMMA intrinsics for Ada Lovelace.

---

## 3. KV Cache Quantization

### llama.cpp Approach
- **No dedicated file** — handled within flash attention and dequantization files
- **K cache**: Quantized to q8_1 or q4_0 per block
- **V cache**: Quantized separately (can use different format than K)
- **Dequantization**: Inline in flash attention kernel via `dequantize_V` function pointer
- **Format dispatch**: Compile-time template selection based on K/V type

### infernix-rs Status: ⚠️ PARTIAL
- **File**: `crates/infernix-engine/src/turboquant.rs`
- **Has**: Walsh-Hadamard rotation (stage 1)
- **Has**: Lloyd-Max quantization codebook (stage 2)
- **Has**: QJL projection (stage 3)
- **Missing**: Per-block K/V separate quantization
- **Missing**: q8_1 KV cache format (llama.cpp's default)
- **Missing**: q4_0 KV cache format
- **Missing**: Inline dequantization in attention kernel
- **Missing**: Runtime KV quant format selection

### Key Gap
TurboQuant is a research-grade implementation (PolarQuant + QJL). llama.cpp uses simpler per-block quantization that's faster to dequantize inline.

**Recommendation**: Add q8_1 and q4_0 KV cache formats alongside TurboQuant. Use simpler formats for speed, TurboQuant for maximum compression.

---

## 4. Quantized GEMM (Batched Matrix Multiply)

### llama.cpp Approach
- **File**: `ggml/src/ggml-cuda/mmq.cu` + `mmq.cuh`
- **Purpose**: Multi-token matrix multiply (prefill phase)
- **Key design**: Uses tensor cores via WMMA/MMA intrinsics
- **Formats**: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K

### infernix-rs Status: ❌ NOT IMPLEMENTED
- No quantized GEMM kernel exists
- Prefill phase uses f32 GEMM (cuBLAS or custom)
- Missing tensor core paths entirely

### Key Gap
GEMM is ~90% of prefill time. This is the highest-leverage missing optimization.

**Recommendation**: Implement Q4_K GEMM with WMMA intrinsics for Ada Lovelace. This alone could 5-10x prefill speed.

---

## 5. Other llama.cpp Optimizations

### 5a. RoPE (Rotary Position Embedding)
- **llama.cpp**: Dedicated `rope.cu` with f16/f32 paths
- **infernix-rs**: ✅ Has `rope_f32` kernel

### 5b. RMSNorm
- **llama.cpp**: Dedicated `norm.cu`
- **infernix-rs**: ✅ Has `rms_norm_f32` kernel

### 5c. Softmax
- **llama.cpp**: Dedicated `softmax.cu` with warp shuffle
- **infernix-rs**: ✅ Has `softmax_f32` kernel

### 5d. SwiGLU FFN
- **llama.cpp**: Fused gate + up projection
- **infernix-rs**: ✅ Has `fused_silu_mul` and `persistent_ffn_swiglu`

### 5e. Fused Operations
- **llama.cpp**: Fused residual + norm + RoPE
- **infernix-rs**: ✅ Has `fused_residual_norm_rope`

### 5f. Multi-GPU
- **llama.cpp**: Tensor parallelism, pipeline parallelism
- **infernix-rs**: ⚠️ Has distributed backend stubs, RDMA support

---

## Priority Matrix

| Optimization | Impact | Effort | Priority |
|-------------|--------|--------|----------|
| Quantized GEMM (WMMA) | 5-10x prefill | High | **P0** |
| Flash Attention f16 path | 2-4x attention | Medium | **P1** |
| KV cache q8_1/q4_0 | 2-4x KV memory | Medium | **P1** |
| GEMV instruction count | 10-20% decode | Low | **P2** |
| MoE GEMV kernel | 2-3x MoE decode | Medium | **P2** |
| Split-K attention | 1.5x long context | Low | **P3** |
| Logit softcapping | Model compat | Low | **P3** |

---

## What vLLM Does That llama.cpp Doesn't

1. **PagedAttention**: Virtual memory for KV cache (infernix-rs has block_allocator)
2. **Continuous batching**: Dynamic request scheduling (infernix-rs has scheduler.rs)
3. **CUDA graph capture**: Eliminates kernel launch overhead
4. **Speculative decoding**: Draft model acceleration (infernix-rs has DFlash)

## What llama.cpp Does That vLLM Doesn't

1. **Custom GEMV**: No cuBLAS overhead (infernix-rs has this)
2. **Per-format kernels**: Optimized for each quantization type
3. **Minimal Python overhead**: Pure C++ (infernix-rs is Rust, similar efficiency)
4. **CPU fallback**: Works without GPU (infernix-rs has Lite backend)

---

## infernix-rs Unique Advantages

1. **TurboQuant**: PolarQuant + QJL for 3.5-bit KV cache (research-grade, not in llama.cpp or vLLM)
2. **MoE Stackable**: Sparse expert routing with KV cache compression
3. **MLA**: Multi-head Latent Attention for DeepSeek models
4. **DFlash**: Block diffusion speculative decoding
5. **EngineFlags**: Runtime control of all optimizations
6. **OLLM**: SSD offload for models exceeding VRAM
