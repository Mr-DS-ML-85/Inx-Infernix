# Infernix — Complete Optimization Reference
## Every optimization from vLLM, llama.cpp, and research papers
## Last updated: 2026-05-26

---

## STATUS LEGEND
- ✅ Implemented
- 🔧 In Progress
- 📋 Planned
- ⚠️ Unstable/Experimental
- ❌ Not Applicable

---

## vLLM OPTIMIZATIONS

### 1. PagedAttention v2 — PAGED KV CACHE
Status: 📋 Planned — CRITICAL for multi-user serving

Concept: Inspired by OS virtual memory. KV cache stored in fixed-size blocks
(16 tokens each) that can be NON-CONTIGUOUS in GPU memory.

Memory Layout:
  K cache: [num_blocks, num_kv_heads, head_size/x, block_size, x]
    x = THREAD_GROUP_SIZE (typically 2), interleaved for coalesced access
  V cache: [num_blocks, num_kv_heads, head_size, block_size]
    Column-oriented: different tokens at same head position contiguous

Block Table: Each sequence maps logical blocks → physical blocks
  Logical [0,1,2] → Physical [7,3,15]
  Attention kernel receives block_tables and indexes into k_cache/v_cache

Kernel Flow (PagedAttention v2 — single-pass):
  1. Query loaded into shared memory (coalesced reads)
  2. Outer loop: iterate over blocks; inner loop: read key vectors
  3. QK dot product with cross-thread-group reduction
  4. Online softmax: track qk_max, exp_sum across ALL context tokens
  5. Value dot product with normalized logits
  6. Warp-level → block-level reduction for final output

Key Template Parameters:
  HEAD_SIZE (128), BLOCK_SIZE (16), NUM_THREADS, THREAD_GROUP_SIZE (2)

v1 vs v2: v1 used two-pass (partial softmax → combine). v2 fuses everything
into ONE kernel using online softmax (single-pass). ~2x faster.

Memory Fragmentation Reduction:
  Without: each sequence pre-allocates max_seq_len → massive waste
  With: allocate blocks on-demand → only full blocks stored
  Copy-on-write for forked sequences (beam search, parallel sampling)
  ~4x throughput improvement from eliminating wasted memory

Implementation Plan for Infernix:
```rust
// crates/infernix-engine/src/paged_attention.rs

pub struct PagedKVCache {
    /// Physical block pool: [max_blocks, num_kv_heads, head_dim, block_size]
    k_cache: CudaBuffer<f16>,  // or Q8/Q4 for quantized
    v_cache: CudaBuffer<f16>,
    /// Block size in tokens (default 16)
    block_size: usize,
    /// Free block tracking
    free_blocks: Vec<usize>,
    /// Per-sequence block tables
    block_tables: HashMap<SeqId, Vec<usize>>,
}

impl PagedKVCache {
    /// Allocate a new physical block for a sequence
    fn allocate_block(&mut self, seq_id: SeqId) -> usize {
        let block_id = self.free_blocks.pop()
            .expect("OOM — no free KV blocks");
        self.block_tables.entry(seq_id).or_default().push(block_id);
        block_id
    }

    /// Free all blocks for a completed sequence
    fn free_sequence(&mut self, seq_id: SeqId) {
        if let Some(blocks) = self.block_tables.remove(&seq_id) {
            self.free_blocks.extend(blocks);
        }
    }

    /// Get physical block table for attention kernel
    fn get_block_table(&self, seq_id: SeqId) -> &[usize] {
        &self.block_tables[&seq_id]
    }
}

// CUDA kernel: paged_attention_decode
// Each thread handles one output element
// Iterates over KV blocks via block_table, computes online softmax
```

### 2. CUDA Graphs — 5 MODES
Status: 🔧 In Progress (basic graph working, was disabled due to NaN bug)

Modes:
  NONE             — No graphs, pure eager. Debug only.
  PIECEWISE        — Graphs for sub-graphs BETWEEN attention ops.
                     Attention runs eager. Most flexible.
  FULL             — Entire forward pass as one graph (including attention).
                     Only works with FlashAttention v3 or FlashInfer.
  FULL_DECODE_ONLY — Full graph ONLY for uniform decode batches (all seq_len=1).
                     Prefill/mixed batches run eager. Saves memory.
  FULL_AND_PIECEWISE (DEFAULT) — Full for decode, piecewise for everything else.
                     Best perf but most memory, longest capture time.

Architecture:
  CUDAGraphWrapper: Wraps any callable with capture/replay
  CudagraphDispatcher: Central controller, inspects BatchDescriptor
  BatchDescriptor: (num_tokens, num_reqs, uniform, has_lora)

Capture: Happens during initial dummy runs. Different batch sizes captured
separately. Cached and replayed for matching batches.

For RTX 4060: Start with PIECEWISE (safest). Upgrade to FULL_AND_PIECEWISE.

### 3. Continuous Batching (Iteration-level Scheduling)
Status: 📋 Planned

Traditional: Static batching — wait for ALL sequences to finish. Wastes GPU.
Continuous: Scheduler runs every iteration. Can ADD/REMOVE requests mid-batch.

Scheduler Algorithm:
  1. Check if any requests finished (EOS, max_tokens, stop strings)
  2. Free their KV cache blocks
  3. Check waiting queue for new requests
  4. Try to allocate KV cache slots for new requests
  5. If successful, add to running batch
  6. Build attention metadata for combined batch
  7. Execute one forward pass
  8. Go to 1

Benefits: No padding waste, no waiting for longest sequence, GPU always busy.

### 4. Chunked Prefill
Status: 📋 Planned

Problem: Long prompts (4096 tokens) block GPU, starving decode requests.
Solution: Split into fixed-size chunks (512 tokens), interleave with decode.

Scheduler behavior:
  1. Prioritize decode requests first
  2. Schedule prefill chunks from waiting requests
  3. If prefill exceeds chunk_budget, split across iterations
  4. Decode and prefill tokens can coexist in same batch

Config: max_num_batched_tokens controls chunk size (e.g., 512, 2048)

### 5. Automatic Prefix Caching
Status: 📋 Planned

Concept: Cache KV blocks by content hash. New requests sharing a prefix
reuse cached blocks instead of recomputing.

Hash scheme: hash(parent_hash, block_tokens, extra_hashes)
  Only FULL blocks cached. Partial blocks not cached.

Data Structures:
  Block Pool: Pre-allocated array of KVCacheBlock (avoids alloc overhead)
  Free Block Queue: Doubly linked list, LRU order (head = evict first)
  Cache Blocks: HashMap<hash, block_id> for O(1) lookup

Workflow (new request):
  1. Hash prompt tokens block-by-block
  2. Look up each hash in cache → get matching block IDs
  3. "Touch" matched blocks: increment ref_cnt, remove from free queue
  4. Allocate new blocks from free queue for remaining tokens
  5. If free queue head is cached, evict it

### 6. Fused MoE Kernel
Status: 📋 Planned

Components:
  FusedMoEPrepareAndFinalizeModular — dispatch/combine (all2all)
  FusedMoEExpertsModular — actual expert computation
  Gating/routing logic

Expert Kernels:
  TritonExperts — Standard, all quant types, silu/gelu/swiglu
  DeepGemmExperts — FP8, grouped quant
  CutlassExpertsFp4 — NVFP4
  MarlinExperts — INT4/INT8/FP8
  FlashInferExperts — NVFP4/FP8

How expert batching works:
  1. Router computes top-K experts per token
  2. Tokens sorted/grouped by assigned expert
  3. All tokens for expert 1 batched into one GEMM
  4. Or: all experts in one large batched GEMM
  5. Results scattered back to original positions

### 7. Speculative Decoding (vLLM methods)
Status: ⚠️ DFlash is UNSTABLE — use EAGLE or draft model instead

Methods:
  EAGLE     — Lightweight head on hidden states. Best general-purpose.
  MTP       — Multi-Token Prediction (DeepSeek-V3 native).
  Draft Model — Separate smaller model (e.g., 68M for 7B target).
  N-gram    — Lookup-based, no model overhead. Modest speedup.
  Medusa    — Multiple prediction heads on target model.

Rejection Sampling:
  Draft proposes tokens with q(x), target computes p(x)
  Accept with probability min(1, p(x)/q(x))
  On rejection, resample from adjusted distribution
  Output distribution identical to target (lossless)

### 8. Tensor Parallelism (Megatron-LM style)
Status: 📋 Planned

Column Parallel (first half of linear layers):
  W = [W1 | W2 | ... | WN], each GPU holds one shard
  Output partitioned across GPUs

Row Parallel (second half):
  W = [W1; W2; ...; WN], each GPU computes partial result
  All-reduce for complete output

Attention: Q/K/V heads split across GPUs
MoE: Expert Parallel (EP), all-to-all for token routing

Communication: NCCL, NVLink (~600 GB/s), InfiniBand (~400 Gb/s)

### 9. Pipeline Parallelism
Status: 📋 Planned

Splits model by layers across nodes.
  Node 1: Layers 0-15, Node 2: Layers 16-31
  Micro-batching for pipeline overlap

When to use: Model doesn't fit in one node's GPUs, no NVLink

### 10. Disaggregated Prefill-Decode
Status: 📋 Planned

Separate prefill (compute-bound) and decode (memory-bound) onto
different GPU instances. Transfer KV cache between them.

Prefill Instance: processes prompt → produces KV cache → transfers
Decode Instance: receives KV cache → generates tokens one-by-one

KV transfer via NIXL or P2P NCCL connector.

### 11. torch.compile Integration
Status: ❌ N/A (Rust engine, no PyTorch)

Two-level: Dynamo (graph capture) → Inductor (code gen)
Piecewise compilation: graph split at attention boundaries
Compilation cache survives restarts

Infernix equivalent: Our custom kernel dispatch system replaces this.

### 12. Dual Batch Overlap (DBO)
Status: 📋 Planned (for multi-GPU)

Overlap MoE all-to-all communication with computation.
Split batch into 2 microbatches, run on 2 CPU threads.
Ping-pong at yield points in FusedMoE kernel.

### 13. FP8/FP4 Quantization
Status: 📋 Planned

FP8 (W8A8): Weights FP8 E4M3, activations FP8
  Per-tensor or per-channel scales
  RTX 4060: NO native FP8 compute (Ada Lovelace limited)
  → Use INT8 or store FP8 KV cache but compute in FP16

NVFP4: 4-bit float weights, Blackwell native (RTX 5090+)
MXFP4: Microscaling format, block size 16/32/128

### 14. Quantized KV Cache
Status: 📋 Planned

Store KV cache in FP8 instead of FP16 → 50% memory reduction.
  FP8 E4M3 for weights/activations (more mantissa precision)
  FP8 E5M2 for gradients (larger dynamic range)
  Dequantized during attention computation

On RTX 4060 (8GB): 2x more sequences concurrent.
Config: --kv-cache-dtype fp8_e4m3

### 15. FlashAttention Integration
Status: ✅ Implemented (custom f32 kernel)

vLLM's attention backend abstraction:
  FlashAttention v2: Tiled, IO-aware, O(N) memory
  FlashAttention v3: Hopper-optimized, FP8, warp specialization
  FlashInfer: Ragged tensor format, paged KV cache, block sparse
  Triton Attention: Python-like GPU programming

Infernix has: custom flash_attn_decode (f32, online softmax)
TODO: FlashAttention with FP16 accumulation (2-4x faster)

### 16. RadixAttention (SGLang) vs vLLM Prefix Caching
Status: 📋 Planned (hash-based, vLLM style)

RadixAttention (SGLang): Token-level prefix matching via radix tree
  More flexible, higher lookup overhead, partial block matches

vLLM: Hash-based block lookup (O(1) per block)
  Simpler, faster lookups, only full-block matches

Infernix: Implement vLLM-style hash-based (simpler, good enough)

---

## LLAMA.CPP OPTIMIZATIONS

### 17. CUDA Kernel Fusion
Status: 🔧 In Progress

17a. Fused RMS Norm:
  y = x * rsqrt(mean(x^2) + eps) * weight
  Single kernel pass using warp-level reduction.
  Impact: ~5-10% TG speedup (eliminates intermediate global memory writes)

17b. Fused Gate+Up SwiGLU:
  Traditionally: gate_proj → silu → elementwise mul with up_proj (3 ops)
  Fused: single kernel reads x once, computes both projections, applies
  silu to gate, multiplies, writes once.
  Impact: 42% improvement on Qwen3 MoE (352 vs 247 t/s on RTX 5090)

17c. GEMV Fusion (mul_mat + activation):
  Fuses post-GEMV ops (bias add, SiLU/GELU, scaling) into GEMV kernel.
  Each warp computes one output element, cooperative quantized block loading.

17d. TopK-MoE Fusion:
  Router softmax + top-K selection + expert GEMV all fused.
  MUL_MAT_ID dispatches to per-expert kernels.
  Warp-level parallel partial sort for top-K.

### 18. Concurrent CUDA Streams for Q/K/V
Status: 🔧 In Progress

Launch Q, K, V projections on 3 concurrent CUDA streams.
Since these are independent GEMV ops on same input, they overlap.
Also: residual connections and KV cache writes on separate streams.
Coordinated via CUDA events for dependencies.
Impact: ~10-15% TG speedup from better GPU utilization.

### 19. DP4A Integer Dot Product (Inline Dequant)
Status: 🔧 In Progress — THIS IS THE KEY OPTIMIZATION

DP4A: dot product of 4 pairs of INT8 values in one clock cycle.
For quantized GEMV:
  1. Load 4 consecutive quantized weights as packed INT32
  2. Load FP32 activations, convert to INT8 via per-block scale
  3. Use __dp4a for 4-element dot product accumulation
  4. Final result converted back to FP32 via accumulated scales

Key insight: INT8 DP4A is FASTER than FP16 tensor cores for batch=1
  Tensor cores need matrix-form input → waste on GEMV
  DP4A: per-element granularity, no tile waste
  64 INT8 OPS/cycle vs 32 FP32 FLOPS/cycle

For Q4_K/Q5_K/Q6_K: complex block structures with super-blocks
  Unpack scales first, then apply DP4A on quantized values

### 20. All Quantization Formats
Status: ✅ Q4_K, Q5_0, Q6_K, Q8_0 supported

Legacy: Q4_0 (4.5 bpw), Q4_1 (5.0), Q5_0 (5.5), Q5_1 (6.0), Q8_0 (8.5)
K-quants: Q2_K (3.0), Q3_K_S/M/L (3.5), Q4_K_S/M (4.5), Q5_K_S/M (5.5),
          Q6_K (6.6), Q8_K (8.5)
  Q4_K_M is the most popular: best quality/speed tradeoff
  _M = mixed precision (attention weights higher bits, FFN lower)
  _S = uniform lower, _L = uniform higher

IQ formats (Importance-Matrix):
  IQ1_S/M (1.6 bpw), IQ2_XS (2.1), IQ3_XS (3.1), IQ4_XS (4.3)
  Codebooks optimized per-block using importance matrix data
  Generated via --imatrix flag during quantization

MXFP4/NVFP4:
  MXFP4: FP4 E2M1 + E8M0 scale per block (4.25 bits/elem)
  NVFP4: NVIDIA's FP4, Blackwell native, dp4a kernel for Ada

### 21. Flash Attention (llama.cpp)
Status: ✅ Implemented (f32 path), need FP16 WMMA path

Two implementations:
  a) Tensor core (WMMA): wmma::mma_sync for FP16 matrix multiply
     Head sizes 64, 80, 128, 256. FP16 accumulation (fast but less precise).
  b) Non-tensor-core: FP32 FMA. Works on Pascal/AMD.

Online softmax (single-pass):
  Maintains running max m and running sum l
  When new max m' > m: rescale accumulated values by exp(m - m')
  Each tile processed, softmaxed, multiplied by V incrementally

Tiling: Q tiles in registers, K/V tiles from shared memory
  Tile sizes: 32x32 or 64x32 for WMMA path

KV cache format: K stored as FP16 or quantized (Q8_0, Q4_0)
  FA reads KV directly in quantized form, dequantizes in shared memory
  (avoids separate dequant kernel launch)

### 22. KV Cache Quantization (llama.cpp)
Status: 📋 Planned

Types: f16, q8_0, q4_0, q4_1, iq4_nl
  Q8_0 K cache: ~2x compression, minimal quality loss
  Q4_0 K cache: ~4x compression, some loss on long contexts
  FA kernels consume quantized K directly

Asymmetric: different types for K and V (K more sensitive)

### 23. Speculative Decoding (llama.cpp)
Status: ⚠️ DFlash UNSTABLE

Draft model: separate smaller GGUF model, 10-20x smaller
N-gram cache: caches n-gram patterns for self-speculative
EAGLE: lightweight prediction head on hidden features
Medusa: multi-head prediction, tree attention verification

Tree verification: all draft candidates form tree, verified in parallel

### 24. MoE Support (MUL_MAT_ID)
Status: 📋 Planned

MUL_MAT_ID: different rows use different weight matrices (experts)
  Router → top-K → MUL_MAT_ID dispatches per (token, expert) pair
  One warp per (token, expert), AtomicAdd for same-expert accumulation
  CPU expert offloading (--n-cpu-moe)

### 25. Memory Mapping (GGUF Loading)
Status: ✅ Implemented

mmap() on POSIX, CreateFileMapping on Windows.
  Weight tensors point directly into mapped file pages.
  Near-instant loading, shared memory across processes.
  OS handles page eviction/reload.
  Pre-faulting: madvise(MADV_WILLNEED) for prefetch.

### 26. GQA/MQA/MHA Support
Status: ✅ Implemented

MHA: n_heads_q == n_heads_kv (standard)
MQA: n_heads_kv == 1 (Falcon, PaLM)
GQA: n_heads_kv = n_heads_q / n_groups (Llama, Qwen, Mistral)
  KV cache reduced by n_groups factor (e.g., 4x smaller)
  KV heads broadcast during attention

### 27. Prefix Caching (llama.cpp)
Status: 📋 Planned

Server mode: cache_prompt=true retains KV cache across requests
Token-by-token comparison for longest common prefix
Context shifting: KV entries shifted for sliding window

Limitations: no automatic prefix tree, single-sequence only

### 28. CPU Optimizations
Status: ✅ Partial (basic CPU backend exists)

x86 SIMD:
  AVX2 (256-bit): vectorized dot products, 8x FP32 or 32x INT8
  AVX-512 (512-bit): 2x throughput of AVX2
  AMX: tile-based 16x64 * 64x16 INT8 (Sapphire Rapids+)
  VNNI: _mm256_dpbusd_epi32 for INT8 dot products

ARM SIMD:
  NEON (128-bit): vdotq_s32 for INT8 dot product
  Apple AMX: via Accelerate framework
  i8mm (ARMv8.6+): INT8 matrix multiply

Tiled matmul for cache locality.

### 29. Metal Backend (Apple Silicon)
Status: 📋 Planned (for friend's MacBook M3)

First-class Metal support in llama.cpp:
  Quantized GEMV/GEMM in MSL
  Fused RMS norm, Flash Attention, KV cache ops
  Unified memory: zero-copy CPU↔GPU
  ubatch-size controls Metal compute encoder workload
  FP16 native on all Apple Silicon GPUs

### 30. Vulkan Backend
Status: 📋 Planned

Cross-platform GPU: NVIDIA, AMD, Intel, ARM Mali
SPIR-V shaders with specialization constants
Can be faster than ROCm on some AMD GPUs
Pipeline caching for shader compilation warmup
Cooperative matrix extensions for tensor-core-like ops

### 31. ROCm/HIP Backend
Status: 📋 Planned

Port of CUDA via HIP. Shares most kernel code.
  No DP4A equivalent → uses __builtin_amdgcn_sdot4 or FP32 fallback
  MFMA (AMD matrix cores) for flash attention
  Supports MI200/MI300, Radeon RX 7000+

### 32. Adaptive Quantization (Mixed Precision Per Layer)
Status: 📋 Planned

Importance matrix (imatrix): records per-weight importance
Auto-adaptive: sample every tensor, quantize to different formats,
  compare perplexity, select per-tensor format to meet target BPW
  Result: first/last layers at Q6_K/Q8_0, middle at Q4_K/Q3_K

### 33. Sliding Window Attention
Status: 📋 Planned

Each token attends only to previous W tokens.
KV cache stores only W entries per layer.
Mistral, Gemma 2, Phi-3 use this.
Flash Attention handles via index comparison (no extra memory).

---

## RESEARCH PAPER OPTIMIZATIONS

### 34. FlashAttention-3
Status: 📋 Planned (Hopper-specific, not for RTX 4060)

WGMMA (warpgroup MMA across 4 warps), warp specialization (producer-consumer),
FP8 with block-wise quantization. ~740 TFLOPS FP16, ~1.2 PFLOPS FP8 on H100.
Not applicable to RTX 4060 (Ada Lovelace, SM 8.9).

### 35. FlashInfer
Status: 📋 Planned

Ragged tensor format (no padding), paged KV cache with page tables,
block sparse attention for tree masks, composable JIT-compiled kernels.

### 36. EAGLE-3 Speculative Decoding
Status: 📋 Planned — RECOMMENDED over DFlash

Dedicated lightweight draft transformer (1-2 layers, not just heads).
Feature injection from multiple target model layers.
Tree verification with tree attention mask.
3-4x speedup. Stable and well-tested.

### 37. Lookahead Decoding
Status: 📋 Planned

N-gram pool with Jacobi iteration for parallel decoding.
No draft model needed. 1.5-2.5x speedup.

### 38. Medusa Decoding
Status: 📋 Planned

Multiple MLP prediction heads (Linear→SiLU→Linear) predicting future positions.
Tree attention verification. v2 adds self-distillation. 2.2-3.6x speedup.

### 39. MLA (Multi-head Latent Attention)
Status: 📋 Planned

DeepSeek-V2/V3 low-rank KV compression:
  c_KV = W_DKV * x (512 dim vs 32768 full MHA)
  Absorb W_UK into W_Q for efficient decode
  ~56x KV cache reduction vs MHA
  MHA2MLA retrofit for Llama/Qwen with 0.3-0.6% data fine-tuning

### 40. TurboQuant
Status: 📋 Planned

Two-stage KV cache compression:
  PolarQuant: polar decomposition + separate magnitude/direction quantization
  QJL: Johnson-Lindenstrauss projection + 2-3 bit quantization
  3-bit KV cache with <0.5% perplexity loss

### 41. DFlash — BLOCK DIFFUSION SPECULATIVE DECODING
Status: ⚠️ UNSTABLE — DO NOT USE IN PRODUCTION
Paper: arXiv:2602.06036, Chen et al., Feb 2026

Block diffusion model for parallel drafting (single forward pass).
Conditioned on target model features.
Claims 6x lossless acceleration, 2.5x faster than EAGLE-3.
Very recent (Feb 2026), experimental, known instability issues.

CAUTION: DFlash is experimental. Use EAGLE-3 or draft model instead.
Kept in codebase as --dflash flag with explicit "unstable" warning.

### 42. SGLang RadixAttention
Status: 📋 Planned

Radix tree (compressed trie) for prefix caching.
Token-level prefix matching, LRU eviction, reference counting.
Better hit rate than hash-based for diverse prefixes.

### 43. Disaggregated Prefill-Decode
Status: 📋 Planned

Separate compute-bound prefill from bandwidth-bound decode.
KV cache transfer between instances.

### 44. KV Cache Eviction Policies
Status: 📋 Planned

H2O: Cumulative attention scores, keep heavy hitters (highest attention)
  Maintains running attention scores, evicts lowest-scoring tokens
  2x KV cache reduction with minimal quality loss

SnapKV: One-shot selection via observation windows during prefill
  Identifies important tokens during prefill phase
  Evicts unimportant tokens before decode begins
  Compatible with Flash Attention

StreamingLLM: First K tokens + recent window
  Attention sink: first few tokens always receive high attention
  Keep first K (e.g., 4) + sliding window of recent tokens
  Enables infinite-length generation with fixed memory

Hybrid: Combine H2O + StreamingLLM for best results

### 45. FP4/MXFP4/NVFP4 Quantization
Status: 📋 Planned (NVFP4 for Blackwell only)

MXFP4: 32 × FP4 E2M1 + 1 × E8M0 scale per block = 4.25 bits/elem
NVFP4: NVIDIA Blackwell native support (RTX 5090+, B100, B200)
  Ada Lovelace (RTX 4060): software emulation only, not worth it
  Use Q4_K_M or AWQ 4-bit instead

### 46. SmoothQuant W8A8
Status: 📋 Planned

Per-channel scaling migration:
  s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
  Fuse scale into LayerNorm (zero overhead)
  INT8 × INT8 matmul (2x faster than FP16 on tensor cores)

RTX 4060 has INT8 tensor cores → this is viable!

---

## INFERNIX-SPECIFIC OPTIMIZATIONS (already implemented or unique)

### 47. Custom Kernel Dispatch System
Status: 🔧 In Progress

Format-aware kernel registry. Load only kernels needed for the model.
Mixed precision: detect per-tensor format, launch correct kernel.
Lazy PTX loading. Execution plan built at model load time.

### 48. Fused Gate+Up GEMV
Status: ✅ Implemented (was 53.6 tok/s, lost in rewrite, needs re-add)

Single kernel reads x once, computes both gate_proj and up_proj,
applies SiLU to gate, multiplies, writes once.
Proven +26% improvement.

### 49. Register-Only Q8 Quantization
Status: ✅ Implemented

Pre-quantize activations to Q8_1 in registers (not shared memory).
Saves shared memory round-trip.

### 50. MITM Debug Infrastructure
Status: ✅ Implemented

INFERNIX_DEBUG_MITM=1: checks every buffer after every kernel
INFERNIX_DEBUG_TOKENS=1: per-token and per-layer timing
Zero overhead when disabled.

---

## OPTIMIZATION PRIORITY MATRIX

### TIER 0 — MUST FIX FIRST (blocking)
| # | Optimization | Impact | Status |
|---|---|---|---|
| 0a | Fix 3 build errors | BUILD | 🔧 |
| 0b | Re-add fused gate+up | +26% | 🔧 |
| 0c | CUDA Graphs (basic) | +5-15% | 🔧 |

### TIER 1 — BIGGEST PERFORMANCE WINS
| # | Optimization | Impact | Status |
|---|---|---|---|
| 1a | DP4A inline dequant (all formats) | +4-8x | 🔧 |
| 1b | Concurrent Q/K/V streams | +10-15% | 📋 |
| 1c | Fused RMS Norm kernel | +5-10% | 📋 |
| 1d | Quantized LM head (Q4_K/Q8_0) | +20-40% | 📋 |
| 1e | PagedAttention v2 | +4x throughput | 📋 |

### TIER 2 — SERVING & THROUGHPUT
| # | Optimization | Impact | Status |
|---|---|---|---|
| 2a | Continuous Batching | +3-5x throughput | 📋 |
| 2b | Chunked Prefill | predictable latency | 📋 |
| 2c | Prefix Caching (hash-based) | skip recomputation | 📋 |
| 2d | KV Cache quantization (Q8/Q4) | 2-4x KV memory | 📋 |
| 2e | Flash Attention FP16 WMMA | 2-4x attention | 📋 |

### TIER 3 — ADVANCED
| # | Optimization | Impact | Status |
|---|---|---|---|
| 3a | EAGLE-3 Speculative Decoding | 3-4x speedup | 📋 |
| 3b | Lookahead Decoding | 1.5-2.5x | 📋 |
| 3c | MoE support (MUL_MAT_ID) | MoE models | 📋 |
| 3d | MLA (low-rank KV) | 56x KV reduction | 📋 |
| 3e | TurboQuant (KV compression) | 4.6x KV | 📋 |
| 3f | SmoothQuant W8A8 | 2x compute | 📋 |

### TIER 4 — MULTI-GPU & DISTRIBUTED
| # | Optimization | Impact | Status |
|---|---|---|---|
| 4a | Tensor Parallelism | N-GPU speedup | 📋 |
| 4b | Pipeline Parallelism | large models | 📋 |
| 4c | Expert Parallelism | MoE scaling | 📋 |
| 4d | Disaggregated P/D | serving | 📋 |
| 4e | Dual Batch Overlap | MoE throughput | 📋 |

### TIER 5 — CROSS-PLATFORM
| # | Optimization | Impact | Status |
|---|---|---|---|
| 5a | Metal backend (M3) | Apple Silicon | 📋 |
| 5b | Vulkan backend | cross-platform | 📋 |
| 5c | ROCm backend | AMD GPUs | 📋 |
| 5d | AVX-512/AMX CPU | Intel CPU | 📋 |
| 5e | NEON CPU | ARM/Raspberry Pi | 📋 |

### TIER 6 — EXOTIC/RESEARCH
| # | Optimization | Impact | Status |
|---|---|---|---|
| 6a | DFlash | ⚠️ UNSTABLE | ⚠️ |
| 6b | KV eviction (H2O/SnapKV) | long context | 📋 |
| 6c | Sliding Window Attention | Mistral/Gemma | 📋 |
| 6d | Adaptive quantization | quality | 📋 |
| 6e | Early Exit | easy queries | 📋 |

---

## THEORETICAL PERFORMANCE CEILING

RTX 4060 specs:
  Memory bandwidth: 272 GB/s
  FP32 compute: 15.1 TFLOPS
  INT8 compute: 121 TOPS (via dp4a)

Qwen 0.5B Q4_K_M:
  Model size: ~350 MB
  Theoretical max TG: 272 / 0.35 = 777 tok/s (memory-bound)
  Current: 55 tok/s → 7% of theoretical peak

With all optimizations:
  DP4A inline dequant: 8x less memory → 250-300 tok/s
  + CUDA Graphs: eliminate launch overhead → 350 tok/s
  + Concurrent streams: +15% → 400 tok/s
  + Quantized LM head: +30% → 520 tok/s
  + Fused kernels: +20% → 620 tok/s
  + DFlash/EAGLE speculative: 3-4x → 777+ tok/s (hits bandwidth ceiling)

Ultimate target: hit bandwidth ceiling at 777 tok/s for Qwen 0.5B.
