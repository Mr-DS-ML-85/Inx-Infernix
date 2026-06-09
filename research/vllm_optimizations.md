# vLLM Optimizations for Infernix-rs

## Executive Summary

This document details the vLLM optimizations researched and implemented for infernix-rs, combining vLLM's throughput innovations with llama.cpp's efficiency focus.

## 1. PagedAttention — KV Cache Memory Management

### What vLLM Does
- KV cache divided into fixed-size **blocks** (pages), analogous to OS virtual memory
- Each block stores `block_size` tokens worth of K/V data per head
- **Block tables** map logical token positions → physical block numbers
- Non-contiguous storage eliminates memory fragmentation (60-80% waste → <4%)
- **Copy-on-Write** enables memory sharing across sequences (parallel sampling, beam search)

### What Infernix Already Has
`block_allocator.rs` implements the core PagedAttention concept:
- Physical blocks with reference counting
- Free-list allocation with LRU eviction
- Copy-on-Write via `fork()` method
- Prefix sharing via radix trie in `kv_cache.rs`

### What's Missing
1. **GPU-side block tables** — Current implementation uses CPU Vec<f32>, needs CUDA memory
2. **PagedAttention kernel** — Need CUDA kernel that reads via block table indirection
3. **Block size optimization** — vLLM uses BLOCK_SIZE=16 as template parameter

### Implementation Plan

#### File: `crates/infernix-tensor/src/cuda/kernels/paged_attention.cu` (NEW)
```cuda
// PagedAttention kernel — processes one query token against all KV blocks
// Template params: BLOCK_SIZE, HEAD_SIZE, NUM_THREADS, THREAD_GROUP_SIZE
__global__ void paged_attention_kernel(
    float* __restrict__ out,           // [num_seqs, num_heads, head_size]
    const float* __restrict__ q,       // [num_seqs, num_heads, head_size]
    const float* __restrict__ k_cache, // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    const float* __restrict__ v_cache, // [num_blocks, num_kv_heads, head_size, block_size]
    const int* __restrict__ block_tables, // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ context_lens, // [num_seqs]
    int num_seqs, int num_heads, int num_kv_heads, int head_size,
    int block_size, int max_num_blocks_per_seq
) {
    // Each warp processes one query token against one KV block
    // Warp i handles block i, then block i+num_warps, etc.
    // Uses shared memory for query, registers for keys/values
}
```

#### File: `crates/infernix-engine/src/block_allocator.rs` (MODIFY)
- Add GPU memory allocation for block tables
- Add `get_block_table()` method that returns device pointer
- Add `get_kv_cache_ptrs()` method for CUDA kernel access

#### File: `crates/infernix-engine/src/llama_cuda.rs` (MODIFY)
- Use PagedAttention kernel for attention computation
- Pass block tables to CUDA kernel instead of contiguous KV cache

### Expected Impact
- **Memory efficiency**: 60-80% waste → <4% waste
- **Batch size**: 2-4x more concurrent sequences
- **Throughput**: 2-4x improvement (matching vLLM's paper results)

---

## 2. Continuous Batching — Iteration-Level Scheduling

### What vLLM Does
- **Iteration-level scheduling**: After every decode step, scheduler can:
  1. Free finished sequences
  2. Preempt sequences if VRAM tight (swap to CPU)
  3. Promote waiting sequences
  4. Build next batch
- Sequences can join/leave batch at any decode step (not just request boundaries)
- **Preemption**: Swap out least-recently-used sequence when VRAM exhausted

### What Infernix Already Has
`scheduler.rs` implements iteration-level scheduling:
- `step()` method runs after every decode step
- Three queues: running, waiting, swapped
- Preemption via LRU eviction to swapped queue
- Block allocation/deallocation per step

### What's Missing
1. **Preemption to CPU memory** — Current implementation only removes sequences, doesn't save state
2. **Swap back from CPU** — Need to restore KV cache when sequence re-joins batch
3. **Priority-based scheduling** — FCFS, shortest-job-first, etc.

### Implementation Plan

#### File: `crates/infernix-engine/src/scheduler.rs` (MODIFY)
```rust
/// Swap sequence state to CPU memory.
fn swap_out(&mut self, seq: &mut SequenceGroup, allocator: &BlockAllocator) {
    // 1. Copy KV cache blocks from GPU to CPU buffer
    // 2. Store block table in sequence
    // 3. Free GPU blocks
    seq.state = SequenceState::Swapped;
    seq.cpu_kv_backup = Some(backup_kv_blocks(allocator, &seq.block_table));
}

/// Swap sequence state back to GPU memory.
fn swap_in(&mut self, seq: &mut SequenceGroup, allocator: &mut BlockAllocator) -> Result<(), String> {
    // 1. Allocate new GPU blocks
    // 2. Copy KV cache from CPU buffer back to GPU
    // 3. Update block table
    let blocks = allocator.allocate(seq.blocks_needed(allocator.block_size), now)?;
    restore_kv_blocks(allocator, &blocks, seq.cpu_kv_backup.take().unwrap());
    seq.block_table = blocks;
    seq.state = SequenceState::Running;
    Ok(())
}
```

### Expected Impact
- **Latency**: Better tail latency for long-running requests
- **Throughput**: 10-20% improvement under mixed workloads
- **Reliability**: Graceful handling of VRAM pressure

---

## 3. Tensor Parallelism — Multi-GPU Support

### What vLLM Does
- Splits model weights across multiple GPUs
- Each GPU processes a portion of the model (layers or attention heads)
- Communication via NCCL for all-reduce operations
- Supports both intra-layer (head splitting) and inter-layer (pipeline) parallelism

### What Infernix Already Has
`distributed.rs` has basic multi-node support:
- Peer discovery and connection management
- Expert sharding for MoE models
- RDMA/InfiniBand support

### What's Missing
1. **Tensor parallelism for dense models** — Currently only MoE is distributed
2. **NCCL integration** — Need efficient GPU-to-GPU communication
3. **Pipeline parallelism** — Split model layers across GPUs

### Implementation Plan

#### File: `crates/infernix-engine/src/tensor_parallel.rs` (NEW)
```rust
/// Tensor parallel configuration.
pub struct TensorParallelConfig {
    pub world_size: usize,      // Number of GPUs
    pub rank: usize,            // This GPU's rank
    pub pipeline_stages: usize, // Number of pipeline stages
}

/// Split attention heads across GPUs.
pub fn split_attention_heads(
    q: &CudaSlice<f32>,  // [batch, num_heads, head_dim]
    num_heads: usize,
    world_size: usize,
    rank: usize,
) -> CudaSlice<f32> {
    // Each GPU processes num_heads/world_size heads
    let heads_per_gpu = num_heads / world_size;
    let start = rank * heads_per_gpu;
    // Return slice for this GPU's heads
}

/// All-reduce across GPUs (NCCL).
pub fn all_reduce(
    data: &mut CudaSlice<f32>,
    world_size: usize,
    rank: usize,
) {
    // Sum partial results from all GPUs
}
```

### Expected Impact
- **Model size**: Can run models 2x/4x larger by splitting across 2/4 GPUs
- **Throughput**: Near-linear scaling for large batch sizes
- **Latency**: Reduced per-GPU memory pressure

---

## 4. llama.cpp Optimizations Already Implemented

### Custom Quantized GEMV (No cuBLAS)
- Warp-cooperative dp4a integer dot product
- Q8 quantization in registers (no shared memory)
- 5-10x faster than cuBLAS for quantized inference

### GGUF Format Support
- Direct loading of quantized models
- No dequantization to f32 before computation

### Flash Attention
- Tiled attention with online softmax
- Decode-optimized path for Q_len=1

### MoE Stackable
- Sparse expert routing
- Only cache KV for active experts

---

## 5. Combined Optimization Stack

### For Single-User (llama.cpp-style)
```
Custom GEMV (no cuBLAS) + Flash Attention + GGUF Q4_K
Expected: 200-400+ tok/s on RTX 4060
```

### For Multi-User (vLLM-style)
```
PagedAttention + Continuous Batching + Custom GEMV
Expected: 2-4x throughput improvement over naive batching
```

### For Large Models (Combined)
```
OLLM SSD Offload + PagedAttention + Tensor Parallelism
Expected: Run 70B+ models on consumer hardware
```

---

## 6. Implementation Priority

| Priority | Optimization | Impact | Effort |
|----------|-------------|--------|--------|
| 1 | PagedAttention CUDA kernel | 2-4x throughput | High |
| 2 | GPU block tables | Memory efficiency | Medium |
| 3 | Preemption with CPU backup | Reliability | Medium |
| 4 | Tensor parallelism | Model size scaling | High |
| 5 | Priority scheduling | Tail latency | Low |

---

## 7. Key Insights from Research

### vLLM Paper (arXiv:2309.06180)
- PagedAttention reduces memory waste from 60-80% to <4%
- Copy-on-Write enables 2.2x throughput for parallel sampling
- 14-24x faster than HuggingFace Transformers
- 2.2-2.5x faster than Text Generation Inference

### llama.cpp Key Lessons
- Instruction count matters most for memory-bound GEMV
- Shared memory tiling is counterproductive for GEMV (no data reuse)
- Custom kernels beat cuBLAS for quantized formats
- Scheduler health > raw bandwidth utilization

### Combined Approach
- Use vLLM's memory management (PagedAttention) for multi-user efficiency
- Use llama.cpp's compute kernels (custom GEMV) for single-user speed
- Use OLLM for models that exceed VRAM
- Use flags system to enable/disable optimizations at runtime

---

## 8. References

1. vLLM Paper: https://arxiv.org/abs/2309.06180
2. vLLM Blog: https://vllm.ai/blog/2023-06-20-vllm
3. vLLM PagedAttention Design: https://docs.vllm.ai/en/latest/design/paged_attention.html
4. llama.cpp GEMV Optimization: https://vijayprabhas9.github.io/gemv_optimization/
5. GEMV Q4_K Optimization: https://github.com/vijay-kodamalla/gemv-q4_k-optimization
