# Unified Inference Engine Architecture (UIEA)

## Design Philosophy

Combine the best innovations from three engines:

| Innovation | Source | What It Does |
|------------|--------|-------------|
| GGUF single-file format | llama.cpp | Memory-mapped, zero-copy, portable |
| 18 compute backends | llama.cpp | CPU, CUDA, Metal, Vulkan, HIP, SYCL, WebGPU, etc. |
| 42 quantization types | llama.cpp | Q1_0 through NVFP4, IQ, TQ, BitNet |
| Graph-based execution | llama.cpp | Compute graph with backend scheduling |
| Pluggable memory types | llama.cpp | Standard/iSWA/DSA/DSV4/recurrent/hybrid |
| PagedAttention | vLLM | Block-based KV cache, zero waste |
| V1 async architecture | vLLM | Multi-process with ZMQ IPC |
| Modular MoE framework | vLLM | Router -> Dispatch -> Experts -> Combine |
| FlashInfer integration | vLLM/SGLang | Production attention kernels |
| RadixAttention | SGLang | Radix tree prefix caching (automatic) |
| DP Attention | SGLang | Decouple attention TP from MLP TP |
| Grammar-guided generation | SGLang | XGrammar FSM-based constrained decoding |
| Two-Batch Overlap | SGLang | Overlap MoE compute with all-to-all |
| PD Disaggregation | SGLang | Prefill-decode separation |

## Architecture Layers (UAIA Extended)

```
┌──────────────────────────────────────────────────────────────┐
│ L7  Unified API Layer                                        │
│     OpenAI-compat + Anthropic-compat + Ollama-compat         │
│     Streaming SSE + gRPC + WebSocket                         │
├──────────────────────────────────────────────────────────────┤
│ L6  Orchestration (from vLLM/SGLang)                        │
│     Async engine core + ZMQ IPC                              │
│     Continuous batching + chunked prefill                    │
│     PD disaggregation + elastic EP                           │
├──────────────────────────────────────────────────────────────┤
│ L5  Cache & Scheduling (hybrid)                              │
│     RadixAttention prefix cache (SGLang)                     │
│     PagedAttention block allocator (vLLM)                    │
│     LRU/LFU/SLRU/Priority eviction (7 strategies)           │
│     FCFS/LPM/LOF/Random/Routing-Key scheduling               │
├──────────────────────────────────────────────────────────────┤
│ L4  Model Runtime (from llama.cpp)                           │
│     Graph-based execution with backend dispatch              │
│     ArchVariant system (138+ architectures)                  │
│     Pluggable memory: KV/iSWA/DSA/DSV4/recurrent/hybrid     │
├──────────────────────────────────────────────────────────────┤
│ L3  Compute Primitives (unified)                             │
│     Quantized GEMM/GEMV (42 types)                           │
│     Flash Attention (FlashInfer + custom)                    │
│     MLA absorption (DeepSeek)                                │
│     MoE: Modular kernel framework (vLLM) + fused (llama.cpp) │
│     RoPE/RMSNorm/SiLU fused ops                              │
├──────────────────────────────────────────────────────────────┤
│ L2  Memory Management (hybrid)                               │
│     Block allocator (vLLM PagedAttention)                    │
│     Radix tree (SGLang RadixAttention)                       │
│     KV cache quantization (FP8/INT4)                         │
│     Prefix dedup (hash-based + tree-based)                   │
├──────────────────────────────────────────────────────────────┤
│ L1  Hardware Backend (from llama.cpp)                        │
│     18 backends: CUDA, Metal, Vulkan, HIP, SYCL, CPU, etc.  │
│     Backend registry with auto-detection                     │
│     Memory-mapped I/O + async transfers                      │
└──────────────────────────────────────────────────────────────┘
```

## Key Data Structures

### 1. Unified KV Cache (combines all three approaches)

```rust
/// Three-level KV cache combining paged blocks, radix tree, and quantized storage
pub struct UnifiedKvCache {
    /// Block allocator from vLLM (paged attention)
    block_allocator: PagedBlockAllocator,
    
    /// Radix tree from SGLang (prefix caching)
    radix_tree: RadixTree,
    
    /// KV cache quantization from llama.cpp
    kv_quantizer: Option<KvQuantizer>,
    
    /// Memory types per layer (from llama.cpp)
    layer_memory: Vec<LayerMemoryType>,
}

/// Block allocation follows vLLM's PagedAttention
pub struct PagedBlockAllocator {
    block_size: usize,           // 16 tokens per block (vLLM default)
    free_blocks: VecDeque<BlockId>,
    block_table: HashMap<RequestId, Vec<BlockId>>,
    hash_cache: HashMap<u64, Vec<BlockId>>,  // prefix cache
}

/// Radix tree from SGLang for automatic prefix caching
pub struct RadixTree {
    root: TreeNode,
    evictable_leaves: BinaryHeap<EvictableLeaf>,
    eviction_strategy: EvictionStrategy,  // LRU/LFU/SLRU/Priority
    lock_refs: HashMap<NodeId, usize>,
}

/// Per-layer memory type selection (from llama.cpp)
pub enum LayerMemoryType {
    Standard,           // Full attention KV cache
    SlidingWindow(u32), // SWA with window size
    Dsa,                // DeepSeek Sparse Attention
    Dsv4,               // DeepSeek V4 compressed
    Recurrent,          // Mamba/RWKV state
    Hybrid(Box<dyn Any>), // Transformer + SSM mix
}
```

### 2. Unified Scheduler (combines vLLM + SGLang)

```rust
/// Scheduler combining vLLM's unified prefill/decode with SGLang's policies
pub struct UnifiedScheduler {
    /// Request queues (vLLM style)
    running: VecDeque<Request>,
    waiting: VecDeque<Request>,
    preempted: VecDeque<Request>,
    
    /// Scheduling policy (SGLang style)
    policy: SchedulingPolicy,
    
    /// KV cache manager
    kv_cache: UnifiedKvCache,
    
    /// Chunked prefill config
    chunk_size: usize,
    max_prefill_tokens: usize,
    
    /// Preemption strategy
    preemption: PreemptionStrategy,
}

pub enum SchedulingPolicy {
    Fcfs,           // First Come First Serve
    Lpm,            // Longest Prefix Match (SGLang)
    Lof,            // Longest Output First
    Random,
    RoutingKey,     // By routing key frequency
    Priority,       // Priority-based (vLLM)
}

pub enum PreemptionStrategy {
    Recompute,      // Free KV and recompute (vLLM default)
    Swap,           // Swap to CPU (vLLM)
    Priority,       // Preempt lowest priority (vLLM)
}
```

### 3. Unified Model Runtime (from llama.cpp)

```rust
/// Graph-based execution from llama.cpp with backend dispatch
pub struct UnifiedModelRuntime {
    /// Model metadata
    arch: ArchId,
    hparams: Hparams,
    vocab: Vocab,
    
    /// Compute graph
    graph: ComputeGraph,
    graph_reuse: bool,  // llama.cpp graph reuse optimization
    
    /// Layer definitions
    layers: Vec<Layer>,
    
    /// Memory system (pluggable per-layer)
    memory: Vec<Box<dyn MemoryBackend>>,
    
    /// Backend scheduler
    backend_sched: BackendScheduler,
    
    /// Attention type per layer
    attention_types: Vec<AttentionType>,
}

pub enum AttentionType {
    Mha,                    // Standard multi-head attention
    Gqa(usize),             // Grouped query attention
    Mla(MlaConfig),         // Multi-head latent attention (DeepSeek)
    SlidingWindow(u32),     // SWA
    Iswa(IswaConfig),       // Interleaved SWA (dual cache)
    Dsa(DsaConfig),         // DeepSeek sparse attention
    Dsv4(Dsv4Config),       // DeepSeek V4 compressed
    Linear(LinearAttnType), // RWKV/Mamba/DeltaNet
}
```

### 4. Unified MoE (combines vLLM + llama.cpp)

```rust
/// MoE system combining vLLM's modular framework with llama.cpp's fused ops
pub struct UnifiedMoE {
    /// Router (vLLM style)
    router: MoERouter,
    
    /// Expert dispatch
    dispatch: ExpertDispatcher,
    
    /// Expert computation
    experts: ExpertRunner,
    
    /// Combine/reduce
    combine: ExpertCombiner,
    
    /// Expert parallelism (vLLM)
    ep_config: Option<ExpertParallelConfig>,
    
    /// Shared experts (DeepSeek)
    shared_experts: Option<Vec<Expert>>,
}

pub enum MoERouter {
    Softmax,           // Mixtral, most models
    Sigmoid,           // DeepSeek V2/V3
    SqrtSoftplus,      // Specialized
    SoftmaxWeight,     // Re-normalized
}

pub enum ExpertDispatcher {
    Local,             // Single GPU
    DeepEp(DeepEpConfig),      // NVLink all-to-all
    Mooncake(MooncakeConfig),  // Remote dispatch
    Nixl(NixlConfig),          // RDMA dispatch
}
```

### 5. Unified Attention Backend (from SGLang)

```rust
/// Pluggable attention backend system from SGLang
pub struct UnifiedAttentionBackend {
    /// Backend registry
    registry: HashMap<String, Box<dyn AttentionImpl>>,
    
    /// Per-phase selection
    prefill_backend: String,
    decode_backend: String,
    
    /// MLA backend (DeepSeek)
    mla_backend: Option<String>,
    
    /// CUDA graph support
    cuda_graph: CudaGraphConfig,
}

pub trait AttentionImpl {
    fn forward_prefill(&self, q: Tensor, k: Tensor, v: Tensor, metadata: &AttentionMetadata) -> Tensor;
    fn forward_decode(&self, q: Tensor, k_cache: &KvCache, v_cache: &KvCache, metadata: &AttentionMetadata) -> Tensor;
    fn supports_cuda_graph(&self) -> bool;
    fn supports_mla(&self) -> bool;
}
```

## Implementation Plan

### Phase 1: Core Infrastructure (Week 1-2)
1. Unified KV Cache with paged blocks + radix tree
2. Backend registry from llama.cpp
3. Basic scheduler with FCFS + LPM policies

### Phase 2: Compute Layer (Week 3-4)
1. Quantized GEMM/GEMV kernels (Q4_K, Q5_K, Q6_K, Q8_0)
2. Flash attention integration
3. RoPE, RMSNorm, SiLU fused ops

### Phase 3: Model Runtime (Week 5-6)
1. Graph-based execution engine
2. ArchVariant system for 138+ architectures
3. MoE framework (router + dispatch + experts)

### Phase 4: Scheduling & Serving (Week 7-8)
1. Continuous batching
2. Chunked prefill
3. Speculative decoding (EAGLE, DFlash, N-gram)

### Phase 5: Advanced Features (Week 9-12)
1. PD disaggregation
2. Grammar-guided generation
3. Multi-GPU TP/PP/EP
4. LoRA hot-swap
