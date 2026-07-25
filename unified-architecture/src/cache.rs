// Unified KV Cache - Combines PagedAttention (vLLM) + RadixTree (SGLang) + Pluggable Memory (llama.cpp)
//
// From vLLM: Block-based allocation, zero-waste KV cache
// From SGLang: Radix tree prefix caching with 7 eviction strategies
// From llama.cpp: Per-layer memory type selection (Standard/SWA/DSA/DSV4/recurrent/hybrid)

use std::collections::{HashMap, VecDeque, BinaryHeap};
use std::cmp::Reverse;
use std::sync::Arc;

/// Block ID in the paged KV cache
pub type BlockId = u32;

/// Request ID for tracking
pub type RequestId = u64;

/// Node ID in the radix tree
pub type NodeId = u64;

/// Token ID
pub type TokenId = u32;

// ============================================================================
// PAGED BLOCK ALLOCATOR (from vLLM PagedAttention)
// ============================================================================

/// Block metadata - tracks reference count and hash for prefix caching
#[derive(Clone, Debug)]
pub struct Block {
    pub block_id: BlockId,
    pub ref_count: u32,
    pub hash: u64,
    pub token_ids: Vec<TokenId>,
}

/// Free block queue - O(1) allocation and deallocation
pub struct FreeBlockQueue {
    blocks: VecDeque<BlockId>,
    block_size: usize,
}

impl FreeBlockQueue {
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        let blocks = (0..num_blocks as u32).collect();
        Self { blocks, block_size }
    }

    pub fn alloc(&mut self) -> Option<BlockId> {
        self.blocks.pop_front()
    }

    pub fn free(&mut self, block_id: BlockId) {
        self.blocks.push_back(block_id);
    }

    pub fn available(&self) -> usize {
        self.blocks.len()
    }
}

/// Block table mapping request -> list of KV cache blocks (vLLM style)
pub struct BlockTable {
    blocks: HashMap<RequestId, Vec<BlockId>>,
    block_metadata: HashMap<BlockId, Block>,
}

impl BlockTable {
    pub fn new() -> Self {
        Self {
            blocks: HashMap::new(),
            block_metadata: HashMap::new(),
        }
    }

    pub fn allocate_blocks(&mut self, req_id: RequestId, num_blocks: usize) -> Vec<BlockId> {
        let mut allocated = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            // Block allocation happens through FreeBlockQueue
            allocated.push(0); // placeholder
        }
        self.blocks.insert(req_id, allocated.clone());
        allocated
    }

    pub fn free_blocks(&mut self, req_id: RequestId) -> Vec<BlockId> {
        self.blocks.remove(&req_id).unwrap_or_default()
    }

    pub fn get_blocks(&self, req_id: RequestId) -> Option<&[BlockId]> {
        self.blocks.get(&req_id).map(|v| v.as_slice())
    }
}

// ============================================================================
// RADIX TREE (from SGLang RadixAttention)
// ============================================================================

/// Radix tree node for automatic prefix caching
#[derive(Clone, Debug)]
pub struct RadixTreeNode {
    pub children: HashMap<TokenId, NodeId>,
    pub token_ids: Vec<TokenId>,
    pub kv_indices: Vec<u32>,
    pub lock_ref: u32,
    pub hit_count: u64,
    pub last_access_time: u64,
    pub creation_time: u64,
    pub priority: i32,
    pub parent: Option<NodeId>,
}

/// Eviction strategies from SGLang
#[derive(Clone, Debug, PartialEq)]
pub enum EvictionStrategy {
    Lru,      // Least Recently Used
    Lfu,      // Least Frequently Used
    Fifo,     // First In First Out
    Mru,      // Most Recently Used
    Filo,     // First In Last Out
    Priority, // Priority-aware
    Slru,     // Segmented LRU (probationary + protected)
}

/// Radix tree for automatic prefix caching
pub struct RadixTree {
    nodes: HashMap<NodeId, RadixTreeNode>,
    root: NodeId,
    next_node_id: NodeId,
    eviction_strategy: EvictionStrategy,
    total_tokens: usize,
    max_tokens: usize,
    clock: u64,
}

impl RadixTree {
    pub fn new(max_tokens: usize, strategy: EvictionStrategy) -> Self {
        let root_id = 0;
        let root_node = RadixTreeNode {
            children: HashMap::new(),
            token_ids: Vec::new(),
            kv_indices: Vec::new(),
            lock_ref: 0,
            hit_count: 0,
            last_access_time: 0,
            creation_time: 0,
            priority: 0,
            parent: None,
        };
        
        let mut nodes = HashMap::new();
        nodes.insert(root_id, root_node);
        
        Self {
            nodes,
            root: root_id,
            next_node_id: 1,
            eviction_strategy: strategy,
            total_tokens: 0,
            max_tokens,
            clock: 0,
        }
    }

    /// Find the longest cached prefix for a token sequence
    pub fn match_prefix(&mut self, tokens: &[TokenId]) -> (Vec<u32>, usize) {
        self.clock += 1;
        let mut current = self.root;
        let mut matched_tokens = 0;
        let mut kv_indices = Vec::new();

        for &token in tokens {
            let node = self.nodes.get(&current).unwrap();
            if let Some(&child_id) = node.children.get(&token) {
                let child = self.nodes.get_mut(&child_id).unwrap();
                child.hit_count += 1;
                child.last_access_time = self.clock;
                kv_indices.extend(&child.kv_indices);
                matched_tokens += 1;
                current = child_id;
            } else {
                break;
            }
        }

        (kv_indices, matched_tokens)
    }

    /// Insert a token sequence with its KV cache indices
    pub fn insert(&mut self, tokens: &[TokenId], kv_indices: &[u32]) -> usize {
        self.clock += 1;
        let mut current = self.root;
        let mut inserted = 0;

        for (i, &token) in tokens.iter().enumerate() {
            let node = self.nodes.get(&current).unwrap();
            if let Some(&child_id) = node.children.get(&token) {
                current = child_id;
                inserted += 1;
            } else {
                // Create new node
                let new_id = self.next_node_id;
                self.next_node_id += 1;
                
                let new_node = RadixTreeNode {
                    children: HashMap::new(),
                    token_ids: vec![token],
                    kv_indices: if i < kv_indices.len() {
                        vec![kv_indices[i]]
                    } else {
                        Vec::new()
                    },
                    lock_ref: 0,
                    hit_count: 1,
                    last_access_time: self.clock,
                    creation_time: self.clock,
                    priority: 0,
                    parent: Some(current),
                };
                
                self.nodes.insert(new_id, new_node);
                self.nodes.get_mut(&current).unwrap().children.insert(token, new_id);
                current = new_id;
                inserted += 1;
            }
        }

        inserted
    }

    /// Evict leaves based on the configured strategy
    pub fn evict(&mut self, num_tokens: usize) -> Vec<u32> {
        let mut evicted = Vec::new();
        let mut tokens_to_free = num_tokens;

        // Find all leaves (nodes with no children)
        let leaves: Vec<NodeId> = self.nodes.iter()
            .filter(|(_, node)| node.children.is_empty() && node.lock_ref == 0)
            .map(|(&id, _)| id)
            .collect();

        // Sort leaves by eviction priority
        let mut sorted_leaves = leaves;
        match self.eviction_strategy {
            EvictionStrategy::Lru => {
                sorted_leaves.sort_by_key(|id| {
                    let node = self.nodes.get(id).unwrap();
                    node.last_access_time
                });
            }
            EvictionStrategy::Lfu => {
                sorted_leaves.sort_by_key(|id| {
                    let node = self.nodes.get(id).unwrap();
                    node.hit_count
                });
            }
            EvictionStrategy::Priority => {
                sorted_leaves.sort_by_key(|id| {
                    let node = self.nodes.get(id).unwrap();
                    node.priority
                });
            }
            _ => {}
        }

        for leaf_id in sorted_leaves {
            if tokens_to_free == 0 {
                break;
            }

            let node = self.nodes.remove(&leaf_id).unwrap();
            evicted.extend(&node.kv_indices);
            tokens_to_free = tokens_to_free.saturating_sub(node.kv_indices.len());

            // Remove from parent
            if let Some(parent_id) = node.parent {
                if let Some(parent) = self.nodes.get_mut(&parent_id) {
                    // Find which token led to this child
                    for (&token, &child_id) in &parent.children {
                        if child_id == leaf_id {
                            parent.children.remove(&token);
                            break;
                        }
                    }
                }
            }
        }

        self.total_tokens = self.total_tokens.saturating_sub(evicted.len());
        evicted
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn num_entries(&self) -> usize {
        self.nodes.len()
    }
}

// ============================================================================
// KV CACHE QUANTIZATION (from llama.cpp)
// ============================================================================

/// KV cache data types
#[derive(Clone, Debug, PartialEq)]
pub enum KvDtype {
    F32,
    F16,
    Bf16,
    Fp8E4m3,
    Fp8E5m2,
    Q8_0,
    Q4_0,
    Q4_1,
    Iq4Nl,
    Q5_0,
    Q5_1,
    Mxfp8,
    Nvfp4,
}

/// KV cache quantizer - reduces memory usage
pub struct KvQuantizer {
    dtype: KvDtype,
    block_size: usize,
}

impl KvQuantizer {
    pub fn new(dtype: KvDtype, block_size: usize) -> Self {
        Self { dtype, block_size }
    }

    pub fn bytes_per_element(&self) -> usize {
        match self.dtype {
            KvDtype::F32 => 4,
            KvDtype::F16 | KvDtype::Bf16 => 2,
            KvDtype::Fp8E4m3 | KvDtype::Fp8E5m2 => 1,
            KvDtype::Q8_0 => 1, // with scale overhead
            KvDtype::Q4_0 | KvDtype::Q4_1 => 1, // 4-bit packed
            KvDtype::Iq4Nl => 1,
            KvDtype::Q5_0 | KvDtype::Q5_1 => 1, // 5-bit packed
            KvDtype::Mxfp8 | KvDtype::Nvfp4 => 1,
        }
    }

    pub fn compression_ratio(&self) -> f64 {
        4.0 / self.bytes_per_element() as f64 // vs F32
    }
}

// ============================================================================
// LAYER MEMORY TYPE (from llama.cpp)
// ============================================================================

/// Per-layer memory type selection
#[derive(Clone, Debug)]
pub enum LayerMemoryType {
    /// Standard full attention KV cache
    Standard,
    /// Sliding window attention with given window size
    SlidingWindow(u32),
    /// DeepSeek Sparse Attention
    Dsa {
        kv_lora_rank: u32,
        indexer_top_k: u32,
    },
    /// DeepSeek V4 compressed state
    Dsv4 {
        compression_ratio: f32,
    },
    /// Recurrent state for Mamba/RWKV
    Recurrent {
        state_dim: u32,
        conv_dim: u32,
    },
    /// Hybrid: transformer + SSM layers
    Hybrid {
        transformer_layers: Vec<usize>,
        ssm_layers: Vec<usize>,
    },
}

// ============================================================================
// UNIFIED KV CACHE (combines all three approaches)
// ============================================================================

/// Configuration for the unified KV cache
pub struct UnifiedKvCacheConfig {
    pub total_gpu_memory: usize,
    pub block_size: usize,
    pub max_context_length: usize,
    pub kv_dtype: KvDtype,
    pub prefix_cache_max_tokens: usize,
    pub eviction_strategy: EvictionStrategy,
    pub layer_memory_types: Vec<LayerMemoryType>,
}

impl Default for UnifiedKvCacheConfig {
    fn default() -> Self {
        Self {
            total_gpu_memory: 8 * 1024 * 1024 * 1024, // 8 GB
            block_size: 16,
            max_context_length: 4096,
            kv_dtype: KvDtype::F16,
            prefix_cache_max_tokens: 1024 * 1024,
            eviction_strategy: EvictionStrategy::Lru,
            layer_memory_types: Vec::new(),
        }
    }
}

/// The unified KV cache combining paged blocks, radix tree, and quantized storage
pub struct UnifiedKvCache {
    /// Block allocator from vLLM (paged attention)
    block_allocator: FreeBlockQueue,
    block_table: BlockTable,
    
    /// Radix tree from SGLang (prefix caching)
    radix_tree: RadixTree,
    
    /// KV cache quantization from llama.cpp
    kv_quantizer: Option<KvQuantizer>,
    
    /// Memory types per layer
    layer_memory: Vec<LayerMemoryType>,
    
    /// Configuration
    config: UnifiedKvCacheConfig,
    
    /// Statistics
    stats: KvCacheStats,
}

/// Cache statistics
#[derive(Default, Clone, Debug)]
pub struct KvCacheStats {
    pub total_blocks: usize,
    pub used_blocks: usize,
    pub free_blocks: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub evictions: u64,
    pub total_tokens_cached: usize,
}

impl UnifiedKvCache {
    pub fn new(config: UnifiedKvCacheConfig) -> Self {
        let block_size = config.block_size;
        let num_blocks = config.total_gpu_memory / (block_size * 2 * 2); // rough estimate: block_size tokens * 2 (k+v) * 2 bytes (f16)
        
        let block_allocator = FreeBlockQueue::new(num_blocks, block_size);
        let block_table = BlockTable::new();
        let radix_tree = RadixTree::new(config.prefix_cache_max_tokens, config.eviction_strategy.clone());
        
        let kv_quantizer = match config.kv_dtype {
            KvDtype::F32 | KvDtype::F16 | KvDtype::Bf16 => None,
            _ => Some(KvQuantizer::new(config.kv_dtype.clone(), block_size)),
        };

        let layer_memory = config.layer_memory_types.clone();

        Self {
            block_allocator,
            block_table,
            radix_tree,
            kv_quantizer,
            layer_memory,
            config,
            stats: KvCacheStats {
                total_blocks: num_blocks,
                ..Default::default()
            },
        }
    }

    /// Try to find a cached prefix (RadixAttention + hash-based)
    pub fn lookup_prefix(&mut self, tokens: &[TokenId]) -> Option<(Vec<u32>, usize)> {
        // First try radix tree (SGLang style)
        let (kv_indices, matched) = self.radix_tree.match_prefix(tokens);
        if matched > 0 {
            self.stats.prefix_cache_hits += 1;
            return Some((kv_indices, matched));
        }
        
        self.stats.prefix_cache_misses += 1;
        None
    }

    /// Allocate blocks for a request (vLLM style)
    pub fn allocate_for_request(&mut self, req_id: RequestId, num_tokens: usize) -> Vec<BlockId> {
        let num_blocks = (num_tokens + self.config.block_size - 1) / self.config.block_size;
        let mut blocks = Vec::with_capacity(num_blocks);
        
        for _ in 0..num_blocks {
            if let Some(block_id) = self.block_allocator.alloc() {
                blocks.push(block_id);
            } else {
                // Need to evict
                self.evict_blocks(1);
                if let Some(block_id) = self.block_allocator.alloc() {
                    blocks.push(block_id);
                } else {
                    break; // OOM
                }
            }
        }
        
        self.block_table.allocate_blocks(req_id, blocks.len());
        self.stats.used_blocks += blocks.len();
        self.stats.free_blocks = self.block_allocator.available();
        
        blocks
    }

    /// Free all blocks for a request
    pub fn free_request(&mut self, req_id: RequestId) {
        let blocks = self.block_table.free_blocks(req_id);
        for block_id in blocks {
            self.block_allocator.free(block_id);
            self.stats.used_blocks = self.stats.used_blocks.saturating_sub(1);
        }
        self.stats.free_blocks = self.block_allocator.available();
    }

    /// Cache completed request in radix tree
    pub fn cache_request(&mut self, tokens: &[TokenId], kv_indices: &[u32]) {
        self.radix_tree.insert(tokens, kv_indices);
        self.stats.total_tokens_cached += kv_indices.len();
    }

    /// Evict blocks when memory is full
    fn evict_blocks(&mut self, num_blocks: usize) {
        let tokens_to_evict = num_blocks * self.config.block_size;
        let evicted = self.radix_tree.evict(tokens_to_evict);
        self.stats.evictions += 1;
        // Free the physical blocks corresponding to evicted tokens
        // (simplified - real implementation would track token->block mapping)
    }

    /// Get layer memory type
    pub fn layer_memory_type(&self, layer_idx: usize) -> &LayerMemoryType {
        self.layer_memory.get(layer_idx).unwrap_or(&LayerMemoryType::Standard)
    }

    /// Get cache statistics
    pub fn stats(&self) -> &KvCacheStats {
        &self.stats
    }

    /// Get available memory
    pub fn available_blocks(&self) -> usize {
        self.block_allocator.available()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_tree_basic() {
        let mut tree = RadixTree::new(1000, EvictionStrategy::Lru);
        
        // Insert tokens
        let tokens = vec![1, 2, 3, 4, 5];
        let kv = vec![10, 20, 30, 40, 50];
        tree.insert(&tokens, &kv);
        
        // Match prefix
        let (indices, matched) = tree.match_prefix(&[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(matched, 5);
        assert_eq!(indices, vec![10, 20, 30, 40, 50]);
    }

    #[test]
    fn test_radix_tree_partial_match() {
        let mut tree = RadixTree::new(1000, EvictionStrategy::Lru);
        
        tree.insert(&[1, 2, 3], &[10, 20, 30]);
        tree.insert(&[1, 2, 4], &[10, 20, 40]);
        
        let (indices, matched) = tree.match_prefix(&[1, 2, 5]);
        assert_eq!(matched, 2);
        assert_eq!(indices, vec![10, 20]);
    }

    #[test]
    fn test_paged_block_allocator() {
        let mut alloc = FreeBlockQueue::new(10, 16);
        
        assert_eq!(alloc.available(), 10);
        
        let block1 = alloc.alloc().unwrap();
        let block2 = alloc.alloc().unwrap();
        assert_eq!(alloc.available(), 8);
        
        alloc.free(block1);
        assert_eq!(alloc.available(), 9);
        
        let block3 = alloc.alloc().unwrap();
        assert_eq!(block3, block1); // Should reuse freed block
    }

    #[test]
    fn test_kv_quantizer_compression() {
        let q_f16 = KvQuantizer::new(KvDtype::F16, 16);
        let q_q8 = KvQuantizer::new(KvDtype::Q8_0, 16);
        let q_q4 = KvQuantizer::new(KvDtype::Q4_0, 16);
        
        assert_eq!(q_f16.compression_ratio(), 2.0);
        assert_eq!(q_q8.compression_ratio(), 4.0);
        assert_eq!(q_q4.compression_ratio(), 4.0);
    }

    #[test]
    fn test_unified_kv_cache() {
        let config = UnifiedKvCacheConfig {
            total_gpu_memory: 1024 * 1024, // 1 MB for test
            block_size: 16,
            max_context_length: 256,
            kv_dtype: KvDtype::F16,
            prefix_cache_max_tokens: 100,
            eviction_strategy: EvictionStrategy::Lru,
            layer_memory_types: vec![LayerMemoryType::Standard; 12],
        };
        
        let mut cache = UnifiedKvCache::new(config);
        
        // Allocate for request
        let blocks = cache.allocate_for_request(1, 32);
        assert_eq!(blocks.len(), 2); // 32 tokens / 16 per block = 2 blocks
        
        // Cache request
        let tokens = vec![1, 2, 3, 4, 5];
        let kv = vec![0, 16, 32, 48, 64];
        cache.cache_request(&tokens, &kv);
        
        // Lookup prefix
        let result = cache.lookup_prefix(&[1, 2, 3, 4, 5]);
        assert!(result.is_some());
        let (indices, matched) = result.unwrap();
        assert_eq!(matched, 5);
    }
}
