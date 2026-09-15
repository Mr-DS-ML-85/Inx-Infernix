//! PagedAttention block allocator — fixed-size physical blocks with free-list, CoW, LRU eviction.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct PhysicalBlock {
    pub block_id: usize,
    pub ref_count: usize,
    pub last_used: f64,
}

pub struct BlockAllocator {
    pub num_blocks: usize,
    pub block_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    blocks: HashMap<usize, PhysicalBlock>,
    free_list: VecDeque<usize>,
    // KV cache pool: [num_layers][2 (K,V)][num_blocks * block_size * num_heads * head_dim]
    // Stored as flat f32 vectors per layer per (K/V)
    kv_k: Vec<Vec<f32>>,  // kv_k[layer][block_id * block_size * num_heads * head_dim .. ]
    kv_v: Vec<Vec<f32>>,

    // Hash-based prefix caching: block_hash -> block_id
    prefix_cache: HashMap<u64, usize>,
    // Reverse mapping: block_id -> block_hash (for O(1) cleanup on free)
    reverse_cache: HashMap<usize, u64>,
}

/// Block table for a single sequence — maps logical block indices to physical block IDs.
#[derive(Debug, Clone)]
pub struct BlockTable {
    pub blocks: Vec<usize>,
    pub num_tokens: usize,
    pub current_block_slots: usize,
    pub block_size: usize,
}

impl BlockTable {
    pub fn new(block_size: usize) -> Self {
        Self {
            blocks: Vec::new(),
            num_tokens: 0,
            current_block_slots: 0,
            block_size,
        }
    }

    /// Get the physical block ID and slot index for a given token position.
    pub fn get_location(&self, pos: usize) -> Option<(usize, usize)> {
        let logical_block = pos / self.block_size;
        let slot = pos % self.block_size;
        if logical_block < self.blocks.len() {
            Some((self.blocks[logical_block], slot))
        } else {
            None
        }
    }

    /// Number of blocks in use.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of blocks needed for a given total token count.
    pub fn blocks_needed_for(total_tokens: usize, block_size: usize) -> usize {
        (total_tokens + block_size - 1) / block_size
    }
}

impl BlockAllocator {
    /// Bookkeeping-only allocator: free list, ref counts, LRU and prefix cache,
    /// with NO host-side KV storage.
    ///
    /// This is the constructor the CUDA engine wants. The KV pool it manages
    /// lives in device memory, so the `kv_k`/`kv_v` host vectors would be pure
    /// waste — and they were: no caller in this workspace has ever touched
    /// `store_kv`, `read_k`, `read_v` or the `*_cache*` accessors, yet `new`
    /// eagerly zeroed
    ///     2 * num_layers * num_blocks * block_size * num_heads * head_dim * 4
    /// bytes at construction. For a 32-layer model with 8 blocks of 256 at
    /// kv_dim 1024 that is 537 MB of host RAM allocated and never read.
    ///
    /// `new` now delegates here. Call `new_host_backed` if you genuinely want
    /// the CPU-side pools.
    pub fn new(
        num_blocks: usize,
        block_size: usize,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self::build(num_blocks, block_size, num_layers, num_heads, head_dim, false)
    }

    /// `new` plus CPU-resident K/V pools, for callers that use `store_kv` /
    /// `read_k` / `read_v`. Nothing in this workspace does; kept so the storage
    /// methods remain usable rather than silently indexing an empty vector.
    pub fn new_host_backed(
        num_blocks: usize,
        block_size: usize,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self::build(num_blocks, block_size, num_layers, num_heads, head_dim, true)
    }

    fn build(
        num_blocks: usize,
        block_size: usize,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        host_backed: bool,
    ) -> Self {
        let elems_per_block = block_size * num_heads * head_dim;
        let mut blocks = HashMap::new();
        let mut free_list = VecDeque::new();

        for i in 0..num_blocks {
            blocks.insert(i, PhysicalBlock {
                block_id: i,
                ref_count: 0,
                last_used: 0.0,
            });
            free_list.push_back(i);
        }

        let (kv_k, kv_v) = if host_backed {
            (
                (0..num_layers).map(|_| vec![0.0; num_blocks * elems_per_block]).collect(),
                (0..num_layers).map(|_| vec![0.0; num_blocks * elems_per_block]).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            num_blocks,
            block_size,
            num_layers,
            num_heads,
            head_dim,
            blocks,
            free_list,
            kv_k,
            kv_v,
            prefix_cache: HashMap::new(),
            reverse_cache: HashMap::new(),
        }
    }

    /// Whether CPU-side K/V pools were allocated. The `store_kv` / `read_*` /
    /// `*_cache*` accessors are only valid when this is true.
    #[inline]
    pub fn is_host_backed(&self) -> bool { !self.kv_k.is_empty() }

    /// Allocate n physical blocks. Returns block IDs.
    pub fn allocate(&mut self, n: usize, now: f64) -> Result<Vec<usize>, String> {
        if self.free_list.len() < n {
            return Err(format!(
                "OOM: need {n} blocks, only {} free",
                self.free_list.len()
            ));
        }
        let mut ids = Vec::with_capacity(n);
        for _ in 0..n {
            let id = self.free_list.pop_front().unwrap();
            self.blocks.get_mut(&id).unwrap().ref_count = 1;
            self.blocks.get_mut(&id).unwrap().last_used = now;
            ids.push(id);
        }
        Ok(ids)
    }

    /// Free block IDs (decrement ref count, return to free list if zero).
    /// Also removes from prefix cache if ref_count drops to zero.
    ///
    /// NEW-007 fix: a block already at ref 0 must not be re-pushed (double free
    /// entry let `allocate` hand one physical block to two sequences). Ids not
    /// present in the map are ignored rather than unwrap-panicking.
    pub fn free(&mut self, block_ids: &[usize]) {
        for &id in block_ids {
            let Some(block) = self.blocks.get_mut(&id) else { continue };
            if block.ref_count == 0 { continue; }
            block.ref_count -= 1;
            if block.ref_count == 0 {
                self.free_list.push_back(id);
                // Remove from prefix cache
                if let Some(hash) = self.reverse_cache.remove(&id) {
                    self.prefix_cache.remove(&hash);
                }
            }
        }
    }

    /// Look up a block in the prefix cache by hash.
    pub fn lookup_prefix(&self, hash: u64) -> Option<usize> {
        self.prefix_cache.get(&hash).copied()
    }

    /// Insert a block into the prefix cache (call when block becomes full).
    pub fn insert_prefix(&mut self, block_id: usize, hash: u64) {
        self.prefix_cache.insert(hash, block_id);
        self.reverse_cache.insert(block_id, hash);
    }

    /// Compute a block hash from tokens and parent hash.
    /// Uses a simple but effective hash chain: hash = hash(parent_hash, token_hash).
    pub fn compute_block_hash(tokens: &[u32], parent_hash: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        parent_hash.hash(&mut hasher);
        tokens.hash(&mut hasher);
        hasher.finish()
    }

    /// Panic with a message that names the actual mistake. Without this the
    /// storage accessors below would fail as an opaque slice index panic on an
    /// allocator that simply was not built with host pools.
    #[inline]
    fn assert_host_backed(&self, what: &str) {
        assert!(self.is_host_backed(),
            "BlockAllocator::{what} needs CPU-side K/V pools, but this allocator was \
             built with `new` (bookkeeping only). Use `new_host_backed` if you want them.");
    }

    /// Store K/V data into a specific block at a given slot.
    pub fn store_kv(&mut self, layer: usize, block_id: usize, slot: usize, k: &[f32], v: &[f32]) {
        self.assert_host_backed("store_kv");
        let kv_dim = self.num_heads * self.head_dim;
        let base = block_id * self.block_size * kv_dim + slot * kv_dim;
        self.kv_k[layer][base..base + kv_dim].copy_from_slice(k);
        self.kv_v[layer][base..base + kv_dim].copy_from_slice(v);
    }

    /// Read K data from a specific block at a given slot.
    pub fn read_k(&self, layer: usize, block_id: usize, slot: usize) -> &[f32] {
        self.assert_host_backed("read_k");
        let kv_dim = self.num_heads * self.head_dim;
        let base = block_id * self.block_size * kv_dim + slot * kv_dim;
        &self.kv_k[layer][base..base + kv_dim]
    }

    /// Read V data from a specific block at a given slot.
    pub fn read_v(&self, layer: usize, block_id: usize, slot: usize) -> &[f32] {
        self.assert_host_backed("read_v");
        let kv_dim = self.num_heads * self.head_dim;
        let base = block_id * self.block_size * kv_dim + slot * kv_dim;
        &self.kv_v[layer][base..base + kv_dim]
    }

    /// Get the block table as a flat i32 array for GPU upload.
    /// Returns: Vec<i32> of physical block IDs for a sequence.
    ///
    /// NEW-008 fix: saturating clamp — `id as i32` silently wraps for ids
    /// beyond i32::MAX and the GPU then indexes negative memory.
    pub fn get_block_table_flat(&self, block_table: &BlockTable) -> Vec<i32> {
        block_table.blocks.iter()
            .map(|&id| (id as i64).min(i32::MAX as i64) as i32)
            .collect()
    }

    /// Fork (copy-on-write): increment ref count for shared prefix blocks.
    pub fn fork(&mut self, block_id: usize) -> usize {
        self.blocks.get_mut(&block_id).unwrap().ref_count += 1;
        block_id
    }

    /// Evict n least-recently-used blocks (ref_count == 1 only).
    ///
    /// NEW-006 fix: candidates were `ref_count <= 1`, which included already-free
    /// blocks (ref 0); re-pushing those duplicated free-list entries. Only
    /// ref==1 blocks (allocated, unshared, evictable) are candidates now, and
    /// each eviction returns exactly one list entry.
    pub fn evict_lru(&mut self, n: usize, _now: f64) -> Vec<usize> {
        let mut candidates: Vec<usize> = self.blocks.iter()
            .filter(|(_, b)| b.ref_count == 1)
            .map(|(&id, _)| id)
            .collect();
        candidates.sort_by(|&a, &b| {
            self.blocks[&a].last_used.partial_cmp(&self.blocks[&b].last_used)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let to_evict: Vec<usize> = candidates.into_iter().take(n).collect();
        for &id in &to_evict {
            self.blocks.get_mut(&id).unwrap().ref_count = 0;
            self.free_list.push_back(id);
            if let Some(hash) = self.reverse_cache.remove(&id) {
                self.prefix_cache.remove(&hash);
            }
        }
        to_evict
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    pub fn used_blocks(&self) -> usize {
        self.num_blocks - self.free_list.len()
    }

    /// Get a mutable slice for writing K cache for a specific block, layer.
    pub fn k_cache_mut(&mut self, layer: usize, block_id: usize) -> &mut [f32] {
        self.assert_host_backed("k_cache_mut");
        let elems_per_block = self.block_size * self.num_heads * self.head_dim;
        let start = block_id * elems_per_block;
        &mut self.kv_k[layer][start..start + elems_per_block]
    }

    /// Get a mutable slice for writing V cache for a specific block, layer.
    pub fn v_cache_mut(&mut self, layer: usize, block_id: usize) -> &mut [f32] {
        self.assert_host_backed("v_cache_mut");
        let elems_per_block = self.block_size * self.num_heads * self.head_dim;
        let start = block_id * elems_per_block;
        &mut self.kv_v[layer][start..start + elems_per_block]
    }

    /// Get K cache slice for reading.
    pub fn k_cache(&self, layer: usize, block_id: usize) -> &[f32] {
        self.assert_host_backed("k_cache");
        let elems_per_block = self.block_size * self.num_heads * self.head_dim;
        let start = block_id * elems_per_block;
        &self.kv_k[layer][start..start + elems_per_block]
    }

    /// Get V cache slice for reading.
    pub fn v_cache(&self, layer: usize, block_id: usize) -> &[f32] {
        self.assert_host_backed("v_cache");
        let elems_per_block = self.block_size * self.num_heads * self.head_dim;
        let start = block_id * elems_per_block;
        &self.kv_v[layer][start..start + elems_per_block]
    }
}
