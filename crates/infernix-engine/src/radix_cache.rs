// ══════════════════════════════════════════════════════════════════════════════
// RADIX ATTENTION — Trie-based prefix cache for KV cache reuse
// ══════════════════════════════════════════════════════════════════════════════
//
// Ported from SGLang's RadixAttention (Python) to pure Rust.
// No external dependencies — just Rust stdlib.
//
// Key insight: requests sharing a prefix (system prompt, few-shot examples)
// automatically reuse cached KV cache, saving redundant computation.
//
// Architecture:
//   RadixCache (trie root)
//   ├── RadixNode (token segment + KV blocks)
//   │   ├── children: BTreeMap<u32, RadixNode>
//   │   ├── kv_blocks: Option<Vec<u32>>  (page indices into KV cache)
//   │   ├── ref_count: u32  (prevents eviction while in use)
//   │   └── priority: u32   (higher = more important to keep)
//   └── eviction: LRU/LFU/SLRU policy

use std::collections::{BTreeMap, BTreeSet, VecDeque};

// ══════════════════════════════════════════════════════════════════════════════
// TYPES
// ══════════════════════════════════════════════════════════════════════════════

/// Unique identifier for a KV cache page/block.
pub type BlockId = u32;

/// Token ID (vocabulary index).
pub type TokenId = u32;

/// Timestamp for LRU tracking.
pub type Timestamp = u64;

/// Result of prefix matching.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    /// Number of tokens matched from cache.
    pub matched_tokens: usize,
    /// KV cache block indices for the matched prefix.
    pub kv_blocks: Vec<BlockId>,
    /// Remaining tokens that need fresh computation.
    pub remaining: Vec<TokenId>,
    /// Whether the match was exact (all tokens matched).
    pub is_exact: bool,
}

impl PrefixMatch {
    /// No match found — all tokens need fresh computation.
    pub fn none(tokens: Vec<TokenId>) -> Self {
        Self {
            matched_tokens: 0,
            kv_blocks: Vec::new(),
            remaining: tokens,
            is_exact: false,
        }
    }

    /// Full match — all tokens are cached.
    pub fn full(blocks: Vec<BlockId>, num_tokens: usize) -> Self {
        Self {
            matched_tokens: num_tokens,
            kv_blocks: blocks,
            remaining: Vec::new(),
            is_exact: true,
        }
    }
}

/// Eviction policy for cache entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Least Recently Used — evict oldest access.
    LRU,
    /// Least Frequently Used — evict least accessed.
    LFU,
    /// Segmented LRU — SGLang's default (hot + cold segments).
    SLRU,
}

// ══════════════════════════════════════════════════════════════════════════════
// RADIX NODE
// ══════════════════════════════════════════════════════════════════════════════

/// A node in the radix tree.
/// Each node represents a contiguous segment of tokens.
#[derive(Debug, Clone)]
pub struct RadixNode {
    /// Token IDs for this node's segment.
    pub token_ids: Vec<TokenId>,
    /// KV cache block indices (None if not yet cached / evicted).
    pub kv_blocks: Option<Vec<BlockId>>,
    /// Children keyed by the first token ID of their segment.
    pub children: BTreeMap<TokenId, usize>,  // usize = index into arena
    /// Reference count (prevents eviction while request is active).
    pub ref_count: u32,
    /// Last access timestamp for LRU.
    pub last_access: Timestamp,
    /// Access frequency for LFU.
    pub access_count: u64,
    /// Priority (higher = more important to keep).
    pub priority: u32,
    /// Whether this node is a leaf (no children cached beyond this point).
    pub is_leaf: bool,
}

impl RadixNode {
    fn new(token_ids: Vec<TokenId>) -> Self {
        Self {
            token_ids,
            kv_blocks: None,
            children: BTreeMap::new(),
            ref_count: 0,
            last_access: 0,
            access_count: 0,
            priority: 0,
            is_leaf: true,
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// RADIX CACHE — the main trie-based prefix cache
// ══════════════════════════════════════════════════════════════════════════════

/// RadixAttention cache — trie-based prefix sharing for KV cache.
///
/// # How it works
///
/// 1. **Prefix matching**: Given a token sequence, traverse the trie to find
///    the longest cached prefix. The matched KV blocks can be reused directly.
///
/// 2. **Insertion**: After prefill, insert the completed KV cache into the trie.
///    Nodes are split at the precise boundary if the match ends mid-node.
///
/// 3. **Eviction**: When cache is full, evict least valuable nodes based on
///    the eviction policy (LRU/LFU/SLRU).
///
/// # Example
///
/// ```
/// use infernix_engine::radix_cache::{RadixCache, EvictionPolicy};
///
/// let mut cache = RadixCache::new(1, 1024, EvictionPolicy::LRU);
///
/// // First request: "Hello, how are you?"
/// let tokens = vec![1, 2, 3, 4, 5];
/// let match1 = cache.match_prefix(&tokens);
/// assert_eq!(match1.matched_tokens, 0);  // Cache is empty
///
/// // Insert KV cache for these tokens (1 block per token)
/// cache.insert(&tokens, vec![0, 1, 2, 3, 4]);
///
/// // Second request: "Hello, how are you? I'm fine."
/// let tokens2 = vec![1, 2, 3, 4, 5, 6, 7, 8];
/// let match2 = cache.match_prefix(&tokens2);
/// assert_eq!(match2.matched_tokens, 5);  // First 5 tokens reused!
/// assert_eq!(match2.remaining, vec![6, 7, 8]);  // Only these need computation
/// ```
pub struct RadixCache {
    /// Arena of all nodes (arena allocation for cache-friendliness).
    arena: Vec<RadixNode>,
    /// Index of the root node.
    root_idx: usize,
    /// Page size in tokens (each KV block covers this many tokens).
    page_size: usize,
    /// Maximum number of pages we can hold.
    max_pages: usize,
    /// Current number of pages in use.
    used_pages: usize,
    /// Eviction policy.
    eviction_policy: EvictionPolicy,
    /// Global timestamp counter for LRU.
    timestamp: Timestamp,
    /// Set of evictable leaf node indices (ref_count == 0).
    evictable: BTreeSet<usize>,
    /// Hit/miss statistics.
    stats: CacheStats,
}

/// Cache hit/miss statistics.
#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub splits: u64,
    pub inserts: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }
}

impl RadixCache {
    /// Create a new RadixCache.
    ///
    /// # Arguments
    /// * `page_size` - Number of tokens per KV cache page (typically 16).
    /// * `max_pages` - Maximum number of pages the cache can hold.
    /// * `eviction_policy` - Which eviction policy to use.
    pub fn new(page_size: usize, max_pages: usize, eviction_policy: EvictionPolicy) -> Self {
        let root = RadixNode::new(Vec::new());
        let mut arena = Vec::with_capacity(4096);
        arena.push(root);

        Self {
            arena,
            root_idx: 0,
            page_size,
            max_pages,
            used_pages: 0,
            eviction_policy,
            timestamp: 0,
            evictable: BTreeSet::new(),
            stats: CacheStats::default(),
        }
    }

    /// Find the longest matching prefix in the cache.
    ///
    /// Returns a `PrefixMatch` with the matched KV blocks and remaining tokens.
    pub fn match_prefix(&mut self, tokens: &[TokenId]) -> PrefixMatch {
        if tokens.is_empty() {
            return PrefixMatch::none(Vec::new());
        }

        let mut node_idx = self.root_idx;
        let mut matched = 0;
        let mut all_blocks = Vec::new();
        let mut pos = 0;

        while pos < tokens.len() {
            // Try to find a child starting with the current token
            match self.arena[node_idx].children.get(&tokens[pos]) {
                Some(&child_idx) => {
                    let seg_len = self.arena[child_idx].token_ids.len();
                    let remaining = tokens.len() - pos;
                    let compare_len = seg_len.min(remaining);

                    // Check how many tokens match in this segment
                    let match_len = self.arena[child_idx].token_ids[..compare_len].iter()
                        .zip(tokens[pos..pos + compare_len].iter())
                        .position(|(c, t)| c != t)
                        .unwrap_or(compare_len);

                    if match_len == 0 {
                        // No match at all — stop
                        break;
                    }

                    if match_len < seg_len {
                        // Partial match within this node's segment
                        // We can only use blocks if this node has them
                        if let Some(blocks) = &self.arena[child_idx].kv_blocks {
                            // Calculate how many blocks correspond to the partial match
                            // Each block covers page_size tokens
                            let blocks_for_match = (match_len + self.page_size - 1) / self.page_size;
                            let blocks_to_take = blocks_for_match.min(blocks.len());
                            all_blocks.extend_from_slice(&blocks[..blocks_to_take]);
                        }
                        matched += match_len;
                        pos += match_len;
                        break;  // Can't go deeper after partial match
                    }

                    // Full segment match — move to this node
                    if let Some(blocks) = &self.arena[child_idx].kv_blocks {
                        all_blocks.extend_from_slice(blocks);
                    }
                    matched += seg_len;
                    pos += seg_len;
                    node_idx = child_idx;
                }
                None => break,
            }
        }

        self.stats.hits += if matched > 0 { 1 } else { 0 };
        self.stats.misses += if matched == 0 { 1 } else { 0 };

        if matched == tokens.len() {
            PrefixMatch::full(all_blocks, matched)
        } else if matched > 0 {
            PrefixMatch {
                matched_tokens: matched,
                kv_blocks: all_blocks,
                remaining: tokens[matched..].to_vec(),
                is_exact: false,
            }
        } else {
            PrefixMatch::none(tokens.to_vec())
        }
    }

    /// Insert completed KV cache into the radix tree.
    ///
    /// After prefill, call this to store the KV cache for future reuse.
    /// The cache may split existing nodes to insert at the precise boundary.
    pub fn insert(&mut self, tokens: &[TokenId], kv_blocks: Vec<BlockId>) {
        if tokens.is_empty() || kv_blocks.is_empty() {
            return;
        }

        let page_count = (tokens.len() + self.page_size - 1) / self.page_size;

        // Evict if necessary to make room
        while self.used_pages + page_count > self.max_pages && !self.evictable.is_empty() {
            self.evict_one();
        }

        // If still no room after eviction, skip insertion
        if self.used_pages + page_count > self.max_pages {
            return;
        }

        self._insert_recursive(self.root_idx, tokens, kv_blocks);
        self.used_pages += page_count;
        self.stats.inserts += 1;
    }

    /// Recursive insertion with node splitting.
    fn _insert_recursive(&mut self, node_idx: usize, tokens: &[TokenId], kv_blocks: Vec<BlockId>) {
        if tokens.is_empty() {
            // Reached the exact insertion point — set KV blocks
            let node = &mut self.arena[node_idx];
            node.kv_blocks = Some(kv_blocks);
            node.last_access = self.timestamp;
            node.access_count += 1;
            self.timestamp += 1;
            return;
        }

        let first_token = tokens[0];

        // Check if a child exists for this token
        if let Some(&child_idx) = self.arena[node_idx].children.get(&first_token) {
            // Read child info without holding a borrow
            let seg_len = self.arena[child_idx].token_ids.len();
            let tok_len = tokens.len();
            let min_len = seg_len.min(tok_len);

            // Check if the segments match up to the minimum length
            let matches = self.arena[child_idx].token_ids[..min_len].iter().enumerate().all(|(i, &t)| {
                t == tokens[i]
            });

            if matches {
                if tok_len == seg_len {
                    // Exact match — set KV blocks on this node
                    self.arena[child_idx].kv_blocks = Some(kv_blocks);
                    self.arena[child_idx].last_access = self.timestamp;
                    self.arena[child_idx].access_count += 1;
                    self.timestamp += 1;
                    return;
                } else if tok_len > seg_len {
                    // New tokens are longer — recurse into child. Blocks are
                    // page-aligned to the token sequence: the suffix beyond
                    // seg_len tokens starts at block ceil(seg_len/page_size).
                    let consumed = ((seg_len + self.page_size - 1) / self.page_size)
                        .min(kv_blocks.len());
                    if consumed >= kv_blocks.len() {
                        // No blocks left for the suffix — record access, drop.
                        self.arena[child_idx].last_access = self.timestamp;
                        self.timestamp += 1;
                        return;
                    }
                    self._insert_recursive(child_idx, &tokens[seg_len..], kv_blocks[consumed..].to_vec());
                    return;
                } else {
                    // New tokens are shorter — split the existing node.
                    // The prefix node KEEPS its original blocks (they already
                    // cover the shared prefix tokens); the caller's blocks are
                    // page-aligned to ITS sequence, so only the suffix beyond
                    // the split point maps to the caller's later blocks.
                    let split_idx = self._split_node(child_idx, tok_len);
                    self.arena[split_idx].last_access = self.timestamp;
                    self.arena[split_idx].access_count += 1;
                    self.timestamp += 1;
                    let consumed = ((tok_len + self.page_size - 1) / self.page_size)
                        .min(kv_blocks.len());
                    if consumed < kv_blocks.len() {
                        let suffix_tokens: Vec<TokenId> = tokens[tok_len..].to_vec();
                        self._insert_into_node(split_idx, &suffix_tokens, kv_blocks[consumed..].to_vec());
                    }
                    return;
                }
            } else {
                // Mismatch — find where they diverge
                let split_point = self.arena[child_idx].token_ids[..min_len].iter().zip(tokens.iter())
                    .position(|(c, t)| c != t)
                    .unwrap_or(min_len);

                if split_point == 0 {
                    // No common prefix — insert as sibling
                    let mut new_node = RadixNode::new(tokens.to_vec());
                    new_node.kv_blocks = Some(kv_blocks);
                    let new_idx = self.arena.len();
                    self.arena.push(new_node);
                    self.arena[node_idx].children.insert(first_token, new_idx);
                    return;
                }

                // Split at the divergence point
                let split_idx = self._split_node(child_idx, split_point);
                // Insert the divergent suffix as a child of the split prefix.
                // Only the blocks covering the suffix tokens belong here.
                let consumed = ((split_point + self.page_size - 1) / self.page_size)
                    .min(kv_blocks.len());
                if consumed < kv_blocks.len() {
                    let suffix_tokens: Vec<TokenId> = tokens[split_point..].to_vec();
                    self._insert_into_node(split_idx, &suffix_tokens, kv_blocks[consumed..].to_vec());
                }
                return;
            }
        }

        // No matching child — create a new node
        let mut new_node = RadixNode::new(tokens.to_vec());
        new_node.kv_blocks = Some(kv_blocks);
        let new_idx = self.arena.len();
        self.arena.push(new_node);
        self.arena[node_idx].children.insert(first_token, new_idx);
        self.arena[node_idx].is_leaf = false;
    }

    /// Insert tokens into a specific node (helper for split cases).
    fn _insert_into_node(&mut self, node_idx: usize, tokens: &[TokenId], kv_blocks: Vec<BlockId>) {
        if tokens.is_empty() {
            return;
        }

        let first_token = tokens[0];

        // Check if a child already exists for this token
        if let Some(&child_idx) = self.arena[node_idx].children.get(&first_token) {
            // Child exists — recurse
            self._insert_recursive(child_idx, tokens, kv_blocks);
        } else {
            // No child — create a new node
            let mut new_node = RadixNode::new(tokens.to_vec());
            new_node.kv_blocks = Some(kv_blocks);
            let new_idx = self.arena.len();
            self.arena.push(new_node);
            self.arena[node_idx].children.insert(first_token, new_idx);
            self.arena[node_idx].is_leaf = false;
        }
    }

    /// Split a node at the given position.
    /// Returns the index of the truncated prefix node (where new children should be added).
    fn _split_node(&mut self, node_idx: usize, split_at: usize) -> usize {
        // Read all node info first (avoid borrow conflicts)
        let prefix_tokens: Vec<TokenId> = self.arena[node_idx].token_ids[..split_at].to_vec();
        let suffix_tokens: Vec<TokenId> = self.arena[node_idx].token_ids[split_at..].to_vec();
        let all_kv = self.arena[node_idx].kv_blocks.take();
        let node_is_leaf = self.arena[node_idx].is_leaf;
        let node_children = std::mem::take(&mut self.arena[node_idx].children);

        // NEW-029: divide the node's KV pages by the split point, not "give the
        // suffix everything". Pages are per-node token↔page aligned: the prefix
        // owns pages covering its `split_at` tokens, the suffix the rest.
        // Moving the whole list to the suffix made used_pages accounting drift
        // and match_prefix return over-broad block lists for partial matches.
        let (prefix_kv, suffix_kv) = match all_kv {
            Some(blocks) => {
                let prefix_pages = split_at / self.page_size;
                let prefix_pages = prefix_pages.min(blocks.len());
                let mut pfx = blocks[..prefix_pages].to_vec();
                let mut sfx = blocks[prefix_pages..].to_vec();
                // A partial last page: the page straddles the split. Keep it on
                // the prefix side ONLY if it is fully covered by prefix tokens;
                // otherwise it belongs to the suffix (it was stored under the
                // assumption of the full sequence being resident).
                let partial = split_at % self.page_size != 0;
                if partial && prefix_pages > 0 {
                    // Last prefix page is partial — move it to the suffix so no
                    // caller ever gets a page holding tokens past its match.
                    let last = pfx.pop().unwrap();
                    sfx.insert(0, last);
                }
                (if pfx.is_empty() { None } else { Some(pfx) },
                 if sfx.is_empty() { None } else { Some(sfx) })
            }
            None => (None, None),
        };

        // Create suffix node (takes over the original's children and KV blocks)
        let suffix_idx = self.arena.len();
        let mut suffix = RadixNode::new(suffix_tokens);
        suffix.kv_blocks = suffix_kv;
        suffix.children = node_children;
        suffix.is_leaf = node_is_leaf;
        self.arena.push(suffix);

        // Truncate the original node to the prefix
        self.arena[node_idx].token_ids = prefix_tokens;
        self.arena[node_idx].kv_blocks = prefix_kv;
        self.arena[node_idx].is_leaf = false;

        // Link the suffix as a child of the truncated node
        let suffix_first = self.arena[suffix_idx].token_ids[0];
        self.arena[node_idx].children.insert(suffix_first, suffix_idx);

        self.stats.splits += 1;
        // Return the truncated node (prefix), not the suffix
        node_idx
    }

    /// Evict one node to free pages.
    fn evict_one(&mut self) {
        if self.evictable.is_empty() {
            return;
        }

        let evict_idx = match self.eviction_policy {
            EvictionPolicy::LRU => {
                // Find the evictable node with the oldest last_access
                self.evictable.iter()
                    .min_by_key(|&&idx| self.arena[idx].last_access)
                    .copied()
                    .unwrap_or(return)
            }
            EvictionPolicy::LFU => {
                // Find the evictable node with the lowest access count
                self.evictable.iter()
                    .min_by_key(|&&idx| self.arena[idx].access_count)
                    .copied()
                    .unwrap_or(return)
            }
            EvictionPolicy::SLRU => {
                // SGLang's segmented LRU: evict from cold segment first
                // Simplified: use LRU for now
                self.evictable.iter()
                    .min_by_key(|&&idx| self.arena[idx].last_access)
                    .copied()
                    .unwrap_or(return)
            }
        };

        self._evict_node(evict_idx);
    }

    /// Evict a specific node and all its descendants.
    fn _evict_node(&mut self, idx: usize) {
        // Calculate pages freed
        let tokens = self.arena[idx].token_ids.len();
        let pages = (tokens + self.page_size - 1) / self.page_size;

        // Collect child indices first (avoid borrow conflict)
        let child_indices: Vec<usize> = self.arena[idx].children.values().copied().collect();

        // Remove KV blocks
        self.arena[idx].kv_blocks = None;
        self.used_pages = self.used_pages.saturating_sub(pages);

        // Remove from evictable set
        self.evictable.remove(&idx);

        // Also evict all children (they depend on this node's KV blocks)
        for child_idx in child_indices {
            self._evict_node(child_idx);
        }

        self.stats.evictions += 1;
    }

    /// Increment reference count for a node (prevents eviction).
    pub fn pin(&mut self, tokens: &[TokenId]) {
        let mut node_idx = self.root_idx;
        for &token in tokens {
            match self.arena[node_idx].children.get(&token) {
                Some(&child_idx) => {
                    self.arena[child_idx].ref_count += 1;
                    node_idx = child_idx;
                }
                None => break,
            }
        }
    }

    /// Decrement reference count for a node (allows eviction).
    pub fn unpin(&mut self, tokens: &[TokenId]) {
        let mut node_idx = self.root_idx;
        for &token in tokens {
            match self.arena[node_idx].children.get(&token) {
                Some(&child_idx) => {
                    let node = &mut self.arena[child_idx];
                    node.ref_count = node.ref_count.saturating_sub(1);
                    if node.ref_count == 0 && node.kv_blocks.is_some() {
                        self.evictable.insert(child_idx);
                    }
                    node_idx = child_idx;
                }
                None => break,
            }
        }
    }

    /// Get cache statistics.
    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    /// Get current memory usage.
    pub fn memory_usage(&self) -> CacheMemoryUsage {
        CacheMemoryUsage {
            pages_used: self.used_pages,
            pages_total: self.max_pages,
            nodes_total: self.arena.len(),
            evictable_nodes: self.evictable.len(),
        }
    }

    /// Clear the entire cache.
    pub fn clear(&mut self) {
        self.arena.clear();
        self.arena.push(RadixNode::new(Vec::new()));
        self.used_pages = 0;
        self.evictable.clear();
        self.timestamp = 0;
    }
}

/// Memory usage report.
#[derive(Debug, Clone)]
pub struct CacheMemoryUsage {
    pub pages_used: usize,
    pub pages_total: usize,
    pub nodes_total: usize,
    pub evictable_nodes: usize,
}

impl std::fmt::Display for CacheMemoryUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}/{} pages ({:.1}%), {} nodes, {} evictable",
            self.pages_used,
            self.pages_total,
            if self.pages_total == 0 { 0.0 } else { self.pages_used as f64 / self.pages_total as f64 * 100.0 },
            self.nodes_total,
            self.evictable_nodes,
        )
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// TESTS
// ══════════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_cache_miss() {
        let mut cache = RadixCache::new(16, 1024, EvictionPolicy::LRU);
        let tokens = vec![1, 2, 3, 4, 5];
        let m = cache.match_prefix(&tokens);
        assert_eq!(m.matched_tokens, 0);
        assert_eq!(m.remaining, tokens);
        assert!(!m.is_exact);
    }

    #[test]
    fn test_exact_match() {
        let mut cache = RadixCache::new(1, 1024, EvictionPolicy::LRU);
        let tokens = vec![1, 2, 3, 4, 5];
        // 5 tokens, 1 block per token = 5 blocks
        cache.insert(&tokens, vec![0, 1, 2, 3, 4]);

        let m = cache.match_prefix(&tokens);
        assert_eq!(m.matched_tokens, 5);
        assert_eq!(m.kv_blocks, vec![0, 1, 2, 3, 4]);
        assert!(m.remaining.is_empty());
        assert!(m.is_exact);
    }

    #[test]
    fn test_partial_match() {
        let mut cache = RadixCache::new(1, 1024, EvictionPolicy::LRU);
        let tokens = vec![1, 2, 3];
        // 3 tokens, 1 block per token = 3 blocks
        cache.insert(&tokens, vec![0, 1, 2]);

        let m = cache.match_prefix(&vec![1, 2, 3, 4, 5]);
        assert_eq!(m.matched_tokens, 3);
        assert_eq!(m.kv_blocks, vec![0, 1, 2]);
        assert_eq!(m.remaining, vec![4, 5]);
    }

    #[test]
    fn test_shared_prefix() {
        let mut cache = RadixCache::new(1, 1024, EvictionPolicy::LRU);

        // Request 1: system prompt (4 tokens) + question A (2 tokens)
        let req1 = vec![10, 11, 12, 13, 20, 21];
        // 6 tokens, 1 block per token = 6 blocks
        cache.insert(&req1, vec![0, 1, 2, 3, 4, 5]);

        // Request 2: same system prompt + question B
        let req2 = vec![10, 11, 12, 13, 30, 31];
        let m = cache.match_prefix(&req2);

        // Should match first 4 tokens (system prompt)
        assert_eq!(m.matched_tokens, 4);
        assert_eq!(m.kv_blocks, vec![0, 1, 2, 3]);
        assert_eq!(m.remaining, vec![30, 31]);
    }

    #[test]
    fn test_node_splitting() {
        let mut cache = RadixCache::new(1, 1024, EvictionPolicy::LRU);

        // Insert: [1, 2, 3, 4, 5] with 5 blocks
        cache.insert(&vec![1, 2, 3, 4, 5], vec![0, 1, 2, 3, 4]);

        // Insert: [1, 2, 6, 7] — should split at token 3
        // New node gets its own blocks
        cache.insert(&vec![1, 2, 6, 7], vec![10, 11, 12, 13]);

        // Verify both paths work. Blocks are page-aligned to token positions
        // (page_size=1 here): the shared prefix [1,2] keeps the blocks from the
        // FIRST insert (they are what's resident); the divergent suffix [6,7]
        // gets the caller's blocks for those token positions ([12,13] — the
        // caller's blocks [10,11] map to tokens [1,2], already resident).
        let m1 = cache.match_prefix(&vec![1, 2, 3, 4, 5]);
        assert_eq!(m1.matched_tokens, 5);
        assert_eq!(m1.kv_blocks, vec![0, 1, 2, 3, 4]);

        let m2 = cache.match_prefix(&vec![1, 2, 6, 7]);
        assert_eq!(m2.matched_tokens, 4);
        assert_eq!(m2.kv_blocks, vec![0, 1, 12, 13]);
    }

    #[test]
    fn test_eviction() {
        let mut cache = RadixCache::new(1, 4, EvictionPolicy::LRU);  // 4 pages max, 1 token/page

        // Insert 5 entries (will need eviction)
        for i in 0..5u32 {
            cache.insert(&vec![i * 10, i * 10 + 1], vec![i]);
        }

        // Cache should have at most 4 pages
        assert!(cache.used_pages <= 4);
    }

    #[test]
    fn test_pin_prevents_eviction() {
        let mut cache = RadixCache::new(1, 2, EvictionPolicy::LRU);

        cache.insert(&vec![1, 2], vec![0]);
        cache.insert(&vec![3, 4], vec![1]);
        cache.pin(&vec![1, 2]);  // Pin the first entry

        // Try to evict — pinned entry should survive
        cache.insert(&vec![5, 6], vec![2]);
        let m = cache.match_prefix(&vec![1, 2]);
        assert_eq!(m.matched_tokens, 2);  // Still cached!
    }

    #[test]
    fn test_hit_rate() {
        let mut cache = RadixCache::new(16, 1024, EvictionPolicy::LRU);
        cache.insert(&vec![1, 2, 3], vec![0]);

        cache.match_prefix(&vec![1, 2, 3]);  // hit
        cache.match_prefix(&vec![4, 5, 6]);  // miss
        cache.match_prefix(&vec![1, 2, 3]);  // hit

        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().misses, 1);
        assert!((cache.stats().hit_rate() - 0.666).abs() < 0.01);
    }

    #[test]
    fn test_clear() {
        let mut cache = RadixCache::new(16, 1024, EvictionPolicy::LRU);
        cache.insert(&vec![1, 2, 3], vec![0]);
        cache.clear();

        let m = cache.match_prefix(&vec![1, 2, 3]);
        assert_eq!(m.matched_tokens, 0);
        assert_eq!(cache.memory_usage().pages_used, 0);
    }
}
