//! KV cache manager — sits on top of BlockAllocator, handles prefix sharing.

use std::collections::HashMap;

use crate::block_allocator::BlockAllocator;

/// Radix trie node for prefix sharing.
struct PrefixNode {
    children: HashMap<u32, PrefixNode>,
    block_ids: Vec<usize>,
    _token_count: usize,
}

impl PrefixNode {
    fn new() -> Self {
        Self {
            children: HashMap::new(),
            block_ids: Vec::new(),
            _token_count: 0,
        }
    }
}

pub struct KvCacheManager {
    pub allocator: BlockAllocator,
    prefix_tree: PrefixNode,
    sequence_blocks: HashMap<String, Vec<usize>>,
}

impl KvCacheManager {
    pub fn new(allocator: BlockAllocator) -> Self {
        Self {
            allocator,
            prefix_tree: PrefixNode::new(),
            sequence_blocks: HashMap::new(),
        }
    }

    /// Allocate blocks for a sequence, reusing prefix blocks where possible.
    pub fn allocate_for_sequence(
        &mut self,
        seq_id: &str,
        token_ids: &[u32],
        now: f64,
    ) -> Result<(), String> {
        let block_size = self.allocator.block_size;
        let total_tokens = token_ids.len();
        let num_blocks_needed = (total_tokens + block_size - 1) / block_size;

        // Try to find prefix match in the radix trie
        let prefix_blocks = self.find_prefix_blocks(token_ids);
        let reuse_count = prefix_blocks.len();

        // Allocate remaining blocks
        let remaining = num_blocks_needed.saturating_sub(reuse_count);
        let new_blocks = if remaining > 0 {
            self.allocator.allocate(remaining, now)?
        } else {
            Vec::new()
        };

        let mut all_blocks = prefix_blocks;
        all_blocks.extend(new_blocks);

        self.sequence_blocks.insert(seq_id.to_string(), all_blocks);
        Ok(())
    }

    fn find_prefix_blocks(&self, token_ids: &[u32]) -> Vec<usize> {
        let mut node = &self.prefix_tree;
        let mut found_blocks = Vec::new();

        for &tok in token_ids {
            if let Some(child) = node.children.get(&tok) {
                if !child.block_ids.is_empty() {
                    found_blocks.extend(&child.block_ids);
                }
                node = child;
            } else {
                break;
            }
        }
        found_blocks
    }

    /// Free all blocks for a sequence.
    pub fn free_sequence(&mut self, seq_id: &str) {
        if let Some(blocks) = self.sequence_blocks.remove(seq_id) {
            self.allocator.free(&blocks);
        }
    }

    pub fn free_blocks(&self) -> usize {
        self.allocator.free_blocks()
    }

    pub fn used_blocks(&self) -> usize {
        self.allocator.used_blocks()
    }
}
