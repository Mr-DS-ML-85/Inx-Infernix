//! Radix prefix cache over paged KV (SGLang RadixAttention, page size 1).
//!
//! The tree maps token sequences to the KV block ids that hold them, so a
//! request whose prompt starts with a cached sequence (system prompt, earlier
//! turns of the same chat, a shared document) reuses those blocks instead of
//! recomputing them. Pure host bookkeeping: the caller owns the GPU pool and
//! frees exactly the blocks this module hands back.
//!
//! Contracts (mirroring SGLang `radix_cache.py`):
//! * a node's `blocks[i]` holds the KV of `key[i]`; blocks are owned by the
//!   tree from `insert` until `evict` returns them;
//! * `lock` pins a node and its ancestors; locked nodes are never evicted;
//! * eviction removes least-recently-used unlocked leaves;
//! * hybrid (recurrent) models can resume only where a recurrent-state
//!   checkpoint exists, so a node may carry one checkpoint id for the state
//!   after its last token, and `match_prefix(.., need_ckpt)` backs off to the
//!   deepest checkpointed node on the matched path.

use std::collections::HashMap;

pub type BlockId = u32;
pub type TokenId = u32;
pub type NodeId = usize;

const ROOT: NodeId = 0;

#[derive(Debug, Clone)]
struct Node {
    key: Vec<TokenId>,
    blocks: Vec<BlockId>,
    children: HashMap<TokenId, NodeId>,
    parent: NodeId,
    lock: u32,
    last_access: u64,
    /// Recurrent-state checkpoint for the state after this node's last token.
    ckpt: Option<u32>,
    /// Tokens from the root through the end of this node.
    depth: usize,
    alive: bool,
}

impl Node {
    fn new(parent: NodeId, depth: usize) -> Self {
        Node { key: Vec::new(), blocks: Vec::new(), children: HashMap::new(), parent,
               lock: 0, last_access: 0, ckpt: None, depth, alive: true }
    }
}

/// Result of a prefix lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Matched tokens (blocks.len()).
    pub len: usize,
    /// KV blocks of the matched prefix, in token order.
    pub blocks: Vec<BlockId>,
    /// Node ending exactly at `len` (lock it while the blocks are in use).
    pub node: NodeId,
    /// Checkpoint for the state after `len` tokens, if that node has one.
    pub ckpt: Option<u32>,
}

/// Cache counters.
#[derive(Debug, Clone, Default)]
pub struct RadixStats {
    pub lookups: u64,
    pub hit_tokens: u64,
    pub lookup_tokens: u64,
    pub evicted_blocks: u64,
}

pub struct RadixTree {
    nodes: Vec<Node>,
    free_nodes: Vec<NodeId>,
    clock: u64,
    /// Blocks held by the tree (all alive nodes).
    cached_blocks: usize,
    pub stats: RadixStats,
}

impl Default for RadixTree {
    fn default() -> Self { Self::new() }
}

impl RadixTree {
    pub fn new() -> Self {
        RadixTree { nodes: vec![Node::new(ROOT, 0)], free_nodes: Vec::new(), clock: 0,
                    cached_blocks: 0, stats: RadixStats::default() }
    }

    pub fn cached_blocks(&self) -> usize { self.cached_blocks }

    fn tick(&mut self) -> u64 { self.clock += 1; self.clock }

    fn alloc_node(&mut self, n: Node) -> NodeId {
        match self.free_nodes.pop() {
            Some(i) => { self.nodes[i] = n; i }
            None => { self.nodes.push(n); self.nodes.len() - 1 }
        }
    }

    /// Split `child` so that a node ends exactly `at` tokens into its key.
    /// Returns the new upper node (the old node keeps the tail).
    fn split(&mut self, child: NodeId, at: usize) -> NodeId {
        let (parent, depth_end) = (self.nodes[child].parent, self.nodes[child].depth);
        let key_len = self.nodes[child].key.len();
        debug_assert!(at > 0 && at < key_len);
        let mut up = Node::new(parent, depth_end - key_len + at);
        up.key = self.nodes[child].key[..at].to_vec();
        up.blocks = self.nodes[child].blocks[..at].to_vec();
        up.lock = self.nodes[child].lock;
        up.last_access = self.nodes[child].last_access;
        let first = up.key[0];
        let tail_first = self.nodes[child].key[at];
        let up_id = self.alloc_node(up);
        {
            let c = &mut self.nodes[child];
            c.key.drain(..at);
            c.blocks.drain(..at);
            c.parent = up_id;
        }
        self.nodes[up_id].children.insert(tail_first, child);
        self.nodes[parent].children.insert(first, up_id);
        up_id
    }

    /// Longest cached prefix of `tokens`. With `need_ckpt` the match is cut
    /// back to the deepest node on the path that carries a checkpoint (a
    /// recurrent model cannot resume anywhere else).
    pub fn match_prefix(&mut self, tokens: &[TokenId], need_ckpt: bool) -> PrefixMatch {
        self.stats.lookups += 1;
        self.stats.lookup_tokens += tokens.len() as u64;
        let now = self.tick();
        let mut node = ROOT;
        let mut pos = 0usize;
        let mut path: Vec<NodeId> = Vec::new();
        while pos < tokens.len() {
            let Some(&child) = self.nodes[node].children.get(&tokens[pos]) else { break };
            let key = &self.nodes[child].key;
            let n = key.len().min(tokens.len() - pos);
            let m = key[..n].iter().zip(&tokens[pos..pos + n]).take_while(|(a, b)| a == b).count();
            let child = if m < key.len() { self.split(child, m) } else { child };
            self.nodes[child].last_access = now;
            pos += m;
            node = child;
            path.push(child);
            if m < n { break; }
            if m < self.nodes[child].key.len() { break; }
        }
        if need_ckpt {
            while let Some(&n) = path.last() {
                if self.nodes[n].ckpt.is_some() { break; }
                path.pop();
            }
            node = path.last().copied().unwrap_or(ROOT);
            pos = self.nodes[node].depth;
        }
        let mut blocks = Vec::with_capacity(pos);
        for &n in &path { blocks.extend_from_slice(&self.nodes[n].blocks); }
        blocks.truncate(pos);
        self.stats.hit_tokens += pos as u64;
        PrefixMatch { len: pos, blocks, node, ckpt: if node == ROOT { None } else { self.nodes[node].ckpt } }
    }

    /// Insert `tokens` whose KV sits in `blocks` (one per token). Returns
    /// `(already, node)`: the first `already` tokens were cached before, so
    /// the caller's own blocks for positions it computed itself in that range
    /// are duplicates to free; the tree now owns `blocks[already..]`. `node`
    /// ends exactly at `tokens.len()`.
    pub fn insert(&mut self, tokens: &[TokenId], blocks: &[BlockId]) -> (usize, NodeId) {
        assert_eq!(tokens.len(), blocks.len(), "radix insert: one block per token");
        let now = self.tick();
        let mut node = ROOT;
        let mut pos = 0usize;
        while pos < tokens.len() {
            match self.nodes[node].children.get(&tokens[pos]).copied() {
                Some(child) => {
                    let key = &self.nodes[child].key;
                    let n = key.len().min(tokens.len() - pos);
                    let m = key[..n].iter().zip(&tokens[pos..pos + n]).take_while(|(a, b)| a == b).count();
                    let child = if m < key.len() { self.split(child, m) } else { child };
                    self.nodes[child].last_access = now;
                    pos += m;
                    node = child;
                }
                None => {
                    let depth = self.nodes[node].depth + (tokens.len() - pos);
                    let mut leaf = Node::new(node, depth);
                    leaf.key = tokens[pos..].to_vec();
                    leaf.blocks = blocks[pos..].to_vec();
                    leaf.last_access = now;
                    // A locked parent's lock covers its subtree only by path,
                    // so a new child starts unlocked.
                    self.cached_blocks += leaf.blocks.len();
                    let id = self.alloc_node(leaf);
                    self.nodes[node].children.insert(tokens[pos], id);
                    return (pos, id);
                }
            }
        }
        (pos, node)
    }

    /// The node ending exactly at `tokens.len()` (splitting if needed), or
    /// `None` if `tokens` is not fully cached.
    pub fn node_at(&mut self, tokens: &[TokenId]) -> Option<NodeId> {
        let m = self.match_prefix(tokens, false);
        self.stats.lookups -= 1;
        self.stats.lookup_tokens -= tokens.len() as u64;
        self.stats.hit_tokens -= m.len as u64;
        (m.len == tokens.len() && m.node != ROOT).then_some(m.node)
    }

    /// Attach a checkpoint to `node`; returns the one it replaces.
    pub fn set_ckpt(&mut self, node: NodeId, ckpt: u32) -> Option<u32> {
        if node == ROOT { return Some(ckpt); }
        self.nodes[node].ckpt.replace(ckpt)
    }

    pub fn lock(&mut self, mut node: NodeId) {
        while node != ROOT { self.nodes[node].lock += 1; node = self.nodes[node].parent; }
    }

    pub fn unlock(&mut self, mut node: NodeId) {
        while node != ROOT {
            let n = &mut self.nodes[node];
            n.lock = n.lock.saturating_sub(1);
            node = n.parent;
        }
    }

    /// Evict LRU unlocked leaves until at least `want` blocks are freed (or
    /// nothing is evictable). Returns the freed blocks and checkpoints.
    pub fn evict(&mut self, want: usize) -> (Vec<BlockId>, Vec<u32>) {
        let mut freed = Vec::new();
        let mut ckpts = Vec::new();
        while freed.len() < want {
            let victim = (1..self.nodes.len())
                .filter(|&i| { let n = &self.nodes[i]; n.alive && n.lock == 0 && n.children.is_empty() })
                .min_by_key(|&i| self.nodes[i].last_access);
            let Some(v) = victim else { break };
            let parent = self.nodes[v].parent;
            let first = self.nodes[v].key[0];
            self.nodes[parent].children.remove(&first);
            let n = std::mem::replace(&mut self.nodes[v], Node::new(ROOT, 0));
            self.nodes[v].alive = false;
            self.free_nodes.push(v);
            self.cached_blocks -= n.blocks.len();
            self.stats.evicted_blocks += n.blocks.len() as u64;
            freed.extend(n.blocks);
            if let Some(c) = n.ckpt { ckpts.push(c); }
        }
        (freed, ckpts)
    }

    /// Drop the least-recently-used checkpoint held by an unlocked node,
    /// keeping its KV. Returns the checkpoint id freed.
    pub fn evict_ckpt(&mut self) -> Option<u32> {
        let v = (1..self.nodes.len())
            .filter(|&i| { let n = &self.nodes[i]; n.alive && n.lock == 0 && n.ckpt.is_some() })
            .min_by_key(|&i| self.nodes[i].last_access)?;
        self.nodes[v].ckpt.take()
    }

    /// Drop everything; returns all blocks and checkpoints held.
    pub fn clear(&mut self) -> (Vec<BlockId>, Vec<u32>) {
        let mut blocks = Vec::new();
        let mut ckpts = Vec::new();
        for n in self.nodes.iter().skip(1).filter(|n| n.alive) {
            blocks.extend_from_slice(&n.blocks);
            if let Some(c) = n.ckpt { ckpts.push(c); }
        }
        *self = RadixTree { stats: std::mem::take(&mut self.stats), ..RadixTree::new() };
        (blocks, ckpts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(v: &[u32]) -> (Vec<u32>, Vec<u32>) { (v.to_vec(), v.iter().map(|x| x + 1000).collect()) }

    #[test]
    fn insert_match_and_shared_prefix() {
        let mut t = RadixTree::new();
        let (a, ab) = seq(&[1, 2, 3, 4, 5]);
        assert_eq!(t.insert(&a, &ab).0, 0);
        let m = t.match_prefix(&[1, 2, 3, 9], false);
        assert_eq!((m.len, m.blocks.clone()), (3, vec![1001, 1002, 1003]));
        // Diverging insert shares the first 3 tokens; only its tail is new.
        let (already, _) = t.insert(&[1, 2, 3, 7, 8], &[1, 2, 3, 77, 88]);
        assert_eq!(already, 3);
        assert_eq!(t.match_prefix(&[1, 2, 3, 7, 8], false).blocks, vec![1001, 1002, 1003, 77, 88]);
        assert_eq!(t.match_prefix(&[1, 2, 3, 4, 5], false).blocks, ab);
        assert_eq!(t.cached_blocks(), 7);
    }

    #[test]
    fn ckpt_backoff_and_node_at() {
        let mut t = RadixTree::new();
        let (a, ab) = seq(&[1, 2, 3, 4, 5, 6]);
        t.insert(&a, &ab);
        let n3 = t.node_at(&[1, 2, 3]).unwrap();
        t.set_ckpt(n3, 7);
        let m = t.match_prefix(&[1, 2, 3, 4, 5, 9], true);
        assert_eq!((m.len, m.ckpt), (3, Some(7)));
        assert_eq!(m.blocks, vec![1001, 1002, 1003]);
        // Without a checkpoint anywhere on the path: no match for recurrent.
        assert_eq!(t.match_prefix(&[1, 2, 9], true).len, 0);
    }

    #[test]
    fn eviction_respects_locks_and_returns_blocks() {
        let mut t = RadixTree::new();
        t.insert(&[1, 2], &[10, 11]);
        t.insert(&[5, 6], &[50, 51]);
        let m = t.match_prefix(&[1, 2], false);
        t.lock(m.node);
        let (freed, _) = t.evict(10);
        assert_eq!(freed, vec![50, 51]);
        assert_eq!(t.match_prefix(&[1, 2], false).len, 2);
        t.unlock(m.node);
        let (freed, _) = t.evict(10);
        assert_eq!(freed, vec![10, 11]);
        assert_eq!(t.cached_blocks(), 0);
    }

    #[test]
    fn evicting_a_leaf_exposes_its_parent() {
        let mut t = RadixTree::new();
        t.insert(&[1, 2, 3, 4], &[10, 11, 12, 13]);
        t.insert(&[1, 2, 9], &[10, 11, 19]);
        // Split at [1,2]; two leaves. Evict all: parent becomes a leaf, then goes.
        let (mut freed, _) = t.evict(100);
        freed.sort();
        assert_eq!(freed, vec![10, 11, 12, 13, 19]);
    }

    #[test]
    fn evict_ckpt_keeps_kv() {
        let mut t = RadixTree::new();
        t.insert(&[1, 2, 3], &[10, 11, 12]);
        let n = t.node_at(&[1, 2, 3]).unwrap();
        t.set_ckpt(n, 4);
        assert_eq!(t.evict_ckpt(), Some(4));
        assert_eq!(t.match_prefix(&[1, 2, 3], false).len, 3);
        assert_eq!(t.match_prefix(&[1, 2, 3], true).len, 0);
    }
}
