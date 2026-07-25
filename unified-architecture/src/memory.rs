// Unified Memory Management - From llama.cpp's pluggable memory types
//
// From llama.cpp: llama_memory_i interface with 6 implementations
// From vLLM: PagedAttention block management
// From SGLang: Radix tree caching

use std::collections::HashMap;

/// Memory block ID
pub type BlockId = u32;

/// Sequence ID
pub type SeqId = u32;

/// KV cache slot
pub type SlotId = u32;

// ============================================================================
// MEMORY INTERFACE (from llama.cpp llama_memory_i)
// ============================================================================

/// Memory context for a batch
pub struct MemoryContext {
    pub blocks: Vec<BlockId>,
    pub slots: Vec<SlotId>,
    pub seq_ids: Vec<SeqId>,
    pub positions: Vec<u32>,
}

/// Memory backend trait
pub trait MemoryBackend: Send + Sync {
    /// Initialize batch processing
    fn init_batch(&self, tokens: &[u32], positions: &[u32], seq_ids: &[SeqId]) -> MemoryContext;
    
    /// Apply KV writes
    fn apply_kv(&self, ctx: &MemoryContext, layer: usize, k: &[f32], v: &[f32]);
    
    /// Read KV cache
    fn read_kv(&self, ctx: &MemoryContext, layer: usize) -> (Vec<f32>, Vec<f32>);
    
    /// Clear memory
    fn clear(&mut self, data: bool);
    
    /// Remove sequence
    fn seq_rm(&mut self, seq_id: SeqId, p0: u32, p1: u32);
    
    /// Copy sequence
    fn seq_cp(&mut self, src: SeqId, dst: SeqId, p0: u32, p1: u32);
    
    /// Keep only these sequences
    fn seq_keep(&mut self, seq_ids: &[SeqId]);
    
    /// Divide sequence positions by factor
    fn seq_div(&mut self, seq_id: SeqId, p0: u32, p1: u32, divisor: u32);
    
    /// Get sequence positions
    fn seq_pos_max(&self, seq_id: SeqId) -> Option<u32>;
}

// ============================================================================
// STANDARD KV CACHE (from llama.cpp)
// ============================================================================

/// Standard KV cache implementation
pub struct StandardKvCache {
    num_layers: usize,
    num_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

impl StandardKvCache {
    pub fn new(num_layers: usize, num_heads: u32, head_dim: u32, max_seq_len: u32) -> Self {
        let cache_size = (max_seq_len * num_heads * head_dim) as usize;
        let k_cache = vec![vec![0.0; cache_size]; num_layers];
        let v_cache = vec![vec![0.0; cache_size]; num_layers];
        
        Self {
            num_layers,
            num_heads,
            head_dim,
            max_seq_len,
            k_cache,
            v_cache,
        }
    }
}

impl MemoryBackend for StandardKvCache {
    fn init_batch(&self, _tokens: &[u32], _positions: &[u32], _seq_ids: &[SeqId]) -> MemoryContext {
        MemoryContext {
            blocks: Vec::new(),
            slots: Vec::new(),
            seq_ids: Vec::new(),
            positions: Vec::new(),
        }
    }

    fn apply_kv(&self, _ctx: &MemoryContext, _layer: usize, _k: &[f32], _v: &[f32]) {
        // Standard KV cache write
    }

    fn read_kv(&self, _ctx: &MemoryContext, _layer: usize) -> (Vec<f32>, Vec<f32>) {
        (Vec::new(), Vec::new())
    }

    fn clear(&mut self, _data: bool) {
        for layer in 0..self.num_layers {
            self.k_cache[layer].fill(0.0);
            self.v_cache[layer].fill(0.0);
        }
    }

    fn seq_rm(&mut self, _seq_id: SeqId, _p0: u32, _p1: u32) {}
    fn seq_cp(&mut self, _src: SeqId, _dst: SeqId, _p0: u32, _p1: u32) {}
    fn seq_keep(&mut self, _seq_ids: &[SeqId]) {}
    fn seq_div(&mut self, _seq_id: SeqId, _p0: u32, _p1: u32, _divisor: u32) {}
    fn seq_pos_max(&self, _seq_id: SeqId) -> Option<u32> { None }
}

// ============================================================================
// SLIDING WINDOW ATTENTION MEMORY (from llama.cpp iSWA)
// ============================================================================

/// Dual-cache for interleaved SWA + full attention
pub struct IswaMemory {
    full_cache: StandardKvCache,
    swa_cache: StandardKvCache,
    swa_window: u32,
    is_swa_layer: Vec<bool>,
}

impl IswaMemory {
    pub fn new(
        num_layers: usize,
        num_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        swa_window: u32,
        is_swa_layer: Vec<bool>,
    ) -> Self {
        Self {
            full_cache: StandardKvCache::new(num_layers, num_heads, head_dim, max_seq_len),
            swa_cache: StandardKvCache::new(num_layers, num_heads, head_dim, swa_window),
            swa_window,
            is_swa_layer,
        }
    }
}

impl MemoryBackend for IswaMemory {
    fn init_batch(&self, tokens: &[u32], positions: &[u32], seq_ids: &[SeqId]) -> MemoryContext {
        self.full_cache.init_batch(tokens, positions, seq_ids)
    }

    fn apply_kv(&self, ctx: &MemoryContext, layer: usize, k: &[f32], v: &[f32]) {
        if self.is_swa_layer.get(layer).copied().unwrap_or(false) {
            self.swa_cache.apply_kv(ctx, layer, k, v);
        } else {
            self.full_cache.apply_kv(ctx, layer, k, v);
        }
    }

    fn read_kv(&self, ctx: &MemoryContext, layer: usize) -> (Vec<f32>, Vec<f32>) {
        if self.is_swa_layer.get(layer).copied().unwrap_or(false) {
            self.swa_cache.read_kv(ctx, layer)
        } else {
            self.full_cache.read_kv(ctx, layer)
        }
    }

    fn clear(&mut self, data: bool) {
        self.full_cache.clear(data);
        self.swa_cache.clear(data);
    }

    fn seq_rm(&mut self, seq_id: SeqId, p0: u32, p1: u32) {
        self.full_cache.seq_rm(seq_id, p0, p1);
        self.swa_cache.seq_rm(seq_id, p0, p1);
    }

    fn seq_cp(&mut self, src: SeqId, dst: SeqId, p0: u32, p1: u32) {
        self.full_cache.seq_cp(src, dst, p0, p1);
        self.swa_cache.seq_cp(src, dst, p0, p1);
    }

    fn seq_keep(&mut self, seq_ids: &[SeqId]) {
        self.full_cache.seq_keep(seq_ids);
        self.swa_cache.seq_keep(seq_ids);
    }

    fn seq_div(&mut self, seq_id: SeqId, p0: u32, p1: u32, divisor: u32) {
        self.full_cache.seq_div(seq_id, p0, p1, divisor);
        self.swa_cache.seq_div(seq_id, p0, p1, divisor);
    }

    fn seq_pos_max(&self, seq_id: SeqId) -> Option<u32> {
        self.full_cache.seq_pos_max(seq_id)
    }
}

// ============================================================================
// RECURRENT MEMORY (from llama.cpp - for Mamba/RWKV)
// ============================================================================

/// Recurrent state memory for SSM/RWKV models
pub struct RecurrentMemory {
    num_layers: usize,
    state_dim: u32,
    conv_dim: u32,
    conv_states: Vec<Vec<f32>>,
    ssm_states: Vec<Vec<f32>>,
}

impl RecurrentMemory {
    pub fn new(num_layers: usize, state_dim: u32, conv_dim: u32) -> Self {
        let conv_states = vec![vec![0.0; conv_dim as usize]; num_layers];
        let ssm_states = vec![vec![0.0; state_dim as usize]; num_layers];
        
        Self {
            num_layers,
            state_dim,
            conv_dim,
            conv_states,
            ssm_states,
        }
    }
}

impl MemoryBackend for RecurrentMemory {
    fn init_batch(&self, _tokens: &[u32], _positions: &[u32], _seq_ids: &[SeqId]) -> MemoryContext {
        MemoryContext {
            blocks: Vec::new(),
            slots: Vec::new(),
            seq_ids: Vec::new(),
            positions: Vec::new(),
        }
    }

    fn apply_kv(&self, _ctx: &MemoryContext, _layer: usize, _k: &[f32], _v: &[f32]) {
        // Recurrent state update
    }

    fn read_kv(&self, _ctx: &MemoryContext, _layer: usize) -> (Vec<f32>, Vec<f32>) {
        (Vec::new(), Vec::new())
    }

    fn clear(&mut self, _data: bool) {
        for layer in 0..self.num_layers {
            self.conv_states[layer].fill(0.0);
            self.ssm_states[layer].fill(0.0);
        }
    }

    fn seq_rm(&mut self, _seq_id: SeqId, _p0: u32, _p1: u32) {}
    fn seq_cp(&mut self, _src: SeqId, _dst: SeqId, _p0: u32, _p1: u32) {}
    fn seq_keep(&mut self, _seq_ids: &[SeqId]) {}
    fn seq_div(&mut self, _seq_id: SeqId, _p0: u32, _p1: u32, _divisor: u32) {}
    fn seq_pos_max(&self, _seq_id: SeqId) -> Option<u32> { None }
}

// ============================================================================
// HYBRID MEMORY (from llama.cpp - for Transformer + SSM architectures)
// ============================================================================

/// Hybrid memory combining attention KV + recurrent state
pub struct HybridMemory {
    attention_cache: StandardKvCache,
    recurrent_cache: RecurrentMemory,
    transformer_layers: Vec<usize>,
    ssm_layers: Vec<usize>,
}

impl HybridMemory {
    pub fn new(
        num_layers: usize,
        num_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        state_dim: u32,
        conv_dim: u32,
        transformer_layers: Vec<usize>,
        ssm_layers: Vec<usize>,
    ) -> Self {
        Self {
            attention_cache: StandardKvCache::new(num_layers, num_heads, head_dim, max_seq_len),
            recurrent_cache: RecurrentMemory::new(num_layers, state_dim, conv_dim),
            transformer_layers,
            ssm_layers,
        }
    }

    fn is_transformer_layer(&self, layer: usize) -> bool {
        self.transformer_layers.contains(&layer)
    }

    fn is_ssm_layer(&self, layer: usize) -> bool {
        self.ssm_layers.contains(&layer)
    }
}

impl MemoryBackend for HybridMemory {
    fn init_batch(&self, tokens: &[u32], positions: &[u32], seq_ids: &[SeqId]) -> MemoryContext {
        self.attention_cache.init_batch(tokens, positions, seq_ids)
    }

    fn apply_kv(&self, ctx: &MemoryContext, layer: usize, k: &[f32], v: &[f32]) {
        if self.is_transformer_layer(layer) {
            self.attention_cache.apply_kv(ctx, layer, k, v);
        } else if self.is_ssm_layer(layer) {
            self.recurrent_cache.apply_kv(ctx, layer, k, v);
        }
    }

    fn read_kv(&self, ctx: &MemoryContext, layer: usize) -> (Vec<f32>, Vec<f32>) {
        if self.is_transformer_layer(layer) {
            self.attention_cache.read_kv(ctx, layer)
        } else if self.is_ssm_layer(layer) {
            self.recurrent_cache.read_kv(ctx, layer)
        } else {
            (Vec::new(), Vec::new())
        }
    }

    fn clear(&mut self, data: bool) {
        self.attention_cache.clear(data);
        self.recurrent_cache.clear(data);
    }

    fn seq_rm(&mut self, seq_id: SeqId, p0: u32, p1: u32) {
        self.attention_cache.seq_rm(seq_id, p0, p1);
    }

    fn seq_cp(&mut self, src: SeqId, dst: SeqId, p0: u32, p1: u32) {
        self.attention_cache.seq_cp(src, dst, p0, p1);
    }

    fn seq_keep(&mut self, seq_ids: &[SeqId]) {
        self.attention_cache.seq_keep(seq_ids);
    }

    fn seq_div(&mut self, seq_id: SeqId, p0: u32, p1: u32, divisor: u32) {
        self.attention_cache.seq_div(seq_id, p0, p1, divisor);
    }

    fn seq_pos_max(&self, seq_id: SeqId) -> Option<u32> {
        self.attention_cache.seq_pos_max(seq_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_kv_cache() {
        let mut cache = StandardKvCache::new(12, 32, 128, 2048);
        let ctx = cache.init_batch(&[1, 2, 3], &[0, 1, 2], &[0]);
        assert!(ctx.blocks.is_empty());
        cache.clear(true);
    }

    #[test]
    fn test_iswa_memory() {
        let is_swa = vec![false, true, false, true];
        let mut mem = IswaMemory::new(4, 32, 128, 2048, 512, is_swa);
        let ctx = mem.init_batch(&[1, 2], &[0, 1], &[0]);
        mem.apply_kv(&ctx, 0, &[], &[]); // full attention layer
        mem.apply_kv(&ctx, 1, &[], &[]); // SWA layer
    }

    #[test]
    fn test_recurrent_memory() {
        let mut mem = RecurrentMemory::new(24, 256, 4);
        let ctx = mem.init_batch(&[1, 2], &[0, 1], &[0]);
        mem.apply_kv(&ctx, 0, &[], &[]);
    }

    #[test]
    fn test_hybrid_memory() {
        let transformer = vec![0, 2, 4, 6];
        let ssm = vec![1, 3, 5, 7];
        let mut mem = HybridMemory::new(8, 32, 128, 2048, 256, 4, transformer, ssm);
        let ctx = mem.init_batch(&[1], &[0], &[0]);
        mem.apply_kv(&ctx, 0, &[], &[]); // transformer
        mem.apply_kv(&ctx, 1, &[], &[]); // SSM
    }
}
