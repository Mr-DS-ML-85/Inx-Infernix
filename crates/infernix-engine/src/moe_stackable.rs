//! MoE Stackable — Sparsity-aware KV cache compression for Mixture-of-Experts models.
//!
//! Core insight: In sparse MoE models (e.g., DeepSeek-V3 with 256 experts, 8 active per token),
//! most expert KV cache entries are wasted. MoE Stackable:
//!
//! 1. Tracks routing decisions — which experts are active per token per layer
//! 2. Only stores KV cache for active experts — skip inactive expert KV entries
//! 3. Caches shared experts separately — DeepSeek has shared experts always active
//! 4. Stacks TurboQuant on top — compress remaining active expert KV to 3-4 bits
//!
//! Combined compression: 32x sparsity * 4.6x TurboQuant = ~144x for DeepSeek-V3.

use std::collections::{HashMap, HashSet};

use crate::turboquant::TurboQuantCompressor;

/// Expert routing decision for a single token at a single layer.
#[derive(Debug, Clone)]
pub struct ExpertRoute {
    /// Active expert indices for this token (e.g., [3, 17, 42, ...])
    pub active_experts: Vec<usize>,
    /// Per-expert routing weights (softmax over active experts)
    pub expert_weights: Vec<f32>,
}

/// Per-layer expert routing table for a sequence.
#[derive(Debug, Clone)]
pub struct LayerRouting {
    /// Token index -> expert routing decision
    pub token_routes: HashMap<usize, ExpertRoute>,
}

/// Compressed KV cache entry for a single expert at a single layer.
#[derive(Debug, Clone)]
pub struct ExpertKvEntry {
    /// Expert index
    pub expert_id: usize,
    /// Compressed K cache (TurboQuant packed)
    pub k_compressed: Vec<u8>,
    /// Compressed V cache (TurboQuant packed)
    pub v_compressed: Vec<u8>,
    /// Number of tokens cached for this expert
    pub num_tokens: usize,
    /// Original f32 length before compression
    pub original_len: usize,
}

/// Shared expert KV cache (always active, not compressed per-expert).
#[derive(Debug, Clone)]
pub struct SharedExpertKv {
    /// K cache for shared experts (f32, not per-expert compressed)
    pub k_cache: Vec<f32>,
    /// V cache for shared experts
    pub v_cache: Vec<f32>,
    /// Number of tokens cached
    pub num_tokens: usize,
}

/// MoE Stackable KV cache — the core data structure.
///
/// Instead of storing KV for ALL experts (wasteful for sparse models),
/// we only store KV for the experts that were actually activated.
pub struct MoeStackableCache {
    /// Number of total experts in the model
    pub num_experts: usize,
    /// Number of active experts per token (top-k routing)
    pub num_active_experts: usize,
    /// Number of shared experts (always active, DeepSeek-V3 has 1-2)
    pub num_shared_experts: usize,
    /// Number of layers
    pub num_layers: usize,
    /// KV heads per layer
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// TurboQuant compressor for expert KV
    compressor: TurboQuantCompressor,
    /// Per-layer expert KV cache: [layer_id][expert_id] -> ExpertKvEntry
    expert_kv: Vec<HashMap<usize, ExpertKvEntry>>,
    /// Per-layer shared expert KV cache
    shared_kv: Vec<SharedExpertKv>,
    /// Per-layer routing tables: [layer_id] -> LayerRouting
    routing_tables: Vec<LayerRouting>,
    /// Total compressed bytes
    compressed_bytes: usize,
    /// Total uncompressed bytes (what it would be without MoE Stackable)
    uncompressed_bytes: usize,
}

impl MoeStackableCache {
    pub fn new(
        num_experts: usize,
        num_active_experts: usize,
        num_shared_experts: usize,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        turboquant_bits: usize,
    ) -> Self {
        let compressor = TurboQuantCompressor::new(turboquant_bits);

        let expert_kv = (0..num_layers)
            .map(|_| HashMap::new())
            .collect();

        let shared_kv = (0..num_layers)
            .map(|_| SharedExpertKv {
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                num_tokens: 0,
            })
            .collect();

        let routing_tables = (0..num_layers)
            .map(|_| LayerRouting {
                token_routes: HashMap::new(),
            })
            .collect();

        Self {
            num_experts,
            num_active_experts,
            num_shared_experts,
            num_layers,
            num_kv_heads,
            head_dim,
            compressor,
            expert_kv,
            shared_kv,
            routing_tables,
            compressed_bytes: 0,
            uncompressed_bytes: 0,
        }
    }

    /// Record which experts were activated for a token at a layer.
    /// This is called during the forward pass when the router makes its decision.
    pub fn record_routing(
        &mut self,
        layer: usize,
        token_idx: usize,
        active_experts: Vec<usize>,
        expert_weights: Vec<f32>,
    ) {
        debug_assert!(layer < self.num_layers);
        debug_assert!(active_experts.len() == self.num_active_experts);

        self.routing_tables[layer].token_routes.insert(
            token_idx,
            ExpertRoute { active_experts, expert_weights },
        );
    }

    /// Cache KV for a token at a layer, storing only for active experts.
    ///
    /// `k_data` and `v_data` are the full KV projections: [num_experts, num_kv_heads * head_dim]
    /// For non-MoE attention layers (shared), pass `is_shared=true`.
    pub fn cache_token_kv(
        &mut self,
        layer: usize,
        token_idx: usize,
        k_data: &[f32],
        v_data: &[f32],
        is_shared: bool,
    ) {
        debug_assert!(layer < self.num_layers);

        if is_shared {
            // Shared expert KV — store uncompressed (always needed)
            let shared = &mut self.shared_kv[layer];
            shared.k_cache.extend_from_slice(k_data);
            shared.v_cache.extend_from_slice(v_data);
            shared.num_tokens += 1;
            return;
        }

        // Get routing for this token
        let route = match self.routing_tables[layer].token_routes.get(&token_idx) {
            Some(r) => r.clone(),
            None => return, // No routing info — skip
        };

        let expert_dim = self.num_kv_heads * self.head_dim;

        // Only cache KV for active experts
        for &expert_id in &route.active_experts {
            let expert_start = expert_id * expert_dim;
            let expert_end = expert_start + expert_dim;

            if expert_end > k_data.len() {
                continue; // Bounds check
            }

            let k_expert = &k_data[expert_start..expert_end];
            let v_expert = &v_data[expert_start..expert_end];

            // Compress with TurboQuant
            let k_compressed = self.compressor.compress(k_expert);
            let v_compressed = self.compressor.compress(v_expert);

            let entry = self.expert_kv[layer]
                .entry(expert_id)
                .or_insert_with(|| ExpertKvEntry {
                    expert_id,
                    k_compressed: Vec::new(),
                    v_compressed: Vec::new(),
                    num_tokens: 0,
                    original_len: 0,
                });

            entry.k_compressed.extend_from_slice(&k_compressed);
            entry.v_compressed.extend_from_slice(&v_compressed);
            entry.num_tokens += 1;
            entry.original_len += expert_dim * 2; // K + V in f32

            self.compressed_bytes += k_compressed.len() + v_compressed.len();
        }

        // Track what uncompressed would have been (all experts)
        self.uncompressed_bytes += self.num_experts * expert_dim * 2 * 4; // f32
    }

    /// Retrieve KV for a specific expert at a layer, decompressing on the fly.
    pub fn get_expert_kv(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let entry = self.expert_kv[layer].get(&expert_id)?;
        let expert_dim = self.num_kv_heads * self.head_dim;

        let k = self.compressor.decompress(&entry.k_compressed, entry.num_tokens * expert_dim);
        let v = self.compressor.decompress(&entry.v_compressed, entry.num_tokens * expert_dim);

        Some((k, v))
    }

    /// Get shared expert KV for a layer.
    pub fn get_shared_kv(&self, layer: usize) -> Option<(&[f32], &[f32])> {
        let shared = &self.shared_kv[layer];
        if shared.num_tokens == 0 {
            return None;
        }
        Some((&shared.k_cache, &shared.v_cache))
    }

    /// Get the routing decision for a token at a layer.
    pub fn get_routing(&self, layer: usize, token_idx: usize) -> Option<&ExpertRoute> {
        self.routing_tables[layer].token_routes.get(&token_idx)
    }

    /// Get the set of active experts at a layer (union across all tokens).
    pub fn active_experts_at_layer(&self, layer: usize) -> HashSet<usize> {
        let mut active = HashSet::new();
        for route in self.routing_tables[layer].token_routes.values() {
            for &eid in &route.active_experts {
                active.insert(eid);
            }
        }
        active
    }

    /// Get compression ratio achieved so far.
    pub fn compression_ratio(&self) -> f64 {
        if self.uncompressed_bytes == 0 {
            return 1.0;
        }
        self.uncompressed_bytes as f64 / self.compressed_bytes.max(1) as f64
    }

    /// Get sparsity ratio (how many experts are actually cached vs total).
    pub fn sparsity_ratio(&self) -> f64 {
        let total_expert_entries: usize = self.expert_kv.iter()
            .map(|layer| layer.len())
            .sum();
        let max_possible = self.num_layers * self.num_experts;
        if max_possible == 0 {
            return 1.0;
        }
        1.0 - (total_expert_entries as f64 / max_possible as f64)
    }

    /// Summary statistics.
    pub fn stats(&self) -> MoeStackableStats {
        let total_expert_entries: usize = self.expert_kv.iter()
            .map(|layer| layer.len())
            .sum();
        let total_cached_tokens: usize = self.expert_kv.iter()
            .flat_map(|layer| layer.values())
            .map(|entry| entry.num_tokens)
            .sum();

        MoeStackableStats {
            num_experts: self.num_experts,
            num_active_experts: self.num_active_experts,
            total_expert_entries,
            total_cached_tokens,
            compressed_bytes: self.compressed_bytes,
            uncompressed_bytes: self.uncompressed_bytes,
            compression_ratio: self.compression_ratio(),
            sparsity_ratio: self.sparsity_ratio(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MoeStackableStats {
    pub num_experts: usize,
    pub num_active_experts: usize,
    pub total_expert_entries: usize,
    pub total_cached_tokens: usize,
    pub compressed_bytes: usize,
    pub uncompressed_bytes: usize,
    pub compression_ratio: f64,
    pub sparsity_ratio: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_moe_stackable_basic() {
        // Simulate DeepSeek-V3: 256 experts, 8 active, 1 shared
        let mut cache = MoeStackableCache::new(
            256,  // num_experts
            8,    // num_active_experts
            1,    // num_shared_experts
            2,    // num_layers
            8,    // num_kv_heads
            128,  // head_dim
            4,    // turboquant_bits
        );

        // Record routing for token 0 at layer 0
        cache.record_routing(0, 0, vec![3, 17, 42, 100, 128, 200, 210, 255], vec![0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06]);

        // Cache KV for token 0 at layer 0
        let expert_dim = 8 * 128; // num_kv_heads * head_dim
        let k_data = vec![0.5f32; 256 * expert_dim]; // 256 experts
        let v_data = vec![0.3f32; 256 * expert_dim];

        cache.cache_token_kv(0, 0, &k_data, &v_data, false);

        // Check: only 8 experts should be cached, not 256
        let active = cache.active_experts_at_layer(0);
        assert_eq!(active.len(), 8);
        assert!(active.contains(&3));
        assert!(active.contains(&255));
        assert!(active.contains(&100));
        assert!(!active.contains(&0));
        assert!(!active.contains(&1));

        // Check sparsity
        let stats = cache.stats();
        assert!(stats.sparsity_ratio > 0.9); // Should be ~97% sparse (248/256 unused)
        assert!(stats.compression_ratio > 1.0); // Should have some compression

        // Decompress and verify
        let (k, v) = cache.get_expert_kv(0, 3).unwrap();
        assert_eq!(k.len(), expert_dim);
        assert_eq!(v.len(), expert_dim);
        // Values should be approximately 0.5 and 0.3 (TurboQuant is lossy)
        let k_avg: f32 = k.iter().sum::<f32>() / k.len() as f32;
        let v_avg: f32 = v.iter().sum::<f32>() / v.len() as f32;
        assert!((k_avg - 0.5).abs() < 0.3); // Loose check due to quantization
        assert!((v_avg - 0.3).abs() < 0.3);
    }

    #[test]
    fn test_shared_expert_kv() {
        let mut cache = MoeStackableCache::new(128, 4, 2, 1, 4, 64, 4);

        let expert_dim = 4 * 64;
        let k_data = vec![1.0f32; expert_dim];
        let v_data = vec![2.0f32; expert_dim];

        cache.cache_token_kv(0, 0, &k_data, &v_data, true);

        let (k, v) = cache.get_shared_kv(0).unwrap();
        assert_eq!(k.len(), expert_dim);
        assert_eq!(v.len(), expert_dim);
    }
}
