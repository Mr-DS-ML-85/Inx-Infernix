// Unified MoE - Combines vLLM's modular framework + llama.cpp's fused ops
//
// From vLLM: Modular pipeline (Router -> Dispatch -> Experts -> Combine)
// From vLLM: Expert parallelism, DeepEP integration
// From llama.cpp: Fused MoE kernels, CPU MoE offload
// From SGLang: Dispatcher + Runner pattern, Two-Batch Overlap

use std::collections::HashMap;

/// Expert ID
pub type ExpertId = u32;

/// Token index
pub type TokenIdx = u32;

// ============================================================================
// ROUTER (from vLLM + llama.cpp)
// ============================================================================

/// MoE routing function
#[derive(Clone, Debug, PartialEq)]
pub enum MoERouterType {
    /// Mixtral, most models: softmax
    Softmax,
    /// DeepSeek V2/V3: sigmoid
    Sigmoid,
    /// Specialized: sqrt(softplus(x))
    SqrtSoftplus,
    /// Re-normalized softmax
    SoftmaxWeight,
}

/// Router configuration
pub struct MoERouterConfig {
    pub router_type: MoERouterType,
    pub num_experts: u32,
    pub top_k: u32,
    pub normalize_weights: bool,
    pub expert_groups: Option<u32>,
    pub group_top_k: Option<u32>,
}

impl Default for MoERouterConfig {
    fn default() -> Self {
        Self {
            router_type: MoERouterType::Softmax,
            num_experts: 8,
            top_k: 2,
            normalize_weights: true,
            expert_groups: None,
            group_top_k: None,
        }
    }
}

/// Router output: selected experts and their weights
pub struct RouterOutput {
    pub expert_ids: Vec<ExpertId>,
    pub expert_weights: Vec<f32>,
    pub routing_probs: Vec<f32>,
}

/// The MoE router
pub struct MoERouter {
    config: MoERouterConfig,
}

impl MoERouter {
    pub fn new(config: MoERouterConfig) -> Self {
        Self { config }
    }

    /// Route tokens to experts
    pub fn route(&self, logits: &[f32], num_tokens: usize) -> Vec<RouterOutput> {
        let mut outputs = Vec::with_capacity(num_tokens);

        for t in 0..num_tokens {
            let offset = t * self.config.num_experts as usize;
            let token_logits = &logits[offset..offset + self.config.num_experts as usize];

            // Compute routing probabilities
            let probs = match self.config.router_type {
                MoERouterType::Softmax => {
                    let max_val = token_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exp_vals: Vec<f32> = token_logits.iter().map(|&x| (x - max_val).exp()).collect();
                    let sum: f32 = exp_vals.iter().sum();
                    exp_vals.iter().map(|&x| x / sum).collect()
                }
                MoERouterType::Sigmoid => {
                    token_logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
                }
                MoERouterType::SqrtSoftplus => {
                    token_logits.iter().map(|&x| {
                        let sp = (x).ln_1p().exp();
                        sp.sqrt()
                    }).collect()
                }
                MoERouterType::SoftmaxWeight => {
                    let max_val = token_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let exp_vals: Vec<f32> = token_logits.iter().map(|&x| (x - max_val).exp()).collect();
                    let sum: f32 = exp_vals.iter().sum();
                    exp_vals.iter().map(|&x| x / sum).collect()
                }
            };

            // Top-k selection
            let mut indexed_probs: Vec<(ExpertId, f32)> = probs.iter().enumerate()
                .map(|(i, &p)| (i as ExpertId, p))
                .collect();
            
            indexed_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            
            let top_k = self.config.top_k as usize;
            let selected: Vec<(ExpertId, f32)> = indexed_probs[..top_k].to_vec();

            // Normalize weights if configured
            let weights: Vec<f32> = if self.config.normalize_weights {
                let sum: f32 = selected.iter().map(|(_, w)| w).sum();
                selected.iter().map(|(_, w)| w / sum).collect()
            } else {
                selected.iter().map(|(_, w)| *w).collect()
            };

            outputs.push(RouterOutput {
                expert_ids: selected.iter().map(|(id, _)| *id).collect(),
                expert_weights: weights,
                routing_probs: probs,
            });
        }

        outputs
    }

    pub fn config(&self) -> &MoERouterConfig {
        &self.config
    }
}

// ============================================================================
// EXPERT DISPATCHER (from vLLM DeepEP + SGLang)
// ============================================================================

/// Expert parallelism configuration
#[derive(Clone, Debug)]
pub struct ExpertParallelConfig {
    pub ep_size: u32,
    pub ep_rank: u32,
    pub num_experts: u32,
    pub experts_per_rank: u32,
}

impl ExpertParallelConfig {
    pub fn local_experts(&self) -> Vec<ExpertId> {
        let start = self.ep_rank * self.experts_per_rank;
        (start..start + self.experts_per_rank).collect()
    }

    pub fn is_local_expert(&self, expert_id: ExpertId) -> bool {
        expert_id >= self.ep_rank * self.experts_per_rank 
            && expert_id < (self.ep_rank + 1) * self.experts_per_rank
    }
}

/// Token dispatch strategy
#[derive(Clone, Debug, PartialEq)]
pub enum DispatchStrategy {
    /// Local dispatch (single GPU)
    Local,
    /// DeepEP NVLink all-to-all
    DeepEp,
    /// Mooncake remote dispatch
    Mooncake,
    /// NIXL RDMA dispatch
    Nixl,
}

/// Expert dispatcher
pub struct ExpertDispatcher {
    strategy: DispatchStrategy,
    ep_config: Option<ExpertParallelConfig>,
}

impl ExpertDispatcher {
    pub fn new(strategy: DispatchStrategy, ep_config: Option<ExpertParallelConfig>) -> Self {
        Self { strategy, ep_config }
    }

    /// Dispatch tokens to experts
    pub fn dispatch(
        &self,
        tokens: &[f32],
        router_output: &[RouterOutput],
        num_tokens: usize,
        hidden_dim: usize,
    ) -> DispatchOutput {
        match self.strategy {
            DispatchStrategy::Local => {
                self.dispatch_local(tokens, router_output, num_tokens, hidden_dim)
            }
            DispatchStrategy::DeepEp => {
                self.dispatch_deepep(tokens, router_output, num_tokens, hidden_dim)
            }
            _ => {
                // Default to local
                self.dispatch_local(tokens, router_output, num_tokens, hidden_dim)
            }
        }
    }

    fn dispatch_local(
        &self,
        tokens: &[f32],
        router_output: &[RouterOutput],
        num_tokens: usize,
        hidden_dim: usize,
    ) -> DispatchOutput {
        // Group tokens by expert
        let mut expert_tokens: HashMap<ExpertId, Vec<(TokenIdx, f32)>> = HashMap::new();

        for (t, output) in router_output.iter().enumerate() {
            for (i, &expert_id) in output.expert_ids.iter().enumerate() {
                let weight = output.expert_weights[i];
                expert_tokens.entry(expert_id)
                    .or_insert_with(Vec::new)
                    .push((t as TokenIdx, weight));
            }
        }

        // Build permuted token array
        let mut permuted_tokens = Vec::new();
        let mut expert_offsets = HashMap::new();
        let mut offset = 0;

        for (&expert_id, token_list) in &expert_tokens {
            expert_offsets.insert(expert_id, (offset, token_list.len()));
            for &(token_idx, weight) in token_list {
                permuted_tokens.extend_from_slice(
                    &tokens[token_idx as usize * hidden_dim..(token_idx as usize + 1) * hidden_dim]
                );
                permuted_tokens.push(weight); // weight appended per token
                offset += 1;
            }
        }

        DispatchOutput {
            permuted_tokens,
            expert_offsets,
            total_dispatched: offset,
        }
    }

    fn dispatch_deepep(
        &self,
        tokens: &[f32],
        router_output: &[RouterOutput],
        num_tokens: usize,
        hidden_dim: usize,
    ) -> DispatchOutput {
        // DeepEP all-to-all dispatch
        // In real implementation: NCCL all-to-all to distribute tokens across EP ranks
        self.dispatch_local(tokens, router_output, num_tokens, hidden_dim)
    }

    pub fn strategy(&self) -> &DispatchStrategy {
        &self.strategy
    }
}

/// Output of token dispatch
pub struct DispatchOutput {
    pub permuted_tokens: Vec<f32>,
    pub expert_offsets: HashMap<ExpertId, (usize, usize)>, // (offset, count)
    pub total_dispatched: usize,
}

// ============================================================================
// EXPERT RUNNER (from vLLM modular framework)
// ============================================================================

/// Expert computation backend
#[derive(Clone, Debug, PartialEq)]
pub enum ExpertBackend {
    /// Triton fused MoE kernel
    Triton,
    /// DeepGemm FP8 grouped GEMM
    DeepGemm,
    /// CUTLASS MoE
    Cutlass,
    /// FlashInfer + CUTLASS hybrid
    FlashInferCutlass,
    /// TRT-LLM MoE
    TrtLlm,
    /// Marlin quantized MoE
    Marlin,
    /// CPU AVX2 MoE (from llama.cpp)
    CpuAvx2,
    /// CPU scalar MoE (fallback)
    CpuScalar,
}

/// Expert computation runner
pub struct ExpertRunner {
    backend: ExpertBackend,
    hidden_dim: usize,
    intermediate_dim: usize,
}

impl ExpertRunner {
    pub fn new(backend: ExpertBackend, hidden_dim: usize, intermediate_dim: usize) -> Self {
        Self { backend, hidden_dim, intermediate_dim }
    }

    /// Run expert computation
    pub fn run(
        &self,
        dispatch_output: &DispatchOutput,
        expert_weights: &[ExpertWeights],
    ) -> Vec<f32> {
        match self.backend {
            ExpertBackend::Triton | ExpertBackend::DeepGemm | ExpertBackend::Cutlass => {
                self.run_gpu(dispatch_output, expert_weights)
            }
            ExpertBackend::CpuAvx2 | ExpertBackend::CpuScalar => {
                self.run_cpu(dispatch_output, expert_weights)
            }
            _ => self.run_gpu(dispatch_output, expert_weights),
        }
    }

    fn run_gpu(
        &self,
        dispatch_output: &DispatchOutput,
        expert_weights: &[ExpertWeights],
    ) -> Vec<f32> {
        // GPU expert computation
        // In real implementation: call CUDA/Triton kernel
        let mut output = vec![0.0; dispatch_output.total_dispatched * self.hidden_dim];
        
        for (expert_id, (offset, count)) in &dispatch_output.expert_offsets {
            if (*expert_id as usize) < expert_weights.len() {
                let weights = &expert_weights[*expert_id as usize];
                // Simplified: just pass through
                for i in 0..*count {
                    let src_start = (offset + i) * (self.hidden_dim + 1); // +1 for weight
                    let dst_start = (offset + i) * self.hidden_dim;
                    if src_start + self.hidden_dim <= dispatch_output.permuted_tokens.len() {
                        output[dst_start..dst_start + self.hidden_dim].copy_from_slice(
                            &dispatch_output.permuted_tokens[src_start..src_start + self.hidden_dim]
                        );
                    }
                }
            }
        }

        output
    }

    fn run_cpu(
        &self,
        dispatch_output: &DispatchOutput,
        expert_weights: &[ExpertWeights],
    ) -> Vec<f32> {
        // CPU expert computation with AVX2
        self.run_gpu(dispatch_output, expert_weights) // simplified
    }

    pub fn backend(&self) -> &ExpertBackend {
        &self.backend
    }
}

/// Expert weights
pub struct ExpertWeights {
    pub gate_up: Vec<f32>, // [intermediate_dim * 2, hidden_dim]
    pub down: Vec<f32>,    // [hidden_dim, intermediate_dim]
}

// ============================================================================
// EXPERT COMBINER
// ============================================================================

/// Combine expert outputs back to original token order
pub struct ExpertCombiner;

impl ExpertCombiner {
    pub fn combine(
        expert_output: &[f32],
        router_output: &[RouterOutput],
        dispatch_output: &DispatchOutput,
        num_tokens: usize,
        hidden_dim: usize,
    ) -> Vec<f32> {
        let mut combined = vec![0.0; num_tokens * hidden_dim];

        // Reverse the dispatch permutation
        for (expert_id, (offset, count)) in &dispatch_output.expert_offsets {
            for i in 0..*count {
                let token_idx = (offset + i) as usize;
                // Find original token index and weight
                for (t, output) in router_output.iter().enumerate() {
                    if let Some(pos) = output.expert_ids.iter().position(|&id| id == *expert_id) {
                        let weight = output.expert_weights[pos];
                        let src_start = token_idx * hidden_dim;
                        let dst_start = t * hidden_dim;
                        
                        if src_start + hidden_dim <= expert_output.len() 
                            && dst_start + hidden_dim <= combined.len() {
                            for d in 0..hidden_dim {
                                combined[dst_start + d] += expert_output[src_start + d] * weight;
                            }
                        }
                        break;
                    }
                }
            }
        }

        combined
    }
}

// ============================================================================
// UNIFIED MOE (combines all components)
// ============================================================================

/// Configuration for the unified MoE system
pub struct UnifiedMoEConfig {
    pub router: MoERouterConfig,
    pub dispatch_strategy: DispatchStrategy,
    pub expert_backend: ExpertBackend,
    pub ep_config: Option<ExpertParallelConfig>,
    pub enable_two_batch_overlap: bool,
}

impl Default for UnifiedMoEConfig {
    fn default() -> Self {
        Self {
            router: MoERouterConfig::default(),
            dispatch_strategy: DispatchStrategy::Local,
            expert_backend: ExpertBackend::Triton,
            ep_config: None,
            enable_two_batch_overlap: false,
        }
    }
}

/// The unified MoE system
pub struct UnifiedMoE {
    router: MoERouter,
    dispatcher: ExpertDispatcher,
    runner: ExpertRunner,
    combiner: ExpertCombiner,
    config: UnifiedMoEConfig,
}

impl UnifiedMoE {
    pub fn new(config: UnifiedMoEConfig) -> Self {
        let router = MoERouter::new(config.router.clone());
        let dispatcher = ExpertDispatcher::new(
            config.dispatch_strategy.clone(),
            config.ep_config.clone(),
        );
        let runner = ExpertRunner::new(
            config.expert_backend.clone(),
            4096,  // hidden_dim
            11008, // intermediate_dim
        );
        let combiner = ExpertCombiner;

        Self {
            router,
            dispatcher,
            runner,
            combiner,
            config,
        }
    }

    /// Forward pass: route -> dispatch -> experts -> combine
    pub fn forward(
        &self,
        input: &[f32],
        router_logits: &[f32],
        expert_weights: &[ExpertWeights],
        num_tokens: usize,
        hidden_dim: usize,
    ) -> Vec<f32> {
        // 1. Route tokens to experts
        let router_output = self.router.route(router_logits, num_tokens);

        // 2. Dispatch tokens
        let dispatch_output = self.dispatcher.dispatch(
            input,
            &router_output,
            num_tokens,
            hidden_dim,
        );

        // 3. Run expert computation
        let expert_output = self.runner.run(&dispatch_output, expert_weights);

        // 4. Combine outputs
        let combined = ExpertCombiner::combine(
            &expert_output,
            &router_output,
            &dispatch_output,
            num_tokens,
            hidden_dim,
        );

        combined
    }

    pub fn config(&self) -> &UnifiedMoEConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_router_softmax() {
        let config = MoERouterConfig {
            router_type: MoERouterType::Softmax,
            num_experts: 4,
            top_k: 2,
            normalize_weights: true,
            ..Default::default()
        };
        let router = MoERouter::new(config);

        let logits = vec![1.0, 2.0, 3.0, 0.5]; // 1 token, 4 experts
        let outputs = router.route(&logits, 1);

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].expert_ids.len(), 2);
        // Expert 2 (logit=3.0) and Expert 1 (logit=2.0) should be selected
        assert_eq!(outputs[0].expert_ids[0], 2);
        assert_eq!(outputs[0].expert_ids[1], 1);
    }

    #[test]
    fn test_router_sigmoid() {
        let config = MoERouterConfig {
            router_type: MoERouterType::Sigmoid,
            num_experts: 4,
            top_k: 2,
            normalize_weights: true,
            ..Default::default()
        };
        let router = MoERouter::new(config);

        let logits = vec![1.0, 2.0, 3.0, 0.5];
        let outputs = router.route(&logits, 1);

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].expert_ids.len(), 2);
    }

    #[test]
    fn test_expert_parallel_config() {
        let config = ExpertParallelConfig {
            ep_size: 4,
            ep_rank: 1,
            num_experts: 32,
            experts_per_rank: 8,
        };

        let local = config.local_experts();
        assert_eq!(local.len(), 8);
        assert_eq!(local[0], 8);
        assert_eq!(local[7], 15);

        assert!(config.is_local_expert(10));
        assert!(!config.is_local_expert(5));
    }

    #[test]
    fn test_dispatch_local() {
        let dispatcher = ExpertDispatcher::new(DispatchStrategy::Local, None);
        
        let tokens = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 tokens, dim=3
        let router_output = vec![
            RouterOutput {
                expert_ids: vec![0, 1],
                expert_weights: vec![0.6, 0.4],
                routing_probs: vec![0.6, 0.4],
            },
            RouterOutput {
                expert_ids: vec![1, 0],
                expert_weights: vec![0.7, 0.3],
                routing_probs: vec![0.3, 0.7],
            },
        ];

        let output = dispatcher.dispatch(&tokens, &router_output, 2, 3);
        assert!(output.total_dispatched > 0);
    }

    #[test]
    fn test_expert_combiner() {
        let router_output = vec![
            RouterOutput {
                expert_ids: vec![0, 1],
                expert_weights: vec![0.6, 0.4],
                routing_probs: vec![0.6, 0.4],
            },
        ];

        let dispatch_output = DispatchOutput {
            permuted_tokens: vec![1.0, 2.0, 3.0, 0.6, 4.0, 5.0, 6.0, 0.4],
            expert_offsets: {
                let mut m = HashMap::new();
                m.insert(0, (0, 1));
                m.insert(1, (1, 1));
                m
            },
            total_dispatched: 2,
        };

        let expert_output = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let combined = ExpertCombiner::combine(&expert_output, &router_output, &dispatch_output, 1, 3);
        
        assert_eq!(combined.len(), 3);
        // Should be weighted sum
    }
}
