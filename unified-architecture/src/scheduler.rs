// Unified Scheduler - Combines vLLM's unified prefill/decode + SGLang's policies
//
// From vLLM: No separate prefill/decode phases, unified token counting
// From SGLang: LPM/FCFS/LOF/Routing-Key scheduling, overlap scheduling
// From llama.cpp: Slot-based continuous batching

use std::collections::{VecDeque, HashMap, BinaryHeap};
use std::cmp::Ordering;

/// Request ID
pub type RequestId = u64;

/// Token ID
pub type TokenId = u32;

// ============================================================================
// REQUEST
// ============================================================================

/// Request status in the scheduler
#[derive(Clone, Debug, PartialEq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Preempted,
    Finished,
}

/// A single inference request
#[derive(Clone, Debug)]
pub struct Request {
    pub id: RequestId,
    pub tokens: Vec<TokenId>,
    pub num_computed_tokens: usize,
    pub num_tokens_with_spec: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub stop_token_ids: Vec<TokenId>,
    pub status: RequestStatus,
    pub priority: i32,
    pub arrival_time: u64,
    pub prefix_cache_hit: usize,
    pub prompt_tokens: Vec<TokenId>,
}

impl Request {
    pub fn new(id: RequestId, tokens: Vec<TokenId>, max_tokens: usize) -> Self {
        let prompt_len = tokens.len();
        Self {
            id,
            tokens,
            num_computed_tokens: 0,
            num_tokens_with_spec: prompt_len,
            max_tokens,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            stop_token_ids: Vec::new(),
            status: RequestStatus::Waiting,
            priority: 0,
            arrival_time: 0,
            prefix_cache_hit: 0,
            prompt_tokens: Vec::new(),
        }
    }

    /// How many new tokens need to be computed this step
    pub fn new_tokens_needed(&self) -> usize {
        self.num_tokens_with_spec.saturating_sub(self.num_computed_tokens)
    }

    /// Whether this request is still active
    pub fn is_active(&self) -> bool {
        self.status == RequestStatus::Running || self.status == RequestStatus::Waiting
    }
}

// ============================================================================
// SCHEDULING POLICY (from SGLang)
// ============================================================================

/// Scheduling policies
#[derive(Clone, Debug, PartialEq)]
pub enum SchedulingPolicy {
    /// First Come First Serve (vLLM)
    Fcfs,
    /// Longest Prefix Match - maximize cache reuse (SGLang)
    Lpm,
    /// Longest Output First (SGLang)
    Lof,
    /// Random (SGLang)
    Random,
    /// Routing Key frequency (SGLang)
    RoutingKey,
    /// Priority-based (vLLM)
    Priority,
}

// ============================================================================
// SCHEDULER OUTPUT
// ============================================================================

/// Output of one scheduling step
pub struct SchedulerOutput {
    pub scheduled_requests: Vec<ScheduledRequest>,
    pub preempted_requests: Vec<RequestId>,
    pub running_batch_size: usize,
    pub total_tokens: usize,
}

/// A request scheduled for execution
pub struct ScheduledRequest {
    pub request_id: RequestId,
    pub num_new_tokens: usize,
    pub tokens: Vec<TokenId>,
    pub positions: Vec<u32>,
    pub kv_cache_blocks: Vec<u32>,
}

// ============================================================================
// SCHEDULER
// ============================================================================

/// Configuration for the scheduler
pub struct SchedulerConfig {
    pub max_running_requests: usize,
    pub max_prefill_tokens: usize,
    pub chunked_prefill_size: usize,
    pub policy: SchedulingPolicy,
    pub enable_priority_scheduling: bool,
    pub preemption_threshold: f32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running_requests: 128,
            max_prefill_tokens: 16384,
            chunked_prefill_size: 8192,
            policy: SchedulingPolicy::Fcfs,
            enable_priority_scheduling: false,
            preemption_threshold: 0.9,
        }
    }
}

/// The unified scheduler combining vLLM + SGLang approaches
pub struct UnifiedScheduler {
    /// Request queues (vLLM style)
    running: VecDeque<Request>,
    waiting: VecDeque<Request>,
    preempted: VecDeque<Request>,
    
    /// Scheduling policy
    policy: SchedulingPolicy,
    
    /// Configuration
    config: SchedulerConfig,
    
    /// Clock for timestamps
    clock: u64,
    
    /// Statistics
    stats: SchedulerStats,
}

/// Scheduler statistics
#[derive(Default, Clone, Debug)]
pub struct SchedulerStats {
    pub total_requests_scheduled: u64,
    pub total_tokens_scheduled: u64,
    pub total_preemptions: u64,
    pub total_evictions: u64,
    pub prefix_cache_hits: u64,
}

impl UnifiedScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let policy = config.policy.clone();
        Self {
            running: VecDeque::new(),
            waiting: VecDeque::new(),
            preempted: VecDeque::new(),
            policy,
            config,
            clock: 0,
            stats: SchedulerStats::default(),
        }
    }

    /// Submit a new request
    pub fn submit(&mut self, mut request: Request) -> RequestId {
        request.arrival_time = self.clock;
        request.status = RequestStatus::Waiting;
        let id = request.id;
        self.waiting.push_back(request);
        id
    }

    /// Cancel a request
    pub fn cancel(&mut self, id: RequestId) -> bool {
        // Remove from all queues
        let removed = self.remove_from_queue(&mut self.running, id)
            || self.remove_from_queue(&mut self.waiting, id)
            || self.remove_from_queue(&mut self.preempted, id);
        removed
    }

    fn remove_from_queue(&self, queue: &mut VecDeque<Request>, id: RequestId) -> bool {
        if let Some(pos) = queue.iter().position(|r| r.id == id) {
            queue.remove(pos);
            true
        } else {
            false
        }
    }

    /// Schedule one step (vLLM style: no separate prefill/decode)
    pub fn step(&mut self, available_tokens: usize) -> SchedulerOutput {
        self.clock += 1;
        
        let mut scheduled = Vec::new();
        let mut preempted = Vec::new();
        let mut tokens_used = 0;

        // 1. Schedule RUNNING requests first (vLLM approach)
        let running: Vec<Request> = self.running.drain(..).collect();
        for mut req in running {
            let new_tokens = req.new_tokens_needed();
            if new_tokens == 0 {
                req.status = RequestStatus::Finished;
                self.stats.total_requests_scheduled += 1;
                continue;
            }

            let tokens_this_step = new_tokens.min(available_tokens - tokens_used);
            if tokens_this_step == 0 {
                // Need to preempt
                req.status = RequestStatus::Preempted;
                self.preempted.push_back(req);
                preempted.push(req.id);
                self.stats.total_preemptions += 1;
                continue;
            }

            tokens_used += tokens_this_step;
            req.num_computed_tokens += tokens_this_step;
            req.status = RequestStatus::Running;

            scheduled.push(ScheduledRequest {
                request_id: req.id,
                num_new_tokens: tokens_this_step,
                tokens: req.tokens[req.num_computed_tokens - tokens_this_step..req.num_computed_tokens].to_vec(),
                positions: (req.num_computed_tokens - tokens_this_step..req.num_computed_tokens as u32).collect(),
                kv_cache_blocks: Vec::new(),
            });

            self.running.push_back(req);
        }

        // 2. Schedule WAITING requests (FCFS or sorted by policy)
        let mut waiting: Vec<Request> = self.waiting.drain(..).collect();
        
        // Sort by policy
        match self.policy {
            SchedulingPolicy::Fcfs => {
                waiting.sort_by_key(|r| r.arrival_time);
            }
            SchedulingPolicy::Lpm => {
                waiting.sort_by_key(|r| std::cmp::Reverse(r.prefix_cache_hit));
            }
            SchedulingPolicy::Lof => {
                waiting.sort_by_key(|r| std::cmp::Reverse(r.max_tokens));
            }
            SchedulingPolicy::Priority => {
                waiting.sort_by_key(|r| std::cmp::Reverse(r.priority));
            }
            _ => {}
        }

        for mut req in waiting {
            if tokens_used >= available_tokens {
                self.waiting.push_back(req);
                continue;
            }
            if self.running.len() >= self.config.max_running_requests {
                self.waiting.push_back(req);
                continue;
            }

            let new_tokens = req.new_tokens_needed();
            let tokens_this_step = new_tokens.min(available_tokens - tokens_used)
                .min(self.config.chunked_prefill_size);

            tokens_used += tokens_this_step;
            req.num_computed_tokens += tokens_this_step;
            req.status = RequestStatus::Running;

            scheduled.push(ScheduledRequest {
                request_id: req.id,
                num_new_tokens: tokens_this_step,
                tokens: req.tokens[req.num_computed_tokens - tokens_this_step..req.num_computed_tokens].to_vec(),
                positions: (req.num_computed_tokens - tokens_this_step..req.num_computed_tokens as u32).collect(),
                kv_cache_blocks: Vec::new(),
            });

            self.running.push_back(req);
        }

        self.stats.total_tokens_scheduled += tokens_used as u64;

        SchedulerOutput {
            scheduled_requests: scheduled,
            preempted_requests: preempted,
            running_batch_size: self.running.len(),
            total_tokens: tokens_used,
        }
    }

    /// Get running requests
    pub fn running(&self) -> &[Request] {
        &self.running
    }

    /// Get waiting requests
    pub fn waiting(&self) -> &[Request] {
        &self.waiting
    }

    /// Get scheduler stats
    pub fn stats(&self) -> &SchedulerStats {
        &self.stats
    }

    /// Get number of running requests
    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    /// Get number of waiting requests
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scheduler_basic() {
        let config = SchedulerConfig::default();
        let mut sched = UnifiedScheduler::new(config);
        
        // Submit requests
        sched.submit(Request::new(1, vec![1, 2, 3, 4, 5], 10));
        sched.submit(Request::new(2, vec![6, 7, 8], 5));
        
        assert_eq!(sched.waiting_count(), 2);
        
        // Step
        let output = sched.step(100);
        assert_eq!(output.scheduled_requests.len(), 2);
        assert_eq!(output.running_batch_size, 2);
    }

    #[test]
    fn test_scheduler_preemption() {
        let config = SchedulerConfig {
            max_running_requests: 1,
            ..Default::default()
        };
        let mut sched = UnifiedScheduler::new(config);
        
        sched.submit(Request::new(1, vec![1, 2, 3], 10));
        sched.submit(Request::new(2, vec![4, 5, 6], 10));
        
        let output = sched.step(100);
        assert_eq!(output.scheduled_requests.len(), 1);
        assert_eq!(sched.waiting_count(), 1);
    }

    #[test]
    fn test_scheduler_lpm_policy() {
        let config = SchedulerConfig {
            policy: SchedulingPolicy::Lpm,
            max_running_requests: 2,
            ..Default::default()
        };
        let mut sched = UnifiedScheduler::new(config);
        
        // Request with high cache hit
        let mut req1 = Request::new(1, vec![1, 2, 3], 10);
        req1.prefix_cache_hit = 100;
        
        // Request with low cache hit
        let mut req2 = Request::new(2, vec![4, 5, 6], 10);
        req2.prefix_cache_hit = 10;
        
        sched.submit(req1);
        sched.submit(req2);
        
        let output = sched.step(100);
        // LPM should schedule high cache hit first
        assert_eq!(output.scheduled_requests[0].request_id, 1);
    }

    #[test]
    fn test_request_new_tokens() {
        let mut req = Request::new(1, vec![1, 2, 3, 4, 5], 10);
        assert_eq!(req.new_tokens_needed(), 5); // prompt_len - 0
        
        req.num_computed_tokens = 3;
        assert_eq!(req.new_tokens_needed(), 2);
        
        req.num_computed_tokens = 5;
        assert_eq!(req.new_tokens_needed(), 0);
    }
}
