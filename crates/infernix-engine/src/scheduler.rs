//! Iteration-level continuous batching scheduler.
//!
//! After every decode step:
//! 1. Free finished sequences, release their KV blocks
//! 2. Preempt if VRAM tight (swap to CPU)
//! 3. Promote waiting sequences that now have room
//! 4. Build next batch for forward pass

use std::collections::VecDeque;

use infernix_core::{SequenceGroup, SequenceState, SchedulerOutput, SchedulerMode};

use crate::block_allocator::BlockAllocator;

pub struct Scheduler {
    pub mode: SchedulerMode,
    pub max_batch_size: usize,
    pub max_queue_size: usize,
    running: VecDeque<SequenceGroup>,
    waiting: VecDeque<SequenceGroup>,
    swapped: VecDeque<SequenceGroup>,
    total_requests: u64,
    completed_requests: u64,
    total_tokens_generated: u64,
}

impl Scheduler {
    pub fn new(mode: SchedulerMode, max_batch_size: usize, max_queue_size: usize) -> Self {
        Self {
            mode,
            max_batch_size,
            max_queue_size,
            running: VecDeque::new(),
            waiting: VecDeque::new(),
            swapped: VecDeque::new(),
            total_requests: 0,
            completed_requests: 0,
            total_tokens_generated: 0,
        }
    }

    /// Submit a new request to the scheduler.
    pub fn submit(&mut self, seq: SequenceGroup) -> Result<(), String> {
        if self.waiting.len() + self.running.len() >= self.max_queue_size {
            return Err(format!("Queue full: max={}", self.max_queue_size));
        }
        self.total_requests += 1;
        self.waiting.push_back(seq);
        Ok(())
    }

    /// Run one iteration of the scheduler. Returns sequences to run this step.
    pub fn step(&mut self, allocator: &mut BlockAllocator, now: f64) -> SchedulerOutput {
        // 1. Free finished sequences
        let mut finished_ids = Vec::new();
        for (i, seq) in self.running.iter().enumerate() {
            if seq.is_finished {
                finished_ids.push(i);
                allocator.free(&seq.block_table);
                self.completed_requests += 1;
                self.total_tokens_generated += seq.generated_tokens as u64;
            }
        }
        for i in finished_ids.into_iter().rev() {
            self.running.remove(i);
        }

        // 2. Preempt if VRAM tight (swap out the last running sequence)
        //
        // NEW-005 fix: preemption used to leave the victim's blocks allocated
        // while step 4 below handed it a FRESH set on swap-in — a full block-set
        // leak per preemption that could stall the allocator forever under load.
        // The victim's KV is lost on swap-out (state is re-prefilled on return,
        // matching the "swap" contract documented on SequenceState), so the
        // honest bookkeeping is to free the blocks at swap-out time.
        while allocator.free_blocks() == 0 && !self.running.is_empty() {
            let mut victim = self.running.pop_back().unwrap();
            allocator.free(&victim.block_table);
            victim.block_table.clear();
            victim.state = SequenceState::Swapped;
            self.swapped.push_front(victim);
        }

        // 3. Promote from waiting queue
        while self.running.len() < self.max_batch_size {
            let next = match self.waiting.front() {
                Some(seq) => seq.clone(),
                None => break,
            };

            let blocks_needed = next.blocks_needed(allocator.block_size);
            match allocator.allocate(blocks_needed, now) {
                Ok(block_ids) => {
                    let mut seq = self.waiting.pop_front().unwrap();
                    seq.block_table = block_ids;
                    seq.state = SequenceState::Running;
                    self.running.push_back(seq);
                }
                Err(_) => break, // Not enough blocks
            }
        }

        // 4. Try to swap in from swapped queue
        while !self.swapped.is_empty() && self.running.len() < self.max_batch_size {
            let seq = self.swapped.front().unwrap();
            let blocks_needed = seq.blocks_needed(allocator.block_size);
            match allocator.allocate(blocks_needed, now) {
                Ok(block_ids) => {
                    let mut seq = self.swapped.pop_front().unwrap();
                    seq.block_table = block_ids;
                    seq.state = SequenceState::Running;
                    self.running.push_back(seq);
                }
                Err(_) => break,
            }
        }

        SchedulerOutput {
            running: (0..self.running.len()).collect(),
            swapped_in: Vec::new(),
            swapped_out: Vec::new(),
            num_running: self.running.len(),
            num_waiting: self.waiting.len(),
            num_swapped: self.swapped.len(),
        }
    }

    pub fn get_running(&self) -> &VecDeque<SequenceGroup> {
        &self.running
    }

    pub fn get_running_mut(&mut self) -> &mut VecDeque<SequenceGroup> {
        &mut self.running
    }

    pub fn queue_depth(&self) -> usize {
        self.waiting.len()
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            total_requests: self.total_requests,
            completed_requests: self.completed_requests,
            total_tokens_generated: self.total_tokens_generated,
            queue_depth: self.waiting.len(),
            active_batch_size: self.running.len(),
            swapped_count: self.swapped.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerStats {
    pub total_requests: u64,
    pub completed_requests: u64,
    pub total_tokens_generated: u64,
    pub queue_depth: usize,
    pub active_batch_size: usize,
    pub swapped_count: usize,
}
