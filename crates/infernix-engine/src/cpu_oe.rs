//! OpusEdge KV reduction on the CPU path (`--kv-cache opusedge`): the same
//! policies, budgets and protected boundaries as the GPU implementation
//! (`opusedge.rs` chooses the victims), applied to the CPU KV stores.
//!
//! The CPU KV is append-only in ascending position, so after eviction a
//! layer's rows are its retained history followed by the current chunk:
//! causal attention in row space with `pos0` replaced by the retained row
//! count is exact (RoPE was applied with the true positions at store time).
//! Heavy-hitter mass: the softmax weights per resident row, summed over
//! heads, decayed per step -- from every decode step, and from each prefill
//! chunk's last `INX_OE_OBS` queries (so evictions during a long prompt are
//! scored, not just recency by default).

use crate::kv_store::KvStore;
use crate::opusedge::{OeConfig, OpusEdge, Policy, Signals, Capabilities};

/// Per-attention-layer bookkeeping.
#[derive(Default)]
pub struct LayerState {
    /// Logical position of each stored row (ascending).
    pub pos: Vec<usize>,
    /// Decayed attention mass by logical position.
    pub attn: Vec<f32>,
}

pub struct CpuOe {
    pub oe: OpusEdge,
    pub layers: Vec<LayerState>,
    n_layers: usize,
}

impl CpuOe {
    /// `None` unless `--kv-cache opusedge`.
    pub fn from_env(n_layers: usize, max_seq_len: usize) -> Option<Self> {
        let cfg = OeConfig::from_env(max_seq_len)?;
        eprintln!("[opusedge] CPU KV: budget {} tokens/layer (sink {}, recent {}), policy {}",
                  cfg.budget, cfg.sink, cfg.recent, cfg.policy.name());
        let mut oe = OpusEdge::new(cfg, Capabilities::default());
        oe.n_attn = n_layers.max(1);
        Some(CpuOe { oe, layers: (0..n_layers).map(|_| LayerState::default()).collect(), n_layers })
    }

    pub fn set_prompt(&mut self, prompt: &str) { self.oe.set_prompt(prompt); }

    /// Rows of layer `li` holding positions before `pos0` (its bookkeeping is
    /// cut back to them): the row count to truncate the stores to and to pass
    /// to `attend` as the history length.
    pub fn begin(&mut self, li: usize, pos0: usize) -> usize {
        let l = &mut self.layers[li];
        let r = l.pos.partition_point(|&p| p < pos0);
        l.pos.truncate(r);
        r
    }

    /// `n` rows for positions `pos0..pos0+n` were appended to layer `li`.
    pub fn appended(&mut self, li: usize, pos0: usize, n: usize) {
        let l = &mut self.layers[li];
        l.pos.extend(pos0..pos0 + n);
        if l.attn.len() < pos0 + n { l.attn.resize(pos0 + n, 0.0); }
    }

    /// Whether decode steps should report attention mass (Heavy policy).
    pub fn wants_mass(&self, li: usize) -> bool {
        let p = self.oe.cfg.layers.policy_override(li, self.n_layers).unwrap_or(self.oe.effective_policy());
        p == Policy::Heavy
    }

    /// Accumulate one decode step's per-row attention mass for layer `li`.
    pub fn add_mass(&mut self, li: usize, mass: &[f32]) {
        let decay = self.oe.cfg.decay;
        let l = &mut self.layers[li];
        if decay < 1.0 { for &p in &l.pos { l.attn[p] *= decay; } }
        for (r, &m) in mass.iter().enumerate() {
            if let Some(&p) = l.pos.get(r) { l.attn[p] += m; }
        }
    }

    /// After layer `li`'s step: if it is a chunk over its budget, the rows to
    /// keep (and its bookkeeping updated), else `None`.
    pub fn evict(&mut self, li: usize) -> Option<Vec<bool>> {
        let w = self.oe.cfg.layers.weight(li, self.n_layers);
        let budget = ((self.oe.effective_budget() as f32 * w) as usize).max(self.oe.cfg.sink + 8);
        let chunk = self.oe.cfg.chunk;
        let n_rows = self.layers[li].pos.len();
        if n_rows <= budget + chunk { return None; }
        let policy = self.oe.cfg.layers.policy_override(li, self.n_layers).unwrap_or(self.oe.effective_policy());
        let recent = if policy == Policy::Recency { 0 } else { self.oe.cfg.recent.min(budget / 2) };
        let newest = *self.layers[li].pos.last()?;
        let sig = Signals { attn: std::mem::take(&mut self.layers[li].attn), ..Default::default() };
        let victims = self.oe.select_victims_with(&self.layers[li].pos, newest, n_rows - budget, &sig, policy, recent);
        self.layers[li].attn = sig.attn;
        if li == 0 { self.oe.note_event(); }
        if victims.is_empty() { return None; }
        let l = &mut self.layers[li];
        let mut vi = victims.iter().peekable();
        let keep: Vec<bool> = l.pos.iter().map(|p| {
            if vi.peek() == Some(&p) { vi.next(); false } else { true }
        }).collect();
        let mut k = keep.iter();
        l.pos.retain(|_| *k.next().unwrap());
        Some(keep)
    }

    /// Resident rows summed over layers, and the logical length (newest + 1).
    pub fn report(&self) -> String {
        let resident: usize = self.layers.iter().map(|l| l.pos.len()).sum();
        let logical = self.layers.iter().filter_map(|l| l.pos.last()).max().map_or(0, |p| p + 1);
        self.oe.report(resident / self.n_layers.max(1), logical)
    }
}

/// Softmax attention weight of each of `rows` cache rows for one query row
/// `q` (`nh` heads), summed over heads: the Heavy policy's per-step signal.
pub fn decode_mass(q: &[f32], ck: &KvStore, rows: usize, nh: usize, nkv: usize, hd: usize, scale: f32) -> Vec<f32> {
    let mut mass = vec![0f32; rows];
    add_query_mass(q, ck, rows, nh, nkv, hd, scale, &mut mass);
    mass
}

/// Attention mass of a prefill chunk: rows `0..r0+n` scored by the chunk's
/// last `window` query rows (SnapKV-style observation window), each over its
/// causal range. Without it every eviction during a long prompt saw zero
/// mass everywhere and the heavy policy silently became "keep the newest".
#[allow(clippy::too_many_arguments)]
pub fn chunk_mass(q: &[f32], ck: &KvStore, r0: usize, n: usize, nh: usize, nkv: usize, hd: usize,
                  scale: f32, window: usize) -> Vec<f32> {
    let mut mass = vec![0f32; r0 + n];
    let qrow = nh * hd;
    for t in n.saturating_sub(window)..n {
        add_query_mass(&q[t * qrow..(t + 1) * qrow], ck, r0 + t + 1, nh, nkv, hd, scale, &mut mass);
    }
    mass
}

#[allow(clippy::too_many_arguments)]
fn add_query_mass(q: &[f32], ck: &KvStore, rows: usize, nh: usize, nkv: usize, hd: usize, scale: f32,
                  mass: &mut [f32]) {
    let grp = (nh / nkv).max(1);
    let mut s = vec![0f32; rows];
    for h in 0..nh {
        let (kh, qh) = (h / grp, &q[h * hd..(h + 1) * hd]);
        let mut mx = f32::NEG_INFINITY;
        for (j, sj) in s.iter_mut().enumerate() { *sj = ck.dot(j, kh * hd, qh) * scale; mx = mx.max(*sj); }
        let mut z = 0f32;
        for sj in s.iter_mut() { *sj = (*sj - mx).exp(); z += *sj; }
        let inv = if z > 0.0 { 1.0 / z } else { 0.0 };
        for (m, sj) in mass.iter_mut().zip(&s) { *m += sj * inv; }
    }
}

/// Observation window for prefill mass (`INX_OE_OBS`, default 32 queries).
pub fn obs_window() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("INX_OE_OBS").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

/// Apply `keep` to a layer's K and V stores.
pub fn retain(k: &mut KvStore, v: &mut KvStore, keep: &[bool]) {
    k.retain(keep);
    v.retain(keep);
}
