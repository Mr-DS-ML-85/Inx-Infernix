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

use crate::kv_store::{KvFmt, KvStore};
use crate::opusedge::{OeConfig, OpusEdge, Policy, Signals, Capabilities, GHOST_GROUP};

/// Per-attention-layer bookkeeping.
#[derive(Default)]
pub struct LayerState {
    /// Logical position of each stored row (ascending).
    pub pos: Vec<usize>,
    /// Decayed attention mass by logical position.
    pub attn: Vec<f32>,
    /// Positions the last `evict` removed (for the ghost tier).
    victims: Vec<usize>,
    /// Ghost tier (`--opusedge-ghost`): evicted rows kept at 4 bits.
    ghost: Option<Ghost>,
}

/// Evicted K/V rows demoted to 4 bits instead of deleted; every later query
/// still attends to them. Oldest demoted first out when full.
struct Ghost {
    k: GhostKeys,
    v: KvStore,
    pos: Vec<usize>,
    cap: usize,
}

/// Ghost keys, 4 bits per channel across groups of `GHOST_GROUP` tokens
/// (KIVI): a few key channels carry outliers far larger than the rest, so a
/// per-token scale would flatten every other channel of the row. Rows wait
/// in f32 until a group is full.
struct GhostKeys {
    row: usize,
    /// Per full group: per-channel min and step, then `GHOST_GROUP * row` codes.
    groups: Vec<(Vec<f32>, Vec<f32>, Vec<u8>)>,
    staging: Vec<f32>,
}

impl GhostKeys {
    fn new(row: usize) -> Self { GhostKeys { row, groups: Vec::new(), staging: Vec::new() } }

    fn rows(&self) -> usize { self.groups.len() * GHOST_GROUP + self.staging.len() / self.row }

    fn push(&mut self, x: &[f32]) {
        self.staging.extend_from_slice(x);
        if self.staging.len() < GHOST_GROUP * self.row { return; }
        let r = self.row;
        let (mut lo, mut hi) = (vec![f32::INFINITY; r], vec![f32::NEG_INFINITY; r]);
        for t in self.staging.chunks_exact(r) {
            for c in 0..r { lo[c] = lo[c].min(t[c]); hi[c] = hi[c].max(t[c]); }
        }
        let step: Vec<f32> = lo.iter().zip(&hi).map(|(l, h)| (h - l) / 15.0).collect();
        let codes = self.staging.chunks_exact(r).flat_map(|t| (0..r).map(|c| {
            if step[c] > 0.0 { ((t[c] - lo[c]) / step[c]).round().clamp(0.0, 15.0) as u8 } else { 0 }
        }).collect::<Vec<_>>()).collect();
        self.groups.push((lo, step, codes));
        self.staging.clear();
    }

    /// Drop the oldest `g` full groups.
    fn drop_groups(&mut self, g: usize) { self.groups.drain(..g.min(self.groups.len())); }

    /// Scores `q · k_j` for every row, channels `off .. off + q.len()`.
    fn scores(&self, off: usize, q: &[f32], out: &mut Vec<f32>) {
        out.clear();
        let (r, d) = (self.row, q.len());
        for (lo, step, codes) in &self.groups {
            let base: f32 = (0..d).map(|c| q[c] * lo[off + c]).sum();
            let qs: Vec<f32> = (0..d).map(|c| q[c] * step[off + c]).collect();
            for t in 0..GHOST_GROUP {
                let cd = &codes[t * r + off..t * r + off + d];
                out.push(base + cd.iter().zip(&qs).map(|(&k, w)| k as f32 * w).sum::<f32>());
            }
        }
        for t in self.staging.chunks_exact(r) {
            out.push(t[off..off + d].iter().zip(q).map(|(a, b)| a * b).sum());
        }
    }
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
        l.victims = victims;
        Some(keep)
    }

    /// Ghost tier: copy the rows `keep` drops from `k` / `v` (before they
    /// are removed) into layer `li`'s 4-bit store.
    pub fn demote(&mut self, li: usize, k: &KvStore, v: &KvStore, keep: &[bool], hd: usize) {
        let groups = self.oe.cfg.layer_ghost_groups(li, self.n_layers);
        if groups == 0 { return; }
        let l = &mut self.layers[li];
        if l.ghost.is_none() {
            let Ok(gv) = KvStore::new(KvFmt::Q4_1, v.row_len(), hd) else { return };
            l.ghost = Some(Ghost { k: GhostKeys::new(k.row_len()), v: gv, pos: Vec::new(), cap: groups * GHOST_GROUP });
        }
        let g = l.ghost.as_mut().unwrap();
        let mut rk = vec![0f32; k.row_len()];
        let mut rv = vec![0f32; v.row_len()];
        let mut vi = l.victims.iter();
        for (r, &kp) in keep.iter().enumerate() {
            if kp { continue; }
            let Some(&p) = vi.next() else { break };
            k.read(r, 0, &mut rk);
            v.read(r, 0, &mut rv);
            g.k.push(&rk);
            g.v.push(&rv);
            g.pos.push(p);
        }
        // Over capacity: drop the oldest whole key groups (and their rows).
        if g.pos.len() > g.cap + GHOST_GROUP {
            let groups = (g.pos.len() - g.cap) / GHOST_GROUP;
            let drop = groups * GHOST_GROUP;
            g.k.drop_groups(groups);
            let mask: Vec<bool> = (0..g.pos.len()).map(|i| i >= drop).collect();
            g.v.retain(&mask);
            g.pos.drain(..drop);
        }
        debug_assert_eq!(g.k.rows(), g.pos.len());
    }

    /// Ghost tier: fold layer `li`'s ghost rows into `att` (the resident-row
    /// attention of queries `q`, `n` rows, with per-(row, head) log-sum-exp
    /// `lse`). Ghost positions all precede the queries, so no causal mask.
    #[allow(clippy::too_many_arguments)]
    pub fn ghost_attend(&self, li: usize, q: &[f32], att: &mut [f32], lse: &[f32],
                        n: usize, nh: usize, nkv: usize, hd: usize) {
        let Some(g) = self.layers[li].ghost.as_ref() else { return };
        let rows = g.pos.len();
        if rows == 0 { return; }
        let grp = (nh / nkv).max(1);
        let scale = 1.0 / (hd as f32).sqrt();
        let ap = att.as_mut_ptr() as usize;
        crate::cpu_moe::par_for(n * nh, |th| {
            let (t, h) = (th / nh, th % nh);
            let kh = h / grp;
            let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            let mut s = Vec::with_capacity(rows);
            g.k.scores(kh * hd, qh, &mut s);
            let mut mg = f32::NEG_INFINITY;
            for sj in s.iter_mut() { *sj *= scale; mg = mg.max(*sj); }
            let mut acc = vec![0f32; hd];
            let mut lg = 0f32;
            for (j, &sj) in s.iter().enumerate() {
                let w = (sj - mg).exp();
                lg += w;
                g.v.axpy(j, kh * hd, w, &mut acc);
            }
            let lr = lse[th];
            let m = lr.max(mg);
            let (wr, wg) = ((lr - m).exp(), (mg - m).exp());
            let inv = 1.0 / (wr + wg * lg);
            // SAFETY: each (t, h) output slice belongs to one task.
            let o = unsafe { std::slice::from_raw_parts_mut((ap as *mut f32).add((t * nh + h) * hd), hd) };
            for (a, b) in o.iter_mut().zip(&acc) { *a = (wr * *a + wg * b) * inv; }
        });
    }

    /// Whether layer `li` has ghost rows to attend to.
    pub fn has_ghost(&self, li: usize) -> bool { self.layers[li].ghost.as_ref().is_some_and(|g| !g.pos.is_empty()) }

    /// Ghost rows held, summed over layers.
    fn ghost_rows(&self) -> usize { self.layers.iter().filter_map(|l| l.ghost.as_ref()).map(|g| g.pos.len()).sum() }

    /// Resident rows summed over layers, and the logical length (newest + 1).
    pub fn report(&self) -> String {
        let resident: usize = self.layers.iter().map(|l| l.pos.len()).sum();
        let logical = self.layers.iter().filter_map(|l| l.pos.last()).max().map_or(0, |p| p + 1);
        let mut r = self.oe.report(resident / self.n_layers.max(1), logical);
        let g = self.ghost_rows();
        if g > 0 { r.push_str(&format!(" | ghost int4 {} tokens/layer", g / self.n_layers.max(1))); }
        r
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
