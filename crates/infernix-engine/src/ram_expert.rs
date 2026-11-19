//! An LFU RAM cache of routed-expert slabs — XeStrata's `--resident-budget-gib`.
//!
//! Why this exists, in numbers. On a MoE whose routed set is larger than RAM the
//! host experts are read through the OS page cache, and the page cache is a
//! shared, unmanaged resource: everything else on the machine competes for it
//! and the kernel evicts by recency, not by how often a slab is used. XeStrata
//! measures the difference on the same model: **10.0–11.1 tok/s with no RAM
//! budget, 17.2 with a 36 GiB one, 24.3 with 66 GiB** (B70 + 96 GB). The bytes
//! are identical; what changes is that the hot slabs live in a buffer nobody
//! else can take away.
//!
//! So this is the VRAM expert pool's policy applied to host RAM: a fixed budget,
//! TinyLFU admission, and a copy-in on a slot's second miss.
//!
//! **Measured on this box: it is a loss, and it is off by default.** Flash-Next,
//! `--gpu-expert --defer-misses`, 24 tokens, median ms/token:
//!
//! | `INX_EXPERT_RAM_MB` | 0 | 4000 | 8000 | 14000 | never admit |
//! |---|---|---|---|---|---|
//! | ms/token | **77.3** | 112.8 | 104.5 | 103.1 | 77.5 |
//!
//! A budget that small is the *worst* case: it copies a lot and holds little.
//! The reason is visible in `free -g` (29 total, 21 buff/cache, 23 available):
//! the routed set is 36.6 GB, so the page cache is already the best available
//! approximation of the hot set, and every byte held here is a byte taken away
//! from it — anonymous memory cannot be dropped under pressure the way a file
//! page can, so the kernel evicts *more* of the set. And because
//! `MADV_POPULATE_READ` already makes a resident mmap page fault-free, residency
//! buys no fault savings to pay the `memcpy` back with.
//!
//! XeStrata's `--resident-budget-gib` scores 10.0–11.1 -> 17.2 tok/s on a 96 GB
//! machine whose routed set fits inside the budget with room to spare. Same code,
//! opposite answer, because RAM > working set there and RAM < working set here.
//! Kept because it is the control that proves the ceiling is memory capacity, not
//! a kernel. `INX_RAM_ADMIT` raises the admission bar; 255 = never admit, which
//! isolates the shared slice path and shows it costs nothing (77.5 vs 77.3).
//!
//! Keys are `(tensor payload address, expert id)`, exactly as `GpuExpertCache`
//! keys its own map: the address is unique per tensor per layer, so one map
//! serves every layer and every role without a layer argument.
//!
//! Concurrency: one process-wide instance behind a `Mutex`. The lock is held
//! only for the map bookkeeping and the `Arc` clone — the kernels run outside
//! it, and a slab is never mutated after it is published.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// One cached slab, plus the counters the eviction policy needs.
struct Entry {
    bytes: Arc<Vec<u8>>,
    freq: u32,
    epoch: u64,
}

pub struct RamExpertCache {
    /// Bytes this cache may occupy. `0` is never constructed.
    budget: usize,
    used: usize,
    map: HashMap<(usize, u32), Entry>,
    epoch: u64,
    /// Hit/miss counters so a run can be checked without guessing.
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Misses a slab must be seen for before it is copied in. A slab that has
    /// been routed once in a run is a one-off: copying it costs a full memcpy
    /// **and** keeps the fault-bound read that a direct mmap access would have
    /// paid, so the copy is pure loss. Only a slab the router asks for twice is
    /// evidence of heat. Measured with admit-after=1 (every miss copied):
    /// 126.9 -> 380.4 ms/token, i.e. 3x slower, because 70% of accesses paid
    /// that double cost.
    admit_after: u8,
    /// Miss counter per key, i.e. the TinyLFU admission sketch for this cache.
    probe: HashMap<(usize, u32), u8>,
    /// Aging threshold: past this many misses every counter halves, so a
    /// distribution shift (new prompt, new domain) can take the cache over
    /// instead of being locked out by stale heat.
    freq_limit: u32,
}

impl RamExpertCache {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            used: 0,
            map: HashMap::new(),
            epoch: 0,
            admit_after: std::env::var("INX_RAM_ADMIT").ok()
                .and_then(|v| v.parse::<u8>().ok()).unwrap_or(2).max(1),
            probe: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            freq_limit: 1 << 14,
        }
    }

    pub fn budget(&self) -> usize { self.budget }
    pub fn used(&self) -> usize { self.used }
    pub fn len(&self) -> usize { self.map.len() }
    pub fn is_empty(&self) -> bool { self.map.is_empty() }

    /// Bytes held right now, for a startup or shutdown line.
    pub fn stats(&self) -> (u64, u64, u64, usize) {
        (self.hits, self.misses, self.evictions, self.used)
    }

    fn age(&mut self) {
        if self.misses > self.freq_limit as u64 {
            for e in self.map.values_mut() { e.freq >>= 1; }
            self.freq_limit = self.freq_limit.saturating_mul(2);
        }
    }

    /// Evict until `need` more bytes fit. LFU with an epoch (recency) tiebreak,
    /// because pure recency throws away a slab that is requested constantly but
    /// happens to skip a few tokens.
    fn make_room(&mut self, need: usize) {
        while self.used + need > self.budget && !self.map.is_empty() {
            let victim = self.map.iter()
                .min_by_key(|(_, e)| (e.freq, e.epoch))
                .map(|(k, _)| *k)
                .expect("map is not empty");
            if let Some(e) = self.map.remove(&victim) {
                self.used = self.used.saturating_sub(e.bytes.len());
                self.evictions += 1;
            }
        }
    }

    /// The cached slab for `key`, or `None` if the caller should just use its
    /// own bytes. Returns `None` on a miss that is not worth admitting, which is
    /// the common case: the caller then reads its own `&[u8]` with no copy and
    /// no penalty against the uncached path.
    pub fn get_or_admit(&mut self, key: (usize, u32), bytes: &[u8]) -> Option<Arc<Vec<u8>>> {
        self.epoch += 1;
        if let Some(e) = self.map.get_mut(&key) {
            e.freq = e.freq.saturating_add(1);
            e.epoch = self.epoch;
            self.hits += 1;
            return Some(e.bytes.clone());
        }
        self.misses += 1;
        // Refuse slabs that cannot pay for themselves.
        if bytes.len() > self.budget { return None; }
        let seen = {
            let n = self.probe.entry(key).or_insert(0);
            *n = n.saturating_add(1);
            *n
        };
        if seen < self.admit_after { return None; }
        self.probe.remove(&key);
        self.age();
        if self.probe.len() > (1 << 20) { self.probe.clear(); }
        self.make_room(bytes.len());
        let slot = Arc::new(bytes.to_vec());
        self.used += slot.len();
        self.map.insert(key, Entry { bytes: slot.clone(), freq: seen as u32, epoch: self.epoch });
        Some(slot)
    }

    /// `true` when `key` is already resident (used to skip a redundant copy).
    pub fn contains(&self, key: (usize, u32)) -> bool { self.map.contains_key(&key) }

    /// Drop everything (a new request with an unrelated routing pattern can
    /// still reuse hot slabs, so this is not called on context switches).
    pub fn clear(&mut self) {
        self.map.clear();
        self.used = 0;
    }
}

static CACHE: OnceLock<Option<Mutex<RamExpertCache>>> = OnceLock::new();

/// The process-wide cache, or `None` when `INX_EXPERT_RAM_MB` is unset/0.
///
/// Constructed lazily on first use so a model that never defers an expert to
/// the host (every expert in VRAM) never allocates the buffer.
pub fn global() -> Option<&'static Mutex<RamExpertCache>> {
    CACHE.get_or_init(|| {
        let mb = std::env::var("INX_EXPERT_RAM_MB").ok().and_then(|v| v.parse::<u64>().ok())?;
        if mb == 0 { return None; }
        Some(Mutex::new(RamExpertCache::new((mb << 20) as usize)))
    }).as_ref()
}

/// One line for a shutdown/statistics report, `None` when the cache is off.
pub fn stats_line() -> Option<String> {
    let c = global()?.lock().ok()?;
    let (h, m, ev, used) = c.stats();
    let n = h + m;
    Some(format!(
        "[expert-ram] {} of {} MB in use, {} slabs: hit={:.1}% ({}/{}) evict={}",
        used >> 20, c.budget() >> 20, c.len(),
        if n == 0 { 0.0 } else { 100.0 * h as f64 / n as f64 }, h, n, ev))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_lfu_not_mru() {
        let mut c = RamExpertCache::new(300);
        // Three 100-byte slabs fill it exactly.
        // admit_after = 2 here, so a slab enters on its second miss.
        c.get_or_admit((1, 0), &[0u8; 100]); c.get_or_admit((1, 0), &[0u8; 100]);
        c.get_or_admit((1, 1), &[1u8; 100]); c.get_or_admit((1, 1), &[1u8; 100]);
        c.get_or_admit((1, 2), &[2u8; 100]); c.get_or_admit((1, 2), &[2u8; 100]);
        assert_eq!(c.used(), 300);
        // Make slot 0 hot, slot 1 lukewarm, slot 2 cold.
        for _ in 0..3 { c.get_or_admit((1, 0), &[0u8; 100]); }
        c.get_or_admit((1, 1), &[1u8; 100]);
        // A newcomer needs room: it must go to the coldest (slot 2).
        c.get_or_admit((9, 9), &[9u8; 100]); c.get_or_admit((9, 9), &[9u8; 100]);
        assert!(c.contains((1, 0)), "hottest slab must survive");
        assert!(c.contains((1, 1)), "lukewarm slab must survive");
        assert!(!c.contains((1, 2)), "coldest slab must be the victim");
        assert!(c.contains((9, 9)));
        assert_eq!(c.evictions, 1);
    }

    #[test]
    fn oversize_slab_is_not_cached() {
        let mut c = RamExpertCache::new(100);
        for _ in 0..5 { assert!(c.get_or_admit((1, 0), &[7u8; 101]).is_none(), "never cached"); }
        assert!(c.is_empty(), "but the cache stays empty");
        assert_eq!(c.used(), 0);
    }

    #[test]
    fn hits_return_the_same_bytes() {
        let mut c = RamExpertCache::new(1000);
        c.get_or_admit((3, 4), &[1, 2, 3, 4]);
        let a = c.get_or_admit((3, 4), &[1, 2, 3, 4]).expect("admitted on 2nd miss");
        let b = c.get_or_admit((3, 4), &[9, 9, 9, 9]).expect("hit");
        assert_eq!(&*b, &[1u8, 2, 3, 4], "a hit must not re-copy from the source");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(c.stats().0, 1, "one hit after admission");
    }
}
