//! On-demand SSD access to the per-layer-embedding (PLE) n-gram table.
//!
//! # What this is for
//!
//! `qwen4exp` (Qwen3.8 Flash-Next) carries a `per_layer_token_embd.weight`
//! table of ~28.8 GB: the "51B" n-gram embedding that gives a 2-bit pack its
//! effective quality. It is indexed by a hash of the last 1-2 tokens, so **one
//! decode token touches only [`n_heads`] rows of ~90 bytes each** — and they
//! land in `n_heads` unrelated pages of a 28.8 GB file.
//!
//! mmap is a poor fit for that access pattern on a 29 GB box:
//!
//! * every first touch is a 4 KiB fault, and the faulting pages compete for RAM
//!   with the routed-expert slabs that decode actually needs;
//! * a fault costs ~1.5-2 us even when the page is resident (measured elsewhere
//!   in this crate: 187k faults/token = the whole `cpu_experts` budget);
//! * the pattern is random, so first touches are real random SSD reads of 4 KiB
//!   to fetch 90 useful bytes.
//!
//! This module is the **SSD-as-VRAM mechanism applied to that table only**
//! (Betelgeuse's pager, restricted to the PLE): reads are issued with
//! `O_DIRECT` straight from the shard file so the page cache is never polluted,
//! and an in-process LRU keeps the rows that recur. n-gram rows recur heavily —
//! the same `(tok, tok-1, tok-2)` triple appears again and again within one
//! generation — so a small RAM budget converts most gathers into memcpys.
//!
//! The expert slabs keep their own mechanisms (`GpuExpertCache`, `SlabCache`);
//! nothing here touches them.

use std::collections::HashMap;

use crate::odirect::{Aligned, DirectFile};

/// Rows the LRU can hold, given a budget in MB.
fn cap_for(budget_mb: usize, row_bytes: usize) -> usize {
    if row_bytes == 0 { return 0; }
    (budget_mb.saturating_mul(1 << 20) / row_bytes).max(1)
}

/// Row cache over one tensor in one GGUF shard.
pub struct PleRowCache {
    file: DirectFile,
    /// Absolute offset of row 0 in the file.
    base: u64,
    row_bytes: usize,
    n_rows: usize,
    /// Row storage: `slots[i]` holds `row_bytes`, `key_of[i] == u32::MAX` when free.
    slots: Vec<Box<[u8]>>,
    key_of: Vec<u32>,
    used: Vec<u64>,
    map: HashMap<u32, u32>,
    free: Vec<u32>,
    clock: u64,
    /// One reusable aligned staging buffer, so a miss allocates nothing.
    scratch: Aligned,
    pub hits: u64,
    pub misses: u64,
    /// Bytes actually read from the device (page-granular).
    pub read_bytes: u64,
}

impl PleRowCache {
    /// `base`/`row_bytes`/`n_rows` describe the tensor; `budget_mb == 0`
    /// disables caching (every row is a device read, still no page-cache use).
    pub fn open(path: &str, base: u64, row_bytes: usize, n_rows: usize, budget_mb: usize)
        -> std::io::Result<Self>
    {
        Self::open_rows(path, base, row_bytes, n_rows, cap_for(budget_mb, row_bytes))
    }

    /// Same, with the capacity given in rows (the tests need a cache small
    /// enough to evict within a handful of reads).
    pub fn open_rows(path: &str, base: u64, row_bytes: usize, n_rows: usize, cap: usize)
        -> std::io::Result<Self>
    {
        let (file, fallback) = DirectFile::open(path)?;
        if fallback {
            eprintln!("[ple-ssd] {path}: O_DIRECT refused by the filesystem, reads go through \
                       the page cache");
        }
        let cap = cap.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap { slots.push(vec![0u8; row_bytes].into_boxed_slice()); }
        // `free` is popped from the end, so push the slots in reverse: slot 0
        // is then the first one handed out.
        let mut free: Vec<u32> = (0..cap as u32).rev().collect();
        free.reverse();
        Ok(PleRowCache {
            file,
            base,
            row_bytes,
            n_rows,
            slots,
            key_of: vec![u32::MAX; cap],
            used: vec![0; cap],
            map: HashMap::with_capacity(cap),
            free,
            clock: 0,
            // A row can start anywhere inside a block, so the staging buffer
            // needs one extra block: `aligned_len` only covers the offset-0 case.
            scratch: Aligned::new(row_bytes.next_multiple_of(crate::odirect::ALIGN)
                                  + crate::odirect::ALIGN),
            hits: 0,
            misses: 0,
            read_bytes: 0,
        })
    }

    pub fn capacity(&self) -> usize { self.slots.len() }
    pub fn resident(&self) -> usize { self.map.len() }
    pub fn row_bytes(&self) -> usize { self.row_bytes }

    /// Copy row `id` into `out`. Returns `Ok(true)` on a cache hit.
    ///
    /// The device read fetches the whole enclosing 4 KiB pages, because
    /// `O_DIRECT` cannot read less: a 90-byte row inside a 28.8 GB table costs
    /// one page, and the neighbouring rows on that page are *not* cached (they
    /// belong to other hashes and are unlikely to be wanted).
    pub fn row(&mut self, id: usize, out: &mut [u8]) -> std::io::Result<bool> {
        debug_assert_eq!(out.len(), self.row_bytes);
        if id >= self.n_rows {
            out.fill(0);
            return Ok(false);
        }
        let key = id as u32;
        self.clock += 1;
        if let Some(&slot) = self.map.get(&key) {
            self.hits += 1;
            let s = slot as usize;
            out.copy_from_slice(&self.slots[s]);
            self.used[s] = self.clock;
            return Ok(true);
        }
        self.misses += 1;
        let off = self.base + (id as u64) * (self.row_bytes as u64);
        let (delta, n) = self.file.read_at(off, self.row_bytes, &mut self.scratch)?;
        let src = &self.scratch.as_slice()[delta..delta + n];
        let take = n.min(self.row_bytes);
        out[..take].copy_from_slice(&src[..take]);
        if take < self.row_bytes { out[take..].fill(0); }
        self.read_bytes += (n + delta) as u64;
        self.insert(key, out);
        Ok(false)
    }

    fn insert(&mut self, key: u32, row: &[u8]) {
        let slot = match self.free.pop() {
            Some(s) => s,
            None => {
                // Evict the coldest resident row. A linear scan is fine: the
                // cache is touched `n_heads` times per token, not per element.
                let Some((victim, _)) = self.used.iter().enumerate()
                    .min_by_key(|(i, &u)| (u, *i)) else { return };
                let old = self.key_of[victim];
                if old != u32::MAX { self.map.remove(&old); }
                victim as u32
            }
        };
        let s = slot as usize;
        self.slots[s].copy_from_slice(row);
        self.key_of[s] = key;
        self.used[s] = self.clock;
        self.map.insert(key, slot);
    }

    /// (`hits`, `misses`, `read_bytes`) — for the end-of-run line.
    pub fn stats(&self) -> (u64, u64, u64) { (self.hits, self.misses, self.read_bytes) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_table(dir: &std::path::Path, n_rows: usize, row_bytes: usize) -> (String, Vec<Vec<u8>>) {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("ple.bin");
        // 4 KiB of header padding so the rows are not page-aligned (the
        // interesting case: a row straddling a block boundary).
        let base = 4096u64 + 7;
        let mut bytes = vec![0xAAu8; base as usize];
        let mut rows = Vec::new();
        for r in 0..n_rows {
            let row: Vec<u8> = (0..row_bytes).map(|i| (r * 31 + i * 7) as u8).collect();
            bytes.extend_from_slice(&row);
            rows.push(row);
        }
        std::fs::write(&path, &bytes).unwrap();
        (path.to_string_lossy().into_owned(), rows)
    }

    #[test]
    fn reads_every_row_exactly_once_then_hits() {
        let dir = std::env::temp_dir().join("inx_ple_ssd_test");
        let (path, rows) = write_table(&dir, 64, 90);
        let mut c = PleRowCache::open(&path, 4096 + 7, 90, 64, 1).unwrap();
        let mut out = vec![0u8; 90];
        // forward then reverse: catches an off-by-one in the row -> offset map
        for id in 0..64 {
            assert!(!c.row(id, &mut out).unwrap(), "first read of row {id} misses");
            assert_eq!(out, rows[id], "row {id}");
        }
        for id in (0..64).rev() {
            assert!(c.row(id, &mut out).unwrap(), "second read of row {id} hits");
            assert_eq!(out, rows[id], "row {id}");
        }
        let (hits, misses, _) = c.stats();
        assert_eq!(misses, 64, "each distinct row read once from the device");
        assert_eq!(hits, 64, "the reverse pass is all hits");
    }

    #[test]
    fn evicts_coldest_and_stays_correct() {
        let dir = std::env::temp_dir().join("inx_ple_ssd_evict");
        let (path, rows) = write_table(&dir, 32, 128);
        // room for 4 rows only
        let cap = 4;
        let mut c = PleRowCache::open_rows(&path, 4096 + 7, 128, 32, cap).unwrap();
        assert_eq!(c.capacity(), cap);
        let mut out = vec![0u8; 128];
        // touch 0, then 1..32: every later row evicts the coldest
        c.row(0, &mut out).unwrap();
        for id in 1..32 {
            c.row(id, &mut out).unwrap();
            assert_eq!(out, rows[id], "row {id} after eviction churn");
        }
        assert!(c.resident() <= cap, "cache never exceeds its budget");
        // the cache still returns the right bytes for an evicted row
        c.row(0, &mut out).unwrap();
        assert_eq!(out, rows[0]);
    }

    #[test]
    fn out_of_range_reads_zero() {
        let dir = std::env::temp_dir().join("inx_ple_ssd_oob");
        let (path, _) = write_table(&dir, 4, 64);
        let mut c = PleRowCache::open(&path, 4096 + 7, 64, 4, 1).unwrap();
        let mut out = vec![0xFFu8; 64];
        assert!(!c.row(9, &mut out).unwrap());
        assert_eq!(out, vec![0u8; 64]);
        assert_eq!(c.stats().1, 0, "an out-of-range read is not a device miss");
    }
}
