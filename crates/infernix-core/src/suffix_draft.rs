//! Suffix drafter — context n-gram speculative drafting.
//!
//! Distilled from Basalt's `src/spec/suffix_drafter.cpp` (MIT-licensed project),
//! ported to pure Rust for infernix. No NVFP4, no GPU dependency: a hash table
//! over the token history finds an earlier repeat of the upcoming context and
//! proposes those tokens as drafts. The verification loop already in the engine
//! accepts or rejects each draft, so output stays bit-identical to greedy.
//!
//! Design notes kept from the original:
//! - power-of-two table, load factor <= 0.5 at nominal capacity
//! - `key_at` hashes the last 3 tokens (min_match = 3)
//! - `long_key_at` hashes a longer window for rare long repeats (LONG_ORDER)
//! - `| 1` on keys so an empty slot (key == 0) is never confused with a match
//! - two tables: recent (dirty-tracked) and long (LONG_BIT tagged indices)

/// Order of the long-window key (number of tokens hashed).
const LONG_ORDER: usize = 5;
/// Bit tagging an index into the `long_` table inside `dirty_`.
const K_LONG_BIT: u32 = 1 << 31;

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    /// (position, length) of the best continuation stored for this key.
    pos: u32,
    len: u32,
}

pub struct SuffixDrafter {
    /// Minimum match length (tokens) required before drafting.
    min_match: usize,
    /// Maximum match length (tokens) drafted in one step.
    max_match: usize,
    /// Nominal capacity in tokens; tables hold >= 2x that (load <= 0.5).
    capacity_tokens: usize,

    table: Vec<Slot>,
    long_table: Vec<Slot>,
    mask: u64,
    hist: Vec<u32>,
    dirty: Vec<u32>,
    last_match: usize,
}

impl SuffixDrafter {
    pub fn new(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_match = min_match.max(3);
        let max_match = max_match.max(min_match);
        let mut cap = 1usize;
        while cap < capacity_tokens * 2 {
            cap <<= 1;
        }
        Self {
            min_match,
            max_match,
            capacity_tokens,
            table: vec![Slot::default(); cap],
            long_table: vec![Slot::default(); cap],
            mask: (cap - 1) as u64,
            hist: Vec::with_capacity(capacity_tokens),
            dirty: Vec::new(),
            last_match: 0,
        }
    }

    fn mix(x: u64) -> u64 {
        let mut x = x;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
        x ^ (x >> 33)
    }

    fn key_at(&self, end: usize) -> u64 {
        let a = self.hist[end - 2] as u64;
        let b = self.hist[end - 1] as u64;
        let c = self.hist[end] as u64;
        // never 0, so an empty slot can't match
        Self::mix(a.wrapping_mul(0x9E3779B97F4A7C15) ^ Self::mix(b.wrapping_add(0x632BE59BD9B4E019)) ^ (c << 1)) | 1
    }

    fn long_key_at(&self, end: usize) -> u64 {
        let mut h: u64 = 0x9E3779B97F4A7C15;
        for i in 0..LONG_ORDER {
            if end < i {
                break;
            }
            h = Self::mix(h ^ (self.hist[end - i] as u64)) + i as u64;
        }
        h | 1
    }

    fn find_slot(table: &mut [Slot], key: u64, mask: u64, insert: bool, dirty: &mut Vec<u32>, long_idx: bool) -> Option<usize> {
        let mut i = key & mask;
        let mut probes = 0u64;
        loop {
            let s = &mut table[i as usize];
            if s.key == key {
                return Some(i as usize);
            }
            if s.key == 0 {
                if !insert {
                    return None;
                }
                s.key = key;
                dirty.push((i as u32) | if long_idx { K_LONG_BIT } else { 0 });
                return Some(i as usize);
            }
            i = (i + 1) & mask;
            probes += 1;
            if probes > mask {
                return None; // table full
            }
        }
    }

    /// Append `n` new tokens to the history, updating both hash tables.
    pub fn append(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.hist.push(t);
            let end = self.hist.len() - 1;
            if end < 2 {
                continue;
            }
            let k = self.key_at(end);
            let dirty = &mut self.dirty;
            if let Some(idx) = Self::find_slot(&mut self.table, k, self.mask, true, dirty, false) {
                // keep the EARLIEST occurrence: continuation from there drafts
                // the longest repeat. pos is the index of the 3rd token.
                if self.table[idx].pos == 0 && self.table[idx].key == k {
                    self.table[idx].pos = end as u32;
                }
            }
            if end >= LONG_ORDER {
                let lk = self.long_key_at(end);
                let dirty = &mut self.dirty;
                if let Some(idx) = Self::find_slot(&mut self.long_table, lk, self.mask, true, dirty, true) {
                    if self.long_table[idx].pos == 0 && self.long_table[idx].key == lk {
                        self.long_table[idx].pos = end as u32;
                    }
                }
            }
        }
    }

    /// Reset history and clear only dirty slots.
    pub fn reset(&mut self) {
        self.hist.clear();
        for d in self.dirty.drain(..) {
            if d & K_LONG_BIT != 0 {
                self.long_table[(d & !K_LONG_BIT) as usize] = Slot::default();
            } else {
                self.table[(d & !K_LONG_BIT) as usize] = Slot::default();
            }
        }
        self.last_match = 0;
    }

    /// Draft up to `max_drafts` tokens continuing from the current history.
    /// Returns (draft_tokens, n). The caller verifies them; output is unchanged.
    pub fn draft(&mut self, max_drafts: usize) -> (Vec<u32>, usize) {
        let mut drafts = vec![0u32; max_drafts];
        let mut n = 0usize;
        if self.hist.len() < self.min_match || max_drafts == 0 {
            return (drafts, 0);
        }
        let end = self.hist.len() - 1;
        // try long table first (rare long repeats), then the 3-gram table
        let mut slot = None;
        let mut is_long = false;
        if end >= LONG_ORDER {
            let lk = self.long_key_at(end);
            let s = Self::find_slot(&mut self.long_table, lk, self.mask, false, &mut Vec::new(), true);
            // reject a match at the current position itself: we need an
            // EARLIER occurrence to continue from.
            if let Some(idx) = s {
                if (self.long_table[idx].pos as usize) < end {
                    slot = Some(idx);
                    is_long = true;
                }
            }
        }
        if slot.is_none() {
            let k = self.key_at(end);
            let s = Self::find_slot(&mut self.table, k, self.mask, false, &mut Vec::new(), false);
            if let Some(idx) = s {
                if (self.table[idx].pos as usize) < end {
                    slot = Some(idx);
                }
            }
            is_long = false;
        }
        let Some(slot_idx) = slot else { return (drafts, 0) };
        let src_pos = {
            let s = if is_long { &self.long_table[slot_idx] } else { &self.table[slot_idx] };
            s.pos as usize
        };
        // continuation starts right AFTER the matched 3rd token
        let start = src_pos + 1;
        if start >= self.hist.len() {
            return (drafts, 0);
        }
        let src_len = self.hist.len() - start;
        let want = src_len.min(max_drafts).min(self.max_match);
        for j in 0..want {
            drafts[n] = self.hist[start + j];
            n += 1;
        }
        (drafts, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_context_drafts() {
        let mut d = SuffixDrafter::new(3, 8, 4096);
        // history: 1,2,3,4,5,1,2,3,4,5 -> the 3-gram (3,4,5) first occurred at
        // index 4; its continuation is 1,2,3,4,5, so drafts start with 1.
        let seq: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
        d.append(&seq);
        let (drafts, n) = d.draft(8);
        assert!(n >= 1, "expected at least one draft, got {n}");
        assert_eq!(drafts[0], 1, "first draft should continue the repeat");
        assert_eq!(n, 5, "full repeat continuation expected");
    }

    #[test]
    fn no_draft_on_unique_context() {
        let mut d = SuffixDrafter::new(3, 8, 4096);
        d.append(&[10, 11, 12, 13]);
        let (_, n) = d.draft(8);
        assert_eq!(n, 0);
    }
}
