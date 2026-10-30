//! Large-block cache over the system allocator, for static musl builds (the
//! Linux-static, Linux-ARM and Android binaries).
//!
//! musl's malloc serves every block above ~128 KB with a fresh `mmap` and
//! returns it with `munmap` on free. A decode step allocates and frees the
//! same large buffers (logits, activations, scratch) every token, so a musl
//! build paid two syscalls and a page fault per 4 KB of each, every time:
//! ~11,700 mmap/munmap pairs for a 64-token Qwen3.5-0.8B bench, and prefill
//! at half the glibc build's speed on the same machine. glibc avoids this by
//! raising its mmap threshold dynamically; musl has no such knob.
//!
//! Freed blocks of 1 KB and up are kept in size classes (4 per power of two)
//! and handed back to the next request of that class. Small blocks go
//! straight to musl. The cache holds at most `CAP_BYTES`; beyond that, blocks
//! are returned to the OS as before.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Blocks at least this large go through the cache. musl maps and unmaps
/// whole groups even for blocks of a few KB (~96 16 KB mappings per decode
/// token), so the cache starts at 1 KB.
const MIN_LARGE: usize = 1 << 10;
const MIN_LOG2: u32 = 10;
/// Alignment every cached block is allocated with (covers SIMD buffers).
const ALIGN: usize = 64;
/// Size classes: 4 per power of two from 1 KB to 2^(10 + CLASSES / 4) bytes.
const CLASSES: usize = 4 * 22;
/// Freed blocks kept per class.
const PER_CLASS: usize = 64;
/// Most bytes the cache holds at once.
const CAP_BYTES: usize = 256 << 20;

struct Cache {
    blocks: [[usize; PER_CLASS]; CLASSES],
    count: [u8; CLASSES],
}

pub struct LargeCache {
    cache: Mutex<Cache>,
    held: AtomicUsize,
}

impl LargeCache {
    pub const fn new() -> Self {
        LargeCache {
            cache: Mutex::new(Cache { blocks: [[0; PER_CLASS]; CLASSES], count: [0; CLASSES] }),
            held: AtomicUsize::new(0),
        }
    }
}

/// (class index, class size) for a request of `size` bytes, or None when it
/// is beyond the largest class.
fn class_of(size: usize) -> Option<(usize, usize)> {
    let size = size.max(MIN_LARGE);
    let p = usize::BITS - 1 - size.leading_zeros(); // floor(log2)
    let base = 1usize << p;
    // Quarter steps within [2^p, 2^(p+1)].
    let q = ((size - base) * 4).div_ceil(base); // 0..=4
    let (p, q) = if q == 4 { (p + 1, 0) } else { (p, q) };
    let idx = (p - MIN_LOG2) as usize * 4 + q;
    if idx >= CLASSES { return None; }
    let csize = (1usize << p) + q * ((1usize << p) / 4);
    Some((idx, csize))
}

fn cacheable(layout: &Layout) -> bool { layout.size() >= MIN_LARGE && layout.align() <= ALIGN }

unsafe impl GlobalAlloc for LargeCache {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !cacheable(&layout) { return System.alloc(layout); }
        let Some((idx, csize)) = class_of(layout.size()) else { return System.alloc(layout) };
        {
            let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if c.count[idx] > 0 {
                c.count[idx] -= 1;
                let p = c.blocks[idx][c.count[idx] as usize];
                self.held.fetch_sub(csize, Ordering::Relaxed);
                return p as *mut u8;
            }
        }
        System.alloc(Layout::from_size_align_unchecked(csize, ALIGN))
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !cacheable(&layout) || class_of(layout.size()).is_none() { return System.alloc_zeroed(layout); }
        let p = self.alloc(layout);
        // A reused block holds old data (a fresh one is already zero, but
        // which one came back is not known here).
        if !p.is_null() { std::ptr::write_bytes(p, 0, layout.size()); }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if !cacheable(&layout) { return System.dealloc(ptr, layout); }
        let Some((idx, csize)) = class_of(layout.size()) else { return System.dealloc(ptr, layout) };
        if self.held.load(Ordering::Relaxed) + csize <= CAP_BYTES {
            let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if (c.count[idx] as usize) < PER_CLASS {
                let n = c.count[idx] as usize;
                c.blocks[idx][n] = ptr as usize;
                c.count[idx] += 1;
                self.held.fetch_add(csize, Ordering::Relaxed);
                return;
            }
        }
        System.dealloc(ptr, Layout::from_size_align_unchecked(csize, ALIGN));
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_layout = Layout::from_size_align_unchecked(new_size, layout.align());
        if !cacheable(&layout) && !cacheable(&new_layout) { return System.realloc(ptr, layout, new_size); }
        // A cached-class block already has room up to its class size.
        if cacheable(&layout) && cacheable(&new_layout) {
            if let (Some((a, _)), Some((b, _))) = (class_of(layout.size()), class_of(new_size)) {
                if a == b { return ptr; }
            }
        }
        let new = self.alloc(new_layout);
        if !new.is_null() {
            std::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
            self.dealloc(ptr, layout);
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_cover_and_round_up() {
        for size in [MIN_LARGE, MIN_LARGE + 1, 80 << 10, 1 << 20, (1 << 20) + 1, 3 << 20, 100 << 20] {
            let (idx, cs) = class_of(size).unwrap();
            assert!(cs >= size, "{size}: class {cs}");
            assert!(cs < size + size / 4 + 1 || size == MIN_LARGE, "{size}: class {cs} too large");
            assert_eq!(class_of(cs).unwrap(), (idx, cs), "class size maps to itself");
        }
        assert!(class_of(usize::MAX / 2).is_none());
    }

    #[test]
    fn reuse_and_zeroing() {
        let a = LargeCache::new();
        unsafe {
            let l = Layout::from_size_align(1 << 20, 8).unwrap();
            let p = a.alloc(l);
            std::ptr::write_bytes(p, 0xAB, l.size());
            a.dealloc(p, l);
            let q = a.alloc_zeroed(l);
            assert_eq!(q, p, "same-class block reused");
            assert!(std::slice::from_raw_parts(q, l.size()).iter().all(|&b| b == 0));
            let r = a.realloc(q, l, (1 << 20) - 100);   // same class: in place
            assert_eq!(r, q);
            let s = a.realloc(r, Layout::from_size_align((1 << 20) - 100, 8).unwrap(), 4 << 20);
            assert!(!s.is_null());
            a.dealloc(s, Layout::from_size_align(4 << 20, 8).unwrap());
        }
    }
}
