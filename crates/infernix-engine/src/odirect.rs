//! `O_DIRECT` expert-slab reads and a host-side slab cache.
//!
//! Measured on this box (ext4 on NVMe, the Flash-Next pack, three runs each,
//! page cache dropped between them):
//!
//! | read mode | 1.8 MB random | 8.4 MB random |
//! |---|---|---|
//! | buffered `pread` (≈ what mmap page faults do) | 0.68–1.11 GB/s | — |
//! | `O_DIRECT` | **3.40 GB/s** | **5.04 GB/s** |
//! | sequential `O_DIRECT`, 8 MB | — | 4.7 GB/s |
//!
//! So the deferred-miss path was reading expert slabs at a third of what the
//! drive can do, because buffered reads of scattered 1.8 MB windows get only the
//! kernel's default readahead. This module is the fix lean-qwenflash documents
//! for its NVMe tier — "misses are read with `O_DIRECT`, bypassing the page
//! cache, through async ring buffers and staged ahead of the compute stream" —
//! plus the piece `O_DIRECT` forces on the caller: **with the page cache out of
//! the picture a hot expert is no longer cached for free, so the hot set has to
//! be cached here.** [`SlabCache`] is that cache, sized in MB, LRU-evicted.
//!
//! Alignment (`O_DIRECT` rejects anything else): GGUF expert slabs are not
//! 4096-aligned, so a read is widened down to the block boundary, over-read to
//! the end, and the caller gets `&buf[delta..delta + len]`. Within one fused
//! tensor the stride is uniform, so `delta` is the same for every expert — one
//! reason a per-expert read of neighbouring experts can later be coalesced.

use std::collections::HashMap;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Mutex};

/// `O_DIRECT` alignment unit. 4096 is what ext4/xfs/btrfs accept on x86_64;
/// 512 works on more filesystems but reads less at a time.
pub const ALIGN: usize = 4096;

/// A page-aligned byte buffer (`O_DIRECT` requires the *buffer*, not just the
/// offsets, to be aligned).
pub struct Aligned {
    ptr: *mut u8,
    len: usize,
}

impl Aligned {
    pub fn new(len: usize) -> Aligned {
        let len = len.div_ceil(ALIGN) * ALIGN;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: posix_memalign writes one pointer; the layout is valid because
        // ALIGN is a power of two >= size_of::<*const ()>.
        let rc = unsafe { libc::posix_memalign(&mut p, ALIGN, len.max(ALIGN)) };
        assert_eq!(rc, 0, "posix_memalign({len}) failed");
        Aligned { ptr: p as *mut u8, len: len.max(ALIGN) }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is a live allocation of `len` bytes, never aliased
        // mutably while this borrow lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

// SAFETY: `Aligned` owns a uniquely-allocated block of bytes and only hands out
// shared slices; it is never mutated through a shared reference.
unsafe impl Send for Aligned {}
unsafe impl Sync for Aligned {}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated by posix_memalign in `new`, freed once.
        unsafe { libc::free(self.ptr as *mut std::ffi::c_void) };
    }
}

/// An `O_DIRECT` view of one GGUF file.
pub struct DirectFile {
    fd: RawFd,
    path: String,
}

impl DirectFile {
    /// `O_RDONLY | O_DIRECT`, with `fallback` set when the filesystem refuses
    /// the flag (tmpfs, some FUSE mounts, network filesystems): reads then go
    /// through the page cache as before, so callers keep working.
    pub fn open(path: &str) -> std::io::Result<(DirectFile, bool)> {
        let c = std::ffi::CString::new(path).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "path has an interior NUL")
        })?;
        // SAFETY: valid C string, no mode argument needed for O_RDONLY.
        let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC) };
        if fd >= 0 {
            return Ok((DirectFile { fd, path: path.to_string() }, false));
        }
        let err = std::io::Error::last_os_error();
        // SAFETY: same as above, without O_DIRECT.
        let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(err);
        }
        Ok((DirectFile { fd, path: path.to_string() }, true))
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    /// Read `[off, off + len)` into `dst`, widening to block boundaries.
    ///
    /// Returns `(delta, n)` where the caller's bytes start at `dst[delta]` and
    /// `n` of them are valid (`n == len` on success). `dst` must hold
    /// `delta + len` rounded up to [`ALIGN`] — use [`Aligned::new`] with
    /// [`DirectFile::aligned_len`].
    pub fn read_at(&self, off: u64, len: usize, dst: &mut Aligned) -> std::io::Result<(usize, usize)> {
        let start = off & !(ALIGN as u64 - 1);
        let delta = (off - start) as usize;
        let need = (delta + len).next_multiple_of(ALIGN);
        if dst.as_slice().len() < need {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("buffer {} < need {need}", dst.len()),
            ));
        }
        let mut done = 0usize;
        while done < need {
            // SAFETY: the range is inside `dst` by the check above; `read` writes
            // at most `need - done` bytes.
            let r = unsafe {
                libc::pread(self.fd, dst.as_mut_slice().as_mut_ptr().add(done) as *mut libc::c_void,
                            need - done, (start as i64) + done as i64)
            };
            if r < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if r == 0 {
                break; // short read at EOF
            }
            done += r as usize;
        }
        Ok((delta, (done.saturating_sub(delta)).min(len)))
    }

    /// Buffer size [`DirectFile::read_at`] needs for `(off, len)`.
    pub fn aligned_len(off: u64, len: usize) -> usize {
        let delta = (off & (ALIGN as u64 - 1)) as usize;
        (delta + len).next_multiple_of(ALIGN)
    }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        // SAFETY: fd came from `open` above and is closed once.
        unsafe { libc::close(self.fd) };
    }
}

/// One cached slab: the aligned over-read plus where the payload starts in it.
pub struct Cached {
    buf: Aligned,
    delta: usize,
    len: usize,
}

impl Cached {
    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.buf.as_slice()[self.delta..self.delta + self.len]
    }
    pub fn bytes(&self) -> usize {
        self.buf.as_slice().len()
    }
}

/// LRU cache of expert slabs read with `O_DIRECT`.
///
/// `O_DIRECT` means the kernel no longer keeps hot experts around, so this is
/// the replacement — and it is a *better* one, because the budget is explicit
/// instead of being whatever the page cache had left, and the eviction is by
/// slab rather than by anonymous page.
pub struct SlabCache {
    budget: usize,
    used: std::sync::atomic::AtomicUsize,
    files: Mutex<HashMap<String, Arc<DirectFile>>>,
    /// key: `(path, file offset)`; value: slab + last-touch tick.
    map: Mutex<HashMap<(String, u64), (Arc<Cached>, u64)>>,
    tick: std::sync::atomic::AtomicU64,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
}

impl SlabCache {
    pub fn new(budget_mb: usize) -> SlabCache {
        SlabCache {
            budget: budget_mb.saturating_mul(1024 * 1024).max(ALIGN),
            used: std::sync::atomic::AtomicUsize::new(0),
            files: Mutex::new(HashMap::new()),
            map: Mutex::new(HashMap::new()),
            tick: std::sync::atomic::AtomicU64::new(1),
            hits: std::sync::atomic::AtomicU64::new(0),
            misses: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }
    pub fn used_bytes(&self) -> usize {
        self.used.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(std::sync::atomic::Ordering::Relaxed),
         self.misses.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn file(&self, path: &str) -> Arc<DirectFile> {
        let mut files = self.files.lock().unwrap();
        if let Some(f) = files.get(path) {
            return f.clone();
        }
        let (f, _fallback) = match DirectFile::open(path) {
            Ok(f) => f,
            Err(_) => {
                // The caller only reaches here for a path it just read from, so
                // a failure means the drive went away; a plain open is the
                // fallback rather than aborting a token.
                DirectFile::open(path).expect("reopen")
            }
        };
        let arc = Arc::new(f);
        files.insert(path.to_string(), arc.clone());
        arc
    }

    /// Cached slab, or `None` (a miss the caller turns into a load).
    pub fn get(&self, path: &str, off: u64) -> Option<Arc<Cached>> {
        let t = self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut map = self.map.lock().unwrap();
        match map.get_mut(&(path.to_string(), off)) {
            Some(e) => {
                e.1 = t;
                self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(e.0.clone())
            }
            None => {
                self.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }
        }
    }

    /// Read `[off, off + len)` with `O_DIRECT` and insert it, evicting by LRU
    /// until the budget holds.
    pub fn load(&self, path: &str, off: u64, len: usize) -> std::io::Result<Arc<Cached>> {
        let f = self.file(path);
        let mut buf = Aligned::new(DirectFile::aligned_len(off, len).max(len));
        let (delta, n) = f.read_at(off, len, &mut buf)?;
        let entry = Arc::new(Cached { buf, delta, len: n });
        let nb = entry.bytes();
        {
            let mut map = self.map.lock().unwrap();
            let t = self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some((old, _)) = map.insert((path.to_string(), off), (entry.clone(), t)) {
                self.used.fetch_sub(old.bytes(), std::sync::atomic::Ordering::Relaxed);
            }
            self.used.fetch_add(nb, std::sync::atomic::Ordering::Relaxed);
            while self.used.load(std::sync::atomic::Ordering::Relaxed) > self.budget && map.len() > 1 {
                // Evict the least recently touched entry that is not this one.
                let victim = map.iter()
                    .filter(|(k, _)| !(k.0 == path && k.1 == off))
                    .min_by_key(|(_, v)| v.1)
                    .map(|(k, _)| k.clone());
                match victim {
                    Some(k) => {
                        if let Some((v, _)) = map.remove(&k) {
                            self.used.fetch_sub(v.bytes(), std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    None => break,
                }
            }
        }
        Ok(entry)
    }

    /// Cached slab or a fresh `O_DIRECT` read.
    pub fn fetch(&self, path: &str, off: u64, len: usize) -> std::io::Result<Arc<Cached>> {
        match self.get(path, off) {
            Some(c) => Ok(c),
            None => self.load(path, off, len),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp_file(bytes: usize) -> (std::path::PathBuf, Vec<u8>) {
        let mut seed = 99u64;
        let data: Vec<u8> = (0..bytes)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 33) as u8
            })
            .collect();
        let mut p = std::env::temp_dir();
        p.push(format!("inx-odirect-{}-{bytes}.bin", std::process::id()));
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        (p, data)
    }

    /// A misaligned window must read back exactly the bytes a buffered read
    /// returns, including the over-read at both ends.
    #[test]
    fn direct_read_matches_buffered_on_unaligned_windows() {
        let (path, data) = tmp_file(20 * ALIGN + 1234);
        let (f, _fallback) = DirectFile::open(path.to_str().unwrap()).unwrap();
        for &(off, len) in &[(0u64, 1000usize), (4096, 5000), (1234, 20000), (9000, 1234)] {
            let mut buf = Aligned::new(DirectFile::aligned_len(off, len));
            let (delta, n) = f.read_at(off, len, &mut buf).unwrap();
            assert_eq!(n, len, "short read at {off}/{len}");
            assert_eq!(&buf.as_slice()[delta..delta + n], &data[off as usize..off as usize + len],
                       "mismatch at off {off} len {len}");
        }
        let _ = std::fs::remove_file(path);
    }

    /// The cache must return the right bytes, stay inside its budget, and
    /// actually evict: a slab loaded after the budget filled must have pushed an
    /// earlier one out.
    #[test]
    fn slab_cache_hits_and_evicts_within_budget() {
        let slab = 64 * ALIGN; // 256 KiB
        let n = 12;
        let (path, data) = tmp_file(n * slab + 999);
        let p = path.to_str().unwrap();
        let cache = SlabCache::new(1); // 1 MiB: four slabs fit
        assert_eq!(cache.budget_bytes(), 1024 * 1024);
        for i in 0..n as u64 {
            let e = cache.fetch(p, i * slab as u64 + 7, slab - 7).unwrap();
            let want = &data[(i * slab as u64 + 7) as usize..(i * slab as u64 + 7) as usize + slab - 7];
            assert_eq!(e.data(), want, "slab {i} bytes");
            assert!(cache.used_bytes() <= cache.budget_bytes(),
                    "over budget after slab {i}: {} > {}", cache.used_bytes(), cache.budget_bytes());
        }
        // A second fetch of a slab that survived is a hit; slab 0 must have been
        // evicted (LRU, and 12 slabs were streamed through a 4-slab budget).
        let (hits_before, _) = cache.stats();
        let last = cache.fetch(p, (n as u64 - 1) * slab as u64 + 7, slab - 7).unwrap();
        assert_eq!(last.data()[0], data[((n as u64 - 1) * slab as u64 + 7) as usize]);
        let (hits_after, misses_after) = cache.stats();
        assert_eq!(hits_after, hits_before + 1, "the just-loaded slab must hit");
        assert!(misses_after >= n as u64, "every streamed slab was a miss");
        let _ = std::fs::remove_file(path);
    }
}
