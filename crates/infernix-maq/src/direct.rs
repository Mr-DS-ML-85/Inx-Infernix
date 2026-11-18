//! `O_DIRECT` primitives: page-aligned buffers and an aligned-window reader.
//!
//! Measured on this box (ext4/NVMe, page cache dropped between runs): buffered
//! reads of scattered 1.8 MB windows run at 0.77 GB/s (0.33 with `MADV_RANDOM`),
//! `O_DIRECT` at 3.40 GB/s (8.4 MB: 5.04). MAQ blocks are 4096-byte aligned by
//! construction, so an archive block is an exact `O_DIRECT` read: no over-read,
//! no staging copy — the property the deferred expert path needs.

use std::os::unix::io::RawFd;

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

