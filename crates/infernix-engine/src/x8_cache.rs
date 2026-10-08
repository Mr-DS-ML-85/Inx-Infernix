//! On-disk cache of Q4_K expert slabs repacked into the interleaved
//! `block_q4_Kx8` layout (`<model>.gguf.inx-q4kx8`).
//!
//! The 8-row repacked GEMV is the fastest host kernel for routed experts, but
//! the repack mutates the slab, so it used to require `--no-mmap`: an owned
//! copy of every expert in anonymous RAM. On a 35B MoE that is ~20 GB, which
//! does not fit next to the rest of the system on a 32 GB machine and swaps.
//! Writing the repacked bytes once to a sidecar file and memory-mapping it
//! read-only gives the repacked kernel with the mmap memory model instead:
//! clean, page-cache backed, evictable pages and no anonymous copy.
//!
//! The GGUF itself stays mapped too. The GPU expert cache promotes from the
//! original (GGUF-order) bytes, the host kernels read the repacked view, so the
//! two no longer exclude each other.
//!
//! Layout: a header padded to 4 KiB, then each slab at a 4 KiB-aligned offset.
//! The header pins the source file (size + mtime) and every slab (name,
//! offset, length); any mismatch rebuilds the file.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

use infernix_core::{InfernixError, Result};
use infernix_model::{GgufReader, Mmap};

const MAGIC: &[u8; 8] = b"INXQ4KX8";
const VERSION: u32 = 1;
const ALIGN: usize = 4096;

/// One Q4_K expert slab to repack: GGUF tensor name, experts, stride, geometry.
#[derive(Clone, Debug)]
pub(crate) struct X8Slab {
    pub name: String,
    pub n_expert: usize,
    pub expert_stride: usize,
    pub rows: usize,
    pub cols: usize,
}

/// The mapped sidecar and where each repacked slab lives in it.
pub(crate) struct X8Cache {
    pub map: Arc<Mmap>,
    index: HashMap<String, (usize, usize)>,
}

impl X8Cache {
    /// Byte range of `name`'s repacked slab, if it is in the cache.
    pub fn range(&self, name: &str) -> Option<(usize, usize)> {
        self.index.get(name).copied()
    }

    /// Map `<gguf>.inx-q4kx8`, building it first if it is missing or stale.
    pub fn open_or_build(gguf: &GgufReader, slabs: &[X8Slab]) -> Result<Self> {
        let path = format!("{}.inx-q4kx8", gguf.path);
        let src = source_id(&gguf.path)?;
        if let Some(c) = Self::try_open(&path, src, slabs)? {
            return Ok(c);
        }
        Self::build(gguf, &path, src, slabs)?;
        Self::try_open(&path, src, slabs)?.ok_or_else(|| InfernixError::ModelLoadError(
            format!("{path}: freshly built repack cache failed validation")))
    }

    fn try_open(path: &str, src: (u64, u64), slabs: &[X8Slab]) -> Result<Option<Self>> {
        let Ok(f) = std::fs::File::open(path) else { return Ok(None) };
        // SAFETY: the file is only ever replaced by an atomic rename, never
        // written in place, so the mapping cannot change under us.
        let map = match unsafe { Mmap::map(&f) } { Ok(m) => m, Err(_) => return Ok(None) };
        let Some(index) = parse_header(&map, src) else { return Ok(None) };
        for s in slabs {
            match index.get(&s.name) {
                Some(&(off, len)) if len == s.n_expert * s.expert_stride
                    && off + len <= map.len() => {}
                _ => return Ok(None),
            }
        }
        Ok(Some(Self { map: Arc::new(map), index }))
    }

    fn build(gguf: &GgufReader, path: &str, src: (u64, u64), slabs: &[X8Slab]) -> Result<()> {
        let io = |e: std::io::Error| InfernixError::ModelLoadError(format!("{path}: {e}"));
        let total: usize = slabs.iter().map(|s| s.n_expert * s.expert_stride).sum();
        eprintln!("[repack] building {} ({:.1} GB, one-time) ...", path, total as f64 / 1e9);
        let t0 = std::time::Instant::now();

        // Header first, so offsets are known: entries are laid out in order.
        let hlen = header_len(slabs.iter().map(|s| s.name.len()));
        let mut entries = Vec::with_capacity(slabs.len());
        let mut off = hlen;
        for s in slabs {
            let len = s.n_expert * s.expert_stride;
            entries.push((s.name.clone(), off, len));
            off = (off + len).div_ceil(ALIGN) * ALIGN;
        }
        let header = encode_header(src, hlen, &entries);

        let tmp = format!("{path}.tmp");
        let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp).map_err(io)?);
        f.write_all(&header).map_err(io)?;
        let mut pos = hlen;
        let mut buf: Vec<u8> = Vec::new();
        for (s, &(_, off, len)) in slabs.iter().zip(&entries) {
            if off > pos {
                f.write_all(&vec![0u8; off - pos]).map_err(io)?;
                pos = off;
            }
            buf.clear();
            buf.extend_from_slice(gguf.tensor_bytes(&s.name)?);
            if buf.len() != len || !crate::cpu_moe::repack_q4k_slab_inplace(
                &mut buf, s.n_expert, s.expert_stride, s.rows, s.cols)
            {
                let _ = std::fs::remove_file(&tmp);
                return Err(InfernixError::ModelLoadError(format!(
                    "{}: cannot repack (len {} vs {len}, rows {}, cols {})",
                    s.name, buf.len(), s.rows, s.cols)));
            }
            f.write_all(&buf).map_err(io)?;
            pos += len;
        }
        f.flush().map_err(io)?;
        f.into_inner().map_err(|e| io(e.into_error()))?.sync_all().map_err(io)?;
        std::fs::rename(&tmp, path).map_err(io)?;
        eprintln!("[repack] wrote {path} in {:.1}s", t0.elapsed().as_secs_f64());
        Ok(())
    }
}

/// (size, mtime seconds) of the source GGUF: a changed model invalidates the cache.
fn source_id(path: &str) -> Result<(u64, u64)> {
    let md = std::fs::metadata(path)
        .map_err(|e| InfernixError::ModelLoadError(format!("{path}: {e}")))?;
    let mtime = md.modified().ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs()).unwrap_or(0);
    Ok((md.len(), mtime))
}

/// Fixed fields (36 B) + per entry (18 B + name), rounded up to `ALIGN`.
fn header_len(names: impl Iterator<Item = usize>) -> usize {
    (36 + names.map(|n| 18 + n).sum::<usize>()).div_ceil(ALIGN) * ALIGN
}

fn encode_header(src: (u64, u64), hlen: usize, entries: &[(String, usize, usize)]) -> Vec<u8> {
    let mut h = Vec::with_capacity(hlen);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&src.0.to_le_bytes());
    h.extend_from_slice(&src.1.to_le_bytes());
    h.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    h.extend_from_slice(&(hlen as u32).to_le_bytes());
    for (name, off, len) in entries {
        let nb = name.as_bytes();
        h.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        h.extend_from_slice(nb);
        h.extend_from_slice(&(*off as u64).to_le_bytes());
        h.extend_from_slice(&(*len as u64).to_le_bytes());
    }
    debug_assert!(h.len() <= hlen);
    h.resize(hlen, 0);
    h
}

fn parse_header(map: &[u8], src: (u64, u64)) -> Option<HashMap<String, (usize, usize)>> {
    if map.len() < 36 || &map[..8] != MAGIC { return None; }
    let rd = |o: usize, n: usize| -> Option<&[u8]> { map.get(o..o + n) };
    let u32_at = |o: usize| rd(o, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let u64_at = |o: usize| rd(o, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    if u32_at(8)? != VERSION || u64_at(12)? != src.0 || u64_at(20)? != src.1 { return None; }
    let n = u32_at(28)? as usize;
    let hlen = u32_at(32)? as usize;
    if hlen % ALIGN != 0 || hlen > map.len() { return None; }
    let mut o = 36;
    let mut index = HashMap::with_capacity(n);
    for _ in 0..n {
        let nl = u16::from_le_bytes(rd(o, 2)?.try_into().ok()?) as usize;
        let name = std::str::from_utf8(rd(o + 2, nl)?).ok()?.to_string();
        let off = u64_at(o + 2 + nl)? as usize;
        let len = u64_at(o + 10 + nl)? as usize;
        if off % ALIGN != 0 || off < hlen { return None; }
        index.insert(name, (off, len));
        o += 18 + nl;
        if o > hlen { return None; }
    }
    Some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let e = vec![("blk.0.ffn_gate_exps.weight".to_string(), 4096usize, 1000usize),
                     ("blk.0.ffn_up_exps.weight".to_string(), 8192, 1000)];
        let hlen = header_len(e.iter().map(|x| x.0.len()));
        let h = encode_header((123, 456), hlen, &e);
        let idx = parse_header(&h, (123, 456)).unwrap();
        assert_eq!(idx["blk.0.ffn_up_exps.weight"], (8192, 1000));
        assert!(parse_header(&h, (124, 456)).is_none(), "stale source must be rejected");
    }
}
