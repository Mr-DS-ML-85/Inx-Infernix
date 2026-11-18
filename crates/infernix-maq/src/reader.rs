//! MAQ reader: selective decompression over an archive.
//!
//! The contract that matters: `read_block(i)` decodes exactly block `i` and no
//! other block. There is no stream state, no dictionary to seed, and the index
//! is fully materialised on open — so a block in the middle of a 70 GB model is
//! one mmap slice plus one decompress call, and it is *checkable*: the decoded
//! bytes are CRC-checked against the raw bytes recorded at conversion time.
//!
//! The LRU decode cache is the runtime analog of the paper's "adaptive
//! decompressed cache" — Tier 1 (RAM), budgeted in bytes, with hit/miss
//! counters so the execution planner can tune the tier against actual reuse.

use crate::codec;
use crate::format::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A decoded block. The reader hands out cheap clones of the payload; the cache
/// owns one copy an an LRU timestamp.
struct Slot {
    buf: Arc<Vec<u8>>,
    tick: u64,
}

pub struct MaqArchive<F: std::io::Read + std::io::Seek + Send + Sync + 'static> {
    file: std::sync::Mutex<F>,
    header: FileHeader,
    tensors: Vec<TensorEntry>,
    by_name: HashMap<String, u32>,
    superblocks: Vec<SuperblockEntry>,
    blocks: Vec<BlockEntry>,
    /// Decoded-block cache, keyed by block id.
    cache: std::sync::Mutex<HashMap<u32, Slot>>,
    cache_budget: u64,
    cache_used: std::sync::Mutex<u64>,
    hits: AtomicU64,
    misses: AtomicU64,
    decode_bytes: AtomicU64,
    /// Set by [`MaqArchive::open_direct`]: block reads bypass the page cache.
    /// Blocks are 4096-aligned in the archive, so the read needs no widening and
    /// no staging copy — the compressed bytes go straight into the decoder.
    /// Shared without a lock on purpose: `pread` never touches the file offset,
    /// so several expert slabs can be in flight at once. Serialising them was
    /// measured at 1.2 GB/s against 3.4-5.0 for the same reads with depth.
    direct: Option<std::sync::Arc<crate::direct::DirectFile>>,
    /// Expert slab reads (one block = one expert) that came from disk.
    disk_reads: AtomicU64,
}

impl MaqArchive<std::fs::File> {
    /// Open an archive on disk and materialise the index.
    pub fn open(path: &str) -> std::io::Result<MaqArchive<std::fs::File>> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Self::from_reader(file, len)
    }

    /// Open with `O_DIRECT` block reads (falls back to buffered silently when
    /// the filesystem refuses the flag). Also budgets the decoded-block cache.
    pub fn open_direct(path: &str, cache_mb: usize) -> std::io::Result<MaqArchive<std::fs::File>> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        let mut a = Self::from_reader(file, len)?;
        match crate::direct::DirectFile::open(path) {
            Ok((f, fallback)) => {
                if !fallback {
                    a.direct = Some(std::sync::Arc::new(f));
                }
            }
            Err(e) => eprintln!("[maq] O_DIRECT unavailable for {path}: {e}"),
        }
        let mb = if cache_mb == 0 {
            std::env::var("INX_MAQ_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
        } else {
            cache_mb
        };
        a.cache_budget = mb as u64 * 1024 * 1024;
        Ok(a)
    }

    /// Is this archive reading blocks with `O_DIRECT`?
    pub fn direct_enabled(&self) -> bool {
        self.direct.is_some()
    }
    pub fn disk_reads(&self) -> u64 {
        self.disk_reads.load(Ordering::Relaxed)
    }
}

impl<F: std::io::Read + std::io::Seek + Send + Sync + 'static> MaqArchive<F> {
    pub fn from_reader(mut file: F, file_len: u64) -> std::io::Result<MaqArchive<F>> {
        let mut hb = [0u8; HEADER_LEN];
        file.read_exact(&mut hb)?;
        let header = FileHeader::decode(&hb)?;
        // The trailer offset is explicit in the header (the payload is written
        // first so the converter can stream), and it is checked against the file
        // length before any read.
        let hdr_end = HEADER_LEN as u64 + header.model_header_stored;
        if header.index_off < hdr_end || header.index_off > file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("index offset {} outside the file (header ends {hdr_end}, file {file_len})",
                        header.index_off),
            ));
        }
        file.seek(std::io::SeekFrom::Start(header.index_off))?;

        let mut tensors = Vec::with_capacity(header.n_tensors as usize);
        for _ in 0..header.n_tensors {
            let t = TensorEntry::read(&mut file)?;
            tensors.push(t);
        }
        let superblock_off = header.index_off + tensors.iter().map(|t| t.encoded_len()).sum::<u64>();
        file.seek(std::io::SeekFrom::Start(superblock_off))?;
        let mut superblocks = Vec::with_capacity(header.n_superblocks as usize);
        let mut sb = [0u8; SUPERBLOCK_ENTRY];
        for _ in 0..header.n_superblocks {
            file.read_exact(&mut sb)?;
            superblocks.push(SuperblockEntry::decode(&sb));
        }
        let block_off = superblock_off + header.n_superblocks as u64 * SUPERBLOCK_ENTRY as u64;
        file.seek(std::io::SeekFrom::Start(block_off))?;
        let mut blocks = Vec::with_capacity(header.n_blocks as usize);
        let mut be = [0u8; BLOCK_ENTRY];
        for _ in 0..header.n_blocks {
            file.read_exact(&mut be)?;
            blocks.push(BlockEntry::decode(&be));
        }
        let payload_end = block_off + header.n_blocks as u64 * BLOCK_ENTRY as u64;
        if payload_end > file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("index points past the end of the file ({payload_end} > {file_len})"),
            ));
        }

        let mut by_name = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            by_name.insert(t.name.clone(), i as u32);
        }

        Ok(MaqArchive {
            file: std::sync::Mutex::new(file),
            header,
            tensors,
            by_name,
            superblocks,
            blocks,
            cache: std::sync::Mutex::new(HashMap::new()),
            cache_budget: 0, // no cache until set_cache_budget
            cache_used: std::sync::Mutex::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            decode_bytes: AtomicU64::new(0),
            direct: None,
            disk_reads: AtomicU64::new(0),
        })
    }

    pub fn header(&self) -> &FileHeader {
        &self.header
    }
    pub fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }
    pub fn superblocks(&self) -> &[SuperblockEntry] {
        &self.superblocks
    }
    pub fn block(&self, id: u32) -> &BlockEntry {
        &self.blocks[id as usize]
    }
    /// The GGUF tensor name -> directory entry.
    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.by_name.get(name).map(|&i| &self.tensors[i as usize])
    }
    /// Superblock span: `(first_block, n_blocks)` for the group `i`.
    pub fn superblock_span(&self, i: usize) -> Option<(u32, u32)> {
        self.superblocks.get(i).map(|s| (s.first_block, s.n_blocks))
    }

    /// Size (bytes) of the decoded-block cache. Unbounded at 0 (default), which
    /// is correct for working sets that fit in RAM.
    pub fn set_cache_budget(&mut self, bytes: u64) {
        self.cache_budget = bytes;
    }
    pub fn cache_budget_mb(&self) -> u64 {
        self.cache_budget / (1024 * 1024)
    }
    pub fn cache_stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
    pub fn decoded_bytes(&self) -> u64 {
        self.decode_bytes.load(Ordering::Relaxed)
    }

    /// Decode block `i` and return its bytes. The only read from the payload
    /// is the one compressed slice; the CRC is checked against conversion time.
    /// A cache hit copies nothing — the payload is shared.
    pub fn read_block(&self, id: u32) -> std::io::Result<Arc<Vec<u8>>> {
        // 1. Cache hit: an Arc clone, no decode, no copy.
        {
            let mut c = self.cache.lock().unwrap();
            if let Some(s) = c.get_mut(&id) {
                s.tick = tick();
                let buf = s.buf.clone();
                drop(c);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(buf);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);

        // 2. One slice read + one decompress. With O_DIRECT the compressed bytes
        //    land in an aligned buffer and are decoded straight out of it: no
        //    copy, no page cache, one 4096-aligned pread.
        let e = *self.block(id);
        let mut out = Vec::with_capacity(e.raw_len as usize);
        if let Some(df) = self.direct.as_ref() {
            let need = crate::direct::DirectFile::aligned_len(e.comp_off, e.comp_len as usize)
                .max(e.comp_len as usize);
            let mut buf = crate::direct::Aligned::new(need);
            let n = {
                let (delta, n) = df.read_at(e.comp_off, e.comp_len as usize, &mut buf)?;
                if n != e.comp_len as usize {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!("block {id}: O_DIRECT read got {n} of {} bytes", e.comp_len),
                    ));
                }
                self.disk_reads.fetch_add(n as u64, Ordering::Relaxed);
                delta + n
            };
            let (delta, _) = (n - e.comp_len as usize, n);
            codec::decompress(e.codec, &buf.as_slice()[delta..n], &mut out)
                .map_err(std::io::Error::other)?;
        } else {
            let mut raw = vec![0u8; e.comp_len as usize];
            {
                let mut f = self.file.lock().unwrap();
                f.seek(std::io::SeekFrom::Start(e.comp_off))?;
                f.read_exact(&mut raw)?;
            }
            codec::decompress(e.codec, &raw, &mut out)
                .map_err(std::io::Error::other)?;
        }
        if out.len() != e.raw_len as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("block {id}: decoded {} bytes, index says {}", out.len(), e.raw_len),
            ));
        }
        if crc(&out) != e.crc32 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("block {id}: CRC mismatch ({:#x} != {:#x})", crc(&out), e.crc32),
            ));
        }
        self.decode_bytes.fetch_add(out.len() as u64, Ordering::Relaxed);

        // 3. Cache insert with LRU eviction under the budget.
        let arc = Arc::new(out);
        if self.cache_budget > 0 {
            let mut c = self.cache.lock().unwrap();
            let mut used = self.cache_used.lock().unwrap();
            while *used + arc.len() as u64 > self.cache_budget && !c.is_empty() {
                let victim = c.iter().min_by_key(|(_, s)| s.tick).map(|(k, _)| *k);
                match victim {
                    Some(k) => {
                        if let Some(v) = c.remove(&k) {
                            *used -= v.buf.len() as u64;
                        }
                    }
                    None => break,
                }
            }
            if *used + arc.len() as u64 <= self.cache_budget {
                *used += arc.len() as u64;
                c.insert(id, Slot { buf: arc.clone(), tick: tick() });
            }
        } else {
            // Unbounded cache: the working set is assumed to fit in RAM.
            let mut c = self.cache.lock().unwrap();
            *self.cache_used.lock().unwrap() += arc.len() as u64;
            c.insert(id, Slot { buf: arc.clone(), tick: tick() });
        }
        Ok(arc)
    }

    /// Reconstruct one tensor's bytes by decoding its blocks in order.
    pub fn read_tensor(&self, name: &str) -> std::io::Result<Vec<u8>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("no tensor {name}")))?;
        let mut out = Vec::with_capacity(t.raw_bytes as usize);
        for i in 0..t.n_blocks {
            out.extend_from_slice(&self.read_block(t.first_block + i)?);
        }
        Ok(out)
    }

    /// The archive's decompressed model header region (everything before the
    /// first tensor payload in the source file).
    pub fn model_header(&self) -> std::io::Result<Vec<u8>> {
        let mut comp = vec![0u8; self.header.model_header_stored as usize];
        {
            let mut f = self.file.lock().unwrap();
            f.seek(std::io::SeekFrom::Start(HEADER_LEN as u64))?;
            f.read_exact(&mut comp)?;
        }
        let mut out = Vec::with_capacity(self.header.model_header_len as usize);
        codec::decompress(self.header.model_header_codec, &comp, &mut out)
            .map_err(std::io::Error::other)?;
        if out.len() != self.header.model_header_len as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "model header decoded to the wrong length",
            ));
        }
        if crc(&out) != self.header.model_header_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "model header CRC mismatch",
            ));
        }
        Ok(out)
    }

    /// Rebuild the original file, byte for byte: header region, then each
    /// tensor at its recorded offset. The output differs from the source only
    /// if the source file had bytes MAQ did not record (inter-tensor padding is
    /// part of the source header region only if it precedes the first tensor;
    /// block padding between tensors is not preserved — see extract docs).
    pub fn extract<W: std::io::Write + std::io::Seek>(&self, out: &mut W) -> std::io::Result<u64> {
        let hdr = self.model_header()?;
        out.write_all(&hdr)?;
        let mut tensors: Vec<&TensorEntry> = self.tensors.iter().collect();
        tensors.sort_by_key(|t| t.offset);
        let mut cursor = 0u64;
        for t in &tensors {
            if t.offset < cursor {
                // Overlapping tensors cannot happen in a valid GGUF; the entry
                // would have failed conversion. Guard anyway.
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "overlapping tensors"));
            }
            while cursor < t.offset {
                out.write_all(&[0u8])?;
                cursor += 1;
            }
            let bytes = self.read_tensor(&t.name)?;
            out.write_all(&bytes)?;
            cursor += bytes.len() as u64;
        }
        Ok(out.stream_position()?)
    }
}

impl TensorEntry {
    /// Serialized size, needed to place the sections after the directory.
    pub fn encoded_len(&self) -> u64 {
        2 + self.name.len() as u64 + 4 + 1 + 4 * 8 + 8 + 8 + 4 + 4 + 1 + 4
    }
}

fn tick() -> u64 {
    use std::sync::atomic::AtomicU64;
    static T: AtomicU64 = AtomicU64::new(1);
    T.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{self, TensorIn, WriteOptions};
    use std::io::{Seek, Write};

    fn tempfile() -> (std::fs::File, String) {
        // Unique per call: the tests run in parallel threads of one process.
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "maq-test-{}-{}.maq",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let f = std::fs::File::create(&p).unwrap();
        (f, p.to_string_lossy().into_owned())
    }

    fn bursts(seed: u64, n: usize, unit: usize, repeats: usize) -> Vec<u8> {
        // Semi-compressible: short random bursts repeated, like quantized rows.
        let mut s = seed;
        let mut v = Vec::with_capacity(n);
        let mut burst = Vec::new();
        for i in 0..n {
            if i % unit == 0 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                burst = (0..unit).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); (s >> 33) as u8 }).collect();
                let base = burst.clone();
                for _ in 1..repeats { burst.extend_from_slice(&base[..unit]); }
            }
            v.push(burst[i % unit]);
        }
        v
    }

    #[test]
    fn roundtrip_is_byte_exact_and_selective() {
        let (mut f, p) = tempfile();
        let expert_bytes = bursts(2, 3 * 1_770_000, 4096, 4);
        let exact = expert_bytes.clone();
        let tensors = vec![
            TensorIn {
                name: "tok_embeddings.weight".into(),
                dims: vec![2560, 248320],
                dtype: 10,
                offset: 0,
                bytes: bursts(1, 64 * 1024, 256, 2),
                codec: None,
                block: None,
            },
            TensorIn {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![640, 2560, 512],
                dtype: 22,
                offset: 64 * 1024,
                // Three expert slabs of 1.8 MiB each; one block per expert, the
                // way the converter lays out a 3-D MoE tensor.
                bytes: expert_bytes.clone(),
                codec: None,
                block: Some(expert_bytes.len() / 3),
            },
        ];
        let header: &[u8] = b"GGUF fake header with metadata\0padding\0\0";
        let stats = writer::write(&mut f, header, tensors, &WriteOptions::default()).unwrap();
        assert_eq!(stats.by_codec.iter().sum::<u32>(), stats.n_blocks);
        drop(f);

        let mut a = MaqArchive::open(&p).unwrap();
        // Selective read: one block decoder count must be exactly that block.
        let nb = a.header().n_blocks;
        let id = nb / 2;
        let blk = a.read_block(id).unwrap();
        assert_eq!(blk.len() as u32, a.block(id).raw_len);
        // The only decoded bytes are the header + this block.
        assert_eq!(a.decoded_bytes() as usize, blk.len(), "selective read decoded more than one block");

        // Byte-exact tensor reconstruction.
        let name = "blk.0.ffn_gate_exps.weight";
        let got = a.read_tensor(name).unwrap();
        assert_eq!(got.len(), exact.len());
        assert_eq!(got, exact, "tensor payload changed bytes");

        // The cache path returns the same bytes, counted as a hit.
        let (h0, m0) = a.cache_stats();
        let again = a.read_block(id).unwrap();
        assert_eq!(*again, *blk);
        let (h1, m1) = a.cache_stats();
        assert_eq!((h1, m1), (h0 + 1, m0));

        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn extract_rebuilds_the_source_file() {
        let (mut f, p) = tempfile();
        let t = TensorIn {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2560, 2560],
            dtype: 12,
            offset: 0x1_0000, // inter-tensor padding the source cannot have
            bytes: bursts(9, 48 * 1024, 128, 6),
            codec: None,
            block: None,
        };
        let header = b"GGUF\0\0\0\0fake metadata region sized 48 bytes exact____";
        writer::write(&mut f, header, vec![t], &WriteOptions::default()).unwrap();
        drop(f);

        let a = MaqArchive::open(&p).unwrap();
        let mut out = std::io::Cursor::new(Vec::new());
        let n = a.extract(&mut out).unwrap();
        let pad = 0x1_0000u64;
        assert_eq!(n, header.len() as u64 + pad + 48 * 1024);
        let bytes = out.into_inner();
        assert_eq!(&bytes[..header.len()], header);
        // Inter-tensor alignment padding is written as zeros: a GGUF's padding
        // is zeros too, so the rebuilt file matches the source.
        assert!(bytes[header.len()..header.len() + pad as usize].iter().all(|b| *b == 0));
        assert_eq!(&bytes[header.len() + pad as usize..], &bursts(9, 48 * 1024, 128, 6)[..]);
        std::fs::remove_file(p).unwrap();
    }
}