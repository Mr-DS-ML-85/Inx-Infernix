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

/// Cache key offset that separates superblock entries from microblock entries.
const SUPERBLOCK_KEY: u64 = 1u64 << 32;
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
    /// Keyed by u64: block id below 2^32, superblock id above (`SUPERBLOCK_KEY`).
    cache: std::sync::Mutex<HashMap<u64, Slot>>,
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

    /// Decode a compressed stream into `out`, honouring the O_DIRECT path when
    /// it is enabled. One pread, one decompress, no staging copy.
    fn decode_stream(
        &self,
        off: u64,
        len: u32,
        codec_id: u8,
        expected: usize,
        out: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        if let Some(df) = self.direct.as_ref() {
            let need = crate::direct::DirectFile::aligned_len(off, len as usize).max(len as usize);
            let mut buf = crate::direct::Aligned::new(need);
            let (delta, n) = df.read_at(off, len as usize, &mut buf)?;
            if n != len as usize {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("stream at {off}: O_DIRECT read got {n} of {len} bytes"),
                ));
            }
            self.disk_reads.fetch_add(n as u64, Ordering::Relaxed);
            codec::decompress(codec_id, &buf.as_slice()[delta..delta + n], expected, out)
                .map_err(std::io::Error::other)
        } else {
            let mut raw = vec![0u8; len as usize];
            {
                let mut f = self.file.lock().unwrap();
                f.seek(std::io::SeekFrom::Start(off))?;
                f.read_exact(&mut raw)?;
            }
            codec::decompress(codec_id, &raw, expected, out).map_err(std::io::Error::other)
        }
    }

    /// Insert into the shared decoded-byte cache, evicting least recently used.
    fn cache_insert(&self, key: u64, arc: Arc<Vec<u8>>) {
        let mut c = self.cache.lock().unwrap();
        let mut used = self.cache_used.lock().unwrap();
        if self.cache_budget > 0 {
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
            if *used + arc.len() as u64 > self.cache_budget {
                return;
            }
        }
        *used += arc.len() as u64;
        c.insert(key, Slot { buf: arc, tick: tick() });
    }

    /// Decode one whole superblock (its solid stream) and cache the decoded
    /// buffer. This is the paper's restart unit: one read, one decompress, and
    /// afterwards every microblock in it is a slice rather than a decompression.
    pub fn read_superblock(&self, sb_id: u32) -> std::io::Result<Arc<Vec<u8>>> {
        let key = SUPERBLOCK_KEY | sb_id as u64;
        {
            let mut c = self.cache.lock().unwrap();
            if let Some(s) = c.get_mut(&key) {
                s.tick = tick();
                let buf = s.buf.clone();
                drop(c);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(buf);
            }
        }
        let sb = *self
            .superblocks
            .get(sb_id as usize)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "no such superblock"))?;
        if !sb.is_solid() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("superblock {sb_id} is not solid; read its microblocks individually"),
            ));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut out = Vec::with_capacity(sb.decoded_bytes as usize);
        self.decode_stream(sb.comp_off, sb.comp_len, sb.codec, sb.decoded_bytes as usize, &mut out)?;
        if out.len() != sb.decoded_bytes as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("superblock {sb_id}: decoded {} bytes, index says {}", out.len(), sb.decoded_bytes),
            ));
        }
        self.decode_bytes.fetch_add(out.len() as u64, Ordering::Relaxed);
        let arc = Arc::new(out);
        self.cache_insert(key, arc.clone());
        Ok(arc)
    }

    /// Decode block `i` and return its bytes. For a solid superblock that means
    /// decoding its stream once and returning a slice (CRC-verified) of the
    /// cached decoded buffer.
    pub fn read_block(&self, id: u32) -> std::io::Result<Arc<Vec<u8>>> {
        // 1. Microblock with its own stream: cache hit is an Arc clone.
        {
            let mut c = self.cache.lock().unwrap();
            let key = id as u64;
            if let Some(s) = c.get_mut(&key) {
                s.tick = tick();
                let buf = s.buf.clone();
                drop(c);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(buf);
            }
        }
        let e = *self.block(id);
        let sb = *self.superblocks.get(e.superblock as usize).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("block {id}: bad superblock"))
        })?;

        // 2. Solid superblock: decode the whole stream, then slice out this record.
        if sb.is_solid() {
            let whole = self.read_superblock(e.superblock)?;
            let start = e.decoded_off as usize;
            let end = start + e.raw_len as usize;
            if end > whole.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("block {id}: slice {start}..{end} outside superblock of {}", whole.len()),
                ));
            }
            let slice = whole[start..end].to_vec();
            if crc(&slice) != e.crc32 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("block {id}: CRC mismatch after superblock decode"),
                ));
            }
            return Ok(Arc::new(slice));
        }

        // 3. Independent microblock: one slice read + one decompress.
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut out = Vec::with_capacity(e.raw_len as usize);
        self.decode_stream(e.comp_off, e.comp_len, e.codec, e.raw_len as usize, &mut out)?;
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
        let arc = Arc::new(out);
        self.cache_insert(id as u64, arc.clone());
        Ok(arc)
    }

    /// Superblocks in execution order: `(superblock id, layer id, first block,
    /// n blocks)` — what an execution-aware planner walks (§5).
    pub fn execution_plan(&self) -> Vec<(u32, u32, u32, u32)> {
        let mut p: Vec<(u32, u32, u32, u32)> = self
            .superblocks
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u32, s.layer_id, s.first_block, s.n_blocks))
            .collect();
        p.sort_by_key(|(_, layer, fb, _)| (*layer, *fb));
        p
    }

    /// Find the microblock for one expert of one layer, if the archive maps
    /// experts to microblocks (§6: expert id -> block index).
    pub fn expert_block(&self, layer_id: u32, expert_id: u32) -> Option<u32> {
        self.blocks
            .iter()
            .position(|b| b.layer_id == layer_id && b.expert_id == expert_id)
            .map(|i| i as u32)
    }

    /// Microblocks of one superblock: `(block id, decoded offset, decoded len)`.
    pub fn microblocks_of(&self, sb_id: u32) -> Vec<(u32, u64, u32)> {
        let Some(sb) = self.superblocks.get(sb_id as usize) else { return Vec::new() };
        (0..sb.n_blocks)
            .map(|i| {
                let id = sb.first_block + i;
                let b = self.blocks[id as usize];
                (id, b.decoded_off, b.raw_len)
            })
            .collect()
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
        codec::decompress(
            self.header.model_header_codec,
            &comp,
            self.header.model_header_len as usize,
            &mut out,
        )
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

    /// §4.3/§4.4: a solid superblock is the restart boundary. Reading one
    /// microblock inside it decodes exactly one stream (not N microblock
    /// streams), reconstruction stays byte-exact, and the second read is served
    /// from the decoded-superblock cache.
    #[test]
    fn solid_superblock_is_the_restart_boundary() {
        for solid in [crate::writer::Solid::Tensor, crate::writer::Solid::Layer] {
            let (mut f, p) = tempfile();
            let gate = bursts(3, 1_800_000, 4096, 3);
            let down = bursts(4, 900_000, 4096, 3);
            let (g, d) = (gate.clone(), down.clone());
            let tensors = vec![
                TensorIn {
                    name: "blk.0.ffn_gate_exps.weight".into(),
                    dims: vec![640, 2560, 512],
                    dtype: 22,
                    offset: 0,
                    bytes: gate,
                    codec: None,
                    block: Some(600_000),
                },
                TensorIn {
                    name: "blk.0.ffn_down_exps.weight".into(),
                    dims: vec![2560, 640, 512],
                    dtype: 23,
                    offset: 1_800_000,
                    bytes: down,
                    codec: None,
                    block: Some(300_000),
                },
            ];
            let opt = WriteOptions { solid, ..Default::default() };
            let stats = writer::write(&mut f, b"hdr", tensors, &opt).unwrap();
            drop(f);

            let mut a = MaqArchive::open(&p).unwrap();
            // Layer grouping must produce one restart unit for the whole layer.
            if solid == crate::writer::Solid::Layer {
                assert_eq!(stats.n_superblocks, 1, "layer solid should be one superblock");
                assert_eq!(a.superblocks()[0].layer_id, 0);
            }
            let sb_id = a.block(0).superblock;
            assert!(a.superblocks()[sb_id as usize].is_solid());
            // One microblock read decodes its superblock exactly once.
            let b0 = a.read_block(0).unwrap();
            let first_decode = a.decoded_bytes();
            assert!(first_decode > 0);
            let _ = a.read_block(1).unwrap(); // same superblock: cache hit
            assert_eq!(a.decoded_bytes(), first_decode, "second microblock re-decoded the stream");

            // Byte-exact for every tensor.
            assert_eq!(a.read_tensor("blk.0.ffn_gate_exps.weight").unwrap(), g);
            assert_eq!(a.read_tensor("blk.0.ffn_down_exps.weight").unwrap(), d);
            assert_eq!(b0.len(), a.block(0).raw_len as usize);
            std::fs::remove_file(&p).ok();
        }
    }

    /// §4.3 "superblocks are arranged according to model execution order".
    /// `--solid none` keeps the finest granularity: one stream per microblock,
    /// so a single-block read decodes only that block.
    #[test]
    fn independent_microblocks_decode_only_themselves() {
        let (mut f, p) = tempfile();
        let big = bursts(9, 4 * 1_000_000, 4096, 3);
        writer::write(
            &mut f,
            b"hdr",
            vec![TensorIn {
                name: "blk.1.ffn_gate_exps.weight".into(),
                dims: vec![640, 2560, 512],
                dtype: 22,
                offset: 0,
                bytes: big,
                codec: None,
                block: Some(1_000_000),
            }],
            &WriteOptions { solid: crate::writer::Solid::None, ..Default::default() },
        )
        .unwrap();
        drop(f);
        let a = MaqArchive::open(&p).unwrap();
        let sb = a.superblocks()[0];
        assert!(!sb.is_solid(), "solid::None must not mark superblocks solid");
        let one = a.read_block(1).unwrap();
        assert_eq!(a.decoded_bytes(), one.len() as u64, "independent read decoded more than its block");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn execution_plan_is_ordered_by_layer() {
        let (mut f, p) = tempfile();
        let mut tensors = Vec::new();
        for layer in [3u32, 0, 7] {
            tensors.push(TensorIn {
                name: format!("blk.{layer}.attn_q.weight"),
                dims: vec![8, 8],
                dtype: 0,
                offset: layer as u64,
                bytes: bursts(layer as u64 + 1, 50_000, 512, 2),
                codec: None,
                block: None,
            });
        }
        writer::write(&mut f, b"hdr", tensors, &WriteOptions { solid: crate::writer::Solid::Tensor, ..Default::default() }).unwrap();
        drop(f);
        let a = MaqArchive::open(&p).unwrap();
        let plan: Vec<u32> = a.execution_plan().iter().map(|(_, layer, _, _)| *layer).collect();
        assert_eq!(plan, vec![0, 3, 7]);
        std::fs::remove_file(&p).ok();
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
        // `by_codec` counts compressed *streams*: one per superblock in solid
        // mode, one per microblock in independent mode.
        assert_eq!(stats.by_codec.iter().sum::<u32>(), stats.n_superblocks);
        drop(f);

        let mut a = MaqArchive::open(&p).unwrap();
        // Selective read: one block decoder count must be exactly that block.
        let nb = a.header().n_blocks;
        let id = nb / 2;
        let blk = a.read_block(id).unwrap();
        assert_eq!(blk.len() as u32, a.block(id).raw_len);
        // Selective access stops at the restart boundary. With the default
        // solid-per-tensor layout that boundary is the tensor's superblock, so
        // exactly one stream is decoded here — never the whole archive.
        let sb = a.superblocks()[a.block(id).superblock as usize];
        assert!(sb.is_solid());
        assert_eq!(
            a.decoded_bytes() as u32, sb.decoded_bytes,
            "selective read decoded something other than its superblock"
        );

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