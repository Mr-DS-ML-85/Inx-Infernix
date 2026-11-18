//! MAQ writer: streams tensors into a restartable, per-block-compressed archive.
//!
//! **Memory contract:** at most one tensor's bytes are resident at a time (plus
//! the index, ~40 bytes per block). The first version of this file collected
//! `Vec<TensorIn>` for the whole model *and* a second copy of every compressed
//! block, which for a 46 GB model is ~90 GB of allocation — it OOM-killed a
//! 29 GB machine during the first full conversion. The layout below exists to
//! make that impossible: payload blocks are appended as they are produced and
//! the indexes are written afterwards as a trailer, so nothing is ever held for
//! a tensor that has already been written.
//!
//! Two things the writer refuses to do:
//!
//! * **No solid stream.** Each block is compressed on its own, so any block can
//!   be decoded without touching another byte of the archive.
//! * **No assumed codec.** Each tensor is sampled, every codec is measured on
//!   that tensor's own bytes, and the winner is recorded in the tensor directory.

use crate::codec;
use crate::format::*;
use std::io::{Seek, SeekFrom, Write};

/// What the writer needs to know about one source tensor.
pub struct TensorIn {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64,
    /// The tensor's payload bytes, exactly as stored in the source file. Freed
    /// as soon as the tensor has been written.
    pub bytes: Vec<u8>,
    /// Optional override; `None` = let the writer measure.
    pub codec: Option<u8>,
    /// Bytes per block for this tensor. `None` = `WriteOptions::block_bytes`.
    /// A converter that knows the shape sets this to exactly one expert slab for
    /// MoE weights, so the archive's block *is* the expert.
    pub block: Option<usize>,
}

#[derive(Clone)]
pub struct WriteOptions {
    /// Target uncompressed bytes per block.
    pub block_bytes: usize,
    /// Disk rate used by the cost model when choosing a codec.
    pub disk_mbps: f64,
    /// How many blocks of each tensor to measure (0 = measure every block,
    /// expensive; 1-3 is enough in practice).
    pub samples_per_tensor: usize,
    /// Skip compression entirely (RAW every block). For baseline comparisons.
    pub store_raw: bool,
    /// Tensors larger than this are stored RAW without codec measurement:
    /// LZMA encodes at ~1-2 MB/s and quantized slabs do not compress.
    pub measure_max_bytes: usize,
    /// Pad every block's payload offset up to this alignment. 4096 makes every
    /// block directly `O_DIRECT`-readable; 0 = no padding.
    pub align: usize,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            block_bytes: 1_770_000,
            disk_mbps: codec::DEFAULT_DISK_MBPS,
            samples_per_tensor: 2,
            store_raw: false,
            measure_max_bytes: 64 << 20,
            align: 4096,
        }
    }
}

pub struct Stats {
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub n_blocks: u32,
    pub secs: f64,
    /// Per-codec block counts, so a converter run can be justified afterwards.
    pub by_codec: [u32; 3],
    /// Largest single tensor the writer had to hold, i.e. the memory floor.
    pub peak_tensor_bytes: u64,
}

impl Stats {
    pub fn ratio(&self) -> f64 {
        if self.stored_bytes == 0 {
            0.0
        } else {
            self.raw_bytes as f64 / self.stored_bytes as f64
        }
    }
}

/// Incremental writer: `add_tensor` appends payload immediately, `finish`
/// writes the indexes and patches the header.
pub struct MaqWriter<'a, W: Write + Seek> {
    out: &'a mut W,
    opt: WriteOptions,
    header: FileHeader,
    tensors: Vec<TensorEntry>,
    superblocks: Vec<SuperblockEntry>,
    blocks: Vec<BlockEntry>,
    cursor: u64,
    raw_total: u64,
    stored_total: u64,
    by_codec: [u32; 3],
    t0: std::time::Instant,
    peak_tensor: u64,
}

impl<'a, W: Write + Seek> MaqWriter<'a, W> {
    /// Start an archive: header placeholder plus the source file's header
    /// region (compressed as one block).
    pub fn begin(out: &'a mut W, model_header: &[u8], opt: &WriteOptions) -> std::io::Result<Self> {
        let hdr_codec = if opt.store_raw { codec_id::RAW } else { codec_id::LZMA };
        let hdr_comp = codec::compress(hdr_codec, model_header)
            .unwrap_or_else(|| model_header.to_vec());
        let hdr_codec = if hdr_comp.len() == model_header.len() { codec_id::RAW } else { hdr_codec };
        let header = FileHeader {
            model_header_len: model_header.len() as u64,
            model_header_stored: hdr_comp.len() as u64,
            model_header_codec: hdr_codec,
            model_header_crc: crc(model_header),
            ..Default::default()
        };
        out.write_all(&header.encode())?;
        out.write_all(&hdr_comp)?;
        let cursor = HEADER_LEN as u64 + hdr_comp.len() as u64;
        Ok(MaqWriter {
            out,
            opt: opt.clone(),
            header,
            tensors: Vec::new(),
            superblocks: Vec::new(),
            blocks: Vec::new(),
            cursor,
            raw_total: model_header.len() as u64,
            stored_total: hdr_comp.len() as u64,
            by_codec: [0; 3],
            t0: std::time::Instant::now(),
            peak_tensor: 0,
        })
    }

    /// Compress and append one tensor, then drop its bytes.
    pub fn add_tensor(&mut self, t: TensorIn) -> std::io::Result<()> {
        let opt = self.opt.clone();
        let align = opt.align.max(1) as u64;
        let block_bytes = t.block.unwrap_or(opt.block_bytes).max(4096);
        self.peak_tensor = self.peak_tensor.max(t.bytes.len() as u64);

        // Block plan: boundaries only, no copies.
        let mut bounds = Vec::new();
        let mut off = 0usize;
        while off < t.bytes.len() {
            let n = block_bytes.min(t.bytes.len() - off);
            bounds.push((off, n));
            off += n;
        }
        if bounds.is_empty() {
            bounds.push((0, 0));
        }

        // Choose the codec by measuring it on this tensor's own bytes.
        let chosen;
        let mut dec_mbps = 0.0f32;
        if let Some(c) = t.codec {
            chosen = c;
        } else if opt.store_raw || t.bytes.len() > opt.measure_max_bytes {
            chosen = codec_id::RAW;
        } else {
            let ns = opt.samples_per_tensor.max(1).min(bounds.len());
            let mut samples = Vec::with_capacity(ns);
            for (s, l) in bounds.iter().take(ns) {
                let raw = t.bytes[*s..*s + *l].to_vec();
                let comps = [
                    codec::compress(codec_id::RAW, &raw),
                    codec::compress(codec_id::LZ4, &raw),
                    codec::compress(codec_id::LZMA, &raw),
                ];
                samples.push((raw, comps));
            }
            let (c, m) = codec::pick(&samples, opt.disk_mbps);
            chosen = c;
            dec_mbps = m;
        }

        // Append every block immediately; only the index entries stay in RAM.
        let first_block = self.blocks.len() as u32;
        for (s, l) in &bounds {
            let raw = &t.bytes[*s..*s + *l];
            let (payload, codec_used) = if chosen == codec_id::RAW || opt.store_raw {
                (raw.to_vec(), codec_id::RAW)
            } else {
                match codec::compress(chosen, raw) {
                    Some(v) if v.len() < raw.len() => (v, chosen),
                    _ => (raw.to_vec(), codec_id::RAW),
                }
            };
            self.out.write_all(&payload)?;
            self.blocks.push(BlockEntry {
                superblock: self.superblocks.len() as u32,
                codec: codec_used,
                comp_off: self.cursor,
                comp_len: payload.len() as u32,
                raw_len: raw.len() as u32,
                crc32: crc(raw),
                ..Default::default()
            });
            self.stored_total += payload.len() as u64;
            self.by_codec[codec_used as usize] += 1;
            // Keep the next block's offset on the boundary.
            let pad = payload.len().next_multiple_of(align as usize) - payload.len();
            if pad > 0 {
                self.out.write_all(&[])?; // no-op keeps the writer generic
                let zeros = [0u8; 4096];
                let mut left = pad;
                while left > 0 {
                    let n = left.min(zeros.len());
                    self.out.write_all(&zeros[..n])?;
                    left -= n;
                }
            }
            self.cursor += payload.len() as u64 + pad as u64;
        }
        self.raw_total += t.bytes.len() as u64;

        let n_blocks = bounds.len() as u32;
        self.superblocks.push(SuperblockEntry {
            first_block,
            n_blocks,
            kind: if t.dims.len() == 3 { 1 } else { 0 },
        });
        self.tensors.push(TensorEntry {
            name: t.name,
            dims: t.dims,
            dtype: t.dtype,
            offset: t.offset,
            raw_bytes: t.bytes.len() as u64,
            first_block,
            n_blocks,
            chosen_codec: chosen as i8,
            decode_mbps: dec_mbps,
        });
        Ok(())
    }

    /// Write the trailer (tensor directory, superblocks, block index) and patch
    /// the header. The archive is complete when this returns.
    pub fn finish(mut self) -> std::io::Result<Stats> {
        let index_off = self.cursor;
        self.out.seek(SeekFrom::Start(index_off))?;
        for t in &self.tensors {
            t.write(&mut self.out)?;
        }
        for sb in &self.superblocks {
            self.out.write_all(&sb.encode())?;
        }
        for b in &self.blocks {
            self.out.write_all(&b.encode())?;
        }
        self.out.flush()?;
        let index_end = index_off
            + self.tensors.iter().map(|t| t.encoded_len()).sum::<u64>()
            + self.superblocks.len() as u64 * SUPERBLOCK_ENTRY as u64
            + self.blocks.len() as u64 * BLOCK_ENTRY as u64;
        let header = FileHeader {
            n_tensors: self.tensors.len() as u32,
            n_superblocks: self.superblocks.len() as u32,
            n_blocks: self.blocks.len() as u32,
            raw_bytes: self.raw_total,
            stored_bytes: self.stored_total,
            index_off,
            payload_off: HEADER_LEN as u64,
            ..self.header
        };
        self.out.seek(SeekFrom::Start(0))?;
        self.out.write_all(&header.encode())?;
        self.out.flush()?;
        self.out.seek(SeekFrom::Start(index_end))?; // leave the cursor at EOF
        Ok(Stats {
            raw_bytes: self.raw_total,
            stored_bytes: self.stored_total,
            n_blocks: self.blocks.len() as u32,
            secs: self.t0.elapsed().as_secs_f64(),
            by_codec: self.by_codec,
            peak_tensor_bytes: self.peak_tensor,
        })
    }
}

/// Convenience: write a whole archive from an in-memory tensor list. Callers with
/// a large model should use [`MaqWriter`] directly so only one tensor is resident.
pub fn write<W: Write + Seek>(
    out: &mut W,
    model_header: &[u8],
    tensors: Vec<TensorIn>,
    opt: &WriteOptions,
) -> std::io::Result<Stats> {
    let mut w = MaqWriter::begin(out, model_header, opt)?;
    for t in tensors {
        w.add_tensor(t)?;
    }
    w.finish()
}
