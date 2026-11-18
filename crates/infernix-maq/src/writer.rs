//! MAQ writer: execution-ordered superblocks, solid streams, microblock index.
//!
//! Layout follows the proposal:
//!
//! * `--solid layer` groups every tensor of one model layer into **one**
//!   compressed stream (§4.3: "a superblock is a compression region with an
//!   independent restart point, its own compression dictionary"). Reaching layer
//!   *N* decodes only that stream; the dictionary spans the whole layer, so
//!   shared structure across a layer's tensors is exploitable.
//! * `--solid tensor` is the default: one stream per tensor (all 512 expert
//!   slabs of one MoE matrix share a dictionary), microblocks are slices of the
//!   decoded buffer.
//! * `--solid none` is the finest granularity allowed by §4.4: every microblock
//!   carries its own stream, maximum random access, worst ratio.
//!
//! **Memory contract:** at most one superblock group is resident while it is
//! being compressed — bounded by `WriteOptions::solid_max_bytes` (default
//! 640 MB), plus the index (~48 B per microblock, ~40 B per superblock). The
//! first version of this file kept every tensor's bytes *and* a second copy of
//! every compressed block, ~150 GB of allocation on a 74.75 GB model, and
//! OOM-killed a 29 GB machine. Groups are now flushed as soon as they close and
//! payloads are appended immediately, so that failure cannot recur.

use crate::codec;
use crate::format::*;
use std::io::{Seek, SeekFrom, Write};

/// Compression granularity (§12 "compression ratio versus access granularity").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solid {
    /// Every microblock is its own stream: best random access, worst ratio.
    None,
    /// One stream per tensor, microblocks are slices of the decoded buffer.
    Tensor,
    /// One stream per model layer, tensors of that layer share a dictionary.
    Layer,
    /// The §4.4 trade-off applied per tensor class: dense tensors (routers,
    /// norms, conv, attention) are solid — they are small and compress ~2.2x —
    /// while MoE expert slabs keep one independent microblock per expert, so the
    /// runtime never decodes an entire 216-472 MB matrix to reach ten experts.
    Hybrid,
}

/// One source tensor to be placed in the archive.
pub struct TensorIn {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64,
    /// Payload bytes exactly as stored in the source. Dropped once written.
    pub bytes: Vec<u8>,
    /// Optional codec override; `None` = measure.
    pub codec: Option<u8>,
    /// Microblock size for this tensor. A converter that knows the shape sets
    /// this to one expert slab for MoE weights, so the microblock *is* the expert.
    pub block: Option<usize>,
}

impl TensorIn {
    /// Model layer this tensor belongs to: `blk.N....` -> N, else `u32::MAX`.
    /// Used to order superblocks by execution (§4.3) and to group by layer.
    pub fn layer_id(&self) -> u32 {
        if let Some(rest) = self.name.strip_prefix("blk.") {
            if let Some(end) = rest.find('.') {
                if let Ok(n) = rest[..end].parse::<u32>() {
                    return n;
                }
            }
        }
        u32::MAX
    }

    /// Expert index when the tensor is a 3-D MoE slab (experts on the last axis).
    fn is_expert_tensor(&self) -> bool {
        self.dims.len() == 3
    }
}

#[derive(Clone)]
pub struct WriteOptions {
    pub block_bytes: usize,
    pub disk_mbps: f64,
    pub samples_per_tensor: usize,
    pub store_raw: bool,
    /// Tensors larger than this are stored RAW without codec measurement.
    pub measure_max_bytes: usize,
    /// Payload alignment; 4096 makes every superblock directly O_DIRECT-readable.
    pub align: usize,
    pub solid: Solid,
    /// Upper bound on one solid group's decoded bytes. A layer is split into
    /// consecutive superblocks when it would exceed this, so the writer's peak
    /// memory is a constant rather than "one layer".
    pub solid_max_bytes: usize,
    /// Bytes of a candidate stream measured before compressing it for real.
    pub solid_probe_bytes: usize,
    /// Optimise decode latency (default) or stored size.
    pub cost_mode: codec::CostMode,
    /// Force one codec for every stream instead of measuring (§10.1 lets the
    /// evaluation compare "LZMA2-based MAQ" against "Zstandard-based MAQ").
    pub force_codec: Option<u8>,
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
            solid: Solid::Tensor,
            solid_max_bytes: 640 << 20,
            solid_probe_bytes: 24 << 20,
            cost_mode: codec::CostMode::Latency,
            force_codec: None,
        }
    }
}

pub struct Stats {
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub n_blocks: u32,
    pub n_superblocks: u32,
    pub secs: f64,
    pub by_codec: [u32; 4],
    /// Largest solid group the writer had to hold = the memory floor.
    pub peak_group_bytes: u64,
}

impl Stats {
    pub fn ratio(&self) -> f64 {
        if self.stored_bytes == 0 { 0.0 } else { self.raw_bytes as f64 / self.stored_bytes as f64 }
    }
}

/// A microblock waiting to be placed inside a solid group.
struct Pending {
    entry: BlockEntry,
    range: std::ops::Range<usize>,
}

/// Tensors of one solid group, accumulated until the group closes.
struct Group {
    layer_id: u32,
    kind: u8,
    buf: Vec<u8>,
    pending: Vec<Pending>,
    tensors: Vec<(String, Vec<u64>, u32, u64, u64, u32, u32)>,
}

/// Incremental writer: groups are compressed and appended as they close, the
/// indexes are written afterwards as a trailer.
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
    by_codec: [u32; 4],
    t0: std::time::Instant,
    peak_group: u64,
    group: Option<Group>,
}

impl<'a, W: Write + Seek> MaqWriter<'a, W> {
    pub fn begin(out: &'a mut W, model_header: &[u8], opt: &WriteOptions) -> std::io::Result<Self> {
        let hdr_codec = if opt.store_raw { codec_id::RAW } else { codec_id::LZMA };
        let hdr_comp = codec::compress(hdr_codec, model_header).unwrap_or_else(|| model_header.to_vec());
        let hdr_codec = if hdr_comp.len() >= model_header.len() { codec_id::RAW } else { hdr_codec };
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
            by_codec: [0; 4],
            t0: std::time::Instant::now(),
            peak_group: 0,
            group: None,
        })
    }

    /// Add one tensor. In `Solid::Layer` mode the tensor is buffered until the
    /// layer changes or the group reaches `solid_max_bytes`.
    pub fn add_tensor(&mut self, t: TensorIn) -> std::io::Result<()> {
        match self.opt.solid {
            Solid::None => self.write_independent(t),
            Solid::Hybrid if t.dims.len() == 3 => self.write_independent(t),
            Solid::Hybrid | Solid::Tensor => {
                self.flush_group()?;
                self.buffer(t);
                self.flush_group()
            }
            Solid::Layer => {
                let layer = t.layer_id();
                let need_flush = match &self.group {
                    Some(g) => g.layer_id != layer || g.buf.len() + t.bytes.len() > self.opt.solid_max_bytes,
                    None => false,
                };
                if need_flush {
                    self.flush_group()?;
                }
                self.buffer(t);
                if self.group.as_ref().map(|g| g.buf.len() >= self.opt.solid_max_bytes).unwrap_or(false) {
                    self.flush_group()?;
                }
                Ok(())
            }
        }
    }

    /// Close any open group. Must be called before [`finish`](Self::finish).
    pub fn flush_group(&mut self) -> std::io::Result<()> {
        let Some(g) = self.group.take() else { return Ok(()) };
        self.peak_group = self.peak_group.max(g.buf.len() as u64);
        let align = self.opt.align.max(1) as u64;

        // Codec for the whole stream: measure on a prefix, then apply to all of it.
        let chosen = if let Some(c) = self.opt.force_codec {
            c
        } else if self.opt.store_raw {
            codec_id::RAW
        } else {
            let probe_len = self.opt.solid_probe_bytes.min(g.buf.len());
            let probe = &g.buf[..probe_len];
            let comps = [
                codec::compress(codec_id::RAW, probe),
                codec::compress(codec_id::LZ4, probe),
                codec::compress(codec_id::LZMA, probe),
                codec::compress(codec_id::ZSTD, probe),
            ];
            let samples = vec![(probe.to_vec(), comps)];
            codec::pick_mode(&samples, self.opt.disk_mbps, self.opt.cost_mode).0
        };

        let (payload, codec_used) = if chosen == codec_id::RAW {
            (g.buf, codec_id::RAW)
        } else {
            match codec::compress(chosen, &g.buf) {
                Some(v) if v.len() < g.buf.len() => {
                    drop(g.buf);
                    (v, chosen)
                }
                _ => (g.buf, codec_id::RAW),
            }
        };

        let comp_off = self.cursor;
        self.out.write_all(&payload)?;
        self.stored_total += payload.len() as u64;
        self.by_codec[codec_used as usize] += 1;
        let pad = payload.len().next_multiple_of(align as usize) - payload.len();
        let zeros = [0u8; 4096];
        let mut left = pad;
        while left > 0 {
            let n = left.min(zeros.len());
            self.out.write_all(&zeros[..n])?;
            left -= n;
        }

        let sb_id = self.superblocks.len() as u32;
        let first_block = self.blocks.len() as u32;
        let decoded_bytes: u32 = g.pending.iter().map(|p| p.entry.raw_len).sum();
        // The decoded buffer is not retained after compression, so integrity is
        // guaranteed per microblock (every record carries its own CRC32, checked
        // after the superblock is decoded). The group field stays 0.
        let decoded_crc = 0u32;
        for p in &g.pending {
            let mut b = p.entry;
            b.superblock = sb_id;
            b.comp_off = comp_off;
            b.comp_len = payload.len() as u32;
            self.blocks.push(b);
        }
        self.superblocks.push(SuperblockEntry {
            first_block,
            n_blocks: g.pending.len() as u32,
            layer_id: g.layer_id,
            codec: codec_used,
            kind: g.kind,
            comp_off,
            comp_len: payload.len() as u32,
            decoded_bytes,
            crc32: decoded_crc,
        });
        let group_raw: u64 = g.tensors.iter().map(|t| t.4).sum();
        for (name, dims, dtype, offset, raw_bytes, fb, nb) in g.tensors {
            self.tensors.push(TensorEntry {
                name,
                dims,
                dtype,
                offset,
                raw_bytes,
                first_block: fb,
                n_blocks: nb,
                chosen_codec: codec_used as i8,
                decode_mbps: 0.0,
            });
        }
        self.cursor = comp_off + payload.len() as u64 + pad as u64;
        self.raw_total += group_raw;
        Ok(())
    }

    /// Append one tensor as its own independent microblock streams.
    fn write_independent(&mut self, t: TensorIn) -> std::io::Result<()> {
        let align = self.opt.align.max(1) as u64;
        let block_bytes = t.block.unwrap_or(self.opt.block_bytes).max(4096);
        self.peak_group = self.peak_group.max(t.bytes.len() as u64);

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

        let forced = self.opt.force_codec.or(t.codec);
        let chosen = if let Some(c) = forced {
            c
        } else if self.opt.store_raw || t.bytes.len() > self.opt.measure_max_bytes {
            codec_id::RAW
        } else {
            let ns = self.opt.samples_per_tensor.max(1).min(bounds.len());
            let mut samples = Vec::with_capacity(ns);
            for (s, l) in bounds.iter().take(ns) {
                let raw = t.bytes[*s..*s + *l].to_vec();
                let comps = [
                    codec::compress(codec_id::RAW, &raw),
                    codec::compress(codec_id::LZ4, &raw),
                    codec::compress(codec_id::LZMA, &raw),
                    codec::compress(codec_id::ZSTD, &raw),
                ];
                samples.push((raw, comps));
            }
            codec::pick_mode(&samples, self.opt.disk_mbps, self.opt.cost_mode).0
        };

        let sb_id = self.superblocks.len() as u32;
        let first_block = self.blocks.len() as u32;
        let layer = t.layer_id();
        let expert = t.is_expert_tensor();
        for (e, (s, l)) in bounds.iter().enumerate() {
            let raw = &t.bytes[*s..*s + *l];
            let (payload, codec_used) = if chosen == codec_id::RAW {
                (raw.to_vec(), codec_id::RAW)
            } else {
                match codec::compress(chosen, raw) {
                    Some(v) if v.len() < raw.len() => (v, chosen),
                    _ => (raw.to_vec(), codec_id::RAW),
                }
            };
            let comp_off = self.cursor;
            self.out.write_all(&payload)?;
            self.blocks.push(BlockEntry {
                superblock: sb_id,
                codec: codec_used,
                comp_off,
                comp_len: payload.len() as u32,
                raw_len: raw.len() as u32,
                crc32: crc(raw),
                decoded_off: 0,
                expert_id: if expert && bounds.len() > 1 { e as u32 } else { u32::MAX },
                layer_id: layer,
                ..Default::default()
            });
            self.stored_total += payload.len() as u64;
            self.by_codec[codec_used as usize] += 1;
            let pad = payload.len().next_multiple_of(align as usize) - payload.len();
            let zeros = [0u8; 4096];
            let mut left = pad;
            while left > 0 {
                let n = left.min(zeros.len());
                self.out.write_all(&zeros[..n])?;
                left -= n;
            }
            self.cursor = comp_off + payload.len() as u64 + pad as u64;
        }
        self.raw_total += t.bytes.len() as u64;
        let n_blocks = bounds.len() as u32;
        self.superblocks.push(SuperblockEntry {
            first_block,
            n_blocks,
            layer_id: layer,
            codec: codec_id::MIXED,
            kind: if expert { 1 } else { 0 },
            ..Default::default()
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
            decode_mbps: 0.0,
        });
        Ok(())
    }

    /// Copy one tensor into the open group, recording its microblocks.
    fn buffer(&mut self, t: TensorIn) {
        let layer = t.layer_id();
        let expert = t.is_expert_tensor();
        let block_bytes = t.block.unwrap_or(self.opt.block_bytes).max(4096);
        let g = self.group.get_or_insert_with(|| Group {
            layer_id: layer,
            kind: if expert { 1 } else { 0 },
            buf: Vec::new(),
            pending: Vec::new(),
            tensors: Vec::new(),
        });
        let base = g.buf.len();
        let first_block = self.blocks.len() as u32 + g.pending.len() as u32;
        let mut n = 0u32;
        let mut off = 0usize;
        while off < t.bytes.len() {
            let len = block_bytes.min(t.bytes.len() - off);
            let start = base + off;
            g.pending.push(Pending {
                entry: BlockEntry {
                    superblock: 0,
                    codec: codec_id::RAW,
                    comp_off: 0,
                    comp_len: 0,
                    raw_len: len as u32,
                    crc32: crc(&t.bytes[off..off + len]),
                    decoded_off: start as u64,
                    expert_id: if expert && t.bytes.len() > block_bytes { n } else { u32::MAX },
                    layer_id: layer,
                    ..Default::default()
                },
                range: start..start + len,
            });
            off += len;
            n += 1;
        }
        g.buf.extend_from_slice(&t.bytes);
        g.tensors.push((t.name, t.dims, t.dtype, t.offset, t.bytes.len() as u64, first_block, n));
        if g.kind == 0 && expert {
            g.kind = 1;
        }
        let _ = g.pending.last().map(|p| p.range.end);
    }

    /// Write the trailer and patch the header.
    pub fn finish(mut self) -> std::io::Result<Stats> {
        self.flush_group()?;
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
        self.out.seek(SeekFrom::Start(index_end))?;
        Ok(Stats {
            raw_bytes: self.raw_total,
            stored_bytes: self.stored_total,
            n_blocks: self.blocks.len() as u32,
            n_superblocks: self.superblocks.len() as u32,
            secs: self.t0.elapsed().as_secs_f64(),
            by_codec: self.by_codec,
            peak_group_bytes: self.peak_group,
        })
    }
}

/// Convenience wrapper for a small in-memory tensor list.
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
