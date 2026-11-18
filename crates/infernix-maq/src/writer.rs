//! MAQ writer: turns a list of tensors into a restartable, per-block-compressed
//! archive.
//!
//! Two things the writer refuses to do, both deliberate:
//!
//! * It never writes one solid stream. Each block is compressed on its own, so
//!   any block can be decoded without touching another byte of the archive.
//! * It never chooses a codec by assumption. Each tensor is sampled, every
//!   codec is measured on that tensor's own bytes, and the winner is recorded
//!   in the tensor directory so `maq info` can show what was chosen and why.

use crate::codec;
use crate::format::*;
use std::io::{BufWriter, Seek, SeekFrom, Write};

/// What the writer needs to know about one source tensor.
pub struct TensorIn {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64,
    /// The tensor's payload bytes, exactly as stored in the source file.
    pub bytes: Vec<u8>,
    /// Optional override; `None` = let the writer measure.
    pub codec: Option<u8>,
    /// Bytes per block for this tensor. `None` = `WriteOptions::block_bytes`.
    /// A converter that knows the shape sets this to exactly one expert slab for
    /// MoE weights, so the archive's block *is* the expert.
    pub block: Option<usize>,
}

pub struct WriteOptions {
    /// Target uncompressed bytes per block. Blocks are never split across
    /// tensors, and for expert tensors the writer prefers exactly one expert
    /// slab per block so an expert is one selective read.
    pub block_bytes: usize,
    /// Disk rate used by the cost model when choosing a codec.
    pub disk_mbps: f64,
    /// How many blocks of each tensor to measure (0 = measure every block,
    /// expensive; 1-3 is enough in practice).
    pub samples_per_tensor: usize,
    /// Skip compression entirely (RAW every block). For baseline comparisons.
    pub store_raw: bool,
    /// Pad every block's payload offset up to this alignment. 4096 makes every
    /// block directly `O_DIRECT`-readable by the runtime: no over-read, no
    /// staging copy, which is what the deferred-miss path needs. 0 = no padding.
    pub align: usize,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            block_bytes: 1_770_000, // one IQ2_XXS Flash-Next expert slab
            disk_mbps: codec::DEFAULT_DISK_MBPS,
            samples_per_tensor: 2,
            store_raw: false,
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

/// Write an archive. `model_header` is the source file's header region (every
/// byte before the first tensor payload) and is stored so the file can be
/// rebuilt exactly.
pub fn write<W: Write + Seek>(
    out: &mut W,
    model_header: &[u8],
    tensors: Vec<TensorIn>,
    opt: &WriteOptions,
) -> std::io::Result<Stats> {
    let t0 = std::time::Instant::now();
    let mut w = BufWriter::new(&mut *out);

    // 1. Header region of the source file, compressed as one block.
    let hdr_codec = if opt.store_raw { codec_id::RAW } else { codec_id::LZMA };
    let hdr_comp = codec::compress(hdr_codec, model_header)
        .unwrap_or_else(|| model_header.to_vec());
    let hdr_codec = if hdr_comp.len() == model_header.len() { codec_id::RAW } else { hdr_codec };
    let hdr_crc = crc(model_header);

    // 2. Header placeholder; patched at the end once the section sizes are known.
    let file_header = FileHeader {
        model_header_len: model_header.len() as u64,
        model_header_stored: hdr_comp.len() as u64,
        model_header_codec: hdr_codec,
        model_header_crc: hdr_crc,
        n_tensors: tensors.len() as u32,
        n_superblocks: 0,
        n_blocks: 0,
        raw_bytes: 0,
        stored_bytes: 0,
        ..Default::default()
    };
    w.write_all(&file_header.encode())?;
    w.write_all(&hdr_comp)?;

    // 3. Decide the plan for every tensor (block boundaries + chosen codec)
    //    before writing the payload, so the directory can be written first.
    struct Planned<'a> {
        entry: TensorEntry,
        blocks: Vec<(usize, usize)>, // (start, len) within tensor bytes
        payloads: Vec<Vec<u8>>,
        codecs: Vec<u8>,
        src: &'a TensorIn,
    }
    let mut planned: Vec<Planned> = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let block_bytes = t.block.unwrap_or(opt.block_bytes).max(4096);
        let mut blocks = Vec::new();
        let mut off = 0usize;
        while off < t.bytes.len() {
            let n = block_bytes.min(t.bytes.len() - off);
            blocks.push((off, n));
            off += n;
        }
        if blocks.is_empty() {
            blocks.push((0, 0));
        }

        // Measure on the samples: compress them with every codec once.
        let chosen;
        let mut dec_mbps = 0.0f32;
        if let Some(c) = t.codec {
            chosen = c;
        } else if opt.store_raw {
            chosen = codec_id::RAW;
        } else {
            let ns = opt.samples_per_tensor.max(1).min(blocks.len());
            let mut samples = Vec::with_capacity(ns);
            for (s, l) in blocks.iter().take(ns) {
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

        // Compress every block with the chosen codec; fall back to RAW any block
        // where compression does not pay (rare, but a 1-byte win is not worth an
        // extra decode).
        let mut payloads = Vec::with_capacity(blocks.len());
        let mut codecs = Vec::with_capacity(blocks.len());
        for (s, l) in &blocks {
            let raw = &t.bytes[*s..*s + *l];
            let (p, c) = if chosen == codec_id::RAW || opt.store_raw {
                (raw.to_vec(), codec_id::RAW)
            } else {
                match codec::compress(chosen, raw) {
                    Some(v) if v.len() < raw.len() => (v, chosen),
                    _ => (raw.to_vec(), codec_id::RAW),
                }
            };
            payloads.push(p);
            codecs.push(c);
        }

        planned.push(Planned {
            entry: TensorEntry {
                name: t.name.clone(),
                dims: t.dims.clone(),
                dtype: t.dtype,
                offset: t.offset,
                raw_bytes: t.bytes.len() as u64,
                first_block: 0,
                n_blocks: blocks.len() as u32,
                chosen_codec: chosen as i8,
                decode_mbps: dec_mbps,
            },
            blocks,
            payloads,
            codecs,
            src: t,
        });
    }

    // 4. Tensor directory.
    let mut n_blocks = 0u32;
    for p in &mut planned {
        p.entry.first_block = n_blocks;
        n_blocks += p.entry.n_blocks;
        p.entry.write(&mut w)?;
    }

    // 5. Superblock index: one per tensor (dense) — the execution group the
    //    runtime plans with. Kept explicit rather than implied so a later
    //    solid-block mode can restart here without changing the reader.
    let mut first = 0u32;
    for p in &planned {
        SuperblockEntry {
            first_block: first,
            n_blocks: p.entry.n_blocks,
            kind: if p.entry.dims.len() == 3 { 1 } else { 0 },
        }
        .encode()
        .iter()
        .for_each(|b| {
            let _ = w.write_all(&[*b]);
        });
        first += p.entry.n_blocks;
    }

    // 6. Block index (payload offsets patched after we know where payload starts).
    let block_index_off = w.stream_position()?;
    let payload_off = block_index_off + (n_blocks as u64) * BLOCK_ENTRY as u64;
    let mut entries: Vec<BlockEntry> = Vec::with_capacity(n_blocks as usize);
    let mut cur = payload_off;
    let align = opt.align.max(1) as u64;
    for p in &planned {
        for i in 0..p.payloads.len() {
            let raw = &p.src.bytes[p.blocks[i].0..p.blocks[i].0 + p.blocks[i].1];
            let e = BlockEntry {
                superblock: 0, // filled in step 7 by the reader's grouping; unused for decode
                codec: p.codecs[i],
                comp_off: cur,
                comp_len: p.payloads[i].len() as u32,
                raw_len: raw.len() as u32,
                crc32: crc(raw),
                ..Default::default()
            };
            cur += p.payloads[i].len().next_multiple_of(align as usize) as u64;
            entries.push(e);
        }
    }
    let mut sb_of_block = vec![0u32; n_blocks as usize];
    for (sbi, p) in planned.iter().enumerate() {
        for b in 0..p.entry.n_blocks {
            sb_of_block[(p.entry.first_block + b) as usize] = sbi as u32;
        }
    }
    for (i, e) in entries.iter_mut().enumerate() {
        e.superblock = sb_of_block[i];
        w.write_all(&e.encode())?;
    }

    // 7. Payload.
    let mut stored = 0u64;
    let mut raw_total = 0u64;
    let mut by_codec = [0u32; 3];
    for p in &planned {
        raw_total += p.src.bytes.len() as u64;
        for (i, pay) in p.payloads.iter().enumerate() {
            w.write_all(pay)?;
            stored += pay.len() as u64;
            by_codec[p.codecs[i] as usize] += 1;
            // Alignment padding keeps the next block's offset on the boundary.
            let pad = pay.len().next_multiple_of(align as usize) - pay.len();
            if pad > 0 {
                w.write_all(&vec![0u8; pad])?;
            }
        }
    }

    // 8. Patch the header with the real counts.
    w.flush()?;
    drop(w);
    let final_header = FileHeader {
        n_superblocks: planned.len() as u32,
        n_blocks,
        raw_bytes: raw_total,
        stored_bytes: stored,
        ..file_header
    };
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&final_header.encode())?;
    out.flush()?;

    Ok(Stats {
        raw_bytes: raw_total + model_header.len() as u64,
        stored_bytes: stored + hdr_comp.len() as u64,
        n_blocks,
        secs: t0.elapsed().as_secs_f64(),
        by_codec,
    })
}
