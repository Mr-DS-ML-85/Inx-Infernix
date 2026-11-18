//! 7z-MAQ on-disk format: header, tensor directory, block index.
//!
//! Design rules taken straight from the proposal, and the reason each exists:
//!
//! 1. **No single solid archive, but solid *within* a superblock.** The model is
//!    split into superblocks ordered by execution (embeddings, layer 0, layer 1,
//!    ... output). A superblock is the guaranteed selective-access boundary: it
//!    has one compressed stream with one dictionary and one restart point, so
//!    decoding it needs nothing that precedes it in the file.
//!    Inside a superblock the bytes are the concatenation of its *microblocks*
//!    (a tensor, an expert slab, an attention projection) and those are NOT
//!    independently decodable — that is the ratio/access trade-off the proposal
//!    describes in §4.4 and §12. Decoding one microblock means decoding its
//!    superblock once, after which every microblock in it is a slice of the
//!    decoded buffer and the runtime caches the whole buffer.
//!    `--solid none` switches to one independent stream per microblock when a
//!    workload wants finer random access instead of the better ratio.
//! 2. **No fixed codec.** Every block records its own codec id. The converter
//!    picks per tensor from measurements on that tensor's own data
//!    (see [`crate::codec::pick`]), because IQ2_XXS expert slabs and BF16
//!    embedding rows have wildly different entropy.
//! 3. **Byte-exact or bust.** Each block carries the CRC32 of its raw bytes and
//!    the archive carries the model's original header region verbatim, so
//!    `maq extract` reproduces the input GGUF byte for byte. Nothing here
//!    requantizes, rescales or reorders weights.
//!
//! Layout (all little-endian):
//!
//! ```text
//! 0   64   FileHeader
//! 64  ..   GGUF header region, compressed  (everything before the first tensor
//!          payload: magic, metadata KV, tensor infos, padding)
//! ..  ..   tensor directory   (n_tensors entries, see TensorEntry::write)
//! ..  ..   superblock index   (n_superblocks x 12 bytes)
//! ..  ..   block index        (n_blocks x 32 bytes)
//! ..  ..   payload           (compressed block bytes, back to back)
//! ```

use std::io::{self, Read, Write};

pub const MAGIC: [u8; 8] = *b"MAQ1\0\0\0\0";
pub const VERSION: u32 = 2;
pub const HEADER_LEN: usize = 80;
pub const SUPERBLOCK_ENTRY: usize = 40;
pub const BLOCK_ENTRY: usize = 48;

pub mod codec_id {
    pub const RAW: u8 = 0;
    pub const LZ4: u8 = 1;
    pub const LZMA: u8 = 2;
    /// Zstandard: LZMA-class ratio at hundreds of MB/s decode (§4.2).
    pub const ZSTD: u8 = 3;
    /// Superblock codec "each microblock carries its own stream" (no solidity).
    pub const MIXED: u8 = 0xFF;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileHeader {
    /// Length of the original GGUF header region (uncompressed).
    pub model_header_len: u64,
    /// Length of that region inside the archive (compressed).
    pub model_header_stored: u64,
    pub model_header_codec: u8,
    /// CRC32 of the uncompressed GGUF header region.
    pub model_header_crc: u32,
    pub n_tensors: u32,
    pub n_superblocks: u32,
    pub n_blocks: u32,
    pub tensor_dir_off: u64,
    pub superblock_off: u64,
    pub block_index_off: u64,
    /// Total uncompressed payload bytes (the tensors only).
    pub raw_bytes: u64,
    /// Total compressed payload bytes.
    pub stored_bytes: u64,
    /// Offset of the trailer (tensor directory, superblocks, block index).
    /// Payload blocks are written first so a converter never has to hold more
    /// than one tensor in RAM; the index is patched in afterwards.
    pub index_off: u64,
    /// Where the payload starts (right after the stored header region).
    pub payload_off: u64,
}

/// The fixed 64-byte header. Section offsets are implicit (the header is
/// followed by the sections in order), which keeps the header small and removes
/// a whole class of "index points outside the file" bugs.
impl FileHeader {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());
        b[12..14].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        b[14] = self.model_header_codec;
        b[15] = 0;
        b[16..24].copy_from_slice(&self.model_header_len.to_le_bytes());
        b[24..32].copy_from_slice(&self.model_header_stored.to_le_bytes());
        b[32..36].copy_from_slice(&self.model_header_crc.to_le_bytes());
        b[36..40].copy_from_slice(&self.n_tensors.to_le_bytes());
        b[40..44].copy_from_slice(&self.n_superblocks.to_le_bytes());
        b[44..48].copy_from_slice(&self.n_blocks.to_le_bytes());
        b[48..56].copy_from_slice(&self.raw_bytes.to_le_bytes());
        b[56..64].copy_from_slice(&self.stored_bytes.to_le_bytes());
        b[64..72].copy_from_slice(&self.index_off.to_le_bytes());
        b[72..80].copy_from_slice(&self.payload_off.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> io::Result<FileHeader> {
        if b.len() < HEADER_LEN || b[0..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a MAQ archive"));
        }
        let v = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if v != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("MAQ version {v} unsupported (this build reads {VERSION})"),
            ));
        }
        let g = |r: std::ops::Range<usize>| -> u64 {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[r]);
            u64::from_le_bytes(a)
        };
        let u = |r: std::ops::Range<usize>| -> u32 {
            let mut a = [0u8; 4];
            a.copy_from_slice(&b[r]);
            u32::from_le_bytes(a)
        };
        Ok(FileHeader {
            model_header_codec: b[14],
            model_header_len: g(16..24),
            model_header_stored: g(24..32),
            model_header_crc: u(32..36),
            n_tensors: u(36..40),
            n_superblocks: u(40..44),
            n_blocks: u(44..48),
            raw_bytes: g(48..56),
            stored_bytes: g(56..64),
            index_off: g(64..72),
            payload_off: g(72..80),
            tensor_dir_off: g(64..72),
            superblock_off: 0,
            block_index_off: 0,
        })
    }
}

/// One microblock: a logical record (tensor fragment, expert slab, projection).
///
/// In solid mode (`superblock` non-solid) `comp_off`/`comp_len` are zero and the
/// record is `decoded_off .. decoded_off + raw_len` inside its superblock's
/// decoded buffer. In independent mode they locate its own compressed stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockEntry {
    pub superblock: u32,
    pub codec: u8,
    pub _pad: [u8; 3],
    pub comp_off: u64,
    pub comp_len: u32,
    pub raw_len: u32,
    pub crc32: u32,
    pub _pad2: u32,
    /// Offset inside the superblock's decoded bytes (§4.4 "decoded size/offset").
    pub decoded_off: u64,
    pub expert_id: u32,
    pub layer_id: u32,
}

impl BlockEntry {
    pub fn encode(&self) -> [u8; BLOCK_ENTRY] {
        let mut b = [0u8; BLOCK_ENTRY];
        b[0..4].copy_from_slice(&self.superblock.to_le_bytes());
        b[4] = self.codec;
        b[8..16].copy_from_slice(&self.comp_off.to_le_bytes());
        b[16..20].copy_from_slice(&self.comp_len.to_le_bytes());
        b[20..24].copy_from_slice(&self.raw_len.to_le_bytes());
        b[24..28].copy_from_slice(&self.crc32.to_le_bytes());
        b[32..40].copy_from_slice(&self.decoded_off.to_le_bytes());
        b[40..44].copy_from_slice(&self.expert_id.to_le_bytes());
        b[44..48].copy_from_slice(&self.layer_id.to_le_bytes());
        b
    }
    pub fn decode(b: &[u8]) -> BlockEntry {
        let u = |r: std::ops::Range<usize>| -> u32 {
            let mut a = [0u8; 4];
            a.copy_from_slice(&b[r]);
            u32::from_le_bytes(a)
        };
        let g = |r: std::ops::Range<usize>| -> u64 {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[r]);
            u64::from_le_bytes(a)
        };
        BlockEntry {
            superblock: u(0..4),
            codec: b[4],
            comp_off: g(8..16),
            comp_len: u(16..20),
            raw_len: u(20..24),
            crc32: u(24..28),
            decoded_off: g(32..40),
            expert_id: u(40..44),
            layer_id: u(44..48),
            _pad: [0; 3],
            _pad2: 0,
        }
    }
}

/// An execution-ordered superblock (§4.3): one compressed stream, one
/// dictionary, one restart point, one integrity checksum.
///
/// `comp_off`/`comp_len`/`codec` describe that stream. `codec == MIXED` means the
/// superblock is not solid and each of its microblocks carries its own stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct SuperblockEntry {
    pub first_block: u32,
    pub n_blocks: u32,
    /// Model layer this region belongs to (`u32::MAX` = not layer-scoped).
    pub layer_id: u32,
    pub codec: u8,
    /// 0 = tensor weights, 1 = expert weights, 2 = embedding/output, 3 = other.
    pub kind: u8,
    pub comp_off: u64,
    pub comp_len: u32,
    /// Total decoded bytes of the concatenated microblocks.
    pub decoded_bytes: u32,
    /// CRC32 over the whole decoded superblock buffer.
    pub crc32: u32,
}

impl SuperblockEntry {
    pub fn encode(&self) -> [u8; SUPERBLOCK_ENTRY] {
        let mut b = [0u8; SUPERBLOCK_ENTRY];
        b[0..4].copy_from_slice(&self.first_block.to_le_bytes());
        b[4..8].copy_from_slice(&self.n_blocks.to_le_bytes());
        b[8..12].copy_from_slice(&self.layer_id.to_le_bytes());
        b[12] = self.codec;
        b[13] = self.kind;
        b[16..24].copy_from_slice(&self.comp_off.to_le_bytes());
        b[24..28].copy_from_slice(&self.comp_len.to_le_bytes());
        b[28..32].copy_from_slice(&self.decoded_bytes.to_le_bytes());
        b[32..36].copy_from_slice(&self.crc32.to_le_bytes());
        b
    }
    pub fn decode(b: &[u8]) -> SuperblockEntry {
        let u = |r: std::ops::Range<usize>| -> u32 {
            let mut a = [0u8; 4];
            a.copy_from_slice(&b[r]);
            u32::from_le_bytes(a)
        };
        let mut o = [0u8; 8];
        o.copy_from_slice(&b[16..24]);
        SuperblockEntry {
            first_block: u(0..4),
            n_blocks: u(4..8),
            layer_id: u(8..12),
            codec: b[12],
            kind: b[13],
            comp_off: u64::from_le_bytes(o),
            comp_len: u(24..28),
            decoded_bytes: u(28..32),
            crc32: u(32..36),
        }
    }
    pub fn is_solid(&self) -> bool {
        self.codec != codec_id::MIXED
    }
}

/// One tensor, exactly as the source GGUF declared it, plus where its blocks
/// live. `offset` is the tensor's offset in the original file so `extract` can
/// rebuild the file in order without a second directory.
#[derive(Debug, Clone, Default)]
pub struct TensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub offset: u64,
    pub raw_bytes: u64,
    pub first_block: u32,
    pub n_blocks: u32,
    /// Codec the converter measured as best for this tensor (-1 = mixed).
    pub chosen_codec: i8,
    /// Measured decode throughput for the chosen codec, MB/s (0 = not measured).
    pub decode_mbps: f32,
}

impl TensorEntry {
    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let nb = self.name.as_bytes();
        w.write_all(&(nb.len() as u16).to_le_bytes())?;
        w.write_all(nb)?;
        w.write_all(&self.dtype.to_le_bytes())?;
        w.write_all(&[self.dims.len() as u8])?;
        let mut dims = [0u64; 4];
        for (i, d) in self.dims.iter().take(4).enumerate() {
            dims[i] = *d;
        }
        for d in dims {
            w.write_all(&d.to_le_bytes())?;
        }
        w.write_all(&self.offset.to_le_bytes())?;
        w.write_all(&self.raw_bytes.to_le_bytes())?;
        w.write_all(&self.first_block.to_le_bytes())?;
        w.write_all(&self.n_blocks.to_le_bytes())?;
        w.write_all(&[self.chosen_codec as u8])?;
        w.write_all(&self.decode_mbps.to_le_bytes())?;
        Ok(())
    }

    pub fn read<R: Read>(r: &mut R) -> io::Result<TensorEntry> {
        let mut n = [0u8; 2];
        r.read_exact(&mut n)?;
        let mut name = vec![0u8; u16::from_le_bytes(n) as usize];
        r.read_exact(&mut name)?;
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        let dtype = u32::from_le_bytes(buf4);
        let mut nd = [0u8; 1];
        r.read_exact(&mut nd)?;
        let mut dims = Vec::with_capacity(nd[0] as usize);
        for _ in 0..4 {
            let mut d = [0u8; 8];
            r.read_exact(&mut d)?;
            dims.push(u64::from_le_bytes(d));
        }
        dims.truncate(nd[0] as usize);
        let mut g = |_i: usize| -> io::Result<u64> {
            let mut d = [0u8; 8];
            r.read_exact(&mut d)?;
            Ok(u64::from_le_bytes(d))
        };
        let offset = g(0)?;
        let raw_bytes = g(1)?;
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let first_block = u32::from_le_bytes(b4);
        r.read_exact(&mut b4)?;
        let n_blocks = u32::from_le_bytes(b4);
        let mut one = [0u8; 1];
        r.read_exact(&mut one)?;
        let mut f = [0u8; 4];
        r.read_exact(&mut f)?;
        Ok(TensorEntry {
            name: String::from_utf8_lossy(&name).into_owned(),
            dims,
            dtype,
            offset,
            raw_bytes,
            first_block,
            n_blocks,
            chosen_codec: one[0] as i8,
            decode_mbps: f32::from_le_bytes(f),
        })
    }
}

/// CRC32 of a buffer, the archive's correctness check.
#[inline]
pub fn crc(bytes: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(bytes);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_entries_round_trip() {
        let h = FileHeader {
            model_header_len: 1234,
            model_header_stored: 456,
            model_header_codec: codec_id::LZ4,
            model_header_crc: 0xdead_beef,
            n_tensors: 7,
            n_superblocks: 3,
            n_blocks: 99,
            raw_bytes: 1 << 40,
            stored_bytes: 1 << 39,
            ..Default::default()
        };
        let d = FileHeader::decode(&h.encode()).unwrap();
        assert_eq!(d.model_header_len, h.model_header_len);
        assert_eq!(d.model_header_stored, h.model_header_stored);
        assert_eq!(d.model_header_codec, codec_id::LZ4);
        assert_eq!(d.model_header_crc, 0xdead_beef);
        assert_eq!((d.n_tensors, d.n_superblocks, d.n_blocks), (7, 3, 99));
        assert_eq!((d.raw_bytes, d.stored_bytes), (1 << 40, 1 << 39));

        let mut e = Vec::new();
        let t = TensorEntry {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![640, 2560, 512],
            dtype: 22,
            offset: 999,
            raw_bytes: 838_860_800,
            first_block: 40,
            n_blocks: 512,
            chosen_codec: codec_id::LZMA as i8,
            decode_mbps: 812.5,
        };
        t.write(&mut e).unwrap();
        let back = TensorEntry::read(&mut &e[..]).unwrap();
        assert_eq!(back.name, t.name);
        assert_eq!(back.dims, t.dims);
        assert_eq!((back.dtype, back.offset, back.raw_bytes), (22, 999, 838_860_800));
        assert_eq!((back.first_block, back.n_blocks), (40, 512));
        assert_eq!(back.chosen_codec as u8, codec_id::LZMA);
        assert_eq!(back.decode_mbps, 812.5);

        let b = BlockEntry { superblock: 5, codec: codec_id::RAW, comp_off: 1 << 33,
                             comp_len: 1_000_000, raw_len: 1_770_000, crc32: 42, ..Default::default() };
        let bd = BlockEntry::decode(&b.encode());
        assert_eq!(bd.superblock, 5);
        assert_eq!(bd.codec, codec_id::RAW);
        assert_eq!(bd.comp_off, 1 << 33);
        assert_eq!((bd.comp_len, bd.raw_len, bd.crc32), (1_000_000, 1_770_000, 42));
    }
}
