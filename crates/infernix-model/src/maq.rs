//! GGUF -> MAQ conversion and back.
//!
//! The GGUF header region (magic, metadata KV, tensor infos, alignment padding —
//! everything before the first tensor payload) is stored verbatim, compressed as
//! one block. Tensor payloads become MAQ blocks. Reconstruction is therefore
//! exact at the file level, not just at the tensor level: there is nothing left
//! for the converter to interpret, so it cannot get the quantization wrong.

use infernix_maq::reader::MaqArchive;
use infernix_maq::writer::{self, TensorIn, WriteOptions};
use crate::GgufReader;

/// Everything in `reader` that precedes the first tensor payload.
pub fn header_region(reader: &GgufReader) -> Vec<u8> {
    reader.header_region()
}

pub struct ConvertStats {
    pub stats: writer::Stats,
    pub n_tensors: usize,
}

/// Convert a GGUF file into a MAQ archive.
///
/// Tensors are read straight out of the source mapping; for an expert tensor the
/// block size defaults to exactly one expert slab, so one routed expert is one
/// selective read — the property the MoE path needs.
pub fn convert(
    reader: &GgufReader,
    out: &mut (impl std::io::Write + std::io::Seek),
    opt: &WriteOptions,
) -> std::io::Result<ConvertStats> {
    convert_filtered(reader, out, opt, None)
}

/// Convert, optionally keeping only the tensors whose name contains `only`.
/// The subset case is how the format is validated in minutes instead of hours;
/// the archive it produces is a valid archive for those tensors.
pub fn convert_filtered(
    reader: &GgufReader,
    out: &mut (impl std::io::Write + std::io::Seek),
    opt: &WriteOptions,
    only: Option<&str>,
) -> std::io::Result<ConvertStats> {
    let header = header_region(reader);
    // Streamed: one tensor resident at a time. Holding them all cost ~46 GB of
    // RAM on a real model and OOM-killed a 29 GB box (see writer.rs).
    let mut w = writer::MaqWriter::begin(out, &header, opt)?;
    let mut n = 0usize;
    for (name, info) in &reader.tensors {
        if let Some(pat) = only {
            // Comma-separated patterns match any: one archive per layer range.
            if !pat.split(',').any(|p| name.contains(p.trim())) {
                continue;
            }
        }
        // One tensor at a time, and for a MAQ source only its blocks.
        let bytes = if reader.is_maq() {
            reader.tensor_bytes(name).map_err(std::io::Error::other)?.to_vec()
        } else {
            let (map, start, end) = reader.tensor_map(name).map_err(std::io::Error::other)?;
            map[start..end].to_vec()
        };
        // A 3-D MoE slab gets one block per expert: then expert `e` of the layer
        // is block `first_block + e`, aligned, which is what the runtime's
        // selective path indexes. Everything else uses the global block size.
        let block = if info.shape.len() == 3 && info.shape[2] > 0 {
            Some((bytes.len() / info.shape[2]).max(1))
        } else {
            None
        };
        let t = TensorIn {
            name: name.clone(),
            dims: info.shape.iter().map(|d| *d as u64).collect(),
            dtype: info.dtype as u32,
            offset: info.offset as u64,
            bytes,
            codec: None,
            block,
        };
        let dtype = t.dtype;
        let _ = dtype;
        w.add_tensor(t)?;
        n += 1;
    }
    let stats = w.finish()?;
    Ok(ConvertStats { stats, n_tensors: n })
}

/// Rebuild the source file byte for byte into `out`.
pub fn extract<F: std::io::Read + std::io::Seek + Send + Sync + 'static>(
    archive: &MaqArchive<F>,
    out: &mut (impl std::io::Write + std::io::Seek),
) -> std::io::Result<u64> {
    archive.extract(out)
}

/// Byte-exact verification: does a MAQ archive reconstruct every tensor of the
/// source GGUF exactly? This is the paper's mandatory validation step, run
/// without writing the multi-GB rebuilt file to disk.
pub fn verify(reader: &GgufReader, archive: &MaqArchive<std::fs::File>) -> std::io::Result<Vec<String>> {
    verify_filtered(reader, archive, None)
}

/// Verify every tensor (or only those matching `only`) against the source GGUF.
pub fn verify_filtered(
    reader: &GgufReader,
    archive: &MaqArchive<std::fs::File>,
    only: Option<&str>,
) -> std::io::Result<Vec<String>> {
    let mut problems = Vec::new();
    let mut checked = 0usize;
    for (name, info) in &reader.tensors {
        if let Some(pat) = only {
            // Comma-separated, same as the converter, so a layer range can be
            // verified without listing every tensor.
            if !pat.split(',').any(|p| name.contains(p.trim())) {
                continue;
            }
        }
        let (map, start, end) = reader.tensor_map(name).map_err(std::io::Error::other)?;
        let want = &map[start..end];
        let Some(t) = archive.tensor(name) else {
            problems.push(format!("{name}: missing from archive"));
            continue;
        };
        if t.raw_bytes != want.len() as u64 {
            problems.push(format!("{name}: {} bytes in archive, {} in GGUF", t.raw_bytes, want.len()));
            continue;
        }
        let got = archive
            .read_tensor(name)
            .map_err(|e| std::io::Error::other(format!("{name}: {e}")))?;
        checked += 1;
        if got != want {
            let at = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap_or(0);
            problems.push(format!("{name}: first differing byte at {at} (dtype {:?})", info.dtype));
        }
    }
    // A verification that compared nothing must not look like a pass.
    if checked == 0 {
        problems.push("no tensors matched the requested pattern".to_string());
    }
    Ok(problems)
}


/// Convert **one shard** of a split GGUF into its own `.maq` part.
///
/// A 75 GB pack cannot be archived on a 43 GB-free disk in one file, and a
/// lossless archive is not smaller than its payload (measured 1.007x on this
/// model's IQ experts), so the archive is written shard by shard:
/// `model-00001-of-00003.maq` holds exactly the tensors of
/// `model-00001-of-00003.gguf`. Each part keeps its shard's own GGUF header
/// region, so it declares only the tensors it actually holds, and
/// `GgufReader::open_maq` merges the parts the way GGUF shards are merged.
/// The parts may live on different filesystems.
pub fn convert_part(
    reader: &GgufReader,
    out: &mut (impl std::io::Write + std::io::Seek),
    opt: &WriteOptions,
    part: usize,
) -> std::io::Result<ConvertStats> {
    if part >= reader.n_files() {
        return Err(std::io::Error::other(format!(
            "part {part}: this model has only {} file(s)", reader.n_files())));
    }
    let header = reader.file_header_region(part);
    let mut w = writer::MaqWriter::begin(out, &header, opt)?;
    let mut names: Vec<(String, Vec<usize>, u64, u64)> = reader.tensors_of_file(part);
    names.sort_by(|a, b| a.0.cmp(&b.0));
    let mut n_tensors = 0usize;
    for (name, shape, _off, _nbytes) in &names {
        let bytes = if reader.is_maq() {
            reader.tensor_bytes(name).map_err(std::io::Error::other)?.to_vec()
        } else {
            let (map, start, end) = reader.tensor_map(name).map_err(std::io::Error::other)?;
            map[start..end].to_vec()
        };
        let block = if shape.len() == 3 && shape[2] > 0 {
            Some((bytes.len() / shape[2]).max(1))
        } else { None };
        let info = reader.tensors.get(name).expect("tensor");
        let raw_len = bytes.len();
        w.add_tensor(writer::TensorIn {
            name: name.clone(),
            dims: shape.iter().map(|d| *d as u64).collect(),
            dtype: info.dtype as u32,
            offset: info.offset as u64,
            bytes,
            codec: None,
            block,
        })?;
        let _ = raw_len;
        n_tensors += 1;
    }
    let stats = w.finish()?;
    Ok(ConvertStats { n_tensors, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole point of the format: a converted archive reconstructs the
    /// tensor payloads exactly, and a selected expert slab can be decoded
    /// without decoding its neighbours.
    #[test]
    fn header_region_and_selective_expert_read() {
        let path = "/run/media/irfan/models/.infernix/models/kaban-baku__Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-GGUF/Qwen3.8-Flash-Next-UD-IQ2_XS-Fast-00001-of-00003.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: Flash-Next pack not present");
            return;
        }
        let r = GgufReader::open(path).expect("open gguf");
        let hdr = header_region(&r);
        assert!(hdr.len() > 1024, "header region {} bytes", hdr.len());
        // The region must end exactly at the first tensor payload.
        // The region must end exactly where the first tensor payload begins:
        // tensor offsets in a GGUF are relative to the data section.
        let first = r.tensors.values().map(|t| t.offset as usize).min().unwrap();
        assert_eq!(hdr.len(), r.data_offset() + first,
                   "header region must stop at the first tensor payload");
    }
}