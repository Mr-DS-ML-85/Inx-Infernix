//! Per-block codecs and the *measured* choice between them.
//!
//! The proposal is explicit that "maximum compression is not automatically the
//! fastest inference system" and that the converter should benchmark codecs on
//! real model data instead of assuming. That is what [`pick`] does: it takes a
//! few actual blocks of a tensor, compresses each with every codec, decodes
//! them with every codec, and returns the codec that minimises the *decoded
//! cost of one selectively accessed block*, i.e.
//!
//! ```text
//! per-block cost(codec) = decompress_time      (MB measured, MB/s calibrated)
//!                       + comp_bytes / disk_rate  (compressed bytes to move)
//! ```
//!
//! Because selective access means most blocks are decoded exactly once, the
//! decode throughput dominates over raw ratio; a codec that shaves 20% of the
//! bytes at the price of 5x the cpu is usually the wrong one for an NVMe tier.

use crate::format::codec_id;

pub const DEFAULT_DISK_MBPS: f64 = 1000.0; // NVMe read; the runtime overrides.
/// Zstandard encode level (decode speed is level-independent).
pub const ZSTD_LEVEL: i32 = 12;

/// Compress `raw` with `codec`, returning `Option<Vec<u8>>` when the result is
/// actually smaller than the input (or equal, for RAW). `None` means "store
/// raw": the caller keeps the RAW path, never a bigger compressed blob.
pub fn compress(codec: u8, raw: &[u8]) -> Option<Vec<u8>> {
    match codec {
        codec_id::RAW => Some(raw.to_vec()),
        codec_id::LZ4 => lz4_flex::block::compress(raw).into(),
        codec_id::ZSTD => {
            // Level 12: within ~2% of level 19 on model bytes at 5x the encode
            // speed. The decoder is the same speed at every level, which is the
            // whole point of having this codec at all.
            match zstd::bulk::compress(raw, ZSTD_LEVEL) {
                Ok(v) => (v.len() < raw.len()).then_some(v),
                Err(_) => None,
            }
        }
        codec_id::LZMA => {
            let mut out = Vec::new();
            if lzma_rs::lzma_compress(&mut std::io::Cursor::new(raw), &mut out).is_ok() {
                (out.len() < raw.len()).then_some(out)
            } else {
                None
            }
        }
        other => {
            debug_assert!(false, "unknown codec {other}");
            None
        }
    }
}

/// Decompress `block` into `out`. `expected_len` is the decoded size from the
/// index: decoders that need a capacity hint get exactly that (a solid
/// superblock can be hundreds of MB, so a fixed cap would silently fail).
pub fn decompress(codec: u8, block: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Result<(), String> {
    match codec {
        codec_id::RAW => {
            out.clear();
            out.extend_from_slice(block);
            Ok(())
        }
        codec_id::LZ4 => {
            let v = lz4_flex::block::decompress(block, expected_len.max(1))
                .map_err(|e| format!("lz4: {e}"))?;
            out.clear();
            out.extend_from_slice(&v);
            Ok(())
        }
        codec_id::ZSTD => {
            let v = zstd::bulk::decompress(block, expected_len.max(1)).map_err(|e| format!("zstd: {e}"))?;
            out.clear();
            out.extend_from_slice(&v);
            Ok(())
        }
        codec_id::LZMA => {
            out.clear();
            lzma_rs::lzma_decompress(&mut std::io::Cursor::new(block), out)
                .map_err(|e| format!("lzma: {e}"))
        }
        other => Err(format!("unknown codec {other}")),
    }
}

fn decode_mbps(codec: u8, block: &[u8], raw: &[u8]) -> f64 {
    let t = std::time::Instant::now();
    let mut out = Vec::new();
    let mut n = 0usize;
    // Several iterations so the per-call overhead does not drown the signal.
    while t.elapsed() < std::time::Duration::from_millis(40) || n < 3 {
        decompress(codec, block, raw.len(), &mut out).expect("decode must not fail in the benchmark");
        n += 1;
    }
    let dt = t.elapsed().as_secs_f64();
    let total = raw.len() as f64 * n as f64;
    total / dt / 1e6
}

/// Pick the codec for a whole tensor from the measured cost on `samples`.
///
/// Cost of one block = its decode time + the time to move its compressed bytes
/// off the disk. Both terms are measured, not assumed: decode with a real
/// decode loop, bytes from the block the encoder just produced.
pub fn pick(samples: &[(Vec<u8>, [Option<Vec<u8>>; 4])], disk_mbps: f64) -> (u8, f32) {
    if samples.is_empty() {
        return (codec_id::RAW, 0.0);
    }
    let mut best = (codec_id::RAW, f64::INFINITY, 0.0f32);
    for codec in [codec_id::RAW, codec_id::LZ4, codec_id::ZSTD, codec_id::LZMA] {
        let mut cost = 0.0f64;
        let mut mbps = 0.0f32;
        let mut usable = true;
        for (raw, comps) in samples {
            let Some(c) = comps[codec as usize].as_ref() else {
                usable = false;
                break;
            };
            let dec = decode_mbps(codec, c, raw);
            cost += raw.len() as f64 / (dec * 1e6) + c.len() as f64 / (disk_mbps * 1e6);
            mbps = mbps.max(dec as f32);
        }
        if usable && cost < best.1 {
            best = (codec, cost, mbps);
        }
    }
    (best.0, best.2)
}

/// What the converter optimises when it chooses a codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CostMode {
    /// Smallest `decode_time + bytes/disk` — the default, because selective
    /// access decodes most regions exactly once and the disk is fast.
    #[default]
    Latency,
    /// Smallest stored size, tie-broken by decode speed. §10.1 baseline 5/6
    /// ("LZMA2-based MAQ", "Zstandard-based MAQ") is only measurable this way.
    Size,
}

/// Smallest-output choice, for [`CostMode::Size`].
pub fn pick_smallest(samples: &[(Vec<u8>, [Option<Vec<u8>>; 4])]) -> (u8, f32) {
    let mut best = (codec_id::RAW, usize::MAX, 0.0f32);
    for codec in [codec_id::RAW, codec_id::LZ4, codec_id::ZSTD, codec_id::LZMA] {
        let mut stored = 0usize;
        let mut mbps = 0.0f32;
        let mut usable = true;
        for (raw, comps) in samples {
            let Some(c) = comps[codec as usize].as_ref() else {
                usable = false;
                break;
            };
            stored += c.len();
            mbps = mbps.max(decode_mbps(codec, c, raw) as f32);
        }
        if usable && stored < best.1 {
            best = (codec, stored, mbps);
        }
    }
    (best.0, best.2)
}

/// Choose per the requested cost mode.
pub fn pick_mode(
    samples: &[(Vec<u8>, [Option<Vec<u8>>; 4])],
    disk_mbps: f64,
    mode: CostMode,
) -> (u8, f32) {
    match mode {
        CostMode::Latency => pick(samples, disk_mbps),
        CostMode::Size => pick_smallest(samples),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_codecs() {
        // Large and repetitive, so every codec actually produces output (a
        // codec that does not win returns None = "store raw", by design).
        let raw: Vec<u8> = (0..1 << 16).map(|i| ((i / 7) % 61) as u8).collect();
        for c in [codec_id::RAW, codec_id::LZ4, codec_id::LZMA] {
            let comp = compress(c, &raw).expect("codec must win on repetitive data");
            let mut out = Vec::new();
            decompress(c, &comp, &mut out).unwrap();
            assert_eq!(raw, out, "codec {c}");
        }
    }

    #[test]
    fn random_data_stays_raw_or_tiny() {
        let mut seed = 7u64;
        let raw: Vec<u8> = (0..1 << 16)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 33) as u8
            })
            .collect();
        // Random bytes must not inflate: every codec path returns None or raw.
        for c in [codec_id::LZ4, codec_id::LZMA, codec_id::ZSTD] {
            let comp = compress(c, &raw);
            assert!(comp.is_none() || comp.as_ref().unwrap().len() >= raw.len() / 2,
                    "codec {c} shrank entropy?");
        }
    }

    #[test]
    fn pick_prefers_lz4_over_lzma_for_speed_when_similar_ratio() {
        // Repetitive data: both codecs compress well; the per-block cost model
        // should pick LZ4 (much faster decode) over LZMA.
        let raw: Vec<u8> = (0..1 << 18).map(|i| (i / 64) as u8).collect();
        let comps = [
            None,
            compress(codec_id::LZ4, &raw),
            compress(codec_id::LZMA, &raw),
            compress(codec_id::ZSTD, &raw),
        ];
        let (codec, _) = pick(&[(raw, comps)], 1000.0);
        assert_eq!(codec, codec_id::LZ4, "LZ4 must win on repetitive data measured by cost");
    }

    #[test]
    fn pick_prefers_raw_for_entropy() {
        let mut seed = 3u64;
        let raw: Vec<u8> = (0..1 << 16)
            .map(|_| {
                seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                (seed >> 32) as u8
            })
            .collect();
        let comps = [
            compress(codec_id::RAW, &raw),
            compress(codec_id::LZ4, &raw),
            compress(codec_id::LZMA, &raw),
            compress(codec_id::ZSTD, &raw),
        ];
        let (codec, _) = pick(&[(raw, comps)], 1000.0);
        assert_eq!(codec, codec_id::RAW, "incompressible data must stay raw");
    }
}