//! `maq` — inspect, convert and verify 7z-MAQ archives.
//!
//! ```text
//! maq info    model.maq                 # header, per-tensor codecs, ratio
//! maq convert model.gguf -o model.maq   # GGUF -> MAQ (lossless)
//! maq verify  model.gguf model.maq      # byte-exact check, tensor by tensor
//! maq extract model.maq -o restored.gguf
//! maq bench   model.gguf [tensor...]    # codec ratio/speed on real tensors
//! ```

use infernix_maq::format::codec_id;
use infernix_maq::reader::MaqArchive;
use infernix_maq::writer::WriteOptions;
use std::io::Write;
use std::time::Instant;

fn codec_name(c: u8) -> &'static str {
    match c {
        codec_id::RAW => "raw",
        codec_id::LZ4 => "lz4",
        codec_id::LZMA => "lzma",
        codec_id::ZSTD => "zstd",
        _ => "?",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: maq <info|convert|verify|extract|bench> ...");
        std::process::exit(2);
    }
    match args[0].as_str() {
        "info" => info(&args[1]),
        "convert" => convert(&args[1..]),
        "verify" => verify(&args[1], &args[2]),
        "extract" => extract(&args[1..]),
        "bench" => bench(&args[1..]),
        other => {
            eprintln!("unknown subcommand {other}");
            std::process::exit(2);
        }
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn info(path: &str) {
    let a = MaqArchive::open(path).expect("open archive");
    let h = a.header();
    println!("{path}");
    println!(
        "  header region : {} -> {} bytes ({})",
        h.model_header_len,
        h.model_header_stored,
        codec_name(h.model_header_codec)
    );
    println!("  tensors       : {}", h.n_tensors);
    println!("  superblocks   : {}", h.n_superblocks);
    println!("  blocks        : {}", h.n_blocks);
    println!(
        "  payload       : {:.3} GB -> {:.3} GB  ({:.3}x)",
        h.raw_bytes as f64 / 1e9,
        h.stored_bytes as f64 / 1e9,
        h.raw_bytes as f64 / h.stored_bytes.max(1) as f64
    );
    println!("  {:<44} {:>10} {:>6} {:>9}", "tensor", "raw MB", "codec", "MB/s");
    let mut shown = 0;
    for t in a.tensors().iter() {
        if shown < 24 || t.raw_bytes > 1 << 30 {
            println!(
                "  {:<44} {:>10.1} {:>6} {:>9.0}",
                if t.name.len() > 44 { &t.name[..44] } else { &t.name },
                t.raw_bytes as f64 / 1e6,
                codec_name(t.chosen_codec.max(0) as u8),
                t.decode_mbps
            );
            shown += 1;
        }
    }
}

/// `--part k`: archive only shard `k` of a split pack, into
/// `<stem>-0000(k+1)-of-0000N.maq`. The parts are merged on open.
fn part_output_name(src: &str, part: usize, n_files: usize) -> String {
    let path = std::path::Path::new(src);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let toks: Vec<&str> = stem.split('-').collect();
    let prefix = match toks.iter().position(|t| *t == "of") {
        Some(p) if p > 0 => toks[..p - 1].join("-"),
        _ => stem.to_string(),
    };
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    dir.join(format!("{prefix}-{:05}-of-{:05}.maq", part + 1, n_files))
        .to_string_lossy().to_string()
}

/// Write options shared by whole-model and per-part conversion.
fn part_write_options(args: &[String]) -> WriteOptions {
    let solid = match flag(args, "--solid").as_deref() {
        Some("none") => infernix_maq::writer::Solid::None,
        Some("layer") => infernix_maq::writer::Solid::Layer,
        Some("hybrid") => infernix_maq::writer::Solid::Hybrid,
        _ => infernix_maq::writer::Solid::Tensor,
    };
    WriteOptions {
        block_bytes: flag(args, "--block").and_then(|v| v.parse().ok()).unwrap_or(1_770_000),
        disk_mbps: flag(args, "--disk-mbps").and_then(|v| v.parse().ok())
            .unwrap_or(infernix_maq::codec::DEFAULT_DISK_MBPS),
        cost_mode: match flag(args, "--codec-mode").as_deref() {
            Some("size") | Some("ratio") => infernix_maq::codec::CostMode::Size,
            _ => infernix_maq::codec::CostMode::Latency,
        },
        force_codec: match flag(args, "--codec").as_deref() {
            Some("lz4") => Some(codec_id::LZ4),
            Some("lzma") => Some(codec_id::LZMA),
            Some("zstd") => Some(codec_id::ZSTD),
            Some("raw") | Some("none") => Some(codec_id::RAW),
            _ => None,
        },
        store_raw: args.iter().any(|a| a == "--raw"),
        align: flag(args, "--align").and_then(|v| v.parse().ok()).unwrap_or(4096),
        solid,
        solid_max_bytes: flag(args, "--solid-max-mb")
            .and_then(|v| v.parse::<usize>().ok()).map(|mb| mb << 20).unwrap_or(640 << 20),
        ..Default::default()
    }
}

fn convert(args: &[String]) {
    let src = &args[0];
    let part: Option<usize> = flag(args, "--part").and_then(|v| v.parse::<usize>().ok());
    let out = match (&part, flag(args, "-o")) {
        (Some(_), Some(o)) => o,
        (Some(k), None) => {
            let r = infernix_model::GgufReader::open(src).expect("open gguf");
            part_output_name(src, *k, r.n_files())
        }
        (None, Some(o)) => o,
        (None, None) => src.replace(".gguf", ".maq"),
    };
    if let Some(k) = part {
        let r = infernix_model::GgufReader::open(src).expect("open gguf");
        let mut f = std::fs::File::create(&out).expect("create archive");
        let opt = part_write_options(args);
        let t = Instant::now();
        let cs = infernix_model::maq::convert_part(&r, &mut f, &opt, k).expect("convert part");
        println!("{} [part {}/{}] -> {}: {} tensors in {:.1}s, {:.3} GB -> {:.3} GB ({:.3}x)",
            src, k + 1, r.n_files(), out, cs.n_tensors, t.elapsed().as_secs_f64(),
            cs.stats.raw_bytes as f64 / 1e9, cs.stats.stored_bytes as f64 / 1e9, cs.stats.ratio());
        return;
    }
    let block_bytes: usize = flag(args, "--block").and_then(|v| v.parse().ok()).unwrap_or(1_770_000);
    let raw = args.iter().any(|a| a == "--raw");
    let align: usize = flag(args, "--align").and_then(|v| v.parse().ok()).unwrap_or(4096);
    // §12: restart granularity is a measured trade-off, so it is a flag.
    let solid = match flag(args, "--solid").as_deref() {
        Some("none") => infernix_maq::writer::Solid::None,
        Some("layer") => infernix_maq::writer::Solid::Layer,
        Some("hybrid") => infernix_maq::writer::Solid::Hybrid,
        _ => infernix_maq::writer::Solid::Tensor,
    };
    let solid_max_bytes: usize = flag(args, "--solid-max-mb")
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb << 20)
        .unwrap_or(640 << 20);
    let cost_mode = match flag(args, "--codec-mode").as_deref() {
        Some("size") | Some("ratio") => infernix_maq::codec::CostMode::Size,
        _ => infernix_maq::codec::CostMode::Latency,
    };
    let disk_mbps: f64 = flag(args, "--disk-mbps").and_then(|v| v.parse().ok()).unwrap_or(infernix_maq::codec::DEFAULT_DISK_MBPS);
    let force_codec = match flag(args, "--codec").as_deref() {
        Some("lz4") => Some(codec_id::LZ4),
        Some("lzma") => Some(codec_id::LZMA),
        Some("zstd") => Some(codec_id::ZSTD),
        Some("raw") | Some("none") => Some(codec_id::RAW),
        _ => None,
    };
    let opt = WriteOptions {
        block_bytes,
        disk_mbps,
        cost_mode,
        force_codec,
        store_raw: raw,
        align,
        solid,
        solid_max_bytes,
        ..Default::default()
    };
    let _ = part;
    let r = infernix_model::GgufReader::open(src).expect("open gguf");
    let mut f = std::fs::File::create(&out).expect("create archive");
    let only = flag(args, "--only");
    let t = Instant::now();
    let cs = infernix_model::maq::convert_filtered(&r, &mut f, &opt, only.as_deref()).expect("convert");
    const RAW: u32 = 0;
    const LZ4: u32 = 1;
    const LZMA: u32 = 2;
    println!(
        "{} -> {}: {} tensors, {} superblocks, {} blocks in {:.1}s\n  {:.3} GB -> {:.3} GB ({:.3}x)  raw={} lz4={} lzma={}  peak group {:.0} MB",
        src,
        out,
        cs.n_tensors,
        cs.stats.n_superblocks,
        cs.stats.n_blocks,
        t.elapsed().as_secs_f64(),
        cs.stats.raw_bytes as f64 / 1e9,
        cs.stats.stored_bytes as f64 / 1e9,
        cs.stats.ratio(),
        cs.stats.by_codec[RAW as usize],
        cs.stats.by_codec[LZ4 as usize],
        cs.stats.by_codec[LZMA as usize],
        cs.stats.peak_group_bytes as f64 / 1e6
    );
}

fn verify(gguf: &str, maq: &str) {
    let r = infernix_model::GgufReader::open(gguf).expect("open gguf");
    let a = MaqArchive::open(maq).expect("open archive");
    let t = Instant::now();
    let only = flag(&std::env::args().collect::<Vec<_>>(), "--only");
    let problems = infernix_model::maq::verify_filtered(&r, &a, only.as_deref()).expect("verify");
    if problems.is_empty() {
        println!("OK: every tensor reconstructed byte for byte in {:.1}s", t.elapsed().as_secs_f64());
    } else {
        eprintln!("FAILED: {} problem(s)", problems.len());
        for p in problems.iter().take(20) {
            eprintln!("  {p}");
        }
        std::process::exit(1);
    }
}

fn extract(args: &[String]) {
    let src = &args[0];
    let out = flag(args, "-o").unwrap_or_else(|| src.replace(".maq", ".out"));
    let a = MaqArchive::open(src).expect("open archive");
    let mut f = std::fs::File::create(&out).expect("create output");
    let t = Instant::now();
    let n = a.extract(&mut f).expect("extract");
    f.flush().ok();
    println!("{src} -> {out}: {:.3} GB in {:.1}s", n as f64 / 1e9, t.elapsed().as_secs_f64());
}

/// Codec measurement on real tensors: the numbers the paper asks for, per
/// tensor category (quantized expert slabs vs dense vs embedding).
fn bench(args: &[String]) {
    let src = &args[0];
    let r = infernix_model::GgufReader::open(src).expect("open gguf");
    let want: Vec<String> = args[1..].iter().filter(|a| !a.starts_with('-')).cloned().collect();
    let limit: usize = flag(args, "--limit").and_then(|v| v.parse().ok()).unwrap_or(3);
    println!(
        "{:<44} {:>8} {:>8} {:>8} {:>9} {:>9} {:>9}",
        "tensor", "MB", "raw", "lz4", "lzma", "lz4 MB/s", "lzma MB/s"
    );
    for (name, info) in &r.tensors {
        if !want.is_empty() && !want.iter().any(|w| name.contains(w.as_str())) {
            continue;
        }
        if info.n_bytes < 100_000 {
            continue;
        }
        let (map, start, end) = r.tensor_map(name).unwrap();
        let raw = &map[start..end];
        // Measure on the first `limit` MB only: LZMA encoding is the slow part.
        let n = (end - start).min(limit << 20);
        let sample = &raw[..n];
        let mut ratios = [0.0f64; 3];
        let mut mbps = [0.0f64; 3];
        for c in [codec_id::RAW, codec_id::LZ4, codec_id::LZMA] {
            let Some(comp) = infernix_maq::codec::compress(c, sample) else {
                ratios[c as usize] = 1.0;
                continue;
            };
            ratios[c as usize] = sample.len() as f64 / comp.len() as f64;
            let t = Instant::now();
            let mut reps = 0;
            let mut out = Vec::new();
            while t.elapsed() < std::time::Duration::from_millis(120) || reps < 3 {
                infernix_maq::codec::decompress(c, &comp, sample.len(), &mut out).unwrap();
                reps += 1;
            }
            mbps[c as usize] = (sample.len() * reps) as f64 / t.elapsed().as_secs_f64() / 1e6;
        }
        println!(
            "{:<44} {:>8.1} {:>8.3} {:>8.3} {:>8.3} {:>9.0} {:>9.0}",
            if name.len() > 44 { &name[..44] } else { name },
            sample.len() as f64 / 1e6,
            ratios[0], ratios[1], ratios[2],
            mbps[1], mbps[2]
        );
    }
    let t = Instant::now();
    let _ = t;
}