//! Rewrite selected tensor payloads at a lower bit width and emit them as a
//! GGUF *overlay* (a sidecar whose tensors replace the model's on load).
//!
//! This is the lossy path of the 7z-MAQ paper, section 7.1: it changes the
//! quantized representation, which is exactly what MAQ compression must never
//! do. It exists because a lossless archive cannot shrink IQ-quantized experts
//! (measured 1.000-1.008x with xz -9 and zstd -22 --long=27), so the only way
//! to move fewer bytes per token on an I/O-bound decoder is fewer bits.
//!
//! The conversion runs on the GPU (`CudaContextWrapper::iq4nl_to_q2_0`), the
//! overlay keeps the original pack on disk untouched, and the engine picks the
//! new tensors up through `GgufReader::merge_sidecar_override` (env
//! `INX_OVERLAY`).
//!
//! Usage:
//!   requant -m model.gguf -o experts-q2_0.gguf --only down_exps
//!   INX_OVERLAY=experts-q2_0.gguf inx run -m model.gguf ...

use std::io::Write;
use std::time::Instant;

const ALIGN: usize = 32;
// ggml type ids (gguf.rs keeps the same table).
const GGML_TYPE_IQ4_NL: u32 = 20;
const GGML_TYPE_Q2_0: u32 = 42;
const GGML_TYPE_Q2_K: u32 = 10;
const GGML_TYPE_IQ2_XXS: u32 = 16;

fn align_up(v: usize, a: usize) -> usize { v.div_ceil(a) * a }

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut model, mut out) = (None, None);
    let mut only: Vec<String> = Vec::new();
    let mut target = "q2_0".to_string();
    let mut limit: Option<usize> = None;
    let mut cpu_only = false;
    let mut list = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model = args.next(),
            "-o" | "--out" => out = args.next(),
            "--only" => only.extend(args.next().unwrap_or_default()
                .split(',').filter(|s| !s.is_empty()).map(|s| s.to_string())),
            "--to" => target = args.next().unwrap_or_else(|| "q2_0".into()),
            "--limit" => limit = args.next().and_then(|v| v.parse().ok()),
            "--cpu" => cpu_only = true,
            "--list" => { list = true; }
            "--help" | "-h" => usage(),
            other => { eprintln!("unknown argument {other}"); usage(); }
        }
    }
    let model = model.unwrap_or_else(|| usage());
    if list { return list_candidates(&model, &only, 64); }
    let Some(out) = out else { usage() };
    let target = match target.as_str() {
        "q2_0" => (GGML_TYPE_Q2_0, 64usize, 18usize),
        "q2_k" => (GGML_TYPE_Q2_K, 256usize, 84usize),
        // The one 2-bit target the runtime has an AVX-512 row kernel for, so it
        // is the only conversion that gets smaller *and* faster (see
        // `iq2xxs_row_dot_avx512`).
        "iq2_xxs" => (GGML_TYPE_IQ2_XXS, 256usize, 66usize),
        other => { eprintln!("--to {other}: only q2_0, q2_k and iq2_xxs exist"); std::process::exit(2); }
    };
    if let Err(e) = run(&model, &out, &only, target, limit, cpu_only) {
        eprintln!("requant: {e}");
        std::process::exit(1);
    }
}

/// Print what a conversion would touch: dtype mix and per-tensor sizes.
fn list_candidates(model: &str, only: &[String], block_w: usize) {
    let g = infernix_model::GgufReader::open(model).expect("open");
    let mut total_in = 0usize;
    let mut total_out = 0usize;
    let mut n = 0usize;
    let mut by_dtype: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut names: Vec<&str> = g.tensor_names();
    names.sort();
    for name in names {
        let Some(info) = g.tensors.get(name) else { continue };
        let nb = info.n_elements / block_w * 18;
        let e = by_dtype.entry(format!("{:?}", info.dtype)).or_default();
        e.0 += 1; e.1 += info.n_bytes;
        if info.dtype != infernix_core::DType::IQ4_NL { continue; }
        if !only.is_empty() && !only.iter().any(|p| name.contains(p.as_str())) { continue; }
        let inner = info.shape.first().copied().unwrap_or(0);
        if inner % block_w != 0 || info.n_elements % block_w != 0 {
            println!("  SKIP {name}: {:?} {:.2} GB (ne0 {inner} % {block_w} != 0)",
                info.shape, info.n_bytes as f64 / 1e9);
            continue;
        }
        total_in += info.n_bytes; total_out += nb; n += 1;
        if n <= 12 { println!("  {name}: {:?} {:?} {:.1} MB -> {:.1} MB",
            info.dtype, info.shape, info.n_bytes as f64 / 1e6, nb as f64 / 1e6); }
    }
    println!("candidates: {n} tensors, {:.2} GB -> {:.2} GB ({:.3}x)",
        total_in as f64 / 1e9, total_out as f64 / 1e9, total_in as f64 / total_out as f64);
    for (d, (c, b)) in by_dtype {
        println!("  {d:12} {c:5} tensors {:7.2} GB", b as f64 / 1e9);
    }
}

fn usage() -> ! {
    eprintln!("requant -m model.gguf -o overlay.gguf [--only sub,str] [--to q2_0|q2_k] [--limit N] [--cpu]");
    std::process::exit(2);
}

fn run(
    model: &str,
    out: &str,
    only: &[String],
    (type_id, block_w, block_b): (u32, usize, usize),
    limit: Option<usize>,
    cpu_only: bool,
) -> Result<(), String> {
    let g = infernix_model::GgufReader::open(model).map_err(|e| format!("open {model}: {e}"))?;
    // Everything that is IQ4_NL, matches the filter, and whose rows are whole
    // new-format blocks (ne[0] % block_w == 0, or the whole tensor for a
    // 3-D expert slab where the inner dim is what the kernels walk).
    let mut chosen: Vec<(String, Vec<usize>, usize)> = Vec::new();
    for name in g.tensor_names() {
        if g.tensor_dtype(name) != Some(infernix_core::DType::IQ4_NL) {
            continue;
        }
        if !only.is_empty() && !only.iter().any(|p| name.contains(p.as_str())) {
            continue;
        }
        let Some(info) = g.tensors.get(name) else { continue };
        let inner = info.shape.first().copied().unwrap_or(0);
        if inner % block_w != 0 || info.n_elements % block_w != 0 {
            eprintln!("skip {name}: ne0 {inner} is not a multiple of {block_w}");
            continue;
        }
        chosen.push((name.to_string(), info.shape.clone(), info.n_elements));
    }
    chosen.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(n) = limit { chosen.truncate(n); }
    if chosen.is_empty() {
        return Err("no tensor matched".into());
    }

    // Sizes after conversion, then the offsets the tensor infos will carry.
    let mut offsets = Vec::new();
    let mut cursor = 0usize;
    for (_, _, n) in &chosen {
        offsets.push(cursor);
        cursor = align_up(cursor + n / block_w * block_b, ALIGN);
    }
    let payload_len = cursor;

    let mut f = std::fs::File::create(out).map_err(|e| format!("create {out}: {e}"))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, &mut f);

    // ── Header: magic, version, counts, one kv (the architecture, which the
    // overlay merge compares), then the tensor infos.
    w.write_all(b"GGUF").map_err(|e| e.to_string())?;
    w.write_all(&3u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(chosen.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&1u64.to_le_bytes()).map_err(|e| e.to_string())?;
    let arch = g.architecture().to_string();
    write_str(&mut w, "general.architecture")?;
    w.write_all(&8u32.to_le_bytes()).map_err(|e| e.to_string())?;
    write_str(&mut w, &arch)?;
    for ((name, shape, _), off) in chosen.iter().zip(offsets.iter()) {
        write_str(&mut w, name)?;
        w.write_all(&(shape.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for d in shape { w.write_all(&(*d as u64).to_le_bytes()).map_err(|e| e.to_string())?; }
        w.write_all(&type_id.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(*off as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    }
    let header_len = {
        use std::io::Seek;
        let pos = w.stream_position().map_err(|e| e.to_string())?;
        let pad = align_up(pos as usize, ALIGN) - pos as usize;
        w.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
        pos as usize + pad
    };
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    println!("overlay: {} tensors, header {header_len} B, payload {:.2} GB",
             chosen.len(), payload_len as f64 / 1e9);

    // ── Payloads.
    let mut gpu = None;
    #[cfg(feature = "cuda")]
    if !cpu_only {
        if infernix_tensor::cuda::is_cuda_available() {
            gpu = infernix_tensor::cuda::CudaContextWrapper::new(0).ok();
        }
        if gpu.is_none() { eprintln!("no CUDA device, falling back to the CPU encoder"); }
    }
    let _ = cpu_only;
    let mut f = std::fs::OpenOptions::new().write(true).open(out).map_err(|e| e.to_string())?;
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(header_len as u64)).map_err(|e| e.to_string())?;
    let (mut in_total, mut out_total) = (0usize, 0usize);
    let t0 = Instant::now();
    for (idx, ((name, _, n_elems), off)) in chosen.iter().zip(offsets.iter()).enumerate() {
        let src = g.tensor_bytes(name).map_err(|e| format!("{name}: {e}"))?;
        let want = n_elems / block_w * block_b;
        let mut dst = vec![0u8; want];
        let t = Instant::now();
        match &gpu {
            Some(ctx) => requant_gpu(ctx, src, &mut dst, *n_elems, type_id)?,
            None => requant_cpu(src, &mut dst, *n_elems, type_id)?,
        }
        let pad = align_up(off + want, ALIGN) - (off + want);
        f.seek(std::io::SeekFrom::Start((header_len + off) as u64)).map_err(|e| e.to_string())?;
        f.write_all(&dst).map_err(|e| e.to_string())?;
        if pad > 0 { f.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?; }
        in_total += src.len();
        out_total += dst.len();
        println!("  [{}/{}] {name}: {:.1} MB -> {:.1} MB in {:.2}s{}",
            idx + 1, chosen.len(), src.len() as f64 / 1e6, dst.len() as f64 / 1e6,
            t.elapsed().as_secs_f64(), if gpu.is_some() { " (cuda)" } else { "" });
    }
    f.flush().map_err(|e| e.to_string())?;
    println!("done: {:.2} GB -> {:.2} GB ({:.3}x) in {:.1}s",
        in_total as f64 / 1e9, out_total as f64 / 1e9,
        in_total as f64 / out_total as f64, t0.elapsed().as_secs_f64());
    Ok(())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    w.write_all(&(s.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

/// Chunked so the f32 intermediate stays small: 8 Mi weights is 32 MiB of f32,
/// against a 3.4 GiB f32 image for a whole expert slab.
const CHUNK_WEIGHTS: usize = 8 << 20;

#[cfg(feature = "cuda")]
fn requant_gpu(
    ctx: &infernix_tensor::cuda::CudaContextWrapper,
    src: &[u8],
    dst: &mut [u8],
    n_elems: usize,
    type_id: u32,
) -> Result<(), String> {
    let (block_w, block_b) = match type_id { GGML_TYPE_Q2_0 => (64, 18), _ => (256, 84) };
    let mut done = 0usize;
    while done < n_elems {
        let n = CHUNK_WEIGHTS.min(n_elems - done);
        let s_in = &src[done / 32 * 18..(done + n) / 32 * 18];
        let d_out = &mut dst[done / block_w * block_b..(done + n) / block_w * block_b];
        let dev_in = ctx.host_to_device_u8(s_in)?;
        let mut dev_out = ctx.alloc_u8(d_out.len())?;
        match type_id {
            GGML_TYPE_Q2_0 => ctx.iq4nl_to_q2_0(&dev_in, &mut dev_out, n)?,
            GGML_TYPE_IQ2_XXS => ctx.iq4nl_to_iq2_xxs(&dev_in, &mut dev_out, n)?,
            _ => ctx.iq4nl_to_q2_k(&dev_in, &mut dev_out, n)?,
        }
        let got = ctx.device_to_host_u8(&dev_out)?;
        d_out.copy_from_slice(&got);
        done += n;
    }
    Ok(())
}

fn requant_cpu(src: &[u8], dst: &mut [u8], n_elems: usize, type_id: u32) -> Result<(), String> {
    use infernix_tensor::ggml_quant::{decode32, quantize_row_q2_0, quantize_row_q2_k, QFmt};
    let block_w = if type_id == GGML_TYPE_Q2_0 { 64 } else { 256 };
    let mut f = vec![0f32; block_w];
    let mut y = [0f32; 32];
    let mut s = 0usize;
    while s < n_elems {
        let n = CHUNK_WEIGHTS.min(n_elems - s);
        for k in 0..n / 32 {
            decode32(QFmt::IQ4_NL, &src[(s + k * 32) / 32 * 18..][..18], 0, &mut y);
            f[k * 32..k * 32 + 32].copy_from_slice(&y);
        }
        let out_off = s / block_w * tt(type_id);
        match type_id {
            GGML_TYPE_Q2_0 => quantize_row_q2_0(&f[..n], &mut dst[out_off..out_off + n / 64 * 18]),
            GGML_TYPE_IQ2_XXS => infernix_tensor::ggml_quant::quantize_row_iq2_xxs(&f[..n], &mut dst[out_off..out_off + n / 256 * 66]),
            _ => quantize_row_q2_k(&f[..n], &mut dst[out_off..out_off + n / 256 * 84]),
        }
        s += n;
    }
    Ok(())
}

#[inline]
fn tt(type_id: u32) -> usize { if type_id == GGML_TYPE_Q2_0 { 18 } else { 84 } }
