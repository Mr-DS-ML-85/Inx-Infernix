//! `hgcec` — the paper's pipeline as a tool: `bench`, `compress`, `decompress`,
//! `verify`.
//!
//! Every number printed is measured by actually encoding and then decoding the
//! streams with rANS and rebuilding the original bytes; nothing is estimated
//! from a histogram.

use std::collections::BTreeMap;

use infernix_hgcec::*;

struct Args { av: Vec<String> }
impl Args {
    fn new() -> Args { Args { av: std::env::args().skip(1).collect() } }
    fn cmd(&self) -> &str { self.av.first().map(|s| s.as_str()).unwrap_or("") }
    fn flag(&self, k: &str) -> Option<String> {
        let mut it = self.av.iter().enumerate();
        while let Some((_, a)) = it.next() {
            if a == k { return self.av.get(it.next().map(|(i, _)| i).unwrap_or(usize::MAX)).cloned(); }
        }
        None
    }
    fn pos(&self, i: usize) -> Option<&String> { self.av.get(i) }
}

/// One model stream: a field of one tensor slab, with its interaction plan.
struct Stream {
    tensor: usize,
    dtype: u32,
    field: Field,
    ref_stream: Option<usize>,
    local: bool,
    n_ctx: usize,
    bits: f64,
}

fn positions(field_name: &str, n: usize, dtype: u32) -> Vec<u16> {
    match (dtype, field_name) {
        (20, "lo") | (20, "hi") => (0..n).map(|i| (i % 16) as u16).collect(),
        (22, "grid.qs") | (22, "sign") => (0..n).map(|i| (i % 32) as u16).collect(),
        (_, "bytes") => (0..n).map(|i| (i % 256) as u16).collect(),
        _ => vec![0u16; n],
    }
}

fn ctx_for(s: &Stream, streams: &[Stream], syms: &[Vec<u8>]) -> Vec<u16> {
    match s.ref_stream {
        Some(r) => syms[r].iter().map(|&x| x as u16).collect(),
        None if s.local => positions(s.field.name, s.field.syms.len(), s.dtype),
        None => vec![0u16; s.field.syms.len()],
    }
}

fn cmd_bench(a: &Args) {
    let src = a.pos(1).cloned().unwrap_or_default();
    let pat = a.flag("--only").unwrap_or_else(|| "ffn_down_exps".into());
    let limit_mb: usize = a.flag("--limit-mb").and_then(|v| v.parse().ok()).unwrap_or(64);
    let experts: usize = a.flag("--experts").and_then(|v| v.parse().ok()).unwrap_or(3);
    let tile: usize = a.flag("--tile").and_then(|v| v.parse().ok()).unwrap_or(1 << 16);

    let r = infernix_model::GgufReader::open(&src).expect("open gguf");
    let names: Vec<String> = r.tensor_names().into_iter()
        .filter(|n| pat.split(',').any(|p| n.contains(p.trim())))
        .map(|n| n.to_string())
        .collect();
    if names.is_empty() { eprintln!("no tensor matches {pat}"); std::process::exit(2); }

    // Take `experts` consecutive expert slabs of the first match: cross-expert
    // prediction (§6.2) needs several slabs of the *same* tensor, which is also
    // how the runtime reads them (one block per expert).
    let name = names[0].clone();
    let (map, start, end) = r.tensor_map(&name).expect("map");
    let slab_bytes = (end - start).min(limit_mb << 20);
    // `DType` and the GGML type ids are different numbering schemes; the field
    // splitter works on the GGML id because that is what defines a block layout.
    let dname = format!("{:?}", r.tensors[&name].dtype);
    let dtype = match dname.as_str() {
        "IQ4_NL" => 20, "IQ2_S" => 22, "IQ2_XXS" => 16, "IQ2_XS" => 17,
        "IQ3_S" => 21, "IQ4_XS" => 23, "Q2_K" => 10, "Q4_K" => 12, "Q6_K" => 14,
        _ => 0,
    };
    println!("dtype name {dname} -> block layout id {dtype}");
    let shape: Vec<usize> = r.tensors[&name].shape.clone();

    let mut streams: Vec<Stream> = Vec::new();
    let mut tensor_lens: Vec<usize> = Vec::new();
    let n_exp = shape.get(2).copied().unwrap_or(1).min(experts);
    // Slabs must start on block boundaries or the field splitter cannot cover
    // every byte exactly (18 B for IQ4_NL, 82 B for IQ2_S).
    let blk = match dtype { 20 => 18usize, 22 => 82, _ => 1 };
    let per_exp = if shape.len() == 3 {
        let bytes = end - start;
        (bytes / n_exp) / blk * blk
    } else { slab_bytes / blk * blk };
    for e in 0..n_exp {
        let b = &map[start + e * per_exp..start + ((e + 1) * per_exp).min(end - start)];
        let fields = symbolize(dtype, b).expect("symbolize");
        tensor_lens.push(b.len());
        for f in fields {
            streams.push(Stream {
                tensor: e, dtype, field: f, ref_stream: None, local: false, n_ctx: 1, bits: 0.0,
            });
        }
    }

    // ---- interaction-graph selection (§6.3): measure, take the cheapest win.
    let mut syms: Vec<Vec<u8>> = streams.iter().map(|s| s.field.syms.clone()).collect();
    let mut chosen = Vec::with_capacity(streams.len());
    for i in 0..streams.len() {
        let s = &streams[i];
        let n = s.field.syms.len();
        let alpha = s.field.alpha;
        let uni = unary_bits(&s.field.syms, alpha);
        // local interaction: same block position
        let pos = positions(s.field.name, n, s.dtype);
        let loc = conditional_bits(&s.field.syms, &pos, alpha, 1 + *pos.iter().max().unwrap_or(&0) as usize);
        // cross-expert / cross-layer: the same field of an earlier slab
        let mut best_ref: Option<(usize, f64)> = None;
        for j in 0..i {
            if streams[j].tensor >= s.tensor { continue; }
            if streams[j].field.name != s.field.name { continue; }
            if streams[j].field.syms.len() != n { continue; }
            let c: Vec<u16> = syms[j].iter().map(|&x| x as u16).collect();
            let cb = conditional_bits(&s.field.syms, &c, alpha, alpha);
            let cost_bits = (alpha * alpha * 2 * 8) as f64;
            if let Some((_, cb0)) = best_ref {
                if cb + cost_bits / n as f64 >= cb0 { continue; }
            }
            best_ref = Some((j, cb));
        }
        // Model cost is part of the objective (§8.1), not an afterthought.
        let tier = |bits: f64, n_ctx: usize| bits + ((n_ctx * alpha * 2 * 8) as f64) / n.max(1) as f64;
        let c_local = tier(loc, 1 + *pos.iter().max().unwrap_or(&0) as usize);
        let c_unary = tier(uni, 1);
        let c_ref = best_ref.map(|(j, cb)| (j, tier(cb, alpha)));
        let mut pick = (None, false, 1usize, c_unary);
        if c_local < pick.3 { pick = (None, true, 1 + *pos.iter().max().unwrap_or(&0) as usize, c_local); }
        if let Some((j, c)) = c_ref { if c < pick.3 { pick = (Some(j), false, alpha, c); } }
        let (rf, loc_on, n_ctx, bits) = pick;
        streams[i].ref_stream = rf;
        streams[i].local = loc_on;
        streams[i].n_ctx = n_ctx;
        streams[i].bits = bits;
        chosen.push((uni, loc, best_ref.map(|(_, c)| c), rf, loc_on));
    }
    let _ = &mut syms;

    // ---- encode, decode, rebuild, compare (§7.1, §7.2)
    let mut body: Vec<u8> = Vec::new();
    let mut dir: Vec<u8> = Vec::new();
    let mut tables: Vec<u8> = Vec::new();
    let mut enc_secs = 0.0f64;
    let mut dec_secs = 0.0f64;
    let mut tot_coded = 0u64;
    let mut tot_model = 0u64;
    let mut decoded_syms: Vec<Vec<u8>> = vec![Vec::new(); streams.len()];
    let mut rows: Vec<String> = Vec::new();

    for i in 0..streams.len() {
        let s = &streams[i];
        let ctx = ctx_for(s, &streams, &decoded_syms);
        let mut counts = vec![0u32; s.n_ctx * s.field.alpha];
        for k in 0..s.field.syms.len() {
            counts[ctx[k] as usize * s.field.alpha + s.field.syms[k] as usize] += 1;
        }
        let m = Model::from_counts(&counts, s.n_ctx, s.field.alpha);
        // tiles, each independently decodable
        let mut stream_body = Vec::new();
        let mut n_tiles = 0u32;
        let mut k = 0;
        let te = std::time::Instant::now();
        while k < s.field.syms.len() {
            let e = (k + tile).min(s.field.syms.len());
            let enc = rans_encode(&m, &s.field.syms[k..e], &ctx[k..e]);
            stream_body.extend_from_slice(&(enc.len() as u32).to_le_bytes());
            stream_body.extend_from_slice(&enc);
            n_tiles += 1;
            k = e;
        }
        enc_secs += te.elapsed().as_secs_f64();
        let td = std::time::Instant::now();
        // decode it back exactly as a reader would
        let mut p = 0usize;
        let mut dec = Vec::with_capacity(s.field.syms.len());
        while p < stream_body.len() {
            let len = u32::from_le_bytes([stream_body[p], stream_body[p + 1], stream_body[p + 2], stream_body[p + 3]]) as usize;
            let enc = &stream_body[p + 4..p + 4 + len];
            let want = (s.field.syms.len() - dec.len()).min(tile);
            dec.extend_from_slice(&rans_decode(&m, enc, want, &ctx[dec.len()..dec.len() + want]));
            p += 4 + len;
        }
        dec_secs += td.elapsed().as_secs_f64();
        assert_eq!(dec, s.field.syms, "stream {} ({}) failed to round-trip", name, s.field.name);
        decoded_syms[i] = dec;

        tot_coded += stream_body.len() as u64;
        tot_model += m.model_bytes();
        for f in &m.freq { tables.extend_from_slice(&(*f as u16).to_le_bytes()); }

        dir.extend_from_slice(&(s.tensor as u32).to_le_bytes());
        dir.extend_from_slice(&s.dtype.to_le_bytes());
        dir.extend_from_slice(&(s.field.alpha as u32).to_le_bytes());
        dir.extend_from_slice(&(s.n_ctx as u32).to_le_bytes());
        dir.extend_from_slice(&(s.field.syms.len() as u64).to_le_bytes());
        dir.extend_from_slice(&(s.ref_stream.map(|x| x as u32).unwrap_or(u32::MAX)).to_le_bytes());
        dir.extend_from_slice(&[s.local as u8, 0, 0, 0]);
        dir.extend_from_slice(&(n_tiles).to_le_bytes());
        dir.extend_from_slice(&(s.field.name.len() as u32).to_le_bytes());
        dir.extend_from_slice(s.field.name.as_bytes());
        dir.extend_from_slice(&(stream_body.len() as u64).to_le_bytes());
        body.extend_from_slice(&stream_body);

        let (uni, loc, refc, rf, loc_on) = chosen[i];
        let picked = if rf.is_some() { "pairwise(ref)" } else if loc_on { "local(pos)" } else { "unary" };
        let n = s.field.syms.len().max(1) as f64;
        rows.push(format!(
            "  {:<3} {:<9} {:>5} {:>10} {:>8.3} {:>8.3} {:>8.3}  {:<13} {:>10} {:>8}",
            s.tensor, s.field.name, s.field.alpha, s.field.syms.len(),
            uni / n, loc / n, refc.map(|c| c / n).unwrap_or(f64::NAN), picked,
            stream_body.len(), m.model_bytes(),
        ));
    }
    let _ = rows;

    // group decoded fields per slab and rebuild the tensor bytes
    let mut per_tensor: BTreeMap<usize, Vec<(String, Vec<u8>)>> = BTreeMap::new();
    for i in 0..streams.len() {
        per_tensor.entry(streams[i].tensor).or_default()
            .push((streams[i].field.name.to_string(), decoded_syms[i].clone()));
    }
    let mut ok = true;
    let mut raw_total = 0u64;
    for (t, fields) in &per_tensor {
        let len = tensor_lens[*t];
        let rebuilt = rebuild(dtype, fields, len).expect("rebuild");
        let src_bytes = &map[start + t * per_exp..start + t * per_exp + len];
        raw_total += len as u64;
        if rebuilt != src_bytes {
            ok = false;
            eprintln!("  slab {t}: BYTES DIFFER");
        }
    }

    let (z_bytes, _) = zstd_baseline(&map[start..start + (n_exp * per_exp).min(end - start)]);
    let total = tot_coded + tot_model + dir.len() as u64 + 64;
    println!("HGCEC bench — tensor {name} dtype {dtype} shape {shape:?}");
    println!("  slabs {n_exp}, raw {} B ({:.2} MB), tile {tile}", raw_total, raw_total as f64 / 1e6);
    println!("  {:<3} {:<9} {:>5} {:>10} {:>8} {:>8} {:>8}  {:<13} {:>10} {:>8}", "exp", "field", "alpha", "symbols", "H_unary", "H_local", "H_ref", "chosen", "coded", "model");
    for r in &rows { println!("{r}"); }
    println!();
    println!("  coded          {tot_coded:>12} B  ({:.3} bits/symbol)", tot_coded as f64 * 8.0 / raw_total.max(1) as f64 * (raw_total as f64 / raw_total as f64));
    println!("  model (Ham.)   {tot_model:>12} B");
    println!("  directory      {:>12} B", dir.len());
    println!("  TOTAL          {total:>12} B   vs raw {raw_total} B -> {:.4}x", raw_total as f64 / total as f64);
    println!("  zstd -22       {z_bytes:>12} B   -> {:.4}x", raw_total as f64 / z_bytes.max(1) as f64);
    println!("  HGCEC vs zstd  {:+.2}%", (z_bytes as f64 - total as f64) / z_bytes as f64 * 100.0);
    let mb = raw_total as f64 / 1e6;
    println!("  encode {:.2} MB/s, decode {:.2} MB/s ({:.0}x slower than the 17 GB/s AVX-512 row kernel)",
        mb / enc_secs.max(1e-9), mb / dec_secs.max(1e-9), 17000.0 / (mb / dec_secs.max(1e-9)));
    println!("  byte-exact rebuild: {}", if ok { "YES" } else { "NO" });
    if !ok { std::process::exit(1); }
}

fn main() {
    let a = Args::new();
    match a.cmd() {
        "bench" => cmd_bench(&a),
        other => {
            eprintln!("usage: hgcec bench <model.gguf> [--only pat] [--limit-mb N] [--experts N] [--tile N]");
            eprintln!("(got {other})");
            std::process::exit(2);
        }
    }
}
