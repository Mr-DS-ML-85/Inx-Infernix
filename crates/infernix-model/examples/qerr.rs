//! Which 2-bit format keeps more of a real IQ2_S expert row?
use infernix_tensor::ggml_quant::{decode32, quantize_row_iq2_xxs, quantize_row_q2_0, QFmt};
fn main() {
    let p = std::env::args().nth(1).unwrap();
    let r = infernix_model::GgufReader::open(&p).unwrap();
    let name: String = std::env::args().nth(2).unwrap_or_else(|| "blk.0.ffn_gate_exps.weight".into());
    let name = name.as_str();
    let t = &r.tensors[name];
    let cols = t.shape[0];
    let srcfmt = QFmt::from_dtype(t.dtype).unwrap();
    println!("{} dtype {:?} -> {:?}, shape {:?}, bytes {}", name, t.dtype, srcfmt, t.shape, t.n_bytes);
    let (map, start, _) = r.tensor_map(name).unwrap();
    let rb = srcfmt.row_bytes(cols);
    let (mut e_q20, mut e_xxs, mut energy) = (0f64, 0f64, 0f64);
    let mut rows = 0;
    for row in 0..64 {
        let rw = &map[start + row * rb..start + (row + 1) * rb];
        let mut f = vec![0f32; cols];
        for c in (0..cols).step_by(32) {
            let mut y = [0f32; 32];
            decode32(srcfmt, rw, c, &mut y);
            f[c..c + 32].copy_from_slice(&y);
        }
        for (fmt, dst_len) in [("q2_0", cols / 64 * 18), ("iq2_xxs", cols / 256 * 66)] {
            let mut dst = vec![0u8; dst_len];
            if fmt == "q2_0" { quantize_row_q2_0(&f, &mut dst); }
            else { quantize_row_iq2_xxs(&f, &mut dst); }
            let qf = if fmt == "q2_0" { QFmt::Q2_0 } else { QFmt::IQ2_XXS };
            let mut g = vec![0f32; cols];
            let step = if fmt == "q2_0" { 32 } else { 32 };
            for c in (0..cols).step_by(step) {
                let mut y = [0f32; 32];
                decode32(qf, &dst, c, &mut y);
                g[c..c + 32].copy_from_slice(&y);
            }
            let err: f64 = f.iter().zip(&g).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            if fmt == "q2_0" { e_q20 += err; } else { e_xxs += err; }
        }
        energy += f.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        rows += 1;
    }
    println!("IQ2_S source ({rows} rows, {cols}-wide): relative RMS error");
    println!("  -> Q2_0    (2.250 bpw): {:.4}", (e_q20 / energy).sqrt());
    println!("  -> IQ2_XXS (2.0625 bpw): {:.4}", (e_xxs / energy).sqrt());
}
