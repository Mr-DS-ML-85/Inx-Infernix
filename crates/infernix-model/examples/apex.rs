//! APEX H1, measured: can layer `l2`'s expert be written as layer `l1`'s expert
//! plus a low-rank residual? Prints the relative residual and the singular
//! spectrum of that residual, which is what decides `rho` in the paper.
use infernix_tensor::ggml_quant::QFmt;

fn decode_expert(p: &str, name: &str, e: usize) -> (Vec<f32>, usize, usize) {
    let r = infernix_model::GgufReader::open(p).unwrap();
    let t = &r.tensors[name];
    let fmt = QFmt::from_dtype(t.dtype).expect("fmt");
    let (rows, cols) = (t.shape[0], t.shape[1]);
    let (map, start, end) = r.tensor_map(name).unwrap();
    let per = (end - start) / t.shape[2];
    let slab = &map[start + e * per..start + (e + 1) * per];
    let rb = fmt.row_bytes(cols);
    let mut out = vec![0f32; rows * cols];
    for row in 0..rows {
        let rw = &slab[row * rb..(row + 1) * rb];
        for c in (0..cols).step_by(32) {
            let mut y = [0f32; 32];
            infernix_tensor::ggml_quant::decode32(fmt, rw, c / 16 * 0 + c / 32 * 0 + c, &mut y);
            out[row * cols + c..row * cols + c + 32].copy_from_slice(&y);
        }
    }
    (out, rows, cols)
}

fn mul(a: &[f32], rows: usize, cols: usize, v: &[f32]) -> Vec<f32> {
    (0..rows).map(|i| (0..cols).map(|j| a[i * cols + j] * v[j]).sum()).collect()
}
fn mul_t(a: &[f32], rows: usize, cols: usize, u: &[f32]) -> Vec<f32> {
    let mut o = vec![0f32; cols];
    for i in 0..rows {
        let s = u[i];
        if s == 0.0 { continue; }
        for j in 0..cols { o[j] += a[i * cols + j] * s; }
    }
    o
}
fn norm(v: &[f32]) -> f32 { v.iter().map(|x| x * x).sum::<f32>().sqrt() }

fn main() {
    let a = std::env::args().nth(1).unwrap();
    let (la, lb) = (std::env::args().nth(2).unwrap(), std::env::args().nth(3).unwrap());
    let e: usize = std::env::args().nth(4).and_then(|v| v.parse().ok()).unwrap_or(0);
    let pat = std::env::args().nth(5).unwrap_or_else(|| "ffn_down_exps".into());
    let (w1, rows, cols) = decode_expert(&a, &format!("blk.{la}.{pat}.weight"), e);
    let (w2, _, _) = decode_expert(&a, &format!("blk.{lb}.{pat}.weight"), e);
    let (n1, n2) = (norm(&w1), norm(&w2));
    let dot: f32 = w1.iter().zip(&w2).map(|(x, y)| x * y).sum();
    let resid: Vec<f32> = w1.iter().zip(&w2).map(|(x, y)| x - y).collect();
    println!("layers {la} vs {lb}, expert {e}, {rows}x{cols}: cos {:.4}  ||W{lb}-W{la}||/||W{lb}|| {:.4}",
             dot / (n1 * n2), norm(&resid) / n2);
    // Power iteration with deflation on the residual: singular value energy.
    let tot: f32 = resid.iter().map(|x| x * x).sum();
    let mut defl = resid.clone();
    let mut cum = 0f32;
    let mut sig = Vec::new();
    for k in 0..16 {
        let mut v: Vec<f32> = (0..cols).map(|j| ((j * 2654435761usize + k * 97) % 1000) as f32 / 1000.0 - 0.5).collect();
        let nv = norm(&v); v.iter_mut().for_each(|x| *x /= nv);
        let mut s = 0f32;
        for _ in 0..40 {
            let u = mul(&defl, rows, cols, &v);
            let mut w = mul_t(&defl, rows, cols, &u);
            s = norm(&w);
            if s == 0.0 { break; }
            w.iter_mut().for_each(|x| *x /= s);
            v = w;
        }
        if s <= 1e-9 { break; }
        cum += s * s;
        sig.push(s);
        // deflate: A <- A - s u v^T
        let u = mul(&defl, rows, cols, &v);
        let un = norm(&u);
        if un == 0.0 { break; }
        let u: Vec<f32> = u.iter().map(|x| x / un).collect();
        let sv = s / un.max(1.0);
        for i in 0..rows {
            let ui = u[i] * sv;
            for j in 0..cols { defl[i * cols + j] -= ui * v[j]; }
        }
    }
    let s1 = sig.first().copied().unwrap_or(0.0);
    print!("  sigma/sigma_max:");
    for (k, s) in sig.iter().enumerate() { print!(" r{}={:.2}", k + 1, s / s1); }
    println!();
    let mut acc = 0f32;
    print!("  residual energy captured:");
    for (k, s) in sig.iter().enumerate() {
        acc += s * s;
        if [0, 1, 3, 7, 15].contains(&k) || k + 1 == sig.len() {
            print!(" r{}={:.1}%", k + 1, 100.0 * acc / tot);
        }
    }
    println!("\n  (total residual energy is {:.4} of ||W{lb}||^2)", tot / (n2 * n2));
}
