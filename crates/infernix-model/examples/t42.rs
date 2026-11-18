fn main() {
    let p = std::env::args().nth(1).unwrap();
    let r = infernix_model::GgufReader::open(&p).unwrap();
    for n in r.tensor_names() {
        let t = &r.tensors[n];
        let d = format!("{:?}", t.dtype);
        if d == "Q2_0" || d == "Q1_0" {
            let ne: usize = t.shape.iter().product();
            let bpe = t.n_bytes as f64 * 8.0 / ne as f64;
            println!("{:?} {:?} ne={} bytes={} bpw={:.4}  -> 64/blk? {}  256/blk? {}",
                n, t.shape, ne, t.n_bytes, bpe,
                t.n_bytes as f64 / (ne as f64 / 64.0) , t.n_bytes as f64 / (ne as f64 / 256.0));
        }
    }
}
