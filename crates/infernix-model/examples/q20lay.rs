fn main() {
    let p = std::env::args().nth(1).unwrap();
    let r = infernix_model::GgufReader::open(&p).unwrap();
    let (map, start, _end) = r.tensor_map("blk.20.ffn_down_exps.weight").unwrap();
    let h = |b: &[u8], o: usize| half::f16::from_bits(u16::from_le_bytes([b[o], b[o+1]])).to_f32();
    let mut stat = [0f64; 5]; // [auto_inter, auto_stride, var_scale_ratio...]
    let mut cnt = 0;
    for row in 0..2000usize {
        let off = start + row * 640 / 64 * 18;
        let b = &map[off..off + 10 * 18];
        let mut inter = [0f32; 640];
        let mut stride = [0f32; 640];
        for blk in 0..10 {
            let d = h(b, blk * 18);
            let qs = &b[blk * 18 + 2..blk * 18 + 18];
            for i in 0..16 {
                for s in 0..4 {
                    inter[blk * 64 + 4 * i + s] = d * (((qs[i] >> (2 * s)) & 3) as f32 - 1.0);
                }
                for s in 0..4 {
                    stride[blk * 64 + 16 * s + i] = d * (((qs[i] >> (2 * s)) & 3) as f32 - 1.0);
                }
            }
        }
        for (k, vv) in [&inter, &stride].iter().enumerate() {
            let v: &[f32; 640] = vv;
            let m: f32 = v.iter().sum::<f32>() / 640.0;
            let sd = (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / 640.0).sqrt();
            let ac = v.windows(2).map(|w| (w[0] - m) * (w[1] - m)).sum::<f32>() / 640.0 / (sd * sd);
            stat[k] += ac as f64;
        }
        cnt += 1;
    }
    println!("lag-1 autocorrelation over {cnt} rows:  interleaved-quads {:.4}   strided-by-16 {:.4}",
        stat[0] / cnt as f64, stat[1] / cnt as f64);
}
