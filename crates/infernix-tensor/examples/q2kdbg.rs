fn main() {
    let mut x = vec![0f32; 256];
    for i in 0..256 { x[i] = ((i as f32) * 0.013 - 1.6) + if i % 2 == 0 { 0.3 } else { -0.2 }; }
    let mut enc = vec![0u8; 84];
    infernix_tensor::ggml_quant::quantize_row_q2_k(&x, &mut enc);
    println!("d={:?} dmin={:?}", &enc[80..82], &enc[82..84]);
    println!("scales={:?}", &enc[..16]);
    println!("qs[0..8]={:?}", &enc[16..24]);
    let mut y = [0f32; 32];
    for k0 in (0..256).step_by(32) {
        infernix_tensor::ggml_quant::decode32(infernix_tensor::ggml_quant::QFmt::Q2_K, &enc, k0, &mut y);
        let err: Vec<String> = (0..4).map(|j| format!("{:.3}/{:.3}", x[k0+j], y[j])).collect();
        println!("k0={k0} {}", err.join(" "));
    }
}
