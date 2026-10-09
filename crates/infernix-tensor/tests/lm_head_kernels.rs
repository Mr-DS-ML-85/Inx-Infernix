//! LM-head kernels against a CPU reference: the f16 fallback (`gemv_f16_v3`)
//! and the Q5_0 head (`gemv_q5_0_lmhead`) must produce the same logits.

#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{is_cuda_available, CudaContextWrapper, GEMV_UNIFIED_KERNEL, LM_HEAD_PERSISTENT_KERNEL};
use infernix_tensor::ggml_quant::{decode, QFmt};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

/// Q5_0 encode (d = max / -16, nearest), the layout `decode` reads.
fn q5_0(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for b in w.chunks_exact(32) {
        let m = b.iter().cloned().fold(0f32, |a, x| if x.abs() > a.abs() { x } else { a });
        let d = m / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let q: Vec<u32> = b.iter().map(|x| ((x * id + 16.5) as i32).clamp(0, 31) as u32).collect();
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 { qh |= ((q[j] >> 4) & 1) << j; qh |= ((q[j + 16] >> 4) & 1) << (j + 16); }
        out.extend_from_slice(&qh.to_le_bytes());
        for j in 0..16 { out.push(((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4)) as u8); }
    }
    out
}

#[test]
fn f16_and_q5_0_lm_heads_agree_with_cpu() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("lmh_f16", LM_HEAD_PERSISTENT_KERNEL).unwrap();
    ctx.load_ptx("lmh_unified", GEMV_UNIFIED_KERNEL).unwrap();
    let (rows, cols) = (2000usize, 896usize);
    let mut seed = 5u64;
    let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed) * 0.05).collect();
    let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed) * 3.0).collect();
    let w16: Vec<half::f16> = w.iter().map(|&v| half::f16::from_f32(v)).collect();
    let wq = q5_0(&w);
    let wqf = decode(QFmt::Q5_0, &wq, rows * cols);
    let dot = |ww: &dyn Fn(usize) -> f32, r: usize| (0..cols).map(|k| ww(r * cols + k) as f64 * x[k] as f64).sum::<f64>();
    let dx = ctx.host_to_device(&x).unwrap();

    let f = ctx.get_module("lmh_f16").unwrap().load_function("gemv_f16_v3").unwrap();
    let dw = ctx.host_to_device_f16(&w16).unwrap();
    let mut dy = ctx.alloc_f32(rows).unwrap();
    let cfg = LaunchConfig { grid_dim: (((rows + 799) / 800) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (cols * 4) as u32 };
    unsafe { ctx.stream.launch_builder(&f).arg(&mut dy).arg(&dx).arg(&dw).arg(&(rows as i32)).arg(&(cols as i32)).launch(cfg).unwrap(); }
    let got = ctx.device_to_host(&dy).unwrap();
    let mut worst = 0f64;
    for r in 0..rows { let want = dot(&|i| w16[i].to_f32(), r); worst = worst.max((got[r] as f64 - want).abs() / want.abs().max(1e-3)); }
    eprintln!("gemv_f16_v3 worst rel err {worst:.3e}  y[0]={} want {}", got[0], dot(&|i| w16[i].to_f32(), 0));
    assert!(worst < 1e-3, "gemv_f16_v3");

    let f = ctx.get_module("lmh_unified").unwrap().load_function("gemv_q5_0_lmhead").unwrap();
    let dwq = ctx.host_to_device_u8(&wq).unwrap();
    let mut dy = ctx.alloc_f32(rows).unwrap();
    let nb = cols / 32;
    let cfg = LaunchConfig { grid_dim: (((rows + 799) / 800) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (cols * 4 + nb * 72) as u32 };
    unsafe { ctx.stream.launch_builder(&f).arg(&mut dy).arg(&dx).arg(&dwq).arg(&(rows as i32)).arg(&(cols as i32)).arg(&(nb as i32)).launch(cfg).unwrap(); }
    let got = ctx.device_to_host(&dy).unwrap();
    let mut worst = 0f64;
    let mut bad = Vec::new();
    let scale: f64 = (0..rows).map(|r| dot(&|i| wqf[i], r).abs()).sum::<f64>() / rows as f64;
    for r in 0..rows {
        let want = dot(&|i| wqf[i], r);
        let e = (got[r] as f64 - want).abs() / scale;
        worst = worst.max(e);
        if e > 0.05 && bad.len() < 8 { bad.push((r, got[r], want)); }
    }
    eprintln!("q5_0 head: mean |y| {scale:.3}, bad rows {bad:?}");
    eprintln!("gemv_q5_0_lmhead worst rel err {worst:.3e}  y[0]={} want {}", got[0], dot(&|i| wqf[i], 0));
    assert!(worst < 2e-2, "gemv_q5_0_lmhead");
}
