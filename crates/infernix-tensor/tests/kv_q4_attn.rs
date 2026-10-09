//! INT4 KV round trip: `store_to_cache_q4` then `flash_attn_decode_q4kv`
//! against exact f32 attention, on keys with outlier channels.

#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{is_cuda_available, CudaContextWrapper, KV_Q8_KERNEL};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn int4_kv_attention_close_to_f32() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).unwrap();
    ctx.load_ptx("kvq4t", KV_Q8_KERNEL).unwrap();
    let m = ctx.get_module("kvq4t").unwrap();
    let store = m.load_function("store_to_cache_q4").unwrap();
    let attn = m.load_function("flash_attn_decode_q4kv").unwrap();
    let hd: usize = std::env::var("KVT_HD").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let (nh, nkv, len) = (4usize, 2usize, 40usize);
    let kvd = nkv * hd;
    let mut seed = 3u64;
    // Keys: one large outlier channel per head, like Qwen2.
    let k: Vec<f32> = (0..len * kvd).map(|i| { let d = i % hd; lcg(&mut seed) + if d == 5 { 20.0 } else { 0.0 } }).collect();
    let v: Vec<f32> = (0..len * kvd).map(|_| lcg(&mut seed)).collect();
    let q: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut seed) * 0.3).collect();
    let mut kq = ctx.alloc_u8(len * kvd / 2).unwrap();
    let mut vq = ctx.alloc_u8(len * kvd / 2).unwrap();
    let mut ks = ctx.host_to_device_f16(&vec![half::f16::ZERO; len * nkv * if hd % 32 == 0 { hd / 32 } else { 1 }]).unwrap();
    let mut vs = ctx.host_to_device_f16(&vec![half::f16::ZERO; len * nkv * if hd % 32 == 0 { hd / 32 } else { 1 }]).unwrap();
    for p in 0..len {
        let pos = ctx.host_to_device_i32(&[p as i32]).unwrap();
        let dk = ctx.host_to_device(&k[p * kvd..(p + 1) * kvd]).unwrap();
        let dv = ctx.host_to_device(&v[p * kvd..(p + 1) * kvd]).unwrap();
        let cfg = LaunchConfig { grid_dim: (nkv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            ctx.stream.launch_builder(&store).arg(&mut kq).arg(&mut ks).arg(&dk).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(cfg).unwrap();
            ctx.stream.launch_builder(&store).arg(&mut vq).arg(&mut vs).arg(&dv).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(cfg).unwrap();
        }
    }
    let pos = ctx.host_to_device_i32(&[(len - 1) as i32]).unwrap();
    let dq = ctx.host_to_device(&q).unwrap();
    let mut out = ctx.alloc_f32(nh * hd).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let smem = ((hd + 2 * 8 + 8 * hd) * 4) as u32;
    let cfg = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
    unsafe {
        ctx.stream.launch_builder(&attn).arg(&mut out).arg(&dq).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&pos)
            .arg(&(nh as i32)).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&scale).launch(cfg).unwrap();
    }
    let got = ctx.device_to_host(&out).unwrap();
    let mut err = 0f64; let mut nrm = 0f64;
    for h in 0..nh {
        let kh = h / (nh / nkv);
        let sc: Vec<f64> = (0..len).map(|j| (0..hd).map(|d| q[h * hd + d] as f64 * k[j * kvd + kh * hd + d] as f64).sum::<f64>() * scale as f64).collect();
        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
        let w: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        for d in 0..hd {
            let o: f64 = (0..len).map(|j| w[j] / z * v[j * kvd + kh * hd + d] as f64).sum();
            err += (got[h * hd + d] as f64 - o).powi(2); nrm += o * o;
        }
    }
    let rel = (err / nrm).sqrt();
    eprintln!("int4 KV attention relative error {rel:.4}");
    assert!(rel < 0.25, "relative error {rel}");
}
