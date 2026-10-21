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
            .arg(&(nh as i32)).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&scale)
            .arg(&0i32).arg(&0u64).arg(&0f32).arg(&0i32).launch(cfg).unwrap();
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

/// Split-K decode (flash-decoding) must reproduce the single-slice result:
/// the same int4 cache read with 1 and with 4 position slices, then merged by
/// `attn_split_combine_q` (which also undoes the V rotation).
#[test]
fn int4_kv_split_k_matches_single_slice() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    let ctx = CudaContextWrapper::new(0).unwrap();
    ctx.load_ptx("kvq4s", KV_Q8_KERNEL).unwrap();
    let m = ctx.get_module("kvq4s").unwrap();
    let store = m.load_function("store_to_cache_q4").unwrap();
    let attn = m.load_function("flash_attn_decode_q4kv").unwrap();
    let combine = m.load_function("attn_split_combine_q").unwrap();
    let (nh, nkv, hd, len) = (8usize, 2usize, 64usize, 1500usize);
    let kvd = nkv * hd;
    let g = hd / 32;
    let mut seed = 11u64;
    let k: Vec<f32> = (0..len * kvd).map(|_| lcg(&mut seed)).collect();
    let v: Vec<f32> = (0..len * kvd).map(|_| lcg(&mut seed)).collect();
    let q: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut seed)).collect();
    let mut kq = ctx.alloc_u8(len * kvd / 2).unwrap();
    let mut vq = ctx.alloc_u8(len * kvd / 2).unwrap();
    let mut ks = ctx.host_to_device_f16(&vec![half::f16::ZERO; len * nkv * g]).unwrap();
    let mut vs = ctx.host_to_device_f16(&vec![half::f16::ZERO; len * nkv * g]).unwrap();
    let scfg = LaunchConfig { grid_dim: (nkv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    for p in 0..len {
        let pos = ctx.host_to_device_i32(&[p as i32]).unwrap();
        let dk = ctx.host_to_device(&k[p * kvd..(p + 1) * kvd]).unwrap();
        let dv = ctx.host_to_device(&v[p * kvd..(p + 1) * kvd]).unwrap();
        unsafe {
            ctx.stream.launch_builder(&store).arg(&mut kq).arg(&mut ks).arg(&dk).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(scfg).unwrap();
            ctx.stream.launch_builder(&store).arg(&mut vq).arg(&mut vs).arg(&dv).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(scfg).unwrap();
        }
    }
    let pos = ctx.host_to_device_i32(&[(len - 1) as i32]).unwrap();
    let dq = ctx.host_to_device(&q).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    let smem = ((hd + 2 * 8 + 8 * hd) * 4) as u32;
    let run = |ns: u32| -> Vec<f32> {
        use cudarc::driver::DevicePtr;
        let mut out = ctx.alloc_f32(nh * hd).unwrap();
        let part = ctx.alloc_f32(nh * ns as usize * (hd + 2)).unwrap();
        let pp = if ns > 1 { part.device_ptr(&ctx.stream).0 as u64 } else { 0u64 };
        let cfg = LaunchConfig { grid_dim: (nh as u32, ns, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        unsafe {
            ctx.stream.launch_builder(&attn).arg(&mut out).arg(&dq).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&pos)
                .arg(&(nh as i32)).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&scale)
                .arg(&0i32).arg(&pp).arg(&0f32).arg(&0i32).launch(cfg).unwrap();
            if ns > 1 {
                let c = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                ctx.stream.launch_builder(&combine).arg(&mut out).arg(&part).arg(&(ns as i32))
                    .arg(&(hd as i32)).arg(&1i32).launch(c).unwrap();
            }
        }
        ctx.device_to_host(&out).unwrap()
    };
    let one = run(1);
    for ns in [2u32, 4, 7] {
        let split = run(ns);
        let max_err = one.iter().zip(&split).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("split-K ns={ns}: max |diff| = {max_err:.2e}");
        assert!(max_err < 1e-4, "ns={ns}: max diff {max_err}");
    }
}

/// Timing of the int4 decode kernel vs context length and slice count
/// (OLMoE shape: 16 heads, head_dim 128). `cargo test ... -- --ignored`.
#[test]
#[ignore]
fn int4_kv_decode_bench() {
    if !is_cuda_available() { return; }
    use cudarc::driver::DevicePtr;
    let ctx = CudaContextWrapper::new(0).unwrap();
    ctx.load_ptx("kvq4b", KV_Q8_KERNEL).unwrap();
    let m = ctx.get_module("kvq4b").unwrap();
    let attn = m.load_function("flash_attn_decode_q4kv").unwrap();
    let k8 = m.load_function("flash_attn_decode_k8v4").unwrap();
    let combine = m.load_function("attn_split_combine_q").unwrap();
    let (nh, nkv, hd, maxlen) = (16usize, 16usize, 128usize, 8192usize);
    let kvd = nkv * hd;
    let kq = ctx.alloc_u8(maxlen * kvd).unwrap();
    let vq = ctx.alloc_u8(maxlen * kvd / 2).unwrap();
    let res = (maxlen / 32) * kvd * 2;
    let ks = ctx.host_to_device_f16(&vec![half::f16::from_f32(0.01); res + 32 * kvd]).unwrap();
    let vs = ctx.host_to_device_f16(&vec![half::f16::from_f32(0.01); maxlen * nkv * hd / 32]).unwrap();
    let dq = ctx.host_to_device(&vec![0.1f32; nh * hd]).unwrap();
    let mut out = ctx.alloc_f32(nh * hd).unwrap();
    let part = ctx.alloc_f32(nh * 64 * (hd + 2)).unwrap();
    let pp = part.device_ptr(&ctx.stream).0 as u64;
    let smem = ((hd + 2 * 8 + 8 * hd) * 4) as u32;
    let scale = 0.1f32;
    for (name, f, kivi) in [("int4-kivi", &attn, res as i32), ("k8v4", &k8, 0i32)] {
        for len in [300usize, 1500, 6000] {
            let pos = ctx.host_to_device_i32(&[(len - 1) as i32]).unwrap();
            for ns in [1u32, 2, 4, 6, 12] {
                let iters = 200;
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    let cfg = LaunchConfig { grid_dim: (nh as u32, ns, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                    let p = if ns > 1 { pp } else { 0u64 };
                    unsafe {
                        ctx.stream.launch_builder(f).arg(&mut out).arg(&dq).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&pos)
                            .arg(&(nh as i32)).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&scale).arg(&kivi).arg(&p).arg(&0f32).arg(&0i32).launch(cfg).unwrap();
                        if ns > 1 {
                            let c = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            ctx.stream.launch_builder(&combine).arg(&mut out).arg(&part).arg(&(ns as i32))
                                .arg(&(hd as i32)).arg(&1i32).launch(c).unwrap();
                        }
                    }
                }
                ctx.sync().unwrap();
                eprintln!("{name:10} len={len:5} ns={ns:2}: {:7.1} us", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
        }
    }
}

/// The warp-cooperative decode path (KIVI int4 keys, and k8v4) against exact
/// f32 attention, unsplit and split-K, with an open (ring) KIVI group at the end.
#[test]
fn kivi_and_k8v4_decode_match_f32() {
    if !is_cuda_available() { eprintln!("skip: no CUDA"); return; }
    use cudarc::driver::DevicePtr;
    let ctx = CudaContextWrapper::new(0).unwrap();
    ctx.load_ptx("kvq4k", KV_Q8_KERNEL).unwrap();
    let m = ctx.get_module("kvq4k").unwrap();
    let store_v = m.load_function("store_to_cache_q4").unwrap();
    let store_kivi = m.load_function("store_k_kivi").unwrap();
    let store_k8 = m.load_function("store_to_cache_q8").unwrap();
    let combine = m.load_function("attn_split_combine_q").unwrap();
    for hd in [64usize, 128, 256] {
        let (nh, nkv, len) = (8usize, 2usize, std::env::var("KVT_LEN").ok().and_then(|s| s.parse().ok()).unwrap_or(777usize));
        let kvd = nkv * hd;
        let mut seed = 5u64 + hd as u64;
        let k: Vec<f32> = (0..len * kvd).map(|i| lcg(&mut seed) + if i % hd == 3 { 4.0 } else { 0.0 }).collect();
        let v: Vec<f32> = (0..len * kvd).map(|_| lcg(&mut seed)).collect();
        let q: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut seed) * 0.5).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        // exact reference
        let mut want = vec![0f64; nh * hd];
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let sc: Vec<f64> = (0..len).map(|j| (0..hd).map(|d| q[h * hd + d] as f64 * k[j * kvd + kh * hd + d] as f64).sum::<f64>() * scale as f64).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            for d in 0..hd { want[h * hd + d] = (0..len).map(|j| w[j] / z * v[j * kvd + kh * hd + d] as f64).sum(); }
        }
        let res = ((len + 31) / 32) * kvd * 2;
        for k8 in [false, true] {
            let mut kq = ctx.alloc_u8(len * kvd).unwrap();
            let mut vq = ctx.alloc_u8(len * kvd / 2).unwrap();
            let mut ks = ctx.host_to_device_f16(&vec![half::f16::ZERO; if k8 { len * nkv } else { res + 32 * kvd }]).unwrap();
            let mut vs = ctx.host_to_device_f16(&vec![half::f16::ZERO; len * nkv * hd / 32]).unwrap();
            let cfg = LaunchConfig { grid_dim: (nkv as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            for p in 0..len {
                let pos = ctx.host_to_device_i32(&[p as i32]).unwrap();
                let dk = ctx.host_to_device(&k[p * kvd..(p + 1) * kvd]).unwrap();
                let dv = ctx.host_to_device(&v[p * kvd..(p + 1) * kvd]).unwrap();
                unsafe {
                    if k8 {
                        ctx.stream.launch_builder(&store_k8).arg(&mut kq).arg(&mut ks).arg(&dk).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(cfg).unwrap();
                    } else {
                        ctx.stream.launch_builder(&store_kivi).arg(&mut kq).arg(&mut ks).arg(&dk).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&(res as i32)).launch(cfg).unwrap();
                    }
                    ctx.stream.launch_builder(&store_v).arg(&mut vq).arg(&mut vs).arg(&dv).arg(&pos).arg(&(nkv as i32)).arg(&(hd as i32)).launch(cfg).unwrap();
                }
            }
            let attn = m.load_function(if k8 { "flash_attn_decode_k8v4" } else { "flash_attn_decode_q4kv" }).unwrap();
            let pos = ctx.host_to_device_i32(&[(len - 1) as i32]).unwrap();
            let dq = ctx.host_to_device(&q).unwrap();
            let smem = ((hd + 2 * 8 + 8 * hd) * 4) as u32;
            let kivi = if k8 { 0i32 } else { res as i32 };
            let mut prev: Option<Vec<f32>> = None;
            for ns in [1u32, 3, 6] {
                let mut out = ctx.alloc_f32(nh * hd).unwrap();
                let part = ctx.alloc_f32(nh * ns as usize * (hd + 2)).unwrap();
                let pp = if ns > 1 { part.device_ptr(&ctx.stream).0 as u64 } else { 0u64 };
                let c = LaunchConfig { grid_dim: (nh as u32, ns, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
                unsafe {
                    ctx.stream.launch_builder(&attn).arg(&mut out).arg(&dq).arg(&kq).arg(&ks).arg(&vq).arg(&vs).arg(&pos)
                        .arg(&(nh as i32)).arg(&(nkv as i32)).arg(&(hd as i32)).arg(&scale).arg(&kivi).arg(&pp).arg(&0f32).arg(&0i32).launch(c).unwrap();
                    if ns > 1 {
                        let cc = LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        ctx.stream.launch_builder(&combine).arg(&mut out).arg(&part).arg(&(ns as i32)).arg(&(hd as i32)).arg(&1i32).launch(cc).unwrap();
                    }
                }
                let got = ctx.device_to_host(&out).unwrap();
                let (mut err, mut nrm) = (0f64, 0f64);
                for i in 0..nh * hd { err += (got[i] as f64 - want[i]).powi(2); nrm += want[i] * want[i]; }
                let rel = (err / nrm).sqrt();
                eprintln!("hd={hd} {} ns={ns}: rel err {rel:.4}", if k8 { "k8v4" } else { "kivi" });
                assert!(rel < 0.12, "hd={hd} k8={k8} ns={ns}: rel {rel}");
                if let Some(p) = &prev {
                    let d = p.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    eprintln!("    split vs unsplit max diff {d:e}"); assert!(d < 1e-4, "split vs unsplit diff {d}");
                }
                prev = Some(got);
            }
        }
    }
}
