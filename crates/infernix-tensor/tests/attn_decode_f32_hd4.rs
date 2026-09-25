//! Isolate `flash_attn_decode_f32` on the GPT-2 geometry (head_dim = 4,
//! 16 q-heads / 16 kv-heads) that the CPU-vs-GPU diff at pos 0 showed writing
//! all-zero attention output while K/V in the cache were non-zero.
//!
//! Geometry is deliberately tiny: head_dim 4 makes n_slots = ceil(4/32) = 1,
//! so only lanes 0..3 of each warp touch o_w[0] — the case the reference
//! shapes (hd 64 / 128) never exercise.

#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{is_cuda_available, CudaContextWrapper, FLASH_ATTN_KERNEL};

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (self.0 >> 40) as u32;
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn cpu_reference(
    q: &[f32], k: &[f32], v: &[f32],
    num_heads: usize, num_kv_heads: usize, head_dim: usize, kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let kv_stride = num_kv_heads * head_dim;
    let group = num_heads / num_kv_heads;
    let mut out = vec![0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut s = vec![0f64; kv_len];
        for (j, sj) in s.iter_mut().enumerate() {
            let base = j * kv_stride + kvh * head_dim;
            let mut acc = 0f64;
            for d in 0..head_dim {
                acc += qh[d] as f64 * k[base + d] as f64;
            }
            *sj = acc * scale as f64;
        }
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = s.iter().map(|&x| (x - m).exp()).collect();
        let den: f64 = p.iter().sum();
        for d in 0..head_dim {
            let mut acc = 0f64;
            for (j, pj) in p.iter().enumerate() {
                let base = j * kv_stride + kvh * head_dim;
                acc += pj * v[base + d] as f64;
            }
            out[h * head_dim + d] = (acc / den) as f32;
        }
    }
    out
}

fn run_kernel(
    ctx: &CudaContextWrapper,
    q: &[f32], k: &[f32], v: &[f32],
    num_heads: usize, num_kv_heads: usize, head_dim: usize, kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let module = ctx.get_module("flash_attn").expect("flash_attn module");
    let func = module.load_function("flash_attn_decode_f32").expect("kernel symbol");

    let q_dev = ctx.stream.clone_htod(q).expect("q htod");
    let k_dev = ctx.stream.clone_htod(k).expect("k htod");
    let v_dev = ctx.stream.clone_htod(v).expect("v htod");
    let mut out_dev = ctx.alloc_f32(num_heads * head_dim).expect("out alloc");

    let num_warps = 256u32 / 32;
    let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
    let cfg = LaunchConfig {
        grid_dim: (num_heads as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: smem,
    };
    unsafe {
        ctx.stream
            .launch_builder(&func)
            .arg(&mut out_dev)
            .arg(&q_dev)
            .arg(&k_dev)
            .arg(&v_dev)
            .arg(&(kv_len as i32))
            .arg(&(kv_len as i32))
            .arg(&(num_heads as i32))
            .arg(&(num_kv_heads as i32))
            .arg(&(head_dim as i32))
            .arg(&scale)
            .launch(cfg)
    }
    .unwrap_or_else(|e| panic!("flash_attn_decode_f32 launch: {e}"));

    let mut out = vec![0f32; num_heads * head_dim];
    ctx.memcpy_dtoh_f32(&out_dev, &mut out).expect("dtoh");
    ctx.stream.synchronize().expect("sync");
    out
}

#[test]
fn flash_attn_decode_f32_gpt2_head_dim_4() {
    if !is_cuda_available() {
        eprintln!("CUDA unavailable — skipping");
        return;
    }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("flash_attn", FLASH_ATTN_KERNEL).expect("NVRTC compile");

    // GPT-2 tiny (16 q / 16 kv heads, head_dim 4) and an MHA control shape.
    let geoms = [(16usize, 16usize, 4usize), (8, 8, 64)];
    let kv_lens = [1usize, 2, 3, 7, 33];

    let mut rng = Lcg(0x9e3779b97f4a7c15);
    for &(nh, nkv, hd) in &geoms {
        let scale = 1.0 / (hd as f32).sqrt();
        for &kv_len in &kv_lens {
            let q: Vec<f32> = (0..nh * hd).map(|_| rng.next_f32()).collect();
            let k: Vec<f32> = (0..kv_len * nkv * hd).map(|_| rng.next_f32()).collect();
            let v: Vec<f32> = (0..kv_len * nkv * hd).map(|_| rng.next_f32()).collect();

            let reference = cpu_reference(&q, &k, &v, nh, nkv, hd, kv_len, scale);
            let out = run_kernel(&ctx, &q, &k, &v, nh, nkv, hd, kv_len, scale);

            let e = out
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let all_zero = out.iter().all(|&x| x == 0.0);
            println!("geom=({nh},{nkv},{hd}) kv_len={kv_len}: err={e:.3e} all_zero={all_zero}");
            assert!(!all_zero, "all-zero output at ({nh},{nkv},{hd}) kv={kv_len}");
            assert!(e < 1e-3, "err {e} at ({nh},{nkv},{hd}) kv={kv_len}");
        }
    }
}
