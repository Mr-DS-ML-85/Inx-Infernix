//! Numerical validation of `flash_attn_decode_pos_f16kv_v2` (lane-parallel
//! positions) against BOTH the v1 kernel and an f64 CPU reference.
//!
//! Why this exists: swapping v1 -> v2 changed one greedy token at position
//! ~24 on the smoke prompt, and the usual mutual-divergence triangle was
//! inconclusive (an unrelated FFN perturbation flipped nothing over the same
//! horizon). Text comparison cannot separate "reordered summation noise"
//! from "wrong math" — this test can: both kernels are measured against the
//! same f64 online-softmax reference on the same f16-quantized K/V, so if v2
//! were wrong its error would be orders of magnitude above v1's, not within
//! a small factor of it.
//!
//! Shapes deliberately cross the kernels' internal boundaries: kv_len 1
//! (single position), 31/32/33 (warp boundary — v2's per-lane masking),
//! 255/256/257 (full-block boundary — v2's outer loop stride is
//! num_warps*32 = 256), 300 (tail + multiple iterations), plus GQA
//! (14q/2kv), MHA (8q/8kv), and head_dim 128 (multiple o_w slots per lane).

#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{is_cuda_available, CudaContextWrapper, GRAPH_ATTN_DECODE_F16_KERNEL};

/// Deterministic LCG so the test needs no `rand` dependency.
struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        // Numerical Recipes constants; take the top bits for the mantissa.
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (self.0 >> 40) as u32; // 24 bits
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0 // [-1, 1)
    }
}

/// f64 online-softmax attention over f16-quantized K/V — the ground truth.
/// K/V are passed as the SAME u16 f16 bits the kernels read, so quantization
/// error is excluded from the comparison and only summation order remains.
fn cpu_reference(
    q: &[f32], k16: &[u16], v16: &[u16],
    num_heads: usize, num_kv_heads: usize, head_dim: usize, kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let kv_stride = num_kv_heads * head_dim;
    let group = num_heads / num_kv_heads;
    let mut out = vec![0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        // scores in f64
        let mut s = vec![0f64; kv_len];
        for (j, sj) in s.iter_mut().enumerate() {
            let base = j * kv_stride + kvh * head_dim;
            let mut acc = 0f64;
            for d in 0..head_dim {
                let kf = half::f16::from_bits(k16[base + d]).to_f32() as f64;
                acc += qh[d] as f64 * kf;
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
                acc += pj * half::f16::from_bits(v16[base + d]).to_f32() as f64;
            }
            out[h * head_dim + d] = (acc / den) as f32;
        }
    }
    out
}

fn run_kernel(
    ctx: &CudaContextWrapper, fname: &str,
    q: &[f32], k16: &[u16], v16: &[u16],
    num_heads: usize, num_kv_heads: usize, head_dim: usize, kv_len: usize,
    scale: f32,
) -> Vec<f32> {
    let module = ctx.get_module("graph_attn_f16").expect("module loaded");
    let func = module.load_function(fname).unwrap_or_else(|e| panic!("{fname}: {e}"));

    let q_dev = ctx.stream.clone_htod(q).expect("q htod");
    let k_dev = ctx.stream.clone_htod(k16).expect("k htod");
    let v_dev = ctx.stream.clone_htod(v16).expect("v htod");
    let pos_dev = ctx.stream.clone_htod(&[(kv_len as i32) - 1]).expect("pos htod");
    let mut out_dev = ctx.alloc_f32(num_heads * head_dim).expect("out alloc");

    let num_warps = 256u32 / 32;
    let smem = (head_dim as u32 + 2 * num_warps + num_warps * head_dim as u32) * 4;
    let cfg = LaunchConfig {
        grid_dim: (num_heads as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: smem,
    };
    let no_split = 0u64; // v2 takes a split-K partials pointer; null = one slice
    let (nh_i, nkv_i, hd_i) = (num_heads as i32, num_kv_heads as i32, head_dim as i32);
    unsafe {
        let mut b = ctx.stream.launch_builder(&func);
        b.arg(&mut out_dev)
            .arg(&q_dev)
            .arg(&k_dev)
            .arg(&v_dev)
            .arg(&pos_dev)
            .arg(&nh_i)
            .arg(&nkv_i)
            .arg(&hd_i)
            .arg(&scale);
        if fname.ends_with("_v2") { b.arg(&no_split); }
        b.launch(cfg)
    }
    .unwrap_or_else(|e| panic!("{fname} launch: {e}"));

    let mut out = vec![0f32; num_heads * head_dim];
    ctx.memcpy_dtoh_f32(&out_dev, &mut out).expect("dtoh");
    ctx.stream.synchronize().expect("sync");
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn v2_matches_reference_as_well_as_v1() {
    if !is_cuda_available() {
        eprintln!("CUDA unavailable — skipping");
        return;
    }
    let ctx = CudaContextWrapper::new(0).expect("cuda ctx");
    ctx.load_ptx("graph_attn_f16", GRAPH_ATTN_DECODE_F16_KERNEL)
        .expect("NVRTC compile of graph_attn_f16 (contains v1 AND v2)");

    // (num_heads, num_kv_heads, head_dim): Qwen2.5-0.5B GQA, square MHA,
    // and a head_dim=128 GQA shape (2 o_w slots per lane in v2).
    let geoms = [(14usize, 2usize, 64usize), (8, 8, 64), (8, 2, 128)];
    // Warp boundary (31/32/33), full 256-position block boundary
    // (255/256/257), single position, and a multi-iteration tail.
    let kv_lens = [1usize, 31, 32, 33, 255, 256, 257, 300];

    let mut rng = Lcg(0x9e3779b97f4a7c15);
    for &(nh, nkv, hd) in &geoms {
        for &kv_len in &kv_lens {
            let scale = 1.0 / (hd as f32).sqrt();
            let q: Vec<f32> = (0..nh * hd).map(|_| rng.next_f32()).collect();
            let k16: Vec<u16> = (0..kv_len * nkv * hd)
                .map(|_| half::f16::from_f32(rng.next_f32()).to_bits())
                .collect();
            let v16: Vec<u16> = (0..kv_len * nkv * hd)
                .map(|_| half::f16::from_f32(rng.next_f32()).to_bits())
                .collect();

            let reference = cpu_reference(&q, &k16, &v16, nh, nkv, hd, kv_len, scale);
            let out_v1 = run_kernel(&ctx, "flash_attn_decode_pos_f16kv",
                                    &q, &k16, &v16, nh, nkv, hd, kv_len, scale);
            let out_v2 = run_kernel(&ctx, "flash_attn_decode_pos_f16kv_v2",
                                    &q, &k16, &v16, nh, nkv, hd, kv_len, scale);

            let e1 = max_abs_err(&out_v1, &reference);
            let e2 = max_abs_err(&out_v2, &reference);
            println!("geom=({nh},{nkv},{hd}) kv_len={kv_len}: v1_err={e1:.3e} v2_err={e2:.3e}");

            // Absolute bound: outputs are convex combinations of V in [-1,1],
            // f32 accumulation over <=300 terms. 1e-3 is ~100x headroom over
            // observed f32-vs-f64 rounding at these sizes; a real indexing or
            // masking bug produces O(0.1..1) errors.
            assert!(e1 < 1e-3, "v1 err {e1} out of bounds at ({nh},{nkv},{hd}) kv={kv_len}");
            assert!(e2 < 1e-3, "v2 err {e2} out of bounds at ({nh},{nkv},{hd}) kv={kv_len}");
            // Relative bound: v2 must be in the same rounding class as v1,
            // not merely under the absolute lid.
            assert!(e2 <= e1 * 8.0 + 1e-6,
                    "v2 err {e2} not in v1's class ({e1}) at ({nh},{nkv},{hd}) kv={kv_len}");
        }
    }
}
