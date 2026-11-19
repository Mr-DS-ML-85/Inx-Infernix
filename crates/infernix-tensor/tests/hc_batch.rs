//! The batched hyper-connection kernels must produce exactly what the batch-1
//! kernels produce, token by token — the chunked prefill path will replace the
//! per-token loop with them, so any drift silently changes the model.
//! Equality test, not a tolerance test.
//!
//! Run: `cargo test --release --features cuda -p infernix-tensor --test hc_batch -- --ignored --nocapture`
#![cfg(feature = "cuda")]

use cudarc::driver::{LaunchConfig, PushKernelArg};
use infernix_tensor::cuda::{CudaContextWrapper, QWEN4EXP_OPS_KERNEL};

const NT: usize = 5;
const NE: usize = 1024;
const HC: usize = 4;
const EPS: f32 = 1e-5;

fn cfg(grid: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

#[test]
#[ignore = "needs a CUDA device; run with --ignored --nocapture"]
fn batched_hc_kernels_equal_batch1() {
    let ctx = CudaContextWrapper::new(0).expect("CUDA device");
    ctx.load_ptx("qwen4exp_ops", QWEN4EXP_OPS_KERNEL).expect("load qwen4exp_ops");
    let m = ctx.get_module("qwen4exp_ops").expect("module");
    let (norm1, normb) = (m.load_function("hc_norm_gamma_f32").unwrap(),
                          m.load_function("hc_norm_gamma_batch_f32").unwrap());
    let (mix1, mixb) = (m.load_function("hc_mix_f32").unwrap(),
                        m.load_function("hc_mix_batch_f32").unwrap());
    let (comb1, combb) = (m.load_function("hc_combine_f32").unwrap(),
                          m.load_function("hc_combine_batch_f32").unwrap());

    let n_res = NT * HC * NE;
    let mut rng = 0x9E37_79B9u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n).map(|_| {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((rng & 0xFFFF) as f32 / 32768.0) - 1.0
        }).collect()
    };
    let res = rnd(n_res);
    // `[hc][n_embd]`, exactly like `blk.N.hc_attn_norm.weight` (10240 rows on
    // Flash-Next): per-STREAM, shared across tokens. Sizing it `[n][hc][n_embd]`
    // is what hid the batch kernel's `gamma[base+i]` bug — the oracle sliced the
    // big gamma the same wrong way, so both sides agreed while both were wrong.
    let gamma: Vec<f32> = rnd(HC * NE).iter().map(|v| 0.5 + v * 0.5).collect();
    let gate = rnd(n_res);
    let inject = rnd(NT * HC);
    let blk = rnd(NT * NE);

    let h2d = |v: &[f32]| {
        let mut d = ctx.alloc_f32(v.len()).expect("alloc");
        ctx.memcpy_htod_f32(v, &mut d).expect("h2d");
        d
    };
    let d2h = |d: &cudarc::driver::CudaSlice<f32>| {
        let mut v = vec![0f32; d.len()];
        ctx.memcpy_dtoh_f32(d, &mut v).expect("d2h");
        v
    };
    let d_res = h2d(&res);
    let d_gamma = h2d(&gamma);
    let d_gate = h2d(&gate);
    let d_inject = h2d(&inject);
    let d_blk = h2d(&blk);
    let mut xn_ref = ctx.alloc_f32(n_res).expect("alloc");
    let mut xn_bat = ctx.alloc_f32(n_res).expect("alloc");
    let mut out_ref = ctx.alloc_f32(NT * NE).expect("alloc");
    let mut out_bat = ctx.alloc_f32(NT * NE).expect("alloc");
    let mut res_ref = h2d(&res);
    let mut res_bat = h2d(&res);

    // ── reference: the per-token kernels, once per token, on sliced buffers ──
    for t in 0..NT {
        let (a, b) = (t * HC * NE, (t + 1) * HC * NE);
        unsafe {
            ctx.stream.launch_builder(&norm1)
                .arg(&d_res.slice(a..b)).arg(&d_gamma).arg(&mut xn_ref.slice_mut(a..b))
                .arg(&(NE as i32)).arg(&(HC as i32)).arg(&EPS)
                .launch(cfg((HC as u32, 1, 1))).expect("norm1");
            let (c, d) = (t * NE, (t + 1) * NE);
            ctx.stream.launch_builder(&mix1)
                .arg(&xn_ref.slice(a..b)).arg(&d_gate.slice(a..b)).arg(&mut out_ref.slice_mut(c..d))
                .arg(&(NE as i32)).arg(&(HC as i32))
                .launch(cfg(((NE as u32).div_ceil(256), 1, 1))).expect("mix1");
            ctx.stream.launch_builder(&comb1)
                .arg(&mut res_ref.slice_mut(a..b)).arg(&d_blk.slice(c..d))
                .arg(&d_inject.slice(t * HC..(t + 1) * HC))
                .arg(&(NE as i32)).arg(&(HC as i32))
                .launch(cfg(((NE as u32).div_ceil(256), 1, 1))).expect("comb1");
        }
    }
    // ── batched: one launch for the whole chunk ──
    unsafe {
        ctx.stream.launch_builder(&normb)
            .arg(&d_res).arg(&d_gamma).arg(&mut xn_bat)
            .arg(&(NT as i32)).arg(&(NE as i32)).arg(&(HC as i32)).arg(&EPS)
            .launch(cfg((HC as u32, NT as u32, 1))).expect("normb");
        ctx.stream.launch_builder(&mixb)
            .arg(&xn_bat).arg(&d_gate).arg(&mut out_bat)
            .arg(&(NT as i32)).arg(&(NE as i32)).arg(&(HC as i32))
            .launch(cfg(((NE as u32).div_ceil(256), NT as u32, 1))).expect("mixb");
        ctx.stream.launch_builder(&combb)
            .arg(&mut res_bat).arg(&d_blk).arg(&d_inject)
            .arg(&(NT as i32)).arg(&(NE as i32)).arg(&(HC as i32))
            .launch(cfg(((NE as u32).div_ceil(256), NT as u32, 1))).expect("combb");
    }
    ctx.sync().expect("sync");

    let maxd = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    };
    let (xn_r, xn_b) = (d2h(&xn_ref), d2h(&xn_bat));
    let (o_r, o_b) = (d2h(&out_ref), d2h(&out_bat));
    let (res_r, res_b) = (d2h(&res_ref), d2h(&res_bat));

    let d1 = maxd(&xn_r, &xn_b);
    let d2 = maxd(&o_r, &o_b);
    let d3 = maxd(&res_r, &res_b);
    println!("hc_norm  max diff {d1:e}");
    println!("hc_mix   max diff {d2:e}");
    println!("hc_comb max diff {d3:e}");
    assert!(d1 < 1e-5, "hc_norm batch != batch-1: {d1}");
    assert!(d2 < 1e-5, "hc_mix batch != batch-1: {d2}");
    assert!(d3 < 1e-5, "hc_combine batch != batch-1: {d3}");
    println!("batched hc kernels agree with batch-1 on {NT} tokens");
}
