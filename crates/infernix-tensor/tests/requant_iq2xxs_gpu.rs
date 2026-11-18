//! The device requantizer must produce exactly the bytes the validated CPU
//! encoder produces. If they diverge by one nibble the model silently changes
//! meaning, so this is an equality test, not a tolerance test.
#![cfg(feature = "cuda")]

use infernix_tensor::cuda::CudaContextWrapper;
use infernix_tensor::ggml_quant::{decode32, quantize_row_iq2_xxs, QFmt, KVALUES_IQ4NL};
use std::time::Instant;

#[test]
#[ignore = "needs a CUDA device; run with --ignored --nocapture"]
fn gpu_requant_matches_cpu_encoder() {
    let n_blocks = 1usize << 17; // 4.2 Mi weights: byte identity, fast CPU reference
    let n = n_blocks * 32;
    // Synthesize IQ4_NL payloads that look like trained weights: a per-block
    // f16 scale, and nibbles drawn from the real kvalues distribution.
    let mut src = vec![0u8; n_blocks * 18];
    let mut s = 0x2545_F491u32;
    for b in 0..n_blocks {
        let d = 0.004 + (b % 97) as f32 * 0.0003;
        src[b * 18..b * 18 + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for j in 0..16 {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            let lo = (s & 0xF) as u8;
            let hi = ((s >> 8) & 0xF) as u8;
            src[b * 18 + 2 + j] = lo | (hi << 4);
        }
    }

    // CPU reference: decode each block, then run the validated encoder.
    let mut cpu = vec![0u8; n_blocks / 8 * 66];
    let mut y = [0f32; 32];
    let mut block = vec![0f32; 256];
    // An IQ4_NL block is 32 weights, so one 256-weight Q2_K superblock eats 8
    // of them; `decode32` needs the *block* slice, not the rest of the buffer.
    for s in 0..n_blocks / 8 {
        for g in 0..8 {
            let b = 8 * s + g;
            decode32(QFmt::IQ4_NL, &src[b * 18..b * 18 + 18], 0, &mut y);
            block[g * 32..g * 32 + 32].copy_from_slice(&y);
        }
        quantize_row_iq2_xxs(&block, &mut cpu[s * 66..s * 66 + 66]);
    }

    // Device: same conversion, intermediate f32 never leaves VRAM.
    let ctx = CudaContextWrapper::new(0).expect("cuda");
    let d_src = ctx.host_to_device_u8(&src).expect("h2d");
    let mut d_dst = ctx.alloc_u8(n_blocks / 8 * 66).expect("alloc");
    ctx.iq4nl_to_iq2_xxs(&d_src, &mut d_dst, n).expect("requant");
    let gpu = ctx.device_to_host_u8(&d_dst).expect("d2h");

    let t = Instant::now();
    for _ in 0..3 {
        ctx.iq4nl_to_iq2_xxs(&d_src, &mut d_dst, n).expect("requant");
    }
    ctx.sync().expect("sync");
    let s_ = t.elapsed().as_secs_f64() / 3.0;
    println!("requant {:.1} Mi weights in {:.3} s = {:.2} G weights/s (IQ4_NL -> IQ2_XXS)",
             n as f64 / 1e6, s_, n as f64 / s_ / 1e9);

    let diff = gpu.iter().zip(cpu.iter()).position(|(a, b)| a != b);
    assert!(diff.is_none(), "device bytes differ from CPU encoder at {diff:?}");
    println!("device and CPU encoders agree on all {} bytes", gpu.len());

    // The whole point: 4.5 bpw -> 2.0625 bpw at a tolerable error.
    let mut e = 0f64;
    let mut p = 0f64;
    let mut d32 = [0f32; 32];
    let mut y32 = [0f32; 32];
    for s in 0..4096 / 8 {
        for g in 0..8 {
            let b = 8 * s + g;
            decode32(QFmt::IQ4_NL, &src[b * 18..b * 18 + 18], 0, &mut y32);
            decode32(QFmt::IQ2_XXS, &gpu[s * 66..s * 66 + 66], g * 32, &mut d32);
            for j in 0..32 { e += ((d32[j] - y32[j]) as f64).powi(2); p += (y32[j] as f64).powi(2); }
        }
    }
    println!("iq2_xxs vs iq4_nl: relative rms error {:.4}", (e / p).sqrt());
    // This source is *uniform random* IQ4_NL nibbles — a harder distribution than
    // trained weights (the Gaussian test in `iq2xxs_enc` sits at 0.335). What
    // matters here is that the device and host encoders are the same function.
    assert!((e / p).sqrt() < 0.35, "requant loss too large");
}
