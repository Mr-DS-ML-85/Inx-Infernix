//! Q2_0's AVX-512 row kernel: exactness against a scalar decode, and bytes/s
//! against the IQ4_NL kernel on the same number of bytes.

use infernix_engine::cpu_kq::{iq512_ok, iq512_vbmi_ok, iq4nl_row_dot_avx512, q2_0_row_dot_avx512};
use infernix_engine::cpu_moe::q8k_row_bytes;

fn xq(n: usize) -> Vec<u8> {
    // A Q8_K-style activation row: f32 scale then int8 quants, zero-padded to
    // the 256-value super-block exactly as the quantizer produces it.
    let nb = n.div_ceil(256);
    let mut v = vec![0u8; nb * q8k_row_bytes(256)];
    for b in 0..nb {
        v[b * 292..b * 292 + 4].copy_from_slice(&0.031_25f32.to_le_bytes());
        for i in 0..256 {
            v[b * 292 + 4 + i] = (((i as i32 * 37 + b as i32 * 11) % 61) - 30) as i8 as u8;
        }
    }
    v
}

fn q20_blocks(n: usize, seed: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(n / 64 * 18);
    let mut s = seed;
    for _ in 0..n / 64 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        v.extend_from_slice(
            &half::f16::from_f32(0.004 + (s >> 28) as f32 * 0.001).to_bits().to_le_bytes());
        for _ in 0..16 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            v.push((s >> 24) as u8);
        }
    }
    v
}

fn reference(n: usize, w: &[u8], x: &[u8]) -> f32 {
    let mut total = 0f32;
    for sb in 0..n / 64 {
        let wb = &w[sb * 18..];
        let db = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let b = sb / 4;
        let d = f32::from_le_bytes([x[b * 292], x[b * 292 + 1], x[b * 292 + 2], x[b * 292 + 3]]);
        let mut acc = 0f32;
        for j in 0..64 {
            let q = ((wb[2 + j / 4] >> (2 * (j % 4))) & 3) as f32 - 1.0;
            let a = x[b * 292 + 4 + 64 * (sb % 4) + j] as i8 as f32;
            acc += q * a;
        }
        total += acc * db * d;
    }
    total
}

#[test]
fn q2_0_kernel_matches_scalar() {
    if !iq512_ok() || !iq512_vbmi_ok() { eprintln!("skipping: no AVX-512 VBMI"); return; }
    for n in [64usize, 128, 640, 2560, 2048] {
        let w = q20_blocks(n, 7);
        let x = xq(n);
        // SAFETY: AVX-512 VBMI checked; n % 64 == 0 for every case.
        let got = unsafe { q2_0_row_dot_avx512(n, &w, &x) };
        let want = reference(n, &w, &x);
        assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0),
                "n={n}: kernel {got} vs scalar {want}");
        println!("  n={n:5}  kernel {got:.5}  scalar {want:.5}");
    }
}

#[test]
#[ignore]
fn q2_0_kernel_bandwidth() {
    if !iq512_ok() || !iq512_vbmi_ok() { return; }
    let (n, iters) = (2560usize, 20000usize);
    let w = q20_blocks(n, 11);
    let x = xq(n);
    // Same byte count of IQ4_NL (18 B per 32 weights -> half the weights).
    let n4 = n / 2;
    let w4: Vec<u8> = w[..n4 / 32 * 18].to_vec();
    let mut sink = 0f32;
    for name in ["q2_0", "iq4_nl"] {
        let bytes = if name == "q2_0" { w.len() } else { w4.len() };
        let t = std::time::Instant::now();
        for _ in 0..iters {
            sink += unsafe {
                if name == "q2_0" { q2_0_row_dot_avx512(n, &w, &x) }
                else { iq4nl_row_dot_avx512(n4, &w4, &x) }
            };
        }
        let s = t.elapsed().as_secs_f64();
        println!("{name:8}: {:.2} GB/s, {:.1} G weights/s (sink {sink:.3})",
                 bytes as f64 * iters as f64 / s / 1e9,
                 (if name == "q2_0" { n } else { n4 }) as f64 * iters as f64 / s / 1e9);
    }
}
