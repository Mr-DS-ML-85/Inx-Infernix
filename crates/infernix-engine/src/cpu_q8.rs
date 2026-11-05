//! Q8_0 weights x per-32 int8 activations on the host: the CPU dense path for
//! every tensor the Q4_K / Q6_K kernels cannot take.
//!
//! Those kernels need the row width to be a multiple of 256 (one Q8_K
//! activation block). GGUF converters fall back to Q5_0 / Q8_0 for narrower
//! widths (Qwen2.5-0.5B's 896 hidden), and other files use Q5_K, Q4_0, F16...
//! Rather than widening those to f32 (4x the bytes, a scalar matmul), they are
//! requantized at load to Q8_0 (32-weight blocks: f16 scale + 32 i8; exact for
//! the 4/5/8-bit 32-blocks up to the new scale's rounding) and multiplied
//! against activations quantized per 32 (f32 scale + 32 i8).


/// Bytes of one Q8_0 weight block (f16 d + 32 i8), GGML layout.
pub const W_BLOCK: usize = 34;
/// Bytes of one activation block: f32 d, 32 i8, i32 sum of the 32 codes (the
/// min / offset term of the Q4_0 / Q4_1 / Q5_* kernels, computed once per
/// activation instead of once per weight row).
pub const A_BLOCK: usize = 40;
/// Most activation rows one multi-row kernel call takes.
const MR: usize = 8;

/// Quantize f32 values (`len % 32 == 0`) to Q8_0 weight blocks.
pub fn quantize_weights(x: &[f32]) -> Vec<u8> {
    let mut q = Vec::with_capacity(x.len() / 32 * W_BLOCK);
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        q.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        q.extend(b.iter().map(|v| (v * id).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    q
}

/// Quantize one activation row (`x.len() % 32 == 0`) into `out`.
pub fn quantize_act(x: &[f32], out: &mut [u8]) {
    for (b, o) in x.chunks_exact(32).zip(out.chunks_exact_mut(A_BLOCK)) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        o[..4].copy_from_slice(&d.to_le_bytes());
        let mut sum = 0i32;
        for (q, v) in o[4..36].iter_mut().zip(b) {
            let c = (v * id).round().clamp(-127.0, 127.0) as i8;
            *q = c as u8;
            sum += c as i32;
        }
        o[36..40].copy_from_slice(&sum.to_le_bytes());
    }
}

/// Decode weight row `r` of a `[rows, cols]` Q8_0 matrix.
pub fn decode_row(data: &[u8], cols: usize, r: usize) -> Vec<f32> {
    let rb = cols / 32 * W_BLOCK;
    let mut out = Vec::with_capacity(cols);
    for blk in data[r * rb..(r + 1) * rb].chunks_exact(W_BLOCK) {
        let d = crate::cpu_moe::f16_lut(u16::from_le_bytes([blk[0], blk[1]]));
        out.extend(blk[2..].iter().map(|&q| q as i8 as f32 * d));
    }
    out
}

fn dot_scalar(w: &[u8], a: &[u8], nb: usize) -> f32 {
    let mut s = 0f32;
    for i in 0..nb {
        let wb = &w[i * W_BLOCK..(i + 1) * W_BLOCK];
        let ab = &a[i * A_BLOCK..(i + 1) * A_BLOCK];
        let dw = crate::cpu_moe::f16_lut(u16::from_le_bytes([wb[0], wb[1]]));
        let da = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let mut acc = 0i32;
        for j in 0..32 { acc += (wb[2 + j] as i8 as i32) * (ab[4 + j] as i8 as i32); }
        s += dw * da * acc as f32;
    }
    s
}

/// `out[r] = <w, a_r>` for up to MR activation rows: each weight block is
/// loaded and its sign split once, then applied to every row. AVX2: the
/// llama.cpp sign trick (|w| as u8 x sign-applied a as i8 into maddubs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot_mr_avx2(w: &[u8], rows: &[&[u8]], nb: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = rows.len();
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); MR];
    for i in 0..nb {
        let wb = w.as_ptr().add(i * W_BLOCK);
        let dw = crate::cpu_moe::f16_lut(u16::from_le_bytes([*wb, *wb.add(1)]));
        let wq = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let aw = _mm256_sign_epi8(wq, wq);
        for r in 0..m {
            let ab = rows[r].as_ptr().add(i * A_BLOCK);
            let da = f32::from_le_bytes([*ab, *ab.add(1), *ab.add(2), *ab.add(3)]);
            let aq = _mm256_loadu_si256(ab.add(4) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(aq, wq)), ones);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dw * da), _mm256_cvtepi32_ps(p), acc[r]);
        }
    }
    for r in 0..m {
        let v = acc[r];
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        out[r] = _mm_cvtss_f32(s);
    }
}

fn dot_mr(w: &[u8], rows: &[&[u8]], nb: usize, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_neon::tier() >= 1 {
            // SAFETY: NEON is baseline on aarch64; sdot is only used when detected.
            unsafe { crate::cpu_neon::q8_0_dot_mr(nb, w, rows, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 {
            // SAFETY: AVX2/FMA/F16C presence checked by the ISA tier.
            unsafe { dot_mr_avx2(w, rows, nb, out) };
            return;
        }
    }
    for (o, a) in out.iter_mut().zip(rows) { *o = dot_scalar(w, a, nb); }
}

/// `y[t * rows + r] = <W[r,:], a_t>` for the `m` activation rows in `act`
/// (each `cols / 32 * A_BLOCK` bytes). Parallel over weight rows; every
/// weight row is read once for all `m` activations.
pub fn gemm(data: &[u8], act: &[u8], m: usize, cols: usize, rows: usize, y: &mut [f32]) {
    let nb = cols / 32;
    let (rb, ab) = (nb * W_BLOCK, nb * A_BLOCK);
    let xs: Vec<&[u8]> = (0..m).map(|t| &act[t * ab..(t + 1) * ab]).collect();
    let chunk = rows.div_ceil(crate::cpu_moe::worker_threads() * 4).max(16);
    let yp = y.as_mut_ptr() as usize;
    #[cfg(target_arch = "aarch64")]
    let mm2 = m >= 2 && crate::cpu_neon::has_i8mm();
    crate::cpu_moe::par_for(rows.div_ceil(chunk), |ci| {
        let mut tmp = [0f32; MR];
        let (r0, r1) = (ci * chunk, ((ci + 1) * chunk).min(rows));
        #[allow(unused_mut)]
        let mut r_start = r0;
        // i8mm: two weight rows per pass (`smmla`), the odd one below.
        #[cfg(target_arch = "aarch64")]
        if mm2 {
            const NM: usize = crate::cpu_neon::MR;
            let (mut a0, mut a1) = ([0f32; NM], [0f32; NM]);
            while r_start + 1 < r1 {
                let r = r_start;
                let (w0, w1) = (&data[r * rb..(r + 1) * rb], &data[(r + 1) * rb..(r + 2) * rb]);
                for g in (0..m).step_by(NM) {
                    let ge = (g + NM).min(m);
                    // SAFETY: i8mm detected; shapes asserted in the kernel.
                    unsafe { crate::cpu_neon::q8_0_mm2(nb, w0, w1, &xs[g..ge], &mut a0[..ge - g], &mut a1[..ge - g]); }
                    for t in g..ge {
                        // SAFETY: each (t, r) is written by exactly one task.
                        unsafe {
                            *(yp as *mut f32).add(t * rows + r) = a0[t - g];
                            *(yp as *mut f32).add(t * rows + r + 1) = a1[t - g];
                        }
                    }
                }
                r_start += 2;
            }
        }
        for r in r_start..r1 {
            let w = &data[r * rb..(r + 1) * rb];
            for g in (0..m).step_by(MR) {
                let ge = (g + MR).min(m);
                dot_mr(w, &xs[g..ge], nb, &mut tmp[..ge - g]);
                for t in g..ge {
                    // SAFETY: each (t, r) is written by exactly one task.
                    unsafe { *(yp as *mut f32).add(t * rows + r) = tmp[t - g]; }
                }
            }
        }
    });
}

/// Quantize the `m` rows of `a` into `act`: inline for a few rows (decode,
/// verify), where a parallel hand-off costs more than the work.
fn quantize_rows(a: &[f32], cols: usize, ab: usize, act: &mut [u8]) {
    if a.len() <= 4 * cols {
        for (o, x) in act.chunks_mut(ab).zip(a.chunks(cols)) { quantize_act(x, o); }
    } else {
        // On the shared pool (spin pool when on), not a second Rayon pool.
        let m = a.len() / cols;
        let op = act.as_mut_ptr() as usize;
        crate::cpu_moe::par_for(m, |t| {
            // SAFETY: row t of `act` is written by this task only.
            let o = unsafe { std::slice::from_raw_parts_mut((op as *mut u8).add(t * ab), ab) };
            quantize_act(&a[t * cols..(t + 1) * cols], o);
        });
    }
}

/// `a [m x cols] @ Wᵀ` for a native 32-block matrix (Q4_0 / Q4_1 / Q5_0 /
/// Q5_1, `cpu_kq`): same activations and row-parallel shape as Q8_0.
pub fn matmul_b32(q: infernix_tensor::ggml_quant::QFmt, data: &[u8], a: &[f32], m: usize, cols: usize, rows: usize) -> Vec<f32> {
    let nb = cols / 32;
    let (rb, ab) = (q.row_bytes(cols), nb * A_BLOCK);
    let mut act = vec![0u8; m * ab];
    quantize_rows(a, cols, ab, &mut act);
    let xs: Vec<&[u8]> = (0..m).map(|t| &act[t * ab..(t + 1) * ab]).collect();
    let mut y = vec![0f32; m * rows];
    let chunk = rows.div_ceil(crate::cpu_moe::worker_threads() * 4).max(16);
    let yp = y.as_mut_ptr() as usize;
    crate::cpu_moe::par_for(rows.div_ceil(chunk), |ci| {
        let mut tmp = [0f32; MR];
        for r in ci * chunk..((ci + 1) * chunk).min(rows) {
            let w = &data[r * rb..(r + 1) * rb];
            for g in (0..m).step_by(MR) {
                let ge = (g + MR).min(m);
                crate::cpu_kq::dot_32_mr(q, nb, w, &xs[g..ge], &mut tmp[..ge - g]);
                for t in g..ge {
                    // SAFETY: each (t, r) is written by exactly one task.
                    unsafe { *(yp as *mut f32).add(t * rows + r) = tmp[t - g]; }
                }
            }
        }
    });
    y
}

/// `a [m x cols] @ Wᵀ` for a Q8_0 matrix.
pub fn matmul(data: &[u8], a: &[f32], m: usize, cols: usize, rows: usize) -> Vec<f32> {
    let ab = cols / 32 * A_BLOCK;
    let mut act = vec![0u8; m * ab];
    quantize_rows(a, cols, ab, &mut act);
    let mut y = vec![0f32; m * rows];
    gemm(data, &act, m, cols, rows, &mut y);
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_f32() {
        let (rows, cols) = (37usize, 896usize);
        let mut st = 0x9e3779b9u32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; (st % 2001) as f32 / 1000.0 - 1.0 };
        let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
        let q = quantize_weights(&w);
        for m in [1usize, 5, 11] {
            let a: Vec<f32> = (0..m * cols).map(|_| rnd()).collect();
            let y = matmul(&q, &a, m, cols, rows);
            for t in 0..m {
                for r in 0..rows {
                    let e: f32 = (0..cols).map(|j| w[r * cols + j] * a[t * cols + j]).sum();
                    assert!((y[t * rows + r] - e).abs() < 0.02 * (cols as f32).sqrt(), "m={m} t={t} r={r}: {} vs {e}", y[t * rows + r]);
                }
            }
        }
        let row = decode_row(&q, cols, 3);
        assert!((row[5] - w[3 * cols + 5]).abs() < 0.01);
    }

    /// AArch64: both NEON tiers of the Q8_0 kernel against the scalar dot.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_q8_tiers_match_scalar() {
        let cols = 256usize;
        let nb = cols / 32;
        let mut st = 0x2468aceu32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; (st % 2001) as f32 / 1000.0 - 1.0 };
        let w = quantize_weights(&(0..cols).map(|_| rnd()).collect::<Vec<_>>());
        let acts: Vec<Vec<u8>> = (0..5).map(|_| {
            let mut a = vec![0u8; nb * A_BLOCK];
            quantize_act(&(0..cols).map(|_| rnd()).collect::<Vec<_>>(), &mut a);
            a
        }).collect();
        let refs: Vec<&[u8]> = acts.iter().map(|a| a.as_slice()).collect();
        let mut base = vec![0f32; 5];
        unsafe { crate::cpu_neon::q8_0_dot_mr_base(nb, &w, &refs, &mut base) };
        for (r, a) in acts.iter().enumerate() {
            let e = dot_scalar(&w, a, nb);
            assert!((base[r] - e).abs() <= 1e-3 * e.abs().max(1.0), "base r={r}: {} vs {e}", base[r]);
        }
        if crate::cpu_neon::has_dotprod() {
            let mut o = vec![0f32; 5];
            unsafe { crate::cpu_neon::q8_0_dot_mr_dot(nb, &w, &refs, &mut o) };
            for (r, a) in acts.iter().enumerate() {
                let e = dot_scalar(&w, a, nb);
                assert!((o[r] - e).abs() <= 1e-3 * e.abs().max(1.0), "sdot r={r}: {} vs {e}", o[r]);
            }
        }
    }

    /// AArch64 i8mm: `smmla` two-row Q8_0 kernel and the GEMM that pairs
    /// weight rows (odd row count), against the scalar dot, for 1..=8 rows.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn i8mm_q8_matches_scalar() {
        if !crate::cpu_neon::has_i8mm() { eprintln!("no i8mm on this core: skipped"); return; }
        let (cols, rows) = (256usize, 5usize);
        let nb = cols / 32;
        let mut st = 0x1357bdfu32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; (st % 2001) as f32 / 1000.0 - 1.0 };
        let w = quantize_weights(&(0..rows * cols).map(|_| rnd()).collect::<Vec<_>>());
        let rb = nb * W_BLOCK;
        for m in 1..=8usize {
            let acts: Vec<Vec<u8>> = (0..m).map(|_| {
                let mut a = vec![0u8; nb * A_BLOCK];
                quantize_act(&(0..cols).map(|_| rnd()).collect::<Vec<_>>(), &mut a);
                a
            }).collect();
            let refs: Vec<&[u8]> = acts.iter().map(|a| a.as_slice()).collect();
            let (mut o0, mut o1) = (vec![0f32; m], vec![0f32; m]);
            unsafe { crate::cpu_neon::q8_0_mm2(nb, &w[..rb], &w[rb..2 * rb], &refs, &mut o0, &mut o1) };
            let (mut d0, mut d1) = (vec![0f32; m], vec![0f32; m]);
            unsafe {
                crate::cpu_neon::q8_0_dot_mr_dot(nb, &w[..rb], &refs, &mut d0);
                crate::cpu_neon::q8_0_dot_mr_dot(nb, &w[rb..2 * rb], &refs, &mut d1);
            }
            for t in 0..m {
                for (r, o, e) in [(0usize, o0[t], d0[t]), (1, o1[t], d1[t])] {
                    assert!((o - e).abs() <= 1e-5 * e.abs().max(1.0), "m={m} t={t} w{r}: smmla {o} vs sdot {e}");
                }
            }
            let mut y = vec![0f32; m * rows];
            gemm(&w, &acts.concat(), m, cols, rows, &mut y);
            for t in 0..m { for r in 0..rows {
                let e = dot_scalar(&w[r * rb..(r + 1) * rb], &acts[t], nb);
                assert!((y[t * rows + r] - e).abs() <= 1e-3 * e.abs().max(1.0), "gemm m={m} t={t} r={r}");
            } }
        }
    }
}

#[cfg(test)]
mod bench {
    /// Throughput of the 32-block matmul on decode shapes (ignored):
    /// `cargo test --release -p infernix-engine --lib b32_decode_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn b32_decode_bench() {
        use infernix_tensor::ggml_quant::QFmt;
        for (rows, cols) in [(4864usize, 896usize), (896, 896), (896, 4864)] {
            let q = QFmt::IQ4_NL;
            let rb = q.row_bytes(cols);
            let mut st = 0x2468_ace1u32;
            let data: Vec<u8> = (0..rows * rb).map(|i| {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                if i % 18 < 2 { if i % 18 == 0 { 0x00 } else { 0x20 } } else { st as u8 }
            }).collect();
            for m in [1usize, 8] {
                let a: Vec<f32> = (0..m * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                for _ in 0..20 { std::hint::black_box(super::matmul_b32(q, &data, &a, m, cols, rows)); }
                let n = 400;
                let t = std::time::Instant::now();
                for _ in 0..n { std::hint::black_box(super::matmul_b32(q, &data, &a, m, cols, rows)); }
                let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
                eprintln!("IQ4_NL {rows}x{cols} m={m}: {us:.1} us/call, {:.1} GB/s", (rows * rb) as f64 / us / 1e3);
            }
        }
    }

    /// Codebook formats as stored vs widened to Q8_0 (what the CPU loader did
    /// before they had a kernel), one 4096x4096 layer.
    /// `cargo test --release -p infernix-engine --lib iq_vs_q8_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn iq_vs_q8_bench() {
        use infernix_tensor::ggml_quant::QFmt;
        // 16384 x 4096: the Q8_0 copy (71 MB) does not fit a desktop L3, so both
        // sides stream from RAM as in a real decode.
        let (rows, cols) = (16384usize, 4096usize);
        let mut st = 0x2468_ace1u32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st as u8 };
        let time = |f: &dyn Fn()| { for _ in 0..5 { f(); } let n = 40; let t = std::time::Instant::now(); for _ in 0..n { f(); } t.elapsed().as_secs_f64() * 1e6 / n as f64 };
        for q in [QFmt::IQ1_S, QFmt::IQ1_M, QFmt::IQ2_XXS, QFmt::IQ2_XS, QFmt::IQ2_S, QFmt::IQ3_XXS, QFmt::IQ3_S, QFmt::IQ4_XS] {
            let rb = q.row_bytes(cols);
            let mut data: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
            let bb = q.block_bytes();
            for blk in data.chunks_mut(bb) {
                if q == QFmt::IQ1_M { for i in 0..4 { blk[49 + 2 * i] &= 0x0F; } blk[55] |= 0x10; } else { blk[1] = 0x14; }
            }
            let wf = infernix_tensor::ggml_quant::decode(q, &data, rows * cols);
            let q8 = super::quantize_weights(&wf);
            for m in [1usize, 8] {
                let a: Vec<f32> = (0..m * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let ti = time(&|| { std::hint::black_box(super::matmul_b32(q, &data, &a, m, cols, rows)); });
                let t8 = time(&|| { std::hint::black_box(super::matmul(&q8, &a, m, cols, rows)); });
                eprintln!("{q:?} m={m}: native {ti:.0} us ({:.1} MB) | as Q8_0 {t8:.0} us ({:.1} MB) | {:.2}x",
                          data.len() as f64 / 1e6, q8.len() as f64 / 1e6, t8 / ti);
            }
        }
    }
}
