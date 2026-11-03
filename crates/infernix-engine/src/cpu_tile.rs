//! Row-interleaved prompt GEMM for Q4_K / Q6_K (the llama.cpp "repack"
//! idea, `ggml_gemm_q4_K_8x8_q8_K`, algorithm only): a tile of R weight
//! rows is unpacked once per call into codes interleaved 4 bytes at a time,
//! so one vector holds the same 4 weights of all R rows. A token's 4
//! activation bytes are broadcast and one `vpdpbusd` (or maddubs+madd)
//! advances all R output rows; each lane accumulates a different row, so
//! there are no horizontal sums, and the per-group scale is applied once
//! per group and token instead of once per instruction. Four tokens share
//! each weight load.
//!
//! The tile is built on the fly from the GGUF bytes (weights stay mapped;
//! the repack is one pass over a weight row group, amortised over every
//! token of the prompt).

use crate::cpu_moe::{CpuQuantFormat, QK_K, Q8_K_BYTES};

/// Unpacked tile of `rows` weight rows.
pub struct Tile {
    pub rows: usize,
    nb: usize,
    /// Groups per 256-block (Q4_K 8 of 32, Q6_K 16 of 16).
    ng: usize,
    /// Codes `[block][kg 0..64][row][4]` (unsigned: Q4_K 0..15, Q6_K 0..63).
    codes: Vec<u8>,
    /// Per (block, group, row): integer scale and min-term multiplier.
    scale: Vec<i32>,
    mterm: Vec<i32>,
    /// Per (block, row): float scale of the integer sum and of the min term.
    dd: Vec<f32>,
    dm: Vec<f32>,
}

#[inline]
fn f16(b: &[u8], o: usize) -> f32 { half::f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }

/// The 8 scales and 8 mins of a Q4_K block (6 bits each).
fn q4k_scales(bx: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut s, mut m) = ([0u8; 8], [0u8; 8]);
    let q = &bx[4..16];
    for j in 0..8 {
        if j < 4 { s[j] = q[j] & 63; m[j] = q[j + 4] & 63; }
        else {
            s[j] = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
            m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    (s, m)
}

impl Tile {
    pub fn new() -> Self { Tile { rows: 0, nb: 0, ng: 0, codes: Vec::new(), scale: Vec::new(), mterm: Vec::new(), dd: Vec::new(), dm: Vec::new() } }

    /// Unpack rows `r0..r0 + rows` of `weights` (`row_bytes` each).
    pub fn build(&mut self, fmt: CpuQuantFormat, weights: &[u8], row_bytes: usize, cols: usize, r0: usize, rows: usize) {
        let nb = cols / QK_K;
        let ng = if fmt == CpuQuantFormat::Q4K { 8 } else { 16 };
        let bb = fmt.bytes_per_qk();
        self.rows = rows; self.nb = nb; self.ng = ng;
        self.codes.resize(nb * 256 * rows, 0);
        self.scale.resize(nb * ng * rows, 0);
        self.mterm.resize(nb * ng * rows, 0);
        self.dd.resize(nb * rows, 0.0);
        self.dm.resize(nb * rows, 0.0);
        let mut c = [0u8; 256];
        for r in 0..rows {
            let row = &weights[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
            for b in 0..nb {
                let bx = &row[b * bb..(b + 1) * bb];
                match fmt {
                    CpuQuantFormat::Q4K => {
                        let (sc, mn) = q4k_scales(bx);
                        for s in 0..8 {
                            let q = &bx[16 + 32 * (s / 2)..16 + 32 * (s / 2) + 32];
                            for i in 0..32 { c[32 * s + i] = if s % 2 == 0 { q[i] & 15 } else { q[i] >> 4 }; }
                            self.scale[(b * ng + s) * rows + r] = sc[s] as i32;
                            self.mterm[(b * ng + s) * rows + r] = mn[s] as i32;
                        }
                        self.dd[b * rows + r] = f16(bx, 0);
                        self.dm[b * rows + r] = f16(bx, 2);
                    }
                    _ => {
                        // Q6_K: ql[128] qh[64] scales[16] d; value = code - 32.
                        let (ql, qh) = (&bx[0..128], &bx[128..192]);
                        for n in 0..2 {
                            for l in 0..32 {
                                let (a, b2, h) = (ql[64 * n + l], ql[64 * n + l + 32], qh[32 * n + l]);
                                c[128 * n + l] = (a & 15) | ((h & 3) << 4);
                                c[128 * n + l + 32] = (b2 & 15) | (((h >> 2) & 3) << 4);
                                c[128 * n + l + 64] = (a >> 4) | (((h >> 4) & 3) << 4);
                                c[128 * n + l + 96] = (b2 >> 4) | (((h >> 6) & 3) << 4);
                            }
                        }
                        for g in 0..16 {
                            let sc = bx[192 + g] as i8 as i32;
                            self.scale[(b * ng + g) * rows + r] = sc;
                            self.mterm[(b * ng + g) * rows + r] = 32 * sc;
                        }
                        let d = f16(bx, 208);
                        self.dd[b * rows + r] = d;
                        self.dm[b * rows + r] = d;
                    }
                }
                // Interleave: kg (4 weights) of all rows side by side.
                let base = b * 256 * rows;
                for kg in 0..64 {
                    let o = base + (kg * rows + r) * 4;
                    self.codes[o..o + 4].copy_from_slice(&c[4 * kg..4 * kg + 4]);
                }
            }
        }
    }
}

/// Activation group sums for `ng` groups of a Q8_K block (bsums are per 16).
#[inline]
fn group_sum(by: &[u8], ng: usize, g: usize) -> i32 {
    let bs = |i: usize| i16::from_le_bytes([by[4 + QK_K + 2 * i], by[4 + QK_K + 2 * i + 1]]) as i32;
    if ng == 16 { bs(g) } else { bs(2 * g) + bs(2 * g + 1) }
}

/// Reference: `y[t * ystride + r]` for the tile, plain integer loops.
pub fn tile_gemm_scalar(t: &Tile, xs: &[&[u8]], y: &mut [f32], ystride: usize, r0: usize) {
    let (rows, ng, gs) = (t.rows, t.ng, 256 / t.ng);
    for (ti, x) in xs.iter().enumerate() {
        for r in 0..rows {
            let mut acc = 0f32;
            for b in 0..t.nb {
                let by = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
                let dy = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
                let (mut isum, mut msum) = (0i32, 0i32);
                for g in 0..ng {
                    let mut s = 0i32;
                    for k in g * gs..(g + 1) * gs {
                        let (kg, i) = (k / 4, k % 4);
                        let w = t.codes[b * 256 * rows + (kg * rows + r) * 4 + i] as i32;
                        s += w * (by[4 + k] as i8) as i32;
                    }
                    isum += s * t.scale[(b * ng + g) * rows + r];
                    msum += t.mterm[(b * ng + g) * rows + r] * group_sum(by, ng, g);
                }
                acc += dy * (t.dd[b * rows + r] * isum as f32 - t.dm[b * rows + r] * msum as f32);
            }
            y[ti * ystride + r0 + r] = acc;
        }
    }
}

macro_rules! tile_kernel {
    ($name:ident, $feat:literal, $W:literal, $vec:ty, $setz:ident, $load:ident, $set1:ident, $dp:expr, $mullo:ident, $add:ident,
     $cvt:ident, $loadps:ident, $mulps:ident, $subps:ident, $addps:ident, $set1ps:ident, $storeps:ident, $setzps:ident) => {
/// `y[t * ystride + r0 + r]` for up to 4 tokens per pass, `rows == W`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn $name(t: &Tile, xs: &[&[u8]], y: &mut [f32], ystride: usize, r0: usize) {
    use std::arch::x86_64::*;
    debug_assert_eq!(t.rows, $W);
    let (ng, kpg) = (t.ng, 64 / t.ng);
    let rows = t.rows;
    for tg in (0..xs.len()).step_by(4) {
        let nt = (xs.len() - tg).min(4);
        let mut out = [$setzps(); 4];
        for b in 0..t.nb {
            let cb = t.codes.as_ptr().add(b * 256 * rows);
            let mut isum = [$setz(); 4];
            let mut msum = [$setz(); 4];
            for g in 0..ng {
                let mut acc = [$setz(); 4];
                for kk in 0..kpg {
                    let kg = g * kpg + kk;
                    let w = $load(cb.add(kg * rows * 4) as *const _);
                    for j in 0..nt {
                        let a = (xs[tg + j].as_ptr().add(b * Q8_K_BYTES + 4 + 4 * kg) as *const i32).read_unaligned();
                        acc[j] = $dp(acc[j], w, $set1(a));
                    }
                }
                let sc = $load(t.scale.as_ptr().add((b * ng + g) * rows) as *const _);
                let mt = $load(t.mterm.as_ptr().add((b * ng + g) * rows) as *const _);
                for j in 0..nt {
                    let by = &xs[tg + j][b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
                    isum[j] = $add(isum[j], $mullo(acc[j], sc));
                    msum[j] = $add(msum[j], $mullo(mt, $set1(group_sum(by, ng, g))));
                }
            }
            let dd = $loadps(t.dd.as_ptr().add(b * rows));
            let dm = $loadps(t.dm.as_ptr().add(b * rows));
            for j in 0..nt {
                let by = &xs[tg + j][b * Q8_K_BYTES..];
                let dy = $set1ps(f32::from_le_bytes([by[0], by[1], by[2], by[3]]));
                let v = $subps($mulps(dd, $cvt(isum[j])), $mulps(dm, $cvt(msum[j])));
                out[j] = $addps(out[j], $mulps(dy, v));
            }
        }
        for j in 0..nt { $storeps(y.as_mut_ptr().add((tg + j) * ystride + r0), out[j]); }
    }
}
    };
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dp512(acc: std::arch::x86_64::__m512i, w: std::arch::x86_64::__m512i, a: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    std::arch::x86_64::_mm512_dpbusd_epi32(acc, w, a)
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dp256_avx2(acc: std::arch::x86_64::__m256i, w: std::arch::x86_64::__m256i, a: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // u8 x i8 pairs -> i16 (codes <= 63, |a| <= 127: no saturation), then pairs -> i32.
    _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), _mm256_set1_epi16(1)))
}

tile_kernel!(tile_gemm_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni", 16, __m512i,
    _mm512_setzero_si512, _mm512_loadu_si512, _mm512_set1_epi32, dp512, _mm512_mullo_epi32, _mm512_add_epi32,
    _mm512_cvtepi32_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_sub_ps, _mm512_add_ps, _mm512_set1_ps, _mm512_storeu_ps, _mm512_setzero_ps);
tile_kernel!(tile_gemm_avx2, "avx2,fma", 8, __m256i,
    _mm256_setzero_si256, _mm256_loadu_si256, _mm256_set1_epi32, dp256_avx2, _mm256_mullo_epi32, _mm256_add_epi32,
    _mm256_cvtepi32_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_sub_ps, _mm256_add_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_setzero_ps);

/// `acc + Σ_4 w[r][k] * a[lane][k]` for the 4 rows in `w` (indexed `sdot`).
#[cfg(target_arch = "aarch64")]
macro_rules! sdot_lane {
    ($acc:expr, $w:expr, $a:expr, $lane:literal) => {{
        let mut r = $acc;
        std::arch::asm!(concat!("sdot {0:v}.4s, {1:v}.16b, {2:v}.4b[", $lane, "]"),
                        inout(vreg) r, in(vreg) $w, in(vreg) $a, options(pure, nomem, nostack));
        r
    }};
}

/// AArch64 dotprod tile kernel, 16 rows (four 4-row vectors), 4 tokens per pass.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(unsafe_op_in_unsafe_fn)]
pub unsafe fn tile_gemm_neon(t: &Tile, xs: &[&[u8]], y: &mut [f32], ystride: usize, r0: usize) {
    use std::arch::aarch64::*;
    debug_assert_eq!(t.rows, 16);
    let (ng, kpg, rows) = (t.ng, 64 / t.ng, t.rows);
    let z = vdupq_n_s32(0);
    for tg in (0..xs.len()).step_by(4) {
        let nt = (xs.len() - tg).min(4);
        let mut out = [[vdupq_n_f32(0.0); 4]; 4];
        for b in 0..t.nb {
            let cb = t.codes.as_ptr().add(b * 256 * rows) as *const i8;
            let mut isum = [[z; 4]; 4];
            let mut msum = [[z; 4]; 4];
            for g in 0..ng {
                let mut acc = [[z; 4]; 4];
                // kpg is 8 (Q4_K) or 4 (Q6_K): whole 4-group activation loads.
                for k4 in (0..kpg).step_by(4) {
                    let kg0 = g * kpg + k4;
                    let wv = |kg: usize, v: usize| vld1q_s8(cb.add((kg * rows + 4 * v) * 4));
                    for j in 0..nt {
                        let a = vld1q_s8(xs[tg + j].as_ptr().add(b * Q8_K_BYTES + 4 + 4 * kg0) as *const i8);
                        for v in 0..4 {
                            let mut c = acc[j][v];
                            c = sdot_lane!(c, wv(kg0, v), a, "0");
                            c = sdot_lane!(c, wv(kg0 + 1, v), a, "1");
                            c = sdot_lane!(c, wv(kg0 + 2, v), a, "2");
                            c = sdot_lane!(c, wv(kg0 + 3, v), a, "3");
                            acc[j][v] = c;
                        }
                    }
                }
                let sp = t.scale.as_ptr().add((b * ng + g) * rows);
                let mp = t.mterm.as_ptr().add((b * ng + g) * rows);
                for j in 0..nt {
                    let gsum = vdupq_n_s32(group_sum(&xs[tg + j][b * Q8_K_BYTES..], ng, g));
                    for v in 0..4 {
                        isum[j][v] = vmlaq_s32(isum[j][v], acc[j][v], vld1q_s32(sp.add(4 * v)));
                        msum[j][v] = vmlaq_s32(msum[j][v], vld1q_s32(mp.add(4 * v)), gsum);
                    }
                }
            }
            for j in 0..nt {
                let by = &xs[tg + j][b * Q8_K_BYTES..];
                let dy = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
                for v in 0..4 {
                    let dd = vld1q_f32(t.dd.as_ptr().add(b * rows + 4 * v));
                    let dm = vld1q_f32(t.dm.as_ptr().add(b * rows + 4 * v));
                    let val = vsubq_f32(vmulq_f32(dd, vcvtq_f32_s32(isum[j][v])), vmulq_f32(dm, vcvtq_f32_s32(msum[j][v])));
                    out[j][v] = vaddq_f32(out[j][v], vmulq_n_f32(val, dy));
                }
            }
        }
        for j in 0..nt {
            for v in 0..4 { vst1q_f32(y.as_mut_ptr().add((tg + j) * ystride + r0 + 4 * v), out[j][v]); }
        }
    }
}

/// Rows per tile for the best kernel on this CPU (0 = no tiled kernel).
pub fn tile_rows() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::cpu_moe::{cpu_isa, CpuIsa};
        return match cpu_isa() { CpuIsa::Avx512Vnni => 16, CpuIsa::Avx512 | CpuIsa::Avx2 => 8, _ => 0 };
    }
    #[cfg(target_arch = "aarch64")]
    { return if crate::cpu_neon::has_dotprod() { 16 } else { 0 }; }
    #[allow(unreachable_code)]
    0
}

/// Run the tile on the best kernel (`t.rows == tile_rows()`).
pub fn tile_gemm(t: &Tile, xs: &[&[u8]], y: &mut [f32], ystride: usize, r0: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: tile_rows() picked the width from the detected ISA.
        unsafe {
            if t.rows == 16 { return tile_gemm_avx512vnni(t, xs, y, ystride, r0); }
            if t.rows == 8 { return tile_gemm_avx2(t, xs, y, ystride, r0); }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if t.rows == 16 && crate::cpu_neon::has_dotprod() {
        // SAFETY: dotprod detected.
        return unsafe { tile_gemm_neon(t, xs, y, ystride, r0) };
    }
    tile_gemm_scalar(t, xs, y, ystride, r0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_moe::{dot_product, quantize_row_q8_k};

    /// The tile kernels agree with the existing per-row dot product.
    #[test]
    fn tile_matches_dot_product() {
        let rows_t = tile_rows();
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let (cols, nrow) = (512usize, 32usize);
            let bb = fmt.bytes_per_qk();
            let rb = cols / QK_K * bb;
            let mut st = 0x9e3779b9u32;
            let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
            let mut w: Vec<u8> = (0..nrow * rb).map(|_| rnd() as u8).collect();
            for blk in w.chunks_mut(bb) {
                let d = half::f16::from_f32(0.0013).to_bits().to_le_bytes();
                if fmt == CpuQuantFormat::Q4K { blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&half::f16::from_f32(0.0007).to_bits().to_le_bytes()); }
                else { blk[208..210].copy_from_slice(&d); }
            }
            let m = 7usize;
            let xrow = cols / QK_K * Q8_K_BYTES;
            let xq: Vec<Vec<u8>> = (0..m).map(|_| {
                let x: Vec<f32> = (0..cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut q = vec![0u8; xrow]; quantize_row_q8_k(&x, &mut q); q
            }).collect();
            let xs: Vec<&[u8]> = xq.iter().map(|v| v.as_slice()).collect();
            for width in [rows_t.max(8), 8] {
                let mut t = Tile::new();
                let mut y = vec![0f32; m * nrow];
                let mut ys = vec![0f32; m * nrow];
                for r0 in (0..nrow).step_by(width) {
                    t.build(fmt, &w, rb, cols, r0, width);
                    if width == rows_t { tile_gemm(&t, &xs, &mut y, nrow, r0); }
                    else {
                        #[cfg(target_arch = "x86_64")]
                        if width == 8 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                            unsafe { tile_gemm_avx2(&t, &xs, &mut y, nrow, r0) };
                        } else { tile_gemm_scalar(&t, &xs, &mut y, nrow, r0); }
                        #[cfg(not(target_arch = "x86_64"))]
                        tile_gemm_scalar(&t, &xs, &mut y, nrow, r0);
                    }
                    tile_gemm_scalar(&t, &xs, &mut ys, nrow, r0);
                }
                for ti in 0..m { for r in 0..nrow {
                    let e = dot_product(fmt, cols, &w[r * rb..(r + 1) * rb], &xq[ti]);
                    for (name, v) in [("kernel", y[ti * nrow + r]), ("scalar", ys[ti * nrow + r])] {
                        assert!((v - e).abs() <= 1e-4 * e.abs().max(1.0), "{fmt:?} w{width} {name} t{ti} r{r}: {v} vs {e}");
                    }
                } }
            }
        }
    }
}
