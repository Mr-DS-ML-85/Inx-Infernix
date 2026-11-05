//! Native CPU kernels for the GGUF formats without a dedicated SIMD kernel:
//! the K-quants Q2_K / Q3_K / Q5_K against Q8_K activations, and the 32-weight
//! formats Q4_0 / Q4_1 / Q5_0 / Q5_1 against per-32 activations (`cpu_q8`).
//! They keep the weights in their file format (used straight from the GGUF
//! mapping) instead of converting to Q8_0 at load, which cost up to 3x the
//! file's size in RAM for Q2_K.
//!
//! One scheme for all of them: a block is unpacked ONCE into unsigned codes
//! `u` (<= 31), an integer scale per 16 weights and a float bias per 16 (the
//! format's minimum, or Q3_K's -4 code offset), so that
//!
//! ```text
//! weight = d * s_sub * u - bias_sub
//! <W, y>  = d_y * ( d * sum_sub s_sub * sum(u*y) - sum_sub bias_sub * bsum_sub )
//! ```
//!
//! with the per-16 activation sums (`bsums`) the Q8_K layout already carries.
//! `sum(u*y)` is the only per-element work: `maddubs`+`madd` on x86 (u is
//! unsigned, y signed — exactly that instruction's shape), `sdot` / `smull` on
//! ARM. The unpacked block is applied to up to [`MR`] activation rows, so a
//! batched forward reads the weights once. Layouts follow the reference
//! decoders in `ggml_quant` (checked exact against gguf-py).

use infernix_tensor::ggml_quant::QFmt;

use crate::cpu_moe::{QK_K, Q8_K_BYTES};

/// Most activation rows one call takes.
pub const MR: usize = 8;

/// Whether `q` has a native K-quant kernel here.
pub fn supported_k(q: QFmt) -> bool { matches!(q, QFmt::Q2_K | QFmt::Q3_K | QFmt::Q5_K) }

/// Whether `q` has a native 32-weight-block kernel here. The codebook
/// formats (IQ1..IQ4, what Unsloth's dynamic quants mix per tensor) run as
/// stored through their integer codes (`dot_iq_mr`) instead of widening to
/// Q8_0, which would cost 3-4x their RAM and bandwidth.
pub fn supported_32(q: QFmt) -> bool {
    matches!(q, QFmt::Q4_0 | QFmt::Q4_1 | QFmt::Q5_0 | QFmt::Q5_1) || (q == QFmt::IQ4_NL && iq4nl_native())
        || (infernix_tensor::ggml_quant::has_i8_codes(q) && q != QFmt::IQ4_NL && !iq_widen())
}

/// `INX_IQ_WIDEN=1`: widen IQ1-IQ4 weights to Q8_0 at load instead. Uses
/// 2-4x the RAM; per token 1.1-2.8x faster on a Zen 4 desktop
/// (`iq_vs_q8_bench`, one 16384x4096 layer), where it fits.
fn iq_widen() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| infernix_core::env_on("INX_IQ_WIDEN"))
}

/// IQ4_NL's 16 non-linear values (ggml `kvalues_iq4nl`).
const KV_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// IQ4_NL runs natively where the AVX2 kernel exists. Elsewhere it would be
/// the scalar path, slower than requantizing to Q8_0 (whose kernels have
/// SIMD on every target) despite reading 18 instead of 34 bytes a block.
fn iq4nl_native() -> bool {
    #[cfg(target_arch = "x86_64")]
    { crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

#[inline]
fn h(b: &[u8], o: usize) -> f32 { crate::cpu_moe::f16_lut(u16::from_le_bytes([b[o], b[o + 1]])) }

/// Scale/min pair `j` of the 12-byte K-quant scale array (Q4_K / Q5_K).
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as i32,
         ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32)
    }
}

/// A K-quant block, unpacked.
struct KBlock {
    u: [u8; QK_K],
    s: [i32; 16],
    bias: [f32; 16],
    d: f32,
}

fn unpack_k(q: QFmt, b: &[u8], k: &mut KBlock) {
    match q {
        QFmt::Q5_K => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            k.d = d;
            let (qh, ql) = (&b[16..48], &b[48..176]);
            for sub in 0..8 {
                let (sc, mn) = scale_min_k4(sub, &b[4..16]);
                let qc = &ql[32 * (sub / 2)..32 * (sub / 2) + 32];
                let (shift, bit) = ((sub & 1) * 4, 1u8 << sub);
                for j in 0..32 {
                    k.u[32 * sub + j] = ((qc[j] >> shift) & 0xF) + if qh[j] & bit != 0 { 16 } else { 0 };
                }
                for half in 0..2 {
                    k.s[2 * sub + half] = sc;
                    k.bias[2 * sub + half] = dmin * mn as f32;
                }
            }
        }
        QFmt::Q2_K => {
            let (d, dmin) = (h(b, 80), h(b, 82));
            k.d = d;
            for sub in 0..8 {
                let (n, j) = (sub / 4, sub % 4);
                let qc = &b[16 + 32 * n..16 + 32 * n + 32];
                let shift = 2 * j;
                for half in 0..2 {
                    let sc = b[8 * n + 2 * j + half];
                    k.s[2 * sub + half] = (sc & 0xF) as i32;
                    k.bias[2 * sub + half] = dmin * (sc >> 4) as f32;
                    for l in 0..16 {
                        k.u[32 * sub + 16 * half + l] = (qc[16 * half + l] >> shift) & 3;
                    }
                }
            }
        }
        QFmt::Q3_K => {
            let d = h(b, 108);
            k.d = d;
            let (hm, q0, s) = (&b[0..32], &b[32..96], &b[96..108]);
            #[cfg(target_arch = "x86_64")]
            if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 {
                for sub in 0..8 {
                    let (n, j) = (sub / 4, sub % 4);
                    for half in 0..2 {
                        let is = 8 * n + 2 * j + half;
                        let lo = (s[is % 8] >> (4 * (is / 8))) & 0xF;
                        let hi = (s[8 + is % 4] >> (2 * (is / 4))) & 3;
                        let sc = (lo | (hi << 4)) as i32 - 32;
                        k.s[2 * sub + half] = sc;
                        k.bias[2 * sub + half] = d * sc as f32 * 4.0;
                    }
                }
                // SAFETY: AVX2 checked; the block is 110 bytes.
                unsafe { unpack_q3k_codes_avx2(hm, q0, &mut k.u) };
                return;
            }
            for sub in 0..8 {
                let (n, j) = (sub / 4, sub % 4);
                let qc = &q0[32 * n..32 * n + 32];
                let (shift, m) = (2 * j, 1u8 << (4 * n + j));
                for half in 0..2 {
                    let is = 8 * n + 2 * j + half;
                    let lo = (s[is % 8] >> (4 * (is / 8))) & 0xF;
                    let hi = (s[8 + is % 4] >> (2 * (is / 4))) & 3;
                    let sc = (lo | (hi << 4)) as i32 - 32;
                    k.s[2 * sub + half] = sc;
                    // value = u - 4 with u = 2-bit code + 4 when the high bit is set.
                    k.bias[2 * sub + half] = d * sc as f32 * 4.0;
                    for l in 0..16 {
                        let kk = 16 * half + l;
                        k.u[32 * sub + kk] = ((qc[kk] >> shift) & 3) + if hm[kk] & m != 0 { 4 } else { 0 };
                    }
                }
            }
        }
        _ => unreachable!("unpack_k: {q:?}"),
    }
}

/// Q3_K codes of one block (`u = 2-bit code + 4 * high bit`), 32 values per
/// step: the scalar loop took ~a quarter of a dense CPU decode step on a
/// Q3_K ffn_down (14 GB/s against 53 for the Q8_0 head).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn unpack_q3k_codes_avx2(hm: &[u8], q0: &[u8], u: &mut [u8; QK_K]) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m1 = _mm256_set1_epi8(1);
    let hv = _mm256_loadu_si256(hm.as_ptr() as *const __m256i);
    for n in 0..2 {
        let qv = _mm256_loadu_si256(q0.as_ptr().add(32 * n) as *const __m256i);
        for j in 0..4 {
            let sh = 2 * j as i32;
            let lo = _mm256_and_si256(_mm256_srl_epi16(qv, _mm_cvtsi32_si128(sh)), m3);
            let hb = _mm256_and_si256(_mm256_srl_epi16(hv, _mm_cvtsi32_si128((4 * n + j) as i32)), m1);
            let v = _mm256_add_epi8(lo, _mm256_slli_epi16::<2>(hb));
            _mm256_storeu_si256(u.as_mut_ptr().add(32 * (4 * n + j)) as *mut __m256i, v);
        }
    }
}

/// `sum_sub s[sub] * sum_{k in sub} u[k] * y[k]` over a 256-weight block.
#[inline]
fn scaled_isum(u: &[u8; QK_K], y: &[u8], s: &[i32; 16]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 {
            // SAFETY: AVX2 checked; y holds 256 bytes.
            return unsafe { scaled_isum_avx2(u, y, s) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_neon::tier() >= 1 {
            // SAFETY: NEON is baseline on aarch64.
            return unsafe { crate::cpu_neon::scaled_isum_k(u, y, s) };
        }
    }
    let mut t = 0i32;
    for sub in 0..16 {
        let mut a = 0i32;
        for i in 16 * sub..16 * sub + 16 { a += u[i] as i32 * (y[i] as i8) as i32; }
        t += s[sub] * a;
    }
    t
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn scaled_isum_avx2(u: &[u8; QK_K], y: &[u8], s: &[i32; 16]) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for c in 0..8 {
        let uv = _mm256_loadu_si256(u.as_ptr().add(32 * c) as *const __m256i);
        let yv = _mm256_loadu_si256(y.as_ptr().add(32 * c) as *const __m256i);
        // u <= 31 and |y| <= 128: pair sums fit i16 (2*31*128 < 2^15).
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, yv), ones);
        // Lanes 0..3 are sub-block 2c, lanes 4..7 sub-block 2c+1.
        let sv = _mm256_setr_epi32(s[2 * c], s[2 * c], s[2 * c], s[2 * c],
                                   s[2 * c + 1], s[2 * c + 1], s[2 * c + 1], s[2 * c + 1]);
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p, sv));
    }
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256::<1>(acc);
    let v = _mm_add_epi32(lo, hi);
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
    _mm_cvtsi128_si32(v)
}

/// `out[r] = <K-quant row, Q8_K row r>` for up to [`MR`] rows.
pub fn dot_k_mr(q: QFmt, n: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    let m = ys.len();
    debug_assert!(m <= MR && n % QK_K == 0);
    let bb = q.block_bytes();
    let mut acc = [0f32; MR];
    let mut k = KBlock { u: [0; QK_K], s: [0; 16], bias: [0.0; 16], d: 0.0 };
    for i in 0..n / QK_K {
        unpack_k(q, &w[i * bb..(i + 1) * bb], &mut k);
        for r in 0..m {
            let by = &ys[r][i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
            let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
            let isum = scaled_isum(&k.u, &by[4..4 + QK_K], &k.s);
            let mut bias = 0f32;
            for sub in 0..16 {
                let bs = i16::from_le_bytes([by[4 + QK_K + 2 * sub], by[4 + QK_K + 2 * sub + 1]]) as f32;
                bias += k.bias[sub] * bs;
            }
            acc[r] += d_y * (k.d * isum as f32 - bias);
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

// ── 32-weight block formats against per-32 activations (cpu_q8 layout) ──

/// Unpack one Q4_0 / Q4_1 / Q5_0 / Q5_1 block: codes and (scale, offset) with
/// weight = d * u + m.
#[inline]
fn unpack_32(q: QFmt, b: &[u8], u: &mut [u8; 32]) -> (f32, f32) {
    match q {
        QFmt::Q4_0 => { let d = h(b, 0); for j in 0..16 { u[j] = b[2 + j] & 0xF; u[j + 16] = b[2 + j] >> 4; } (d, -8.0 * d) }
        QFmt::Q4_1 => { for j in 0..16 { u[j] = b[4 + j] & 0xF; u[j + 16] = b[4 + j] >> 4; } (h(b, 0), h(b, 2)) }
        QFmt::Q5_0 | QFmt::Q5_1 => {
            let (d, m, qh, qs) = if q == QFmt::Q5_0 { let d = h(b, 0); (d, -16.0 * d, 2usize, 6usize) }
                                 else { (h(b, 0), h(b, 2), 4usize, 8usize) };
            let qh = u32::from_le_bytes([b[qh], b[qh + 1], b[qh + 2], b[qh + 3]]);
            for j in 0..16 {
                u[j] = (b[qs + j] & 0xF) | ((((qh >> j) & 1) as u8) << 4);
                u[j + 16] = (b[qs + j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4);
            }
            (d, m)
        }
        _ => unreachable!("unpack_32: {q:?}"),
    }
}

/// (`sum u*a`, `sum a`) over 32 weights.
#[inline]
fn isum32(u: &[u8; 32], a: &[u8]) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 {
            // SAFETY: AVX2 checked; a holds 32 bytes.
            return unsafe { isum32_avx2(u, a) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_neon::tier() >= 1 {
            // SAFETY: NEON is baseline on aarch64.
            return unsafe { crate::cpu_neon::isum32(u, a) };
        }
    }
    let (mut ua, mut sa) = (0i32, 0i32);
    for j in 0..32 { let x = (a[j] as i8) as i32; ua += u[j] as i32 * x; sa += x; }
    (ua, sa)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn isum32_avx2(u: &[u8; 32], a: &[u8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let uv = _mm256_loadu_si256(u.as_ptr() as *const __m256i);
    let av = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, av), ones16);
    let s = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), av), ones16);
    let hs = |v: __m256i| -> i32 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0b01_00_11_10>(x));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0b10_11_00_01>(x));
        _mm_cvtsi128_si32(x)
    };
    (hs(p), hs(s))
}

/// `out[r] = <row, act row r>` for a 32-block format over `nb` blocks.
pub fn dot_32_mr(q: QFmt, nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    if q != QFmt::IQ4_NL && infernix_tensor::ggml_quant::has_i8_codes(q) {
        return dot_iq_mr(q, nb, w, ys, out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 && has_f16c() {
            // SAFETY: AVX2 and F16C checked; slices sized by the caller.
            unsafe { dot_32_mr_avx2(q, nb, w, ys, out) };
            return;
        }
    }
    use crate::cpu_q8::A_BLOCK;
    let m = ys.len();
    let bb = q.block_bytes();
    let mut acc = [0f32; MR];
    if q == QFmt::IQ4_NL {
        // Signed table values, no offset: d * sum(kv[code] * a).
        for i in 0..nb {
            let b = &w[i * bb..(i + 1) * bb];
            let d = h(b, 0);
            for r in 0..m {
                let ab = &ys[r][i * A_BLOCK..(i + 1) * A_BLOCK];
                let da = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
                let mut s = 0i32;
                for j in 0..16 {
                    s += KV_IQ4NL[(b[2 + j] & 0xF) as usize] as i32 * (ab[4 + j] as i8 as i32)
                       + KV_IQ4NL[(b[2 + j] >> 4) as usize] as i32 * (ab[20 + j] as i8 as i32);
                }
                acc[r] += da * d * s as f32;
            }
        }
        out[..m].copy_from_slice(&acc[..m]);
        return;
    }
    let mut u = [0u8; 32];
    for i in 0..nb {
        let (d, mo) = unpack_32(q, &w[i * bb..(i + 1) * bb], &mut u);
        for r in 0..m {
            let ab = &ys[r][i * A_BLOCK..(i + 1) * A_BLOCK];
            let da = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
            let sa = i32::from_le_bytes([ab[36], ab[37], ab[38], ab[39]]);
            let (ua, _) = isum32(&u, &ab[4..36]);
            acc[r] += da * (d * ua as f32 + mo * sa as f32);
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// Codebook formats: each 32 weights decoded once to int8 codes and two
/// scales (`decode32_i8`), then dotted with every activation row.
pub fn dot_iq_mr(q: QFmt, nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu_moe::cpu_isa() >= crate::cpu_moe::CpuIsa::Avx2 {
            // SAFETY: AVX2 checked; slices sized by the caller.
            unsafe { dot_iq_mr_avx2(q, nb, w, ys, out) };
            return;
        }
    }
    use crate::cpu_q8::A_BLOCK;
    let m = ys.len();
    let mut acc = [0f32; MR];
    let mut c = [0i8; 32];
    for i in 0..nb {
        let sc = infernix_tensor::ggml_quant::decode32_i8(q, w, 32 * i, &mut c);
        for r in 0..m {
            let ab = &ys[r][i * A_BLOCK..(i + 1) * A_BLOCK];
            let da = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
            let (mut s0, mut s1) = (0i32, 0i32);
            for j in 0..16 {
                s0 += c[j] as i32 * ab[4 + j] as i8 as i32;
                s1 += c[16 + j] as i32 * ab[20 + j] as i8 as i32;
            }
            acc[r] += da * (sc[0] * s0 as f32 + sc[1] * s1 as f32);
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// Byte `j` of entry `m` is -1 where bit `j` of `m` is set, else +1: an
/// 8-bit sign mask as `_mm256_sign_epi8` operands.
#[cfg(target_arch = "x86_64")]
fn sign_bytes() -> &'static [u64; 256] {
    static T: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|m| (0..8).fold(0u64, |a, j| a | ((if (m >> j) & 1 != 0 { 0xFFu64 } else { 1 }) << (8 * j)))))
}

/// The 32 codes `decode32_i8` produces, built in one register: four grid
/// rows gathered as u64 lanes and their signs applied with `sign_epi8`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn iq_codes_avx2(q: QFmt, row: &[u8], k0: usize) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    use infernix_tensor::ggml_grids::*;
    let sb = sign_bytes();
    let bw = q.block_weights();
    let b = &row[(k0 / bw) * q.block_bytes()..];
    let sub = (k0 % bw) / 32;
    let rd16 = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize;
    let rd32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
    let g4 = |a: u64, c: u64, d: u64, e: u64| _mm256_setr_epi64x(a as i64, c as i64, d as i64, e as i64);
    let signed = |g: __m256i, s: [usize; 4]| _mm256_sign_epi8(g, g4(sb[s[0]], sb[s[1]], sb[s[2]], sb[s[3]]));
    let pair = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    match q {
        QFmt::IQ2_XXS => {
            let o = 2 + 8 * sub;
            let a = rd32(o + 4);
            let ks = |l: usize| KSIGNS_IQ2XS[(a >> (7 * l)) & 127] as usize;
            signed(g4(IQ2XXS_GRID[b[o] as usize], IQ2XXS_GRID[b[o + 1] as usize], IQ2XXS_GRID[b[o + 2] as usize], IQ2XXS_GRID[b[o + 3] as usize]),
                   [ks(0), ks(1), ks(2), ks(3)])
        }
        QFmt::IQ2_XS => {
            let w = |l: usize| rd16(2 + 2 * (4 * sub + l));
            let (w0, w1, w2, w3) = (w(0), w(1), w(2), w(3));
            signed(g4(IQ2XS_GRID[w0 & 511], IQ2XS_GRID[w1 & 511], IQ2XS_GRID[w2 & 511], IQ2XS_GRID[w3 & 511]),
                   [KSIGNS_IQ2XS[w0 >> 9] as usize, KSIGNS_IQ2XS[w1 >> 9] as usize, KSIGNS_IQ2XS[w2 >> 9] as usize, KSIGNS_IQ2XS[w3 >> 9] as usize])
        }
        QFmt::IQ2_S => {
            let (qs, sg, qh) = (&b[2 + 4 * sub..], &b[34 + 4 * sub..], b[66 + sub] as usize);
            let gi = |l: usize| IQ2S_GRID[qs[l] as usize | ((qh << (8 - 2 * l)) & 0x300)];
            signed(g4(gi(0), gi(1), gi(2), gi(3)), [sg[0] as usize, sg[1] as usize, sg[2] as usize, sg[3] as usize])
        }
        QFmt::IQ3_XXS => {
            let qs = &b[2 + 8 * sub..];
            let a = rd32(66 + 4 * sub);
            let gi = |l: usize| pair(IQ3XXS_GRID[qs[2 * l] as usize], IQ3XXS_GRID[qs[2 * l + 1] as usize]);
            let ks = |l: usize| KSIGNS_IQ2XS[(a >> (7 * l)) & 127] as usize;
            signed(g4(gi(0), gi(1), gi(2), gi(3)), [ks(0), ks(1), ks(2), ks(3)])
        }
        QFmt::IQ3_S => {
            let qs = &b[2 + 8 * sub..];
            let qh = b[66 + sub] as usize;
            let sg = &b[74 + 4 * sub..];
            let gi = |l: usize| pair(IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)],
                                     IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)]);
            signed(g4(gi(0), gi(1), gi(2), gi(3)), [sg[0] as usize, sg[1] as usize, sg[2] as usize, sg[3] as usize])
        }
        QFmt::IQ1_S | QFmt::IQ1_M => {
            // 8 * grid + delta sign, per 8 codes.
            let (g, ds): ([u64; 4], [bool; 4]) = if q == QFmt::IQ1_S {
                let qh = rd16(34 + 2 * sub);
                (std::array::from_fn(|l| IQ1S_GRID[b[2 + 4 * sub + l] as usize | (((qh >> (3 * l)) & 7) << 8)]), [qh & 0x8000 != 0; 4])
            } else {
                let qs = &b[4 * sub..];
                let (h0, h1) = (b[32 + 2 * sub] as usize, b[33 + 2 * sub] as usize);
                ([IQ1S_GRID[qs[0] as usize | ((h0 << 8) & 0x700)], IQ1S_GRID[qs[1] as usize | ((h0 << 4) & 0x700)],
                  IQ1S_GRID[qs[2] as usize | ((h1 << 8) & 0x700)], IQ1S_GRID[qs[3] as usize | ((h1 << 4) & 0x700)]],
                 [h0 & 0x08 != 0, h0 & 0x80 != 0, h1 & 0x08 != 0, h1 & 0x80 != 0])
            };
            let v = g4(g[0], g[1], g[2], g[3]);
            let v2 = _mm256_add_epi8(v, v);
            let v4 = _mm256_add_epi8(v2, v2);
            let v8 = _mm256_add_epi8(v4, v4);
            let d = |n: bool| if n { -1i64 } else { 0x0101_0101_0101_0101 };
            _mm256_add_epi8(v8, _mm256_setr_epi64x(d(ds[0]), d(ds[1]), d(ds[2]), d(ds[3])))
        }
        QFmt::IQ4_XS | QFmt::IQ4_NL => {
            let qs = if q == QFmt::IQ4_NL { &b[2..18] } else { &b[8 + 16 * sub..] };
            let x = _mm_loadu_si128(qs.as_ptr() as *const __m128i);
            let m = _mm_set1_epi8(0x0F);
            let kv = _mm_loadu_si128(infernix_tensor::ggml_quant::KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let lo = _mm_shuffle_epi8(kv, _mm_and_si128(x, m));
            let hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(x, 4), m));
            _mm256_set_m128i(hi, lo)
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot_iq_mr_avx2(q: QFmt, nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    // One instantiation per format: the decode's `match` folds away and the
    // grid / scale code inlines into the loop.
    macro_rules! go { ($($f:ident),*) => { match q {
        $(QFmt::$f => dot_iq_mr_avx2_f::<{ QFmt::$f as u8 }>(nb, w, ys, out),)*
        _ => unreachable!(),
    } } }
    go!(IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq_mr_avx2_f<const F: u8>(nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    use crate::cpu_q8::A_BLOCK;
    let q = qfmt_of(F);
    let m = ys.len();
    let mut acc = [_mm256_setzero_ps(); MR];
    let ones = _mm256_set1_epi16(1);
    for i in 0..nb {
        let cv = iq_codes_avx2(q, w, 32 * i);
        let sc = infernix_tensor::ggml_quant::iq_scales(q, w, 32 * i);
        let ca = _mm256_sign_epi8(cv, cv); // |codes|
        // Lanes 0-3 sum weights 0-15, lanes 4-7 weights 16-31.
        let scv = _mm256_setr_ps(sc[0], sc[0], sc[0], sc[0], sc[1], sc[1], sc[1], sc[1]);
        for r in 0..m {
            let ab = ys[r].as_ptr().add(i * A_BLOCK);
            let da = (ab as *const f32).read_unaligned();
            let a = _mm256_loadu_si256(ab.add(4) as *const __m256i);
            // sign(a, codes) * |codes| = a * codes, without unsigned overflow.
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ca, _mm256_sign_epi8(a, cv)), ones);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(scv, _mm256_set1_ps(da)), acc[r]);
        }
    }
    for r in 0..m {
        let v = acc[r];
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        out[r] = _mm_cvtss_f32(s);
    }
}

/// `QFmt` from its discriminant (const-generic instantiation above).
#[inline(always)]
fn qfmt_of(f: u8) -> QFmt {
    infernix_tensor::ggml_quant::ALL.into_iter().find(|&q| q as u8 == f).unwrap()
}

/// `<codes of weights k0..k0+32, a>` per 16 (two i32), AVX2 decode; for the
/// expert path's Q8_K activations.
#[cfg(target_arch = "x86_64")]
pub fn iq_dot32_avx2(q: QFmt, row: &[u8], k0: usize, a: &[u8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    // SAFETY: callers check AVX2; `a` has 32 bytes.
    unsafe {
        let cv = iq_codes_avx2(q, row, k0);
        let av = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(cv, cv), _mm256_sign_epi8(av, cv)), _mm256_set1_epi16(1));
        let h = |v: __m128i| { let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10)); _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01))) };
        (h(_mm256_castsi256_si128(p)), h(_mm256_extracti128_si256(p, 1)))
    }
}

/// AVX2: codes unpacked in registers (nibble masks; the Q5 high bits expanded
/// from the 32-bit mask), `maddubs` against each row, accumulation in f32
/// vectors with one horizontal sum per row at the end.
/// F16C present (every AVX2 part we target has it; checked once).
#[cfg(target_arch = "x86_64")]
fn has_f16c() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::is_x86_feature_detected!("f16c"))
}

/// f16 -> f32 in one instruction. `half` falls back to a software
/// conversion unless the crate is built with F16C enabled, and this crate is
/// not built for a specific CPU: that conversion, once per 32-weight block
/// per row, was most of the 32-block kernel's time (IQ4_NL ~34 cycles/block).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16_hw(bits: u16) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dot_32_mr_avx2(q: QFmt, nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    use std::arch::x86_64::*;
    use crate::cpu_q8::A_BLOCK;
    let m = ys.len();
    let bb = q.block_bytes();
    let (qs_off, has_min, five) = match q {
        QFmt::Q4_0 => (2usize, false, false),
        QFmt::Q4_1 => (4, true, false),
        QFmt::Q5_0 => (6, false, true),
        QFmt::Q5_1 => (8, true, true),
        QFmt::IQ4_NL => (2, false, false),
        _ => unreachable!(),
    };
    let iq4 = q == QFmt::IQ4_NL;
    let tbl = _mm256_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                               -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    let m4 = _mm_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    // Bit k of the 32-bit mask -> byte k (0x10 when set).
    let shuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    let bitm = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe_u64 as i64);
    let mut acc = [_mm256_setzero_ps(); MR];
    let mut accs = [0f32; MR];
    for i in 0..nb {
        let b = w.as_ptr().add(i * bb);
        let d = f16_hw(u16::from_le_bytes([*b, *b.add(1)]));
        let qv = _mm_loadu_si128(b.add(qs_off) as *const __m128i);
        let lo = _mm_and_si128(qv, m4);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(qv), m4);
        let mut uv = _mm256_set_m128i(hi, lo);
        if five {
            let qh_off = if q == QFmt::Q5_0 { 2 } else { 4 };
            let qh = u32::from_le_bytes([*b.add(qh_off), *b.add(qh_off + 1), *b.add(qh_off + 2), *b.add(qh_off + 3)]);
            let x = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf);
            let set = _mm256_cmpeq_epi8(_mm256_or_si256(x, bitm), _mm256_set1_epi64x(-1));
            uv = _mm256_or_si256(uv, _mm256_and_si256(set, _mm256_set1_epi8(0x10)));
        }
        if iq4 {
            // Codes -> signed table values; maddubs needs an unsigned left
            // operand: |w| * (a with w's sign), exact for |w| <= 127.
            let wv = _mm256_shuffle_epi8(tbl, uv);
            let aw = _mm256_sign_epi8(wv, wv);
            for r in 0..m {
                let ab = ys[r].as_ptr().add(i * A_BLOCK);
                let da = f32::from_le_bytes([*ab, *ab.add(1), *ab.add(2), *ab.add(3)]);
                let av = _mm256_loadu_si256(ab.add(4) as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(av, wv)), ones);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d * da), _mm256_cvtepi32_ps(p), acc[r]);
            }
            continue;
        }
        // weight = d*u + mo  (Q4_0: mo = -8d, Q5_0: -16d, Q4_1/Q5_1: the stored min)
        let mo = if has_min { f16_hw(u16::from_le_bytes([*b.add(2), *b.add(3)])) }
                 else if five { -16.0 * d } else { -8.0 * d };
        for r in 0..m {
            let ab = ys[r].as_ptr().add(i * A_BLOCK);
            let da = f32::from_le_bytes([*ab, *ab.add(1), *ab.add(2), *ab.add(3)]);
            let sa = i32::from_le_bytes([*ab.add(36), *ab.add(37), *ab.add(38), *ab.add(39)]);
            let av = _mm256_loadu_si256(ab.add(4) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(uv, av), ones);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d * da), _mm256_cvtepi32_ps(p), acc[r]);
            accs[r] += mo * da * sa as f32;
        }
    }
    for r in 0..m {
        let v = acc[r];
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_movehdup_ps(s));
        out[r] = _mm_cvtss_f32(s) + accs[r];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd_bytes(n: usize, seed: &mut u32) -> Vec<u8> {
        (0..n).map(|_| { *seed ^= *seed << 13; *seed ^= *seed >> 17; *seed ^= *seed << 5; *seed as u8 }).collect()
    }

    /// Native kernels against the reference decoder (f32 decode x Q8 values).
    #[test]
    fn native_kernels_match_reference_decode() {
        let mut seed = 0x1357_9bdfu32;
        for q in [QFmt::Q2_K, QFmt::Q3_K, QFmt::Q5_K, QFmt::Q4_0, QFmt::Q4_1, QFmt::Q5_0, QFmt::Q5_1, QFmt::IQ4_NL,
                  QFmt::IQ1_S, QFmt::IQ1_M, QFmt::IQ2_XXS, QFmt::IQ2_XS, QFmt::IQ2_S, QFmt::IQ3_XXS, QFmt::IQ3_S, QFmt::IQ4_XS] {
            let cols = 512usize;
            let bb = q.block_bytes();
            let nblk = cols / q.block_weights();
            let mut w = rnd_bytes(nblk * bb, &mut seed);
            // Sane f16 scales at each format's scale offsets.
            let set = |b: &mut [u8], o: usize, v: f32| b[o..o + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            for blk in w.chunks_mut(bb) {
                match q {
                    QFmt::Q2_K => { set(blk, 80, 0.01); set(blk, 82, 0.004); }
                    QFmt::Q3_K => set(blk, 108, 0.01),
                    QFmt::Q5_K => { set(blk, 0, 0.01); set(blk, 2, 0.004); }
                    QFmt::Q4_1 | QFmt::Q5_1 => { set(blk, 0, 0.02); set(blk, 2, -0.1); }
                    // IQ1_M spreads its f16 scale over the top nibbles of 4 words.
                    QFmt::IQ1_M => { let bits = half::f16::from_f32(0.002).to_bits();
                                     for i in 0..4 { blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | ((((bits >> (4 * i)) & 0xF) as u8) << 4); } }
                    QFmt::IQ1_S | QFmt::IQ2_XXS | QFmt::IQ2_XS | QFmt::IQ2_S | QFmt::IQ3_XXS | QFmt::IQ3_S | QFmt::IQ4_XS => set(blk, 0, 0.002),
                    _ => set(blk, 0, 0.02),
                }
            }
            let wf = infernix_tensor::ggml_quant::decode(q, &w, cols);
            for m in [1usize, 3, 8] {
                let xs: Vec<Vec<f32>> = (0..m).map(|_| rnd_bytes(cols, &mut seed).iter().map(|&b| (b as f32 - 128.0) / 128.0).collect()).collect();
                let mut out = vec![0f32; m];
                let (acts, exp): (Vec<Vec<u8>>, Vec<f32>) = if supported_k(q) {
                    let a: Vec<Vec<u8>> = xs.iter().map(|x| { let mut v = vec![0u8; cols / QK_K * Q8_K_BYTES]; crate::cpu_moe::quantize_row_q8_k(x, &mut v); v }).collect();
                    // Expected: decoded weights x the Q8_K-dequantized activations.
                    let e = a.iter().map(|v| {
                        let mut s = 0f32;
                        for b in 0..cols / QK_K {
                            let blk = &v[b * Q8_K_BYTES..];
                            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                            for j in 0..QK_K { s += wf[b * QK_K + j] * d * (blk[4 + j] as i8) as f32; }
                        }
                        s
                    }).collect();
                    (a, e)
                } else {
                    let ab = cols / 32 * crate::cpu_q8::A_BLOCK;
                    let a: Vec<Vec<u8>> = xs.iter().map(|x| { let mut v = vec![0u8; ab]; crate::cpu_q8::quantize_act(x, &mut v); v }).collect();
                    let e = a.iter().map(|v| {
                        let mut s = 0f32;
                        for b in 0..cols / 32 {
                            let blk = &v[b * crate::cpu_q8::A_BLOCK..];
                            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                            for j in 0..32 { s += wf[b * 32 + j] * d * (blk[4 + j] as i8) as f32; }
                        }
                        s
                    }).collect();
                    (a, e)
                };
                let refs: Vec<&[u8]> = acts.iter().map(|v| v.as_slice()).collect();
                if supported_k(q) { dot_k_mr(q, cols, &w, &refs, &mut out); } else { dot_32_mr(q, cols / 32, &w, &refs, &mut out); }
                for r in 0..m {
                    assert!((out[r] - exp[r]).abs() <= 1e-3 * exp[r].abs().max(1.0), "{q:?} m={m} r={r}: {} vs {}", out[r], exp[r]);
                }
            }
            // The expert path (Q8_K activations, `dot_product`) for the codebook formats.
            if infernix_tensor::ggml_quant::has_i8_codes(q) {
                let x: Vec<f32> = rnd_bytes(cols, &mut seed).iter().map(|&b| (b as f32 - 128.0) / 128.0).collect();
                let mut a = vec![0u8; cols / QK_K * Q8_K_BYTES];
                crate::cpu_moe::quantize_row_q8_k(&x, &mut a);
                let mut e = 0f32;
                for b in 0..cols / QK_K {
                    let blk = &a[b * Q8_K_BYTES..];
                    let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    for j in 0..QK_K { e += wf[b * QK_K + j] * d * (blk[4 + j] as i8) as f32; }
                }
                let got = crate::cpu_moe::dot_product(crate::cpu_moe::CpuQuantFormat::Gq(q), cols, &w, &a);
                assert!((got - e).abs() <= 1e-3 * e.abs().max(1.0), "{q:?} expert path: {got} vs {e}");
            }
        }
    }
}
