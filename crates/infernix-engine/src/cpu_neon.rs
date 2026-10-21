//! AArch64 NEON + dotprod kernels for the CPU forward: Q4_K / Q6_K against
//! Q8_K activations, and Q8_0 against per-32 activations (`cpu_q8`).
//!
//! Same block math as the x86 kernels (and llama.cpp's `arch/arm/quants.c`,
//! algorithm only): each 16-byte weight vector meets its 16 activation bytes
//! in one `sdot`, the four i32 lanes are summed per sub-block and scaled.
//! Every kernel takes up to [`MR`] activation rows and unpacks each weight
//! block once for all of them, so a batched forward (prefill, speculative
//! verify) reads the weights once.
//!
//! `vdotq_s32` is still an unstable library feature, so `sdot` is emitted
//! through `asm!` inside `dotprod`-enabled functions; the runtime check picks
//! these kernels only on cores that have it (Cortex-A55/A76 and later, Apple
//! M-series, Graviton 2+). Older cores keep the scalar path.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::arch::asm;

use crate::cpu_moe::{QK_K, Q4_K_BYTES, Q6_K_BYTES, Q8_K_BYTES};

/// Most activation rows one call takes.
pub const MR: usize = 8;

/// Whether this core has the dot-product extension (cached).
pub fn has_dotprod() -> bool {
    use std::sync::OnceLock;
    static D: OnceLock<bool> = OnceLock::new();
    *D.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod")
        && std::env::var("INX_CPU_ISA").map(|v| v != "scalar").unwrap_or(true))
}

/// `acc + Σ_4 a*b` per i32 lane (one `sdot`).
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) r, in(vreg) a, in(vreg) b,
         options(pure, nomem, nostack));
    r
}

#[inline]
fn f16(b: &[u8], o: usize) -> f32 { half::f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }

#[inline]
fn f32le(b: &[u8], o: usize) -> f32 { f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

/// The 8 scales and 8 mins of a Q4_K block (6-bit each).
#[inline]
fn q4k_scales(bx: &[u8]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let rd = |o: usize| u32::from_le_bytes([bx[o], bx[o + 1], bx[o + 2], bx[o + 3]]);
    let mut u = [rd(4), rd(8), rd(12), 0u32];
    u[3] = ((u[2] >> 4) & KMASK2) | (((u[1] >> 6) & KMASK3) << 4);
    let uaux = u[1] & KMASK1;
    u[1] = (u[2] & KMASK2) | (((u[0] >> 6) & KMASK3) << 4);
    u[2] = uaux;
    u[0] &= KMASK1;
    let b = |w: u32| w.to_le_bytes();
    let (s0, s1, m0, m1) = (b(u[0]), b(u[1]), b(u[2]), b(u[3]));
    ([s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]],
     [m0[0], m0[1], m0[2], m0[3], m1[0], m1[1], m1[2], m1[3]])
}

/// `out[r] = <Q4_K row, Q8_K row r>`.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q4k_dot_mr(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    let m = ys.len();
    assert!(m <= MR && out.len() >= m && n % QK_K == 0 && vx.len() >= n / QK_K * Q4_K_BYTES);
    for y in ys { assert!(y.len() >= n / QK_K * Q8_K_BYTES); }
    let m4 = vdupq_n_u8(0x0F);
    let mut acc = [0f32; MR];
    for i in 0..n / QK_K {
        let bx = &vx[i * Q4_K_BYTES..(i + 1) * Q4_K_BYTES];
        let (d_x, dmin_x) = (f16(bx, 0), f16(bx, 2));
        let (sc, mn) = q4k_scales(bx);
        // Weights: 8 sub-blocks of 32, two 16-byte vectors each.
        let q = bx.as_ptr().add(16);
        let mut w = [vdupq_n_s8(0); 16];
        for j in 0..4 {
            let a = vld1q_u8(q.add(32 * j));
            let b = vld1q_u8(q.add(32 * j + 16));
            w[4 * j] = vreinterpretq_s8_u8(vandq_u8(a, m4));
            w[4 * j + 1] = vreinterpretq_s8_u8(vandq_u8(b, m4));
            w[4 * j + 2] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(a));
            w[4 * j + 3] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(b));
        }
        let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn.as_ptr())));
        for r in 0..m {
            let by = &ys[r][i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
            let d_y = f32le(by, 0);
            // Mins: Σ_j m_j * (bsum_2j + bsum_2j+1).
            let bs = by.as_ptr().add(4 + QK_K) as *const i16;
            let bsum = vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs.add(8)));
            let pm = vaddq_s32(vmull_s16(vget_low_s16(bsum), vget_low_s16(mins)),
                               vmull_high_s16(bsum, mins));
            let msum = vaddvq_s32(pm);
            let y = by.as_ptr().add(4) as *const i8;
            let mut isum = 0i32;
            for s in 0..8 {
                let p = sdot(sdot(vdupq_n_s32(0), w[2 * s], vld1q_s8(y.add(32 * s))),
                             w[2 * s + 1], vld1q_s8(y.add(32 * s + 16)));
                isum += vaddvq_s32(p) * sc[s] as i32;
            }
            acc[r] += d_x * d_y * isum as f32 - dmin_x * d_y * msum as f32;
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// `out[r] = <Q6_K row, Q8_K row r>`.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q6k_dot_mr(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    let m = ys.len();
    assert!(m <= MR && out.len() >= m && n % QK_K == 0 && vx.len() >= n / QK_K * Q6_K_BYTES);
    for y in ys { assert!(y.len() >= n / QK_K * Q8_K_BYTES); }
    let m4 = vdupq_n_u8(0x0F);
    let m3 = vdupq_n_u8(0x03);
    let mut acc = [0f32; MR];
    for i in 0..n / QK_K {
        let bx = &vx[i * Q6_K_BYTES..(i + 1) * Q6_K_BYTES];
        let d_x = f16(bx, 208);
        let sc: [i8; 16] = std::array::from_fn(|k| bx[192 + k] as i8);
        // 16 sub-blocks of 16 unsigned 6-bit values (the -32 is removed via bsums).
        let mut w = [vdupq_n_s8(0); 16];
        for j in 0..2 {
            let ql = bx.as_ptr().add(64 * j);
            let qh = bx.as_ptr().add(128 + 32 * j);
            let (l0, l1, l2, l3) = (vld1q_u8(ql), vld1q_u8(ql.add(16)), vld1q_u8(ql.add(32)), vld1q_u8(ql.add(48)));
            let (h0, h1) = (vld1q_u8(qh), vld1q_u8(qh.add(16)));
            let hb = |h: uint8x16_t, sh: i32| -> uint8x16_t {
                let v = match sh { 0 => h, 2 => vshrq_n_u8::<2>(h), 4 => vshrq_n_u8::<4>(h), _ => vshrq_n_u8::<6>(h) };
                vshlq_n_u8::<4>(vandq_u8(v, m3))
            };
            let o = 8 * j;
            w[o] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), hb(h0, 0)));
            w[o + 1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4), hb(h1, 0)));
            w[o + 2] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l2, m4), hb(h0, 2)));
            w[o + 3] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l3, m4), hb(h1, 2)));
            w[o + 4] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(l0), hb(h0, 4)));
            w[o + 5] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(l1), hb(h1, 4)));
            w[o + 6] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(l2), hb(h0, 6)));
            w[o + 7] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(l3), hb(h1, 6)));
        }
        let scv = vld1q_s8(sc.as_ptr());
        let (sc_lo, sc_hi) = (vmovl_s8(vget_low_s8(scv)), vmovl_high_s8(scv));
        for r in 0..m {
            let by = &ys[r][i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
            let d = d_x * f32le(by, 0);
            let bs = by.as_ptr().add(4 + QK_K) as *const i16;
            let (b0, b1) = (vld1q_s16(bs), vld1q_s16(bs.add(8)));
            let off = vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(b0), vget_low_s16(sc_lo)), vmull_high_s16(b0, sc_lo)),
                                vaddq_s32(vmull_s16(vget_low_s16(b1), vget_low_s16(sc_hi)), vmull_high_s16(b1, sc_hi)));
            let y = by.as_ptr().add(4) as *const i8;
            let mut isum = 0i32;
            for k in 0..16 {
                isum += vaddvq_s32(sdot(vdupq_n_s32(0), w[k], vld1q_s8(y.add(16 * k)))) * sc[k] as i32;
            }
            acc[r] += d * (isum - 32 * vaddvq_s32(off)) as f32;
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// `out[r] = <Q8_0 row, per-32 activation row r>` (`cpu_q8` layouts).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn q8_0_dot_mr(nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    use crate::cpu_q8::{A_BLOCK, W_BLOCK};
    let m = ys.len();
    assert!(m <= MR && out.len() >= m && w.len() >= nb * W_BLOCK);
    for y in ys { assert!(y.len() >= nb * A_BLOCK); }
    let mut acc = [vdupq_n_f32(0.0); MR];
    for i in 0..nb {
        let wb = &w[i * W_BLOCK..(i + 1) * W_BLOCK];
        let dw = f16(wb, 0);
        let (w0, w1) = (vld1q_s8(wb.as_ptr().add(2) as *const i8), vld1q_s8(wb.as_ptr().add(18) as *const i8));
        for r in 0..m {
            let ab = ys[r].as_ptr().add(i * A_BLOCK);
            let da = f32::from_le_bytes([*ab, *ab.add(1), *ab.add(2), *ab.add(3)]);
            let a = ab.add(4) as *const i8;
            let p = sdot(sdot(vdupq_n_s32(0), w0, vld1q_s8(a)), w1, vld1q_s8(a.add(16)));
            acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw * da);
        }
    }
    for r in 0..m { out[r] = vaddvq_f32(acc[r]); }
}
