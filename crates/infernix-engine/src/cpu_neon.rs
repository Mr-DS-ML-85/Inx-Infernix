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
//! Every kernel exists twice: with `sdot` (the dot-product extension:
//! Cortex-A55/A75/A76 and later, Apple M, Graviton 2+) and with ARMv8.0 NEON
//! that every 64-bit ARM core has (Cortex-A53/A57/A72/A73: `smull` widening
//! multiplies + `sadalp` pairwise accumulation, llama.cpp's non-dotprod path).
//! `vdotq_s32` is still an unstable library feature, so `sdot` is emitted
//! through `asm!` inside `dotprod`-enabled functions.
//!
//! Cores with the int8 matrix-multiply extension (i8mm: Cortex-A510/A710/X2
//! and later, Neoverse V1/N2, Apple M2+) additionally get `smmla` kernels for
//! the batched (prefill / verify) case: two weight rows against pairs of
//! activation rows, four dot products per instruction.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;
use std::arch::asm;

use crate::cpu_moe::{QK_K, Q4_K_BYTES, Q6_K_BYTES, Q8_K_BYTES};

/// Most activation rows one call takes.
pub const MR: usize = 8;

/// Kernel tier on this core (cached): 2 = NEON + `sdot`, 1 = baseline NEON,
/// 0 = scalar (`INX_CPU_ISA=scalar`; `INX_CPU_ISA=neon` drops to tier 1).
pub fn tier() -> u8 {
    use std::sync::OnceLock;
    static T: OnceLock<u8> = OnceLock::new();
    *T.get_or_init(|| {
        let req = std::env::var("INX_CPU_ISA").unwrap_or_default().to_ascii_lowercase();
        if req == "scalar" { return 0; }
        // HWCAP when the kernel reports it; otherwise ask the hardware itself.
        let dot = std::arch::is_aarch64_feature_detected!("dotprod") || probe_sdot();
        if dot && req != "neon" { 2 } else { 1 }
    })
}

static SIGILL_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SIGILL during the probe: note it and step over the 4-byte instruction.
extern "C" fn on_sigill(_sig: libc::c_int, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    SIGILL_SEEN.store(true, std::sync::atomic::Ordering::SeqCst);
    // SAFETY: the kernel passes a valid ucontext_t for an SA_SIGINFO handler.
    unsafe { (*(uc as *mut libc::ucontext_t)).uc_mcontext.pc += 4; }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn exec_sdot() -> i32 {
    vaddvq_s32(sdot(vdupq_n_s32(0), vdupq_n_s8(2), vdupq_n_s8(3)))
}

/// Unified dot-product detection that does not trust the OS: execute one
/// `sdot` under a temporary SIGILL handler. A core without the instruction
/// traps, the handler skips it and records "no". Works on every ARM core and
/// vendor kernel — including those that leave `asimddp` out of HWCAP and
/// `/proc/cpuinfo` (older MediaTek / Exynos builds) — with no per-chip table
/// and no child process.
pub fn probe_sdot() -> bool { probe(exec_sdot) }

/// Same probe for the int8 matrix-multiply extension (`smmla`).
pub fn probe_smmla() -> bool { probe(exec_smmla) }

/// Run `f` (one optional instruction) under a temporary SIGILL handler;
/// true when it executed.
fn probe(f: unsafe fn() -> i32) -> bool {
    use std::sync::atomic::Ordering;
    // The handler and its flag are process-wide: one probe at a time.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain sigaction install/restore around one instruction.
    unsafe {
        let mut new: libc::sigaction = std::mem::zeroed();
        new.sa_sigaction = on_sigill as usize;
        new.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut new.sa_mask);
        let mut old: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGILL, &new, &mut old) != 0 { return false; }
        SIGILL_SEEN.store(false, Ordering::SeqCst);
        std::hint::black_box(f());
        libc::sigaction(libc::SIGILL, &old, std::ptr::null_mut());
        !SIGILL_SEEN.load(Ordering::SeqCst)
    }
}

#[target_feature(enable = "neon,i8mm")]
unsafe fn exec_smmla() -> i32 {
    vaddvq_s32(smmla(vdupq_n_s32(0), vdupq_n_s8(2), vdupq_n_s8(3)))
}

/// Whether the `smmla` (i8mm) prefill kernels are in use: the core has the
/// instruction (HWCAP2 or the SIGILL probe) and the dot-product tier is on.
/// `INX_CPU_ISA=dotprod` (or `neon` / `scalar`) turns them off. Cached.
pub fn has_i8mm() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let req = std::env::var("INX_CPU_ISA").unwrap_or_default().to_ascii_lowercase();
        tier() == 2 && req != "dotprod"
            && (std::arch::is_aarch64_feature_detected!("i8mm") || probe_smmla())
    })
}

/// Whether the `sdot` kernels are in use.
pub fn has_dotprod() -> bool { tier() == 2 }

/// `acc + products of a*b` folded into i32 lanes without `sdot`: widening
/// multiplies (|a*b| <= 127*128 fits i16) then pairwise add-accumulate. The
/// lane a product lands in differs from `sdot`'s, which is fine: every kernel
/// reduces the whole vector per scale group.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sdot_base(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, lo), hi)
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

/// `acc + A·Bᵀ` for 2x8 int8 tiles (one `smmla`): lane `2i + j` gains
/// `Σ_k a[8i + k] * b[8j + k]`.
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    asm!("smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) r, in(vreg) a, in(vreg) b,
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

macro_rules! neon_kernels {
    ($feat:literal, $dot:ident, $q4k:ident, $q6k:ident, $q8:ident) => {
/// `out[r] = <Q4_K row, Q8_K row r>`.
#[target_feature(enable = $feat)]
pub unsafe fn $q4k(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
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
                let p = $dot($dot(vdupq_n_s32(0), w[2 * s], vld1q_s8(y.add(32 * s))),
                             w[2 * s + 1], vld1q_s8(y.add(32 * s + 16)));
                isum += vaddvq_s32(p) * sc[s] as i32;
            }
            acc[r] += d_x * d_y * isum as f32 - dmin_x * d_y * msum as f32;
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// `out[r] = <Q6_K row, Q8_K row r>`.
#[target_feature(enable = $feat)]
pub unsafe fn $q6k(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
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
                isum += vaddvq_s32($dot(vdupq_n_s32(0), w[k], vld1q_s8(y.add(16 * k)))) * sc[k] as i32;
            }
            acc[r] += d * (isum - 32 * vaddvq_s32(off)) as f32;
        }
    }
    out[..m].copy_from_slice(&acc[..m]);
}

/// `out[r] = <Q8_0 row, per-32 activation row r>` (`cpu_q8` layouts).
#[target_feature(enable = $feat)]
pub unsafe fn $q8(nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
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
            let p = $dot($dot(vdupq_n_s32(0), w0, vld1q_s8(a)), w1, vld1q_s8(a.add(16)));
            acc[r] = vfmaq_n_f32(acc[r], vcvtq_f32_s32(p), dw * da);
        }
    }
    for r in 0..m { out[r] = vaddvq_f32(acc[r]); }
}
    };
}
neon_kernels!("neon,dotprod", sdot, q4k_dot_mr_dot, q6k_dot_mr_dot, q8_0_dot_mr_dot);
neon_kernels!("neon", sdot_base, q4k_dot_mr_base, q6k_dot_mr_base, q8_0_dot_mr_base);

/// `out[r] = <Q4_K row, Q8_K row r>` on the best tier (`tier() >= 1`).
pub unsafe fn q4k_dot_mr(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    if has_dotprod() { q4k_dot_mr_dot(n, vx, ys, out) } else { q4k_dot_mr_base(n, vx, ys, out) }
}

/// `out[r] = <Q6_K row, Q8_K row r>` on the best tier.
pub unsafe fn q6k_dot_mr(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    if has_dotprod() { q6k_dot_mr_dot(n, vx, ys, out) } else { q6k_dot_mr_base(n, vx, ys, out) }
}

/// `out[r] = <Q8_0 row, per-32 activation row r>` on the best tier.
pub unsafe fn q8_0_dot_mr(nb: usize, w: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    if has_dotprod() { q8_0_dot_mr_dot(nb, w, ys, out) } else { q8_0_dot_mr_base(nb, w, ys, out) }
}


// ── i8mm (`smmla`) kernels: two weight rows x pairs of activation rows ──
// Prefill and speculative verify multiply each weight row by many activation
// rows. `smmla` takes 8 bytes of two weight rows and 8 bytes of two
// activation rows and produces all four dot products at once, so the
// integer work per instruction is 4x that of `sdot`. Rows are interleaved
// 64 bits at a time (`zip1` / `zip2` on i64 lanes), as llama.cpp's
// `vmmlaq_s32` paths do. Result lane order: (w0,t) (w0,u) (w1,t) (w1,u).

/// 64-bit interleave: [a.lo, b.lo] and [a.hi, b.hi].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn zip64(a: int8x16_t, b: int8x16_t) -> (int8x16_t, int8x16_t) {
    let (a, b) = (vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b));
    (vreinterpretq_s8_s64(vzip1q_s64(a, b)), vreinterpretq_s8_s64(vzip2q_s64(a, b)))
}

/// The 16 weight vectors of one Q4_K block (sub-block s = vectors 2s, 2s+1).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q4k_unpack(bx: &[u8]) -> [int8x16_t; 16] {
    let m4 = vdupq_n_u8(0x0F);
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
    w
}

/// The 16 weight vectors (unsigned 6-bit, one per 16-weight sub-block) of a Q6_K block.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q6k_unpack(bx: &[u8]) -> [int8x16_t; 16] {
    let m4 = vdupq_n_u8(0x0F);
    let m3 = vdupq_n_u8(0x03);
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
    w
}

/// Σ_j mins[j] * (bsum_2j + bsum_2j+1) for one Q8_K activation block.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q4k_minsum(by: &[u8], mn: &[u8; 8]) -> i32 {
    let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn.as_ptr())));
    let bs = by.as_ptr().add(4 + QK_K) as *const i16;
    let bsum = vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs.add(8)));
    vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(bsum), vget_low_s16(mins)), vmull_high_s16(bsum, mins)))
}

/// Σ_k sc[k] * bsum_k for one Q8_K activation block (Q6_K's -32 offset).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q6k_offsum(by: &[u8], sc: &[i8; 16]) -> i32 {
    let scv = vld1q_s8(sc.as_ptr());
    let (sc_lo, sc_hi) = (vmovl_s8(vget_low_s8(scv)), vmovl_high_s8(scv));
    let bs = by.as_ptr().add(4 + QK_K) as *const i16;
    let (b0, b1) = (vld1q_s16(bs), vld1q_s16(bs.add(8)));
    vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(b0), vget_low_s16(sc_lo)), vmull_high_s16(b0, sc_lo)),
                         vaddq_s32(vmull_s16(vget_low_s16(b1), vget_low_s16(sc_hi)), vmull_high_s16(b1, sc_hi))))
}

/// Activation-row pairs of `ys`: (t, u), with an odd last row paired with itself.
#[inline]
fn pairs(m: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m).step_by(2).map(move |t| (t, (t + 1).min(m - 1)))
}

/// Store a pair result: lanes (w0,t) (w0,u) (w1,t) (w1,u).
#[inline]
fn put(v: [f32; 4], t: usize, u: usize, o0: &mut [f32], o1: &mut [f32]) {
    o0[t] = v[0]; o1[t] = v[2];
    if u != t { o0[u] = v[1]; o1[u] = v[3]; }
}

/// `o0[r] = <Q4_K row w0, Q8_K row r>`, `o1[r] = <w1, row r>`, with `smmla`.
#[target_feature(enable = "neon,dotprod,i8mm")]
pub unsafe fn q4k_mm2(n: usize, w0: &[u8], w1: &[u8], ys: &[&[u8]], o0: &mut [f32], o1: &mut [f32]) {
    let m = ys.len();
    let nb = n / QK_K;
    assert!(m >= 1 && m <= MR && o0.len() >= m && o1.len() >= m && n % QK_K == 0);
    assert!(w0.len() >= nb * Q4_K_BYTES && w1.len() >= nb * Q4_K_BYTES);
    for y in ys { assert!(y.len() >= nb * Q8_K_BYTES); }
    let mut acc = [vdupq_n_f32(0.0); MR / 2];
    for i in 0..nb {
        let (b0, b1) = (&w0[i * Q4_K_BYTES..], &w1[i * Q4_K_BYTES..]);
        let (s0, n0) = q4k_scales(b0);
        let (s1, n1) = q4k_scales(b1);
        let (wa, wb) = (q4k_unpack(b0), q4k_unpack(b1));
        // Interleaved weights: 4 per 32-weight sub-block.
        let mut wi = [vdupq_n_s8(0); 32];
        for v in 0..16 { let (lo, hi) = zip64(wa[v], wb[v]); wi[2 * v] = lo; wi[2 * v + 1] = hi; }
        let scv: [int32x4_t; 8] = std::array::from_fn(|s| {
            let a = [s0[s] as i32, s0[s] as i32, s1[s] as i32, s1[s] as i32];
            vld1q_s32(a.as_ptr())
        });
        let dx = [f16(b0, 0), f16(b0, 0), f16(b1, 0), f16(b1, 0)];
        let dm = [f16(b0, 2), f16(b0, 2), f16(b1, 2), f16(b1, 2)];
        for (pi, (t, u)) in pairs(m).enumerate() {
            let (yt, yu) = (&ys[t][i * Q8_K_BYTES..], &ys[u][i * Q8_K_BYTES..]);
            let (pt, pu) = (yt.as_ptr().add(4) as *const i8, yu.as_ptr().add(4) as *const i8);
            let mut isum = vdupq_n_s32(0);
            for s in 0..8 {
                let mut p = vdupq_n_s32(0);
                for h in 0..2 {
                    let o = 32 * s + 16 * h;
                    let (ylo, yhi) = zip64(vld1q_s8(pt.add(o)), vld1q_s8(pu.add(o)));
                    p = smmla(p, wi[4 * s + 2 * h], ylo);
                    p = smmla(p, wi[4 * s + 2 * h + 1], yhi);
                }
                isum = vmlaq_s32(isum, p, scv[s]);
            }
            let (dt, du) = (f32le(yt, 0), f32le(yu, 0));
            let dy = [dt, du, dt, du];
            let ms = [q4k_minsum(yt, &n0) as f32, q4k_minsum(yu, &n0) as f32,
                      q4k_minsum(yt, &n1) as f32, q4k_minsum(yu, &n1) as f32];
            let dyv = vld1q_f32(dy.as_ptr());
            let v = vsubq_f32(vmulq_f32(vmulq_f32(vld1q_f32(dx.as_ptr()), dyv), vcvtq_f32_s32(isum)),
                              vmulq_f32(vmulq_f32(vld1q_f32(dm.as_ptr()), dyv), vld1q_f32(ms.as_ptr())));
            acc[pi] = vaddq_f32(acc[pi], v);
        }
    }
    for (pi, (t, u)) in pairs(m).enumerate() {
        let mut v = [0f32; 4];
        vst1q_f32(v.as_mut_ptr(), acc[pi]);
        put(v, t, u, o0, o1);
    }
}

/// `o0[r] = <Q6_K row w0, Q8_K row r>`, `o1[r] = <w1, row r>`, with `smmla`.
#[target_feature(enable = "neon,dotprod,i8mm")]
pub unsafe fn q6k_mm2(n: usize, w0: &[u8], w1: &[u8], ys: &[&[u8]], o0: &mut [f32], o1: &mut [f32]) {
    let m = ys.len();
    let nb = n / QK_K;
    assert!(m >= 1 && m <= MR && o0.len() >= m && o1.len() >= m && n % QK_K == 0);
    assert!(w0.len() >= nb * Q6_K_BYTES && w1.len() >= nb * Q6_K_BYTES);
    for y in ys { assert!(y.len() >= nb * Q8_K_BYTES); }
    let mut acc = [vdupq_n_f32(0.0); MR / 2];
    for i in 0..nb {
        let (b0, b1) = (&w0[i * Q6_K_BYTES..], &w1[i * Q6_K_BYTES..]);
        let s0: [i8; 16] = std::array::from_fn(|k| b0[192 + k] as i8);
        let s1: [i8; 16] = std::array::from_fn(|k| b1[192 + k] as i8);
        let (wa, wb) = (q6k_unpack(b0), q6k_unpack(b1));
        let mut wi = [vdupq_n_s8(0); 32];
        for v in 0..16 { let (lo, hi) = zip64(wa[v], wb[v]); wi[2 * v] = lo; wi[2 * v + 1] = hi; }
        let scv: [int32x4_t; 16] = std::array::from_fn(|k| {
            let a = [s0[k] as i32, s0[k] as i32, s1[k] as i32, s1[k] as i32];
            vld1q_s32(a.as_ptr())
        });
        let dx = [f16(b0, 208), f16(b0, 208), f16(b1, 208), f16(b1, 208)];
        for (pi, (t, u)) in pairs(m).enumerate() {
            let (yt, yu) = (&ys[t][i * Q8_K_BYTES..], &ys[u][i * Q8_K_BYTES..]);
            let (pt, pu) = (yt.as_ptr().add(4) as *const i8, yu.as_ptr().add(4) as *const i8);
            let mut isum = vdupq_n_s32(0);
            for k in 0..16 {
                let (ylo, yhi) = zip64(vld1q_s8(pt.add(16 * k)), vld1q_s8(pu.add(16 * k)));
                let p = smmla(smmla(vdupq_n_s32(0), wi[2 * k], ylo), wi[2 * k + 1], yhi);
                isum = vmlaq_s32(isum, p, scv[k]);
            }
            let off = [q6k_offsum(yt, &s0), q6k_offsum(yu, &s0), q6k_offsum(yt, &s1), q6k_offsum(yu, &s1)];
            let isum = vsubq_s32(isum, vshlq_n_s32::<5>(vld1q_s32(off.as_ptr())));
            let (dt, du) = (f32le(yt, 0), f32le(yu, 0));
            let d = [dx[0] * dt, dx[1] * du, dx[2] * dt, dx[3] * du];
            // Multiply then add (not fused): bit-identical to the sdot kernel.
            acc[pi] = vaddq_f32(acc[pi], vmulq_f32(vld1q_f32(d.as_ptr()), vcvtq_f32_s32(isum)));
        }
    }
    for (pi, (t, u)) in pairs(m).enumerate() {
        let mut v = [0f32; 4];
        vst1q_f32(v.as_mut_ptr(), acc[pi]);
        put(v, t, u, o0, o1);
    }
}

/// `o0[r] = <Q8_0 row w0, per-32 activation row r>`, `o1[r]` for `w1`, with `smmla`.
#[target_feature(enable = "neon,dotprod,i8mm")]
pub unsafe fn q8_0_mm2(nb: usize, w0: &[u8], w1: &[u8], ys: &[&[u8]], o0: &mut [f32], o1: &mut [f32]) {
    use crate::cpu_q8::{A_BLOCK, W_BLOCK};
    let m = ys.len();
    assert!(m >= 1 && m <= MR && o0.len() >= m && o1.len() >= m);
    assert!(w0.len() >= nb * W_BLOCK && w1.len() >= nb * W_BLOCK);
    for y in ys { assert!(y.len() >= nb * A_BLOCK); }
    let mut acc = [vdupq_n_f32(0.0); MR / 2];
    for i in 0..nb {
        let (b0, b1) = (w0.as_ptr().add(i * W_BLOCK), w1.as_ptr().add(i * W_BLOCK));
        let (d0, d1) = (f16(&w0[i * W_BLOCK..], 0), f16(&w1[i * W_BLOCK..], 0));
        let (l0, h0) = zip64(vld1q_s8(b0.add(2) as *const i8), vld1q_s8(b1.add(2) as *const i8));
        let (l1, h1) = zip64(vld1q_s8(b0.add(18) as *const i8), vld1q_s8(b1.add(18) as *const i8));
        for (pi, (t, u)) in pairs(m).enumerate() {
            let (at, au) = (ys[t].as_ptr().add(i * A_BLOCK), ys[u].as_ptr().add(i * A_BLOCK));
            let dt = f32::from_le_bytes([*at, *at.add(1), *at.add(2), *at.add(3)]);
            let du = f32::from_le_bytes([*au, *au.add(1), *au.add(2), *au.add(3)]);
            let (pt, pu) = (at.add(4) as *const i8, au.add(4) as *const i8);
            let (yl0, yh0) = zip64(vld1q_s8(pt), vld1q_s8(pu));
            let (yl1, yh1) = zip64(vld1q_s8(pt.add(16)), vld1q_s8(pu.add(16)));
            let p = smmla(smmla(smmla(smmla(vdupq_n_s32(0), l0, yl0), h0, yh0), l1, yl1), h1, yh1);
            let d = [d0 * dt, d0 * du, d1 * dt, d1 * du];
            acc[pi] = vfmaq_f32(acc[pi], vld1q_f32(d.as_ptr()), vcvtq_f32_s32(p));
        }
    }
    for (pi, (t, u)) in pairs(m).enumerate() {
        let mut v = [0f32; 4];
        vst1q_f32(v.as_mut_ptr(), acc[pi]);
        put(v, t, u, o0, o1);
    }
}

// ── Integer cores of the native K-quant / 32-block kernels (`cpu_kq`) ──
// Codes `u` are unsigned and <= 31, so they are valid int8 lanes for `sdot`.

macro_rules! neon_isums {
    ($feat:literal, $dot:ident, $k:ident, $b32:ident) => {
#[target_feature(enable = $feat)]
unsafe fn $k(u: &[u8; 256], y: &[u8], s: &[i32; 16]) -> i32 {
    let mut t = 0i32;
    for sub in 0..16 {
        let a = vld1q_s8(u.as_ptr().add(16 * sub) as *const i8);
        let b = vld1q_s8(y.as_ptr().add(16 * sub) as *const i8);
        t += s[sub] * vaddvq_s32($dot(vdupq_n_s32(0), a, b));
    }
    t
}

#[target_feature(enable = $feat)]
unsafe fn $b32(u: &[u8; 32], a: &[u8]) -> (i32, i32) {
    let (u0, u1) = (vld1q_s8(u.as_ptr() as *const i8), vld1q_s8(u.as_ptr().add(16) as *const i8));
    let (a0, a1) = (vld1q_s8(a.as_ptr() as *const i8), vld1q_s8(a.as_ptr().add(16) as *const i8));
    let ones = vdupq_n_s8(1);
    let ua = $dot($dot(vdupq_n_s32(0), u0, a0), u1, a1);
    let sa = $dot($dot(vdupq_n_s32(0), ones, a0), ones, a1);
    (vaddvq_s32(ua), vaddvq_s32(sa))
}
    };
}
neon_isums!("neon,dotprod", sdot, scaled_isum_k_dot, isum32_dot);
neon_isums!("neon", sdot_base, scaled_isum_k_base, isum32_base);

/// `sum_sub s[sub] * sum(u*y)` over a 256-weight block, on the best tier.
pub unsafe fn scaled_isum_k(u: &[u8; 256], y: &[u8], s: &[i32; 16]) -> i32 {
    if has_dotprod() { scaled_isum_k_dot(u, y, s) } else { scaled_isum_k_base(u, y, s) }
}

/// (`sum u*a`, `sum a`) over 32 weights, on the best tier.
pub unsafe fn isum32(u: &[u8; 32], a: &[u8]) -> (i32, i32) {
    if has_dotprod() { isum32_dot(u, a) } else { isum32_base(u, a) }
}

#[cfg(test)]
mod probe_tests {
    /// Where the OS reports the dot product correctly (qemu does, for any
    /// -cpu model), the SIGILL probe must give the same answer.
    #[test]
    fn sdot_probe_agrees_with_hwcap() {
        assert_eq!(super::probe_sdot(), std::arch::is_aarch64_feature_detected!("dotprod"));
        // The handler is restored: a second probe behaves the same.
        assert_eq!(super::probe_sdot(), std::arch::is_aarch64_feature_detected!("dotprod"));
    }

    #[test]
    fn smmla_probe_agrees_with_hwcap() {
        assert_eq!(super::probe_smmla(), std::arch::is_aarch64_feature_detected!("i8mm"));
    }
}
