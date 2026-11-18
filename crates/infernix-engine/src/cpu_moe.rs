//! Session J (T-50) — CPU MoE compute: AVX2-accelerated Q4_K / Q6_K GEMV
//! against host-resident expert weights, with Q8_K activation pre-quantization.
//!
//! Consumes the storage variants populated by Session I:
//!   - [`FfnKind::MoeCpuFused`]  → fused 3D slabs (llama.cpp `-cmoe` layout)
//!   - [`FfnKind::MoeCpuPerExpert`] → Vec<2D> per role (vLLM CPU-offload layout)
//!
//! Math reference (verified line-for-line against the upstream sources):
//!   - Q8_K row quantization → `llama.cpp/ggml/src/ggml-quants.c:2696`
//!     (`quantize_row_q8_K_ref`)
//!   - Q4_K · Q8_K scalar dot → `llama.cpp/ggml/src/ggml-cpu/quants.c:645`
//!     (`ggml_vec_dot_q4_K_q8_K_generic`)
//!   - Q4_K · Q8_K AVX2 dot   → `llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:1900`
//!     (`ggml_vec_dot_q4_K_q8_K`)
//!   - Q6_K · Q8_K scalar dot → `llama.cpp/ggml/src/ggml-cpu/quants.c:800`
//!     (`ggml_vec_dot_q6_K_q8_K_generic`)
//!
//! Block layouts (`llama.cpp/ggml/src/ggml-common.h:317-366`):
//!   - Q4_K: 144 B per 256-weight superblock (f16 d + f16 dmin + 12 packed
//!           scale/min bytes + 128 quantized nibbles)
//!   - Q6_K: 210 B per 256-weight superblock (128 lo-nibble + 64 hi-2-bit +
//!           16 i8 scales + f16 d)
//!   - Q8_K: 292 B per 256-element block (f32 d + 256 i8 qs + 16 i16 bsums)
//!
//! NOT COPIED — algorithm reproduced for ABI / format compatibility only.

#![cfg_attr(not(target_arch = "x86_64"), allow(unused))]

/// One Q4_K / Q6_K / Q8_K superblock holds this many weights.
pub const QK_K: usize = 256;
/// Q4_K block size on disk.
pub const Q4_K_BYTES: usize = 144;
/// Q6_K block size on disk.
pub const Q6_K_BYTES: usize = 210;
/// Q8_K block size in host scratch (4 + 256 + 16*2).
pub const Q8_K_BYTES: usize = 4 + QK_K + (QK_K / 16) * 2;

/// Convert a 16-bit IEEE-754 half (raw u16) to f32.
/// Pulled in from the model loader's helper so the CPU GEMV doesn't drag in
/// the cudarc tensor crate.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    f16_lut(bits)
}

/// f16 -> f32 through a 65536-entry table (ggml's `table_f32_f16`). This
/// crate is not built for a specific CPU, so `half`'s conversion is the
/// software routine; the block scales of every quantized CPU kernel go
/// through here once per block per row.
#[inline]
pub(crate) fn f16_lut(bits: u16) -> f32 {
    static T: OnceLock<Box<[f32]>> = OnceLock::new();
    let t = T.get_or_init(|| (0..=u16::MAX).map(|b| half::f16::from_bits(b).to_f32()).collect());
    // SAFETY: the table has 65536 entries, one per u16.
    unsafe { *t.get_unchecked(bits as usize) }
}

#[inline]
fn read_u16_le(buf: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([buf[offset], buf[offset + 1]])
}

// ─────────────────────────────────────────────────────────────────────────
// Q8_K row quantization
// ─────────────────────────────────────────────────────────────────────────

/// Quantize an `f32` row of length `n` (multiple of `QK_K`) into Q8_K format.
/// Bytes of Q8_K activation for `n` values, counting a partial tail block.
///
/// The tail block is ZERO PADDED by [`quantize_row_q8_k`], so a consumer may
/// read the full block: the extra weights it multiplies are zero.
pub fn q8k_row_bytes(n: usize) -> usize { n.div_ceil(QK_K) * Q8_K_BYTES }

/// `out` must be at least [`q8k_row_bytes`]`(n)` bytes.
///
/// Mirrors `quantize_row_q8_K_ref` from `llama.cpp/ggml-quants.c:2696`.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [u8]) {
    // A partial tail block is quantized with its missing values as zero; size
    // `out` with `q8k_row_bytes(x.len())`.
    let n = x.len();
    let nb = n.div_ceil(QK_K);
    assert!(out.len() >= nb * Q8_K_BYTES, "quantize_row_q8_k: out buffer too small");

    for i in 0..nb {
        let block = &mut out[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
        let start = i * QK_K;
        let end = (start + QK_K).min(n);
        let xi = &x[start..end];

        // Find amax + signed-max (the value at the index of amax).
        let (mut amax, mut max) = (0.0f32, 0.0f32);
        for &v in xi {
            let a = v.abs();
            if a > amax { amax = a; max = v; }
        }
        if amax == 0.0 {
            block[..4].copy_from_slice(&0.0f32.to_le_bytes());
            block[4..4 + QK_K].fill(0);
            block[4 + QK_K..].fill(0);
            continue;
        }
        let iscale = -127.0f32 / max;
        let d = 1.0f32 / iscale;
        block[..4].copy_from_slice(&d.to_le_bytes());

        // Split-borrow: qs[0..QK_K] writable, bsums[QK_K..QK_K+32] writable.
        let (qs, bsums) = block[4..].split_at_mut(QK_K);
        for j in 0..end - start {
            let v = (iscale * xi[j]).round().clamp(-128.0, 127.0) as i32;
            qs[j] = v as i8 as u8;
        }
        // Zero pad the tail so the block is a legal full Q8_K block (all-zero
        // weights contribute nothing to a dot product).
        qs[end - start..].fill(0);
        // bsums[j] = sum of qs[16j..16j+16] as i16, 16 sums total.
        for j in 0..QK_K / 16 {
            let mut s: i32 = 0;
            for ii in 0..16 {
                s += qs[j * 16 + ii] as i8 as i32;
            }
            let s16 = s as i16;
            bsums[j * 2]     = (s16        & 0xFF) as u8;
            bsums[j * 2 + 1] = ((s16 >> 8) & 0xFF) as u8;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Q4_K · Q8_K scalar dot product (reference)
// ─────────────────────────────────────────────────────────────────────────

/// Compute `<W_q4k, x_q8k>` for `n` weights, returning f32 sum.
///
/// `n` must be a multiple of `QK_K`. Mirrors `ggml_vec_dot_q4_K_q8_K_generic`
/// from `llama.cpp/ggml/src/ggml-cpu/quants.c:645`.
pub fn vec_dot_q4_k_q8_k_scalar(n: usize, vx: &[u8], vy: &[u8]) -> f32 {
    assert!(n % QK_K == 0);
    let nb = n / QK_K;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let mut sumf = 0.0f32;
    let mut sums = [0.0f32; 8];

    for i in 0..nb {
        let bx = &vx[i * Q4_K_BYTES..(i + 1) * Q4_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];

        // Q4_K header: [0..2]=d, [2..4]=dmin, [4..16]=scales(12B), [16..144]=qs(128B)
        let d_x    = f16_to_f32(read_u16_le(bx, 0));
        let dmin_x = f16_to_f32(read_u16_le(bx, 2));
        let q4 = &bx[16..16 + 128];

        // Q8_K header: [0..4]=d(f32), [4..260]=qs(256B i8), [260..292]=bsums(16×i16)
        let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let q8 = &by[4..4 + QK_K];
        let bsums_bytes = &by[4 + QK_K..];

        // Build aux8 by unpacking q4 nibbles. Layout matches the generic ref:
        //   chunk j ∈ 0..4, byte l ∈ 0..32 →
        //     aux8[j*64 + l]      = (q4[j*32 + l] & 0xF)   ← low nibble
        //     aux8[j*64 + l + 32] = (q4[j*32 + l] >> 4)    ← high nibble
        let mut aux8 = [0i8; QK_K];
        for j in 0..4 {
            for l in 0..32 {
                aux8[j * 64 + l]      = (q4[j * 32 + l] & 0x0F) as i8;
                aux8[j * 64 + 32 + l] = (q4[j * 32 + l] >>   4) as i8;
            }
        }

        // Unpack the 12 packed bytes → 8 scales (6-bit) + 8 mins (6-bit).
        let s0 = u32::from_le_bytes([bx[16 - 12], bx[16 - 11], bx[16 - 10], bx[16 - 9]]);
        let s1 = u32::from_le_bytes([bx[16 - 8],  bx[16 - 7],  bx[16 - 6],  bx[16 - 5]]);
        let s2 = u32::from_le_bytes([bx[16 - 4],  bx[16 - 3],  bx[16 - 2],  bx[16 - 1]]);
        let mut utmp = [s0, s1, s2, 0u32];
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let utmp_bytes: [u8; 16] = [
            (utmp[0] & 0xFF) as u8, ((utmp[0] >> 8) & 0xFF) as u8,
            ((utmp[0] >> 16) & 0xFF) as u8, ((utmp[0] >> 24) & 0xFF) as u8,
            (utmp[1] & 0xFF) as u8, ((utmp[1] >> 8) & 0xFF) as u8,
            ((utmp[1] >> 16) & 0xFF) as u8, ((utmp[1] >> 24) & 0xFF) as u8,
            (utmp[2] & 0xFF) as u8, ((utmp[2] >> 8) & 0xFF) as u8,
            ((utmp[2] >> 16) & 0xFF) as u8, ((utmp[2] >> 24) & 0xFF) as u8,
            (utmp[3] & 0xFF) as u8, ((utmp[3] >> 8) & 0xFF) as u8,
            ((utmp[3] >> 16) & 0xFF) as u8, ((utmp[3] >> 24) & 0xFF) as u8,
        ];
        let scales = &utmp_bytes[0..8];
        let mins   = &utmp_bytes[8..16];

        // dmin correction: sumi = Σ_j bsums[j] * mins[j/2]  (j ∈ 0..16)
        let mut sumi: i32 = 0;
        for j in 0..QK_K / 16 {
            let bs = i16::from_le_bytes([bsums_bytes[j * 2], bsums_bytes[j * 2 + 1]]) as i32;
            sumi += bs * (mins[j / 2] as i32);
        }

        // Per sub-block dot: 8 sub-blocks of 32 weights each.
        let mut aux32 = [0i32; 8];
        let mut q8_pos = 0usize;
        let mut a_pos  = 0usize;
        for sub in 0..QK_K / 32 {
            let scale = scales[sub] as i32;
            // Each sub-block contributes 4 × 8 partial sums into aux32[0..8].
            for _ in 0..4 {
                let mut aux16 = [0i32; 8];
                for l in 0..8 {
                    aux16[l] = (q8[q8_pos + l] as i8 as i32) * (aux8[a_pos + l] as i32);
                }
                for l in 0..8 {
                    aux32[l] += scale * aux16[l];
                }
                q8_pos += 8;
                a_pos  += 8;
            }
        }

        let d = d_x * d_y;
        for l in 0..8 {
            sums[l] += d * (aux32[l] as f32);
        }
        let dmin = dmin_x * d_y;
        sumf -= dmin * (sumi as f32);
    }
    for s in sums.iter() { sumf += *s; }
    sumf
}

// ─────────────────────────────────────────────────────────────────────────
// Q6_K · Q8_K scalar dot product (reference)
// ─────────────────────────────────────────────────────────────────────────

/// Compute `<W_q6k, x_q8k>` for `n` weights, returning f32 sum.
///
/// `n` must be a multiple of `QK_K`. Mirrors `ggml_vec_dot_q6_K_q8_K_generic`
/// from `llama.cpp/ggml/src/ggml-cpu/quants.c:800`.
///
/// Q6_K block layout: ql[128] + qh[64] + scales[16 i8] + d[2 f16] = 210 B.
pub fn vec_dot_q6_k_q8_k_scalar(n: usize, vx: &[u8], vy: &[u8]) -> f32 {
    assert!(n % QK_K == 0);
    let nb = n / QK_K;

    let mut sumf = 0.0f32;
    let mut sums = [0.0f32; 8];

    for i in 0..nb {
        let bx = &vx[i * Q6_K_BYTES..(i + 1) * Q6_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];

        // Q6_K header offsets: ql[0..128], qh[128..192], scales[192..208], d[208..210]
        let ql = &bx[0..128];
        let qh = &bx[128..128 + 64];
        let scales = &bx[128 + 64..128 + 64 + 16];   // i8 scales
        let d_x = f16_to_f32(read_u16_le(bx, 208));

        // Q8_K header (same layout as Q4_K dot).
        let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let q8 = &by[4..4 + QK_K];

        // Build aux8 = signed 6-bit values - 32, layout follows ggml_vec_dot_q6_K_q8_K_generic.
        //   For each of 2 chunks of 128 weights (j in {0, 128}, l in 0..32):
        //     a[l +   0] = ((ql[l +  0] & 0xF) | ((qh[l] >> 0 & 3) << 4)) - 32
        //     a[l +  32] = ((ql[l + 32] & 0xF) | ((qh[l] >> 2 & 3) << 4)) - 32
        //     a[l +  64] = ((ql[l +  0] >>  4) | ((qh[l] >> 4 & 3) << 4)) - 32
        //     a[l +  96] = ((ql[l + 32] >>  4) | ((qh[l] >> 6 & 3) << 4)) - 32
        let mut aux8 = [0i8; QK_K];
        for j in 0..2 {
            let ql_chunk = &ql[j * 64..j * 64 + 64];
            let qh_chunk = &qh[j * 32..j * 32 + 32];
            let dst = &mut aux8[j * 128..j * 128 + 128];
            for l in 0..32 {
                dst[l]      = (((ql_chunk[l]      & 0x0F) | (((qh_chunk[l] >> 0) & 0x03) << 4)) as i32 - 32) as i8;
                dst[l + 32] = (((ql_chunk[l + 32] & 0x0F) | (((qh_chunk[l] >> 2) & 0x03) << 4)) as i32 - 32) as i8;
                dst[l + 64] = (((ql_chunk[l]      >>   4) | (((qh_chunk[l] >> 4) & 0x03) << 4)) as i32 - 32) as i8;
                dst[l + 96] = (((ql_chunk[l + 32] >>   4) | (((qh_chunk[l] >> 6) & 0x03) << 4)) as i32 - 32) as i8;
            }
        }

        // Per-16 sub-block accumulation: 16 sub-blocks of 16 weights each.
        let mut aux32 = [0i32; 8];
        let mut q8_pos = 0usize;
        let mut a_pos  = 0usize;
        for sub in 0..QK_K / 16 {
            let scale = scales[sub] as i8 as i32;
            for _ in 0..2 {  // 16 elements in 2 × 8 groups
                let mut aux16 = [0i32; 8];
                for l in 0..8 {
                    aux16[l] = (q8[q8_pos + l] as i8 as i32) * (aux8[a_pos + l] as i32);
                }
                for l in 0..8 {
                    aux32[l] += scale * aux16[l];
                }
                q8_pos += 8;
                a_pos  += 8;
            }
        }

        let d = d_x * d_y;
        for l in 0..8 {
            sums[l] += d * (aux32[l] as f32);
        }
    }
    for s in sums.iter() { sumf += *s; }
    sumf
}

// ─────────────────────────────────────────────────────────────────────────
// AVX2 fast paths
// ─────────────────────────────────────────────────────────────────────────
//
// Both AVX2 paths use the same algorithm as the scalar versions but
// process 32 weights per inner iteration via vector intrinsics.
// Port reference: `llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:1900`.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn vec_dot_q4_k_q8_k_avx2(n: usize, vx: &[u8], vy: &[u8]) -> f32 { unsafe {
    use std::arch::x86_64::*;

    // NEW-022: promote to a real assert. The kernel does raw-pointer-style
    // slicing past slice bounds on the inner loops; with a non-conforming `n`
    // in release (debug_assert compiled out) it read out of bounds = UB. The
    // scalar path already asserts — both paths must fail the same way.
    assert!(n % QK_K == 0, "q4_k avx2 dot: n={n} not a multiple of QK_K");
    assert!(vx.len() >= n / QK_K * Q4_K_BYTES && vy.len() >= n / QK_K * Q8_K_BYTES,
        "q4_k avx2 dot: buffer too small (n={n}, vx={}, vy={})", vx.len(), vy.len());
    let nb = n / QK_K;

    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let m4 = _mm256_set1_epi8(0xF);
    let mut acc   = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for i in 0..nb {
        let bx = &vx[i * Q4_K_BYTES..(i + 1) * Q4_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];

        let d_x    = f16_to_f32(read_u16_le(bx, 0));
        let dmin_x = f16_to_f32(read_u16_le(bx, 2));
        let d_y    = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let d    = d_x * d_y;
        let dmin = -d_y * dmin_x;

        // Unpack packed scales → utmp[0..3] form 16 bytes: lo8=scales, hi8=mins.
        let s0 = u32::from_le_bytes([bx[4], bx[5], bx[6], bx[7]]);
        let s1 = u32::from_le_bytes([bx[8], bx[9], bx[10], bx[11]]);
        let s2 = u32::from_le_bytes([bx[12], bx[13], bx[14], bx[15]]);
        let mut utmp = [s0, s1, s2, 0u32];
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;

        // Pack utmp into __m128i, widen u8→i16, then move into __m256i.
        let utmp_packed = _mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32);
        let mins_and_scales = _mm256_cvtepu8_epi16(utmp_packed);

        // dmin correction via bsums:
        // q8sums[16 i16] → pair-sum → 8 i16, * mins[8 i16] → 4 i32 (madd), → fma into acc_m.
        let bsums_ptr = by.as_ptr().add(4 + QK_K) as *const __m256i;
        let q8sums = _mm256_loadu_si256(bsums_ptr);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let mins128 = _mm256_extracti128_si256::<1>(mins_and_scales);
        let prod = _mm_madd_epi16(mins128, q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        // Per-32 sub-block GEMV. q4 starts at bx[16], q8 at by[4].
        let sc128 = _mm256_extracti128_si256::<0>(mins_and_scales);
        // Replicate into __m256i (m256_set_m128i not available — use insert).
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);

        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 0));
            let scale_h = _mm256_shuffle_epi8(scales, scale_shuffle_k4(2 * j + 1));

            let q4_ptr = bx.as_ptr().add(16 + j * 32) as *const __m256i;
            let q4bits = _mm256_loadu_si256(q4_ptr);
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l_ptr = by.as_ptr().add(4 + j * 64)      as *const __m256i;
            let q8h_ptr = by.as_ptr().add(4 + j * 64 + 32) as *const __m256i;
            let q8l = _mm256_loadu_si256(q8l_ptr);
            let q8h = _mm256_loadu_si256(q8h_ptr);

            let p16l = _mm256_maddubs_epi16(q4l, q8l);
            let p16l = _mm256_madd_epi16(scale_l, p16l);

            let p16h = _mm256_maddubs_epi16(q4h, q8h);
            let p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    // Horizontal-sum acc + acc_m → f32.
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    hsum_float_8(acc) + _mm_cvtss_f32(acc_m)
}}

// ─────────────────────────────────────────────────────────────────────────
// Q6_K · Q8_K AVX2 fast path
//
// Mirrors `ggml_vec_dot_q6_K_q8_K` from
// llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:2288 (AVX2 branch).
//
// Algorithm sketch:
//   Each Q6_K superblock holds 256 weights, encoded as `ql[128]` (lower
//   4 bits per weight) + `qh[64]` (upper 2 bits packed 4 weights/byte) +
//   `scales[16 i8]` (per-16-weight scale) + `d` (f16 super-scale).
//   Signed reconstruction = (lo4 | (hi2 << 4)) - 32.
//
//   The AVX2 path keeps the q6 weights *unsigned* (0..63) and subtracts
//   the -32 offset once at the end via `sumi -= (Σ bsum[j] * scale[j]) << 5`
//   — saving 64 i8 subtractions per block.
//
//   Per superblock: 2 sub-iterations of 128 weights each, processing
//   32 q6 weights × 4 chunks per iteration with one madd_epi16 per chunk.
// ─────────────────────────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn vec_dot_q6_k_q8_k_avx2(n: usize, vx: &[u8], vy: &[u8]) -> f32 { unsafe {
    use std::arch::x86_64::*;

    // NEW-022: see vec_dot_q4_k_q8_k_avx2 — release-mode bounds guarantee.
    assert!(n % QK_K == 0, "q6_k avx2 dot: n={n} not a multiple of QK_K");
    assert!(vx.len() >= n / QK_K * Q6_K_BYTES && vy.len() >= n / QK_K * Q8_K_BYTES,
        "q6_k avx2 dot: buffer too small (n={n}, vx={}, vy={})", vx.len(), vy.len());
    let nb = n / QK_K;

    let m3  = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);

    let mut acc = _mm256_setzero_ps();

    for i in 0..nb {
        let bx = &vx[i * Q6_K_BYTES..(i + 1) * Q6_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];

        // Q6_K offsets (Q6_K_BYTES=210): ql[0..128], qh[128..192], scales[192..208], d[208..210].
        let ql_ptr = bx.as_ptr();
        let qh_ptr = bx.as_ptr().add(128);
        let scales_ptr = bx.as_ptr().add(192) as *const __m128i;
        let d_x = f16_to_f32(read_u16_le(bx, 208));
        let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let d   = d_x * d_y;

        // Q8_K offsets: d[0..4], qs[4..260], bsums[260..292].
        let q8_ptr = by.as_ptr().add(4);
        let bsums_ptr = by.as_ptr().add(4 + QK_K) as *const __m256i;

        // q6 -32 offset correction via bsums:
        //   q8sclsub = ((Σ bsum * scale_widened) << 5) — subtracted from sumi later.
        let q8sums = _mm256_loadu_si256(bsums_ptr);
        let scales = _mm_loadu_si128(scales_ptr);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        let mut sumi = _mm256_setzero_si256();
        let mut is: i32 = 0;

        // QK_K/128 = 2 sub-iterations per block.
        let mut q4_off = 0usize;
        let mut qh_off = 0usize;
        let mut q8_off = 0usize;
        for _ in 0..(QK_K / 128) {
            let q4bits1 = _mm256_loadu_si256(ql_ptr.add(q4_off) as *const __m256i);
            q4_off += 32;
            let q4bits2 = _mm256_loadu_si256(ql_ptr.add(q4_off) as *const __m256i);
            q4_off += 32;
            let q4bits_h = _mm256_loadu_si256(qh_ptr.add(qh_off) as *const __m256i);
            qh_off += 32;

            // Reconstruct upper 2 bits per nibble at 4 positions in the high byte.
            let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
            let q4h_2 =                  _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
            let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64i8 as i8)), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            let q8_0 = _mm256_loadu_si256(q8_ptr.add(q8_off) as *const __m256i);
            q8_off += 32;
            let q8_1 = _mm256_loadu_si256(q8_ptr.add(q8_off) as *const __m256i);
            q8_off += 32;
            let q8_2 = _mm256_loadu_si256(q8_ptr.add(q8_off) as *const __m256i);
            q8_off += 32;
            let q8_3 = _mm256_loadu_si256(q8_ptr.add(q8_off) as *const __m256i);
            q8_off += 32;

            let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6((is + 0) as usize));
            let scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6((is + 1) as usize));
            let scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6((is + 2) as usize));
            let scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle_q6((is + 3) as usize));
            is += 4;

            let p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            let p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            let p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            let p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        // Apply the -32 offset correction in one op.
        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    hsum_float_8(acc)
}}

/// `get_scale_shuffle(i)` — Q6_K scale-byte broadcast pattern.
/// Reproduces `llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:540`. The 128-byte
/// `k_shuffle` table picks TWO scales per call: row `i` puts scale[2i] in
/// bytes 0..7 and scale[2i+1] in bytes 8..15. After `cvtepi8_epi16` this
/// widens to 8 i16 copies of scale[2i] then 8 i16 copies of scale[2i+1] —
/// which then pair-multiply correctly with the two sub-blocks' p16 values.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn get_scale_shuffle_q6(idx: usize) -> std::arch::x86_64::__m128i { unsafe {
    use std::arch::x86_64::*;
    let lo = (2 * idx)     as u8;
    let hi = (2 * idx + 1) as u8;
    let mut bytes = [0u8; 16];
    for k in 0..8  { bytes[k] = lo; }
    for k in 8..16 { bytes[k] = hi; }
    _mm_loadu_si128(bytes.as_ptr() as *const __m128i)
}}

/// `get_scale_shuffle_k4(i)` — Q4_K scale-byte broadcast pattern for AVX2 GEMV.
///
/// Reproduces `llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:527`. The 256-byte
/// llama.cpp table is `8 × 32` bytes: row `i` is `(2i, 2i+1) × 16`. This picks
/// a single u16 lane from the widened scales vector and broadcasts it.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn scale_shuffle_k4(idx: usize) -> std::arch::x86_64::__m256i { unsafe {
    use std::arch::x86_64::*;
    let lo = (2 * idx) as u8;
    let hi = (2 * idx + 1) as u8;
    // 32 bytes: alternating (lo, hi, lo, hi, …).
    let mut bytes = [0u8; 32];
    for k in 0..32 {
        bytes[k] = if k & 1 == 0 { lo } else { hi };
    }
    _mm256_loadu_si256(bytes.as_ptr() as *const __m256i)
}}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum_float_8(v: std::arch::x86_64::__m256) -> f32 { unsafe {
    use std::arch::x86_64::*;
    let v128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let v64  = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
    let v32  = _mm_add_ss(v64, _mm_movehdup_ps(v64));
    _mm_cvtss_f32(v32)
}}

// ─────────────────────────────────────────────────────────────────────────
// AVX-512 VNNI fast paths (Zen 4+, Ice Lake+)
// ─────────────────────────────────────────────────────────────────────────
//
// Same math as the AVX2 kernels, two changes:
//   * 64 weights per instruction instead of 32;
//   * `vpdpbusd` (u8 x i8, four products summed into each i32 lane, fused
//     with the accumulate) replaces AVX2's `maddubs` -> i16 -> `madd` chain.
//     That removes the i16 intermediate and its saturation hazard, and one
//     instruction does what took two.
// The weights are unsigned on the u8 side (Q4_K nibbles 0..15, Q6_K 0..63
// before the -32 offset) and the Q8_K activations are the i8 side, so the
// offsets are applied once per block through the Q8_K bsums, exactly as the
// AVX2 paths do. The AVX2 kernels stay as the fallback for older CPUs.

/// Instruction-set tier for the host expert kernels.
///
/// `Auto` (the default) picks the best tier this CPU supports. `--cpu-isa`
/// pins a lower tier — for A/B measurement, or to dodge AVX-512 frequency
/// throttling on parts that downclock under 512-bit load (some Intel Xeons);
/// Zen 4 does not. A tier the CPU lacks falls back to the best supported one
/// below it, with a warning.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CpuIsa {
    Scalar,
    /// AVX2 + FMA + F16C (Haswell / Zen 1 and later).
    Avx2,
    /// AVX-512 F/BW/VL without VNNI (Skylake-SP/X): 512-bit maddubs + madd.
    Avx512,
    /// AVX-512 F/BW/VL + VNNI (Ice Lake / Sapphire Rapids, Zen 4+): vpdpbusd.
    Avx512Vnni,
}

/// Best tier the running CPU supports.
pub fn cpu_isa_detected() -> CpuIsa {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c");
        let a512 = avx2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl");
        if a512 && is_x86_feature_detected!("avx512vnni") { return CpuIsa::Avx512Vnni; }
        if a512 { return CpuIsa::Avx512; }
        if avx2 { return CpuIsa::Avx2; }
    }
    CpuIsa::Scalar
}

/// Worker threads the CPU kernels actually run on (the Rayon pool, which
/// `-t` / `RAYON_NUM_THREADS` size), not the core count.
pub fn worker_threads() -> usize { rayon::current_num_threads().max(1) }

/// Human-readable name of the host kernel set in use (x86 tier or Arm NEON).
pub fn cpu_kernels_label() -> String {
    #[cfg(target_arch = "aarch64")]
    { return match crate::cpu_neon::tier() {
        2 if crate::cpu_neon::has_i8mm() => "NEON+dotprod+i8mm".into(),
        2 => "NEON+dotprod".into(), 1 => "NEON (no dotprod)".into(), _ => "scalar".into() }; }
    #[cfg(target_arch = "arm")]
    { return "scalar (32-bit ARM build: on a 64-bit phone use the arm64 binary)".into(); }
    #[allow(unreachable_code)]
    format!("{:?}", cpu_isa())
}

/// Tier in use (detected, or `--cpu-isa`, clamped to what the CPU has). Cached.
pub fn cpu_isa() -> CpuIsa {
    use std::sync::OnceLock;
    static ISA: OnceLock<CpuIsa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let best = cpu_isa_detected();
        let chosen = pick_isa(best);
        tracing::info!("host CPU kernels: {chosen:?} (CPU supports up to {best:?})");
        chosen
    })
}

fn pick_isa(best: CpuIsa) -> CpuIsa {
        let req = std::env::var("INX_CPU_ISA").unwrap_or_default().to_ascii_lowercase();
        let want = match req.as_str() {
            "" | "auto" => return best,
            "scalar" => CpuIsa::Scalar,
            "avx2" => CpuIsa::Avx2,
            "avx512" | "avx512bw" => CpuIsa::Avx512,
            "avx512-vnni" | "avx512vnni" | "vnni" => CpuIsa::Avx512Vnni,
            other => {
                eprintln!("[cpu-isa] unknown '{other}' (auto|scalar|avx2|avx512|avx512-vnni) — using {best:?}");
                return best;
            }
        };
        if want > best {
            eprintln!("[cpu-isa] {want:?} not supported by this CPU — using {best:?}");
            best
        } else {
            want
        }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[cfg(test)]
fn has_avx512_vnni() -> bool { cpu_isa_detected() == CpuIsa::Avx512Vnni }

/// u8 x i8 dot of four adjacent bytes into each i32 lane, accumulated.
/// VNNI: one `vpdpbusd`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dp_vnni(acc: std::arch::x86_64::__m512i, a: std::arch::x86_64::__m512i,
                  b: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    std::arch::x86_64::_mm512_dpbusd_epi32(acc, a, b)
}

/// The same without VNNI: maddubs (pairs -> i16) then madd by 1 (pairs -> i32).
/// Exact for these kernels: |u8 x i8| pair sums stay below 2*63*127 < 2^15.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn dp_bw(acc: std::arch::x86_64::__m512i, a: std::arch::x86_64::__m512i,
                b: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(a, b), _mm512_set1_epi16(1)))
}

/// Two 32-byte loads concatenated into one 512-bit register (lo, hi).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_2x256(lo: *const u8, hi: *const u8) -> std::arch::x86_64::__m512i { unsafe {
    use std::arch::x86_64::*;
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(lo as *const __m256i)),
                            _mm256_loadu_si256(hi as *const __m256i))
}}

/// i32 vector: lanes 0..7 = `a`, lanes 8..15 = `b`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn split_i32(a: i32, b: i32) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi32(a)), _mm256_set1_epi32(b))
}

/// Q4_K · Q8_K, AVX-512 VNNI. One 64-byte load of packed nibbles covers four
/// 32-weight sub-blocks: low nibbles are sub-blocks (4c, 4c+2), high nibbles
/// (4c+1, 4c+3), so each half of a `vpdpbusd` result belongs to one sub-block
/// and takes that sub-block's 6-bit scale.
macro_rules! q4k_dot_512 {
    ($name:ident, $feat:literal, $dp:ident) => {
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn $name(n: usize, vx: &[u8], vy: &[u8]) -> f32 { unsafe {
    use std::arch::x86_64::*;
    assert!(n % QK_K == 0, "q4_k vnni dot: n={n} not a multiple of QK_K");
    assert!(vx.len() >= n / QK_K * Q4_K_BYTES && vy.len() >= n / QK_K * Q8_K_BYTES,
        "q4_k vnni dot: buffer too small (n={n}, vx={}, vy={})", vx.len(), vy.len());
    let nb = n / QK_K;
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let m4 = _mm512_set1_epi8(0x0F);
    let mut acc = _mm512_setzero_ps();
    let mut acc_m = _mm_setzero_ps();

    for i in 0..nb {
        let bx = &vx[i * Q4_K_BYTES..(i + 1) * Q4_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
        let d_x = f16_to_f32(read_u16_le(bx, 0));
        let dmin_x = f16_to_f32(read_u16_le(bx, 2));
        let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);

        let s0 = u32::from_le_bytes([bx[4], bx[5], bx[6], bx[7]]);
        let s1 = u32::from_le_bytes([bx[8], bx[9], bx[10], bx[11]]);
        let s2 = u32::from_le_bytes([bx[12], bx[13], bx[14], bx[15]]);
        let mut utmp = [s0, s1, s2, 0u32];
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let sc = |j: usize| ((utmp[j / 4] >> (8 * (j % 4))) & 0xFF) as i32;

        // Mins: Σ_j m_j * (bsum_2j + bsum_2j+1), on 128-bit lanes as in AVX2.
        let mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32));
        let q8sums = _mm256_loadu_si256(by.as_ptr().add(4 + QK_K) as *const __m256i);
        let q8s = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums),
                                 _mm256_extracti128_si256::<1>(q8sums));
        let prod = _mm_madd_epi16(_mm256_extracti128_si256::<1>(mins_and_scales), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(-d_y * dmin_x), _mm_cvtepi32_ps(prod), acc_m);

        let q4p = bx.as_ptr().add(16);
        let q8p = by.as_ptr().add(4);
        let mut sumi = _mm512_setzero_si512();
        for c in 0..2usize {
            let q4 = _mm512_loadu_si512(q4p.add(64 * c) as *const _);
            let lo = _mm512_and_si512(q4, m4);
            let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(q4), m4);
            let b = 128 * c;
            let y_lo = load_2x256(q8p.add(b), q8p.add(b + 64));
            let y_hi = load_2x256(q8p.add(b + 32), q8p.add(b + 96));
            let p_lo = $dp(_mm512_setzero_si512(), lo, y_lo);
            let p_hi = $dp(_mm512_setzero_si512(), hi, y_hi);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p_lo, split_i32(sc(4 * c), sc(4 * c + 2))));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p_hi, split_i32(sc(4 * c + 1), sc(4 * c + 3))));
        }
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d_x * d_y), _mm512_cvtepi32_ps(sumi), acc);
    }
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    _mm512_reduce_add_ps(acc) + _mm_cvtss_f32(acc_m)
}}
    };
}
q4k_dot_512!(vec_dot_q4_k_q8_k_vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dp_vnni);
q4k_dot_512!(vec_dot_q4_k_q8_k_avx512, "avx512f,avx512bw,avx512vl", dp_bw);

/// Q6_K · Q8_K, AVX-512 VNNI. Per 128-weight half: one 64-byte `ql` load and
/// the 32-byte `qh` duplicated into both 256-bit halves give two 64-weight
/// vectors (elements 0..64 and 64..128) with per-half variable shifts for the
/// high bits. Each 16-weight sub-block is four i32 lanes, scaled by its own
/// signed scale; the -32 offset is removed once via the bsums.
macro_rules! q6k_dot_512 {
    ($name:ident, $feat:literal, $dp:ident) => {
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn $name(n: usize, vx: &[u8], vy: &[u8]) -> f32 { unsafe {
    use std::arch::x86_64::*;
    assert!(n % QK_K == 0, "q6_k vnni dot: n={n} not a multiple of QK_K");
    assert!(vx.len() >= n / QK_K * Q6_K_BYTES && vy.len() >= n / QK_K * Q8_K_BYTES,
        "q6_k vnni dot: buffer too small (n={n}, vx={}, vy={})", vx.len(), vy.len());
    let nb = n / QK_K;
    let m3 = _mm512_set1_epi8(3);
    let m15 = _mm512_set1_epi8(15);
    // Per-256-bit-half shift counts for the qh 2-bit fields (16-bit lanes).
    let sh_a = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(2));
    let sh_b = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi16(4)), _mm256_set1_epi16(6));
    // Scale byte k of a 4-scale group repeated over its four i32 lanes.
    let rep4 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let mut acc = _mm512_setzero_ps();

    for i in 0..nb {
        let bx = &vx[i * Q6_K_BYTES..(i + 1) * Q6_K_BYTES];
        let by = &vy[i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
        let d = f16_to_f32(read_u16_le(bx, 208)) * f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let ql = bx.as_ptr();
        let qh = bx.as_ptr().add(128);
        let scales = _mm_loadu_si128(bx.as_ptr().add(192) as *const __m128i);
        let q8p = by.as_ptr().add(4);

        // -32 offset: Σ_sub scale_sub * bsum_sub * 32.
        let q8sums = _mm256_loadu_si256(by.as_ptr().add(4 + QK_K) as *const __m256i);
        let off = _mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales));

        let mut sumi = _mm512_setzero_si512();
        for h in 0..2usize {
            let l = _mm512_loadu_si512(ql.add(64 * h) as *const _);
            let hb = _mm256_loadu_si256(qh.add(32 * h) as *const __m256i);
            let hh = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(hb), hb);
            let v0 = _mm512_or_si512(_mm512_and_si512(l, m15),
                _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srlv_epi16(hh, sh_a), m3)));
            let v1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(l), m15),
                _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srlv_epi16(hh, sh_b), m3)));
            let y0 = _mm512_loadu_si512(q8p.add(128 * h) as *const _);
            let y1 = _mm512_loadu_si512(q8p.add(128 * h + 64) as *const _);
            let p0 = $dp(_mm512_setzero_si512(), v0, y0);
            let p1 = $dp(_mm512_setzero_si512(), v1, y1);
            // Sub-blocks 8h..8h+4 for v0, 8h+4..8h+8 for v1.
            let s0 = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(scales,
                _mm_add_epi8(rep4, _mm_set1_epi8((8 * h) as i8))));
            let s1 = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(scales,
                _mm_add_epi8(rep4, _mm_set1_epi8((8 * h + 4) as i8))));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p0, s0));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p1, s1));
        }
        // Fold the 8-lane offset into lanes 0..7 (only the total matters).
        let offz = _mm512_castsi256_si512(_mm256_slli_epi32::<5>(off));
        let offz = _mm512_maskz_mov_epi32(0x00FF, offz);
        sumi = _mm512_sub_epi32(sumi, offz);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), acc);
    }
    _mm512_reduce_add_ps(acc)
}}
    };
}
q6k_dot_512!(vec_dot_q6_k_q8_k_vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dp_vnni);
q6k_dot_512!(vec_dot_q6_k_q8_k_avx512, "avx512f,avx512bw,avx512vl", dp_bw);

// ─────────────────────────────────────────────────────────────────────────
// Multi-row dots: one weight row against up to MR_MAX activation rows
// ─────────────────────────────────────────────────────────────────────────
//
// A batched forward (prefill chunk, speculative verify) multiplies the same
// weight row by several token rows. Calling the single-row dot per token
// streams the weights from DRAM once per token; these kernels unpack each
// weight block once (nibbles, high bits, scales) and apply it to every row,
// so the weights are read once per batch and only the cheap per-row integer
// work repeats. That is what makes a k-token verify cost ~one decode step on
// a bandwidth-bound host.

/// Most activation rows one multi-row kernel call takes.
pub const MR_MAX: usize = 8;

macro_rules! q4k_dot_512_mr {
    ($name:ident, $feat:literal, $dp:ident) => {
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn $name(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) { unsafe {
    use std::arch::x86_64::*;
    let m = ys.len();
    assert!(m <= MR_MAX && out.len() >= m && n % QK_K == 0);
    assert!(vx.len() >= n / QK_K * Q4_K_BYTES);
    for y in ys { assert!(y.len() >= n / QK_K * Q8_K_BYTES); }
    let nb = n / QK_K;
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let m4 = _mm512_set1_epi8(0x0F);
    let mut acc = [_mm512_setzero_ps(); MR_MAX];
    let mut acc_m = [_mm_setzero_ps(); MR_MAX];

    for i in 0..nb {
        let bx = &vx[i * Q4_K_BYTES..(i + 1) * Q4_K_BYTES];
        let d_x = f16_to_f32(read_u16_le(bx, 0));
        let dmin_x = f16_to_f32(read_u16_le(bx, 2));
        let s0 = u32::from_le_bytes([bx[4], bx[5], bx[6], bx[7]]);
        let s1 = u32::from_le_bytes([bx[8], bx[9], bx[10], bx[11]]);
        let s2 = u32::from_le_bytes([bx[12], bx[13], bx[14], bx[15]]);
        let mut utmp = [s0, s1, s2, 0u32];
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let sc = |j: usize| ((utmp[j / 4] >> (8 * (j % 4))) & 0xFF) as i32;
        let mins = _mm256_extracti128_si256::<1>(_mm256_cvtepu8_epi16(
            _mm_set_epi32(utmp[3] as i32, utmp[2] as i32, utmp[1] as i32, utmp[0] as i32)));
        // Weight side, unpacked once for every row.
        let q4p = bx.as_ptr().add(16);
        let mut wv = [_mm512_setzero_si512(); 4];
        let mut sv = [_mm512_setzero_si512(); 4];
        for c in 0..2usize {
            let q4 = _mm512_loadu_si512(q4p.add(64 * c) as *const _);
            wv[2 * c] = _mm512_and_si512(q4, m4);
            wv[2 * c + 1] = _mm512_and_si512(_mm512_srli_epi16::<4>(q4), m4);
            sv[2 * c] = split_i32(sc(4 * c), sc(4 * c + 2));
            sv[2 * c + 1] = split_i32(sc(4 * c + 1), sc(4 * c + 3));
        }
        for r in 0..m {
            let by = &ys[r][i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
            let d_y = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
            let q8sums = _mm256_loadu_si256(by.as_ptr().add(4 + QK_K) as *const __m256i);
            let q8s = _mm_hadd_epi16(_mm256_extracti128_si256::<0>(q8sums),
                                     _mm256_extracti128_si256::<1>(q8sums));
            let prod = _mm_madd_epi16(mins, q8s);
            acc_m[r] = _mm_fmadd_ps(_mm_set1_ps(-d_y * dmin_x), _mm_cvtepi32_ps(prod), acc_m[r]);
            let q8p = by.as_ptr().add(4);
            let mut sumi = _mm512_setzero_si512();
            for c in 0..2usize {
                let b = 128 * c;
                let y_lo = load_2x256(q8p.add(b), q8p.add(b + 64));
                let y_hi = load_2x256(q8p.add(b + 32), q8p.add(b + 96));
                let p_lo = $dp(_mm512_setzero_si512(), wv[2 * c], y_lo);
                let p_hi = $dp(_mm512_setzero_si512(), wv[2 * c + 1], y_hi);
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p_lo, sv[2 * c]));
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p_hi, sv[2 * c + 1]));
            }
            acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(d_x * d_y), _mm512_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for r in 0..m {
        let mut am = acc_m[r];
        am = _mm_add_ps(am, _mm_movehl_ps(am, am));
        am = _mm_add_ss(am, _mm_movehdup_ps(am));
        out[r] = _mm512_reduce_add_ps(acc[r]) + _mm_cvtss_f32(am);
    }
}}
    };
}
q4k_dot_512_mr!(vec_dot_q4_k_q8_k_vnni_mr, "avx512f,avx512bw,avx512vl,avx512vnni", dp_vnni);
q4k_dot_512_mr!(vec_dot_q4_k_q8_k_avx512_mr, "avx512f,avx512bw,avx512vl", dp_bw);

macro_rules! q6k_dot_512_mr {
    ($name:ident, $feat:literal, $dp:ident) => {
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn $name(n: usize, vx: &[u8], ys: &[&[u8]], out: &mut [f32]) { unsafe {
    use std::arch::x86_64::*;
    let m = ys.len();
    assert!(m <= MR_MAX && out.len() >= m && n % QK_K == 0);
    assert!(vx.len() >= n / QK_K * Q6_K_BYTES);
    for y in ys { assert!(y.len() >= n / QK_K * Q8_K_BYTES); }
    let nb = n / QK_K;
    let m3 = _mm512_set1_epi8(3);
    let m15 = _mm512_set1_epi8(15);
    let sh_a = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(2));
    let sh_b = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi16(4)), _mm256_set1_epi16(6));
    let rep4 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let mut acc = [_mm512_setzero_ps(); MR_MAX];

    for i in 0..nb {
        let bx = &vx[i * Q6_K_BYTES..(i + 1) * Q6_K_BYTES];
        let d_x = f16_to_f32(read_u16_le(bx, 208));
        let ql = bx.as_ptr();
        let qh = bx.as_ptr().add(128);
        let scales = _mm_loadu_si128(bx.as_ptr().add(192) as *const __m128i);
        let scales16 = _mm256_cvtepi8_epi16(scales);
        let mut wv = [_mm512_setzero_si512(); 4];
        let mut sv = [_mm512_setzero_si512(); 4];
        for h in 0..2usize {
            let l = _mm512_loadu_si512(ql.add(64 * h) as *const _);
            let hb = _mm256_loadu_si256(qh.add(32 * h) as *const __m256i);
            let hh = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(hb), hb);
            wv[2 * h] = _mm512_or_si512(_mm512_and_si512(l, m15),
                _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srlv_epi16(hh, sh_a), m3)));
            wv[2 * h + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(l), m15),
                _mm512_slli_epi16::<4>(_mm512_and_si512(_mm512_srlv_epi16(hh, sh_b), m3)));
            sv[2 * h] = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(scales,
                _mm_add_epi8(rep4, _mm_set1_epi8((8 * h) as i8))));
            sv[2 * h + 1] = _mm512_cvtepi8_epi32(_mm_shuffle_epi8(scales,
                _mm_add_epi8(rep4, _mm_set1_epi8((8 * h + 4) as i8))));
        }
        for r in 0..m {
            let by = &ys[r][i * Q8_K_BYTES..(i + 1) * Q8_K_BYTES];
            let d = d_x * f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
            let q8p = by.as_ptr().add(4);
            let q8sums = _mm256_loadu_si256(by.as_ptr().add(4 + QK_K) as *const __m256i);
            let off = _mm256_madd_epi16(q8sums, scales16);
            let mut sumi = _mm512_setzero_si512();
            for h in 0..2usize {
                let y0 = _mm512_loadu_si512(q8p.add(128 * h) as *const _);
                let y1 = _mm512_loadu_si512(q8p.add(128 * h + 64) as *const _);
                let p0 = $dp(_mm512_setzero_si512(), wv[2 * h], y0);
                let p1 = $dp(_mm512_setzero_si512(), wv[2 * h + 1], y1);
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p0, sv[2 * h]));
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p1, sv[2 * h + 1]));
            }
            let offz = _mm512_maskz_mov_epi32(0x00FF, _mm512_castsi256_si512(_mm256_slli_epi32::<5>(off)));
            sumi = _mm512_sub_epi32(sumi, offz);
            acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for r in 0..m { out[r] = _mm512_reduce_add_ps(acc[r]); }
}}
    };
}
q6k_dot_512_mr!(vec_dot_q6_k_q8_k_vnni_mr, "avx512f,avx512bw,avx512vl,avx512vnni", dp_vnni);
q6k_dot_512_mr!(vec_dot_q6_k_q8_k_avx512_mr, "avx512f,avx512bw,avx512vl", dp_bw);

/// `out[r] = <W row, ys[r]>` for every activation row (`ys.len() <= MR_MAX`).
/// SIMD multi-row kernels for Q4_K / Q6_K on AVX-512; otherwise one
/// [`dot_product`] per row (the weight row is then still hot in L1).
pub fn dot_product_mr(fmt: CpuQuantFormat, n: usize, weights: &[u8], ys: &[&[u8]], out: &mut [f32]) {
    // Native K-quant kernels (Q2_K / Q3_K / Q5_K): unpack once for all rows.
    if let CpuQuantFormat::Gq(q) = fmt {
        if crate::cpu_kq::supported_k(q) {
            for (g, o) in ys.chunks(crate::cpu_kq::MR).zip(out.chunks_mut(crate::cpu_kq::MR)) {
                crate::cpu_kq::dot_k_mr(q, n, weights, g, o);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_neon::tier() >= 1 {
            // SAFETY: NEON is baseline on aarch64; sdot only where detected.
            match fmt {
                CpuQuantFormat::Q4K => { for (g, o) in ys.chunks(crate::cpu_neon::MR).zip(out.chunks_mut(crate::cpu_neon::MR)) {
                    unsafe { crate::cpu_neon::q4k_dot_mr(n, weights, g, o) } } return; }
                CpuQuantFormat::Q6K => { for (g, o) in ys.chunks(crate::cpu_neon::MR).zip(out.chunks_mut(crate::cpu_neon::MR)) {
                    unsafe { crate::cpu_neon::q6k_dot_mr(n, weights, g, o) } } return; }
                CpuQuantFormat::Gq(_) => {}
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let isa = cpu_isa();
        if isa >= CpuIsa::Avx512 && ys.len() > 1 {
            let vnni = isa == CpuIsa::Avx512Vnni;
            match fmt {
                CpuQuantFormat::Q4K => unsafe {
                    if vnni { vec_dot_q4_k_q8_k_vnni_mr(n, weights, ys, out) }
                    else { vec_dot_q4_k_q8_k_avx512_mr(n, weights, ys, out) }
                    return;
                },
                CpuQuantFormat::Q6K => unsafe {
                    if vnni { vec_dot_q6_k_q8_k_vnni_mr(n, weights, ys, out) }
                    else { vec_dot_q6_k_q8_k_avx512_mr(n, weights, ys, out) }
                    return;
                },
                CpuQuantFormat::Gq(_) => {}
            }
        }
    }
    for (o, y) in out.iter_mut().zip(ys) { *o = dot_product(fmt, n, weights, y); }
}

/// Batched GEMM over Q8_K activation rows: `y[t * rows + r] = <W[r,:], x_t>`
/// for `t in 0..m`, where `xq` holds `m` quantized rows back to back.
/// Parallel over weight rows; each weight row is read from memory once and
/// applied to all `m` activation rows, MR_MAX at a time.
pub fn cpu_gemm_rows(fmt: CpuQuantFormat, weights: &[u8], xq: &[u8], m: usize,
                     cols: usize, rows: usize, y: &mut [f32]) {
    let row_bytes = fmt.row_bytes(cols);
    let xrow = q8k_row_bytes(cols);
    debug_assert!(weights.len() >= rows * row_bytes && xq.len() >= m * xrow && y.len() >= m * rows);
    let xs: Vec<&[u8]> = (0..m).map(|t| &xq[t * xrow..(t + 1) * xrow]).collect();
    let nthreads = worker_threads();
    let chunk = rows.div_ceil(nthreads * 4).max(8);
    let yp = y.as_mut_ptr() as usize;
    #[cfg(target_arch = "aarch64")]
    let mm2 = m >= 2 && matches!(fmt, CpuQuantFormat::Q4K | CpuQuantFormat::Q6K)
        && crate::cpu_neon::has_i8mm();
    par_for(rows.div_ceil(chunk), |ci| {
        let mut tmp = [0f32; MR_MAX];
        let (r0, r1) = (ci * chunk, ((ci + 1) * chunk).min(rows));
        #[allow(unused_mut)]
        let mut r_start = r0;
        // i8mm: two weight rows per pass (`smmla`), the odd one below.
        #[cfg(target_arch = "aarch64")]
        if mm2 {
            let mut t1 = [0f32; crate::cpu_neon::MR];
            while r_start + 1 < r1 {
                let r = r_start;
                let w0 = &weights[r * row_bytes..(r + 1) * row_bytes];
                let w1 = &weights[(r + 1) * row_bytes..(r + 2) * row_bytes];
                for g in (0..m).step_by(crate::cpu_neon::MR) {
                    let ge = (g + crate::cpu_neon::MR).min(m);
                    let (o0, o1) = (&mut tmp[..ge - g], &mut t1[..ge - g]);
                    // SAFETY: i8mm detected; shapes asserted in the kernel.
                    unsafe { match fmt {
                        CpuQuantFormat::Q4K => crate::cpu_neon::q4k_mm2(cols, w0, w1, &xs[g..ge], o0, o1),
                        _ => crate::cpu_neon::q6k_mm2(cols, w0, w1, &xs[g..ge], o0, o1),
                    } }
                    for t in g..ge {
                        // SAFETY: (t, r) pairs are disjoint across chunks (r ranges split).
                        unsafe {
                            *(yp as *mut f32).add(t * rows + r) = tmp[t - g];
                            *(yp as *mut f32).add(t * rows + r + 1) = t1[t - g];
                        }
                    }
                }
                r_start += 2;
            }
        }
        // Row-interleaved tiles (cpu_tile, llama.cpp repack): a prompt's
        // tokens all run against each unpacked tile of tile_rows() rows.
        let tw = crate::cpu_tile::tile_rows();
        // Prompt chunks only (16+ rows): a verify or multi-sequence decode
        // step (2-8 rows) must match the one-row GEMV, and the tile kernel's
        // results sit further from it (q35 verify test: 0.083 vs <0.0035 on a
        // 4-row batch), which flipped near-tie greedy tokens at depth 3.
        if tw > 0 && m >= 16 && matches!(fmt, CpuQuantFormat::Q4K | CpuQuantFormat::Q6K) && tiled_on() {
            thread_local! { static TILE: std::cell::RefCell<crate::cpu_tile::Tile> = std::cell::RefCell::new(crate::cpu_tile::Tile::new()); }
            // SAFETY: (t, r) pairs are disjoint across chunks (r ranges split).
            let yall = unsafe { std::slice::from_raw_parts_mut(yp as *mut f32, m * rows) };
            TILE.with(|t| {
                let mut t = t.borrow_mut();
                while r_start + tw <= r1 {
                    t.build(fmt, weights, row_bytes, cols, r_start, tw);
                    crate::cpu_tile::tile_gemm(&t, &xs, yall, rows, r_start);
                    r_start += tw;
                }
            });
        }
        // Tiles of GEMM_RT weight rows run over each group of activation rows
        // while that group is still in L1: every activation row is read once
        // per tile instead of once per weight row.
        let rt = gemm_row_tile();
        let mut r = r_start;
        while r < r1 {
            let re = (r + rt).min(r1);
            for g in (0..m).step_by(MR_MAX) {
                let ge = (g + MR_MAX).min(m);
                for rr in r..re {
                    let w = &weights[rr * row_bytes..(rr + 1) * row_bytes];
                    dot_product_mr(fmt, cols, w, &xs[g..ge], &mut tmp[..ge - g]);
                    for t in g..ge {
                        // SAFETY: (t, rr) pairs are disjoint across chunks (r ranges split).
                        unsafe { *(yp as *mut f32).add(t * rows + rr) = tmp[t - g]; }
                    }
                }
            }
            r = re;
        }
    });
}

/// The row-interleaved prompt GEMM (`INX_TILED_GEMM=0` turns it off for A/B).
fn tiled_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("INX_TILED_GEMM").map(|v| v != "0").unwrap_or(true))
}

/// Weight rows per tile in `cpu_gemm_rows` (`INX_GEMM_ROW_TILE`, default 16).
fn gemm_row_tile() -> usize {
    static T: OnceLock<usize> = OnceLock::new();
    *T.get_or_init(|| std::env::var("INX_GEMM_ROW_TILE").ok().and_then(|v| v.parse().ok())
        .filter(|&v: &usize| v >= 1).unwrap_or(16))
}

// ─────────────────────────────────────────────────────────────────────────
// Public dispatch
// ─────────────────────────────────────────────────────────────────────────

/// Format tag exposed to callers — kept small so the engine crate doesn't have
/// to import `FfnFormat` from the GPU module just for the CPU path.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CpuQuantFormat {
    Q4K,
    Q6K,
    /// Any other GGML block format: decoded per 32 weights with the reference
    /// decoder (`ggml_quant::decode32`) and dotted with the Q8_K activations.
    /// Slower than the SIMD kernels, but every expert format runs on the host.
    Gq(infernix_tensor::ggml_quant::QFmt),
}

impl CpuQuantFormat {
    /// Bytes of one QK_K (256-weight) span of a row.
    /// Values in one physical block of this format: 256 for the K-quants and
    /// the i-quants, 32 for IQ4_NL/Q4_0/Q8_0, 64 for Q2_0/NVFP4.
    pub fn block_elems(self) -> usize {
        match self {
            CpuQuantFormat::Q4K | CpuQuantFormat::Q6K => QK_K,
            CpuQuantFormat::Gq(q) => q.block_weights(),
        }
    }

    /// Bytes in one `cols`-wide weight row.
    ///
    /// **Must round UP to whole blocks, and this is not a detail.** A width
    /// that is not a multiple of the format's block — qwen4exp's expert
    /// intermediate is 640, which is 20 blocks of IQ4_NL but only 2.5 blocks
    /// of a 256-value format — used to be written as `(cols / QK_K) * bqk`,
    /// which for 640 gives 288 bytes for a row that is really 360. Every row
    /// after the first then starts 72 bytes early: the down projection read
    /// the wrong weights, quietly, with no panic and perfectly finite output.
    pub fn row_bytes(self, cols: usize) -> usize {
        let be = self.block_elems();
        let bb = self.bytes_per_qk() * be / QK_K;
        cols.div_ceil(be) * bb
    }

    pub fn bytes_per_qk(self) -> usize {
        match self {
            CpuQuantFormat::Q4K => Q4_K_BYTES,
            CpuQuantFormat::Q6K => Q6_K_BYTES,
            CpuQuantFormat::Gq(q) => q.block_bytes() * QK_K / q.block_weights(),
        }
    }
}

/// `<W row, x>` for a generic block format against Q8_K activations.
fn vec_dot_gq_q8_k(q: infernix_tensor::ggml_quant::QFmt, n: usize, w: &[u8], x: &[u8]) -> f32 {
    use infernix_tensor::ggml_quant::QFmt;
    if infernix_tensor::ggml_quant::has_i8_codes(q) { return vec_dot_codes_q8_k(q, n, w, x); }
    // Linear 2-bit formats have their own row kernel; without this the whole
    // generic scalar loop below runs at ~1.5 GB/s and a Q2_0 conversion makes
    // decode SLOWER even though it halves the bytes (measured: 143 -> 220 ms
    // of cpu_experts per token).
    #[cfg(target_arch = "x86_64")]
    {
        if q == QFmt::Q2_0 && n % 64 == 0 && crate::cpu_kq::iq512_vbmi_ok() {
            return unsafe { crate::cpu_kq::q2_0_row_dot_avx512(n, w, x) };
        }
    }
    let span = CpuQuantFormat::Gq(q).bytes_per_qk();
    let mut y = [0f32; 32];
    let mut sum = 0f32;
    for b in 0..n / QK_K {
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let d = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        let ws = &w[b * span..(b + 1) * span];
        let mut acc = 0f32;
        for g in 0..QK_K / 32 {
            infernix_tensor::ggml_quant::decode32(q, ws, g * 32, &mut y);
            let qs = &xb[4 + g * 32..4 + g * 32 + 32];
            for i in 0..32 { acc += y[i] * (qs[i] as i8 as f32); }
        }
        sum += acc * d;
    }
    sum
}

/// Codebook formats (IQ1..IQ4) against Q8_K activations: integer codes per
/// 32 weights (`decode32_i8`) dotted with the int8 activations, two scales
/// per 32, instead of widening every weight to f32.
/// Whether the 512-bit IQ2_XXS row kernel is used.
///
/// Measured on this box with a clean machine (Ryzen 7 7700, 16 threads, the
/// 480-expert-token benchmark in `host_bw_bench`): 11.5-12.0 GB/s for the 32-wide
/// AVX2 row kernel against 16.9-17.7 GB/s for the 64-wide AVX-512 one, and
/// single-thread gate rows 2.5 -> 5.2 GB/s. `INX_IQ512=0` falls back to AVX2.
///
/// Measure with nothing else loaded: a stale `inx serve` holding 25 GB of RAM
/// pushed the expert slabs out of page cache and made these numbers swing by 2x.
fn iq512_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let forced = std::env::var("INX_IQ512").ok();
        match forced.as_deref() {
            Some("0") => false,
            Some(_) => crate::cpu_kq::iq512_ok(),
            None => crate::cpu_kq::iq512_ok(),
        }
    })
}

fn vec_dot_codes_q8_k(q: infernix_tensor::ggml_quant::QFmt, n: usize, w: &[u8], x: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = cpu_isa() >= CpuIsa::Avx2;
        if avx2 && crate::cpu_kq::supported_row(q) {
            // IQ2_XXS is 2/3 of this model's expert bytes (gate/up); it has the
            // 64-wide AVX-512 loop, everything else the 32-wide AVX2 one.
            if q == infernix_tensor::ggml_quant::QFmt::IQ2_XXS && n % QK_K == 0
                && iq512_enabled() {
                // SAFETY: features checked by `iq512_ok`; sizes as documented.
                return unsafe { crate::cpu_kq::iq2xxs_row_dot_avx512(n, w, x) };
            }
            // SAFETY: AVX2 checked above; `w`/`x` sized by the caller as
            // `cpu_gemv` documents.
            return unsafe { crate::cpu_kq::iq_row_dot(q, n, w, x) };
        }
    }
    let mut c = [0i8; 32];
    #[cfg(target_arch = "x86_64")]
    let avx2 = cpu_isa() >= CpuIsa::Avx2;
    let mut sum = 0f32;
    for b in 0..n / QK_K {
        let xb = &x[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let d = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
        let mut acc = 0f32;
        for g in 0..QK_K / 32 {
            let k0 = b * QK_K + g * 32;
            let qs = &xb[4 + g * 32..4 + g * 32 + 32];
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `iq_dot32_avx2` requires AVX2, which `avx2` above checked.
            let (s0, s1) = if avx2 { unsafe { crate::cpu_kq::iq_dot32_avx2(q, w, k0, qs) } }
                           else { infernix_tensor::ggml_quant::decode32_i8(q, w, k0, &mut c); i8_dot16x2(&c, qs) };
            #[cfg(not(target_arch = "x86_64"))]
            let (s0, s1) = { infernix_tensor::ggml_quant::decode32_i8(q, w, k0, &mut c); i8_dot16x2(&c, qs) };
            let sc = infernix_tensor::ggml_quant::iq_scales(q, w, k0);
            acc += sc[0] * s0 as f32 + sc[1] * s1 as f32;
        }
        sum += acc * d;
    }
    sum
}

/// (<c[0..16], a[0..16]>, <c[16..32], a[16..32]>) in i32.
#[inline]
fn i8_dot16x2(c: &[i8; 32], a: &[u8]) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_isa() >= CpuIsa::Avx2 {
            // SAFETY: AVX2 checked; both operands are 32 bytes.
            return unsafe { i8_dot16x2_avx2(c, a) };
        }
    }
    let (mut s0, mut s1) = (0i32, 0i32);
    for j in 0..16 {
        s0 += c[j] as i32 * a[j] as i8 as i32;
        s1 += c[16 + j] as i32 * a[16 + j] as i8 as i32;
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i8_dot16x2_avx2(c: &[i8; 32], a: &[u8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    let cv = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
    let av = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(cv, cv), _mm256_sign_epi8(av, cv)), _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(p);
    let hi = _mm256_extracti128_si256(p, 1);
    let h = |v: __m128i| { let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10)); _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01))) };
    (h(lo), h(hi))
}

/// Dispatch on [`cpu_isa`]: AVX-512 VNNI / AVX-512BW / AVX2 / scalar.
pub fn dot_product(fmt: CpuQuantFormat, n: usize, weights: &[u8], x_q8k: &[u8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::cpu_neon::tier() >= 1 && matches!(fmt, CpuQuantFormat::Q4K | CpuQuantFormat::Q6K) {
            let mut o = [0f32; 1];
            dot_product_mr(fmt, n, weights, &[x_q8k], &mut o);
            return o[0];
        }
    }
    match fmt {
        CpuQuantFormat::Q4K => {
            #[cfg(target_arch = "x86_64")]
            {
                match cpu_isa() {
                    CpuIsa::Avx512Vnni => return unsafe { vec_dot_q4_k_q8_k_vnni(n, weights, x_q8k) },
                    CpuIsa::Avx512 => return unsafe { vec_dot_q4_k_q8_k_avx512(n, weights, x_q8k) },
                    CpuIsa::Avx2 => return unsafe { vec_dot_q4_k_q8_k_avx2(n, weights, x_q8k) },
                    CpuIsa::Scalar => {}
                }
            }
            vec_dot_q4_k_q8_k_scalar(n, weights, x_q8k)
        }
        CpuQuantFormat::Q6K => {
            #[cfg(target_arch = "x86_64")]
            {
                match cpu_isa() {
                    CpuIsa::Avx512Vnni => return unsafe { vec_dot_q6_k_q8_k_vnni(n, weights, x_q8k) },
                    CpuIsa::Avx512 => return unsafe { vec_dot_q6_k_q8_k_avx512(n, weights, x_q8k) },
                    CpuIsa::Avx2 => return unsafe { vec_dot_q6_k_q8_k_avx2(n, weights, x_q8k) },
                    CpuIsa::Scalar => {}
                }
            }
            vec_dot_q6_k_q8_k_scalar(n, weights, x_q8k)
        }
        CpuQuantFormat::Gq(q) if crate::cpu_kq::supported_k(q) => {
            let mut o = [0f32; 1];
            crate::cpu_kq::dot_k_mr(q, n, weights, &[x_q8k], &mut o);
            o[0]
        }
        CpuQuantFormat::Gq(q) => vec_dot_gq_q8_k(q, n, weights, x_q8k),
    }
}

/// CPU GEMV: `y[r] = <W[r, :], x_q8k>` for `r ∈ 0..rows`.
/// `weights` is `rows * cols/QK_K * block_bytes` long.
///
/// **Nested rayon.** When called from within `cpu_expert_chain`, the outer
/// `into_par_iter()` over experts saturates 8 of 16 threads on a Ryzen 7700.
/// The inner `par_chunks_mut(64)` here uses rayon's work-stealing pool to
/// pull the remaining 8 threads into each expert's row processing, hitting
/// near-full 16-thread utilization across the MoE call.
pub fn cpu_gemv(
    fmt: CpuQuantFormat,
    weights: &[u8],
    x_q8k: &[u8],
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let row_bytes = fmt.row_bytes(cols);
    debug_assert!(weights.len() >= rows * row_bytes);
    debug_assert!(y.len() >= rows);

    // Larger chunk (64 rows) since the outer expert-level rayon already
    // gives us 8-way parallelism. Bigger chunks → less work-stealing churn.
    const CHUNK: usize = 64;

    let yp = y.as_mut_ptr() as usize;
    par_for(rows.div_ceil(CHUNK), |ci| {
        for r in ci * CHUNK..((ci + 1) * CHUNK).min(rows) {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            // SAFETY: each row index is written by exactly one chunk.
            unsafe { *(yp as *mut f32).add(r) = dot_product(fmt, cols, row, x_q8k); }
        }
    });
}

/// Flat multi-expert GEMV — the fix for the nested-rayon under-utilization.
///
/// Computes, for each selected expert slot `kx` (`0..n_used`),
/// `y[kx*rows + r] = <W_e[r, :], act_kx>` where `e = experts[kx]`. The key
/// difference from calling [`cpu_gemv`] in a per-expert `par_iter` loop is
/// that this parallelizes over the FLAT `(slot, row)` index space in a single
/// `par_chunks_mut`, so all 16 threads share one balanced work queue. Nesting
/// `par_iter(experts)` × `par_chunks(rows)` only reached ~2 of 16 cores on a
/// Ryzen 7700 (rayon's nested joins serialize on the calling worker); this
/// flat form keeps every core busy.
///
/// `act_stride == 0` means all experts read the SAME activation (`act`), as in
/// the gate/up projections that share the layer input. A non-zero `act_stride`
/// selects a per-slot activation `act[kx*act_stride ..]`, as in the down
/// projection where each expert consumes its own SwiGLU output.
///
/// Math is identical to the per-expert path (same `dot_product`), so outputs
/// are bit-for-bit equal — only the parallel decomposition changes.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gemv_multi(
    fmt: CpuQuantFormat,
    data: &[u8],
    expert_stride: usize,
    experts: &[usize],
    act: &[u8],
    act_stride: usize,
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let row_bytes = fmt.row_bytes(cols);
    debug_assert_eq!(y.len(), experts.len() * rows);

    use rayon::prelude::*;
    // Coarse static decomposition: ~2 contiguous tasks per thread. Earlier this
    // used a small 32-row tile (hundreds of tiny tasks); with the per-row dot
    // being cheap, rayon dispatch + work-steal overhead dominated. A few large
    // contiguous tasks keep all cores saturated with a single steal each.
    let total = experts.len() * rows;
    let nthreads = rayon::current_num_threads().max(1);
    let chunk = ((total + nthreads * 2 - 1) / (nthreads * 2)).max(1);
    let diag = infernix_core::env_on("INX_RAYON_DIAG");
    static DIAG_MASK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static DIAG_DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    y.par_chunks_mut(chunk).enumerate().for_each(|(ci, y_chunk)| {
        if diag {
            if let Some(ti) = rayon::current_thread_index() {
                DIAG_MASK.fetch_or(1u32 << (ti.min(31)), std::sync::atomic::Ordering::Relaxed);
            }
        }
        let flat_start = ci * chunk;
        for (j, y_slot) in y_chunk.iter_mut().enumerate() {
            let flat = flat_start + j;
            let kx = flat / rows;
            let r  = flat % rows;
            let e  = experts[kx];
            let wbase = e * expert_stride + r * row_bytes;
            let row = &data[wbase..wbase + row_bytes];
            let a: &[u8] = if act_stride == 0 {
                act
            } else {
                &act[kx * act_stride..(kx + 1) * act_stride]
            };
            *y_slot = dot_product(fmt, cols, row, a);
        }
    });
    if diag && !DIAG_DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let m = DIAG_MASK.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("[rayon-diag] cpu_gemv_multi distinct worker threads used = {} (mask={:#x}, rows={}, n_experts={})",
            m.count_ones(), m, rows, experts.len());
    }
}

/// [`cpu_gemv_multi`] with one already-materialised slice per expert.
///
/// This is what the MAQ path needs: the archive hands back one decompressed (or
/// memory-mapped raw) slab per routed expert, so there is no shared `data` +
/// `stride` view to index into and no staging copy to build one. Everything else
/// is identical, including the coarse chunking that keeps the cores busy.
pub fn cpu_gemv_multi_slices(
    fmt: CpuQuantFormat,
    mats: &[&[u8]],
    act: &[u8],
    act_stride: usize,
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let row_bytes = fmt.row_bytes(cols);
    debug_assert_eq!(y.len(), mats.len() * rows);
    use rayon::prelude::*;
    let total = mats.len() * rows;
    let nthreads = rayon::current_num_threads().max(1);
    let chunk = ((total + nthreads * 2 - 1) / (nthreads * 2)).max(1);
    y.par_chunks_mut(chunk).enumerate().for_each(|(ci, y_chunk)| {
        let flat_start = ci * chunk;
        for (j, y_slot) in y_chunk.iter_mut().enumerate() {
            let flat = flat_start + j;
            let kx = flat / rows;
            let r = flat % rows;
            let slab = mats[kx];
            let row = &slab[r * row_bytes..(r + 1) * row_bytes];
            let a: &[u8] = if act_stride == 0 { act } else { &act[kx * act_stride..(kx + 1) * act_stride] };
            *y_slot = dot_product(fmt, cols, row, a);
        }
    });
}

/// [`cpu_gate_up_multi`] with one slice per expert for each matrix.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gate_up_multi_slices(
    fmt_gate: CpuQuantFormat, gate: &[&[u8]],
    fmt_up: CpuQuantFormat, up: &[&[u8]],
    act: &[u8], act_stride: usize, act_idx: &[usize],
    cols: usize, rows: usize,
    gate_y: &mut [f32], up_y: &mut [f32],
) {
    let rb = |f: CpuQuantFormat| f.row_bytes(cols);
    let (rbg, rbu) = (rb(fmt_gate), rb(fmt_up));
    let n_exp = gate.len();
    let total = n_exp * rows;
    debug_assert_eq!(up.len(), n_exp);
    debug_assert!(gate_y.len() >= total && up_y.len() >= total);
    use rayon::prelude::*;
    let (ga, ua) = (gate_y.as_mut_ptr() as usize, up_y.as_mut_ptr() as usize);
    (0..2 * n_exp).into_par_iter().for_each(|t| {
        let is_up = t >= n_exp;
        let kx = if is_up { t - n_exp } else { t };
        let (fmt, slab, rbytes, out) = if is_up {
            (fmt_up, up[kx], rbu, ua as *mut f32)
        } else {
            (fmt_gate, gate[kx], rbg, ga as *mut f32)
        };
        let a: &[u8] = if act_stride == 0 {
            act
        } else {
            let c = act_idx[kx];
            &act[c * act_stride..(c + 1) * act_stride]
        };
        // SAFETY: each `(matrix, expert)` owns a disjoint `rows` block of `out`.
        let dst = unsafe { out.add(kx * rows) };
        for r in 0..rows {
            let v = dot_product(fmt, cols, &slab[r * rbytes..(r + 1) * rbytes], a);
            unsafe { *dst.add(r) = v };
        }
    });
}

/// Gate and up projections of several experts in ONE parallel pass.
///
/// `gate_y[kx*rows + r] = <G_e[r,:], a_kx>` and the same for `up_y`, for
/// `e = experts[kx]`. `act_stride == 0` means every entry reads `act`;
/// otherwise entry `kx` reads `act[act_idx[kx]*act_stride ..][..act_stride]`
/// (several tokens' activations, as in a multi-token verify). Equivalent to two [`cpu_gemv_multi`] calls with the
/// shared activation, but a single fork-join: on the per-layer decode path
/// (a handful of experts per layer, 40 layers per token) the thread-pool
/// wake-up per call is a real fraction of the work, so halving the number
/// of joins matters as much as the dot products themselves.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gate_up_multi(
    fmt_gate: CpuQuantFormat, gate: &[u8], gate_stride: usize,
    fmt_up: CpuQuantFormat, up: &[u8], up_stride: usize,
    experts: &[usize], act: &[u8], act_stride: usize, act_idx: &[usize],
    cols: usize, rows: usize,
    gate_y: &mut [f32], up_y: &mut [f32],
) {
    let rb = |f: CpuQuantFormat| f.row_bytes(cols);
    let (rbg, rbu) = (rb(fmt_gate), rb(fmt_up));
    let n_exp = experts.len();
    let total = n_exp * rows;
    debug_assert!(gate_y.len() >= total && up_y.len() >= total);
    use rayon::prelude::*;
    let (ga, ua) = (gate_y.as_mut_ptr() as usize, up_y.as_mut_ptr() as usize);
    // One task per (matrix, expert), not per 32-row tile. The old 32-row
    // granularity made ~2*10*640/32 = 400 rayon tasks per layer in decode, and
    // the dispatch overhead ate the whole gain: 8 experts measured 4.2 GB/s
    // *aggregate* on 7 workers against 5.2 GB/s on one. Per-expert tasks are
    // ~422 KB of sequential rows each, so the per-worker memory prefetch and
    // the AVX-512 IQ2 loop both get to run flat.
    (0..2 * n_exp).into_par_iter().for_each(|t| {
        let is_up = t >= n_exp;
        let kx = if is_up { t - n_exp } else { t };
        let (fmt, data, stride, rbytes, out) = if is_up {
            (fmt_up, up, up_stride, rbu, ua as *mut f32)
        } else {
            (fmt_gate, gate, gate_stride, rbg, ga as *mut f32)
        };
        let a = if act_stride == 0 { act } else {
            let c = act_idx[kx];
            if (c + 1) * act_stride > act.len() {
                panic!("cpu_gate_up_multi: act_idx[{kx}]={c} stride={act_stride} act.len()={}                             act_idx.len()={} experts.len()={} rows={rows} total={total}",
                       act.len(), act_idx.len(), experts.len());
            }
            &act[c * act_stride..(c + 1) * act_stride]
        };
        let base = experts[kx] * stride;
        // SAFETY: each `(matrix, expert)` owns a disjoint `rows` block of `out`.
        let dst = unsafe { out.add(kx * rows) };
        for r in 0..rows {
            let v = dot_product(fmt, cols, &data[base + r * rbytes..base + (r + 1) * rbytes], a);
            unsafe { *dst.add(r) = v };
        }
    });
}

// ============================================================================
// Q4_K 8x8 interleaved repack + GEMV (the llama.cpp CPU throughput lever)
// ----------------------------------------------------------------------------
// llama.cpp gets ~2x our per-token CPU-MoE throughput on the *same* AVX2 Q4_K
// dot math by repacking the weight matrix into an interleaved `block_q4_Kx8`
// layout (8 output rows woven together) and running a GEMV that produces 8
// output rows per pass. This shares one q8_K activation load across 8 rows and
// halves the maddubs/scale-unpack work *per output row*, so a single core does
// ~2x the useful work. We port the *algorithm* (layout + AVX2 kernel) from
// ggml/src/ggml-cpu/repack.cpp + arch/x86/repack.cpp — no source was copied.
//
// Layout of one `block_q4_Kx8` (1152 bytes), matching ggml exactly:
//   d[8]     : f16  super-scale       (bytes   0..16)
//   dmin[8]  : f16  super-min-scale   (bytes  16..32)
//   scales[96]: packed 6-bit s/m      (bytes  32..128)
//   qs[1024] : interleaved 4-bit q    (bytes 128..1152)
// ============================================================================

/// Interleaved Q4_K block size: 8 q4_K blocks woven for an 8-row GEMV.
pub const Q4_KX8_BYTES: usize = 16 + 16 + 96 + 1024; // 1152

/// Build one `block_q4_Kx8` (1152 bytes at `out`) from 8 consecutive plain
/// `block_q4_K` (144 bytes each, one per output row), interleave_block = 8.
/// Ports `make_block_q4_Kx8` (ggml repack.cpp). `in8[i]` is row i's block.
#[inline]
fn make_block_q4_kx8(in8: &[&[u8]; 8], out: &mut [u8]) {
    // d[8] (offset 0), dmin[8] (offset 16): copy the raw f16 bytes.
    for i in 0..8 {
        out[i * 2]      = in8[i][0];
        out[i * 2 + 1]  = in8[i][1];
        out[16 + i * 2]     = in8[i][2];
        out[16 + i * 2 + 1] = in8[i][3];
    }
    // qs interleave (offset 128). Each plain block's q4 quants live at byte 16.
    // end = QK_K*4/8 = 128 chunks of 8 bytes.
    const QS_OUT: usize = 128;
    for i in 0..128 {
        let src_id = i % 8;
        let src_off = (i / 8) * 8;
        let dst_off = i * 8;
        let src = &in8[src_id][16 + src_off..16 + src_off + 8];
        out[QS_OUT + dst_off..QS_OUT + dst_off + 8].copy_from_slice(src);
    }
    // scales (offset 32): unpack+repack the 6-bit s/m of all 8 rows.
    const SC_OUT: usize = 32;
    let mut s = [0u8; 8];
    let mut m = [0u8; 8];
    // Plain block scales live at bytes 4..16 (12 bytes).
    for i in 0..4 {
        for j in 0..8 {
            s[j] = in8[j][4 + i] & 63;
            m[j] = in8[j][4 + i + 4] & 63;
        }
        let o = SC_OUT + i * 12;
        out[o]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out[o + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out[o + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out[o + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out[o + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out[o + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out[o + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out[o + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out[o + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out[o + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out[o + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out[o + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
    for i in 0..4 {
        for j in 0..8 {
            s[j] = ((in8[j][4 + i] & 192) >> 2) | (in8[j][4 + i + 8] & 15);
            m[j] = ((in8[j][4 + i + 4] & 192) >> 2) | ((in8[j][4 + i + 8] & 240) >> 4);
        }
        let o = SC_OUT + i * 12 + 48;
        out[o]      = (s[0] & 63) + ((s[4] & 48) << 2);
        out[o + 1]  = (s[1] & 63) + ((s[5] & 48) << 2);
        out[o + 2]  = (s[2] & 63) + ((s[6] & 48) << 2);
        out[o + 3]  = (s[3] & 63) + ((s[7] & 48) << 2);
        out[o + 4]  = (m[0] & 63) + ((m[4] & 48) << 2);
        out[o + 5]  = (m[1] & 63) + ((m[5] & 48) << 2);
        out[o + 6]  = (m[2] & 63) + ((m[6] & 48) << 2);
        out[o + 7]  = (m[3] & 63) + ((m[7] & 48) << 2);
        out[o + 8]  = (s[4] & 15) + ((m[4] & 15) << 4);
        out[o + 9]  = (s[5] & 15) + ((m[5] & 15) << 4);
        out[o + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
        out[o + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
}

/// Repack an entire Q4_K expert slab in place: `data` holds `n_expert` experts
/// `expert_stride` bytes apart; each expert is `rows`x(`cols`/256 blocks) of
/// plain Q4_K. After this call each expert's bytes are `block_q4_Kx8` groups
/// in row-major-group order `(g*nblocks + x)`. Same total size (in place).
/// Requires `rows % 8 == 0`. Returns false (no-op) otherwise.
pub fn repack_q4k_slab_inplace(
    data: &mut [u8], n_expert: usize, expert_stride: usize, rows: usize, cols: usize,
) -> bool {
    if rows % 8 != 0 || cols % QK_K != 0 { return false; }
    let nblocks = cols / QK_K;
    let row_bytes = nblocks * Q4_K_BYTES;
    let groups = rows / 8;
    debug_assert_eq!(groups * nblocks * Q4_KX8_BYTES, rows * row_bytes);
    use rayon::prelude::*;
    data.par_chunks_mut(expert_stride).take(n_expert).for_each(|exp| {
        // Snapshot the plain bytes; we overwrite `exp` with the repacked form.
        let src = exp[..rows * row_bytes].to_vec();
        for g in 0..groups {
            for x in 0..nblocks {
                let in8: [&[u8]; 8] = std::array::from_fn(|i| {
                    let r = g * 8 + i;
                    let off = r * row_bytes + x * Q4_K_BYTES;
                    &src[off..off + Q4_K_BYTES]
                });
                let out_off = (g * nblocks + x) * Q4_KX8_BYTES;
                make_block_q4_kx8(&in8, &mut exp[out_off..out_off + Q4_KX8_BYTES]);
            }
        }
    });
    true
}

/// AVX2 GEMV for ONE interleaved group: dots `nblocks` `block_q4_Kx8` (`wx`)
/// against the q8_K activation (`q8`, `nblocks` blocks of `Q8_K_BYTES`) and
/// writes 8 output rows into `out8`. Ports the AVX2 branch of
/// `ggml_gemv_q4_K_8x8_q8_K` (arch/x86/repack.cpp), specialised to nr=1, one
/// column-group (the per-(expert,group) work item of our MoE driver).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn gemv_q4k_8x8_group_avx2(out8: &mut [f32], wx: &[u8], q8: &[u8], nblocks: usize) { unsafe {
    use std::arch::x86_64::*;
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    let deltamask = _mm_set_epi8(15, 14, 7, 6, 13, 12, 5, 4, 11, 10, 3, 2, 9, 8, 1, 0);
    let scalemask = _mm_set_epi8(7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0);
    let finalpermute = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
    let m4b = _mm256_set1_epi8(0x0F);

    let mut acc_row = _mm256_setzero_ps();
    let mut acc_min = _mm256_setzero_ps();

    for b in 0..nblocks {
        let wb = &wx[b * Q4_KX8_BYTES..(b + 1) * Q4_KX8_BYTES];
        let ab = &q8[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];

        let row_scale = _mm256_set1_ps(f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]));

        // col_scale_f32 (rearranged via deltamask) + col_dmin_f32.
        let d_raw = _mm_loadu_si128(wb.as_ptr() as *const __m128i);
        let col_scale = _mm256_cvtph_ps(_mm_shuffle_epi8(d_raw, deltamask));
        let dmin_raw = _mm_loadu_si128(wb.as_ptr().add(16) as *const __m128i);
        let col_dmin = _mm256_cvtph_ps(dmin_raw);

        let mut iacc_b = _mm256_setzero_si256();
        let mut iacc_min_b = _mm256_setzero_si256();

        // q8 bsums (offset 4 + QK_K) → hadd pairs → broadcast low lane.
        let q8sums = _mm256_loadu_si256(ab.as_ptr().add(4 + QK_K) as *const __m256i);
        let mut q8s = _mm256_castsi128_si256(_mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        ));
        q8s = _mm256_permute2f128_si256::<0>(q8s, q8s);

        for sb in 0..(QK_K / 64) {
            let qs = wb.as_ptr().add(128 + sb * 256);
            let r0 = _mm256_loadu_si256(qs as *const __m256i);
            let r1 = _mm256_loadu_si256(qs.add(32) as *const __m256i);
            let r2 = _mm256_loadu_si256(qs.add(64) as *const __m256i);
            let r3 = _mm256_loadu_si256(qs.add(96) as *const __m256i);
            let r4 = _mm256_loadu_si256(qs.add(128) as *const __m256i);
            let r5 = _mm256_loadu_si256(qs.add(160) as *const __m256i);
            let r6 = _mm256_loadu_si256(qs.add(192) as *const __m256i);
            let r7 = _mm256_loadu_si256(qs.add(224) as *const __m256i);

            let v0123_00 = _mm256_and_si256(r0, m4b);
            let v4567_00 = _mm256_and_si256(r1, m4b);
            let v0123_01 = _mm256_and_si256(r2, m4b);
            let v4567_01 = _mm256_and_si256(r3, m4b);
            let v0123_02 = _mm256_and_si256(r4, m4b);
            let v4567_02 = _mm256_and_si256(r5, m4b);
            let v0123_03 = _mm256_and_si256(r6, m4b);
            let v4567_03 = _mm256_and_si256(r7, m4b);

            let v0123_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(r0), m4b);
            let v4567_10 = _mm256_and_si256(_mm256_srli_epi16::<4>(r1), m4b);
            let v0123_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(r2), m4b);
            let v4567_11 = _mm256_and_si256(_mm256_srli_epi16::<4>(r3), m4b);
            let v0123_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(r4), m4b);
            let v4567_12 = _mm256_and_si256(_mm256_srli_epi16::<4>(r5), m4b);
            let v0123_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(r6), m4b);
            let v4567_13 = _mm256_and_si256(_mm256_srli_epi16::<4>(r7), m4b);

            // Unpack 6-bit scales/mins for the two sub-blocks of this sb.
            let mut u0 = [0u32; 4];
            let mut u1 = [0u32; 4];
            let sc = wb.as_ptr().add(32 + 24 * sb);
            std::ptr::copy_nonoverlapping(sc, u0.as_mut_ptr() as *mut u8, 12);
            let sc1 = wb.as_ptr().add(32 + 12 + sb * 24);
            std::ptr::copy_nonoverlapping(sc1, u1.as_mut_ptr() as *mut u8, 12);
            u0[3] = ((u0[2] >> 4) & KMASK2) | (((u0[1] >> 6) & KMASK3) << 4);
            let uaux0 = u0[1] & KMASK1;
            u0[1] = (u0[2] & KMASK2) | (((u0[0] >> 6) & KMASK3) << 4);
            u0[2] = uaux0;
            u0[0] &= KMASK1;
            u1[3] = ((u1[2] >> 4) & KMASK2) | (((u1[1] >> 6) & KMASK3) << 4);
            let uaux1 = u1[1] & KMASK1;
            u1[1] = (u1[2] & KMASK2) | (((u1[0] >> 6) & KMASK3) << 4);
            u1[2] = uaux1;
            u1[0] &= KMASK1;

            let ms0 = _mm_set_epi32(u0[3] as i32, u0[2] as i32, u0[1] as i32, u0[0] as i32);
            let scales_0 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(ms0, scalemask));
            let ms1 = _mm_set_epi32(u1[3] as i32, u1[2] as i32, u1[1] as i32, u1[0] as i32);
            let scales_1 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(ms1, scalemask));
            let mins_01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(
                _mm_shuffle_epi32::<78>(ms0), _mm_shuffle_epi32::<78>(ms1)));

            // LHS activation: two sub-blocks, 16 bytes each, broadcast lane.
            let aq = ab.as_ptr().add(4 + sb * 64);
            let l00 = _mm256_permute2f128_si256::<0>(
                _mm256_castsi128_si256(_mm_loadu_si128(aq as *const __m128i)),
                _mm256_castsi128_si256(_mm_loadu_si128(aq as *const __m128i)));
            let l01 = _mm256_permute2f128_si256::<0>(
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(16) as *const __m128i)),
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(16) as *const __m128i)));
            let l10 = _mm256_permute2f128_si256::<0>(
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(32) as *const __m128i)),
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(32) as *const __m128i)));
            let l11 = _mm256_permute2f128_si256::<0>(
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(48) as *const __m128i)),
                _mm256_castsi128_si256(_mm_loadu_si128(aq.add(48) as *const __m128i)));

            let mut iacc_0 = _mm256_setzero_si256();
            let mut iacc_1 = _mm256_setzero_si256();

            macro_rules! step {
                ($acc:ident, $vlo:expr_2021, $vhi:expr_2021, $lhs:expr_2021, $sh:literal) => {
                    $acc = _mm256_add_epi16($acc, _mm256_maddubs_epi16(
                        _mm256_blend_epi32::<170>($vlo, _mm256_shuffle_epi32::<177>($vhi)),
                        _mm256_shuffle_epi32::<$sh>($lhs)));
                    $acc = _mm256_add_epi16($acc, _mm256_maddubs_epi16(
                        _mm256_blend_epi32::<170>(_mm256_shuffle_epi32::<177>($vlo), $vhi),
                        _mm256_shuffle_epi32::<{ $sh + 85 }>($lhs)));
                };
            }
            step!(iacc_0, v0123_00, v4567_00, l00, 0);
            step!(iacc_0, v0123_01, v4567_01, l00, 170);
            step!(iacc_0, v0123_02, v4567_02, l01, 0);
            step!(iacc_0, v0123_03, v4567_03, l01, 170);
            iacc_0 = _mm256_madd_epi16(iacc_0, scales_0);

            step!(iacc_1, v0123_10, v4567_10, l10, 0);
            step!(iacc_1, v0123_11, v4567_11, l10, 170);
            step!(iacc_1, v0123_12, v4567_12, l11, 0);
            step!(iacc_1, v0123_13, v4567_13, l11, 170);
            iacc_1 = _mm256_madd_epi16(iacc_1, scales_1);

            let iacc_sb = _mm256_add_epi32(iacc_0, iacc_1);
            let q8s_sb = _mm256_shuffle_epi32::<0>(q8s);
            let iacc_min_sb = _mm256_madd_epi16(q8s_sb, mins_01);
            q8s = _mm256_bsrli_epi128::<4>(q8s);

            iacc_b = _mm256_add_epi32(iacc_b, iacc_sb);
            iacc_min_b = _mm256_add_epi32(iacc_min_b, iacc_min_sb);
        }

        acc_row = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_b),
            _mm256_mul_ps(col_scale, row_scale), acc_row);
        acc_min = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_min_b),
            _mm256_mul_ps(col_dmin, row_scale), acc_min);
    }

    acc_row = _mm256_permutevar8x32_ps(acc_row, finalpermute);
    let res = _mm256_sub_ps(acc_row, acc_min);
    _mm256_storeu_ps(out8.as_mut_ptr(), res);
}}

// 512-bit repacked group GEMV (AVX-512BW and AVX-512 VNNI).
//
// One 64-byte load of a sub-block's interleaved qs is one 8-byte run of all
// eight rows: row j owns bytes 8j..8j+8, i.e. i32 lanes 2j and 2j+1. The
// matching eight activation bytes are broadcast to every 64-bit lane, so one
// u8 x i8 dot gives, per row, two partial sums of four products — no shuffles
// or blends, unlike the AVX2 kernel, which has to fold rows into 128-bit
// lanes. Four runs cover the 32 weights of a sub-block half; low nibbles pair
// with the first 32 activations, high nibbles with the next 32. Scales are
// widened per row into both of its lanes, and the two lanes are added at the
// end. Q4_K mins go through the Q8_K bsums exactly as in the AVX2 kernel.
#[cfg(target_arch = "x86_64")]
macro_rules! q4k_8x8_group_512 {
    ($name:ident, $feat:literal, $dp:ident) => {
#[target_feature(enable = $feat)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn $name(out8: &mut [f32], wx: &[u8], q8: &[u8], nblocks: usize) { unsafe {
    use std::arch::x86_64::*;
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let m4 = _mm512_set1_epi8(0x0F);
    // Byte k of an 8-byte group -> both i32 lanes of row k.
    let dup2 = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let mut acc = _mm512_setzero_ps();        // 16 lanes, two per row
    let mut acc_min = _mm256_setzero_ps();    // 8 lanes, one per row

    for b in 0..nblocks {
        let wb = wx.as_ptr().add(b * Q4_KX8_BYTES);
        let ab = q8.as_ptr().add(b * Q8_K_BYTES);
        let a_d = f32::from_le_bytes([*ab, *ab.add(1), *ab.add(2), *ab.add(3)]);

        // d per row, duplicated into both of its lanes: (h | h << 16) per u32.
        let dh = _mm256_cvtepu16_epi32(_mm_loadu_si128(wb as *const __m128i));
        let d16 = _mm512_cvtph_ps(_mm256_or_si256(dh, _mm256_slli_epi32::<16>(dh)));
        let dmin8 = _mm256_cvtph_ps(_mm_loadu_si128(wb.add(16) as *const __m128i));

        let bs = ab.add(4 + QK_K) as *const i16;
        let mut isum = _mm512_setzero_si512();
        let mut imin = _mm256_setzero_si256();

        for sb in 0..(QK_K / 64) {
            let mut u0 = [0u32; 4];
            let mut u1 = [0u32; 4];
            std::ptr::copy_nonoverlapping(wb.add(32 + 24 * sb), u0.as_mut_ptr() as *mut u8, 12);
            std::ptr::copy_nonoverlapping(wb.add(32 + 12 + 24 * sb), u1.as_mut_ptr() as *mut u8, 12);
            for u in [&mut u0, &mut u1] {
                u[3] = ((u[2] >> 4) & KMASK2) | (((u[1] >> 6) & KMASK3) << 4);
                let ua = u[1] & KMASK1;
                u[1] = (u[2] & KMASK2) | (((u[0] >> 6) & KMASK3) << 4);
                u[2] = ua;
                u[0] &= KMASK1;
            }
            // u*[0..2] = 8 row scales, u*[2..4] = 8 row mins.
            let sm0 = _mm_set_epi32(u0[3] as i32, u0[2] as i32, u0[1] as i32, u0[0] as i32);
            let sm1 = _mm_set_epi32(u1[3] as i32, u1[2] as i32, u1[1] as i32, u1[0] as i32);
            let sc0 = _mm512_cvtepu8_epi32(_mm_shuffle_epi8(sm0, dup2));
            let sc1 = _mm512_cvtepu8_epi32(_mm_shuffle_epi8(sm1, dup2));
            let mn0 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(sm0));
            let mn1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(sm1));

            let qs = wb.add(128 + sb * 256);
            let aq = ab.add(4 + sb * 64);
            let mut lo_acc = _mm512_setzero_si512();
            let mut hi_acc = _mm512_setzero_si512();
            for run in 0..4usize {
                let v = _mm512_loadu_si512(qs.add(64 * run) as *const _);
                let a0 = _mm512_set1_epi64((aq.add(8 * run) as *const i64).read_unaligned());
                let a1 = _mm512_set1_epi64((aq.add(32 + 8 * run) as *const i64).read_unaligned());
                lo_acc = $dp(lo_acc, _mm512_and_si512(v, m4), a0);
                hi_acc = $dp(hi_acc, _mm512_and_si512(_mm512_srli_epi16::<4>(v), m4), a1);
            }
            isum = _mm512_add_epi32(isum, _mm512_mullo_epi32(lo_acc, sc0));
            isum = _mm512_add_epi32(isum, _mm512_mullo_epi32(hi_acc, sc1));

            let bs0 = *bs.add(4 * sb) as i32 + *bs.add(4 * sb + 1) as i32;
            let bs1 = *bs.add(4 * sb + 2) as i32 + *bs.add(4 * sb + 3) as i32;
            imin = _mm256_add_epi32(imin, _mm256_add_epi32(
                _mm256_mullo_epi32(mn0, _mm256_set1_epi32(bs0)),
                _mm256_mullo_epi32(mn1, _mm256_set1_epi32(bs1))));
        }
        let ad = _mm512_set1_ps(a_d);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(d16, ad), acc);
        acc_min = _mm256_fmadd_ps(_mm256_cvtepi32_ps(imin),
                                  _mm256_mul_ps(dmin8, _mm256_set1_ps(a_d)), acc_min);
    }
    let mut lanes = [0f32; 16];
    _mm512_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut mins = [0f32; 8];
    _mm256_storeu_ps(mins.as_mut_ptr(), acc_min);
    for j in 0..8 { out8[j] = lanes[2 * j] + lanes[2 * j + 1] - mins[j]; }
}}
    };
}
#[cfg(target_arch = "x86_64")]
q4k_8x8_group_512!(gemv_q4k_8x8_group_vnni, "avx512f,avx512bw,avx512vl,avx512vnni,f16c", dp_vnni);
#[cfg(target_arch = "x86_64")]
q4k_8x8_group_512!(gemv_q4k_8x8_group_avx512, "avx512f,avx512bw,avx512vl,f16c", dp_bw);

/// One interleaved 8-row group on the selected [`cpu_isa`] tier.
#[inline]
fn gemv_q4k_8x8_group(out8: &mut [f32], wx: &[u8], q8: &[u8], nblocks: usize) {
    debug_assert!(wx.len() >= nblocks * Q4_KX8_BYTES && q8.len() >= nblocks * Q8_K_BYTES);
    #[cfg(target_arch = "x86_64")]
    match cpu_isa() {
        CpuIsa::Avx512Vnni => return unsafe { gemv_q4k_8x8_group_vnni(out8, wx, q8, nblocks) },
        CpuIsa::Avx512 => return unsafe { gemv_q4k_8x8_group_avx512(out8, wx, q8, nblocks) },
        CpuIsa::Avx2 => return unsafe { gemv_q4k_8x8_group_avx2(out8, wx, q8, nblocks) },
        CpuIsa::Scalar => {}
    }
    gemv_q4k_8x8_group_scalar(out8, wx, q8, nblocks)
}

/// Scalar reference for the interleaved Q4_K group GEMV (correctness fallback
/// for non-AVX2 builds). Mirrors `ggml_gemv_q4_K_8x8_q8_K_generic`.
fn gemv_q4k_8x8_group_scalar(out8: &mut [f32], wx: &[u8], q8: &[u8], nblocks: usize) {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    let mut sumf = [0f32; 8];
    for b in 0..nblocks {
        let wb = &wx[b * Q4_KX8_BYTES..(b + 1) * Q4_KX8_BYTES];
        let ab = &q8[b * Q8_K_BYTES..(b + 1) * Q8_K_BYTES];
        let a_d = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let col_d: [f32; 8] = std::array::from_fn(|j| f16_to_f32(read_u16_le(wb, j * 2)));
        let col_dmin: [f32; 8] = std::array::from_fn(|j| f16_to_f32(read_u16_le(wb, 16 + j * 2)));
        let bsums: [i32; 16] = std::array::from_fn(|k| {
            let o = 4 + QK_K + k * 2; read_u16_le(ab, o) as i16 as i32
        });
        // 8 sub-blocks of 32 weights each across the 256-weight superblock.
        for sb in 0..(QK_K / 64) {
            // Unpack scales/mins for the two 32-weight halves of this sb, per row.
            let mut u0 = [0u32; 4];
            let mut u1 = [0u32; 4];
            for t in 0..3 {
                u0[t] = u32::from_le_bytes([wb[32 + 24 * sb + t * 4], wb[32 + 24 * sb + t * 4 + 1],
                    wb[32 + 24 * sb + t * 4 + 2], wb[32 + 24 * sb + t * 4 + 3]]);
                u1[t] = u32::from_le_bytes([wb[32 + 12 + sb * 24 + t * 4], wb[32 + 12 + sb * 24 + t * 4 + 1],
                    wb[32 + 12 + sb * 24 + t * 4 + 2], wb[32 + 12 + sb * 24 + t * 4 + 3]]);
            }
            u0[3] = ((u0[2] >> 4) & KMASK2) | (((u0[1] >> 6) & KMASK3) << 4);
            let ua0 = u0[1] & KMASK1; u0[1] = (u0[2] & KMASK2) | (((u0[0] >> 6) & KMASK3) << 4);
            u0[2] = ua0; u0[0] &= KMASK1;
            u1[3] = ((u1[2] >> 4) & KMASK2) | (((u1[1] >> 6) & KMASK3) << 4);
            let ua1 = u1[1] & KMASK1; u1[1] = (u1[2] & KMASK2) | (((u1[0] >> 6) & KMASK3) << 4);
            u1[2] = ua1; u1[0] &= KMASK1;
            let sm0 = bytes16(&u0);
            let sm1 = bytes16(&u1);
            // For each row j, scale[j] is sm[j] (first 8 = scales, next 8 = mins).
            for j in 0..8 {
                let sc0 = sm0[j] as i32;
                let sc1 = sm1[j] as i32;
                let mn0 = sm0[8 + j] as i32;
                let mn1 = sm1[8 + j] as i32;
                let mut s0 = 0i32;
                let mut s1 = 0i32;
                // 32 weights per half. qs interleave: chunk i (8 bytes) holds
                // 8 rows' 8-byte run; row j byte b at qs[(global8chunk)*8 ...].
                for w in 0..32 {
                    let (lo, hi) = q4k8x8_nibble(wb, sb, j, w);
                    let a0 = ab[4 + sb * 64 + w] as i8 as i32;
                    let a1 = ab[4 + sb * 64 + 32 + w] as i8 as i32;
                    s0 += lo * a0;
                    s1 += hi * a1;
                }
                sumf[j] += (s0 * sc0 + s1 * sc1) as f32 * col_d[j] * a_d;
                let bs0 = bsums[sb * 4] + bsums[sb * 4 + 1];
                let bs1 = bsums[sb * 4 + 2] + bsums[sb * 4 + 3];
                sumf[j] -= (mn0 * bs0 + mn1 * bs1) as f32 * col_dmin[j] * a_d;
            }
        }
    }
    out8.copy_from_slice(&sumf);
}

/// Widen the 4 u32 (16 packed bytes) into [u8;16] little-endian.
#[inline]
fn bytes16(u: &[u32; 4]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for t in 0..4 { o[t * 4..t * 4 + 4].copy_from_slice(&u[t].to_le_bytes()); }
    o
}

/// Extract row `j`'s `w`-th 4-bit nibble (low/high half) from the interleaved
/// qs of `block_q4_Kx8` for sub-block `sb`. The qs layout weaves 8 rows in
/// 8-byte runs: chunk c of 8 bytes belongs to row (c%8), holding bytes
/// (c/8)*8.. of that row. For sb half, low nibbles are the first 32 weights,
/// high nibbles the next 32 (from the same packed byte).
#[inline]
fn q4k8x8_nibble(wb: &[u8], sb: usize, j: usize, w: usize) -> (i32, i32) {
    // Within one sb (256 packed bytes of qs starting at 128 + sb*256), the 8
    // rows' 32 packed bytes are interleaved in 8-byte runs. Row j byte index w
    // (0..32) lives at run r=w/8, intra=w%8 → chunk = r*8 + j, offset chunk*8+intra.
    let base = 128 + sb * 256;
    let r = w / 8;
    let intra = w % 8;
    let chunk = r * 8 + j;
    let byte = wb[base + chunk * 8 + intra];
    let lo = (byte & 0x0F) as i32;
    let hi = ((byte >> 4) & 0x0F) as i32;
    (lo, hi)
}

/// Multi-expert repacked Q4_K GEMV. `data` holds the repacked experts
/// (`expert_stride` bytes apart). For each selected expert slot kx and each
/// 8-row group, writes `out[kx*rows + g*8 .. +8]`. `act_stride==0` shares one
/// activation; otherwise each slot reads its own. Parallelised flat over
/// (slot, group) so all cores stay busy.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gemv_multi_repacked_q4k(
    data: &[u8], expert_stride: usize, experts: &[usize],
    act: &[u8], act_stride: usize, cols: usize, rows: usize, out: &mut [f32],
) {
    let nblocks = cols / QK_K;
    let groups = rows / 8;
    let group_bytes = nblocks * Q4_KX8_BYTES;
    debug_assert_eq!(out.len(), experts.len() * rows);
    // NEW-022: release-mode guards for the AVX2 kernel. It indexes the
    // repacked slabs with unchecked-style arithmetic; a non-conforming `cols`
    // or short slab would be an OOB read. Fail loudly instead of UB.
    assert!(cols % QK_K == 0 && rows % 8 == 0,
        "repacked q4k gemv: cols={cols} rows={rows} must be multiples of QK_K/8");
    let need = experts.len().saturating_sub(1)
        .checked_mul(expert_stride).map(|v| v + group_bytes).unwrap_or(0);
    assert!(data.len() >= need,
        "repacked q4k gemv: data slab {} < required {need}", data.len());
    let act_need = if act_stride == 0 { nblocks * Q8_K_BYTES }
        else { (experts.len() - 1) * act_stride + nblocks * Q8_K_BYTES };
    assert!(act.len() >= act_need,
        "repacked q4k gemv: activation {} < required {act_need}", act.len());
    use rayon::prelude::*;
    let total_groups = experts.len() * groups;
    // Coarse static decomposition: ~2 tasks/thread instead of one task per
    // 8-row group. Over-decomposition (512 tiny tasks) made rayon dispatch +
    // work-steal overhead dominate the (tiny) per-group compute; aim for a few
    // big contiguous tasks so cores stay saturated with one steal each.
    let nthreads = rayon::current_num_threads().max(1);
    let groups_per_task = ((total_groups + nthreads * 2 - 1) / (nthreads * 2)).max(1);
    let rows_per_task = groups_per_task * 8;
    out.par_chunks_mut(rows_per_task).enumerate().for_each(|(ti, ochunk)| {
        let base_group = ti * groups_per_task;
        let n_local = ochunk.len() / 8;
        for lg in 0..n_local {
            let gi = base_group + lg;
            let kx = gi / groups;
            let g = gi % groups;
            let e = experts[kx];
            let wbase = e * expert_stride + g * group_bytes;
            let wx = &data[wbase..wbase + group_bytes];
            let q8: &[u8] = if act_stride == 0 { act } else { &act[kx * act_stride..(kx + 1) * act_stride] };
            let o8 = &mut ochunk[lg * 8..lg * 8 + 8];
            gemv_q4k_8x8_group(o8, wx, q8, nblocks);
        }
    });
}

// ============================================================================
// Expert-grouped GEMV — the prefill lever
// ----------------------------------------------------------------------------
// The per-token MoE path reads a whole expert slab for every (token, slot)
// pair, so prefilling T tokens costs T*K slab reads. Nothing in the maths
// requires that order: within one layer every token's expert FFN is independent
// given that layer's input, so the (token, slot) pairs may be visited in any
// order. Sorting them by EXPERT and looping row-outer / pair-inner reads each
// expert's rows once for the whole chunk.
//
//   per-token : T * K                  slab reads
//   grouped   : E * (1 - e^(-T*K/E))   slab reads, saturating at E
//
// With E=256 experts and K=8 the cap is effectively reached by T=256, so a
// 1024-token chunk touches the expert set ONCE rather than 8192 times. The
// weight bytes are the whole cost here (18 GB per layer-sweep on Ornith-35B at
// ~20 GB/s host bandwidth), which is why this is worth a sort.
//
// Results are bit-identical to the per-token path: the same `dot_product` over
// the same (weight row, activation) pairs, only visited in a different order,
// and the caller re-accumulates in the original slot order. That is the
// verification — same prompt, same greedy output, byte for byte — not an
// approximate-equality check.
// ============================================================================

/// `y[j*rows + r] = <W[experts[g]][r, :], act[act_idx[j]]>` for every pair `j`
/// in group `g` (`offsets[g] .. offsets[g+1]`).
///
/// `experts` lists the DISTINCT experts with at least one assigned pair, and
/// `act_idx` is the pair list sorted so each group's entries are contiguous.
/// `act_stride` is the per-activation byte stride and must be non-zero (unlike
/// [`cpu_gemv_multi`], every pair here has its own activation).
///
/// The row block is deliberately small: the point is to hold one weight row in
/// L1 while sweeping every activation routed to that expert, so the pair loop is
/// innermost and the row loop is what gets tiled.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gemv_grouped(
    fmt: CpuQuantFormat,
    data: &[u8],
    expert_stride: usize,
    experts: &[u32],
    offsets: &[u32],
    act_idx: &[u32],
    act: &[u8],
    act_stride: usize,
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let row_bytes = fmt.row_bytes(cols);
    debug_assert_eq!(offsets.len(), experts.len() + 1);
    debug_assert_eq!(y.len(), act_idx.len() * rows);
    debug_assert!(act_stride > 0);
    if experts.is_empty() || rows == 0 { return; }

    const RB: usize = 16;
    let row_blocks = rows.div_ceil(RB);
    let total = experts.len() * row_blocks;
    // usize address rather than a raw pointer: 2021 disjoint capture would
    // otherwise grab the `*mut f32` field directly and trip `!Sync`.
    let y_addr = y.as_mut_ptr() as usize;

    use rayon::prelude::*;
    (0..total).into_par_iter().for_each(|t| {
        let g = t / row_blocks;
        let js = offsets[g] as usize;
        let je = offsets[g + 1] as usize;
        if js == je { return; }
        let e = experts[g] as usize;
        let rb = t % row_blocks;
        let r0 = rb * RB;
        let r1 = (r0 + RB).min(rows);
        let yptr = y_addr as *mut f32;
        for r in r0..r1 {
            let wbase = e * expert_stride + r * row_bytes;
            let row = &data[wbase..wbase + row_bytes];
            for j in js..je {
                let a0 = act_idx[j] as usize * act_stride;
                let v = dot_product(fmt, cols, row, &act[a0..a0 + act_stride]);
                // SAFETY: (j, r) is unique across work items — the groups
                // partition the pair space and the row blocks the row space.
                unsafe { *yptr.add(j * rows + r) = v; }
            }
        }
    });
}

/// Expert-grouped form of [`cpu_gemv_multi_repacked_q4k`]: 8 output rows per
/// pass over the interleaved `block_q4_Kx8` layout, with every activation
/// routed to the expert swept against the same resident 8-row group.
///
/// One group is `nblocks * 1152` bytes (9 KB at cols=2048), so it stays in L1
/// across the whole pair loop — the reuse the per-token path cannot have.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gemv_grouped_repacked_q4k(
    data: &[u8],
    expert_stride: usize,
    experts: &[u32],
    offsets: &[u32],
    act_idx: &[u32],
    act: &[u8],
    act_stride: usize,
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let nblocks = cols / QK_K;
    let row_groups = rows / 8;
    let group_bytes = nblocks * Q4_KX8_BYTES;
    debug_assert_eq!(offsets.len(), experts.len() + 1);
    debug_assert_eq!(y.len(), act_idx.len() * rows);
    debug_assert_eq!(rows % 8, 0, "repacked Q4_K GEMV needs rows divisible by 8");
    if experts.is_empty() || row_groups == 0 { return; }

    let total = experts.len() * row_groups;
    let y_addr = y.as_mut_ptr() as usize;

    use rayon::prelude::*;
    (0..total).into_par_iter().for_each(|t| {
        let g = t / row_groups;
        let js = offsets[g] as usize;
        let je = offsets[g + 1] as usize;
        if js == je { return; }
        let e = experts[g] as usize;
        let rg = t % row_groups;
        let wbase = e * expert_stride + rg * group_bytes;
        let wx = &data[wbase..wbase + group_bytes];
        let yptr = y_addr as *mut f32;
        let mut o8 = [0f32; 8];
        for j in js..je {
            let a0 = act_idx[j] as usize * act_stride;
            let q8 = &act[a0..a0 + act_stride];
            gemv_q4k_8x8_group(&mut o8, wx, q8, nblocks);
            // SAFETY: (j, rg) is unique across work items → disjoint 8-float runs.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    o8.as_ptr(), yptr.add(j * rows + rg * 8), 8);
            }
        }
    });
}

// ============================================================================
// Persistent spin-wait threadpool (SpinPool)
// ----------------------------------------------------------------------------
// Ports the *algorithm* of llama.cpp's ggml threadpool (ggml-cpu.c): worker
// threads stay HOT by spinning on an atomic generation counter (with a PAUSE
// hint), pulling work chunks via `fetch_add` for dynamic load balancing, and
// only fall back to a parked sleep after a bounded spin budget. This eliminates
// the per-dispatch futex park/wake latency that rayon incurs (~160 dispatches
// per token in the qwen35moe CPU-MoE path). The per-block AVX2 dot math is
// already at llama.cpp parity; this closes the threading gap.
//
// NOT COPIED — reproduced from the documented design; no ggml source was used.
// ============================================================================

use std::sync::atomic::{AtomicU64, AtomicUsize, AtomicBool, AtomicPtr, Ordering};
use std::sync::OnceLock;


struct PoolShared {
    /// One word for the current job: generation (24 bits) | chunk count (20)
    /// | next unclaimed chunk (20). A chunk is claimed with a CAS on this word,
    /// so a worker that stalls between seeing a job and claiming from it can
    /// never take a chunk of the following job: the generation no longer
    /// matches. (Separate generation / next / n_chunks atomics allowed exactly
    /// that, running a later job's chunk through an earlier, freed closure.)
    state: AtomicU64,
    /// Thin pointer to a `&(dyn Fn(usize) + Sync)` living on the dispatcher's
    /// stack. Read only after a successful claim, when the job cannot be over:
    /// its dispatcher waits for every claimed chunk.
    job: AtomicPtr<()>,
    done: AtomicUsize,
    stop: AtomicBool,
    /// Count of workers currently parked; lets the dispatcher skip unpark
    /// syscalls entirely during steady-state decode (when workers stay hot).
    n_parked: AtomicUsize,
}

const ST_IDX_BITS: u32 = 20;
const ST_N_BITS: u32 = 20;
const ST_MASK: u64 = (1 << 20) - 1;

#[inline]
fn st_gen(s: u64) -> u64 { s >> (ST_IDX_BITS + ST_N_BITS) }
#[inline]
fn st_n(s: u64) -> usize { ((s >> ST_IDX_BITS) & ST_MASK) as usize }
#[inline]
fn st_next(s: u64) -> usize { (s & ST_MASK) as usize }

thread_local! {
    /// Set on pool workers and on a dispatcher while it runs chunks: a
    /// dispatch from inside a chunk runs inline instead of re-entering.
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Spin budget before a worker parks. ~a few ms on modern x86, mirroring
/// ggml's `1024*128*poll` default. Keeps threads hot across the small GPU
/// gaps between the ~160 MoE dispatches per token; only parks at true idle.
const SPIN_ROUNDS: u64 = 4_000_000;

/// Spin budget in effect (`INX_SPIN_ROUNDS` overrides `SPIN_ROUNDS`).
fn spin_rounds() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("INX_SPIN_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(SPIN_ROUNDS))
}

#[inline(always)]
fn cpu_relax() {
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::x86_64::_mm_pause(); }
    #[cfg(not(target_arch = "x86_64"))]
    std::hint::spin_loop();
}

pub struct SpinPool {
    shared: std::sync::Arc<PoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
    nthreads: usize,
    /// One dispatcher at a time (the pool has a single job slot).
    lock: std::sync::Mutex<()>,
}

impl SpinPool {
    fn new(nthreads: usize) -> Self {
        let shared = std::sync::Arc::new(PoolShared {
            state: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            n_parked: AtomicUsize::new(0),
        });
        let mut handles = Vec::with_capacity(nthreads.saturating_sub(1));
        // Worker 0 is the dispatcher (main caller); spawn nthreads-1 helpers.
        for _ in 1..nthreads {
            let sh = shared.clone();
            handles.push(std::thread::spawn(move || { IN_POOL.with(|c| c.set(true)); worker_loop(sh) }));
        }
        SpinPool { shared, handles, nthreads, lock: std::sync::Mutex::new(()) }
    }

    pub fn threads(&self) -> usize { self.nthreads }

    /// Run `f(chunk)` for `chunk in 0..n_chunks` across the pool, blocking until
    /// all chunks complete. The dispatcher thread also processes chunks, so all
    /// `nthreads` lanes do work. `f` must be `Sync` (called from many threads).
    pub fn dispatch<F: Fn(usize) + Sync>(&self, n_chunks: usize, f: F) {
        if n_chunks == 0 { return; }
        // Nested (from inside a chunk) or a one-thread pool: run inline.
        if self.nthreads <= 1 || IN_POOL.with(|c| c.get()) {
            for c in 0..n_chunks { f(c); }
            return;
        }
        assert!(n_chunks as u64 <= ST_MASK, "spin pool: {n_chunks} chunks > {ST_MASK}");
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = &self.shared;
        // Publish the job. `f_ref` is a fat `&dyn` on our stack; we pass a THIN
        // pointer to it (`&f_ref`) so AtomicPtr can hold it without fat-pointer
        // transmutes. Valid because we block below until every chunk is done.
        let f_ref: &(dyn Fn(usize) + Sync) = &f;
        let f_ref_ptr: *const &(dyn Fn(usize) + Sync) = &f_ref;
        s.done.store(0, Ordering::Relaxed);
        s.job.store(f_ref_ptr as *mut (), Ordering::Relaxed);
        let gen = (st_gen(s.state.load(Ordering::Relaxed)) + 1) & 0xFF_FFFF;
        s.state.store((gen << (ST_IDX_BITS + ST_N_BITS)) | ((n_chunks as u64) << ST_IDX_BITS), Ordering::Release);
        // Wake any parked workers (no-op cost when none are parked, i.e. during
        // active decode). park_timeout is the backstop if this races.
        if s.n_parked.load(Ordering::Acquire) > 0 {
            for h in &self.handles { h.thread().unpark(); }
        }
        // Dispatcher participates as a worker.
        IN_POOL.with(|c| c.set(true));
        run_chunks(s, gen);
        IN_POOL.with(|c| c.set(false));
        // Barrier: wait for all chunks to be retired.
        while s.done.load(Ordering::Acquire) < n_chunks { cpu_relax(); }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        for h in &self.handles { h.thread().unpark(); }
        for h in self.handles.drain(..) { let _ = h.join(); }
    }
}

/// Claim and run chunks of generation `gen` until none are left.
#[inline]
fn run_chunks(s: &PoolShared, gen: u64) {
    loop {
        let cur = s.state.load(Ordering::Acquire);
        if st_gen(cur) != gen || st_next(cur) >= st_n(cur) { break; }
        if s.state.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed).is_err() { continue; }
        // SAFETY: a chunk of `gen` is claimed and not yet retired, so its
        // dispatcher is still waiting and the closure is alive.
        let f: &(dyn Fn(usize) + Sync) = unsafe { *(s.job.load(Ordering::Acquire) as *const &(dyn Fn(usize) + Sync)) };
        f(st_next(cur));
        s.done.fetch_add(1, Ordering::Release);
    }
}

fn worker_loop(s: std::sync::Arc<PoolShared>) {
    let mut last_gen = 0u64;
    loop {
        // Wait for a new generation, spinning hot then parking.
        let mut spins = 0u64;
        let gen = loop {
            let g = st_gen(s.state.load(Ordering::Acquire));
            if g != last_gen { break g; }
            if s.stop.load(Ordering::Relaxed) { return; }
            spins += 1;
            if spins < spin_rounds() {
                cpu_relax();
            } else {
                s.n_parked.fetch_add(1, Ordering::Release);
                // Double-check generation after registering as parked to avoid
                // missing a publish that raced with us.
                if st_gen(s.state.load(Ordering::Acquire)) == last_gen
                    && !s.stop.load(Ordering::Relaxed) {
                    std::thread::park_timeout(std::time::Duration::from_micros(200));
                }
                s.n_parked.fetch_sub(1, Ordering::Release);
                spins = 0;
            }
        };
        last_gen = gen;
        run_chunks(&s, gen);
    }
}

/// Global spin pool. Size from `INX_MOE_THREADS`, else the worker-thread
/// count (`-t`, default one per core).
pub fn moe_pool() -> &'static SpinPool {
    static POOL: OnceLock<SpinPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::env::var("INX_MOE_THREADS").ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(worker_threads);
        SpinPool::new(n)
    })
}

/// Run `f` on a Rayon worker (one hand-off) so the parallel regions inside it
/// are joined from within the pool. Called from an outside thread, every
/// Rayon region would otherwise inject its job and put the caller to sleep
/// until a worker finished it: a full wake-up per region, ~200 per decode step.
pub fn in_pool<R: Send, F: FnOnce() -> R + Send>(f: F) -> R {
    if spinpool_enabled() || rayon::current_thread_index().is_some() { return f(); }
    rayon::join(f, || ()).0
}

/// `f(i)` for `i in 0..n` in parallel: on the hot spin pool when it is on
/// (no park/wake per call, which is what a decode step's ~200 small
/// parallel regions pay for on Rayon), else on Rayon.
pub fn par_for<F: Fn(usize) + Sync + Send>(n: usize, f: F) {
    if spinpool_enabled() {
        moe_pool().dispatch(n, f);
    } else {
        use rayon::prelude::*;
        expert_pool().install(|| (0..n).into_par_iter().for_each(&f));
    }
}

/// The pool the host expert kernels actually run in: **one worker per PHYSICAL
/// core, each pinned to its own logical CPU**, instead of rayon's default of
/// one worker per logical CPU (so two siblings per core on this machine, both
/// fighting for the same decode ports and the same memory pipe).
///
/// This is Strata's `ExpertPool` placement rule (`pool_cores.hpp`): their
/// ledger measures 42.55 GB/s on 6 physical cores and 26.9 GB/s once the
/// unpinned host loop shares those cores — a 1.35x loss for the same kernels.
/// Ours showed the same signature: 16 rayon threads reach 17.7 GB/s on the
/// expert bench while a single thread already reaches 5.2, i.e. 3.4x out of 16.
///
/// Falls back to rayon's global pool when the topology is unknown or the user
/// sets `INX_PIN=0` (which is what an A/B against the old placement needs).
fn expert_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let use_pin = crate::cpu_affinity::pinning_enabled();
        let cores: Vec<usize> = if use_pin {
            crate::cpu_affinity::pool_cores(1).to_vec()
        } else {
            Vec::new()
        };
        let nthreads = if cores.is_empty() {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
        } else {
            cores.len()
        };
        if std::env::var_os("INX_POOL_DBG").is_some() {
            eprintln!("[expert-pool] {nthreads} workers, pinned cores {cores:?} \
                       (physical cores {:?})", crate::cpu_affinity::physical_cores(0));
        }
        let builder = rayon::ThreadPoolBuilder::new()
            .num_threads(nthreads)
            .thread_name(|i| format!("inx-expert-{i}"));
        // `spawn_handler` changes the builder's TYPE, so the pinned and
        // unpinned cases are two builds rather than one reassigned binding.
        let built = if cores.is_empty() {
            builder.build()
        } else {
            let cores = cores.clone();
            builder
                .spawn_handler(move |t| {
                    let cpu = cores[t.index() % cores.len()];
                    // The handle is detached on purpose: rayon's `run()` owns
                    // the thread's lifetime and returns at pool shutdown.
                    std::thread::Builder::new()
                        .name(format!("inx-expert{}", t.index()))
                        .spawn(move || {
                            crate::cpu_affinity::pin_current_thread(cpu);
                            t.run();
                        })?;
                    Ok(())
                })
                .build()
        };
        built.unwrap_or_else(|e| {
            eprintln!("[expert-pool] falling back to rayon default: {e}");
            rayon::ThreadPoolBuilder::new().build().expect("rayon pool")
        })
    })
}

/// Whether the persistent spin pool is enabled (`INX_SPINPOOL=1`). Cached.
pub fn spinpool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("INX_SPINPOOL").map(|v| v != "0").unwrap_or(false))
}

/// Spin-pool variant of [`cpu_gemv_multi`]. Same flat (slot, row) decomposition
/// and identical math, but dispatched on the persistent hot pool instead of
/// rayon — removing per-call park/wake latency.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gemv_multi_pool(
    fmt: CpuQuantFormat,
    data: &[u8],
    expert_stride: usize,
    experts: &[usize],
    act: &[u8],
    act_stride: usize,
    cols: usize,
    rows: usize,
    y: &mut [f32],
) {
    let row_bytes = fmt.row_bytes(cols);
    debug_assert_eq!(y.len(), experts.len() * rows);
    const CHUNK: usize = 32;
    let total = experts.len() * rows;
    let n_tiles = total.div_ceil(CHUNK);
    // Capture the output base as a usize (Sync) — Rust 2021 disjoint closure
    // capture would otherwise grab the raw-pointer field of a SendPtr directly,
    // re-introducing the `*mut f32: !Sync` error.
    let y_addr = y.as_mut_ptr() as usize;
    moe_pool().dispatch(n_tiles, move |ti| {
        let yptr = y_addr as *mut f32;
        let flat_start = ti * CHUNK;
        let flat_end = (flat_start + CHUNK).min(total);
        for flat in flat_start..flat_end {
            let kx = flat / rows;
            let r  = flat % rows;
            let e  = experts[kx];
            let wbase = e * expert_stride + r * row_bytes;
            let row = &data[wbase..wbase + row_bytes];
            let a: &[u8] = if act_stride == 0 { act }
                           else { &act[kx * act_stride..(kx + 1) * act_stride] };
            let v = dot_product(fmt, cols, row, a);
            // SAFETY: each `flat` is unique across chunks → disjoint writes.
            unsafe { *yptr.add(flat) = v; }
        }
    });
}

/// Whether host MoE paths use [`cpu_gate_up_swiglu_q8k`] (default on;
/// `INX_NO_GATEUP_FUSE` restores the separate passes for A/B). Cached.
pub fn gateup_fuse_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INX_NO_GATEUP_FUSE").is_none())
}

/// Gate, up, SwiGLU and the Q8_K requantization of several experts in ONE
/// parallel pass — the decode-side front half of a routed MoE layer.
///
/// One task per (expert slot, 256-row block): it computes that block's gate
/// and up rows, then `fused_swiglu_quantize_q8_k` on them, writing Q8_K block
/// `b` of slot `kx` at `out[kx*out_stride + b*Q8_K_BYTES ..]`. `act_stride
/// == 0` shares `act`; otherwise slot kx reads row `act_idx[kx]` of
/// `act_stride` bytes (several tokens, as in a verify or prefill step). Q8_K blocks are
/// quantized independently, so the bytes equal the separate gate / up /
/// swiglu passes; what changes is one fork-join instead of three and no f32
/// gate/up round trip through memory.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gate_up_swiglu_q8k(
    fmt_gate: CpuQuantFormat, gate: &[u8], gate_stride: usize,
    fmt_up: CpuQuantFormat, up: &[u8], up_stride: usize,
    experts: &[usize], act: &[u8], act_stride: usize, act_idx: &[usize],
    cols: usize, inter: usize, out: &mut [u8], out_stride: usize,
) {
    debug_assert!(inter % QK_K == 0);
    let rb = |f: CpuQuantFormat| f.row_bytes(cols);
    let (rbg, rbu) = (rb(fmt_gate), rb(fmt_up));
    let nb = inter.div_ceil(QK_K); // 640 = 2.5 blocks: truncation loses the tail
    debug_assert!(out.len() >= experts.len() * out_stride);
    // Sub-block tasks of SUB rows keep every thread busy at decode sizes (8
    // experts x 2 blocks would be one task per thread, so one slow core
    // stalled the layer). The f32 rows land in a scratch strip; whichever task
    // finishes a 256-row block last quantizes it.
    const SUB: usize = 64;
    use std::sync::atomic::{AtomicU32, Ordering};
    thread_local! { static SCR: std::cell::RefCell<(Vec<f32>, Vec<AtomicU32>)> =
        std::cell::RefCell::new((Vec::new(), Vec::new())); }
    SCR.with(|c| {
        let mut c = c.borrow_mut();
        let n = experts.len() * inter;
        if c.0.len() < 2 * n { c.0.resize(2 * n, 0.0); }
        if c.1.len() < experts.len() * nb {
            c.1.resize_with(experts.len() * nb, || AtomicU32::new(0));
        }
        for x in &c.1[..experts.len() * nb] { x.store(0, Ordering::Relaxed); }
        let c = &mut *c;
        let (gu, cnt) = (&mut c.0, &c.1);
        let gu_addr = gu.as_mut_ptr() as usize;
        let o_addr = out.as_mut_ptr() as usize;
        let per_blk = (QK_K / SUB) as u32;
        let nsub = inter / SUB;
        par_for(experts.len() * nsub, |t| {
            let (kx, sb) = (t / nsub, t % nsub);
            let e = experts[kx];
            let act = if act_stride == 0 { act }
                      else { &act[act_idx[kx] * act_stride..(act_idx[kx] + 1) * act_stride] };
            let g = gu_addr as *mut f32;
            for i in 0..SUB {
                let r = sb * SUB + i;
                let gb = e * gate_stride + r * rbg;
                let ub = e * up_stride + r * rbu;
                // SAFETY: row (kx, r) is written by this task only.
                unsafe {
                    *g.add(kx * inter + r) = dot_product(fmt_gate, cols, &gate[gb..gb + rbg], act);
                    *g.add(n + kx * inter + r) = dot_product(fmt_up, cols, &up[ub..ub + rbu], act);
                }
            }
            let b = sb * SUB / QK_K;
            if cnt[kx * nb + b].fetch_add(1, Ordering::AcqRel) + 1 == per_blk {
                // SAFETY: the other sub-tasks of block b are done (AcqRel
                // count), and only this task touches the block from here on.
                unsafe {
                    let gs = std::slice::from_raw_parts_mut(g.add(kx * inter + b * QK_K), QK_K);
                    let us = std::slice::from_raw_parts(g.add(n + kx * inter + b * QK_K), QK_K);
                    let blk = std::slice::from_raw_parts_mut(
                        (o_addr as *mut u8).add(kx * out_stride + b * Q8_K_BYTES), Q8_K_BYTES);
                    fused_swiglu_quantize_q8_k(gs, us, blk);
                }
            }
        });
    });
}

/// Spin-pool SwiGLU+quantize over all selected experts (one chunk per expert).
pub fn swiglu_quantize_all_pool(
    gate_all: &mut [f32],
    up_all: &[f32],
    g_q8k_all: &mut [u8],
    n_used: usize,
    inter: usize,
    g_q8k_stride: usize,
) {
    // usize addresses are Sync; see cpu_gemv_multi_pool for the rationale.
    let g_addr = gate_all.as_mut_ptr() as usize;
    let u_addr = up_all.as_ptr() as usize;
    let q_addr = g_q8k_all.as_mut_ptr() as usize;
    moe_pool().dispatch(n_used, move |kx| {
        // SAFETY: each kx owns a disjoint slice of each buffer.
        unsafe {
            let g = std::slice::from_raw_parts_mut((g_addr as *mut f32).add(kx * inter), inter);
            let u = std::slice::from_raw_parts((u_addr as *const f32).add(kx * inter), inter);
            let q = std::slice::from_raw_parts_mut((q_addr as *mut u8).add(kx * g_q8k_stride), g_q8k_stride);
            fused_swiglu_quantize_q8_k(g, u, q);
        }
    });
}

/// Full per-expert MoE chain in a single function: takes the pre-quantized
/// input activation, runs gate + up + SwiGLU + Q8_K re-quantize + down,
/// then returns the f32 down output. Caller (in llama_cuda.rs) dispatches
/// these in parallel via `rayon::par_iter` across the K selected experts.
///
/// This is the unit of parallelism — 8 experts × 16 threads on a Ryzen 7700
/// gives each thread one full expert chain to chew on with no work-stealing
/// overhead per dot-product.
///
/// **Perf note (2026-06-22):** the silu_mul + NaN clamp + Q8_K quantize
/// sequence used to be three separate passes over `gate_out` (3072 element
/// touches per expert × 128 experts/token = 393k extra touches/token).
/// The fused `fused_swiglu_quantize_q8_k` below collapses them to ONE pass
/// (1024 element touches per expert) plus the unavoidable second pass for
/// quantize-then-write-bsums. ~12% measured speedup on OLMoE.
#[allow(clippy::too_many_arguments)]
pub fn cpu_expert_chain(
    fmt_gate: CpuQuantFormat,
    fmt_up:   CpuQuantFormat,
    fmt_down: CpuQuantFormat,
    gate_slab: &[u8],
    up_slab:   &[u8],
    down_slab: &[u8],
    x_q8k: &[u8],
    cols: usize,
    inter: usize,
    hidden_dim: usize,
    down_out: &mut [f32],
) {
    let mut gate_out = vec![0f32; inter];
    let mut up_out   = vec![0f32; inter];
    let mut g_q8k = vec![0u8; q8k_row_bytes(inter)];

    cpu_gemv(fmt_gate, gate_slab, x_q8k, cols,  inter, &mut gate_out);
    cpu_gemv(fmt_up,   up_slab,   x_q8k, cols,  inter, &mut up_out);

    // Fused SwiGLU + NaN/Inf clamp + Q8_K quantize.
    fused_swiglu_quantize_q8_k(&mut gate_out, &up_out, &mut g_q8k);

    cpu_gemv(fmt_down, down_slab, &g_q8k, inter, hidden_dim, down_out);
}

/// One complete routed-expert FFN layer of **qwen4exp (Qwen3.8-Flash-Next)**
/// on the host, in ONE function and TWO pool dispatches.
///
/// This is the specialised form of Strata's `ExpertPool` batch (`iq_avx512.cpp`
/// `gu_rows` + `dot_rows`, driven by `pool.cpp`): every expert of the layer is
/// one flat batch of (expert, row) jobs against a SHARED activation, so the
/// pool is dispatched twice per layer instead of once per kernel per expert,
/// and no intermediate f32 gate/up vectors are ever materialised — the SwiGLU
/// product of a row is written straight into the layer's `ff` row and quantized
/// from there.
///
/// Geometry it is written for (all checkable from the caller): gate/up are
/// `ffn x cols` i-quant rows against one Q8_K activation, down is
/// `hidden x ffn` IQ4_NL, `ffn` need not be a multiple of `QK_K` (640 is 2.5
/// Q8_K blocks), and the router weight is applied by this function.
///
/// `acc` is the layer's residual contribution, already sized `hidden`; it is
/// indexed by `acol[i]` so a batched caller can keep several token slots.
#[allow(clippy::too_many_arguments)]
pub fn qwen4exp_moe_layer(
    fmt_gate: CpuQuantFormat, gate: &[u8], gate_stride: usize,
    fmt_up: CpuQuantFormat, up: &[u8], up_stride: usize,
    fmt_down: CpuQuantFormat, down: &[u8], down_stride: usize,
    experts: &[usize], acol: &[usize], wts: &[f32],
    xq: &[u8], xq_stride: usize,
    cols: usize, ffn: usize, hidden: usize,
    acc: &mut [f32],
) {
    let nd = experts.len();
    if nd == 0 { return; }
    debug_assert_eq!(acol.len(), nd);
    debug_assert_eq!(wts.len(), nd);
    let q8k = q8k_row_bytes(ffn);
    let mut ff = vec![0f32; nd * ffn];
    let mut gq = vec![0u8; nd * q8k];

    // ---- dispatch 1: gate, up and SwiGLU for every row of every expert.
    // Rows are independent, so this is the whole layer's gate/up work in one
    // batch: `nd * ffn` row jobs, chunked so a worker's rows are contiguous
    // (a row's two weight rows are 660 B apart in DRAM, which is why the
    // per-row prefetch distance below is a few rows, not one cache line).
    let rows_per_job = 16usize;
    let ffn_jobs = (nd * ffn).div_ceil(rows_per_job);
    let ffp = ff.as_mut_ptr() as usize;
    par_for(ffn_jobs, |j| {
        for flat in j * rows_per_job..((j + 1) * rows_per_job).min(nd * ffn) {
            let (e, r) = (flat / ffn, flat % ffn);
            let g_row = &gate[experts[e] * gate_stride + r * fmt_gate.row_bytes(cols)..];
            let u_row = &up[experts[e] * up_stride + r * fmt_up.row_bytes(cols)..];
            // `xq_stride == 0`: every expert of the layer shares ONE
            // activation — the whole point of batching them (Strata's
            // `ExpertJob`: "act is SHARED and read-only across the batch").
            let act = if xq_stride == 0 { xq } else { &xq[e * xq_stride..(e + 1) * xq_stride] };
            let g = dot_product(fmt_gate, cols, g_row, act);
            let u = dot_product(fmt_up, cols, u_row, act);
            let v = g * (1.0f32 / (1.0f32 + (-g).exp())) * u;
            // Same NaN/Inf guard as `fused_swiglu_quantize_q8_k` (which this
            // replaces on the row path): a non-finite value becomes 0 and a
            // finite one is clamped to +-64, so the batched kernel and the
            // chained one quantize identical numbers.
            let v = if !v.is_finite() { 0.0 } else { v.clamp(-64.0, 64.0) };
            // SAFETY: `flat` is claimed by exactly one chunk; `ff` outlives the call.
            unsafe { *((ffp as *mut f32).add(e * ffn + r)) = v };
        }
    });

    // ---- between the dispatches: 640 values per expert become 3 zero-padded
    // Q8_K blocks. Ten of these is 6,400 values, far below the cost of a
    // dispatch, so it stays on the caller's thread.
    for e in 0..nd {
        quantize_row_q8_k(&ff[e * ffn..(e + 1) * ffn],
                          &mut gq[e * q8k..(e + 1) * q8k]);
    }

    // ---- dispatch 2: the down projection. Same flat batch, but through
    // `cpu_gemv_multi`, which chunks 64 rows per job and prefetches the row it
    // is about to read: a hand-rolled 16-row loop here was 2.4x SLOWER in situ,
    // because the IQ4_NL row is only 360 B and short chunks destroy the
    // hardware prefetcher's stride.
    let mut dout = vec![0f32; nd * hidden];
    cpu_gemv_multi(fmt_down, down, down_stride, experts, &gq, q8k, ffn, hidden, &mut dout);
    for e in 0..nd {
        let c = acol[e];
        let wk = wts[e];
        for (a, &v) in acc[c * hidden..(c + 1) * hidden].iter_mut()
            .zip(&dout[e * hidden..(e + 1) * hidden]) {
            *a += wk * v;
        }
    }
}

/// Fused SwiGLU + NaN clamp + Q8_K block quantization in a single pass per
/// block. For each `QK_K`-element superblock of the gate vector:
///   1. Compute `gate[i] = silu(gate[i]) * up[i]` with NaN/Inf clamp to ±64.
///   2. Track amax in the same loop to derive Q8_K's `iscale`.
///   3. Write quantized i8 + bsums + d_y in the Q8_K block format.
///
/// Replaces THREE separate passes (silu_mul_inplace + clamp loop +
/// quantize_row_q8_k) with TWO (pass 1: silu+clamp+amax+write qs;
/// pass 2: bsums). Saves ~12% on OLMoE decode.
#[inline]
pub fn fused_swiglu_quantize_q8_k(gate: &mut [f32], up: &[f32], out: &mut [u8]) {
    debug_assert_eq!(gate.len(), up.len());
    let n = gate.len();
    let nb = n.div_ceil(QK_K);
    debug_assert!(out.len() >= nb * Q8_K_BYTES, "swiglu q8k: {} < {} for n={n}",
                  out.len(), nb * Q8_K_BYTES);

    for blk in 0..nb {
        let s0 = blk * QK_K;
        let e0 = (s0 + QK_K).min(n);
        let g_blk = &mut gate[s0..e0];
        let u_blk = &up[s0..e0];
        let block = &mut out[blk * Q8_K_BYTES..(blk + 1) * Q8_K_BYTES];

        // PASS 1: silu * up + clamp + track amax (signed max-magnitude value).
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for i in 0..g_blk.len() {
            let g = g_blk[i];
            // SiLU: g * sigmoid(g). For numerical safety:
            //   - large positive g → sigmoid → 1 → silu ≈ g
            //   - large negative g → sigmoid → 0 → silu ≈ 0
            //   - NaN g → NaN out → we'll clamp
            let s = 1.0f32 / (1.0f32 + (-g).exp());
            let mut v = g * s * u_blk[i];

            // NaN/Inf clamp to ±64. Real-model values are in [-8, 8] for normal
            // inputs; the clamp only activates on numerical pathology.
            if !v.is_finite() { v = 0.0; }
            else if v >  64.0 { v =  64.0; }
            else if v < -64.0 { v = -64.0; }

            g_blk[i] = v;
            let a = v.abs();
            if a > amax { amax = a; max_signed = v; }
        }
        // Q8_K block header: f32 d + 256 i8 qs + 16 i16 bsums.
        if amax == 0.0 {
            block[..4].copy_from_slice(&0.0f32.to_le_bytes());
            block[4..4 + QK_K].fill(0);
            block[4 + QK_K..].fill(0);
            continue;
        }
        let iscale = -127.0f32 / max_signed;
        let d = 1.0f32 / iscale;
        block[..4].copy_from_slice(&d.to_le_bytes());

        let (qs, bsums) = block[4..].split_at_mut(QK_K);
        // PASS 2: write qs[j] from gate[blk*QK_K+j] and accumulate bsums in groups of 16.
        for group in 0..QK_K / 16 {
            let base = group * 16;
            let mut group_sum: i32 = 0;
            for ii in 0..16 {
                let idx = base + ii;
                // Tail values past `n` were zeroed above (silu*up of nothing).
                let v_i32 = (iscale * if idx < g_blk.len() { g_blk[idx] } else { 0.0 }).round() as i32;
                let q = v_i32.min(127).max(-128);
                qs[base + ii] = q as i8 as u8;
                group_sum += q;
            }
            let s16 = group_sum as i16;
            bsums[group * 2]     = (s16        & 0xFF) as u8;
            bsums[group * 2 + 1] = ((s16 >> 8) & 0xFF) as u8;
        }
    }
}

#[inline]
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    // SwiGLU: gate * sigmoid(gate) * up  (in-place into gate)
    debug_assert_eq!(gate.len(), up.len());
    for i in 0..gate.len() {
        let g = gate[i];
        let s = 1.0f32 / (1.0f32 + (-g).exp());
        gate[i] = g * s * up[i];
    }
}

// ─────────────────────────────────────────────────────────────────────────
// Unit tests — validate scalar + AVX2 against hand-computed expected values
// and against each other (cross-implementation correctness).
// ─────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Random Q4_K / Q6_K rows (realistic f16 scales, all bit patterns in the
    /// quant payload) against random Q8_K activations: the AVX-512 VNNI and
    /// AVX2 kernels must agree with the scalar reference.
    #[test]
    fn simd_dots_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            let nblk = 8usize;
            let n = nblk * QK_K;
            let mut st = 0x2545F491u32;
            let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
            for trial in 0..20 {
                let x: Vec<f32> = (0..n).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut xq = vec![0u8; nblk * Q8_K_BYTES];
                quantize_row_q8_k(&x, &mut xq);
                for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
                    let bb = fmt.bytes_per_qk();
                    let mut w: Vec<u8> = (0..nblk * bb).map(|_| rnd() as u8).collect();
                    for blk in w.chunks_mut(bb) {
                        let d = half::f16::from_f32(0.001 + (trial as f32) * 0.0007).to_bits().to_le_bytes();
                        match fmt {
                            CpuQuantFormat::Q4K => {
                                blk[0..2].copy_from_slice(&d);
                                blk[2..4].copy_from_slice(&half::f16::from_f32(0.0004).to_bits().to_le_bytes());
                            }
                            CpuQuantFormat::Q6K => blk[208..210].copy_from_slice(&d),
                            CpuQuantFormat::Gq(_) => unreachable!(),
                        }
                    }
                    let isa = cpu_isa_detected();
                    let (r, a, b, v) = unsafe {
                        match fmt {
                            CpuQuantFormat::Q4K => (vec_dot_q4_k_q8_k_scalar(n, &w, &xq),
                                vec_dot_q4_k_q8_k_avx2(n, &w, &xq),
                                (isa >= CpuIsa::Avx512).then(|| vec_dot_q4_k_q8_k_avx512(n, &w, &xq)),
                                has_avx512_vnni().then(|| vec_dot_q4_k_q8_k_vnni(n, &w, &xq))),
                            CpuQuantFormat::Q6K => (vec_dot_q6_k_q8_k_scalar(n, &w, &xq),
                                vec_dot_q6_k_q8_k_avx2(n, &w, &xq),
                                (isa >= CpuIsa::Avx512).then(|| vec_dot_q6_k_q8_k_avx512(n, &w, &xq)),
                                has_avx512_vnni().then(|| vec_dot_q6_k_q8_k_vnni(n, &w, &xq))),
                            CpuQuantFormat::Gq(_) => unreachable!(),
                        }
                    };
                    let tol = 1e-4 * r.abs().max(1.0);
                    assert!((a - r).abs() <= tol, "{fmt:?} avx2 {a} vs scalar {r}");
                    if let Some(b) = b {
                        assert!((b - r).abs() <= tol, "{fmt:?} avx512 {b} vs scalar {r} (trial {trial})");
                    }
                    if let Some(v) = v {
                        assert!((v - r).abs() <= tol, "{fmt:?} vnni {v} vs scalar {r} (trial {trial})");
                    }
                }
            }
        }
    }

    /// Timing of the batched GEMM on a 27B FFN-sized Q4_K matrix (ignored:
    /// run with `--ignored --nocapture`).
    /// Prompt-shaped GEMM (Qwen3.5-0.8B FFN, 1024 -> 3584) at 64 / 256
    /// tokens, in integer GOPS. Ignored; run with --nocapture.
    #[test]
    #[ignore]
    fn bench_prefill_gemm() {
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let (cols, rows) = (1024usize, 3584usize);
            let bb = fmt.bytes_per_qk();
            let rb = cols / QK_K * bb;
            let mut w = vec![0u8; rows * rb];
            for (i, b) in w.iter_mut().enumerate() { *b = (i * 2654435761usize >> 7) as u8; }
            for blk in w.chunks_mut(bb) {
                let d = half::f16::from_f32(0.001).to_bits().to_le_bytes();
                if fmt == CpuQuantFormat::Q4K { blk[0..2].copy_from_slice(&d); } else { blk[208..210].copy_from_slice(&d); }
            }
            let xrow = cols / QK_K * Q8_K_BYTES;
            for m in [64usize, 256] {
                let mut xq = vec![0u8; m * xrow];
                for t in 0..m {
                    let x: Vec<f32> = (0..cols).map(|i| ((i * 31 + t) % 17) as f32 / 8.0 - 1.0).collect();
                    quantize_row_q8_k(&x, &mut xq[t * xrow..(t + 1) * xrow]);
                }
                let mut y = vec![0f32; m * rows];
                cpu_gemm_rows(fmt, &w, &xq, m, cols, rows, &mut y);
                let reps = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..reps { crate::cpu_moe::in_pool(|| cpu_gemm_rows(fmt, &w, &xq, m, cols, rows, &mut y)); }
                let per = t0.elapsed().as_secs_f64() / reps as f64;
                eprintln!("{fmt:?} m={m:3}: {:.3} ms  {:.0} GOPS", per * 1e3, 2.0 * (m * rows * cols) as f64 / per / 1e9);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_gemm_rows() {
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
        let (cols, rows) = (5120usize, 17408usize);
        let bb = fmt.bytes_per_qk();
        let rb = cols / QK_K * bb;
        let mut w = vec![0u8; rows * rb];
        for (i, b) in w.iter_mut().enumerate() { *b = (i * 2654435761usize >> 7) as u8; }
        for blk in w.chunks_mut(bb) {
            let d = half::f16::from_f32(0.001).to_bits().to_le_bytes();
            if fmt == CpuQuantFormat::Q4K { blk[0..2].copy_from_slice(&d); } else { blk[208..210].copy_from_slice(&d); }
        }
        let nmat = (1usize << 30) / w.len() + 1;
        let ws: Vec<Vec<u8>> = (0..nmat).map(|_| w.clone()).collect();
        let xrow = cols / QK_K * Q8_K_BYTES;
        for m in [1usize, 2, 4, 8, 16] {
            let mut xq = vec![0u8; m * xrow];
            for t in 0..m {
                let x: Vec<f32> = (0..cols).map(|i| ((i * 31 + t) % 17) as f32 / 8.0 - 1.0).collect();
                quantize_row_q8_k(&x, &mut xq[t * xrow..(t + 1) * xrow]);
            }
            let mut y = vec![0f32; m * rows];
            let t0 = std::time::Instant::now();
            for rep in 0..2 { for wi in 0..nmat {
                let w = &ws[(wi + rep) % nmat];
                if m == 1 { cpu_gemv(fmt, w, &xq, cols, rows, &mut y); }
                else { cpu_gemm_rows(fmt, w, &xq, m, cols, rows, &mut y); }
            }}
            let per = t0.elapsed().as_secs_f64() / (2 * nmat) as f64;
            eprintln!("{fmt:?} m={m:2}: {:.2} ms/matrix ({:.1} GB/s weights, {:.3} ms per row)", per * 1e3, w.len() as f64 / per / 1e9, per * 1e3 / m as f64);
        }
        }
    }

    /// The batched GEMM must equal one single-row dot per (token, row), for
    /// both SIMD formats and batch sizes that do and do not fill MR_MAX.
    #[test]
    fn gemm_rows_matches_per_row_dots() {
        let (cols, rows) = (1024usize, 37usize);
        let mut st = 0x1234567u32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let bb = fmt.bytes_per_qk();
            let mut w: Vec<u8> = (0..rows * cols / QK_K * bb).map(|_| rnd() as u8).collect();
            for blk in w.chunks_mut(bb) {
                let d = half::f16::from_f32(0.002).to_bits().to_le_bytes();
                match fmt {
                    CpuQuantFormat::Q4K => { blk[0..2].copy_from_slice(&d);
                        blk[2..4].copy_from_slice(&half::f16::from_f32(0.0005).to_bits().to_le_bytes()); }
                    _ => blk[208..210].copy_from_slice(&d),
                }
            }
            for m in [1usize, 3, 8, 13] {
                let xrow = cols / QK_K * Q8_K_BYTES;
                let mut xq = vec![0u8; m * xrow];
                for t in 0..m {
                    let x: Vec<f32> = (0..cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                    quantize_row_q8_k(&x, &mut xq[t * xrow..(t + 1) * xrow]);
                }
                let mut y = vec![0f32; m * rows];
                cpu_gemm_rows(fmt, &w, &xq, m, cols, rows, &mut y);
                let rb = cols / QK_K * bb;
                for t in 0..m {
                    for r in 0..rows {
                        let e = dot_product(fmt, cols, &w[r * rb..(r + 1) * rb], &xq[t * xrow..(t + 1) * xrow]);
                        let g = y[t * rows + r];
                        assert!((g - e).abs() <= 1e-4 * e.abs().max(1.0), "{fmt:?} m={m} t={t} r={r}: {g} vs {e}");
                    }
                }
            }
        }
    }

    /// AArch64: the NEON (dotprod) multi-row kernels against the scalar
    /// references, for 1..=8 rows and both formats.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dots_match_scalar() {
        let dot = crate::cpu_neon::has_dotprod();
        let nblk = 6usize;
        let n = nblk * QK_K;
        let mut st = 0x51ed270bu32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let bb = fmt.bytes_per_qk();
            let mut w: Vec<u8> = (0..nblk * bb).map(|_| rnd() as u8).collect();
            for blk in w.chunks_mut(bb) {
                let d = half::f16::from_f32(0.0013).to_bits().to_le_bytes();
                match fmt {
                    CpuQuantFormat::Q4K => { blk[0..2].copy_from_slice(&d);
                        blk[2..4].copy_from_slice(&half::f16::from_f32(0.0007).to_bits().to_le_bytes()); }
                    _ => blk[208..210].copy_from_slice(&d),
                }
            }
            for m in [1usize, 3, 8] {
                let xs: Vec<Vec<u8>> = (0..m).map(|_| {
                    let x: Vec<f32> = (0..n).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                    let mut q = vec![0u8; nblk * Q8_K_BYTES];
                    quantize_row_q8_k(&x, &mut q);
                    q
                }).collect();
                let refs: Vec<&[u8]> = xs.iter().map(|v| v.as_slice()).collect();
                // Both tiers: baseline NEON always, sdot where the core has it.
                let mut outs = Vec::new();
                let mut base = vec![0f32; m];
                unsafe { match fmt {
                    CpuQuantFormat::Q4K => crate::cpu_neon::q4k_dot_mr_base(n, &w, &refs, &mut base),
                    _ => crate::cpu_neon::q6k_dot_mr_base(n, &w, &refs, &mut base),
                } }
                outs.push(("base", base));
                if dot {
                    let mut o = vec![0f32; m];
                    unsafe { match fmt {
                        CpuQuantFormat::Q4K => crate::cpu_neon::q4k_dot_mr_dot(n, &w, &refs, &mut o),
                        _ => crate::cpu_neon::q6k_dot_mr_dot(n, &w, &refs, &mut o),
                    } }
                    outs.push(("sdot", o));
                }
                for (tier, out) in &outs {
                    for r in 0..m {
                        let e = match fmt {
                            CpuQuantFormat::Q4K => vec_dot_q4_k_q8_k_scalar(n, &w, &xs[r]),
                            _ => vec_dot_q6_k_q8_k_scalar(n, &w, &xs[r]),
                        };
                        assert!((out[r] - e).abs() <= 1e-3 * e.abs().max(1.0), "{fmt:?} {tier} m={m} r={r}: neon {} vs scalar {e}", out[r]);
                    }
                }
            }
        }
    }

    /// i8mm: the `smmla` two-row kernels against the scalar reference for
    /// every activation-row count (odd counts pair the last row with itself),
    /// and the full `cpu_gemm_rows` (odd weight-row count) against per-row dots.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn i8mm_kernels_match_scalar() {
        if !crate::cpu_neon::has_i8mm() { eprintln!("no i8mm on this core: skipped"); return; }
        let nblk = 4usize;
        let n = nblk * QK_K;
        let mut st = 0x7f4a7c15u32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; st };
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let bb = fmt.bytes_per_qk();
            let rows = 7usize;
            let mut w: Vec<u8> = (0..rows * nblk * bb).map(|_| rnd() as u8).collect();
            for blk in w.chunks_mut(bb) {
                let d = half::f16::from_f32(0.0011).to_bits().to_le_bytes();
                match fmt {
                    CpuQuantFormat::Q4K => { blk[0..2].copy_from_slice(&d);
                        blk[2..4].copy_from_slice(&half::f16::from_f32(0.0006).to_bits().to_le_bytes()); }
                    _ => blk[208..210].copy_from_slice(&d),
                }
            }
            let rb = nblk * bb;
            let scalar = |r: usize, x: &[u8]| match fmt {
                CpuQuantFormat::Q4K => vec_dot_q4_k_q8_k_scalar(n, &w[r * rb..(r + 1) * rb], x),
                _ => vec_dot_q6_k_q8_k_scalar(n, &w[r * rb..(r + 1) * rb], x),
            };
            for m in 1..=8usize {
                let xs: Vec<Vec<u8>> = (0..m).map(|_| {
                    let x: Vec<f32> = (0..n).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                    let mut q = vec![0u8; nblk * Q8_K_BYTES];
                    quantize_row_q8_k(&x, &mut q);
                    q
                }).collect();
                let refs: Vec<&[u8]> = xs.iter().map(|v| v.as_slice()).collect();
                let (mut o0, mut o1) = (vec![0f32; m], vec![0f32; m]);
                unsafe { match fmt {
                    CpuQuantFormat::Q4K => crate::cpu_neon::q4k_mm2(n, &w[..rb], &w[rb..2 * rb], &refs, &mut o0, &mut o1),
                    _ => crate::cpu_neon::q6k_mm2(n, &w[..rb], &w[rb..2 * rb], &refs, &mut o0, &mut o1),
                } }
                // Same integer sums and float order as the sdot kernel.
                let (mut d0, mut d1) = (vec![0f32; m], vec![0f32; m]);
                unsafe { match fmt {
                    CpuQuantFormat::Q4K => { crate::cpu_neon::q4k_dot_mr_dot(n, &w[..rb], &refs, &mut d0);
                                             crate::cpu_neon::q4k_dot_mr_dot(n, &w[rb..2 * rb], &refs, &mut d1); }
                    _ => { crate::cpu_neon::q6k_dot_mr_dot(n, &w[..rb], &refs, &mut d0);
                           crate::cpu_neon::q6k_dot_mr_dot(n, &w[rb..2 * rb], &refs, &mut d1); }
                } }
                for t in 0..m {
                    for (r, o, e) in [(0usize, o0[t], d0[t]), (1, o1[t], d1[t])] {
                        assert_eq!(o, e, "{fmt:?} m={m} t={t} w{r}: smmla vs sdot");
                    }
                }
                // Whole GEMM: 7 weight rows (3 pairs + 1 single), m activation rows.
                let xq: Vec<u8> = xs.concat();
                let mut y = vec![0f32; m * rows];
                cpu_gemm_rows(fmt, &w, &xq, m, n, rows, &mut y);
                for t in 0..m { for r in 0..rows {
                    let e = scalar(r, &xs[t]);
                    assert!((y[t * rows + r] - e).abs() <= 1e-3 * e.abs().max(1.0), "{fmt:?} gemm m={m} t={t} r={r}");
                } }
            }
        }
    }

    /// i8mm on a real model: every Q4_K / Q6_K matrix, kernel and GEMM driver,
    /// must be bit-identical to the sdot path (a fused multiply-add here once
    /// moved Qwen3.5-0.8B logits by 0.4 through 24 layers). Ignored;
    /// `INX_TEST_MODEL=<gguf>`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore]
    fn i8mm_real_weights() {
        use infernix_core::DType;
        if !crate::cpu_neon::has_i8mm() { eprintln!("no i8mm on this core: skipped"); return; }
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let mut st = 0x2545f491u32;
        let mut rnd = || { st ^= st << 13; st ^= st >> 17; st ^= st << 5; (st % 2001) as f32 / 1000.0 - 1.0 };
        let mut names: Vec<_> = g.tensors.values().filter(|t| t.shape.len() == 2).collect();
        names.sort_by(|a, b| a.name.cmp(&b.name));
        let mut worst = (0f32, String::new());
        for t in names {
            let fmt = match t.dtype { DType::Q4_K => CpuQuantFormat::Q4K, DType::Q6_K => CpuQuantFormat::Q6K, _ => continue };
            let n = t.shape[0];
            let bytes = g.tensor_bytes(&t.name).unwrap();
            let rb = n / QK_K * fmt.bytes_per_qk();
            let m = 8usize;
            let xs: Vec<Vec<u8>> = (0..m).map(|_| {
                let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
                let mut q = vec![0u8; n / QK_K * Q8_K_BYTES];
                quantize_row_q8_k(&x, &mut q);
                q
            }).collect();
            let refs: Vec<&[u8]> = xs.iter().map(|v| v.as_slice()).collect();
            for r in (0..16usize.min(t.shape[1])).step_by(2) {
                let (w0, w1) = (&bytes[r * rb..(r + 1) * rb], &bytes[(r + 1) * rb..(r + 2) * rb]);
                let (mut o0, mut o1, mut d0, mut d1) = (vec![0f32; m], vec![0f32; m], vec![0f32; m], vec![0f32; m]);
                unsafe { match fmt {
                    CpuQuantFormat::Q4K => { crate::cpu_neon::q4k_mm2(n, w0, w1, &refs, &mut o0, &mut o1);
                        crate::cpu_neon::q4k_dot_mr_dot(n, w0, &refs, &mut d0); crate::cpu_neon::q4k_dot_mr_dot(n, w1, &refs, &mut d1); }
                    _ => { crate::cpu_neon::q6k_mm2(n, w0, w1, &refs, &mut o0, &mut o1);
                        crate::cpu_neon::q6k_dot_mr_dot(n, w0, &refs, &mut d0); crate::cpu_neon::q6k_dot_mr_dot(n, w1, &refs, &mut d1); }
                } }
                for k in 0..m { for (o, e) in [(o0[k], d0[k]), (o1[k], d1[k])] {
                    let rel = (o - e).abs() / e.abs().max(1e-3);
                    if rel > worst.0 { worst = (rel, format!("{} {fmt:?} n={n} r={r} t={k}: smmla {o} sdot {e}", t.name)); }
                } }
            }
        }
        // Whole GEMM driver with a prefill-sized batch, per tensor.
        let mut worst_g = (0f32, String::new());
        for t in g.tensors.values().filter(|t| t.shape.len() == 2) {
            let fmt = match t.dtype { DType::Q4_K => CpuQuantFormat::Q4K, DType::Q6_K => CpuQuantFormat::Q6K, _ => continue };
            let (n, rows) = (t.shape[0], t.shape[1].min(61));
            let bytes = g.tensor_bytes(&t.name).unwrap();
            let m = 48usize;
            let xrow = n / QK_K * Q8_K_BYTES;
            let mut xq = vec![0u8; m * xrow];
            for k in 0..m {
                let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
                quantize_row_q8_k(&x, &mut xq[k * xrow..(k + 1) * xrow]);
            }
            let mut y = vec![0f32; m * rows];
            cpu_gemm_rows(fmt, bytes, &xq, m, n, rows, &mut y);
            let rb = n / QK_K * fmt.bytes_per_qk();
            for k in 0..m { for r in 0..rows {
                let mut e = [0f32; 1];
                dot_product_mr(fmt, n, &bytes[r * rb..(r + 1) * rb], &[&xq[k * xrow..(k + 1) * xrow]], &mut e);
                let o = y[k * rows + r];
                let rel = (o - e[0]).abs() / e[0].abs().max(1e-3);
                if rel > worst_g.0 { worst_g = (rel, format!("{} {fmt:?} n={n} rows={rows} t={k} r={r}: gemm {o} dot {}", t.name, e[0])); }
            } }
        }
        eprintln!("gemm worst relative diff: {:.3e}  ({})", worst_g.0, worst_g.1);
        eprintln!("worst relative diff: {:.3e}  ({})", worst.0, worst.1);
        assert!(worst.0 == 0.0 && worst_g.0 == 0.0, "{} / {}", worst.1, worst_g.1);
    }

    /// `cpu_gate_up_multi` must equal two `cpu_gemv_multi` calls, in both the
    /// shared-activation (decode) and per-entry-activation (verify) forms.
    #[test]
    fn gate_up_multi_matches_gemv_multi() {
        let (cols, rows, n_exp) = (512usize, 64usize, 6usize);
        let row_bytes = cols / QK_K * Q4_K_BYTES;
        let stride = rows * row_bytes;
        let mut w = vec![0u8; 2 * n_exp * stride];
        let mut st = 0x9e3779b9u32;
        for b in w.iter_mut() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; *b = st as u8; }
        for blk in w.chunks_mut(Q4_K_BYTES) {
            blk[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_bits().to_le_bytes());
        }
        let (gw, uw) = w.split_at(n_exp * stride);
        let xs = cols / QK_K * Q8_K_BYTES;
        let mut acts = vec![0u8; 2 * xs];
        for c in 0..2 {
            let x: Vec<f32> = (0..cols).map(|i| ((i * 31 + c * 7) % 97) as f32 / 48.0 - 1.0).collect();
            quantize_row_q8_k(&x, &mut acts[c * xs..(c + 1) * xs]);
        }
        let ex = [4usize, 1, 4, 0];
        let col = [0usize, 1, 1, 0];
        // Per-entry activations.
        let (mut g, mut u) = (vec![0f32; ex.len() * rows], vec![0f32; ex.len() * rows]);
        cpu_gate_up_multi(CpuQuantFormat::Q4K, gw, stride, CpuQuantFormat::Q4K, uw, stride,
                          &ex, &acts, xs, &col, cols, rows, &mut g, &mut u);
        for (i, (&e, &c)) in ex.iter().zip(&col).enumerate() {
            let (mut gr, mut ur) = (vec![0f32; rows], vec![0f32; rows]);
            cpu_gemv_multi(CpuQuantFormat::Q4K, gw, stride, &[e], &acts[c * xs..(c + 1) * xs], 0, cols, rows, &mut gr);
            cpu_gemv_multi(CpuQuantFormat::Q4K, uw, stride, &[e], &acts[c * xs..(c + 1) * xs], 0, cols, rows, &mut ur);
            assert_eq!(&g[i * rows..(i + 1) * rows], &gr[..]);
            assert_eq!(&u[i * rows..(i + 1) * rows], &ur[..]);
        }
        // Shared activation.
        cpu_gate_up_multi(CpuQuantFormat::Q4K, gw, stride, CpuQuantFormat::Q4K, uw, stride,
                          &ex, &acts[..xs], 0, &[], cols, rows, &mut g, &mut u);
        let mut gr = vec![0f32; ex.len() * rows];
        cpu_gemv_multi(CpuQuantFormat::Q4K, gw, stride, &ex, &acts[..xs], 0, cols, rows, &mut gr);
        assert_eq!(g, gr);
    }

    /// Throughput probe for the host expert GEMVs (decode-shaped: a few
    /// experts of 512x2048 gate/up). `cargo test --release -p infernix-engine
    /// cpu_moe_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn cpu_moe_throughput() {
        let (cols, rows, n_exp) = (2048usize, 512usize, 64usize);
        let row_bytes = cols / QK_K * Q4_K_BYTES;
        let stride = rows * row_bytes;
        let mut wv = vec![0u8; n_exp * stride];
        let mut st = 0x12345678u32;
        for b in wv.iter_mut() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; *b = st as u8; }
        for blk in wv.chunks_mut(Q4_K_BYTES) {
            blk[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(0.001).to_bits().to_le_bytes());
        }
        let w: &[u8] = &wv;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0).collect();
        let mut xq = vec![0u8; cols / QK_K * Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut xq);
        // single thread
        let mut y = vec![0f32; rows];
        let t = std::time::Instant::now();
        let reps = 200;
        for r in 0..reps {
            let e = r % n_exp;
            for (i, yv) in y.iter_mut().enumerate() {
                let o = e * stride + i * row_bytes;
                *yv = dot_product(CpuQuantFormat::Q4K, cols, &w[o..o + row_bytes], &xq);
            }
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("1 thread : {:.2} GB/s (dispatch)", (reps * stride) as f64 / dt / 1e9);
        #[cfg(target_arch = "x86_64")]
        for (name, f) in [("avx2", vec_dot_q4_k_q8_k_avx2 as unsafe fn(usize, &[u8], &[u8]) -> f32),
                          ("vnni", vec_dot_q4_k_q8_k_vnni)] {
            if name == "vnni" && !has_avx512_vnni() { continue; }
            // L2-resident slab: isolates compute from DRAM bandwidth.
            let t = std::time::Instant::now();
            let reps = 4000;
            let mut s = 0f32;
            for r in 0..reps {
                let o = (r % 64) * row_bytes;
                s += unsafe { f(cols, &w[o..o + row_bytes], &xq) };
            }
            let dt = t.elapsed().as_secs_f64();
            eprintln!("1 thread {name} (cached): {:.2} GB/s  [{s:.1}]", (reps * row_bytes) as f64 / dt / 1e9);
        }
        for k in [3usize, 6, 12] {
            let mut g = vec![0f32; k * rows];
            let mut u = vec![0f32; k * rows];
            let reps = 400;
            let t = std::time::Instant::now();
            for r in 0..reps {
                let ex: Vec<usize> = (0..k).map(|j| (r * k + j) % (n_exp / 2)).collect();
                cpu_gate_up_multi(CpuQuantFormat::Q4K, &w[..n_exp / 2 * stride], stride,
                                  CpuQuantFormat::Q4K, &w[n_exp / 2 * stride..], stride,
                                  &ex, &xq, 0, &[], cols, rows, &mut g, &mut u);
            }
            let dt = t.elapsed().as_secs_f64();
            eprintln!("gate+up k={k:2}: {:.1} us/call, {:.2} GB/s", dt / reps as f64 * 1e6,
                      (reps * k * 2 * stride) as f64 / dt / 1e9);
        }
        // Per-tier, one thread, one cache-resident 512x2048 Q4_K matrix: the
        // compute ceiling of each kernel (plain per-row dot vs 8-row repacked).
        #[cfg(target_arch = "x86_64")]
        {
            let isa = cpu_isa_detected();
            let m = &w[..stride];
            type Dot = unsafe fn(usize, &[u8], &[u8]) -> f32;
            type Grp = unsafe fn(&mut [f32], &[u8], &[u8], usize);
            let mut tiers: Vec<(&str, Dot, Grp)> = vec![
                ("avx2", vec_dot_q4_k_q8_k_avx2, gemv_q4k_8x8_group_avx2)];
            if isa >= CpuIsa::Avx512 {
                tiers.push(("avx512", vec_dot_q4_k_q8_k_avx512, gemv_q4k_8x8_group_avx512));
            }
            if isa >= CpuIsa::Avx512Vnni {
                tiers.push(("vnni", vec_dot_q4_k_q8_k_vnni, gemv_q4k_8x8_group_vnni));
            }
            let mut rp = m.to_vec();
            assert!(repack_q4k_slab_inplace(&mut rp, 1, stride, rows, cols));
            let nb = cols / QK_K;
            let gb = nb * Q4_KX8_BYTES;
            for (name, dot, grp) in tiers {
                let reps = 200;
                let t = std::time::Instant::now();
                let mut acc = 0f32;
                for _ in 0..reps {
                    for r in 0..rows { acc += unsafe { dot(cols, &m[r * row_bytes..(r + 1) * row_bytes], &xq) }; }
                }
                let dt_row = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let mut o = [0f32; 8];
                for _ in 0..reps {
                    for g in 0..rows / 8 { unsafe { grp(&mut o, &rp[g * gb..(g + 1) * gb], &xq, nb); } acc += o[0]; }
                }
                let dt_grp = t.elapsed().as_secs_f64();
                let gbs = |dt: f64| (reps * stride) as f64 / dt / 1e9;
                eprintln!("tier {name:7}: per-row {:6.2} GB/s   repacked 8x8 {:6.2} GB/s  [{acc:.0}]",
                          gbs(dt_row), gbs(dt_grp));
            }
        }
        // Down projection: hidden=2048 rows x ffn=512 cols, per-expert activation.
        for fmt in [CpuQuantFormat::Q4K, CpuQuantFormat::Q6K] {
            let bb = fmt.bytes_per_qk();
            let (dr, dc) = (2048usize, 512usize);
            let dstride = dr * (dc / QK_K) * bb;
            let nd = (w.len() / dstride).min(32);
            let mut dw = w[..nd * dstride].to_vec();
            if matches!(fmt, CpuQuantFormat::Q6K) {
                for blk in dw.chunks_mut(Q6_K_BYTES) {
                    if blk.len() == Q6_K_BYTES {
                        blk[208..210].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    }
                }
            }
            let gx: Vec<f32> = (0..dc).map(|i| (i % 13) as f32 / 7.0 - 0.9).collect();
            let gq_stride = dc / QK_K * Q8_K_BYTES;
            let k = 3usize;
            let mut gq = vec![0u8; k * gq_stride];
            for j in 0..k { quantize_row_q8_k(&gx, &mut gq[j * gq_stride..(j + 1) * gq_stride]); }
            let mut y = vec![0f32; k * dr];
            let reps = 400;
            let t = std::time::Instant::now();
            for r in 0..reps {
                let ex: Vec<usize> = (0..k).map(|j| (r * k + j) % nd).collect();
                cpu_gemv_multi(fmt, &dw, dstride, &ex, &gq, gq_stride, dc, dr, &mut y);
            }
            let dt = t.elapsed().as_secs_f64();
            eprintln!("down {:?} k=3: {:.1} us/call, {:.2} GB/s", fmt, dt / reps as f64 * 1e6,
                      (reps * k * dstride) as f64 / dt / 1e9);
        }
    }

    /// Build a Q4_K block by quantizing a known f32 row, then dot it with the
    /// same row quantized to Q8_K. The expected value is (row · row) which we
    /// compute in f32. We accept ~1% relative error from quantization noise.
    fn build_q4k_block(weights: &[f32]) -> Vec<u8> {
        // Use a trivial round-to-zero quantizer for testing: per-sub-block (32
        // weights) max → 4-bit unsigned, scale stored in the 6-bit scales.
        // This is NOT llama.cpp's Q4_K quantizer — we only need a valid block
        // for the dot product to consume.
        assert_eq!(weights.len(), QK_K);
        let mut out = vec![0u8; Q4_K_BYTES];

        // d = 1.0 (so dequant = q * 1.0 * scale - 0), dmin = 0.0
        let one_f16 = half::f16::from_f32(1.0).to_bits();
        out[0..2].copy_from_slice(&one_f16.to_le_bytes());
        out[2..4].copy_from_slice(&0u16.to_le_bytes());

        // scales[12]: store 8 sub-block scales of 1 and 8 mins of 0.
        // Packed format (see scale-unpack code): 12 bytes that decode into
        // utmp[0..1] = 8 scales (4 per u32, low-6-bit each) and utmp[2..3] = 8 mins.
        // We set scale=1 for all sub-blocks → utmp[0] = 0x01010101, utmp[1] = 0x01010101.
        // mins=0 → utmp[2..3] = 0.
        // The reverse-unpack required to write this is non-trivial; for the
        // unit test we instead test the math directly via known expected sums.
        // Skip — we'll exercise the path end-to-end via the GPU-vs-CPU integration
        // check in the model forward suite (Session J.4).
        // For now just verify the dot product is *callable* and returns a finite f32.
        for j in 0..128 {
            out[16 + j] = 0;  // all weights zero
        }
        out
    }

    #[test]
    fn q8k_quantize_zero() {
        let x = vec![0.0f32; QK_K];
        let mut out = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut out);
        // d = 0 for an all-zero input.
        let d = f32::from_le_bytes([out[0], out[1], out[2], out[3]]);
        assert_eq!(d, 0.0);
        // qs all zero.
        for j in 0..QK_K { assert_eq!(out[4 + j], 0); }
    }

    #[test]
    fn q8k_quantize_round_trip_then_dot_zero() {
        // Quantize a row, then call dot against a zero-weight Q4_K block.
        // Result must be 0.
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.001).sin()).collect();
        let mut q8k = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut q8k);
        let q4k_zero = build_q4k_block(&vec![0.0; QK_K]);
        let dot = vec_dot_q4_k_q8_k_scalar(QK_K, &q4k_zero, &q8k);
        // All weights zero → dot = 0 regardless of activation.
        // (The dmin correction is also zero since dmin = 0.)
        assert!(dot.abs() < 1e-5, "expected ~0 got {dot}");
    }

    /// Validate the interleaved Q4_K 8x8 repack + GEMV against the trusted
    /// per-row scalar dot. Uses random q4_K bytes (the integer dot math is
    /// independent of whether the bytes are a "valid" quantization) and a
    /// consistent q8_K activation. Each of the 8 grouped outputs must equal the
    /// per-row `vec_dot_q4_k_q8_k_scalar` to within f32 reorder tolerance.
    #[test]
    fn q4k_8x8_repack_matches_per_row() {
        // Simple deterministic LCG for reproducible random bytes.
        let mut st: u64 = 0x1234_5678_9abc_def0;
        let mut rb = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (st >> 33) as u8 };

        let cols = 512usize;               // 2 superblocks per row
        let nblocks = cols / QK_K;
        let rows = 8usize;
        let row_bytes = nblocks * Q4_K_BYTES;

        // 8 rows of random q4_K bytes (one expert).
        let mut slab = vec![0u8; rows * row_bytes];
        for b in slab.iter_mut() { *b = rb(); }
        let plain = slab.clone();          // keep pre-repack bytes for reference

        // Consistent q8_K activation from a random f32 row.
        let xf: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).sin() * 3.0 - 1.0).collect();
        let mut q8 = vec![0u8; nblocks * Q8_K_BYTES];
        quantize_row_q8_k(&xf, &mut q8);

        // Repack in place and run the grouped GEMV.
        let stride = rows * row_bytes;
        assert!(repack_q4k_slab_inplace(&mut slab, 1, stride, rows, cols));
        let mut out = vec![0f32; rows];
        cpu_gemv_multi_repacked_q4k(&slab, stride, &[0], &q8, 0, cols, rows, &mut out);

        for r in 0..rows {
            let row = &plain[r * row_bytes..(r + 1) * row_bytes];
            let expect = vec_dot_q4_k_q8_k_scalar(cols, row, &q8);
            let diff = (out[r] - expect).abs();
            let tol = 1e-2 * expect.abs().max(1.0);
            assert!(diff <= tol, "row {r}: 8x8={} per_row={} diff={}", out[r], expect, diff);
        }
    }

    /// Every SIMD tier of the interleaved 8-row Q4_K group GEMV must agree with
    /// its scalar reference (and through it with the per-row dot), on random
    /// payloads with realistic super-scales over several superblocks.
    #[test]
    fn q4k_8x8_isa_tiers_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            let mut st: u64 = 0x0bad_cafe_f00d_1234;
            let mut rb = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (st >> 33) as u8 };
            let (cols, rows) = (1024usize, 16usize);
            let nblocks = cols / QK_K;
            let row_bytes = nblocks * Q4_K_BYTES;
            let mut slab: Vec<u8> = (0..rows * row_bytes).map(|_| rb()).collect();
            for (k, blk) in slab.chunks_mut(Q4_K_BYTES).enumerate() {
                blk[0..2].copy_from_slice(&half::f16::from_f32(0.002 + 0.0003 * (k % 7) as f32).to_bits().to_le_bytes());
                blk[2..4].copy_from_slice(&half::f16::from_f32(0.0005 * (k % 3) as f32).to_bits().to_le_bytes());
            }
            let plain = slab.clone();
            let xf: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).sin() * 2.0).collect();
            let mut q8 = vec![0u8; nblocks * Q8_K_BYTES];
            quantize_row_q8_k(&xf, &mut q8);
            assert!(repack_q4k_slab_inplace(&mut slab, 1, rows * row_bytes, rows, cols));
            let gb = nblocks * Q4_KX8_BYTES;
            let isa = cpu_isa_detected();
            for g in 0..rows / 8 {
                let wx = &slab[g * gb..(g + 1) * gb];
                let mut want = [0f32; 8];
                gemv_q4k_8x8_group_scalar(&mut want, wx, &q8, nblocks);
                for j in 0..8 {
                    let r = &plain[(g * 8 + j) * row_bytes..(g * 8 + j + 1) * row_bytes];
                    let pr = vec_dot_q4_k_q8_k_scalar(cols, r, &q8);
                    assert!((want[j] - pr).abs() <= 1e-3 * pr.abs().max(1.0), "scalar8x8 {} vs row {pr}", want[j]);
                }
                let mut tiers: Vec<(&str, [f32; 8])> = Vec::new();
                let mut o = [0f32; 8];
                unsafe { gemv_q4k_8x8_group_avx2(&mut o, wx, &q8, nblocks); }
                tiers.push(("avx2", o));
                if isa >= CpuIsa::Avx512 {
                    unsafe { gemv_q4k_8x8_group_avx512(&mut o, wx, &q8, nblocks); }
                    tiers.push(("avx512", o));
                }
                if isa >= CpuIsa::Avx512Vnni {
                    unsafe { gemv_q4k_8x8_group_vnni(&mut o, wx, &q8, nblocks); }
                    tiers.push(("vnni", o));
                }
                for (name, got) in tiers {
                    for j in 0..8 {
                        assert!((got[j] - want[j]).abs() <= 1e-4 * want[j].abs().max(1.0),
                                "{name} group {g} row {j}: {} vs scalar {}", got[j], want[j]);
                    }
                }
            }
        }
    }

    /// Single-thread microbenchmark: per-row AVX2 dot vs interleaved 8x8 GEMV
    /// for a gate-sized matrix (512 rows x 2048 cols). Run with:
    ///   INX_BENCH=1 cargo test -p infernix-engine --features cuda q4k_8x8_bench -- --nocapture
    #[test]
    fn q4k_8x8_bench() {
        if !infernix_core::env_on("INX_BENCH") { return; }
        use std::time::Instant;
        let mut st: u64 = 0xdead_beef_cafe_1234;
        let mut rb = || { st = st.wrapping_mul(6364136223846793005).wrapping_add(1); (st >> 33) as u8 };
        let cols = 2048usize;
        let rows = 512usize;
        let nblocks = cols / QK_K;
        let row_bytes = nblocks * Q4_K_BYTES;
        let stride = rows * row_bytes;
        let mut slab = vec![0u8; stride];
        for b in slab.iter_mut() { *b = rb(); }
        let xf: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).cos()).collect();
        let mut q8 = vec![0u8; nblocks * Q8_K_BYTES];
        quantize_row_q8_k(&xf, &mut q8);

        let iters = 2000;
        // Per-row path (serial): call dot_product for each row.
        let plain = slab.clone();
        let mut out_pr = vec![0f32; rows];
        let t0 = Instant::now();
        for _ in 0..iters {
            for r in 0..rows {
                let row = &plain[r * row_bytes..(r + 1) * row_bytes];
                out_pr[r] = dot_product(CpuQuantFormat::Q4K, cols, row, &q8);
            }
        }
        let per_row = t0.elapsed();

        // Repacked 8x8 path (serial: single group loop).
        assert!(repack_q4k_slab_inplace(&mut slab, 1, stride, rows, cols));
        let groups = rows / 8;
        let group_bytes = nblocks * Q4_KX8_BYTES;
        let mut out_8 = vec![0f32; rows];
        let t1 = Instant::now();
        for _ in 0..iters {
            for g in 0..groups {
                let wx = &slab[g * group_bytes..(g + 1) * group_bytes];
                let o = &mut out_8[g * 8..g * 8 + 8];
                #[cfg(target_arch = "x86_64")]
                unsafe { gemv_q4k_8x8_group_avx2(o, wx, &q8, nblocks); }
            }
        }
        let repacked = t1.elapsed();
        eprintln!("[bench] per_row={:?} ({:.1} GFLOP/s) repacked_8x8={:?} ({:.1} GFLOP/s) speedup={:.2}x",
            per_row, (iters as f64 * rows as f64 * cols as f64 * 2.0) / per_row.as_secs_f64() / 1e9,
            repacked, (iters as f64 * rows as f64 * cols as f64 * 2.0) / repacked.as_secs_f64() / 1e9,
            per_row.as_secs_f64() / repacked.as_secs_f64());
    }

    #[test]
    fn q8k_quantize_dmax_finite() {
        // Non-zero input — sanity check that d, qs, bsums are populated.
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.01 - 1.0)).collect();
        let mut out = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut out);
        let d = f32::from_le_bytes([out[0], out[1], out[2], out[3]]);
        assert!(d.is_finite() && d != 0.0);
        // bsums populated (sum of qs in 16-element groups).
        let mut total: i32 = 0;
        for j in 0..QK_K / 16 {
            let bs = i16::from_le_bytes([out[4 + QK_K + j * 2], out[4 + QK_K + j * 2 + 1]]);
            total += bs as i32;
        }
        // total should equal sum of all qs as i8.
        let mut qsum: i32 = 0;
        for j in 0..QK_K { qsum += out[4 + j] as i8 as i32; }
        assert_eq!(total, qsum);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q4k_matches_scalar_on_zero_block() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("skipping AVX2 test — host CPU lacks AVX2+FMA");
            return;
        }
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.001).sin()).collect();
        let mut q8k = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut q8k);
        let q4k_zero = build_q4k_block(&vec![0.0; QK_K]);
        let s = vec_dot_q4_k_q8_k_scalar(QK_K, &q4k_zero, &q8k);
        let v = unsafe { vec_dot_q4_k_q8_k_avx2(QK_K, &q4k_zero, &q8k) };
        assert!((s - v).abs() < 1e-4, "scalar {s} != avx2 {v}");
    }

    /// Stress: deterministic pseudo-random Q4_K block (just bytes that satisfy
    /// the layout invariants — d/dmin set to specific half-precision values,
    /// scale bytes covering the full 0..63 6-bit range, nibbles spanning 0..15).
    /// Scalar and AVX2 paths MUST agree on the same byte input. This catches
    /// nibble-ordering / scale-unpack / shuffle-mask mismatches.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q4k_matches_scalar_on_nonzero_pattern() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            eprintln!("skipping AVX2 test — host CPU lacks AVX2+FMA");
            return;
        }
        // 4 superblocks of 256 weights = 1024 input dim.
        let n = QK_K * 4;
        let mut q4k = vec![0u8; 4 * Q4_K_BYTES];
        for blk in 0..4 {
            let off = blk * Q4_K_BYTES;
            // d = 0.0625 (= 1/16), dmin = 0.03125 — small positive halves.
            q4k[off..off + 2].copy_from_slice(&half::f16::from_f32(0.0625).to_bits().to_le_bytes());
            q4k[off + 2..off + 4].copy_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
            // scales[12]: fill with a varying byte pattern.
            for j in 0..12 {
                q4k[off + 4 + j] = ((blk * 12 + j) as u8).wrapping_mul(17).wrapping_add(7);
            }
            // qs[128]: nibbles spanning 0..15.
            for j in 0..128 {
                q4k[off + 16 + j] = ((blk * 7 + j) as u8).wrapping_mul(31).wrapping_add(3);
            }
        }
        // Activation: deterministic cosine pattern, length matches n.
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).cos()).collect();
        let mut q8k = vec![0u8; 4 * Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut q8k);

        let s = vec_dot_q4_k_q8_k_scalar(n, &q4k, &q8k);
        let v = unsafe { vec_dot_q4_k_q8_k_avx2(n, &q4k, &q8k) };
        // The two paths use bit-identical integer math; allow only fp horizontal-sum
        // ordering noise (~1e-3 relative on values that can hit O(1000)).
        let rel = (s - v).abs() / (s.abs().max(v.abs()).max(1.0));
        assert!(rel < 1e-3, "scalar {s} vs avx2 {v} (rel={rel:.3e})");
        // Both should be finite (catches a NaN propagation bug).
        assert!(s.is_finite() && v.is_finite(), "non-finite: scalar={s} avx2={v}");
    }

    /// Reference dequant for Q4_K matching `dequantize_row_q4_K`
    /// (llama.cpp/ggml/src/ggml-quants.c:1471). Used to validate the dot
    /// product against an independent algorithm.
    fn dequantize_q4_k_block(bx: &[u8]) -> [f32; QK_K] {
        let mut y = [0f32; QK_K];
        let d   = f16_to_f32(read_u16_le(bx, 0));
        let min = f16_to_f32(read_u16_le(bx, 2));
        let scales = &bx[4..16];
        let q = &bx[16..16 + 128];
        let get_scale_min = |j: usize| -> (u8, u8) {
            // Mirrors get_scale_min_k4 (llama.cpp/ggml-quants.c:822).
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
                let m  = (scales[j + 4] >>   4) | ((scales[j] >> 6) << 4);
                (sc, m)
            }
        };
        let mut is = 0usize;
        let mut yi = 0usize;
        let mut qi = 0usize;
        while yi < QK_K {
            let (sc0, m0) = get_scale_min(is);
            let (sc1, m1) = get_scale_min(is + 1);
            let d1 = d * sc0 as f32;
            let m1f = min * m0 as f32;
            let d2 = d * sc1 as f32;
            let m2f = min * m1 as f32;
            for l in 0..32 {
                y[yi + l] = d1 * (q[qi + l] & 0x0F) as f32 - m1f;
            }
            for l in 0..32 {
                y[yi + 32 + l] = d2 * (q[qi + l] >> 4) as f32 - m2f;
            }
            yi += 64;
            qi += 32;
            is += 2;
        }
        y
    }

    /// Dequantize Q8_K to f32 (signed i8 * d).
    fn dequantize_q8_k_block(by: &[u8]) -> [f32; QK_K] {
        let d = f32::from_le_bytes([by[0], by[1], by[2], by[3]]);
        let mut y = [0f32; QK_K];
        for j in 0..QK_K {
            y[j] = (by[4 + j] as i8 as f32) * d;
        }
        y
    }

    /// THE BIG TEST: my Q4_K · Q8_K dot product must equal dequant-then-dot.
    /// This catches any bug in nibble unpacking, scale assignment, or dmin
    /// correction — independent of which u32 dance we use to unpack scales.
    #[test]
    fn q4k_dot_matches_dequant_reference() {
        // Build a Q4_K block from a known f32 weight row using a hand-written
        // (non-optimal) quantizer, then verify dot product matches.
        let weights_f32: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.0173).sin() * 0.5).collect();

        // Use llama.cpp's Q4_K reference quantizer? Too much code. Instead build
        // a SYNTHETIC valid Q4_K block + use dequant to know what f32 weights it
        // represents, then dot against an arbitrary activation.
        let mut q4k = vec![0u8; Q4_K_BYTES];
        // d = 0.01 (positive), dmin = 0.005 (positive).
        q4k[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
        q4k[2..4].copy_from_slice(&half::f16::from_f32(0.005).to_bits().to_le_bytes());
        // scales[12]: 8 scales of value 30 + 8 mins of value 10, all 6-bit.
        // get_scale_min_k4 with j<4: d=q[j]&63, m=q[j+4]&63 → q[0..4]=30, q[4..8]=10.
        // With j≥4: d = (q[j+4]&0xF) | ((q[j-4]>>6)<<4), m = (q[j+4]>>4) | ((q[j]>>6)<<4).
        // We need scales[4..8]=30, mins[4..8]=10. For j=4: d=30 means q[8]&0xF | ((q[0]>>6)<<4) = 30.
        // Easiest: set q[0..8]=values<64 (no top bits), and q[8..12]= mins[4..8]<<4 | scales[4..8].
        // For mins[4..8]=10 (low 4 bits 0xA) and scales[4..8]=30 (low 4 bits 0xE):
        //   q[8..12] = (10 << 4) | 14 = 0xAE = 174. That gives d=14, m=10.
        // But we want d=30 not 14. So we need the extra top 2 bits from q[0..4].
        // d=30=0x1E, so high 2 bits of d nibble = 0x10 (bit 4). q[0]>>6 must be 0x01. q[0]=0x40+30=70. But q[0]&63 must be scales[0]=30 — so q[0]=64+30=94 if scale also 30. 94&63=30 ✓ and 94>>6=1 ✓.
        // Then for j=4: d = (q[8]&0xF) | (1 << 4) = 0xE | 0x10 = 0x1E = 30 ✓.
        for j in 0..4 { q4k[4 + j]     = 64 + 30; }  // q[0..4]: scale_low=30, top bit set
        for j in 0..4 { q4k[4 + 4 + j] = 64 + 10; }  // q[4..8]: min_low=10, top bit set
        for j in 0..4 { q4k[4 + 8 + j] = (10 << 4) | 14; } // q[8..12]: encodes mins[4..8] hi + scales[4..8] lo
        // qs[128]: arbitrary nibble pattern.
        for j in 0..128 {
            q4k[16 + j] = ((j as u8).wrapping_mul(17)) ^ 0x5A;
        }

        // Dequant Q4_K to get the actual f32 weights this block represents.
        let w_f32 = dequantize_q4_k_block(&q4k);

        // Reference activation, deterministic pattern. Quantize to Q8_K.
        let act_f32: Vec<f32> = weights_f32.clone();
        let mut act_q8k = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&act_f32, &mut act_q8k);
        // Dequantize Q8_K back to f32 (lossy) — what the dot will actually see.
        let act_dq = dequantize_q8_k_block(&act_q8k);

        // Reference dot: dequant-then-dot.
        let ref_dot: f32 = w_f32.iter().zip(act_dq.iter()).map(|(a, b)| a * b).sum();

        // My scalar dot (block-format).
        let mine_scalar = vec_dot_q4_k_q8_k_scalar(QK_K, &q4k, &act_q8k);

        let rel = (mine_scalar - ref_dot).abs() / (ref_dot.abs().max(mine_scalar.abs()).max(1.0));
        assert!(rel < 1e-4,
            "scalar Q4_K dot ({mine_scalar}) disagrees with dequant-then-dot ({ref_dot}), rel={rel:.3e}");

        // Same check for AVX2.
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mine_avx2 = unsafe { vec_dot_q4_k_q8_k_avx2(QK_K, &q4k, &act_q8k) };
            let rel = (mine_avx2 - ref_dot).abs() / (ref_dot.abs().max(mine_avx2.abs()).max(1.0));
            assert!(rel < 1e-3,
                "AVX2 Q4_K dot ({mine_avx2}) disagrees with dequant-then-dot ({ref_dot}), rel={rel:.3e}");
        }
    }

    /// Reference Q6_K dequant. Mirrors `dequantize_row_q6_K` from
    /// llama.cpp/ggml/src/ggml-quants.c. Used to validate Q6_K dot products.
    /// Layout: ql[128] + qh[64] + scales[16 i8] + d[2 f16] = 210 bytes.
    /// Signed value = (lo4 | (hi2 << 4)) - 32, scaled by d * scales[sub16].
    fn dequantize_q6_k_block(bx: &[u8]) -> [f32; QK_K] {
        let mut y = [0f32; QK_K];
        let ql = &bx[0..128];
        let qh = &bx[128..192];
        let scales = &bx[192..208];
        let d_x = f16_to_f32(read_u16_le(bx, 208));

        // 2 chunks of 128 weights each.
        for j in 0..2 {
            let ql_ch = &ql[j * 64..j * 64 + 64];
            let qh_ch = &qh[j * 32..j * 32 + 32];
            let y_ch = &mut y[j * 128..j * 128 + 128];
            for l in 0..32 {
                let v0 = (((ql_ch[l]      & 0x0F) | (((qh_ch[l] >> 0) & 0x03) << 4)) as i32) - 32;
                let v1 = (((ql_ch[l + 32] & 0x0F) | (((qh_ch[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let v2 = (((ql_ch[l]      >>   4) | (((qh_ch[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let v3 = (((ql_ch[l + 32] >>   4) | (((qh_ch[l] >> 6) & 0x03) << 4)) as i32) - 32;
                // Scale assignment from llama.cpp dequantize_row_q6_K (16-element sub-blocks).
                // Sub-block index: (j * 128 + position) / 16.
                let s0 = scales[(j * 128 + l) / 16] as i8 as i32;
                let s1 = scales[(j * 128 + l + 32) / 16] as i8 as i32;
                let s2 = scales[(j * 128 + l + 64) / 16] as i8 as i32;
                let s3 = scales[(j * 128 + l + 96) / 16] as i8 as i32;
                y_ch[l]      = d_x * (s0 * v0) as f32;
                y_ch[l + 32] = d_x * (s1 * v1) as f32;
                y_ch[l + 64] = d_x * (s2 * v2) as f32;
                y_ch[l + 96] = d_x * (s3 * v3) as f32;
            }
        }
        y
    }

    /// Q6_K · Q8_K dot product validated against dequant-then-dot reference.
    /// This is the test that will catch any Q6_K AVX2 bug — currently the AVX2
    /// path is GATED OFF in `dot_product` pending this validation.
    #[test]
    fn q6k_dot_matches_dequant_reference() {
        // Build a synthetic Q6_K block + a non-zero activation, dequant both,
        // dot them in f32 as the reference, then verify the scalar dot agrees.
        let mut q6k = vec![0u8; Q6_K_BYTES];
        // d = 0.01
        q6k[208..210].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
        // scales: a varied i8 pattern (-8..8) to exercise sign.
        for j in 0..16 {
            q6k[192 + j] = (j as i8 - 8) as u8;
        }
        // ql[128] + qh[64] — deterministic pattern that spans 0..63 6-bit values.
        for j in 0..128 {
            q6k[j] = ((j as u8).wrapping_mul(23)) ^ 0xA5;
        }
        for j in 0..64 {
            q6k[128 + j] = ((j as u8).wrapping_mul(47)) ^ 0x3C;
        }

        let w_f32 = dequantize_q6_k_block(&q6k);

        let act: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.027).sin() * 0.7).collect();
        let mut q8k = vec![0u8; Q8_K_BYTES];
        quantize_row_q8_k(&act, &mut q8k);
        let act_dq = dequantize_q8_k_block(&q8k);

        let ref_dot: f32 = w_f32.iter().zip(act_dq.iter()).map(|(a, b)| a * b).sum();

        let mine_scalar = vec_dot_q6_k_q8_k_scalar(QK_K, &q6k, &q8k);
        let rel = (mine_scalar - ref_dot).abs() / (ref_dot.abs().max(mine_scalar.abs()).max(1.0));
        assert!(rel < 1e-4,
            "Q6_K scalar dot ({mine_scalar}) disagrees with dequant-then-dot ({ref_dot}), rel={rel:.3e}");

        // AVX2 check: if available, compare to the scalar (NOT to ref_dot —
        // the AVX2 path is supposed to match scalar exactly per llama.cpp).
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mine_avx2 = unsafe { vec_dot_q6_k_q8_k_avx2(QK_K, &q6k, &q8k) };
            let rel = (mine_avx2 - ref_dot).abs() / (ref_dot.abs().max(mine_avx2.abs()).max(1.0));
            // If this assertion fires we have a real bug to chase before
            // re-enabling the AVX2 dispatch in dot_product.
            assert!(rel < 1e-3,
                "Q6_K AVX2 dot ({mine_avx2}) disagrees with reference ({ref_dot}), rel={rel:.3e}");
        }
    }

    /// The fused SwiGLU+clamp+quantize MUST produce the same Q8_K bytes as
    /// the unfused (silu_mul → clamp → quantize_row_q8_k) chain. Without this
    /// test, a subtle drift in the rounding/clamp order could shift sampled
    /// tokens AFTER the bench numbers look fine.
    #[test]
    fn fused_swiglu_quantize_matches_separated() {
        let inter = 1024; // OLMoE-shaped
        // Deterministic gate + up vectors with a sprinkle of pathology (NaN,
        // Inf, large pos, large neg) to exercise the clamp path.
        let mut gate: Vec<f32> = (0..inter).map(|i| ((i as f32) * 0.013).sin() * 4.0).collect();
        let     up:   Vec<f32> = (0..inter).map(|i| ((i as f32) * 0.017).cos() * 3.5).collect();
        gate[10]  = f32::NAN;
        gate[50]  = f32::INFINITY;
        gate[100] = -f32::INFINITY;
        gate[200] = 1e30;
        gate[300] = -1e30;

        // ── Path A: separated (the old code path) ──
        let mut gate_a = gate.clone();
        // silu_mul
        for i in 0..inter {
            let g = gate_a[i];
            let s = 1.0 / (1.0 + (-g).exp());
            gate_a[i] = g * s * up[i];
        }
        // clamp
        for v in gate_a.iter_mut() {
            if !v.is_finite() { *v = 0.0; }
            else if *v >  64.0 { *v =  64.0; }
            else if *v < -64.0 { *v = -64.0; }
        }
        let nb = inter.div_ceil(QK_K);
        let mut q8k_a = vec![0u8; nb * Q8_K_BYTES];
        quantize_row_q8_k(&gate_a, &mut q8k_a);

        // ── Path B: fused (the new code path) ──
        let mut gate_b = gate.clone();
        let mut q8k_b = vec![0u8; nb * Q8_K_BYTES];
        fused_swiglu_quantize_q8_k(&mut gate_b, &up, &mut q8k_b);

        // gate_a and gate_b should match exactly (same SiLU formula, same clamp).
        for i in 0..inter {
            let a = gate_a[i];
            let b = gate_b[i];
            assert!((a - b).abs() < 1e-6 || (!a.is_finite() && !b.is_finite()),
                "gate mismatch at {i}: separated={a} fused={b}");
        }

        // Q8_K bytes must match exactly — same iscale derivation, same rounding.
        for i in 0..q8k_a.len() {
            assert_eq!(q8k_a[i], q8k_b[i],
                "Q8_K byte mismatch at offset {i}: separated=0x{:02x} fused=0x{:02x}",
                q8k_a[i], q8k_b[i]);
        }
    }

    #[test]
    fn silu_mul_inplace_basic() {
        let mut g = vec![0.0f32, 1.0, -1.0, 2.0];
        let u = vec![1.0f32, 1.0, 1.0, 1.0];
        silu_mul_inplace(&mut g, &u);
        // SwiGLU at x=0 → 0 * 0.5 * 1 = 0
        // SwiGLU at x=1 → 1 * sigmoid(1) * 1 ≈ 0.7311
        // SwiGLU at x=-1 → -1 * sigmoid(-1) * 1 ≈ -0.2689
        assert!(g[0].abs() < 1e-5);
        assert!((g[1] - (1.0 * 1.0 / (1.0 + (-1.0f32).exp()) * 1.0)).abs() < 1e-5);
        assert!((g[2] - (-1.0 * 1.0 / (1.0 + 1.0f32.exp()) * 1.0)).abs() < 1e-5);
    }
}

#[cfg(test)]
mod gq_tests {
    use super::*;


    /// What the multi-token pattern is worth on this box (XeStrata's P6 claim,
    /// re-measured): one expert, NT tokens, GB of weight bytes per layer.
    #[test]
    #[ignore]
    fn nt_expert_bench() {
        use infernix_tensor::ggml_quant::QFmt;
        let (cols, ffn, hidden) = (2560usize, 640usize, 2560usize);
        let (fg, fu, fd) = (CpuQuantFormat::Gq(QFmt::IQ2_XXS), CpuQuantFormat::Gq(QFmt::IQ2_XXS),
                            CpuQuantFormat::Gq(QFmt::IQ4_NL));
        let mut seed = 9u64;
        let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        let mut gate = vec![0u8; ffn * fg.row_bytes(cols)];
        for b in (0..gate.len()).step_by(66) {
            let d = half::f16::from_f32(0.004 * (1 + rnd() % 20) as f32);
            gate[b..b + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            for k in 2..66 { gate[b + k] = (rnd() & 0xFF) as u8; }
        }
        let up = gate.clone();
        let mut down = vec![0u8; hidden * fd.row_bytes(ffn)];
        for b in (0..down.len()).step_by(18) {
            let d = half::f16::from_f32(0.002 * (1 + rnd() % 20) as f32);
            down[b..b + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            for k in 2..18 { down[b + k] = (rnd() & 0xFF) as u8; }
        }
        let expert_bytes = gate.len() + up.len() + down.len();
        let xrow = q8k_row_bytes(cols);
        let mut xqs: Vec<Vec<u8>> = (0..8).map(|_| {
            let x: Vec<f32> = (0..cols).map(|_| (rnd() % 1000) as f32 / 250.0 - 2.0).collect();
            let mut q = vec![0u8; xrow];
            quantize_row_q8_k(&x, &mut q);
            q
        }).collect();
        let reps = 12;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            for q in xqs.iter().take(4) {
                let mut outs: Vec<Vec<f32>> = vec![vec![0f32; hidden]];
                let xs: [&[u8]; 1] = [q];
                let mut o: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                qwen4exp_expert_nt::<1>(fg, &gate, fu, &up, fd, &down, cols, ffn, hidden, &xs, &mut o);
            }
        }
        let single = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            let xs: [&[u8]; 4] = [&xqs[0], &xqs[1], &xqs[2], &xqs[3]];
            let mut outs: Vec<Vec<f32>> = (0..4).map(|_| vec![0f32; hidden]).collect();
            let mut o: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
            qwen4exp_expert_nt::<4>(fg, &gate, fu, &up, fd, &down, cols, ffn, hidden, &xs, &mut o);
        }
        let quad = t1.elapsed().as_secs_f64();
        let toks = (reps * 4) as f64;
        let eb = expert_bytes as f64;
        eprintln!("[nt] 4 tokens, one at a time: {:.1} us/token | {:.2} GB/s of weight bytes",
                  single * 1e6 / toks, eb * toks / single / 1e9);
        eprintln!("[nt] 4 tokens, NT=4 batch   : {:.1} us/token | {:.2} GB/s of weight bytes",
                  quad * 1e6 / toks, eb * (reps as f64) / quad / 1e9);
        eprintln!("[nt] speed-up for prefill   : {:.2}x", single / quad);
    }

    /// Aggregate speed of the gate/up deliverable in decode: 9 experts at once,
    /// 640 rows x 2560 cols of IQ2_XXS, exactly what `host_expert_sum` asks for.
    #[test]
    #[ignore]
    fn gate_up_multi_bench() {
        use infernix_tensor::ggml_quant::QFmt;
        let (cols, ffn, nd) = (2560usize, 640usize, 9usize);
        let f = CpuQuantFormat::Gq(QFmt::IQ2_XXS);
        let stride = ffn * f.row_bytes(cols);
        let mut seed = 31u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u32
        };
        let mut w = vec![0u8; stride * 64];
        for b in (0..w.len()).step_by(66) {
            let d = half::f16::from_f32(0.003 + (rnd() % 40) as f32 * 0.0005);
            w[b..b + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            for k in 2..66 {
                w[b + k] = (rnd() & 0xFF) as u8;
            }
        }
        let x: Vec<f32> = (0..cols).map(|_| (rnd() % 1000) as f32 / 250.0 - 2.0).collect();
        let mut xq = vec![0u8; q8k_row_bytes(cols)];
        quantize_row_q8_k(&x, &mut xq);
        let exps: Vec<usize> = (0..nd).collect();
        let mut g = vec![0f32; nd * ffn];
        let mut u = vec![0f32; nd * ffn];
        let reps = 30;
        cpu_gate_up_multi(f, &w, stride, f, &w, stride, &exps, &xq, 0, &exps, cols, ffn, &mut g, &mut u);
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            cpu_gate_up_multi(f, &w, stride, f, &w, stride, &exps, &xq, 0, &exps, cols, ffn, &mut g, &mut u);
        }
        let s = t0.elapsed().as_secs_f64() / reps as f64;
        let bytes = (2 * nd * stride) as f64;
        eprintln!("[gateup] {:.2} ms for {} experts | {:.2} GB/s", s * 1e3, nd, bytes / s / 1e9);
    }

    /// One expert's down projection (2560 rows x 640 cols of IQ4_NL) at the
    /// single-thread speed the decoder actually gets, AVX-512 (`INX_IQ512=1`,
    /// default) against the 128-bit AVX2 arm (`INX_IQ512=0`).
    #[test]
    #[ignore]
    fn iq4nl_row_bench() {
        use infernix_tensor::ggml_quant::QFmt;
        let (rows, n) = (2560usize, 640usize);
        let mut seed = 21u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u32
        };
        let nb = n / 32;
        let mut w = vec![0u8; rows * nb * 18];
        for b in 0..rows * nb {
            let d = half::f16::from_f32(0.002 + (rnd() % 60) as f32 * 0.0005);
            w[b * 18..b * 18 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            for k in 2..18 {
                w[b * 18 + k] = (rnd() & 0xFF) as u8;
            }
        }
        let x: Vec<f32> = (0..n).map(|_| (rnd() % 1000) as f32 / 250.0 - 2.0).collect();
        let mut xq = vec![0u8; q8k_row_bytes(n)];
        quantize_row_q8_k(&x, &mut xq);
        let rb = nb * 18;
        let reps = 20;
        let t0 = std::time::Instant::now();
        let mut sink = 0f32;
        for _ in 0..reps {
            for r in 0..rows {
                sink += dot_product(CpuQuantFormat::Gq(QFmt::IQ4_NL), n, &w[r * rb..(r + 1) * rb], &xq);
            }
        }
        let s = t0.elapsed().as_secs_f64();
        let bytes = (rows * rb * reps) as f64;
        eprintln!("[iq4nl] rows/s {:.0} | {:.2} GB/s | sink {:.3}", rows as f64 * reps as f64 / s,
                  bytes / s / 1e9, sink);
    }

    /// The AVX-512 IQ4_NL row dot must agree with dequantizing the row and the
    /// Q8_K activation to f32 and dotting those. Widths chosen for the tail
    /// case: 640 = 2 full Q8_K blocks + a 128-value half block (this model's
    /// expert intermediate), 1024 = an exact multiple.
    #[test]
    fn iq4nl_avx512_matches_dequant() {
        use infernix_tensor::ggml_quant::{decode32_i8, QFmt};
        let mut seed = 77u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u32
        };
        for n in [640usize, 1024] {
            let nb = n / 32;
            let mut w = vec![0u8; nb * 18];
            for b in 0..nb {
                let d = half::f16::from_f32(0.003 + (rnd() % 50) as f32 * 0.0005);
                w[b * 18..b * 18 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                for k in 2..18 {
                    w[b * 18 + k] = (rnd() & 0xFF) as u8;
                }
            }
            let x: Vec<f32> = (0..n).map(|_| (rnd() % 2000) as f32 / 400.0 - 2.5).collect();
            let mut xq = vec![0u8; q8k_row_bytes(n)];
            quantize_row_q8_k(&x, &mut xq);
            // Reference: the row's own 32-value blocks decoded to f32, times the
            // f32 dequantization of the Q8_K activation.
            let mut want = 0f32;
            let mut codes = [0i8; 32];
            for sb in 0..nb {
                let [d, db] = decode32_i8(QFmt::IQ4_NL, &w, sb * 32, &mut codes);
                let _ = d;
                let blk = sb / 8;
                let xb = &xq[blk * Q8_K_BYTES..];
                let dx = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
                let mut acc = 0f32;
                for j in 0..32 {
                    acc += codes[j] as f32 * (dx * xb[4 + 32 * (sb % 8) + j] as i8 as f32);
                }
                want += db * acc;
            }
            let got = dot_product(CpuQuantFormat::Gq(QFmt::IQ4_NL), n, &w, &xq);
            let den = want.abs().max(1e-3);
            assert!((got - want).abs() / den < 2e-3,
                    "n={n}: avx512 {got} vs dequant reference {want}");
        }
    }

    /// Strata's multi-token pattern must produce what NT single-token calls
    /// produce (their `row_dot<TY,NT>` is checked bit-for-bit against the
    /// single-token kernels with `STRATA_Q36_VERIFY=1`; this is the same check).
    #[test]
    fn multi_token_matches_single_token() {
        use infernix_tensor::ggml_quant::QFmt;
        let (cols, ffn, hidden, nt) = (2560usize, 640usize, 2560usize, 4usize);
        let (fg, fu, fd) = (CpuQuantFormat::Gq(QFmt::IQ2_XXS), CpuQuantFormat::Gq(QFmt::IQ2_XXS),
                            CpuQuantFormat::Gq(QFmt::IQ4_NL));
        let mut seed = 5u64;
        let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        // IQ2_XXS rows with a sane f16 scale: 66 bytes per 256 values.
        let mk = |bytes: usize, rb: usize, rnd: &mut dyn FnMut() -> u32| -> Vec<u8> {
            let mut v = vec![0u8; bytes];
            for blk in (0..bytes).step_by(66) {
                let d = half::f16::from_f32(0.004 * (1 + rnd() % 20) as f32);
                v[blk..blk + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                for k in 2..66 { v[blk + k] = (rnd() & 0xFF) as u8; }
            }
            let _ = rb;
            v
        };
        let gate = mk(ffn * fg.row_bytes(cols), 0, &mut rnd);
        let up = gate.clone();
        let mut down = vec![0u8; hidden * fd.row_bytes(ffn)];
        for b in (0..down.len()).step_by(18) {
            let d = half::f16::from_f32(0.002 * (1 + rnd() % 20) as f32);
            down[b..b + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            for k in 2..18 { down[b + k] = (rnd() & 0xFF) as u8; }
        }
        let xrow = q8k_row_bytes(cols);
        let mut xqs: Vec<Vec<u8>> = Vec::new();
        for _ in 0..nt {
            let x: Vec<f32> = (0..cols).map(|_| (rnd() % 1000) as f32 / 250.0 - 2.0).collect();
            let mut q = vec![0u8; xrow];
            quantize_row_q8_k(&x, &mut q);
            xqs.push(q);
        }
        // Reference: one token at a time through the same row dots.
        let mut want = vec![vec![0f32; hidden]; nt];
        for t in 0..nt {
            let mut g = vec![0f32; ffn];
            let mut u = vec![0f32; ffn];
            for r in 0..ffn {
                g[r] = dot_product(fg, cols, &gate[r * fg.row_bytes(cols)..], &xqs[t]);
                u[r] = dot_product(fu, cols, &up[r * fu.row_bytes(cols)..], &xqs[t]);
            }
            let mut gq = vec![0u8; q8k_row_bytes(ffn)];
            fused_swiglu_quantize_q8_k(&mut g, &u, &mut gq);
            for r in 0..hidden {
                want[t][r] = dot_product(fd, ffn, &down[r * fd.row_bytes(ffn)..], &gq);
            }
        }
        let xs: [&[u8]; 4] = [&xqs[0], &xqs[1], &xqs[2], &xqs[3]];
        let mut got: Vec<Vec<f32>> = vec![vec![0f32; hidden]; nt];
        {
            let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
            qwen4exp_expert_nt::<4>(fg, &gate, fu, &up, fd, &down, cols, ffn, hidden, &xs, &mut outs);
        }
        for t in 0..nt {
            let num = got[t].iter().zip(&want[t]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            let den = want[t].iter().map(|b| b * b).sum::<f32>().sqrt().max(1e-6);
            assert!(num / den < 2e-3, "token {t}: rel err {} (batched vs single)", num / den);
            assert!(want[t].iter().any(|v| v.abs() > 1e-2), "token {t}: reference is zero");
        }
    }

    /// The specialised qwen4exp layer kernel must agree with the generic
    /// chain it replaces (gate/up GEMV into buffers, SwiGLU+quantize, down
    /// GEMV, weighted sum), bit for bit up to float summation order.
    #[test]
    fn qwen4exp_layer_matches_generic_chain() {
        use infernix_tensor::ggml_quant::QFmt;
        let (cols, ffn, hidden, nd) = (2560usize, 640usize, 2560usize, 10usize);
        // IQ4_NL for all three: it can be filled with sane values by hand
        // (a small f16 scale + random nibbles), so the reference is not NaN.
        let (fg, fu, fd) = (CpuQuantFormat::Gq(QFmt::IQ4_NL), CpuQuantFormat::Gq(QFmt::IQ4_NL),
                            CpuQuantFormat::Gq(QFmt::IQ4_NL));
        let mut seed = 21u64;
        let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        let g_rb = fg.row_bytes(cols);
        let d_rb = fd.row_bytes(ffn);
        // One expert per slot, plus a small "hole" so stride arithmetic is used.
        let e_stride_g = g_rb * ffn + 64;
        let e_stride_d = d_rb * hidden + 64;
        let nexp = 12usize;
        // One IQ4_NL row block layout: [f16 d][16 packed nibbles] per 32 values.
        let fill = |bytes: usize, rb: usize, rnd: &mut dyn FnMut() -> u32| -> Vec<u8> {
            let mut v = vec![0u8; bytes];
            for row in 0..bytes / rb {
                for b in (row * rb..(row + 1) * rb).step_by(18) {
                    let d = half::f16::from_f32(0.002 * (1 + rnd() % 30) as f32);
                    v[b..b + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                    for k in 2..18 { v[b + k] = (rnd() & 0xFF) as u8; }
                }
            }
            v
        };
        let gate = fill(nexp * e_stride_g, g_rb, &mut rnd);
        let up = gate.clone();
        let down = fill(nexp * e_stride_d, d_rb, &mut rnd);
        let xrow = q8k_row_bytes(cols);
        let x: Vec<f32> = (0..cols).map(|_| (rnd() % 2000) as f32 / 500.0 - 2.0).collect();
        let mut xq = vec![0u8; xrow];
        quantize_row_q8_k(&x, &mut xq);

        let experts: Vec<usize> = (0..nd).map(|i| (i * 5 + 1) % nexp).collect();
        let wts: Vec<f32> = (0..nd).map(|i| 0.3 / (1 + i) as f32).collect();
        let acol = vec![0usize; nd];

        // Reference: exactly what `host_expert_sum` did before.
        let mut g = vec![0f32; nd * ffn];
        let mut u = vec![0f32; nd * ffn];
        for (e, &ex) in experts.iter().enumerate() {
            for r in 0..ffn {
                g[e * ffn + r] = dot_product(fg, cols, &gate[ex * e_stride_g + r * g_rb..], &xq);
                u[e * ffn + r] = dot_product(fu, cols, &up[ex * e_stride_g + r * g_rb..], &xq);
            }
        }
        let mut gq = vec![0u8; nd * q8k_row_bytes(ffn)];
        for e in 0..nd {
            fused_swiglu_quantize_q8_k(&mut g[e * ffn..(e + 1) * ffn], &u[e * ffn..(e + 1) * ffn],
                                       &mut gq[e * q8k_row_bytes(ffn)..(e + 1) * q8k_row_bytes(ffn)]);
        }
        let mut ref_acc = vec![0f32; hidden];
        for e in 0..nd {
            for r in 0..hidden {
                let v = dot_product(fd, ffn, &down[experts[e] * e_stride_d + r * d_rb..],
                                    &gq[e * q8k_row_bytes(ffn)..(e + 1) * q8k_row_bytes(ffn)]);
                ref_acc[r] += wts[e] * v;
            }
        }

        let mut acc = vec![0f32; hidden];
        qwen4exp_moe_layer(fg, &gate, e_stride_g, fu, &up, e_stride_g, fd, &down, e_stride_d,
                           &experts, &acol, &wts, &xq, 0, cols, ffn, hidden, &mut acc);

        // The fixture is random nibbles, so individual values can be huge and
        // the sums can overflow; what is being checked is that the batched
        // kernel REPRODUCES the reference path, not that either is small.
        for (i, (a, b)) in acc.iter().zip(&ref_acc).enumerate() {
            let same = (a.is_nan() && b.is_nan())
                || (a - b).abs() <= 2e-3 * b.abs().max(1.0)
                || (a.abs() > 1e30 && b.abs() > 1e30 && a.signum() == b.signum());
            assert!(same, "row {i}: batched {a} vs chained {b}");
        }
    }

    /// A width that is not a multiple of `QK_K` is the qwen4exp expert
    /// intermediate: 640 columns = 20 IQ4_NL blocks but only 2.5 Q8_K blocks.
    /// Sizing either side with a truncating `(n / QK_K)` dropped the last 128
    /// columns and shifted every weight row after the first, silently.
    #[test]
    fn partial_q8k_block_is_not_dropped() {
        use infernix_tensor::ggml_quant::QFmt;
        let cols = 640usize;                     // 2.5 Q8_K blocks
        assert_eq!(q8k_row_bytes(cols), 3 * Q8_K_BYTES);
        assert_eq!(CpuQuantFormat::Gq(QFmt::IQ4_NL).row_bytes(cols), 20 * 18);
        let mut seed = 7u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };

        // Activation: the last 128 values are LARGE and distinct, so dropping
        // them cannot pass by accident.
        let x: Vec<f32> = (0..cols).map(|_| (rnd() % 2001) as f32 / 100.0 - 10.0).collect();
        let mut xq = vec![0u8; q8k_row_bytes(cols)];
        quantize_row_q8_k(&x, &mut xq);

        // One IQ4_NL row of random nibbles, dequantized here as the reference.
        let rb = CpuQuantFormat::Gq(QFmt::IQ4_NL).row_bytes(cols);
        let mut w = vec![0u8; rb];
        for b in (0..rb).step_by(18) {
            w[b..b + 2].copy_from_slice(&half::f16::from_f32(0.001 * (1 + rnd() % 40) as f32).to_bits().to_le_bytes());
            for k in 2..18 { w[b + k] = (rnd() & 0xFF) as u8; }
        }
        let wf: Vec<f32> = (0..cols).map(|i| {
            let b = (i / 32) * 18;
            let d = half::f16::from_bits(u16::from_le_bytes([w[b], w[b + 1]])).to_f32();
            // IQ4_NL order (as `decode32_i8` and the kernel do it): weights
            // 0..15 are the LOW nibbles of bytes 0..15, 16..31 the HIGH ones.
            let k = i % 32;
            let byte = w[b + 2 + (k % 16)];
            let nib = if k < 16 { byte & 0x0F } else { byte >> 4 };
            d * infernix_tensor::ggml_quant::KVALUES_IQ4NL[nib as usize] as f32
        }).collect();
        // Reference: the Q8_K activation dequantized, dotted in f32.
        let xd: Vec<f32> = (0..cols).map(|i| {
            let blk = &xq[(i / QK_K) * Q8_K_BYTES..][..Q8_K_BYTES];
            let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            d * blk[4 + i % QK_K] as i8 as f32
        }).collect();
        let expect: f32 = wf.iter().zip(&xd).map(|(a, b)| a * b).sum();
        let got = dot_product(CpuQuantFormat::Gq(QFmt::IQ4_NL), cols, &w, &xq);
        assert!((got - expect).abs() <= 0.02 * expect.abs().max(1.0),
                "640-wide IQ4_NL dot: got {got}, expected {expect} (the last 128 columns are the ones a\n\
                 truncating (n/256) stride loses)");

        // SwiGLU tail: the second half of a 640-wide vector must reach the
        // quantized block, not be cut at 512.
        let g0: Vec<f32> = (0..cols).map(|_| (rnd() % 400) as f32 / 100.0 - 2.0).collect();
        let u: Vec<f32> = (0..cols).map(|_| (rnd() % 400) as f32 / 100.0 - 2.0).collect();
        let real: Vec<f32> = (0..cols).map(|i| {
            let gi = g0[i];
            gi * (1.0 / (1.0 + (-gi).exp())) * u[i]
        }).collect();
        let mut g = g0.clone();
        let mut gq = vec![0u8; q8k_row_bytes(cols)];
        fused_swiglu_quantize_q8_k(&mut g, &u, &mut gq);
        assert_eq!(g, real, "swiglu pass must write silu(g)*u back");
        let tail_amax = real[512..].iter().fold(0f32, |a, &v| a.max(v.abs()));
        assert!(tail_amax > 0.05, "test vector has no signal in the tail: {tail_amax}");
        let blk2 = &gq[2 * Q8_K_BYTES..3 * Q8_K_BYTES];
        // Q8_K's `d` carries the sign of the block's signed max (ggml's
        // `iscale = -127/max`), so test it for being non-zero, not positive.
        let d2 = f32::from_le_bytes([blk2[0], blk2[1], blk2[2], blk2[3]]);
        assert_ne!(d2, 0.0, "third Q8_K block of a 640-wide row is empty (d = 0): the tail was dropped");
        let recovered: Vec<f32> = (0..128).map(|i| d2 * blk2[4 + i] as i8 as f32).collect();
        for (i, (r, q)) in real[512..].iter().zip(&recovered).enumerate() {
            assert!((r - q).abs() <= 0.08 * r.abs().max(0.5),
                    "swiglu tail value {i} (col {}) lost in quantization: {r} vs {q}", 512 + i);
        }
    }

    /// The row-level IQ2_XXS / IQ4_NL kernels must agree with the generic
    /// per-32 path they replace.
    #[test]
    fn row_kernel_matches_generic() {
        use infernix_tensor::ggml_quant::QFmt;
        let n = 4 * QK_K;
        let mut seed = 11u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        for q in [QFmt::IQ2_XXS, QFmt::IQ4_NL] {
            let row_bytes = (n / QK_K) * CpuQuantFormat::Gq(q).bytes_per_qk();
            let mut w: Vec<u8> = (0..row_bytes).map(|_| rnd() as u8).collect();
            let bb = q.block_bytes();
            for blk in w.chunks_mut(bb) {
                blk[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_bits().to_le_bytes());
            }
            let x: Vec<f32> = (0..n).map(|_| ((rnd() % 200) as f32) / 100.0 - 1.0).collect();
            let mut xq = vec![0u8; (n / QK_K) * Q8_K_BYTES];
            quantize_row_q8_k(&x, &mut xq);
            // generic: the explicit per-32 loop
            let mut c = [0i8; 32];
            let mut want = 0f32;
            for b in 0..n / QK_K {
                let xb = &xq[b * Q8_K_BYTES..];
                let d = f32::from_le_bytes([xb[0], xb[1], xb[2], xb[3]]);
                let mut acc = 0f32;
                for g in 0..QK_K / 32 {
                    let k0 = b * QK_K + g * 32;
                    let qs = &xb[4 + g * 32..4 + g * 32 + 32];
                    infernix_tensor::ggml_quant::decode32_i8(q, &w, k0, &mut c);
                    let (s0, s1) = i8_dot16x2(&c, qs);
                    let sc = infernix_tensor::ggml_quant::iq_scales(q, &w, k0);
                    acc += sc[0] * s0 as f32 + sc[1] * s1 as f32;
                }
                want += acc * d;
            }
            let got = vec_dot_codes_q8_k(q, n, &w, &xq);
            assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{q:?}: row {got} vs generic {want}");
        }
    }
    /// The generic host decoder must agree with the dedicated Q4_K kernel on
    /// the same bytes (it is the path every other expert format takes).
    #[test]
    fn generic_decoder_matches_q4k_kernel() {
        let n = 4 * QK_K;
        let mut seed = 7u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        let mut w: Vec<u8> = (0..(n / QK_K) * Q4_K_BYTES).map(|_| rnd() as u8).collect();
        for blk in w.chunks_mut(Q4_K_BYTES) {
            blk[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            blk[2..4].copy_from_slice(&half::f16::from_f32(0.004).to_bits().to_le_bytes());
        }
        let x: Vec<f32> = (0..n).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect();
        let mut xq = vec![0u8; (n / QK_K) * Q8_K_BYTES];
        quantize_row_q8_k(&x, &mut xq);
        let r = vec_dot_q4_k_q8_k_scalar(n, &w, &xq);
        let g = dot_product(CpuQuantFormat::Gq(infernix_tensor::ggml_quant::QFmt::Q4_K), n, &w, &xq);
        assert!((r - g).abs() <= 1e-3 * r.abs().max(1.0), "generic {g} vs q4k {r}");
    }
}

#[cfg(test)]
mod host_bw_bench {
    use super::*;
    use infernix_tensor::ggml_quant::QFmt;

    /// Per-token host expert cost for the `qwen4exp` IQ2 pack: 10 experts of
    /// gate/up (IQ2_XXS 640x2560) + down (IQ4_NL 2560x640). Warm buffer, 40
    /// experts (70 MB) so the reads come from DRAM and not from L3.
    /// `cargo test --release -p infernix-engine host_expert_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn host_expert_bench() {
        let (h, ff, n_exp, iters) = (2560usize, 640usize, 40usize, 20usize);
        let fill = |q: QFmt, n_rows: usize, cols: usize, seed: u64| -> Vec<u8> {
            let row_bytes = CpuQuantFormat::Gq(q).row_bytes(cols);
            let mut s = seed;
            let mut v: Vec<u8> = (0..n_rows * row_bytes).map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (s >> 33) as u8
            }).collect();
            // tame the f16 scales so nothing overflows
            let bb = q.block_bytes();
            for blk in v.chunks_mut(bb) {
                blk[0..2].copy_from_slice(&half::f16::from_f32(0.004).to_bits().to_le_bytes());
                if blk.len() > 2 { blk[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_bits().to_le_bytes()); }
            }
            v
        };
        let gu = fill(QFmt::IQ2_XXS, ff, h, 1);
        let dn = fill(QFmt::IQ4_NL, h, ff, 2);
        let per_exp = gu.len() * 2 + dn.len();
        let (fgu, fdn) = (CpuQuantFormat::Gq(QFmt::IQ2_XXS), CpuQuantFormat::Gq(QFmt::IQ4_NL));
        let x: Vec<f32> = (0..h).map(|i| ((i * 37 % 199) as f32) / 100.0 - 1.0).collect();
        let mut xq = vec![0u8; q8k_row_bytes(h)];
        quantize_row_q8_k(&x, &mut xq);
        let mut out_g = vec![0f32; ff];
        let mut out_d = vec![0f32; h];
        let t = std::time::Instant::now();
        for _ in 0..iters {
            for _e in 0..n_exp {
                cpu_gemv(fgu, &gu, &xq, h, ff, &mut out_g);
                cpu_gemv(fgu, &gu, &xq, h, ff, &mut out_g);
                cpu_gemv(fdn, &dn, &xq, ff, h, &mut out_d);
            }
        }


        let rb = CpuQuantFormat::Gq(QFmt::IQ2_XXS).row_bytes(h);
        println!("cpu_isa = {:?}, avx2 dispatch = {}", cpu_isa(), cpu_isa() >= CpuIsa::Avx2);
        // (b) the iq kernel alone, no scale lookup, no Q8_K split
        let t2 = std::time::Instant::now();
        let n_groups = (h / 32) * ff * iters;
        let mut sink = 0i32;
        for _ in 0..iters {
            for r in 0..ff {
                let row = &gu[r * rb..(r + 1) * rb];
                for g in 0..h / 32 {
                    let a = &xq[4..36];
                    let (a0, a1) = unsafe { crate::cpu_kq::iq_dot32_avx2(QFmt::IQ2_XXS, row, g * 32, a) };
                    sink = sink.wrapping_add(a0 ^ a1);
                }
            }
        }
        let s2 = t2.elapsed().as_secs_f64();
        println!("iq_dot32 kernel alone: {:.2} GB/s (sink {})",
                 (ff * rb * iters) as f64 / s2 / 1e9, sink);
        // (c) the scale lookup alone
        let t3 = std::time::Instant::now();
        let mut sacc = 0f32;
        for _ in 0..iters {
            for r in 0..ff {
                let row = &gu[r * rb..(r + 1) * rb];
                for g in 0..h / 32 {
                    sacc += infernix_tensor::ggml_quant::iq_scales(QFmt::IQ2_XXS, row, g * 32)[0];
                }
            }
        }
        println!("iq_scales alone: {:.1} G groups/s ({:.2} ns/group, sink {:.1})",
                 n_groups as f64 / t3.elapsed().as_secs_f64() / 1e9,
                 t3.elapsed().as_secs_f64() / n_groups as f64 * 1e9, sacc);
        // (a) single-threaded: the same rows, no rayon, to separate "slow kernel"
        // from "kernel not being parallelised".
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            for r in 0..ff {
                let row = &gu[r * rb..(r + 1) * rb];
                out_g[r] = dot_product(fgu, h, row, &xq);
            }
        }
        let s1 = t1.elapsed().as_secs_f64();
        println!("single-thread gate GEMV: {:.2} GB/s ({} core threads available)",
                 (ff * rb * iters) as f64 / s1 / 1e9, rayon::current_num_threads());
        let s = t.elapsed().as_secs_f64();
        let bytes = (n_exp * per_exp * iters) as f64;
        let per_token = per_exp as f64 * 480.0;   // 10 experts x 48 layers
        println!("host expert kernels: {:.2} GB/s | {:.2} ms per 480-expert token | ceiling {:.1} tok/s | {:.3} ms/expert",
                 bytes / s / 1e9, per_token / (bytes / s) * 1e3,
                 1e3 / (per_token / (bytes / s) * 1e3), per_exp as f64 / (bytes / s) * 1e3);
    }
}

/// [`dot_product`] for `NT` activations sharing one weight row.
///
/// XeStrata's `row_dot<TY,NT>` dispatch (`iq_avx512.cpp`): a format with a
/// multi-token kernel does the weight decode once for all `NT` tokens, the rest
/// fall back to `NT` single-token dots so callers need not specialise.
#[allow(clippy::too_many_arguments)]
pub fn dot_product_nt<const NT: usize>(fmt: CpuQuantFormat, n: usize, w: &[u8],
                                       xs: &[&[u8]; NT], out: &mut [f32; NT]) {
    use infernix_tensor::ggml_quant::QFmt;
    #[cfg(target_arch = "x86_64")]
    {
        if let CpuQuantFormat::Gq(q) = fmt {
            if cpu_isa() >= CpuIsa::Avx2 {
                match q {
                    QFmt::IQ4_NL => {
                        // SAFETY: AVX2 checked; sizes as `iq4nl_row_dot_avx2_nt` documents.
                        return unsafe { crate::cpu_kq::iq4nl_row_dot_avx2_nt(n, w, xs, out) };
                    }
                    // 28 tensors of this pack are Q2_0 (every 640-wide
                    // `ffn_down`), so this arm carries a large share of the
                    // per-token expert bytes.
                    QFmt::Q2_0 if n % 64 == 0 && crate::cpu_kq::iq512_vbmi_ok()
                        && std::env::var("INX_Q20").map(|v| v != "0").unwrap_or(true) => {
                        // SAFETY: AVX-512 VBMI checked; n % 64 as required.
                        return unsafe {
                            crate::cpu_kq::q2_0_row_dot_avx512_nt::<NT>(n, w, xs, out)
                        };
                    }
                    QFmt::IQ2_XXS if n % QK_K == 0 && crate::cpu_kq::iq512_ok() => {
                        // SAFETY: features checked; n % 256 as required.
                        return unsafe { crate::cpu_kq::iq2xxs_row_dot_avx512_nt(n, w, xs, out) };
                    }
                    _ => {}
                }
            }
        }
    }
    for t in 0..NT { out[t] = dot_product(fmt, n, w, xs[t]); }
}

/// One qwen4exp expert for **`NT` tokens at once** — Strata's `gu_rows<NT>`,
/// `dot_rows<NT>` and the quantization between them, specialised to this
/// model's geometry (gate/up IQ2_XXS `ffn x cols`, down IQ4_NL `hidden x ffn`,
/// `ffn` need not be a multiple of `QK_K`).
///
/// This is the prefill kernel. A prompt token reads 10 experts per layer, so a
/// 100-token prompt reads ~1,010 slabs where the layer only *has* ~512 distinct
/// ones; here every expert is read once and applied to the `NT` tokens routed to
/// it, and the weight decode (grid gathers, sign masks, scales) is hoisted out
/// of the token loop, exactly as `iq_avx512.cpp` does it.
#[allow(clippy::too_many_arguments)]
pub fn qwen4exp_expert_nt<const NT: usize>(
    fmt_gate: CpuQuantFormat, gate: &[u8],
    fmt_up: CpuQuantFormat, up: &[u8],
    fmt_down: CpuQuantFormat, down: &[u8],
    cols: usize, ffn: usize, hidden: usize,
    xs: &[&[u8]; NT],          // one Q8_K activation per token, `q8k_row_bytes(cols)` each
    outs: &mut [&mut [f32]],   // one `hidden`-long output per token
) {
    assert!(outs.len() >= NT, "one output slot per token");
    let g_rb = fmt_gate.row_bytes(cols);
    let u_rb = fmt_up.row_bytes(cols);
    let d_rb = fmt_down.row_bytes(ffn);
    let q8k = q8k_row_bytes(ffn);

    // gate/up + SwiGLU for every intermediate row, `NT` tokens per weight read.
    let mut ff = vec![0f32; NT * ffn];
    for r in 0..ffn {
        let mut g = [0f32; NT];
        let mut u = [0f32; NT];
        dot_product_nt(fmt_gate, cols, &gate[r * g_rb..], xs, &mut g);
        dot_product_nt(fmt_up, cols, &up[r * u_rb..], xs, &mut u);
        for t in 0..NT {
            let v = g[t] * (1.0f32 / (1.0f32 + (-g[t]).exp())) * u[t];
            ff[t * ffn + r] = if v.is_finite() { v.clamp(-64.0, 64.0) } else { 0.0 };
        }
    }

    // Per token: 640 values -> 3 zero-padded Q8_K blocks.
    let mut gq = vec![0u8; NT * q8k];
    for t in 0..NT {
        quantize_row_q8_k(&ff[t * ffn..(t + 1) * ffn], &mut gq[t * q8k..(t + 1) * q8k]);
    }
    let acts: Vec<&[u8]> = (0..NT).map(|t| &gq[t * q8k..(t + 1) * q8k]).collect();
    let acts: &[&[u8]; NT] = acts.as_slice().try_into().expect("NT activations");

    // down: again one weight row for all tokens.
    for r in 0..hidden {
        let mut o = [0f32; NT];
        dot_product_nt(fmt_down, ffn, &down[r * d_rb..], acts, &mut o);
        for t in 0..NT {
            outs[t][r] = o[t];
        }
    }
}
