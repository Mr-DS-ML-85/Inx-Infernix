//! Exact decoders for every GGML weight type, on the CPU and (as CUDA source)
//! on the GPU.
//!
//! The unit of decoding is a 32-weight group: `decode32(fmt, row, k0)` returns
//! weights `k0..k0+32` of one row (k0 % 32 == 0). Every GGML block size is a
//! multiple of 32, so a GEMV/GEMM can walk any format at the same granularity
//! and a weight never has to be re-quantized to reach a kernel. The CUDA twin
//! (`cuda_source()`) must decode bit-identically; `gq_deq32` there and
//! `decode32` here are kept in the same order, format by format. The `code`
//! of each format is shared with that source and with `PREFILL_KERNEL`.

use crate::ggml_grids::*;

/// A GGML weight encoding, keyed by its GGUF type.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QFmt {
    F32, Q8_0, Q5_0, Q4_K, Q6_K,
    Q4_0, Q4_1, Q5_1, Q2_K, Q3_K, Q5_K,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_NL, IQ4_XS,
    TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0,
}

pub const ALL: [QFmt; 26] = [
    QFmt::F32, QFmt::Q8_0, QFmt::Q5_0, QFmt::Q4_K, QFmt::Q6_K,
    QFmt::Q4_0, QFmt::Q4_1, QFmt::Q5_1, QFmt::Q2_K, QFmt::Q3_K, QFmt::Q5_K,
    QFmt::IQ2_XXS, QFmt::IQ2_XS, QFmt::IQ2_S, QFmt::IQ3_XXS, QFmt::IQ3_S, QFmt::IQ1_S,
    QFmt::IQ1_M, QFmt::IQ4_NL, QFmt::IQ4_XS,
    QFmt::TQ1_0, QFmt::TQ2_0, QFmt::MXFP4, QFmt::NVFP4, QFmt::Q1_0, QFmt::Q2_0,
];

impl QFmt {
    /// Format id in the CUDA decoder; 0..=4 predate it and match `PREFILL_KERNEL`.
    pub fn code(self) -> i32 {
        ALL.iter().position(|&f| f == self).unwrap() as i32
    }

    /// GGUF `ggml_type` id.
    pub fn ggml_type(self) -> u32 {
        match self {
            QFmt::F32 => 0, QFmt::Q4_0 => 2, QFmt::Q4_1 => 3, QFmt::Q5_0 => 6, QFmt::Q5_1 => 7,
            QFmt::Q8_0 => 8, QFmt::Q2_K => 10, QFmt::Q3_K => 11, QFmt::Q4_K => 12,
            QFmt::Q5_K => 13, QFmt::Q6_K => 14, QFmt::IQ2_XXS => 16, QFmt::IQ2_XS => 17,
            QFmt::IQ3_XXS => 18, QFmt::IQ1_S => 19, QFmt::IQ4_NL => 20, QFmt::IQ3_S => 21,
            QFmt::IQ2_S => 22, QFmt::IQ4_XS => 23, QFmt::IQ1_M => 29, QFmt::TQ1_0 => 34,
            QFmt::TQ2_0 => 35, QFmt::MXFP4 => 39, QFmt::NVFP4 => 40, QFmt::Q1_0 => 41,
            QFmt::Q2_0 => 42,
        }
    }

    /// The block format of a loaded tensor's dtype, if it is one we decode.
    pub fn from_dtype(d: infernix_core::DType) -> Option<Self> {
        use infernix_core::DType as D;
        Some(match d {
            D::F32 => QFmt::F32, D::Q8_0 => QFmt::Q8_0, D::Q5_0 => QFmt::Q5_0,
            D::Q4_K | D::Q4_K_M | D::Q4_K_S => QFmt::Q4_K, D::Q6_K => QFmt::Q6_K,
            D::Q4_0 => QFmt::Q4_0, D::Q4_1 => QFmt::Q4_1, D::Q5_1 => QFmt::Q5_1,
            D::Q2_K => QFmt::Q2_K, D::Q3_K => QFmt::Q3_K, D::Q5_K => QFmt::Q5_K,
            D::IQ2_XXS => QFmt::IQ2_XXS, D::IQ2_XS => QFmt::IQ2_XS, D::IQ2_S => QFmt::IQ2_S,
            D::IQ3_XXS => QFmt::IQ3_XXS, D::IQ3_S => QFmt::IQ3_S, D::IQ1_S => QFmt::IQ1_S,
            D::IQ1_M => QFmt::IQ1_M, D::IQ4_NL => QFmt::IQ4_NL, D::IQ4_XS => QFmt::IQ4_XS,
            D::TQ1_0 => QFmt::TQ1_0, D::TQ2_0 => QFmt::TQ2_0, D::MXFP4 => QFmt::MXFP4,
            D::NVFP4 => QFmt::NVFP4, D::Q1_0 => QFmt::Q1_0, D::Q2_0 => QFmt::Q2_0,
            _ => return None,
        })
    }

    pub fn from_ggml_type(t: u32) -> Option<Self> {
        ALL.iter().copied().find(|f| f.ggml_type() == t)
    }

    /// Weights per block.
    pub fn block_weights(self) -> usize {
        match self {
            QFmt::F32 => 32,
            QFmt::Q8_0 | QFmt::Q5_0 | QFmt::Q4_0 | QFmt::Q4_1 | QFmt::Q5_1
            | QFmt::IQ4_NL | QFmt::MXFP4 => 32,
            QFmt::NVFP4 | QFmt::Q2_0 => 64,
            QFmt::Q1_0 => 128,
            _ => 256,
        }
    }

    /// Bytes per block (the `block_*` struct size in ggml-common.h).
    pub fn block_bytes(self) -> usize {
        match self {
            QFmt::F32 => 128,
            QFmt::Q4_0 => 18, QFmt::Q4_1 => 20, QFmt::Q5_0 => 22, QFmt::Q5_1 => 24,
            QFmt::Q8_0 => 34, QFmt::Q2_K => 84, QFmt::Q3_K => 110, QFmt::Q4_K => 144,
            QFmt::Q5_K => 176, QFmt::Q6_K => 210, QFmt::IQ2_XXS => 66, QFmt::IQ2_XS => 74,
            QFmt::IQ2_S => 82, QFmt::IQ3_XXS => 98, QFmt::IQ3_S => 110, QFmt::IQ1_S => 50,
            QFmt::IQ1_M => 56, QFmt::IQ4_NL => 18, QFmt::IQ4_XS => 136, QFmt::TQ1_0 => 54,
            QFmt::TQ2_0 => 66, QFmt::MXFP4 => 17, QFmt::NVFP4 => 36, QFmt::Q1_0 => 18,
            QFmt::Q2_0 => 18,
        }
    }

    /// Bytes of one row of `cols` weights (`cols % block_weights == 0`).
    pub fn row_bytes(self, cols: usize) -> usize {
        cols / self.block_weights() * self.block_bytes()
    }

    pub fn bits_per_weight(self) -> f32 {
        self.block_bytes() as f32 * 8.0 / self.block_weights() as f32
    }
}

pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// E2M1 values doubled, shared by MXFP4 and NVFP4.
const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const IQ1_DELTA: f32 = 0.125;

#[inline] fn h(b: &[u8], o: usize) -> f32 { half::f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }
#[inline] fn u16le(b: &[u8], o: usize) -> u32 { u16::from_le_bytes([b[o], b[o + 1]]) as u32 }
#[inline] fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }
#[inline] fn sgn(signs: u32, j: usize) -> f32 { if (signs >> j) & 1 != 0 { -1.0 } else { 1.0 } }
#[inline] fn g8(grid: u64, j: usize) -> f32 { ((grid >> (8 * j)) & 0xFF) as f32 }
#[inline] fn g4(grid: u32, j: usize) -> f32 { ((grid >> (8 * j)) & 0xFF) as f32 }

/// Scale/min pair `j` of the 12-byte K-quant scale array (Q4_K / Q5_K).
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32,
         ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32)
    }
}

/// `x * 2^-128 * 2` for an E8M0 exponent, halved to match `KVALUES_FP4`.
#[inline]
fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 { 0x0020_0000u32 << x } else { (x as u32 - 1) << 23 };
    f32::from_bits(bits)
}

/// UE4M3 scale (bias 7), halved to match `KVALUES_FP4`.
#[inline]
fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F { return 0.0; }
    let e = ((x >> 3) & 0xF) as i32;
    let m = (x & 7) as f32;
    let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    raw * 0.5
}

/// Decode weights `k0..k0+32` of `row` (the whole row's bytes).
pub fn decode32(fmt: QFmt, row: &[u8], k0: usize, y: &mut [f32; 32]) {
    debug_assert_eq!(k0 % 32, 0);
    let bw = fmt.block_weights();
    let b = &row[(k0 / bw) * fmt.block_bytes()..];
    let sub = (k0 % bw) / 32;
    match fmt {
        QFmt::F32 => {
            for j in 0..32 {
                let o = (k0 + j) * 4;
                y[j] = f32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
            }
        }
        QFmt::Q8_0 => {
            let d = h(b, 0);
            for j in 0..32 { y[j] = d * (b[2 + j] as i8) as f32; }
        }
        QFmt::Q5_0 | QFmt::Q5_1 => {
            let (d, m, qh, qs) = if fmt == QFmt::Q5_0 { (h(b, 0), -16.0 * h(b, 0), u32le(b, 2), 6) }
                                 else { (h(b, 0), h(b, 2), u32le(b, 4), 8) };
            for j in 0..16 {
                let x0 = (b[qs + j] & 0xF) as u32 | (((qh >> j) & 1) << 4);
                let x1 = (b[qs + j] >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4);
                y[j] = d * x0 as f32 + m;
                y[j + 16] = d * x1 as f32 + m;
            }
        }
        QFmt::Q4_0 | QFmt::Q4_1 => {
            let (d, m, qs) = if fmt == QFmt::Q4_0 { (h(b, 0), -8.0 * h(b, 0), 2) } else { (h(b, 0), h(b, 2), 4) };
            for j in 0..16 {
                y[j] = d * (b[qs + j] & 0xF) as f32 + m;
                y[j + 16] = d * (b[qs + j] >> 4) as f32 + m;
            }
        }
        QFmt::Q4_K => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            let (sc, mn) = scale_min_k4(sub, &b[4..16]);
            let (ds, dm) = (d * sc, dmin * mn);
            let qs = &b[16 + 32 * (sub / 2)..];
            let shift = (sub & 1) * 4;
            for j in 0..32 { y[j] = ds * ((qs[j] >> shift) & 0xF) as f32 - dm; }
        }
        QFmt::Q5_K => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            let (sc, mn) = scale_min_k4(sub, &b[4..16]);
            let (ds, dm) = (d * sc, dmin * mn);
            let (qh, ql) = (&b[16..48], &b[48 + 32 * (sub / 2)..]);
            let (shift, u) = ((sub & 1) * 4, 1u8 << sub);
            for j in 0..32 {
                let q = ((ql[j] >> shift) & 0xF) + if qh[j] & u != 0 { 16 } else { 0 };
                y[j] = ds * q as f32 - dm;
            }
        }
        QFmt::Q6_K => {
            let (hh, qq) = (sub / 4, sub % 4);
            let ql = &b[64 * hh..];
            let qh = &b[128 + 32 * hh..];
            let sc = &b[192 + 8 * hh..];
            let d = h(b, 208);
            let (lo_off, lo_shift, hi_shift) = ((qq & 1) * 32, (qq >> 1) * 4, qq * 2);
            for l in 0..32 {
                let q = ((ql[l + lo_off] >> lo_shift) & 0xF) as i32 | ((((qh[l] >> hi_shift) & 3) as i32) << 4);
                y[l] = d * (sc[l / 16 + 2 * qq] as i8) as f32 * (q - 32) as f32;
            }
        }
        QFmt::Q2_K => {
            let (d, dmin) = (h(b, 80), h(b, 82));
            let (n, j) = (sub / 4, sub % 4);
            let q = &b[16 + 32 * n..];
            let shift = 2 * j;
            for half in 0..2 {
                let sc = b[8 * n + 2 * j + half];
                let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                for l in 0..16 {
                    y[16 * half + l] = dl * ((q[16 * half + l] >> shift) & 3) as f32 - ml;
                }
            }
        }
        QFmt::Q3_K => {
            let d = h(b, 108);
            let (hm, q0, s) = (&b[0..32], &b[32..96], &b[96..108]);
            let (n, j) = (sub / 4, sub % 4);
            let q = &q0[32 * n..];
            let (shift, m) = (2 * j, 1u8 << (4 * n + j));
            for half in 0..2 {
                let is = 8 * n + 2 * j + half;
                // 6-bit scale `is`: low 4 bits from s[is % 8] (nibble is / 8),
                // high 2 bits from s[8 + is % 4] (pair is / 4).
                let lo = (s[is % 8] >> (4 * (is / 8))) & 0xF;
                let hi = (s[8 + is % 4] >> (2 * (is / 4))) & 3;
                let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
                for l in 0..16 {
                    let k = 16 * half + l;
                    let v = ((q[k] >> shift) & 3) as i32 - if hm[k] & m != 0 { 0 } else { 4 };
                    y[k] = dl * v as f32;
                }
            }
        }
        QFmt::IQ2_XXS => {
            let d = h(b, 0);
            let o = 2 + 8 * sub;
            let aux1 = u32le(b, o + 4);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[b[o + l] as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize] as u32;
                for j in 0..8 { y[8 * l + j] = db * g8(grid, j) * sgn(signs, j); }
            }
        }
        QFmt::IQ2_XS => {
            let d = h(b, 0);
            let sc = b[66 + sub];
            let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            for l in 0..4 {
                let q = u16le(b, 2 + 2 * (4 * sub + l));
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize] as u32;
                for j in 0..8 { y[8 * l + j] = db[l / 2] * g8(grid, j) * sgn(signs, j); }
            }
        }
        QFmt::IQ2_S => {
            let d = h(b, 0);
            let (qs, signs, qh, sc) = (&b[2 + 4 * sub..], &b[34 + 4 * sub..], b[66 + sub] as usize, b[74 + sub]);
            let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
            for l in 0..4 {
                let grid = IQ2S_GRID[qs[l] as usize | ((qh << (8 - 2 * l)) & 0x300)];
                for j in 0..8 { y[8 * l + j] = db[l / 2] * g8(grid, j) * sgn(signs[l] as u32, j); }
            }
        }
        QFmt::IQ3_XXS => {
            let d = h(b, 0);
            let qs = &b[2 + 8 * sub..];
            let aux = u32le(b, 66 + 4 * sub);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32;
                let (g1, g2) = (IQ3XXS_GRID[qs[2 * l] as usize], IQ3XXS_GRID[qs[2 * l + 1] as usize]);
                for j in 0..4 {
                    y[8 * l + j] = db * g4(g1, j) * sgn(signs, j);
                    y[8 * l + 4 + j] = db * g4(g2, j) * sgn(signs, j + 4);
                }
            }
        }
        QFmt::IQ3_S => {
            let d = h(b, 0);
            let qs = &b[2 + 8 * sub..];
            let qh = b[66 + sub] as usize;
            let signs = &b[74 + 4 * sub..];
            let db = d * (1 + 2 * ((b[106 + sub / 2] >> (4 * (sub & 1))) & 0xF) as i32) as f32;
            for l in 0..4 {
                let g1 = IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)];
                let g2 = IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)];
                for j in 0..4 {
                    y[8 * l + j] = db * g4(g1, j) * sgn(signs[l] as u32, j);
                    y[8 * l + 4 + j] = db * g4(g2, j) * sgn(signs[l] as u32, j + 4);
                }
            }
        }
        QFmt::IQ1_S => {
            let d = h(b, 0);
            let qh = u16le(b, 34 + 2 * sub);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -IQ1_DELTA } else { IQ1_DELTA };
            for l in 0..4 {
                let idx = b[2 + 4 * sub + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx];
                for j in 0..8 { y[8 * l + j] = dl * (((grid >> (8 * j)) as u8 as i8) as f32 + delta); }
            }
        }
        QFmt::IQ1_M => {
            let sc = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
            let s16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            let d = half::f16::from_bits(s16 as u16).to_f32();
            let s = sc[sub / 2];
            let dl = [d * (2 * ((s >> (6 * (sub % 2))) & 7) + 1) as f32,
                      d * (2 * ((s >> (6 * (sub % 2) + 3)) & 7) + 1) as f32];
            let qs = &b[4 * sub..];
            let (qh0, qh1) = (b[32 + 2 * sub] as usize, b[33 + 2 * sub] as usize);
            let idx = [qs[0] as usize | ((qh0 << 8) & 0x700), qs[1] as usize | ((qh0 << 4) & 0x700),
                       qs[2] as usize | ((qh1 << 8) & 0x700), qs[3] as usize | ((qh1 << 4) & 0x700)];
            let dbit = [qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80];
            for l in 0..4 {
                let delta = if dbit[l] != 0 { -IQ1_DELTA } else { IQ1_DELTA };
                let grid = IQ1S_GRID[idx[l]];
                for j in 0..8 { y[8 * l + j] = dl[l / 2] * (((grid >> (8 * j)) as u8 as i8) as f32 + delta); }
            }
        }
        QFmt::IQ4_NL | QFmt::IQ4_XS => {
            let (dl, qs) = if fmt == QFmt::IQ4_NL { (h(b, 0), &b[2..18]) } else {
                let sh = u16le(b, 2);
                let ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) as u32 | (((sh >> (2 * sub)) & 3) << 4);
                (h(b, 0) * (ls as i32 - 32) as f32, &b[8 + 16 * sub..])
            };
            for j in 0..16 {
                y[j] = dl * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
                y[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
        QFmt::TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            let d = h(b, 52);
            for j in 0..32 {
                let e = 32 * sub + j;
                let (byte, n) = if e < 160 { (b[e % 32], e / 32) }
                    else if e < 240 { (b[32 + (e - 160) % 16], (e - 160) / 16) }
                    else { (b[48 + (e - 240) % 4], (e - 240) / 4) };
                let q = byte.wrapping_mul(POW3[n]);
                let xi = ((q as u16 * 3) >> 8) as i32;
                y[j] = (xi - 1) as f32 * d;
            }
        }
        QFmt::TQ2_0 => {
            let d = h(b, 64);
            let (chunk, l) = (sub / 4, sub % 4);
            for m in 0..32 { y[m] = (((b[32 * chunk + m] >> (2 * l)) & 3) as i32 - 1) as f32 * d; }
        }
        QFmt::MXFP4 => {
            let d = e8m0_half(b[0]);
            for j in 0..16 {
                y[j] = KVALUES_FP4[(b[1 + j] & 0xF) as usize] as f32 * d;
                y[j + 16] = KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
            }
        }
        QFmt::NVFP4 => {
            for half in 0..2 {
                let s = 2 * sub + half;
                let ds = ue4m3_half(b[s]);
                let qs = &b[4 + 8 * s..];
                for j in 0..8 {
                    y[16 * half + j] = KVALUES_FP4[(qs[j] & 0xF) as usize] as f32 * ds;
                    y[16 * half + j + 8] = KVALUES_FP4[(qs[j] >> 4) as usize] as f32 * ds;
                }
            }
        }
        QFmt::Q1_0 => {
            let d = h(b, 0);
            for j in 0..32 {
                let e = 32 * sub + j;
                y[j] = if (b[2 + e / 8] >> (e % 8)) & 1 != 0 { d } else { -d };
            }
        }
        QFmt::Q2_0 => {
            let d = h(b, 0);
            for j in 0..32 {
                let e = 32 * sub + j;
                y[j] = (((b[2 + e / 4] >> (2 * (e % 4))) & 3) as i32 - 1) as f32 * d;
            }
        }
    }
}

/// Whether `decode32_i8` handles `fmt` (the codebook / non-linear formats).
pub fn has_i8_codes(fmt: QFmt) -> bool {
    matches!(fmt, QFmt::IQ1_S | QFmt::IQ1_M | QFmt::IQ2_XXS | QFmt::IQ2_XS | QFmt::IQ2_S
                | QFmt::IQ3_XXS | QFmt::IQ3_S | QFmt::IQ4_XS | QFmt::IQ4_NL)
}

/// Weights `k0..k0+32` of `row` as exact integers: weight `j` equals
/// `scale[j / 16] * codes[j]`, with |code| <= 127, for the formats
/// `has_i8_codes` accepts. IQ1's +-1/8 delta is folded in by scaling codes by
/// 8 (`8 g +- 1`, scale / 8). Integer codes let a CPU kernel dot them against
/// int8 activations instead of widening every weight to f32.
pub fn decode32_i8(fmt: QFmt, row: &[u8], k0: usize, c: &mut [i8; 32]) -> [f32; 2] {
    debug_assert_eq!(k0 % 32, 0);
    let bw = fmt.block_weights();
    let b = &row[(k0 / bw) * fmt.block_bytes()..];
    let sub = (k0 % bw) / 32;
    // `grid` bytes with the `signs` bits negated.
    let put8 = |c: &mut [i8; 32], at: usize, grid: u64, signs: u32| {
        for j in 0..8 {
            let v = ((grid >> (8 * j)) & 0xFF) as i8;
            c[at + j] = if (signs >> j) & 1 != 0 { -v } else { v };
        }
    };
    match fmt {
        QFmt::IQ2_XXS => {
            let o = 2 + 8 * sub;
            let aux1 = u32le(b, o + 4);
            for l in 0..4 {
                put8(c, 8 * l, IQ2XXS_GRID[b[o + l] as usize], KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize] as u32);
            }
        }
        QFmt::IQ2_XS => {
            for l in 0..4 {
                let q = u16le(b, 2 + 2 * (4 * sub + l));
                put8(c, 8 * l, IQ2XS_GRID[(q & 511) as usize], KSIGNS_IQ2XS[(q >> 9) as usize] as u32);
            }
        }
        QFmt::IQ2_S => {
            let (qs, signs, qh) = (&b[2 + 4 * sub..], &b[34 + 4 * sub..], b[66 + sub] as usize);
            for l in 0..4 {
                put8(c, 8 * l, IQ2S_GRID[qs[l] as usize | ((qh << (8 - 2 * l)) & 0x300)], signs[l] as u32);
            }
        }
        QFmt::IQ3_XXS => {
            let qs = &b[2 + 8 * sub..];
            let aux = u32le(b, 66 + 4 * sub);
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32;
                let g = IQ3XXS_GRID[qs[2 * l] as usize] as u64 | (IQ3XXS_GRID[qs[2 * l + 1] as usize] as u64) << 32;
                put8(c, 8 * l, g, signs);
            }
        }
        QFmt::IQ3_S => {
            let qs = &b[2 + 8 * sub..];
            let qh = b[66 + sub] as usize;
            let signs = &b[74 + 4 * sub..];
            for l in 0..4 {
                let g1 = IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)] as u64;
                let g2 = IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)] as u64;
                put8(c, 8 * l, g1 | g2 << 32, signs[l] as u32);
            }
        }
        QFmt::IQ1_S => {
            let qh = u16le(b, 34 + 2 * sub);
            let dsign: i8 = if qh & 0x8000 != 0 { -1 } else { 1 };
            for l in 0..4 {
                let grid = IQ1S_GRID[b[2 + 4 * sub + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
                for j in 0..8 { c[8 * l + j] = 8 * ((grid >> (8 * j)) as u8 as i8) + dsign; }
            }
        }
        QFmt::IQ1_M => {
            let qs = &b[4 * sub..];
            let (qh0, qh1) = (b[32 + 2 * sub] as usize, b[33 + 2 * sub] as usize);
            let idx = [qs[0] as usize | ((qh0 << 8) & 0x700), qs[1] as usize | ((qh0 << 4) & 0x700),
                       qs[2] as usize | ((qh1 << 8) & 0x700), qs[3] as usize | ((qh1 << 4) & 0x700)];
            let dbit = [qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80];
            for l in 0..4 {
                let dsign: i8 = if dbit[l] != 0 { -1 } else { 1 };
                let grid = IQ1S_GRID[idx[l]];
                for j in 0..8 { c[8 * l + j] = 8 * ((grid >> (8 * j)) as u8 as i8) + dsign; }
            }
        }
        QFmt::IQ4_NL | QFmt::IQ4_XS => {
            let qs = if fmt == QFmt::IQ4_NL { &b[2..18] } else { &b[8 + 16 * sub..] };
            for j in 0..16 {
                c[j] = KVALUES_IQ4NL[(qs[j] & 0xF) as usize];
                c[j + 16] = KVALUES_IQ4NL[(qs[j] >> 4) as usize];
            }
        }
        _ => panic!("decode32_i8: {fmt:?} has no integer codes"),
    }
    iq_scales(fmt, row, k0)
}

/// f16 bits -> f32 by table: `half`'s portable conversion is a software
/// routine unless the crate is built for F16C, and kernels call this per 32
/// weights.
#[inline(always)]
fn hf(b: &[u8], o: usize) -> f32 {
    static T: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| (0..=u16::MAX).map(|v| half::f16::from_bits(v).to_f32()).collect());
    t[u16::from_le_bytes([b[o], b[o + 1]]) as usize]
}

/// The two per-16 scales `decode32_i8` pairs with its codes.
#[inline(always)]
pub fn iq_scales(fmt: QFmt, row: &[u8], k0: usize) -> [f32; 2] {
    let h = hf;
    let bw = fmt.block_weights();
    let b = &row[(k0 / bw) * fmt.block_bytes()..];
    let sub = (k0 % bw) / 32;
    match fmt {
        QFmt::IQ2_XXS => {
            let db = h(b, 0) * (0.5 + (u32le(b, 2 + 8 * sub + 4) >> 28) as f32) * 0.25;
            [db, db]
        }
        QFmt::IQ2_XS | QFmt::IQ2_S => {
            let (d, sc) = (h(b, 0), b[if fmt == QFmt::IQ2_XS { 66 } else { 74 } + sub]);
            [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25]
        }
        QFmt::IQ3_XXS => {
            let db = h(b, 0) * (0.5 + (u32le(b, 66 + 4 * sub) >> 28) as f32) * 0.5;
            [db, db]
        }
        QFmt::IQ3_S => {
            let db = h(b, 0) * (1 + 2 * ((b[106 + sub / 2] >> (4 * (sub & 1))) & 0xF) as i32) as f32;
            [db, db]
        }
        QFmt::IQ1_S => {
            let dl = h(b, 0) * (2 * ((u16le(b, 34 + 2 * sub) >> 12) & 7) + 1) as f32 * 0.125;
            [dl, dl]
        }
        QFmt::IQ1_M => {
            let sc = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
            let s16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            let d = half::f16::from_bits(s16 as u16).to_f32() * 0.125;
            let s = sc[sub / 2];
            [d * (2 * ((s >> (6 * (sub % 2))) & 7) + 1) as f32, d * (2 * ((s >> (6 * (sub % 2) + 3)) & 7) + 1) as f32]
        }
        QFmt::IQ4_NL => { let d = h(b, 0); [d, d] }
        QFmt::IQ4_XS => {
            let sh = u16le(b, 2);
            let ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) as u32 | (((sh >> (2 * sub)) & 3) << 4);
            let d = h(b, 0) * (ls as i32 - 32) as f32;
            [d, d]
        }
        _ => panic!("iq_scales: {fmt:?}"),
    }
}

/// Decode a whole tensor of `n` weights stored row-major in `fmt`.
pub fn decode(fmt: QFmt, data: &[u8], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    decode_into(fmt, data, n, &mut out);
    out
}

/// `decode` into a reused buffer (cleared first).
pub fn decode_into(fmt: QFmt, data: &[u8], n: usize, out: &mut Vec<f32>) {
    out.clear();
    out.reserve(n);
    let mut y = [0f32; 32];
    let mut k = 0;
    while k + 32 <= n {
        decode32(fmt, data, k, &mut y);
        out.extend_from_slice(&y);
        k += 32;
    }
    if k < n {
        decode32(fmt, data, k, &mut y);
        out.extend_from_slice(&y[..n - k]);
    }
}

fn table_src(out: &mut String, ty: &str, name: &str, vals: impl Iterator<Item = u64>) {
    use std::fmt::Write;
    let _ = write!(out, "__device__ const {ty} {name}[] = {{");
    for (i, v) in vals.enumerate() {
        if i % 8 == 0 { out.push('\n'); }
        let _ = write!(out, "{v}ull,");
    }
    out.push_str("\n};\n");
}

/// CUDA source of `gq_deq32`, the device twin of [`decode32`], with the IQ
/// codebooks as `__device__` tables. Prepend it to any NVRTC kernel source.
pub fn cuda_source() -> String {
    let mut s = String::with_capacity(160 * 1024);
    table_src(&mut s, "unsigned char", "gq_ksigns", KSIGNS_IQ2XS.iter().map(|&v| v as u64));
    table_src(&mut s, "unsigned long long", "gq_iq2xxs", IQ2XXS_GRID.iter().copied());
    table_src(&mut s, "unsigned long long", "gq_iq2xs", IQ2XS_GRID.iter().copied());
    table_src(&mut s, "unsigned long long", "gq_iq2s", IQ2S_GRID.iter().copied());
    table_src(&mut s, "unsigned int", "gq_iq3xxs", IQ3XXS_GRID.iter().map(|&v| v as u64));
    table_src(&mut s, "unsigned int", "gq_iq3s", IQ3S_GRID.iter().map(|&v| v as u64));
    table_src(&mut s, "unsigned long long", "gq_iq1s", IQ1S_GRID.iter().copied());
    s.push_str(&CUDA_DEQ32.replace("@F32", &QFmt::F32.code().to_string()));
    s
}

/// Format codes in `CUDA_DEQ32` follow `ALL` (F32=0 ... Q2_0=25).
const CUDA_DEQ32: &str = r#"
__device__ __forceinline__ float gq_h(const unsigned char* p) {
    unsigned short u = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f;
}
__device__ __forceinline__ unsigned int gq_u16(const unsigned char* p) { return (unsigned int)p[0] | ((unsigned int)p[1] << 8); }
__device__ __forceinline__ unsigned int gq_u32(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}
__device__ __forceinline__ float gq_sgn(unsigned int s, int j) { return ((s >> j) & 1) ? -1.0f : 1.0f; }
__device__ __forceinline__ void gq_smk4(int j, const unsigned char* q, float& sc, float& mn) {
    if (j < 4) { sc = (float)(q[j] & 63); mn = (float)(q[j + 4] & 63); }
    else { sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)); mn = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4)); }
}
__device__ __forceinline__ float gq_e8m0_half(unsigned int x) {
    unsigned int bits = x < 2 ? (0x00200000u << x) : ((x - 1) << 23); return __int_as_float((int)bits);
}
__device__ __forceinline__ float gq_ue4m3_half(unsigned int x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF; float m = (float)(x & 7);
    float raw = e == 0 ? ldexpf(m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return raw * 0.5f;
}
__device__ const signed char gq_kv_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
__device__ const signed char gq_kv_fp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
__device__ __forceinline__ int gq_iq4nl(int i) { return gq_kv_iq4nl[i]; }
__device__ __forceinline__ int gq_fp4(int i) { return gq_kv_fp4[i]; }
__device__ __forceinline__ int gq_bw(int f) {
    switch (f) { case 0: case 1: case 2: case 5: case 6: case 7: case 18: case 22: return 32;
                 case 23: case 25: return 64; case 24: return 128; default: return 256; }
}
__device__ __forceinline__ int gq_bb(int f) {
    switch (f) {
        case 0: return 128; case 1: return 34; case 2: return 22; case 3: return 144; case 4: return 210;
        case 5: return 18; case 6: return 20; case 7: return 24; case 8: return 84; case 9: return 110;
        case 10: return 176; case 11: return 66; case 12: return 74; case 13: return 82; case 14: return 98;
        case 15: return 110; case 16: return 50; case 17: return 56; case 18: return 18; case 19: return 136;
        case 20: return 54; case 21: return 66; case 22: return 17; case 23: return 36; default: return 18;
    }
}


// Integer form of a 32-weight group for dp4a: w[j] = d[j/16] * q[j] + m[j/16]
// with q in int8, packed four per int (q4[0..8]). Returns false for formats
// without an integer form (F32). Mirrors gq_deq32 format by format.
__device__ __forceinline__ int gq_pack4(int a, int b, int c, int e) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((e & 0xFF) << 24);
}
// 16-entry int8 codebook lookup on 8 packed nibbles (one int of codes in
// each output lane): bytes are chosen with __byte_perm from the table's low
// and high 8 entries, then picked by each nibble's top bit.
__device__ __forceinline__ void gq_lut16(unsigned int nib8, const unsigned int* t, int& lo4, int& hi4) {
    // nib8 holds 8 nibbles: byte i = (n_{2i+1} << 4) | n_{2i}; we want codes for
    // the low nibbles (lo4) and high nibbles (hi4) of the four bytes.
    const unsigned int lo = nib8 & 0x0F0F0F0Fu, hi = (nib8 >> 4) & 0x0F0F0F0Fu;
    unsigned int r[2];
    const unsigned int src[2] = {lo, hi};
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const unsigned int v = src[k];
        const unsigned int sel = v & 0x07070707u;            // index within an 8-entry half
        const unsigned int sel4 = (sel & 0x7u) | ((sel >> 4) & 0x70u) | ((sel >> 8) & 0x700u) | ((sel >> 12) & 0x7000u);
        const unsigned int a = __byte_perm(t[0], t[1], sel4);  // entries 0..7
        const unsigned int c = __byte_perm(t[2], t[3], sel4);  // entries 8..15
        const unsigned int top = v & 0x08080808u;               // nibble bit 3 per byte
        const unsigned int mask = (top >> 3) * 0xFFu;           // 0xFF where entry >= 8
        r[k] = (a & ~mask) | (c & mask);
    }
    lo4 = (int)r[0]; hi4 = (int)r[1];
}
__device__ __forceinline__ unsigned int gq_ld32u(const unsigned char* p) {   // 2-byte aligned
    return gq_u16(p) | (gq_u16(p + 2) << 16);
}
__device__ const unsigned int gq_kv_iq4nl_w[4] = {0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u};
__device__ const unsigned int gq_kv_fp4_w[4]   = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};

__device__ __forceinline__ bool gq_deq32_i8(int fmt, const unsigned char* row, int k0,
                                            int* q4, float* d, float* m) {
    if (fmt == @F32) return false;
    const int bw = gq_bw(fmt);
    const unsigned char* b = row + (size_t)(k0 / bw) * gq_bb(fmt);
    const int sub = (k0 % bw) / 32;
    // Packed fast path for nibble formats: 16 code bytes -> 8 code words.
    if (fmt == 5 || fmt == 6 || fmt == 18 || fmt == 19 || fmt == 22) {
        const unsigned char* qs; m[0] = m[1] = 0.0f;
        if (fmt == 5)       { d[0] = d[1] = gq_h(b); qs = b + 2; }
        else if (fmt == 6)  { d[0] = d[1] = gq_h(b); m[0] = m[1] = gq_h(b + 2); qs = b + 4; }
        else if (fmt == 18) { d[0] = d[1] = gq_h(b); qs = b + 2; }
        else if (fmt == 19) { unsigned int sh = gq_u16(b + 2); int ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
                              d[0] = d[1] = gq_h(b) * (float)(ls - 32); qs = b + 8 + 16 * sub; }
        else                { d[0] = d[1] = gq_e8m0_half(b[0]); qs = b + 1; }
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            const unsigned int v = (fmt == 22)
                ? ((unsigned int)qs[4*w] | ((unsigned int)qs[4*w+1] << 8) | ((unsigned int)qs[4*w+2] << 16) | ((unsigned int)qs[4*w+3] << 24))
                : gq_ld32u(qs + 4 * w);
            if (fmt == 5 || fmt == 6) {
                const unsigned int lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
                q4[w] = (int)(fmt == 5 ? __vsub4(lo, 0x08080808u) : lo);
                q4[w + 4] = (int)(fmt == 5 ? __vsub4(hi, 0x08080808u) : hi);
            } else {
                int lo4, hi4; gq_lut16(v, fmt == 22 ? gq_kv_fp4_w : gq_kv_iq4nl_w, lo4, hi4);
                q4[w] = lo4; q4[w + 4] = hi4;
            }
        }
        return true;
    }
    signed char q[32];
    m[0] = m[1] = 0.0f;
    switch (fmt) {
    case 1: { d[0] = d[1] = gq_h(b); for (int j = 0; j < 32; j++) q[j] = (signed char)b[2 + j]; } break;
    case 2: { d[0] = d[1] = gq_h(b); unsigned int qh = gq_u32(b + 2);
        for (int j = 0; j < 16; j++) {
            q[j] = (signed char)(((b[6 + j] & 0xF) | (((qh >> j) & 1) << 4)) - 16);
            q[j + 16] = (signed char)(((b[6 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16); } } break;
    case 7: { d[0] = d[1] = gq_h(b); m[0] = m[1] = gq_h(b + 2); unsigned int qh = gq_u32(b + 4);
        for (int j = 0; j < 16; j++) {
            q[j] = (signed char)((b[8 + j] & 0xF) | (((qh >> j) & 1) << 4));
            q[j + 16] = (signed char)((b[8 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4)); } } break;
    case 5: { d[0] = d[1] = gq_h(b);
        for (int j = 0; j < 16; j++) { q[j] = (signed char)((b[2 + j] & 0xF) - 8); q[j + 16] = (signed char)((b[2 + j] >> 4) - 8); } } break;
    case 6: { d[0] = d[1] = gq_h(b); m[0] = m[1] = gq_h(b + 2);
        for (int j = 0; j < 16; j++) { q[j] = (signed char)(b[4 + j] & 0xF); q[j + 16] = (signed char)(b[4 + j] >> 4); } } break;
    case 3: { float sc, mn; gq_smk4(sub, b + 4, sc, mn); d[0] = d[1] = gq_h(b) * sc; m[0] = m[1] = -gq_h(b + 2) * mn;
        const unsigned char* qs = b + 16 + 32 * (sub / 2); int sh = (sub & 1) * 4;
        for (int j = 0; j < 32; j++) q[j] = (signed char)((qs[j] >> sh) & 0xF); } break;
    case 10: { float sc, mn; gq_smk4(sub, b + 4, sc, mn); d[0] = d[1] = gq_h(b) * sc; m[0] = m[1] = -gq_h(b + 2) * mn;
        const unsigned char* qh = b + 16; const unsigned char* ql = b + 48 + 32 * (sub / 2);
        int sh = (sub & 1) * 4; unsigned int u = 1u << sub;
        for (int j = 0; j < 32; j++) q[j] = (signed char)(((ql[j] >> sh) & 0xF) + ((qh[j] & u) ? 16 : 0)); } break;
    case 4: { int hh = sub / 4, qq = sub % 4;
        const unsigned char* ql = b + 64 * hh; const unsigned char* qh = b + 128 + 32 * hh;
        const signed char* sc = (const signed char*)(b + 192) + 8 * hh; float dd = gq_h(b + 208);
        int lo_off = (qq & 1) * 32, lo_sh = (qq >> 1) * 4, hi_sh = qq * 2;
        d[0] = dd * (float)sc[2 * qq]; d[1] = dd * (float)sc[1 + 2 * qq];
        for (int l = 0; l < 32; l++) q[l] = (signed char)((((ql[l + lo_off] >> lo_sh) & 0xF) | (((qh[l] >> hi_sh) & 3) << 4)) - 32); } break;
    case 8: { float dd = gq_h(b + 80), dmin = gq_h(b + 82); int n = sub / 4, j = sub % 4;
        const unsigned char* qq = b + 16 + 32 * n; int sh = 2 * j;
        for (int hf = 0; hf < 2; hf++) { unsigned int sc = b[8 * n + 2 * j + hf];
            d[hf] = dd * (float)(sc & 0xF); m[hf] = -dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; l++) q[16 * hf + l] = (signed char)((qq[16 * hf + l] >> sh) & 3); } } break;
    case 9: { float dd = gq_h(b + 108); const unsigned char* hm = b; const unsigned char* s = b + 96;
        int n = sub / 4, j = sub % 4; const unsigned char* qq = b + 32 + 32 * n; int sh = 2 * j; unsigned int mk = 1u << (4 * n + j);
        for (int hf = 0; hf < 2; hf++) { int is = 8 * n + 2 * j + hf;
            int lo = (s[is % 8] >> (4 * (is / 8))) & 0xF, hi = (s[8 + is % 4] >> (2 * (is / 4))) & 3;
            d[hf] = dd * (float)((lo | (hi << 4)) - 32);
            for (int l = 0; l < 16; l++) { int k = 16 * hf + l; q[k] = (signed char)((int)((qq[k] >> sh) & 3) - ((hm[k] & mk) ? 0 : 4)); } } } break;
    case 11: { float dd = gq_h(b); const unsigned char* o = b + 2 + 8 * sub; unsigned int a1 = gq_u32(o + 4);
        d[0] = d[1] = dd * (0.5f + (float)(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) { unsigned long long g = __ldg(&gq_iq2xxs[o[l]]); unsigned int sg = __ldg(&gq_ksigns[(a1 >> (7 * l)) & 127]);
            for (int j = 0; j < 8; j++) { int v = (int)((g >> (8 * j)) & 0xFF); q[8 * l + j] = (signed char)(((sg >> j) & 1) ? -v : v); } } } break;
    case 12: { float dd = gq_h(b); unsigned int sc = b[66 + sub];
        d[0] = dd * (0.5f + (float)(sc & 0xF)) * 0.25f; d[1] = dd * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) { unsigned int qv = gq_u16(b + 2 + 2 * (4 * sub + l));
            unsigned long long g = __ldg(&gq_iq2xs[qv & 511]); unsigned int sg = __ldg(&gq_ksigns[qv >> 9]);
            for (int j = 0; j < 8; j++) { int v = (int)((g >> (8 * j)) & 0xFF); q[8 * l + j] = (signed char)(((sg >> j) & 1) ? -v : v); } } } break;
    case 13: { float dd = gq_h(b); const unsigned char* qs = b + 2 + 4 * sub; const unsigned char* sg = b + 34 + 4 * sub;
        unsigned int qh = b[66 + sub], sc = b[74 + sub];
        d[0] = dd * (0.5f + (float)(sc & 0xF)) * 0.25f; d[1] = dd * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) { unsigned long long g = __ldg(&gq_iq2s[qs[l] | ((qh << (8 - 2 * l)) & 0x300)]);
            for (int j = 0; j < 8; j++) { int v = (int)((g >> (8 * j)) & 0xFF); q[8 * l + j] = (signed char)(((sg[l] >> j) & 1) ? -v : v); } } } break;
    case 14: { float dd = gq_h(b); const unsigned char* qs = b + 2 + 8 * sub; unsigned int a = gq_u32(b + 66 + 4 * sub);
        d[0] = d[1] = dd * (0.5f + (float)(a >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) { unsigned int sg = __ldg(&gq_ksigns[(a >> (7 * l)) & 127]);
            unsigned int g1 = __ldg(&gq_iq3xxs[qs[2 * l]]), g2 = __ldg(&gq_iq3xxs[qs[2 * l + 1]]);
            for (int j = 0; j < 4; j++) { int v1 = (int)((g1 >> (8 * j)) & 0xFF), v2 = (int)((g2 >> (8 * j)) & 0xFF);
                q[8 * l + j] = (signed char)(((sg >> j) & 1) ? -v1 : v1);
                q[8 * l + 4 + j] = (signed char)(((sg >> (j + 4)) & 1) ? -v2 : v2); } } } break;
    case 15: { float dd = gq_h(b); const unsigned char* qs = b + 2 + 8 * sub; unsigned int qh = b[66 + sub];
        const unsigned char* sg = b + 74 + 4 * sub;
        d[0] = d[1] = dd * (float)(1 + 2 * ((b[106 + sub / 2] >> (4 * (sub & 1))) & 0xF));
        for (int l = 0; l < 4; l++) { unsigned int g1 = __ldg(&gq_iq3s[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)]);
            unsigned int g2 = __ldg(&gq_iq3s[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)]);
            for (int j = 0; j < 4; j++) { int v1 = (int)((g1 >> (8 * j)) & 0xFF), v2 = (int)((g2 >> (8 * j)) & 0xFF);
                q[8 * l + j] = (signed char)(((sg[l] >> j) & 1) ? -v1 : v1);
                q[8 * l + 4 + j] = (signed char)(((sg[l] >> (j + 4)) & 1) ? -v2 : v2); } } } break;
    case 16: { float dd = gq_h(b); unsigned int qh = gq_u16(b + 34 + 2 * sub);
        d[0] = d[1] = dd * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f; int dl = (qh & 0x8000) ? -1 : 1;
        for (int l = 0; l < 4; l++) { unsigned long long g = __ldg(&gq_iq1s[b[2 + 4 * sub + l] | (((qh >> (3 * l)) & 7) << 8)]);
            for (int j = 0; j < 8; j++) q[8 * l + j] = (signed char)(8 * (int)(signed char)((g >> (8 * j)) & 0xFF) + dl); } } break;
    case 17: { unsigned int sc0 = gq_u16(b + 48), sc1 = gq_u16(b + 50), sc2 = gq_u16(b + 52), sc3 = gq_u16(b + 54);
        unsigned int s16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        float dd; { unsigned short u = (unsigned short)s16; asm("cvt.f32.f16 %0, %1;" : "=f"(dd) : "h"(u)); }
        unsigned int s = gq_u16(b + 48 + 2 * (sub / 2));
        d[0] = dd * (float)(2 * ((s >> (6 * (sub % 2))) & 7) + 1) * 0.125f; d[1] = dd * (float)(2 * ((s >> (6 * (sub % 2) + 3)) & 7) + 1) * 0.125f;
        const unsigned char* qs = b + 4 * sub; unsigned int qh0 = b[32 + 2 * sub], qh1 = b[33 + 2 * sub];
        unsigned int idx[4] = { qs[0] | ((qh0 << 8) & 0x700), qs[1] | ((qh0 << 4) & 0x700), qs[2] | ((qh1 << 8) & 0x700), qs[3] | ((qh1 << 4) & 0x700) };
        unsigned int db[4] = { qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80 };
        for (int l = 0; l < 4; l++) { int dl = db[l] ? -1 : 1; unsigned long long g = __ldg(&gq_iq1s[idx[l]]);
            for (int j = 0; j < 8; j++) q[8 * l + j] = (signed char)(8 * (int)(signed char)((g >> (8 * j)) & 0xFF) + dl); } } break;
    case 18: case 19: { const unsigned char* qs;
        if (fmt == 18) { d[0] = d[1] = gq_h(b); qs = b + 2; }
        else { unsigned int sh = gq_u16(b + 2); int ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
               d[0] = d[1] = gq_h(b) * (float)(ls - 32); qs = b + 8 + 16 * sub; }
        for (int j = 0; j < 16; j++) { q[j] = (signed char)gq_iq4nl(qs[j] & 0xF); q[j + 16] = (signed char)gq_iq4nl(qs[j] >> 4); } } break;
    case 20: { const unsigned char p3[5] = {1, 3, 9, 27, 81}; d[0] = d[1] = gq_h(b + 52);
        for (int j = 0; j < 32; j++) { int e = 32 * sub + j; unsigned char byte; int n;
            if (e < 160) { byte = b[e % 32]; n = e / 32; } else if (e < 240) { byte = b[32 + (e - 160) % 16]; n = (e - 160) / 16; }
            else { byte = b[48 + (e - 240) % 4]; n = (e - 240) / 4; }
            unsigned char qq = (unsigned char)(byte * p3[n]); q[j] = (signed char)((int)(((unsigned int)qq * 3) >> 8) - 1); } } break;
    case 21: { d[0] = d[1] = gq_h(b + 64); int ch = sub / 4, l = sub % 4;
        for (int mm = 0; mm < 32; mm++) q[mm] = (signed char)((int)((b[32 * ch + mm] >> (2 * l)) & 3) - 1); } break;
    case 22: { d[0] = d[1] = gq_e8m0_half(b[0]);
        for (int j = 0; j < 16; j++) { q[j] = (signed char)gq_fp4(b[1 + j] & 0xF); q[j + 16] = (signed char)gq_fp4(b[1 + j] >> 4); } } break;
    case 23: { for (int hf = 0; hf < 2; hf++) { int s = 2 * sub + hf; d[hf] = gq_ue4m3_half(b[s]); const unsigned char* qs = b + 4 + 8 * s;
            for (int j = 0; j < 8; j++) { q[16 * hf + j] = (signed char)gq_fp4(qs[j] & 0xF); q[16 * hf + j + 8] = (signed char)gq_fp4(qs[j] >> 4); } } } break;
    case 24: { d[0] = d[1] = gq_h(b);
        for (int j = 0; j < 32; j++) { int e = 32 * sub + j; q[j] = ((b[2 + e / 8] >> (e % 8)) & 1) ? 1 : -1; } } break;
    default: { d[0] = d[1] = gq_h(b);
        for (int j = 0; j < 32; j++) { int e = 32 * sub + j; q[j] = (signed char)((int)((b[2 + e / 4] >> (2 * (e % 4))) & 3) - 1); } } break;
    }
    #pragma unroll
    for (int w = 0; w < 8; w++) q4[w] = gq_pack4(q[4 * w], q[4 * w + 1], q[4 * w + 2], q[4 * w + 3]);
    return true;
}

// Weights k0..k0+31 of one row (k0 % 32 == 0). Mirrors ggml_quant::decode32.
__device__ __forceinline__ void gq_deq32(int fmt, const unsigned char* row, int k0, float* y) {
    if (fmt == @F32) { const float* r = (const float*)row + k0; for (int j = 0; j < 32; j++) y[j] = r[j]; return; }
    const int bw = gq_bw(fmt);
    const unsigned char* b = row + (size_t)(k0 / bw) * gq_bb(fmt);
    const int sub = (k0 % bw) / 32;
    switch (fmt) {
    case 1: { float d = gq_h(b); for (int j = 0; j < 32; j++) y[j] = d * (float)(signed char)b[2 + j]; } break;
    case 2: case 7: {
        float d = gq_h(b), m; unsigned int qh; int qs;
        if (fmt == 2) { m = -16.0f * d; qh = gq_u32(b + 2); qs = 6; } else { m = gq_h(b + 2); qh = gq_u32(b + 4); qs = 8; }
        for (int j = 0; j < 16; j++) {
            unsigned int x0 = (b[qs + j] & 0xF) | (((qh >> j) & 1) << 4);
            unsigned int x1 = (b[qs + j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
            y[j] = d * (float)x0 + m; y[j + 16] = d * (float)x1 + m;
        }
    } break;
    case 5: case 6: {
        float d = gq_h(b), m; int qs;
        if (fmt == 5) { m = -8.0f * d; qs = 2; } else { m = gq_h(b + 2); qs = 4; }
        for (int j = 0; j < 16; j++) { y[j] = d * (float)(b[qs + j] & 0xF) + m; y[j + 16] = d * (float)(b[qs + j] >> 4) + m; }
    } break;
    case 3: {
        float d = gq_h(b), dmin = gq_h(b + 2), sc, mn; gq_smk4(sub, b + 4, sc, mn);
        float ds = d * sc, dm = dmin * mn; const unsigned char* qs = b + 16 + 32 * (sub / 2); int sh = (sub & 1) * 4;
        for (int j = 0; j < 32; j++) y[j] = ds * (float)((qs[j] >> sh) & 0xF) - dm;
    } break;
    case 10: {
        float d = gq_h(b), dmin = gq_h(b + 2), sc, mn; gq_smk4(sub, b + 4, sc, mn);
        float ds = d * sc, dm = dmin * mn; const unsigned char* qh = b + 16; const unsigned char* ql = b + 48 + 32 * (sub / 2);
        int sh = (sub & 1) * 4; unsigned int u = 1u << sub;
        for (int j = 0; j < 32; j++) y[j] = ds * (float)(((ql[j] >> sh) & 0xF) + ((qh[j] & u) ? 16 : 0)) - dm;
    } break;
    case 4: {
        int hh = sub / 4, qq = sub % 4;
        const unsigned char* ql = b + 64 * hh; const unsigned char* qh = b + 128 + 32 * hh;
        const signed char* sc = (const signed char*)(b + 192) + 8 * hh; float d = gq_h(b + 208);
        int lo_off = (qq & 1) * 32, lo_sh = (qq >> 1) * 4, hi_sh = qq * 2;
        for (int l = 0; l < 32; l++) {
            int q = ((ql[l + lo_off] >> lo_sh) & 0xF) | (((qh[l] >> hi_sh) & 3) << 4);
            y[l] = d * (float)sc[l / 16 + 2 * qq] * (float)(q - 32);
        }
    } break;
    case 8: {
        float d = gq_h(b + 80), dmin = gq_h(b + 82); int n = sub / 4, j = sub % 4;
        const unsigned char* q = b + 16 + 32 * n; int sh = 2 * j;
        for (int hf = 0; hf < 2; hf++) {
            unsigned int sc = b[8 * n + 2 * j + hf]; float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; l++) y[16 * hf + l] = dl * (float)((q[16 * hf + l] >> sh) & 3) - ml;
        }
    } break;
    case 9: {
        float d = gq_h(b + 108); const unsigned char* hm = b; const unsigned char* s = b + 96;
        int n = sub / 4, j = sub % 4; const unsigned char* q = b + 32 + 32 * n; int sh = 2 * j; unsigned int m = 1u << (4 * n + j);
        for (int hf = 0; hf < 2; hf++) {
            int is = 8 * n + 2 * j + hf;
            int lo = (s[is % 8] >> (4 * (is / 8))) & 0xF, hi = (s[8 + is % 4] >> (2 * (is / 4))) & 3;
            float dl = d * (float)((lo | (hi << 4)) - 32);
            for (int l = 0; l < 16; l++) { int k = 16 * hf + l; y[k] = dl * (float)((int)((q[k] >> sh) & 3) - ((hm[k] & m) ? 0 : 4)); }
        }
    } break;
    case 11: {
        float d = gq_h(b); const unsigned char* o = b + 2 + 8 * sub; unsigned int a1 = gq_u32(o + 4);
        float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            unsigned long long g = __ldg(&gq_iq2xxs[o[l]]); unsigned int sg = __ldg(&gq_ksigns[(a1 >> (7 * l)) & 127]);
            for (int j = 0; j < 8; j++) y[8 * l + j] = db * (float)((g >> (8 * j)) & 0xFF) * gq_sgn(sg, j);
        }
    } break;
    case 12: {
        float d = gq_h(b); unsigned int sc = b[66 + sub];
        float db0 = d * (0.5f + (float)(sc & 0xF)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            unsigned int q = gq_u16(b + 2 + 2 * (4 * sub + l));
            unsigned long long g = __ldg(&gq_iq2xs[q & 511]); unsigned int sg = __ldg(&gq_ksigns[q >> 9]); float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; j++) y[8 * l + j] = db * (float)((g >> (8 * j)) & 0xFF) * gq_sgn(sg, j);
        }
    } break;
    case 13: {
        float d = gq_h(b); const unsigned char* qs = b + 2 + 4 * sub; const unsigned char* sg = b + 34 + 4 * sub;
        unsigned int qh = b[66 + sub], sc = b[74 + sub];
        float db0 = d * (0.5f + (float)(sc & 0xF)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            unsigned long long g = __ldg(&gq_iq2s[qs[l] | ((qh << (8 - 2 * l)) & 0x300)]); float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; j++) y[8 * l + j] = db * (float)((g >> (8 * j)) & 0xFF) * gq_sgn(sg[l], j);
        }
    } break;
    case 14: {
        float d = gq_h(b); const unsigned char* qs = b + 2 + 8 * sub; unsigned int a = gq_u32(b + 66 + 4 * sub);
        float db = d * (0.5f + (float)(a >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            unsigned int sg = __ldg(&gq_ksigns[(a >> (7 * l)) & 127]);
            unsigned int g1 = __ldg(&gq_iq3xxs[qs[2 * l]]), g2 = __ldg(&gq_iq3xxs[qs[2 * l + 1]]);
            for (int j = 0; j < 4; j++) {
                y[8 * l + j] = db * (float)((g1 >> (8 * j)) & 0xFF) * gq_sgn(sg, j);
                y[8 * l + 4 + j] = db * (float)((g2 >> (8 * j)) & 0xFF) * gq_sgn(sg, j + 4);
            }
        }
    } break;
    case 15: {
        float d = gq_h(b); const unsigned char* qs = b + 2 + 8 * sub; unsigned int qh = b[66 + sub];
        const unsigned char* sg = b + 74 + 4 * sub;
        float db = d * (float)(1 + 2 * ((b[106 + sub / 2] >> (4 * (sub & 1))) & 0xF));
        for (int l = 0; l < 4; l++) {
            unsigned int g1 = __ldg(&gq_iq3s[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)]);
            unsigned int g2 = __ldg(&gq_iq3s[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)]);
            for (int j = 0; j < 4; j++) {
                y[8 * l + j] = db * (float)((g1 >> (8 * j)) & 0xFF) * gq_sgn(sg[l], j);
                y[8 * l + 4 + j] = db * (float)((g2 >> (8 * j)) & 0xFF) * gq_sgn(sg[l], j + 4);
            }
        }
    } break;
    case 16: {
        float d = gq_h(b); unsigned int qh = gq_u16(b + 34 + 2 * sub);
        float dl = d * (float)(2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) {
            unsigned long long g = __ldg(&gq_iq1s[b[2 + 4 * sub + l] | (((qh >> (3 * l)) & 7) << 8)]);
            for (int j = 0; j < 8; j++) y[8 * l + j] = dl * ((float)(signed char)((g >> (8 * j)) & 0xFF) + delta);
        }
    } break;
    case 17: {
        unsigned int sc0 = gq_u16(b + 48), sc1 = gq_u16(b + 50), sc2 = gq_u16(b + 52), sc3 = gq_u16(b + 54);
        unsigned int s16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        float d; { unsigned short u = (unsigned short)s16; asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(u)); }
        unsigned int s = gq_u16(b + 48 + 2 * (sub / 2));
        float dl0 = d * (float)(2 * ((s >> (6 * (sub % 2))) & 7) + 1), dl1 = d * (float)(2 * ((s >> (6 * (sub % 2) + 3)) & 7) + 1);
        const unsigned char* qs = b + 4 * sub; unsigned int qh0 = b[32 + 2 * sub], qh1 = b[33 + 2 * sub];
        unsigned int idx[4] = { qs[0] | ((qh0 << 8) & 0x700), qs[1] | ((qh0 << 4) & 0x700),
                                qs[2] | ((qh1 << 8) & 0x700), qs[3] | ((qh1 << 4) & 0x700) };
        unsigned int db[4] = { qh0 & 0x08, qh0 & 0x80, qh1 & 0x08, qh1 & 0x80 };
        for (int l = 0; l < 4; l++) {
            float delta = db[l] ? -0.125f : 0.125f, dl = l < 2 ? dl0 : dl1; unsigned long long g = __ldg(&gq_iq1s[idx[l]]);
            for (int j = 0; j < 8; j++) y[8 * l + j] = dl * ((float)(signed char)((g >> (8 * j)) & 0xFF) + delta);
        }
    } break;
    case 18: case 19: {
        float dl; const unsigned char* qs;
        if (fmt == 18) { dl = gq_h(b); qs = b + 2; }
        else {
            unsigned int sh = gq_u16(b + 2);
            int ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
            dl = gq_h(b) * (float)(ls - 32); qs = b + 8 + 16 * sub;
        }
        for (int j = 0; j < 16; j++) { y[j] = dl * (float)gq_iq4nl(qs[j] & 0xF); y[j + 16] = dl * (float)gq_iq4nl(qs[j] >> 4); }
    } break;
    case 20: {
        const unsigned char p3[5] = {1, 3, 9, 27, 81}; float d = gq_h(b + 52);
        for (int j = 0; j < 32; j++) {
            int e = 32 * sub + j; unsigned char byte; int n;
            if (e < 160) { byte = b[e % 32]; n = e / 32; }
            else if (e < 240) { byte = b[32 + (e - 160) % 16]; n = (e - 160) / 16; }
            else { byte = b[48 + (e - 240) % 4]; n = (e - 240) / 4; }
            unsigned char q = (unsigned char)(byte * p3[n]); int xi = ((unsigned int)q * 3) >> 8;
            y[j] = (float)(xi - 1) * d;
        }
    } break;
    case 21: {
        float d = gq_h(b + 64); int ch = sub / 4, l = sub % 4;
        for (int m = 0; m < 32; m++) y[m] = (float)((int)((b[32 * ch + m] >> (2 * l)) & 3) - 1) * d;
    } break;
    case 22: {
        float d = gq_e8m0_half(b[0]);
        for (int j = 0; j < 16; j++) { y[j] = (float)gq_fp4(b[1 + j] & 0xF) * d; y[j + 16] = (float)gq_fp4(b[1 + j] >> 4) * d; }
    } break;
    case 23: {
        for (int hf = 0; hf < 2; hf++) {
            int s = 2 * sub + hf; float ds = gq_ue4m3_half(b[s]); const unsigned char* qs = b + 4 + 8 * s;
            for (int j = 0; j < 8; j++) { y[16 * hf + j] = (float)gq_fp4(qs[j] & 0xF) * ds; y[16 * hf + j + 8] = (float)gq_fp4(qs[j] >> 4) * ds; }
        }
    } break;
    case 24: {
        float d = gq_h(b);
        for (int j = 0; j < 32; j++) { int e = 32 * sub + j; y[j] = ((b[2 + e / 8] >> (e % 8)) & 1) ? d : -d; }
    } break;
    default: {
        float d = gq_h(b);
        for (int j = 0; j < 32; j++) { int e = 32 * sub + j; y[j] = (float)((int)((b[2 + e / 4] >> (2 * (e % 4))) & 3) - 1) * d; }
    } break;
    }
}
"#;

#[cfg(test)]
mod i8_code_tests {
    use super::*;

    /// Random blocks with sane f16 scales: the integer decode times its
    /// scales must equal the reference f32 decode exactly (up to f32 rounding).
    #[test]
    fn i8_codes_match_reference_decode() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for fmt in ALL.into_iter().filter(|&f| has_i8_codes(f)) {
            let (bw, bb) = (fmt.block_weights(), fmt.block_bytes());
            let mut row: Vec<u8> = (0..bb * 4).map(|_| rnd() as u8).collect();
            // Keep every f16 a small positive normal: random bits can be inf/NaN.
            for blk in row.chunks_mut(bb) {
                match fmt {
                    QFmt::IQ1_M => { for i in 0..4 { blk[48 + 2 * i + 1] = (blk[48 + 2 * i + 1] & 0x0F) | (if i == 3 { 0x30 } else { 0 }); } }
                    _ => { blk[1] = 0x2C | (blk[1] & 0x03); }
                }
            }
            let (mut y, mut c) = ([0f32; 32], [0i8; 32]);
            for k0 in (0..bw * 4).step_by(32) {
                decode32(fmt, &row, k0, &mut y);
                let sc = decode32_i8(fmt, &row, k0, &mut c);
                for j in 0..32 {
                    let w = sc[j / 16] * c[j] as f32;
                    assert!((w - y[j]).abs() <= 1e-4 * y[j].abs().max(1e-3), "{fmt:?} k0 {k0} j {j}: {w} vs {}", y[j]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_follow_all_and_prefill_ids() {
        assert_eq!(QFmt::F32.code(), 0);
        assert_eq!(QFmt::Q8_0.code(), 1);
        assert_eq!(QFmt::Q5_0.code(), 2);
        assert_eq!(QFmt::Q4_K.code(), 3);
        assert_eq!(QFmt::Q6_K.code(), 4);
        assert_eq!(QFmt::Q2_0.code(), 25);
        for f in ALL {
            assert_eq!(QFmt::from_ggml_type(f.ggml_type()), Some(f));
            assert_eq!(f.block_weights() % 32, 0, "{f:?}");
        }
    }

    /// Reference vectors written by scripts/ggml_decode_ref.py (gguf-py's numpy
    /// dequantizers on random blocks). Skipped when the file is absent.
    #[test]
    fn matches_gguf_py_reference() {
        let path = std::env::var("INX_GGML_REF").unwrap_or_else(|_|
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ggml_decode_ref.bin").to_string());
        let Ok(buf) = std::fs::read(&path) else { eprintln!("skip: {path} missing"); return; };
        let mut o = 0;
        let rd = |o: &mut usize| { let v = u32::from_le_bytes(buf[*o..*o + 4].try_into().unwrap()); *o += 4; v as usize };
        let mut checked = 0;
        while o < buf.len() {
            let t = rd(&mut o) as u32; let n = rd(&mut o); let nb = rd(&mut o);
            let data = &buf[o..o + nb]; o += nb;
            let want: Vec<f32> = buf[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            o += 4 * n;
            let fmt = QFmt::from_ggml_type(t).unwrap();
            let got = decode(fmt, data, n);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0) || (g.is_nan() && w.is_nan()),
                        "{fmt:?} weight {i}: got {g} want {w}");
            }
            checked += 1;
        }
        assert_eq!(checked, 25, "one record per GGML type");
    }
}

/// Encode `x` (length a multiple of `QK_K` = 256) into Q2_K blocks — the exact
/// inverse of the `QFmt::Q2_K` arm of `decode32`, so the two must stay in sync.
///
/// Layout of one 84-byte block, as `decode32` reads it:
///   `scales[0..16]`  one byte per 16 weights: low nibble = scale, high = min
///   `qs[16..80]`     64 bytes, four 2-bit lanes per byte
///   `d` at 80, `dmin` at 82
/// and weight `l` of 16-block `g` is `d * (scales[g] & 0xF) * q - dmin * (scales[g] >> 4)`.
///
/// This is a *lossy* re-encoder (paper §7.1, not §7.2): it exists so a pack can
/// be made smaller than its source, which is the only thing that reduces bytes
/// per token. MAQ itself never calls it.
pub fn quantize_row_q2_k(x: &[f32], out: &mut [u8]) {
    const QK: usize = 256;
    let nb = x.len() / QK;
    debug_assert_eq!(out.len(), nb * 84);
    let mut a = [0f32; 16];
    let mut m = [0f32; 16];
    for i in 0..nb {
        let src = &x[i * QK..(i + 1) * QK];
        let blk = &mut out[i * 84..(i + 1) * 84];
        // Pass 1: per-16-group affine fit  value ~= a*q + off, q in 0..=3.
        let mut max_a = 0f32;
        let mut max_m = 0f32;
        for g in 0..16 {
            let v = &src[16 * g..16 * g + 16];
            let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for &t in v {
                if t.is_finite() { vmin = vmin.min(t); vmax = vmax.max(t); }
            }
            if !vmin.is_finite() { vmin = 0.0; vmax = 0.0; }
            // The offset the format can express is `-dmin*m` with m >= 0, i.e.
            // only negative minima get a non-zero offset.
            let off = vmin.min(0.0);
            a[g] = (vmax - off) / 3.0;
            m[g] = -off;
            max_a = max_a.max(a[g]);
            max_m = max_m.max(m[g]);
        }
        let d = max_a / 15.0;
        let dmin = max_m / 15.0;
        blk[80..82].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        blk[82..84].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
        let dr = half::f16::from_f32(d).to_f32();
        let dminr = half::f16::from_f32(dmin).to_f32();
        // Pass 2: quantize against the *stored* (f16-rounded) d/dmin so decode
        // reproduces what we planned; pack scales and 2-bit lanes.
        for b in blk[16..80].iter_mut() { *b = 0; }
        for g in 0..16 {
            // `round_ties_even` to match the CUDA kernel's `__float2int_rn`;
            // Rust's `round` is ties-away-from-zero and diverges on exact .5.
            let sc = if dr > 0.0 { (a[g] / dr).round_ties_even().clamp(0.0, 15.0) as u8 } else { 0 };
            let mn = if dminr > 0.0 { (m[g] / dminr).round_ties_even().clamp(0.0, 15.0) as u8 } else { 0 };
            // `decode32` reads the *low* nibble as the scale and the high as the
            // min multiplier; writing them the other way round encodes a group
            // with the wrong offset and the error is larger than the signal.
            blk[g] = sc | (mn << 4);
            let step = dr * sc as f32;
            let off = -(dminr * mn as f32);
            let n = g / 8;
            let half_ = g % 2;
            let shift = 2 * ((g % 8) / 2);
            let v = &src[16 * g..16 * g + 16];
            for l in 0..16 {
                let q = if step > 0.0 {
                    ((v[l] - off) / step).round_ties_even().clamp(0.0, 3.0) as u8
                } else { 0 };
                blk[16 + 32 * n + 16 * half_ + l] |= q << shift;
            }
        }
    }
}

/// Encode `x` (length a multiple of 64) into Q2_0 blocks: 18 bytes each,
/// `f16 d` followed by 16 bytes of 2-bit lanes, and the levels are
/// `(q - 1) * d` for `q` in 0..=3 (i.e. {-d, 0, d, 2d}). Inverse of the
/// `QFmt::Q2_0` arm of [`decode32`].
///
/// Q2_0 is the format that fits a 640-wide row: Q2_K needs a 256-value block
/// and 640 is not a multiple of it, so the 4-bpw IQ4_NL experts of
/// Qwen3.8-Flash-Next can only be re-encoded at 64- or 32-value blocks.
///
/// The levels are asymmetric, so `d` is chosen by scanning candidates and
/// keeping the least-squares winner instead of a closed-form max/2.
pub fn quantize_row_q2_0(x: &[f32], out: &mut [u8]) {
    const QK: usize = 64;
    let nb = x.len() / QK;
    debug_assert_eq!(out.len(), nb * 18);
    for i in 0..nb {
        let v = &x[i * QK..(i + 1) * QK];
        let blk = &mut out[i * 18..(i + 1) * 18];
        let mut amax = 0f32;
        for &t in v { if t.is_finite() { amax = amax.max(t.abs()); } }
        if amax == 0.0 {
            blk.fill(0);
            continue;
        }
        // Level grid is {-1, 0, 1, 2} * d, so d spans roughly [amax/2, amax].
        let mut best_d = amax * 0.5;
        let mut best_err = f32::INFINITY;
        for step in 0..=12 {
            let d = amax * (0.40 + 0.05 * step as f32);
            let mut err = 0f32;
            for &t in v {
                let q = (t / d).round_ties_even().clamp(-1.0, 2.0);
                let e = q * d - t;
                err += e * e;
            }
            if err < best_err { best_err = err; best_d = d; }
        }
        // Quantize against the stored f16 value so decode reproduces the plan.
        let stored = half::f16::from_f32(best_d).to_f32();
        blk[0..2].copy_from_slice(&half::f16::from_f32(best_d).to_bits().to_le_bytes());
        for b in blk[2..18].iter_mut() { *b = 0; }
        for (e, &t) in v.iter().enumerate() {
            let q = ((t / stored).round_ties_even().clamp(-1.0, 2.0) + 1.0) as u8;
            blk[2 + e / 4] |= q << (2 * (e % 4));
        }
    }
}

#[cfg(test)]
mod q2k_encode_tests {
    use super::*;
    #[test]
    fn q2k_roundtrip_is_close_and_matches_decode32() {
        // Deterministic pseudo-random Gaussian-ish weights, the shape of a real
        // row: mean 0, sigma 1, plus an outlier to exercise the scale nibble.
        let mut s = 0x1234_5678u32;
        let mut x = vec![0f32; 512];
        for (i, v) in x.iter_mut().enumerate() {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            let u = (s as f32 / u32::MAX as f32) * 2.0 - 1.0;
            *v = u * 1.5 + if i % 97 == 0 { 9.0 } else { 0.0 };
        }
        let mut enc = vec![0u8; 84 * 2];
        quantize_row_q2_k(&x, &mut enc);
        let mut y = [0f32; 32];
        let mut max_err = 0f32;
        let mut energy = 0f32;
        for k0 in (0..512).step_by(32) {
            decode32(QFmt::Q2_K, &enc, k0, &mut y);
            for (j, &w) in x[k0..k0 + 32].iter().enumerate() {
                max_err = max_err.max((y[j] - w).abs());
                energy += w * w;
            }
        }
        let rmse = {
            let mut e = 0f32;
            for k0 in (0..512).step_by(32) {
                decode32(QFmt::Q2_K, &enc, k0, &mut y);
                for (j, &w) in x[k0..k0 + 32].iter().enumerate() { e += (y[j] - w) * (y[j] - w); }
            }
            (e / 512.0).sqrt()
        };
        // Reference: the best error a 4-level per-16 affine quantizer can reach
        // on this data, found by alternating a least-squares scale fit with the
        // nearest quant level. The encoder must be close to it, otherwise the
        // loss is our bug rather than the format's 2 bits.
        let mut e_ref = 0f32;
        for g in 0..32 {
            let v = &x[16 * g..16 * g + 16];
            let (mut a, mut off) = (1f32, 0f32);
            let mut q = [0f32; 16];
            for _ in 0..24 {
                for (j, &t) in v.iter().enumerate() {
                    q[j] = ((t - off) / a).round().clamp(0.0, 3.0);
                }
                // least squares for value = a*q + off
                let n = 16f32;
                let (sq, s1, sqq, sv, sqv) = (
                    q.iter().sum::<f32>(), n, q.iter().map(|t| t * t).sum::<f32>(),
                    v.iter().sum::<f32>(), v.iter().zip(q.iter()).map(|(t, u)| t * u).sum::<f32>(),
                );
                let det = sqq * s1 - sq * sq;
                if det.abs() < 1e-9 { break; }
                a = (sqv * s1 - sv * sq) / det;
                off = (sqq * sv - sq * sqv) / det;
                if !a.is_finite() || a <= 0.0 { a = 1.0; }
            }
            for (j, &t) in v.iter().enumerate() { e_ref += (a * q[j] + off - t) * (a * q[j] + off - t); }
        }
        let ref_rmse = (e_ref / 512.0).sqrt();
        println!("q2k: rmse {rmse:.4}, best possible {ref_rmse:.4}, ratio {:.3}", rmse / ref_rmse);
        assert!(rmse < 1.15 * ref_rmse, "encoder {rmse} vs ideal {ref_rmse}");
    }
}

#[cfg(test)]
mod q2_0_encode_tests {
    use super::*;
    #[test]
    fn q2_0_roundtrip_is_close_and_layout_matches_decode32() {
        let mut s = 0x9E37_79B9u32;
        let mut x = vec![0f32; 640];
        for v in x.iter_mut() {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            *v = ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * 1.2;
        }
        let mut enc = vec![0u8; 18 * 10];
        quantize_row_q2_0(&x, &mut enc);
        let mut y = [0f32; 32];
        let (mut e, mut p) = (0f64, 0f64);
        for k0 in (0..640).step_by(32) {
            decode32(QFmt::Q2_0, &enc, k0, &mut y);
            for (j, &w) in x[k0..k0 + 32].iter().enumerate() {
                e += ((y[j] - w) as f64).powi(2);
                p += (w as f64).powi(2);
            }
        }
        let rel = (e / p).sqrt();
        println!("q2_0: relative rms {rel:.4}");
        // Sanity: the block scale must be stored so decode32 sees it.
        assert!(half::f16::from_bits(u16::from_le_bytes([enc[0], enc[1]])).to_f32() > 0.0);
        // The level grid {-1,0,1,2}*d is asymmetric, so ~0.32 relative RMS is
        // this format's floor on uniform data, not an encoder defect.
        assert!(rel < 0.36, "rel {rel}");
    }
}

/// Grid byte values of `IQ2XXS_GRID`, unpacked once: `IQ2G[j][i]` is coordinate
/// `j` of grid word `i` as a positive magnitude.
static IQ2XXS_G8: std::sync::OnceLock<[[u8; 8]; 256]> = std::sync::OnceLock::new();
/// Squared norm of each grid word, for the least-squares projection.
static IQ2XXS_G2: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();

fn iq2xxs_tables() -> (&'static [[u8; 8]; 256], &'static [u32; 256]) {
    let g8 = IQ2XXS_G8.get_or_init(|| {
        let mut t = [[0u8; 8]; 256];
        for (i, w) in IQ2XXS_GRID.iter().enumerate() {
            for j in 0..8 { t[i][j] = ((w >> (8 * j)) & 0xFF) as u8; }
        }
        t
    });
    let g2 = IQ2XXS_G2.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, w) in IQ2XXS_GRID.iter().enumerate() {
            let mut s = 0u32;
            for j in 0..8 { let b = ((w >> (8 * j)) & 0xFF) as u32; s += b * b; }
            t[i] = s;
        }
        t
    });
    (g8, g2)
}

/// Encode one 8-value group onto the IQ2_XXS lattice.
///
/// The format allows 128 sign patterns only — the ones with **even** popcount
/// (`KSIGNS_IQ2XS[i] == i | (0x80 if popcount(i) is odd)`), because the eighth
/// sign is redundant once the grid word's own signs are fixed. So the natural
/// sign pattern of `v` is used when it is even, and when it is odd each
/// single-bit flip is tried (8 candidates) and the one with the smallest
/// least-squares residual wins. Grid selection maximises `(v·g)²/|g|²`, which is
/// the projection criterion for a shared per-sub-block scale.
fn iq2xxs_pick(v: &[f32; 8], db: f32) -> (u8, u8) {
    let (g8, g2) = iq2xxs_tables();
    let mut m0 = 0u32;
    for j in 0..8 { if v[j] < 0.0 { m0 |= 1 << j; } }
    let mut masks = [0u32; 8];
    let nmask = if (m0.count_ones() & 1) == 0 {
        masks[0] = m0; 1
    } else {
        for k in 0..8 { masks[k] = m0 ^ (1 << k); }
        8
    };
    let vv: f32 = v.iter().map(|a| a * a).sum();
    let mut best = (0u8, 0u8);
    let mut best_err = f32::INFINITY;
    for &m in &masks[..nmask] {
        for i in 0..256usize {
            let g = &g8[i];
            let mut dot = 0f32;
            let mut sq = 0f32;
            for j in 0..8 {
                let s = if (m >> j) & 1 != 0 { -1.0 } else { 1.0 };
                dot += v[j] * s * g[j] as f32;
                sq += (g[j] as f32) * (g[j] as f32);
            }
            if dot <= 0.0 { continue; }
            // `db > 0` fixes the scale (refinement pass); otherwise score the
            // residual of the best positive scaling of this grid direction.
            let err = if db > 0.0 {
                vv - 2.0 * db * dot + db * db * sq
            } else {
                vv - dot * dot / g2[i] as f32
            };
            if err < best_err {
                best_err = err;
                best = (i as u8, m as u8);
            }
        }
    }
    if best_err == f32::INFINITY {
        // Every projection was negative (all-zero group): fall back to grid 0.
        return (0, 0);
    }
    best
}

/// Encode 256-wide rows into 66-byte IQ2_XXS blocks.
///
/// Layout (matches the `QFmt::IQ2_XXS` arm of `decode32`): `d` as f16, then per
/// 32-weight sub-block four grid bytes and one u32 holding four 7-bit sign
/// indices in bits 0..=27 and the 4-bit sub-scale in bits 28..=31.
pub fn quantize_row_iq2_xxs(x: &[f32], out: &mut [u8]) {
    const QK: usize = 256;
    let nb = x.len() / QK;
    debug_assert_eq!(out.len(), nb * 66);
    for b in 0..nb {
        let src = &x[b * QK..(b + 1) * QK];
        let blk = &mut out[b * 66..(b + 1) * 66];
        // Pass 1: per-8 group grid + sign choice, then the shared per-sub scale
        // by least squares over all 32 reconstructed values.
        let mut grid = [[(0u8, 0u8); 4]; 8];
        let mut db = [0f32; 8];
        // Pass 1: projection search (no scale yet) -> a scale per sub-block.
        for (pass, with_db) in [(0u8, false), (1u8, true)] {
            let _ = pass;
            for sub in 0..8 {
                let mut num = 0f32;
                let mut den = 0f32;
                for l in 0..4 {
                    let mut v = [0f32; 8];
                    v.copy_from_slice(&src[32 * sub + 8 * l..32 * sub + 8 * l + 8]);
                    let (gi, m) = iq2xxs_pick(&v, if with_db { db[sub] } else { 0.0 });
                    grid[sub][l] = (gi, m);
                    let g = &iq2xxs_tables().0[gi as usize];
                    for j in 0..8 {
                        let s = if (m >> j) & 1 != 0 { -1.0 } else { 1.0 };
                        num += v[j] * s * g[j] as f32;
                        den += (g[j] as f32) * (g[j] as f32);
                    }
                }
                let new_db = if den > 0.0 { num / den } else { 0.0 };
                if with_db { db[sub] = new_db; }
                else { db[sub] = new_db; }
            }
        }
        // A sub-scale of `s` reconstructs as d*(0.5+s)/4, so the largest needed
        // scale fixes d and everything else lands in 0..=15.
        let dmax = db.iter().cloned().fold(0f32, f32::max);
        let d16 = half::f16::from_f32(dmax / 3.875);
        let d = d16.to_f32();
        blk[0..2].copy_from_slice(&d16.to_bits().to_le_bytes());
        // Pass 2: the 4-bit sub-scale is coarse (0.25 steps of `(0.5+s)`), so the
        // realised scale d*(0.5+s)/4 differs from the projection's `db`. Re-pick
        // every grid against the scale the decoder will actually use.
        let mut sc = [0u32; 8];
        for sub in 0..8 {
            sc[sub] = if d > 0.0 { ((4.0 * db[sub] / d - 0.5).round_ties_even()).clamp(0.0, 15.0) as u32 } else { 0 };
            let dbr = d * (0.5 + sc[sub] as f32) * 0.25;
            for l in 0..4 {
                let mut v = [0f32; 8];
                v.copy_from_slice(&src[32 * sub + 8 * l..32 * sub + 8 * l + 8]);
                grid[sub][l] = iq2xxs_pick(&v, dbr.max(1e-30));
            }
        }
        for sub in 0..8 {
            let o = 2 + 8 * sub;
            let s = sc[sub];
            let mut aux = s << 28;
            for l in 0..4 {
                let (gi, m) = grid[sub][l];
                blk[o + l] = gi;
                aux |= ((m & 0x7F) as u32) << (7 * l);
            }
            blk[o + 4..o + 8].copy_from_slice(&aux.to_le_bytes());
        }
    }
}
