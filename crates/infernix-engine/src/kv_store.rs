//! Host KV cache rows in ggml formats (`-ctk` / `-ctv`, llama.cpp names):
//! f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1. Each token's K (or V) row
//! of `nkv * head_dim` values is stored as that format's blocks, laid out
//! exactly as ggml's `block_q*` structs, and attention reads the stored
//! blocks directly (`dot` for scores, `axpy` for the value sum) — nothing is
//! dequantized into a full-size buffer.
//!
//! Quantizers follow ggml's reference rounding (`quantize_row_*_ref`,
//! algorithm only); the layouts are checked against the shared ggml decoder
//! (`infernix_tensor::ggml_quant::decode`).

use half::{bf16, f16};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFmt { F32, F16, Bf16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 }

impl KvFmt {
    /// llama.cpp `--cache-type-k/v` name. Unknown or not-yet-supported names
    /// are an error, never a silent fallback.
    pub fn parse(s: &str) -> Result<Self, String> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "f32" => KvFmt::F32,
            "f16" => KvFmt::F16,
            "bf16" => KvFmt::Bf16,
            "q8_0" => KvFmt::Q8_0,
            "q4_0" => KvFmt::Q4_0,
            "q4_1" => KvFmt::Q4_1,
            "q5_0" => KvFmt::Q5_0,
            "q5_1" => KvFmt::Q5_1,
            "iq4_nl" => return Err("cache type iq4_nl is not implemented on the CPU yet \
                                     (f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1 are)".into()),
            o => return Err(format!("unknown cache type '{o}' \
                                     (f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1)")),
        })
    }

    /// The type for K (`INX_CACHE_TYPE_K`) or V (`INX_CACHE_TYPE_V`), from
    /// `-ctk` / `-ctv`; llama.cpp's default is f16.
    pub fn from_env(key: &str) -> Result<Self, String> {
        Self::parse(&std::env::var(key).unwrap_or_else(|_| "f16".into()))
    }

    /// (values per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        match self {
            KvFmt::F32 => (1, 4), KvFmt::F16 | KvFmt::Bf16 => (1, 2),
            KvFmt::Q8_0 => (32, 34), KvFmt::Q4_0 => (32, 18), KvFmt::Q4_1 => (32, 20),
            KvFmt::Q5_0 => (32, 22), KvFmt::Q5_1 => (32, 24),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvFmt::F32 => "f32", KvFmt::F16 => "f16", KvFmt::Bf16 => "bf16", KvFmt::Q8_0 => "q8_0",
            KvFmt::Q4_0 => "q4_0", KvFmt::Q4_1 => "q4_1", KvFmt::Q5_0 => "q5_0", KvFmt::Q5_1 => "q5_1",
        }
    }
}

#[inline]
fn h(b: &[u8], o: usize) -> f32 { f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }
#[inline]
fn put_h(b: &mut [u8], o: usize, v: f32) { b[o..o + 2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes()); }

/// One layer's K or V rows.
#[derive(Clone)]
pub struct KvStore {
    fmt: KvFmt,
    /// Values per token row (`nkv * head_dim`).
    row: usize,
    /// Bytes per token row.
    row_bytes: usize,
    f32s: Vec<f32>,
    bytes: Vec<u8>,
}

impl KvStore {
    /// A store for rows of `row` values, read in slices of `head` values.
    /// Block formats need `head` to be a whole number of blocks.
    pub fn new(fmt: KvFmt, row: usize, head: usize) -> Result<Self, String> {
        let (bv, bb) = fmt.block();
        if head % bv != 0 || row % bv != 0 {
            return Err(format!("cache type {} needs head_dim to be a multiple of {bv} (got {head})", fmt.name()));
        }
        Ok(KvStore { fmt, row, row_bytes: row / bv * bb, f32s: Vec::new(), bytes: Vec::new() })
    }

    pub fn fmt(&self) -> KvFmt { self.fmt }

    /// Stored token rows.
    pub fn rows(&self) -> usize {
        if self.fmt == KvFmt::F32 { self.f32s.len() / self.row.max(1) } else { self.bytes.len() / self.row_bytes.max(1) }
    }

    /// Values per token row.
    pub fn row_len(&self) -> usize { self.row }

    /// Bytes held (for memory reports).
    pub fn bytes_len(&self) -> usize { self.f32s.len() * 4 + self.bytes.len() }

    /// Keep the first `rows` token rows.
    pub fn truncate(&mut self, rows: usize) {
        if self.fmt == KvFmt::F32 { self.f32s.truncate(rows * self.row) } else { self.bytes.truncate(rows * self.row_bytes) }
    }

    /// Keep only the rows whose `keep` entry is true, in order (KV eviction:
    /// the freed rows are released, not just masked).
    pub fn retain(&mut self, keep: &[bool]) {
        let (unit, stride) = if self.fmt == KvFmt::F32 { (1usize, self.row) } else { (0, self.row_bytes) };
        let mut w = 0usize;
        for (r, &k) in keep.iter().enumerate().take(self.rows()) {
            if !k { continue; }
            if r != w {
                if unit == 1 { self.f32s.copy_within(r * stride..(r + 1) * stride, w * stride); }
                else { self.bytes.copy_within(r * stride..(r + 1) * stride, w * stride); }
            }
            w += 1;
        }
        self.truncate(w);
        if unit == 1 { self.f32s.shrink_to(self.f32s.len().max(64)); } else { self.bytes.shrink_to(self.bytes.len().max(64)); }
    }

    /// Overwrite token row `j` with `x` (one whole row).
    pub fn write(&mut self, j: usize, x: &[f32]) {
        debug_assert_eq!(x.len(), self.row);
        if self.fmt == KvFmt::F32 { self.f32s[j * self.row..(j + 1) * self.row].copy_from_slice(x); return; }
        let (bv, bb) = self.fmt.block();
        let out = &mut self.bytes[j * self.row_bytes..(j + 1) * self.row_bytes];
        for (blk, o) in x.chunks(bv).zip(out.chunks_mut(bb)) { quantize_block(self.fmt, blk, o); }
    }

    /// Append whole token rows (`x.len()` a multiple of the row width).
    pub fn push(&mut self, x: &[f32]) {
        debug_assert_eq!(x.len() % self.row, 0);
        if self.fmt == KvFmt::F32 { self.f32s.extend_from_slice(x); return; }
        let (bv, bb) = self.fmt.block();
        let start = self.bytes.len();
        self.bytes.resize(start + x.len() / bv * bb, 0);
        for (blk, out) in x.chunks(bv).zip(self.bytes[start..].chunks_mut(bb)) {
            quantize_block(self.fmt, blk, out);
        }
    }

    /// `<row j [off .. off + q.len()], q>`.
    #[inline]
    pub fn dot(&self, j: usize, off: usize, q: &[f32]) -> f32 {
        if self.fmt == KvFmt::F32 {
            let b = j * self.row + off;
            return super::llama::dot(q, &self.f32s[b..b + q.len()]);
        }
        let (bv, bb) = self.fmt.block();
        let b0 = j * self.row_bytes + off / bv * bb;
        let src = &self.bytes[b0..b0 + q.len() / bv * bb];
        match self.fmt {
            KvFmt::F16 => f16_dot(src, q),
            KvFmt::Bf16 => src.chunks_exact(2).zip(q).map(|(c, x)| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() * x).sum(),
            _ => src.chunks_exact(bb).zip(q.chunks_exact(32)).map(|(blk, x)| block_dot(self.fmt, blk, x)).sum(),
        }
    }

    /// `out = row j [off .. off + out.len()]` as f32 (same values `dot` and
    /// `axpy` read).
    #[inline]
    pub fn read(&self, j: usize, off: usize, out: &mut [f32]) {
        if self.fmt == KvFmt::F32 {
            let b = j * self.row + off;
            out.copy_from_slice(&self.f32s[b..b + out.len()]);
            return;
        }
        out.iter_mut().for_each(|v| *v = 0.0);
        self.axpy(j, off, 1.0, out);
    }

    /// `out += w * row j [off .. off + out.len()]`.
    #[inline]
    pub fn axpy(&self, j: usize, off: usize, w: f32, out: &mut [f32]) {
        if self.fmt == KvFmt::F32 {
            let (b, n) = (j * self.row + off, out.len());
            for (o, v) in out.iter_mut().zip(&self.f32s[b..b + n]) { *o += w * v; }
            return;
        }
        let (bv, bb) = self.fmt.block();
        let b0 = j * self.row_bytes + off / bv * bb;
        let src = &self.bytes[b0..b0 + out.len() / bv * bb];
        match self.fmt {
            KvFmt::F16 => f16_axpy(src, w, out),
            KvFmt::Bf16 => for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o += w * bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            },
            _ => for (blk, o) in src.chunks_exact(bb).zip(out.chunks_exact_mut(32)) { block_axpy(self.fmt, blk, w, o); },
        }
    }
}

// ── f16 rows: hardware conversion (F16C on x86, fcvtl on AArch64) ──

/// `<f16 values in src, q>`.
#[inline]
fn f16_dot(src: &[u8], q: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: features checked; lengths are equal (2 bytes per value).
        return unsafe { f16_dot_f16c(src, q) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: fcvtl is baseline AArch64 NEON.
    return unsafe { f16_dot_neon(src, q) };
    #[allow(unreachable_code)]
    src.chunks_exact(2).zip(q).map(|(c, x)| h(c, 0) * x).sum()
}

/// `out += w * f16 values in src`.
#[inline]
fn f16_axpy(src: &[u8], w: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: as above.
        return unsafe { f16_axpy_f16c(src, w, out) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above.
    return unsafe { f16_axpy_neon(src, w, out) };
    #[allow(unreachable_code)]
    for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) { *o += w * h(c, 0); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c,fma")]
unsafe fn f16_dot_f16c(src: &[u8], q: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let hv = _mm_loadu_si128(src.as_ptr().add(2 * i) as *const __m128i);
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(hv), _mm256_loadu_ps(q.as_ptr().add(i)), acc);
        i += 8;
    }
    let mut t = [0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), acc);
    let mut s: f32 = t.iter().sum();
    while i < n { s += h(src, 2 * i) * q[i]; i += 1; }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c,fma")]
unsafe fn f16_axpy_f16c(src: &[u8], w: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 8 <= n {
        let hv = _mm_loadu_si128(src.as_ptr().add(2 * i) as *const __m128i);
        let o = out.as_mut_ptr().add(i);
        _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtph_ps(hv), wv, _mm256_loadu_ps(o)));
        i += 8;
    }
    while i < n { out[i] += w * h(src, 2 * i); i += 1; }
}

/// Eight f16 values at `p` widened to two f32x4 (`fcvtl` / `fcvtl2`).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn cvt8(p: *const u8) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
    use std::arch::aarch64::*;
    let hv = vld1q_u16(p as *const u16);
    let (lo, hi): (float32x4_t, float32x4_t);
    std::arch::asm!("fcvtl {lo:v}.4s, {h:v}.4h", "fcvtl2 {hi:v}.4s, {h:v}.8h",
                    h = in(vreg) hv, lo = out(vreg) lo, hi = out(vreg) hi, options(pure, nomem, nostack));
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn f16_dot_neon(src: &[u8], q: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = q.len();
    let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i + 8 <= n {
        let (lo, hi) = cvt8(src.as_ptr().add(2 * i));
        a0 = vfmaq_f32(a0, lo, vld1q_f32(q.as_ptr().add(i)));
        a1 = vfmaq_f32(a1, hi, vld1q_f32(q.as_ptr().add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(a0, a1));
    while i < n { s += h(src, 2 * i) * q[i]; i += 1; }
    s
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn f16_axpy_neon(src: &[u8], w: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let wv = vdupq_n_f32(w);
    let mut i = 0;
    while i + 8 <= n {
        let (lo, hi) = cvt8(src.as_ptr().add(2 * i));
        let o = out.as_mut_ptr().add(i);
        vst1q_f32(o, vfmaq_f32(vld1q_f32(o), lo, wv));
        vst1q_f32(o.add(4), vfmaq_f32(vld1q_f32(o.add(4)), hi, wv));
        i += 8;
    }
    while i < n { out[i] += w * h(src, 2 * i); i += 1; }
}

/// Quantize 32 (or 1, for f16/bf16) values into one block, ggml reference rounding.
fn quantize_block(fmt: KvFmt, x: &[f32], out: &mut [u8]) {
    match fmt {
        KvFmt::F32 => unreachable!(),
        KvFmt::F16 => put_h(out, 0, x[0]),
        KvFmt::Bf16 => out.copy_from_slice(&bf16::from_f32(x[0]).to_bits().to_le_bytes()),
        KvFmt::Q8_0 => {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_h(out, 0, d);
            for (o, v) in out[2..34].iter_mut().zip(x) { *o = (v * id).round() as i8 as u8; }
        }
        KvFmt::Q4_0 | KvFmt::Q5_0 => {
            // The value of largest magnitude, sign kept, maps to -8 (-16).
            let mut max = 0f32;
            for &v in x { if v.abs() > max.abs() { max = v; } }
            let (lv, half) = if fmt == KvFmt::Q4_0 { (15i32, 8.0f32) } else { (31, 16.0) };
            let d = max / -half;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_h(out, 0, d);
            let q: Vec<u8> = x.iter().map(|v| ((v * id + half + 0.5) as i32).clamp(0, lv) as u8).collect();
            pack(fmt, &q, out);
        }
        KvFmt::Q4_1 | KvFmt::Q5_1 => {
            let (mn, mx) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let lv = if fmt == KvFmt::Q4_1 { 15i32 } else { 31 };
            let d = (mx - mn) / lv as f32;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            put_h(out, 0, d);
            put_h(out, 2, mn);
            let q: Vec<u8> = x.iter().map(|v| (((v - mn) * id + 0.5) as i32).clamp(0, lv) as u8).collect();
            pack(fmt, &q, out);
        }
    }
}

/// Store 32 codes: low nibbles of the first 16 and high nibbles of the next
/// 16 in `qs`; the 5th bits (q5_*) in a little-endian u32 `qh`.
fn pack(fmt: KvFmt, q: &[u8], out: &mut [u8]) {
    let (qs_off, qh_off) = match fmt {
        KvFmt::Q4_0 => (2, None), KvFmt::Q4_1 => (4, None),
        KvFmt::Q5_0 => (6, Some(2)), KvFmt::Q5_1 => (8, Some(4)),
        _ => unreachable!(),
    };
    let mut qh = 0u32;
    for j in 0..16 {
        let (a, b) = (q[j], q[j + 16]);
        out[qs_off + j] = (a & 0x0F) | ((b & 0x0F) << 4);
        qh |= (((a >> 4) & 1) as u32) << j;
        qh |= (((b >> 4) & 1) as u32) << (j + 16);
    }
    if let Some(o) = qh_off { out[o..o + 4].copy_from_slice(&qh.to_le_bytes()); }
}

/// The 32 values of a block, as (scale, offset, code getter).
#[inline]
fn block_vals(fmt: KvFmt, b: &[u8], mut f: impl FnMut(usize, f32)) {
    match fmt {
        KvFmt::Q8_0 => {
            let d = h(b, 0);
            for i in 0..32 { f(i, d * (b[2 + i] as i8) as f32); }
        }
        KvFmt::Q4_0 => {
            let d = h(b, 0);
            for j in 0..16 {
                let c = b[2 + j];
                f(j, d * ((c & 0x0F) as i32 - 8) as f32);
                f(j + 16, d * ((c >> 4) as i32 - 8) as f32);
            }
        }
        KvFmt::Q4_1 => {
            let (d, m) = (h(b, 0), h(b, 2));
            for j in 0..16 {
                let c = b[4 + j];
                f(j, d * (c & 0x0F) as f32 + m);
                f(j + 16, d * (c >> 4) as f32 + m);
            }
        }
        KvFmt::Q5_0 | KvFmt::Q5_1 => {
            let q51 = fmt == KvFmt::Q5_1;
            let d = h(b, 0);
            let m = if q51 { h(b, 2) } else { 0.0 };
            let ho = if q51 { 4 } else { 2 };
            let qh = u32::from_le_bytes([b[ho], b[ho + 1], b[ho + 2], b[ho + 3]]);
            let qs = &b[ho + 4..ho + 20];
            for j in 0..16 {
                let lo = (qs[j] & 0x0F) as i32 | ((((qh >> j) & 1) as i32) << 4);
                let hi = (qs[j] >> 4) as i32 | ((((qh >> (j + 16)) & 1) as i32) << 4);
                if q51 { f(j, d * lo as f32 + m); f(j + 16, d * hi as f32 + m); }
                else { f(j, d * (lo - 16) as f32); f(j + 16, d * (hi - 16) as f32); }
            }
        }
        _ => unreachable!(),
    }
}

#[inline]
fn block_dot(fmt: KvFmt, b: &[u8], x: &[f32]) -> f32 {
    if fmt == KvFmt::Q8_0 {
        // Integer codes times x, one scale per block.
        let s: f32 = b[2..34].iter().zip(x).map(|(&c, v)| (c as i8) as f32 * v).sum();
        return h(b, 0) * s;
    }
    let mut s = 0f32;
    block_vals(fmt, b, |i, v| s += v * x[i]);
    s
}

#[inline]
fn block_axpy(fmt: KvFmt, b: &[u8], w: f32, out: &mut [f32]) {
    block_vals(fmt, b, |i, v| out[i] += w * v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use infernix_tensor::ggml_quant::{decode, QFmt};

    fn rnd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s % 20001) as f32 / 5000.0 - 2.0 }).collect()
    }

    /// Stored blocks decode with the shared ggml decoder to what `dot` and
    /// `axpy` read, and the round trip error is within each format's step.
    #[test]
    fn layouts_match_ggml_decoder() {
        let (row, head) = (256usize, 128usize);
        let x = rnd(row * 3, 7);
        for (fmt, q, tol) in [(KvFmt::F16, None, 2e-3), (KvFmt::Bf16, None, 2e-2),
                              (KvFmt::Q8_0, Some(QFmt::Q8_0), 2e-2), (KvFmt::Q4_0, Some(QFmt::Q4_0), 0.3),
                              (KvFmt::Q4_1, Some(QFmt::Q4_1), 0.3), (KvFmt::Q5_0, Some(QFmt::Q5_0), 0.15),
                              (KvFmt::Q5_1, Some(QFmt::Q5_1), 0.15)] {
            let mut s = KvStore::new(fmt, row, head).unwrap();
            s.push(&x);
            assert_eq!(s.rows(), 3);
            let dec: Vec<f32> = match q {
                Some(q) => decode(q, &s.bytes, row * 3),
                None => s.bytes.chunks_exact(2).map(|c| {
                    let b = u16::from_le_bytes([c[0], c[1]]);
                    if fmt == KvFmt::F16 { f16::from_bits(b).to_f32() } else { bf16::from_bits(b).to_f32() }
                }).collect(),
            };
            for (a, b) in dec.iter().zip(&x) { assert!((a - b).abs() <= tol, "{fmt:?}: {a} vs {b}"); }
            let qv = rnd(head, 11);
            for j in 0..3 {
                for off in [0, head] {
                    let want: f32 = dec[j * row + off..j * row + off + head].iter().zip(&qv).map(|(a, b)| a * b).sum();
                    let got = s.dot(j, off, &qv);
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{fmt:?} dot j{j} off{off}: {got} vs {want}");
                    let mut o = vec![0f32; head];
                    s.axpy(j, off, 0.5, &mut o);
                    for (i, v) in o.iter().enumerate() {
                        assert!((v - 0.5 * dec[j * row + off + i]).abs() < 1e-5, "{fmt:?} axpy");
                    }
                }
            }
            s.truncate(1);
            assert_eq!(s.rows(), 1);
        }
    }

    #[test]
    fn names_and_errors() {
        assert_eq!(KvFmt::parse("Q4_0").unwrap(), KvFmt::Q4_0);
        assert!(KvFmt::parse("iq4_nl").unwrap_err().contains("not implemented"));
        assert!(KvFmt::parse("q3_k").is_err());
        assert!(KvStore::new(KvFmt::Q8_0, 100, 50).is_err());
    }
}
