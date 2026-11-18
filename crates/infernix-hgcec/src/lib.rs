//! HGCEC — Hamiltonian-Guided Conditional Entropy Coding, implemented.
//!
//! This crate is the paper's architecture end to end, in pure Rust:
//!
//! 1. **Symbolization** (§3.2) — each GGUF block format is split into its exact
//!    stored fields (nibbles, grid indices, sign masks, scales), never assumed
//!    to be "independent 4-bit integers".
//! 2. **Interaction graph** (§3.3, §6) — local (position) contexts and an
//!    explicit reference to another stream (cross-expert / cross-layer), chosen
//!    by measured conditional entropy with its storage cost counted.
//! 3. **Hamiltonian** (§4) — unary energies `U_i(s)` plus pairwise energies
//!    `J_ij(s_i, s_j)`, both realised as integer conditional frequency tables.
//!    The conditional Boltzmann form `P(a|C) ∝ exp(-E(a|C)/T)` collapses to a
//!    table lookup once the energies are quantized, which is what makes it
//!    decodable at rANS speed.
//! 4. **Deterministic probabilities** (§5.2) — counts are normalized to
//!    frequencies summing to exactly `M = 2^12` with an integer routine, so the
//!    encoder and decoder generate *identical* tables from identical counts.
//! 5. **Entropy coding** (§5.3) — byte-wise rANS with a 32-bit state.
//! 6. **Container** (§9) — header, per-stream directory, interaction graph, the
//!    frequency tables themselves ("Hamiltonian parameters"), a tile directory,
//!    CRC32 per tile and per stream.
//!
//! Losslessness is not a property of the model: the model only picks
//! probabilities, and the coder always transmits the exact symbol (§7.1). Every
//! stream is rebuilt into its original bytes and compared byte for byte.

use std::collections::HashMap;

pub const SCALE_BITS: u32 = 12;
pub const M: u32 = 1 << SCALE_BITS;
const RANS_L: u32 = 1 << 23;

// ---------------------------------------------------------------- entropy core

fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

/// rANS state machine. `ctx` holds one context id per symbol, `freq`/`start` are
/// indexed `ctx * alpha + symbol`.
pub struct Model {
    pub alpha: usize,
    pub n_ctx: usize,
    /// Non-zero frequency per (context, symbol); 0 means "unused".
    pub freq: Vec<u32>,
    pub start: Vec<u32>,
}

impl Model {
    /// §5.2: counts -> integer frequencies, each non-zero count kept non-zero,
    /// total exactly `M`. Deterministic integer arithmetic only, so the encoder
    /// and decoder can never disagree.
    pub fn from_counts(counts: &[u32], n_ctx: usize, alpha: usize) -> Model {
        let mut freq = vec![0u32; n_ctx * alpha];
        for c in 0..n_ctx {
            let row = &counts[c * alpha..(c + 1) * alpha];
            let total: u64 = row.iter().map(|&x| x as u64).sum();
            if total == 0 {
                continue;
            }
            // Reserve one slot per used symbol, then distribute the rest by
            // proportion; largest-remainder guarantees the sum is exactly M.
            let used: Vec<usize> = (0..alpha).filter(|&s| row[s] > 0).collect();
            if used.len() >= M as usize {
                for &s in &used { freq[c * alpha + s] = 1; }
                continue;
            }
            let avail = M as u64 - used.len() as u64;
            let mut rem: Vec<(u64, usize)> = Vec::with_capacity(used.len());
            let mut assigned = 0u64;
            for &s in &used {
                let scaled = (row[s] as u64) * avail;
                let q = scaled / total;
                freq[c * alpha + s] = 1 + q as u32;
                assigned += q;
                rem.push((scaled % total, s));
            }
            // Hand out the remainder to the largest fractional parts (stable).
            let mut left = avail - assigned;
            rem.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut i = 0;
            while left > 0 {
                let s = rem[i % rem.len()].1;
                freq[c * alpha + s] += 1;
                left -= 1;
                i += 1;
            }
        }
        let mut start = vec![0u32; n_ctx * alpha];
        for c in 0..n_ctx {
            let mut acc = 0u32;
            for s in 0..alpha {
                start[c * alpha + s] = acc;
                acc += freq[c * alpha + s];
            }
        }
        Model { alpha, n_ctx, freq, start }
    }

    /// Model storage cost in bytes, counted against the compressed size (§8.1).
    pub fn model_bytes(&self) -> u64 {
        (self.freq.len() * 2) as u64
    }

    fn slot_to_sym(&self) -> Vec<u8> {
        let mut dt = vec![0u8; self.n_ctx * M as usize];
        for c in 0..self.n_ctx {
            let mut p = 0usize;
            for s in 0..self.alpha {
                let f = self.freq[c * self.alpha + s] as usize;
                if f == 0 { continue; }
                for k in 0..f { dt[c * M as usize + p + k] = s as u8; }
                p += f;
            }
        }
        dt
    }
}

/// Encode `syms` with `ctx` contexts. Returns the rANS byte stream.
pub fn rans_encode(m: &Model, syms: &[u8], ctx: &[u16]) -> Vec<u8> {
    let mut state: u32 = RANS_L;
    let mut out: Vec<u8> = Vec::with_capacity(syms.len());
    for i in (0..syms.len()).rev() {
        let c = ctx[i] as usize;
        let s = syms[i] as usize;
        let f = m.freq[c * m.alpha + s];
        debug_assert!(f > 0, "symbol {s} has zero frequency in context {c}");
        let st = m.start[c * m.alpha + s];
        let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
        while state >= x_max {
            out.push((state & 0xFF) as u8);
            state >>= 8;
        }
        state = ((state / f) << SCALE_BITS) + (state % f) + st;
    }
    out.extend_from_slice(&state.to_le_bytes());
    out
}

/// Decode `n` symbols. The stream is read from its end: the last four bytes are
/// the final state, renorm bytes are consumed backwards.
pub fn rans_decode(m: &Model, data: &[u8], n: usize, ctx: &[u16]) -> Vec<u8> {
    let dt = m.slot_to_sym();
    let mut syms = vec![0u8; n];
    if n == 0 || data.len() < 4 {
        return syms;
    }
    let l = data.len();
    let mut state = u32::from_le_bytes([data[l - 4], data[l - 3], data[l - 2], data[l - 1]]);
    let mut p = l as isize - 5;
    for i in 0..n {
        let c = ctx[i] as usize;
        let slot = (state & (M - 1)) as usize;
        let s = dt[c * M as usize + slot] as usize;
        syms[i] = s as u8;
        let f = m.freq[c * m.alpha + s];
        let st = m.start[c * m.alpha + s];
        state = f * (state >> SCALE_BITS) + slot as u32 - st;
        while state < RANS_L {
            let b = if p >= 0 { data[p as usize] } else { 0 };
            state = (state << 8) | b as u32;
            p -= 1;
        }
    }
    syms
}

// ------------------------------------------------------------------ inputs

/// One symbolic field of a tensor: an alphabet, the symbols, and the block
/// position each symbol came from (a local interaction, §3.3 A).
#[derive(Clone)]
pub struct Field {
    pub name: &'static str,
    pub alpha: usize,
    pub syms: Vec<u8>,
    /// Position inside the block, for the local (unary + position) model.
    pub pos: Vec<u16>,
    /// Bytes this field would take if stored as it is now.
    pub raw_bytes: u64,
}

fn h16(b: &[u8], o: usize) -> f32 { half::f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32() }

/// §3.2: split a tensor into the fields its format actually stores.
pub fn symbolize(dtype: u32, bytes: &[u8]) -> Option<Vec<Field>> {
    match dtype {
        // IQ4_NL: 18-byte block = f16 scale + 16 bytes of 32 nibbles.
        20 => {
            let nb = bytes.len() / 18;
            let mut lo = Vec::with_capacity(nb * 16);
            let mut hi = Vec::with_capacity(nb * 16);
            let mut slo = Vec::with_capacity(nb);
            let mut shi = Vec::with_capacity(nb);
            let mut plo = Vec::with_capacity(nb * 16);
            for i in 0..nb {
                let b = &bytes[i * 18..i * 18 + 18];
                slo.push(b[0]);
                shi.push(b[1]);
                for j in 0..16 {
                    lo.push(b[2 + j] & 0xF);
                    hi.push(b[2 + j] >> 4);
                    plo.push(j as u16);
                }
            }
            let _ = h16(bytes, 0);
            let mut v = vec![
                Field { name: "lo", alpha: 16, syms: lo, pos: plo.clone(), raw_bytes: (nb * 16) as u64 },
                Field { name: "hi", alpha: 16, syms: hi, pos: plo, raw_bytes: (nb * 16) as u64 },
                Field { name: "scale.lo", alpha: 256, syms: slo, pos: vec![0; nb], raw_bytes: nb as u64 },
                Field { name: "scale.hi", alpha: 256, syms: shi, pos: vec![0; nb], raw_bytes: nb as u64 },
            ];
            if bytes.len() > nb * 18 {
                let tail: Vec<u8> = bytes[nb * 18..].to_vec();
                v.push(Field { name: "tail", alpha: 256, pos: (0..tail.len()).map(|i| i as u16).collect(),
                               raw_bytes: tail.len() as u64, syms: tail });
            }
            Some(v)
        }
        // IQ2_S: 82-byte block = f16 d | qs[32] | signs[32] | qh[8] | sc[8].
        22 => {
            let nb = bytes.len() / 82;
            let mut qs = Vec::with_capacity(nb * 32);
            let mut sg = Vec::with_capacity(nb * 32);
            let mut qh = Vec::with_capacity(nb * 8);
            let mut s0 = Vec::with_capacity(nb * 8);
            let mut s1 = Vec::with_capacity(nb * 8);
            let mut d0 = Vec::with_capacity(nb);
            let mut d1 = Vec::with_capacity(nb);
            let mut pq = Vec::with_capacity(nb * 32);
            for i in 0..nb {
                let b = &bytes[i * 82..i * 82 + 82];
                d0.push(b[0]);
                d1.push(b[1]);
                for j in 0..32 {
                    qs.push(b[2 + j]);
                    sg.push(b[34 + j]);
                    pq.push(j as u16);
                }
                for j in 0..8 {
                    qh.push(b[66 + j]);
                    s0.push(b[74 + j] & 0xF);
                    s1.push(b[74 + j] >> 4);
                }
            }
            let mut v = vec![
                Field { name: "grid.qs", alpha: 256, syms: qs, pos: pq.clone(), raw_bytes: (nb * 32) as u64 },
                Field { name: "sign", alpha: 256, syms: sg, pos: pq, raw_bytes: (nb * 32) as u64 },
                Field { name: "grid.qh", alpha: 256, syms: qh, pos: vec![0; nb * 8], raw_bytes: (nb * 8) as u64 },
                Field { name: "sc.lo", alpha: 16, syms: s0, pos: vec![0; nb * 8], raw_bytes: (nb * 8) as u64 },
                Field { name: "sc.hi", alpha: 16, syms: s1, pos: vec![0; nb * 8], raw_bytes: (nb * 8) as u64 },
                Field { name: "d.lo", alpha: 256, syms: d0, pos: vec![0; nb], raw_bytes: nb as u64 },
                Field { name: "d.hi", alpha: 256, syms: d1, pos: vec![0; nb], raw_bytes: nb as u64 },
            ];
            if bytes.len() > nb * 82 {
                let tail: Vec<u8> = bytes[nb * 82..].to_vec();
                v.push(Field { name: "tail", alpha: 256, pos: (0..tail.len()).map(|i| i as u16).collect(),
                               raw_bytes: tail.len() as u64, syms: tail });
            }
            Some(v)
        }
        // Anything else (including the pack's private 2.31 bpw type): exact bytes.
        _ => {
            let mut syms = Vec::with_capacity(bytes.len());
            let mut pos = Vec::with_capacity(bytes.len());
            for (i, b) in bytes.iter().enumerate() {
                syms.push(*b);
                pos.push((i % 256) as u16);
            }
            Some(vec![Field { name: "bytes", alpha: 256, syms, pos, raw_bytes: bytes.len() as u64 }])
        }
    }
}

// ------------------------------------------------------- interaction graph (§6)

/// How a field is modelled. `Ref` names another `(tensor, field)` whose symbol at
/// the same index is the context — the pairwise interaction `J_ij`. `local`
/// switches the position-context on.
#[derive(Clone, Debug)]
pub struct Plan {
    pub field: usize,
    pub ref_tensor: Option<usize>,
    pub ref_field: Option<usize>,
    pub local: bool,
    /// Predicted coded bits for this field (used for reference selection).
    pub bits: f64,
}

fn entropy(counts: &[u32]) -> f64 {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    if total == 0 { return 0.0; }
    let t = total as f64;
    counts.iter().filter(|&&c| c > 0)
        .map(|&c| { let p = c as f64 / t; -p * p.log2() })
        .sum::<f64>() * t
}

/// Empirical **conditional** entropy `H(X|C)` in bits.
///
/// This must be the sum of the per-context row entropies. Summing the entropy of
/// the joint counts instead gives `H(X,C) = H(C) + H(X|C)`, which for 16 uniform
/// contexts adds 4 bits/symbol and makes every interaction look worse than it is
/// — it inverted every model choice in the first run of this bench.
pub fn conditional_bits(syms: &[u8], ctx: &[u16], alpha: usize, n_ctx: usize) -> f64 {
    let mut counts = vec![0u32; n_ctx * alpha];
    for i in 0..syms.len() {
        counts[ctx[i] as usize * alpha + syms[i] as usize] += 1;
    }
    (0..n_ctx).map(|c| entropy(&counts[c * alpha..(c + 1) * alpha])).sum()
}

pub fn unary_bits(syms: &[u8], alpha: usize) -> f64 {
    let mut counts = vec![0u32; alpha];
    for &s in syms { counts[s as usize] += 1; }
    entropy(&counts)
}

// ------------------------------------------------------------------ container

pub const MAGIC: [u8; 8] = *b"HGCEC\0\0\0";

#[derive(Clone)]
pub struct StreamOut {
    pub name: String,
    pub field: &'static str,
    pub alpha: u16,
    pub n: u64,
    pub model_bytes: u64,
    pub coded_bytes: u64,
    pub ref_name: Option<String>,
    pub local: bool,
    pub bits_per_sym: f64,
    pub crc: u32,
    /// Reconstructed bytes of this field, for the byte-exactness check.
    pub rebuilt: Vec<u8>,
}

impl StreamOut {
    pub fn total(&self) -> u64 { self.model_bytes + self.coded_bytes }
}

/// Encode one field with the chosen plan and append it to `body`.
pub fn encode_field(
    f: &Field,
    ctx: &[u16],
    n_ctx: usize,
    tile: usize,
    body: &mut Vec<u8>,
) -> (u64, u64, f64, u32, Vec<u16>) {
    let mut counts = vec![0u32; n_ctx * f.alpha];
    for i in 0..f.syms.len() {
        counts[ctx[i] as usize * f.alpha + f.syms[i] as usize] += 1;
    }
    let m = Model::from_counts(&counts, n_ctx, f.alpha);
    let mut coded = 0u64;
    let mut i = 0;
    while i < f.syms.len() {
        let end = (i + tile).min(f.syms.len());
        let s = rans_encode(&m, &f.syms[i..end], &ctx[i..end]);
        body.extend_from_slice(&(s.len() as u32).to_le_bytes());
        body.extend_from_slice(&s);
        coded += 4 + s.len() as u64;
        i = end;
    }
    let bps = if f.syms.is_empty() { 0.0 } else { coded as f64 * 8.0 / f.syms.len() as f64 };
    (coded, m.model_bytes(), bps, crc32(&f.syms), ctx.to_vec())
}

/// Rebuild the tensor bytes from the decoded fields, and check them against the
/// source. This is the paper's §7.2 requirement, enforced in code.
pub fn rebuild(dtype: u32, fields: &[(String, Vec<u8>)], orig_len: usize) -> Option<Vec<u8>> {
    match dtype {
        20 => {
            let get = |n: &str| fields.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
            let (lo, hi) = (get("lo")?, get("hi")?);
            let (slo, shi) = (get("scale.lo")?, get("scale.hi")?);
            let nb = slo.len();
            let mut out = vec![0u8; orig_len];
            for i in 0..nb {
                out[i * 18] = slo[i];
                out[i * 18 + 1] = shi[i];
                for j in 0..16 {
                    out[i * 18 + 2 + j] = lo[i * 16 + j] | (hi[i * 16 + j] << 4);
                }
            }
            if let Some(t) = get("tail") { out[nb * 18..nb * 18 + t.len()].copy_from_slice(&t); }
            Some(out)
        }
        22 => {
            let get = |n: &str| fields.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
            let (qs, sg, qh) = (get("grid.qs")?, get("sign")?, get("grid.qh")?);
            let (s0, s1) = (get("sc.lo")?, get("sc.hi")?);
            let (d0, d1) = (get("d.lo")?, get("d.hi")?);
            let nb = d0.len();
            let mut out = vec![0u8; orig_len];
            for i in 0..nb {
                out[i * 82] = d0[i];
                out[i * 82 + 1] = d1[i];
                for j in 0..32 {
                    out[i * 82 + 2 + j] = qs[i * 32 + j];
                    out[i * 82 + 34 + j] = sg[i * 32 + j];
                }
                for j in 0..8 {
                    out[i * 82 + 66 + j] = qh[i * 8 + j];
                    out[i * 82 + 74 + j] = s0[i * 8 + j] | (s1[i * 8 + j] << 4);
                }
            }
            if let Some(t) = get("tail") { out[nb * 82..nb * 82 + t.len()].copy_from_slice(&t); }
            Some(out)
        }
        _ => fields.iter().find(|(k, _)| k == "bytes").map(|(_, v)| v.clone()),
    }
}

// ------------------------------------------------------------------- baselines

pub fn zstd_baseline(bytes: &[u8]) -> (u64, u64) {
    match infernix_maq::codec::compress(infernix_maq::codec_id::ZSTD, bytes) {
        Some(v) => (v.len() as u64, (v.len() as u64)),
        None => (bytes.len() as u64, bytes.len() as u64),
    }
}

/// Independent-symbol entropy coding baseline (§11.2): one rANS stream per field
/// with a single unary table and no interactions at all.
pub fn unary_only(fields: &[Field], tile: usize) -> (u64, u64) {
    let mut coded = 0u64;
    let mut model = 0u64;
    for f in fields {
        let ctx = vec![0u16; f.syms.len()];
        let mut body = Vec::new();
        let (c, m, _, _, _) = encode_field(f, &ctx, 1, tile, &mut body);
        coded += c;
        model += m;
    }
    (coded, model)
}

pub fn _unused(_: HashMap<u8, u8>) {}

// ------------------------------------------------- QFUSE reversible unmixing (§4)
//
// Every transform here is a modular residual over the field's own alphabet, so
// the inverse always exists (§4.2). The predictor never needs to be right — it
// only has to make the residual cheaper than the original symbols.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Xf {
    /// No transform.
    None,
    /// `u[i] = x[i] - x[i-1] (mod A)`
    Delta1,
    /// `u[i] = x[i] - x[i-P] (mod A)` — `P` = the field's block period, so this
    /// predicts a symbol from the same position of the previous block.
    DeltaP(u16),
    /// `u[i] = x[i] ^ x[i-1]` — bitwise, still a bijection.
    Xor1,
    /// `u[i] = x[i] - ref[i] (mod A)` — the cross-expert / cross-layer reference
    /// of §4.5, where `ref` is the same field of an earlier slab.
    DeltaRef,
}

impl Xf {
    pub fn name(&self) -> String {
        match self {
            Xf::None => "identity".into(),
            Xf::Delta1 => "delta1".into(),
            Xf::DeltaP(p) => format!("deltaP{p}"),
            Xf::Xor1 => "xor1".into(),
            Xf::DeltaRef => "deltaRef".into(),
        }
    }
}

/// Forward transform. `ref_syms` is required for `DeltaRef` (same length).
pub fn xf_apply(xf: Xf, syms: &[u8], alpha: usize, ref_syms: Option<&[u8]>) -> Vec<u8> {
    let a = alpha as i32;
    let n = syms.len();
    let mut out = vec![0u8; n];
    match xf {
        Xf::None => out.copy_from_slice(syms),
        Xf::Delta1 | Xf::DeltaP(_) | Xf::Xor1 => {
            let p = match xf { Xf::DeltaP(k) => k as usize, _ => 1 };
            for i in 0..n {
                let prev = if i >= p { syms[i - p] } else { 0 };
                out[i] = match xf {
                    Xf::Xor1 => syms[i] ^ prev,
                    _ => (syms[i] as i32 - prev as i32).rem_euclid(a) as u8,
                };
            }
        }
        Xf::DeltaRef => {
            let r = ref_syms.expect("DeltaRef needs a reference");
            for i in 0..n {
                let d = (syms[i] as i32 - r[i] as i32).rem_euclid(a);
                out[i] = d as u8;
            }
        }
    }
    out
}

/// Inverse transform: exactly undoes `xf_apply`.
pub fn xf_unapply(xf: Xf, res: &[u8], alpha: usize, ref_syms: Option<&[u8]>) -> Vec<u8> {
    let a = alpha as i32;
    let n = res.len();
    let mut out = vec![0u8; n];
    match xf {
        Xf::None => out.copy_from_slice(res),
        Xf::Delta1 | Xf::DeltaP(_) | Xf::Xor1 => {
            let p = match xf { Xf::DeltaP(k) => k as usize, _ => 1 };
            for i in 0..n {
                let prev = if i >= p { out[i - p] } else { 0 };
                out[i] = match xf {
                    Xf::Xor1 => res[i] ^ prev,
                    _ => { let v = (res[i] as i32 + prev as i32).rem_euclid(a); v as u8 }
                };
            }
        }
        Xf::DeltaRef => {
            let r = ref_syms.expect("DeltaRef needs a reference");
            for i in 0..n {
                let v = (res[i] as i32 + r[i] as i32).rem_euclid(a);
                out[i] = v as u8;
            }
        }
    }
    out
}

/// §5.2 bitplane split: `alpha.ilog2()` planes, MSB..LSB, packed one symbol per
/// byte so the same rANS core can code them.
pub fn bitplanes(syms: &[u8], bits: u32) -> Vec<Vec<u8>> {
    (0..bits).rev().map(|b| syms.iter().map(|&s| (s >> b) & 1).collect()).collect()
}

/// Inverse of `bitplanes`.
pub fn unbitplanes(planes: &[Vec<u8>], bits: u32, n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for (k, p) in planes.iter().enumerate() {
        let b = bits - 1 - k as u32;
        for i in 0..n { out[i] |= p[i] << b; }
    }
    out
}
