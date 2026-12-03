//! Llama model forward pass — from-scratch implementation.
//!
//! Loads weights from GGUF, runs the full transformer:
//! RMSNorm → Attention → RMSNorm → FFN (SiLU gated)
//! Supports GQA (grouped query attention), RoPE, and paged KV cache.

use infernix_core::{ModelSpec, Result};
use infernix_model::GgufReader;
use infernix_tensor::ops;
use infernix_tensor::cpu::CpuStorage;

use crate::cpu_moe::{self, CpuQuantFormat, QK_K, Q8_K_BYTES};

/// A weight matrix `[n out rows x k in cols]` (GGUF order): dequantized f32,
/// or kept in its GGUF block format and multiplied against Q8_K activations by
/// the host MoE kernels. Distributed stages keep the quantized form, so a
/// phone holds a Q4_K layer in ~1/7 of the f32 memory.
#[derive(Clone)]
pub(crate) enum Mat {
    F32(Vec<f32>),
    Q { fmt: CpuQuantFormat, rows: usize, cols: usize, data: WBytes },
    /// Q8_0 blocks (`cpu_q8`): every format and width the native kernels
    /// cannot take, requantized at load.
    Q8 { rows: usize, cols: usize, data: WBytes },
    /// Q4_0 / Q4_1 / Q5_0 / Q5_1 as stored (`cpu_kq` 32-block kernels).
    B32 { q: infernix_tensor::ggml_quant::QFmt, rows: usize, cols: usize, data: WBytes },
}

/// Weight bytes: a range of the GGUF mapping when the tensor is used in its
/// file format (no copy: the file's pages ARE the weights, so a 5 GB model
/// costs 5 GB, not 5 GB of copies plus 5 GB of touched file pages), or an
/// owned buffer for converted tensors and `--no-mmap`. Cloning is cheap.
#[derive(Clone)]
enum WBytes {
    Mapped { map: std::sync::Arc<memmap2::Mmap>, start: usize, end: usize },
    Owned(std::sync::Arc<Vec<u8>>),
}

impl std::ops::Deref for WBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            WBytes::Mapped { map, start, end } => &map[*start..*end],
            WBytes::Owned(v) => v,
        }
    }
}

impl WBytes {
    fn owned(v: Vec<u8>) -> Self { WBytes::Owned(std::sync::Arc::new(v)) }

    /// A tensor's bytes as stored: borrowed from the mapping, or (with
    /// `--no-mmap`, `INFERNIX_MMAP=0`) an owned copy whose file pages are then
    /// dropped from the cache.
    fn tensor(gguf: &GgufReader, name: &str) -> Result<Self> {
        let mmap_on = std::env::var("INFERNIX_MMAP").map(|v| v != "0").unwrap_or(true);
        if mmap_on {
            let (map, start, end) = gguf.tensor_map(name)?;
            Ok(WBytes::Mapped { map, start, end })
        } else {
            Ok(WBytes::owned(gguf.tensor_bytes_owned_release(name)?))
        }
    }

    /// A sub-range of these bytes (a row block of a merged tensor: rows are
    /// self-contained for every GGUF quant format, so the slice is the
    /// weight rows and nothing else).
    fn slice(&self, off: usize, len: usize) -> Self {
        match self {
            WBytes::Mapped { map, start, end } => {
                let s = (*start + off).min(*end);
                let e = (s + len).min(*end);
                WBytes::Mapped { map: map.clone(), start: s, end: e }
            }
            WBytes::Owned(v) => WBytes::owned(v[off..(off + len).min(v.len())].to_vec()),
        }
    }
}

/// 8-lane dot product (separate accumulators so it vectorizes).
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::cpu_moe::{cpu_isa, CpuIsa};
        match cpu_isa() {
            // SAFETY: the ISA tier was detected.
            CpuIsa::Avx512Vnni | CpuIsa::Avx512 => return unsafe { dot_avx512(a, b) },
            CpuIsa::Avx2 => return unsafe { dot_avx2(a, b) },
            _ => {}
        }
    }
    dot_body(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 { dot_body(a, b) }
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 { dot_body(a, b) }

#[inline(always)]
fn dot_body(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) { for i in 0..8 { acc[i] += x[i] * y[i]; } }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

/// Causal GQA attention on the host for `n` new rows at positions
/// `pos0..pos0+n` over a cache of `pos0 + n` K/V rows; returns `[n, nh * hd]`.
///
/// Flash-attention structure (llama.cpp's CPU flash-attn, algorithm only):
/// one task per (KV head, block of query rows, cache range) walks its cache
/// range once in tiles; each K/V tile is dequantized once and shared by every
/// query row of the block and every query head of the GQA group, with an
/// online softmax. With few query blocks (decode) the cache range is split
/// across threads and the partial results merged by log-sum-exp.
pub(crate) fn attend(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore,
                     n: usize, nh: usize, nkv: usize, hd: usize, pos0: usize) -> Vec<f32> {
    attend_lse(q, ck, cv, n, nh, nkv, hd, pos0, None)
}

/// `attend`, also writing each (row, head)'s log-sum-exp of the scaled
/// scores to `lse` (`n * nh`), so other keys can be merged in afterwards.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_lse(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore,
                         n: usize, nh: usize, nkv: usize, hd: usize, pos0: usize,
                         mut lse: Option<&mut [f32]>) -> Vec<f32> {
    let lp = lse.as_deref_mut().map_or(0usize, |l| l.as_mut_ptr() as usize);
    let qb_rows: usize = std::env::var("INX_ATTN_QB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    #[allow(non_snake_case)] let QB = qb_rows;
    const KT: usize = 32;
    let grp = (nh / nkv).max(1);
    let scale = 1.0 / (hd as f32).sqrt();
    let total = pos0 + n;
    let nqb = n.div_ceil(QB);
    let base = nkv * nqb;
    let threads = crate::cpu_moe::worker_threads();
    let ns = if base >= threads { 1 } else { (2 * threads).div_ceil(base).min(total.div_ceil(KT)).max(1) };
    let span = total.div_ceil(ns).div_ceil(KT) * KT;
    let nq = QB * grp;
    // Per task: nq x (m, l, acc[hd]).
    let stride = hd + 2;
    let mut parts = vec![0f32; base * ns * nq * stride];
    let pp = parts.as_mut_ptr() as usize;
    crate::cpu_moe::par_for(base * ns, |task| {
        let (bt, sp) = (task / ns, task % ns);
        let (kh, qb) = (bt / nqb, bt % nqb);
        let (t0, t1) = (qb * QB, ((qb + 1) * QB).min(n));
        // SAFETY: each task owns its slice of `parts`.
        let part = unsafe { std::slice::from_raw_parts_mut((pp as *mut f32).add(task * nq * stride), nq * stride) };
        for qi in 0..nq { part[qi * stride] = f32::NEG_INFINITY; }
        let k_start = sp * span;
        let k_end = ((sp + 1) * span).min(pos0 + t1);
        attn_task(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end);
    });
    // Merge the cache-range splits: M = max m_s, L = sum e^(m_s-M) l_s,
    // O = sum e^(m_s-M) acc_s / L.
    let mut att = vec![0f32; n * nh * hd];
    let ap = att.as_mut_ptr() as usize;
    crate::cpu_moe::par_for(base, |bt| {
        let (kh, qb) = (bt / nqb, bt % nqb);
        let (t0, t1) = (qb * QB, ((qb + 1) * QB).min(n));
        for t in t0..t1 {
            for g in 0..grp {
                let qi = (t - t0) * grp + g;
                let hh = kh * grp + g;
                let at = |s: usize| &parts[((bt * ns + s) * nq + qi) * stride..((bt * ns + s) * nq + qi + 1) * stride];
                let mx = (0..ns).map(|s| at(s)[0]).fold(f32::NEG_INFINITY, f32::max);
                // SAFETY: (t, hh) output slices are disjoint across tasks.
                let o = unsafe { std::slice::from_raw_parts_mut((ap as *mut f32).add((t * nh + hh) * hd), hd) };
                let mut lsum = 0f32;
                for s in 0..ns {
                    let p = at(s);
                    if p[0] == f32::NEG_INFINITY { continue; }
                    let w = (p[0] - mx).exp();
                    lsum += w * p[1];
                    for (a, v) in o.iter_mut().zip(&p[2..]) { *a += w * v; }
                }
                let inv = 1.0 / lsum;
                for a in o.iter_mut() { *a *= inv; }
                // SAFETY: one (t, hh) entry per task, like `o`.
                if lp != 0 { unsafe { *(lp as *mut f32).add(t * nh + hh) = mx + lsum.ln(); } }
            }
        }
    });
    att
}

/// One flash-attention task (see `attend`), compiled per vector width.
#[allow(clippy::too_many_arguments)]
fn attn_task(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore, part: &mut [f32],
             kh: usize, t0: usize, t1: usize, pos0: usize, nh: usize, grp: usize, hd: usize, scale: f32,
             k_start: usize, k_end: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::cpu_moe::{cpu_isa, CpuIsa};
        match cpu_isa() {
            // SAFETY: the ISA tier was detected.
            CpuIsa::Avx512Vnni | CpuIsa::Avx512 =>
                return unsafe { attn_task_avx512(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end) },
            CpuIsa::Avx2 =>
                return unsafe { attn_task_avx2(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end) },
            _ => {}
        }
    }
    attn_task_body(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_task_avx512(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore, part: &mut [f32],
                           kh: usize, t0: usize, t1: usize, pos0: usize, nh: usize, grp: usize, hd: usize, scale: f32,
                           k_start: usize, k_end: usize) {
    attn_task_body(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_task_avx2(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore, part: &mut [f32],
                         kh: usize, t0: usize, t1: usize, pos0: usize, nh: usize, grp: usize, hd: usize, scale: f32,
                         k_start: usize, k_end: usize) {
    attn_task_body(q, ck, cv, part, kh, t0, t1, pos0, nh, grp, hd, scale, k_start, k_end)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn attn_task_body(q: &[f32], ck: &crate::kv_store::KvStore, cv: &crate::kv_store::KvStore, part: &mut [f32],
                  kh: usize, t0: usize, t1: usize, pos0: usize, nh: usize, grp: usize, hd: usize, scale: f32,
                  k_start: usize, k_end: usize) {
    const KT: usize = 32;
    let stride = hd + 2;
    let mut kb = vec![0f32; KT * hd];
    let mut vb = vec![0f32; KT * hd];
    let mut sc = [0f32; KT];
    let mut j0 = k_start;
    while j0 < k_end {
        let j1 = (j0 + KT).min(k_end);
        for j in j0..j1 {
            ck.read(j, kh * hd, &mut kb[(j - j0) * hd..(j - j0 + 1) * hd]);
            cv.read(j, kh * hd, &mut vb[(j - j0) * hd..(j - j0 + 1) * hd]);
        }
        for t in t0..t1 {
            let jl = j1.min(pos0 + t + 1);
            if jl <= j0 { continue; }
            for g in 0..grp {
                let hh = kh * grp + g;
                let qv = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
                let qi = (t - t0) * grp + g;
                let st = &mut part[qi * stride..(qi + 1) * stride];
                let mut tmax = f32::NEG_INFINITY;
                for j in j0..jl {
                    let s = dot(qv, &kb[(j - j0) * hd..(j - j0 + 1) * hd]) * scale;
                    sc[j - j0] = s;
                    if s > tmax { tmax = s; }
                }
                let (m, rest) = st.split_at_mut(1);
                let (l, acc) = rest.split_at_mut(1);
                if tmax > m[0] {
                    let corr = if m[0] == f32::NEG_INFINITY { 0.0 } else { (m[0] - tmax).exp() };
                    if corr != 1.0 { for a in acc.iter_mut() { *a *= corr; } l[0] *= corr; }
                    m[0] = tmax;
                }
                for j in j0..jl {
                    let p = (sc[j - j0] - m[0]).exp();
                    l[0] += p;
                    for (a, v) in acc.iter_mut().zip(&vb[(j - j0) * hd..(j - j0 + 1) * hd]) { *a += p * v; }
                }
            }
        }
        j0 = j1;
    }
}

/// Wall time and weight bytes of `Mat::mm` calls, for `INFERNIX_DBG_Q35_PROF`.
pub static MM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MM_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Mat {
    /// `a [m x k] @ Wᵀ` -> `[m x n]`.
    pub(crate) fn mm(&self, a: &[f32], m: usize, k: usize, n: usize) -> CpuStorage {
        let t0 = std::time::Instant::now();
        let r = self.mm_inner(a, m, k, n);
        MM_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MM_BYTES.fetch_add(self.bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    fn mm_inner(&self, a: &[f32], m: usize, k: usize, n: usize) -> CpuStorage {
        match self {
            Mat::Q8 { rows, cols, data } => {
                debug_assert!(*cols == k && *rows == n);
                CpuStorage::from_vec(crate::cpu_q8::matmul(data, a, m, k, n))
            }
            Mat::B32 { q, rows, cols, data } => {
                debug_assert!(*cols == k && *rows == n);
                CpuStorage::from_vec(crate::cpu_q8::matmul_b32(*q, data, a, m, k, n))
            }
            Mat::F32(w) => ops::matmul_transb(a, w, m, k, n),
            Mat::Q { fmt, rows, cols, data } => {
                debug_assert!(*cols == k && *rows == n);
                let mut out = vec![0f32; m * n];
                let xrow = (cols / QK_K) * Q8_K_BYTES;
                let mut xq = vec![0u8; m * xrow];
                if m <= 4 {
                    for i in 0..m {
                        cpu_moe::quantize_row_q8_k(&a[i * k..(i + 1) * k], &mut xq[i * xrow..(i + 1) * xrow]);
                    }
                } else {
                    // A prompt chunk: one row per task (serial, this was ~half
                    // the matmul time of a prefill).
                    let xp = xq.as_mut_ptr() as usize;
                    cpu_moe::par_for(m, |i| {
                        // SAFETY: row i of xq is written by this task only.
                        let o = unsafe { std::slice::from_raw_parts_mut((xp as *mut u8).add(i * xrow), xrow) };
                        cpu_moe::quantize_row_q8_k(&a[i * k..(i + 1) * k], o);
                    });
                }
                if m == 1 {
                    cpu_moe::cpu_gemv(*fmt, data, &xq, *cols, *rows, &mut out);
                } else {
                    // One read of the weights for all m rows (prefill, verify).
                    cpu_moe::cpu_gemm_rows(*fmt, data, &xq, m, *cols, *rows, &mut out);
                }
                CpuStorage::from_vec(out)
            }
        }
    }

    fn bytes(&self) -> usize {
        match self { Mat::F32(w) => w.len() * 4, Mat::Q { data, .. } | Mat::Q8 { data, .. } | Mat::B32 { data, .. } => data.len() }
    }

    fn is_empty(&self) -> bool { self.bytes() == 0 }

    /// Row `r` as f32 (`width` columns): a slice copy, or one row decoded from
    /// its blocks — the token-embedding lookup without an f32 copy of the table.
    fn row(&self, r: usize, width: usize) -> Option<Vec<f32>> {
        match self {
            Mat::F32(w) => w.get(r * width..(r + 1) * width).map(|x| x.to_vec()),
            Mat::Q8 { rows, cols, data } => (r < *rows).then(|| crate::cpu_q8::decode_row(data, *cols, r)),
            Mat::B32 { q, rows, cols, data } => (r < *rows).then(|| {
                let rb = q.row_bytes(*cols);
                infernix_tensor::ggml_quant::decode(*q, &data[r * rb..(r + 1) * rb], *cols)
            }),
            Mat::Q { fmt, rows, cols, data } => {
                if r >= *rows { return None; }
                use infernix_tensor::ggml_quant::QFmt;
                let q = match fmt { CpuQuantFormat::Q4K => QFmt::Q4_K, CpuQuantFormat::Q6K => QFmt::Q6_K,
                                    CpuQuantFormat::Gq(q) => *q };
                let rb = q.row_bytes(*cols);
                Some(infernix_tensor::ggml_quant::decode(q, &data[r * rb..(r + 1) * rb], *cols))
            }
        }
    }
}

/// Load a 2D tensor quantized whatever its width (embedding tables: rows are
/// decoded one at a time, so the 256-column rule of `mm` does not apply).
fn load_table(gguf: &GgufReader, name: &str, quant: bool) -> Result<Mat> {
    if quant {
        if let Some(info) = gguf.tensors.get(name) {
            if info.shape.len() == 2 {
                // Q8_0 rows decode as fast either way, and as `Mat::Q8` a
                // tied LM head reuses the table with the SIMD kernel.
                if info.dtype == infernix_core::DType::Q8_0 && info.shape[0] % 32 == 0 {
                    let data = WBytes::tensor(gguf, name)?;
                    return Ok(Mat::Q8 { rows: info.shape[1], cols: info.shape[0], data });
                }
                if let Some(fmt) = crate::dist::experts::cpu_fmt(info.dtype) {
                    let data = WBytes::tensor(gguf, name)?;
                    return Ok(Mat::Q { fmt, rows: info.shape[1], cols: info.shape[0], data });
                }
            }
        }
    }
    Ok(Mat::F32(gguf.load_tensor_f32(name)?))
}

/// Load `name` quantized when asked and the format/shape allow it (2D,
/// columns a multiple of 256, a block format the CPU kernels decode), else f32.
pub(crate) fn load_mat(gguf: &GgufReader, name: &str, quant: bool) -> Result<Mat> {
    if quant {
        if let Some(info) = gguf.tensors.get(name) {
            if info.shape.len() == 2 {
                let (rows, cols) = (info.shape[1], info.shape[0]);
                // Q4_K / Q6_K keep their own kernels (multiple-of-256 rows).
                if cols % QK_K == 0 {
                    if let Some(fmt @ (CpuQuantFormat::Q4K | CpuQuantFormat::Q6K)) = crate::dist::experts::cpu_fmt(info.dtype) {
                        let data = WBytes::tensor(gguf, name)?;
                        return Ok(Mat::Q { fmt, rows, cols, data });
                    }
                }
                // Native kernels for the remaining common formats, as stored.
                if let Some(q) = infernix_tensor::ggml_quant::QFmt::from_dtype(info.dtype) {
                    if crate::cpu_kq::supported_k(q) && cols % QK_K == 0 {
                        let data = WBytes::tensor(gguf, name)?;
                        return Ok(Mat::Q { fmt: CpuQuantFormat::Gq(q), rows, cols, data });
                    }
                    if crate::cpu_kq::supported_32(q) && cols % 32 == 0 {
                        let data = WBytes::tensor(gguf, name)?;
                        return Ok(Mat::B32 { q, rows, cols, data });
                    }
                }
                // Everything else that is quantized or half precision: Q8_0.
                // Q8_0 sources are taken as they are; F32 stays exact.
                if cols % 32 == 0 && info.dtype != infernix_core::DType::F32 {
                    let data = if info.dtype == infernix_core::DType::Q8_0 {
                        WBytes::tensor(gguf, name)?
                    } else {
                        let q = crate::cpu_q8::quantize_weights(&gguf.load_tensor_f32(name)?);
                        gguf.release_tensor_pages(name);
                        WBytes::owned(q)
                    };
                    return Ok(Mat::Q8 { rows, cols, data });
                }
            }
        }
    }
    Ok(Mat::F32(gguf.load_tensor_f32(name)?))
}

/// Load rows `[row_lo, row_hi)` of a 2D tensor as a `Mat` of their own.
///
/// bartowski / Unsloth UD quants fuse the DeltaNet projections into single
/// tensors (`attn_qkv_gate` = qkv|gate, `ssm_beta_alpha` = beta|alpha). A row
/// is a self-contained byte run in every GGUF block format, so slicing rows is
/// byte-identical to the split tensors and nothing is dequantized.
pub(crate) fn load_mat_rows(gguf: &GgufReader, name: &str, row_lo: usize, row_hi: usize,
                            quant: bool) -> Result<Mat> {
    let info = gguf.tensors.get(name).ok_or_else(|| {
        infernix_core::InfernixError::ModelLoadError(format!("Tensor not found: {name}"))
    })?;
    if info.shape.len() != 2 {
        return Err(infernix_core::InfernixError::ModelLoadError(format!(
            "{name}: a row slice needs a 2D shape, got {:?}", info.shape)));
    }
    let (cols, rows) = (info.shape[0], info.shape[1]);
    if row_lo >= row_hi || row_hi > rows {
        return Err(infernix_core::InfernixError::ModelLoadError(format!(
            "{name}: slice [{row_lo},{row_hi}) outside {rows} rows")));
    }
    let nrows = row_hi - row_lo;
    let dtype = info.dtype;

    if quant {
        // Q4_K / Q6_K keep their own kernels (multiple-of-256 columns).
        if cols % QK_K == 0 {
            if let Some(fmt @ (CpuQuantFormat::Q4K | CpuQuantFormat::Q6K)) = crate::dist::experts::cpu_fmt(dtype) {
                let full = WBytes::tensor(gguf, name)?;
                let rb = full.len() / rows;
                return Ok(Mat::Q { fmt, rows: nrows, cols, data: full.slice(row_lo * rb, nrows * rb) });
            }
        }
        // Native kernels for the remaining common formats, as stored.
        if let Some(q) = infernix_tensor::ggml_quant::QFmt::from_dtype(dtype) {
            if crate::cpu_kq::supported_k(q) && cols % QK_K == 0 {
                let full = WBytes::tensor(gguf, name)?;
                let rb = full.len() / rows;
                return Ok(Mat::Q { fmt: CpuQuantFormat::Gq(q), rows: nrows, cols,
                                   data: full.slice(row_lo * rb, nrows * rb) });
            }
            if crate::cpu_kq::supported_32(q) && cols % 32 == 0 {
                let full = WBytes::tensor(gguf, name)?;
                let rb = full.len() / rows;
                return Ok(Mat::B32 { q, rows: nrows, cols, data: full.slice(row_lo * rb, nrows * rb) });
            }
        }
        // Everything else quantized or half precision: Q8_0 — taken as stored
        // or requantized from the f32 copy, then sliced.
        if cols % 32 == 0 && dtype != infernix_core::DType::F32 {
            if dtype == infernix_core::DType::Q8_0 {
                let full = WBytes::tensor(gguf, name)?;
                let rb = full.len() / rows;
                return Ok(Mat::Q8 { rows: nrows, cols, data: full.slice(row_lo * rb, nrows * rb) });
            }
            let data = crate::cpu_q8::quantize_weights(&gguf.load_tensor_f32(name)?);
            let rb = data.len() / rows;
            return Ok(Mat::Q8 { rows: nrows, cols, data: WBytes::owned(data).slice(row_lo * rb, nrows * rb) });
        }
    }
    // F32 (or a format no kernel takes): decode, then keep the rows asked for.
    let w = gguf.load_tensor_f32(name)?;
    Ok(Mat::F32(w[row_lo * cols..row_hi * cols].to_vec()))
}

/// A single transformer layer's weights.
struct LayerWeights {
    // Attention
    q_proj: Mat,      // (hidden, hidden)
    k_proj: Mat,      // (hidden, num_kv_heads * head_dim)
    v_proj: Mat,
    o_proj: Mat,      // (hidden, hidden)
    attn_norm: Vec<f32>,   // (hidden,)
    // Optional Qwen3-style per-head Q/K RMSNorm weights (head_dim each).
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    // Optional Qwen2-style biases (None for Llama/Mistral).
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,

    // FFN
    gate_proj: Mat,   // (hidden, intermediate)
    up_proj: Mat,
    down_proj: Mat,   // (intermediate, hidden)
    ffn_norm: Vec<f32>,    // (hidden,)
}

/// Per-layer KV cache for incremental generation.
/// K and V rows in the `-ctk` / `-ctv` formats (`kv_store`).
#[derive(Clone)]
struct KvLayerCache {
    k: crate::kv_store::KvStore,
    v: crate::kv_store::KvStore,
}

impl KvLayerCache {
    /// Empty cache for rows of `nkv * hd` values, types from `-ctk` / `-ctv`.
    fn new(nkv: usize, hd: usize) -> Result<Self> {
        use crate::kv_store::{KvFmt, KvStore};
        let e = |m: String| infernix_core::InfernixError::ModelLoadError(m);
        let fk = KvFmt::from_env("INX_CACHE_TYPE_K").map_err(e)?;
        let fv = KvFmt::from_env("INX_CACHE_TYPE_V").map_err(e)?;
        Ok(KvLayerCache { k: KvStore::new(fk, nkv * hd, hd).map_err(e)?, v: KvStore::new(fv, nkv * hd, hd).map_err(e)? })
    }
}

/// Full Llama model with all weights loaded into memory.
pub struct LlamaModel {
    // Embedding / output
    embed_tokens: Mat,          // (vocab_size, hidden)
    lm_head: Mat,               // (vocab_size, hidden) — often tied to embed
    norm: Vec<f32>,             // (hidden,)

    layers: Vec<LayerWeights>,

    pub spec: ModelSpec,

    // KV cache for incremental generation
    kv_cache: Vec<KvLayerCache>,
    kv_seq_len: usize,
    /// `--kv-cache opusedge`: KV eviction on the CPU path (see cpu_oe).
    oe: Option<crate::cpu_oe::CpuOe>,
    /// Global index of `layers[0]`: a distributed stage holds only the layer
    /// range `[layer_lo, layer_lo + layers.len())` of the model.
    pub layer_lo: usize,
    /// RoPE pairs adjacent elements (llama family) instead of split halves.
    rope_adjacent: bool,
    /// Llama-3.1+ `rope_freqs`: per-pair divisor of the rotation frequency
    /// (YaRN / linear scaling folded in, see `rope_scaling`).
    rope_freqs: Option<Vec<f32>>,
    /// YaRN `mscale^2` on the attention logits, applied to Q (1 otherwise).
    rope_q_scale: f32,
    /// Qwen3.5 / 3.6 / 3.8 hybrid (Gated DeltaNet + gated attention) layers,
    /// used instead of `layers` when the arch is `qwen35`.
    q35: Option<q35::Q35>,
}

/// One sequence's KV cache held outside the model, for serving several
/// sequences from one `LlamaModel` (CPU `--parallel`). `swap_seq_kv` makes it
/// the model's cache for a single-sequence forward (prefill); a multi-sequence
/// decode step reads each sequence's cache directly.
pub struct SeqKv {
    kv: Vec<KvLayerCache>,
    len: usize,
    /// Recurrent (DeltaNet) layers: this sequence's (conv, ssm) state each.
    rec: Vec<(Vec<f32>, Vec<f32>)>,
}

impl SeqKv {
    /// Tokens the sequence holds.
    pub fn len(&self) -> usize { self.len }

    /// A copy cut to its first `n` tokens; recurrent models also need the
    /// state after those `n` (a checkpoint) unless `n` is the whole sequence.
    pub fn prefix(&self, n: usize, rec: Option<&[(Vec<f32>, Vec<f32>)]>) -> SeqKv {
        let mut kv = self.kv.clone();
        for l in &mut kv { l.k.truncate(n); l.v.truncate(n); }
        SeqKv { kv, len: n.min(self.len), rec: rec.map_or_else(|| self.rec.clone(), |r| r.to_vec()) }
    }

    /// Host memory the sequence holds.
    pub fn bytes(&self) -> usize {
        self.kv.iter().map(|l| l.k.bytes_len() + l.v.bytes_len()).sum::<usize>()
            + self.rec.iter().map(|(c, s)| (c.len() + s.len()) * 4).sum::<usize>()
    }
}

/// Rotate one row of heads in place: NEOX (split halves) or NORM (adjacent
/// pairs), with optional per-pair frequency factors.
fn rope_row(x: &mut [f32], head_dim: usize, pos: usize, theta: f32, adjacent: bool, ff: Option<&[f32]>) {
    rope_row_at(x, head_dim, pos as f32, theta, adjacent, ff)
}

/// `rope_row` at any (also negative) position: rotations compose, so a row
/// already rotated to `p` rotated by `-d` is the row at `p - d`.
fn rope_row_at(x: &mut [f32], head_dim: usize, pos: f32, theta: f32, adjacent: bool, ff: Option<&[f32]>) {
    let half = head_dim / 2;
    for i in 0..half {
        let mut freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
        if let Some(f) = ff { if i < f.len() && f[i] > 0.0 { freq /= f[i]; } }
        let (s, c) = (pos * freq).sin_cos();
        for h in x.chunks_mut(head_dim) {
            let (a, b) = if adjacent { (2 * i, 2 * i + 1) } else { (i, i + half) };
            let (u, v) = (h[a], h[b]);
            h[a] = u * c - v * s;
            h[b] = u * s + v * c;
        }
    }
}

/// Per-head RMSNorm (Qwen3 Q/K norm) in place.
fn rms_heads(x: &mut [f32], w: &[f32], eps: f32) {
    let d = w.len();
    for h in x.chunks_mut(d) {
        let ms = h.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for (v, g) in h.iter_mut().zip(w) { *v *= r * g; }
    }
}

impl LlamaModel {
    /// Bytes of weights this model (or stage) holds.
    pub fn weight_bytes(&self) -> usize {
        self.embed_tokens.bytes() + self.norm.len() * 4 + self.lm_head.bytes()
            + self.q35.as_ref().map_or(0, |q| q.layers.iter().map(|l| l.bytes()).sum::<usize>())
            + self.layers.iter().map(|l| l.q_proj.bytes() + l.k_proj.bytes() + l.v_proj.bytes()
                + l.o_proj.bytes() + l.gate_proj.bytes() + l.up_proj.bytes() + l.down_proj.bytes()).sum::<usize>()
    }
}

impl LlamaModel {
    /// Load a Llama model from a GGUF file.
    pub fn from_gguf(gguf: &GgufReader) -> Result<Self> {
        Self::from_gguf_range(gguf, 0, usize::MAX, true, true, false)
    }

    /// Number of transformer blocks in a GGUF, without loading anything.
    /// Trunk blocks only: `block_count` also counts trailing NextN / MTP draft
    /// blocks (`nextn_predict_layers`, e.g. Qwen3.5/3.8's last block), which the
    /// forward does not run — a pipeline split that handed one to a worker gave
    /// it nothing to do.
    pub fn gguf_layer_count(gguf: &GgufReader) -> usize {
        let arch = gguf.architecture();
        let n = gguf.get_usize(&format!("{arch}.block_count"))
            .or_else(|| gguf.get_usize(&format!("{arch}.n_layer")))
            .unwrap_or(32);
        n.saturating_sub(gguf.get_usize(&format!("{arch}.nextn_predict_layers")).unwrap_or(0))
    }

    /// Load only blocks `[lo, hi)` (clamped to the model), plus the token
    /// embedding when `with_embed` and the final norm + LM head when
    /// `with_head`. A distributed pipeline stage keeps just its own share of
    /// the weights in memory.
    /// `quant` keeps the projections in their GGUF block format (see `Mat`).
    pub fn from_gguf_range(gguf: &GgufReader, lo: usize, hi: usize,
                           with_embed: bool, with_head: bool, quant: bool) -> Result<Self> {
        let arch = gguf.architecture();
        // The CPU forward implements the plain decoder (RMSNorm, GQA attention
        // with RoPE, SwiGLU, optional QKV bias and per-head Q/K norm). Anything
        // else is refused here instead of producing wrong text.
        use crate::rope_type::RopeType;
        let rope = RopeType::for_arch(arch);
        let is_q35 = matches!(arch, "qwen35" | "qwen35moe");
        let supported = is_q35 || matches!(arch, "llama" | "mistral" | "qwen2" | "qwen3" | "smollm3" | "granite"
                                 | "internlm2" | "minicpm" | "seed_oss");
        if !supported || (!is_q35 && !matches!(rope, Some(RopeType::Norm) | Some(RopeType::Neox))) {
            return Err(infernix_core::InfernixError::ModelLoadError(format!(
                "the CPU forward does not implement the '{arch}' architecture yet \
                 (supported: llama, mistral, qwen2, qwen3 and similar dense decoders, \
                 qwen35 / qwen35moe)")));
        }
        let rope_adjacent = rope == Some(RopeType::Norm);
        let num_layers = gguf.get_usize(&format!("{arch}.block_count"))
            .or_else(|| gguf.get_usize(&format!("{arch}.n_layer")))
            .unwrap_or(32);
        let num_heads = gguf.get_usize(&format!("{arch}.attention.head_count"))
            .unwrap_or(32);
        let num_kv_heads = gguf.get_usize(&format!("{arch}.attention.head_count_kv"))
            .unwrap_or(num_heads);
        let hidden_size = gguf.get_usize(&format!("{arch}.embedding_length"))
            .unwrap_or(4096);
        let intermediate_size = gguf.get_usize(&format!("{arch}.feed_forward_length"))
            .unwrap_or(11008);
        let head_dim = gguf.get_usize(&format!("{arch}.attention.key_length")).unwrap_or(hidden_size / num_heads);
        let vocab_size = gguf.vocab_size();
        let context_length = gguf.context_length();
        let rms_norm_eps = gguf.metadata.get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rscale = crate::rope_scaling::RopeScaling::from_gguf(gguf);
        if rscale.active() && lo == 0 { eprintln!("[rope] scaling: {}", rscale.describe()); }
        let rope_theta = rscale.base(gguf.metadata.get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.as_f32())
            .unwrap_or(10000.0));

        tracing::info!(
            "Loading Llama: {num_layers} layers, {num_heads} heads, {num_kv_heads} KV heads, \
             {hidden_size} hidden, {intermediate_size} intermediate, {vocab_size} vocab"
        );

        let embed_name = [format!("{arch}.token_embd.weight"), "token_embd.weight".to_string()]
            .into_iter().find(|n| gguf.tensor_exists(n)).unwrap_or_else(|| "token_embd.weight".into());
        let load_embed = || load_table(gguf, &embed_name, quant);
        // Load embedding — try with arch prefix first, then without
        let embed_tokens = if with_embed { load_embed()? } else { Mat::F32(Vec::new()) };

        // Load final norm
        let norm = if with_head {
            gguf.load_tensor_f32(&format!("{arch}.output_norm.weight"))
                .or_else(|_| gguf.load_tensor_f32("output_norm.weight"))?
        } else { Vec::new() };

        // Load lm_head (may be tied to embedding)
        let lm_head = if !with_head { Mat::F32(Vec::new()) } else {
            let head_name = [format!("{arch}.output.weight"), "output.weight".to_string()]
                .into_iter().find(|n| gguf.tensor_exists(n));
            match head_name {
                Some(n) => load_mat(gguf, &n, quant)?,
                // Tied head: reuse the table when a fast kernel takes its
                // format, else load it as a matrix (Q8_0 for Q5_0, Q4_0...).
                None if with_embed && matches!(embed_tokens, Mat::Q8 { .. } | Mat::B32 { .. }
                    | Mat::Q { fmt: CpuQuantFormat::Q4K | CpuQuantFormat::Q6K, .. }) => embed_tokens.clone(),
                None => load_mat(gguf, &embed_name, quant)?,
            }
        };

        // Detect prefix: some models use "arch.blk.N." others use just "blk.N."
        let test_name = format!("{arch}.blk.0.attn_q.weight");
        let use_arch_prefix = gguf.tensor_exists(&test_name);
        let layer_prefix = if use_arch_prefix {
            format!("{arch}.blk")
        } else {
            "blk".to_string()
        };

        tracing::info!("Tensor prefix: {}", if use_arch_prefix { arch } else { "none" });

        // Load layers
        // MTP / NextN blocks sit after the trunk and are not part of it.
        let num_layers = num_layers.saturating_sub(gguf.get_usize(&format!("{arch}.nextn_predict_layers")).unwrap_or(0));
        let (lo, hi) = (lo.min(num_layers), hi.min(num_layers));
        let q35 = if is_q35 { Some(q35::Q35::load(gguf, lo, hi, quant)?) } else { None };
        let mut layers = Vec::with_capacity(hi.saturating_sub(lo));
        for i in (lo..hi).filter(|_| !is_q35) {
            let prefix = format!("{layer_prefix}.{i}");

            let q_proj = load_mat(gguf, &format!("{prefix}.attn_q.weight"), quant)?;
            let k_proj = load_mat(gguf, &format!("{prefix}.attn_k.weight"), quant)?;
            let v_proj = load_mat(gguf, &format!("{prefix}.attn_v.weight"), quant)?;
            let o_proj = load_mat(gguf, &format!("{prefix}.attn_output.weight"), quant)?;
            let attn_norm = gguf.load_tensor_f32(&format!("{prefix}.attn_norm.weight"))?;

            let gate_proj = load_mat(gguf, &format!("{prefix}.ffn_gate.weight"), quant)?;
            let up_proj = load_mat(gguf, &format!("{prefix}.ffn_up.weight"), quant)?;
            let down_proj = load_mat(gguf, &format!("{prefix}.ffn_down.weight"), quant)?;
            let ffn_norm = gguf.load_tensor_f32(&format!("{prefix}.ffn_norm.weight"))?;

            let q_norm = gguf.load_tensor_f32(&format!("{prefix}.attn_q_norm.weight")).ok();
            let k_norm = gguf.load_tensor_f32(&format!("{prefix}.attn_k_norm.weight")).ok();
            // --no-bias: drop the QKV biases (debug A/B).
            let no_bias = infernix_core::env_on("INFERNIX_NO_BIAS");
            let bias = |n: &str| if no_bias { None } else { gguf.load_tensor_f32(&format!("{prefix}.{n}")).ok() };
            let (q_bias, k_bias, v_bias) = (bias("attn_q.bias"), bias("attn_k.bias"), bias("attn_v.bias"));

            layers.push(LayerWeights {
                q_proj, k_proj, v_proj, o_proj, attn_norm,
                q_norm, k_norm, q_bias, k_bias, v_bias,
                gate_proj, up_proj, down_proj, ffn_norm,
            });
        }

        let spec = ModelSpec {
            model_id: arch.to_string(),
            architecture: arch.to_string(),
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            intermediate_size,
            vocab_size,
            context_length,
            rms_norm_eps,
            rope_theta,
            eos_token_id: gguf.eos_token_id(),
            ..Default::default()
        };

        // Initialize empty KV cache for each layer
        let kv_cache: Vec<KvLayerCache> = if is_q35 { Vec::new() } else {
            (0..layers.len()).map(|_| KvLayerCache::new(num_kv_heads, head_dim))
                .collect::<Result<Vec<_>>>()?
        };

        let mut rope_freqs = gguf.load_tensor_f32("rope_freqs.weight").ok();
        // YaRN / linear: per-pair multipliers m_i fold into the divisors.
        if rscale.freq_scale != 1.0 && !is_q35 {
            let m = rscale.pair_multipliers(head_dim, rope_theta);
            let ff = rope_freqs.get_or_insert_with(|| vec![1.0; head_dim / 2]);
            for (x, mi) in ff.iter_mut().zip(&m) { *x /= *mi; }
        }
        let rope_q_scale = rscale.logit_scale();
        let kv_cache: Vec<KvLayerCache> = match q35.as_ref() {
            Some(q) => {
                let (nkv, hd) = q.kv_shape();
                (lo..hi).map(|_| KvLayerCache::new(nkv, hd)).collect::<Result<Vec<_>>>()?
            }
            None => kv_cache,
        };
        let ctx = std::env::var("INFERNIX_CTX_SIZE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8192);
        let oe = crate::cpu_oe::CpuOe::from_env(kv_cache.len(), ctx);
        Ok(Self { embed_tokens, lm_head, norm, layers, spec, kv_cache, kv_seq_len: 0, layer_lo: lo,
                  rope_adjacent, rope_freqs, rope_q_scale, q35, oe })
    }

    /// Forward pass: given token IDs, return logits for the last position.
    /// This is the full autoregressive prefill + decode in one call.
    /// Uses checked arithmetic to prevent capacity overflow on large models.
    pub fn forward(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
        let seq_len = token_ids.len();

        // Check for overflow before allocation
        let _hidden_size = seq_len.checked_mul(hidden)
            .expect("Forward pass overflow: seq_len * hidden_size exceeds usize::MAX");
        let _vocab_size = seq_len.checked_mul(self.spec.vocab_size)
            .expect("Forward pass overflow: seq_len * vocab_size exceeds usize::MAX");
        let num_kv_heads = self.spec.num_kv_heads;
        let head_dim = self.spec.head_dim;
        let seq_len = token_ids.len();
        let _head_ratio = num_heads / num_kv_heads;

        // Embedding lookup
        let mut h = self.embed(token_ids);

        // MITM correctness capture: store each op's LAST-position slice under a
        // label matching the GPU `mitm_check!` labels. The GPU path then compares
        // its buffers against these refs to localize the first divergent kernel.
        let kv_dim = num_kv_heads * head_dim;
        let inter = self.spec.intermediate_size;
        let cap = |label: &str, buf: &[f32], width: usize| {
            if crate::mitm::enabled() {
                crate::mitm::capture(label, &buf[(seq_len - 1) * width..seq_len * width]);
            }
        };

        // Process through transformer layers
        for (_li, layer) in self.layers.iter().enumerate() {
            // RMSNorm before attention
            let normed = ops::rms_norm(&h, &layer.attn_norm, self.spec.rms_norm_eps);
            let normed = normed.as_slice();
            cap(&format!("layer{}.attn_norm", _li), normed, hidden);

            let trace_on = infernix_core::env_on("INFERNIX_CPU_TRACE");
            if trace_on {
                // Look only at the LAST position's hidden vector.
                let last = &h[(seq_len-1)*hidden..seq_len*hidden];
                eprintln!("  [CPU-TRACE] layer{} in  d62={:.3} d490={:.3}", _li, last[62], last[490]);
            }
            let dbg = trace_on && _li == 2;
            macro_rules! stat { ($lbl:expr, $s:expr) => { if dbg {
                let mn = $s.iter().cloned().fold(f32::INFINITY, f32::min);
                let mx = $s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                eprintln!("  [CPU-TRACE] L0 {} min={:.4} max={:.4} n={}", $lbl, mn, mx, $s.len());
            }}; }
            stat!("embed_in", (&h as &[f32]));
            stat!("attn_norm", normed);

            // Q, K, V projections
            // GGUF weights are stored as [out_features, in_features], need transposed matmul
            // C = A @ B^T where B is [out, in], so we do matmul_transb
            let q = layer.q_proj.mm(normed, seq_len, hidden, hidden);
            let k = layer.k_proj.mm(normed, seq_len, hidden, num_kv_heads * head_dim);
            let v = layer.v_proj.mm(normed, seq_len, hidden, num_kv_heads * head_dim);

            let mut q_data = q.as_slice().to_vec();
            let mut k_data = k.as_slice().to_vec();
            let mut v_data = v.as_slice().to_vec();
            cap(&format!("layer{}.q_proj", _li), &q_data, hidden);
            cap(&format!("layer{}.k_proj", _li), &k_data, kv_dim);
            cap(&format!("layer{}.v_proj", _li), &v_data, kv_dim);

            // Apply Qwen2-style QKV bias (broadcast over sequence positions).
            let no_bias = infernix_core::env_on("INFERNIX_NO_BIAS");
            if dbg { if let Some(qb) = &layer.q_bias {
                let mx = qb.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mn = qb.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!("  [CPU-TRACE] q_bias min={:.4} max={:.4} first={:?}", mn, mx, &qb[..4]);
            }}
            let add_bias = |buf: &mut [f32], bias: &Option<Vec<f32>>, width: usize| {
                if no_bias { return; }
                if let Some(bv) = bias {
                    for row in buf.chunks_mut(width) {
                        for (x, b) in row.iter_mut().zip(bv.iter()) { *x += *b; }
                    }
                }
            };
            stat!("q_proj_prebias", q.as_slice());
            stat!("k_proj_prebias", k.as_slice());
            stat!("v_proj_prebias", v.as_slice());
            add_bias(&mut q_data, &layer.q_bias, hidden);
            add_bias(&mut k_data, &layer.k_bias, num_kv_heads * head_dim);
            add_bias(&mut v_data, &layer.v_bias, num_kv_heads * head_dim);
            stat!("q_postbias", (&q_data as &[f32]));
            stat!("v_postbias", (&v_data as &[f32]));
            cap(&format!("layer{}.q_bias_added", _li), &q_data, hidden);
            // Post-bias K/V refs. The GPU fused-QKV kernel folds the bias into
            // its lane-0 store, so on fused layers its k/v buffers are already
            // post-bias and have no matching pre-bias ref. Without these two
            // captures a wrong k or v lane in that hand-written kernel stays
            // invisible until it shows up mixed into `attn_out`, which is too
            // late to localize.
            cap(&format!("layer{}.k_bias_added", _li), &k_data, num_kv_heads * head_dim);
            cap(&format!("layer{}.v_bias_added", _li), &v_data, num_kv_heads * head_dim);

            // Apply RoPE to each position
            for pos in 0..seq_len {
                let q_start = pos * hidden;
                let k_start = pos * num_kv_heads * head_dim;
                ops::rope_inplace(&mut q_data[q_start..q_start + hidden], head_dim, pos, self.spec.rope_theta);
                ops::rope_inplace(&mut k_data[k_start..k_start + num_kv_heads * head_dim], head_dim, pos, self.spec.rope_theta);
            }
            cap(&format!("layer{}.rope_q", _li), &q_data, hidden);

            // Scaled dot-product attention
            let attn_out = ops::scaled_dot_product_attention(
                &q_data, &k_data, &v_data,
                1, num_heads, num_kv_heads, seq_len, seq_len, head_dim,
            );

            stat!("attn_out", attn_out.as_slice());
            cap(&format!("layer{}.attn_out", _li), attn_out.as_slice(), hidden);

            // Output projection (GGUF weights are [out, in])
            let attn_proj = layer.o_proj.mm(attn_out.as_slice(), seq_len, hidden, hidden);
            stat!("o_proj", attn_proj.as_slice());
            cap(&format!("layer{}.o_proj", _li), attn_proj.as_slice(), hidden);

            // Residual connection
            let h_attn = ops::add(&h, attn_proj.as_slice());
            let h_attn_vec = h_attn.as_slice().to_vec();
            cap(&format!("layer{}.ffn_residual", _li), &h_attn_vec, hidden);

            // RMSNorm before FFN
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, self.spec.rms_norm_eps);
            let normed2 = normed2.as_slice();
            cap(&format!("layer{}.ffn_norm", _li), normed2, hidden);

            // FFN: SiLU gated (GGUF weights are [out, in])
            let gate = layer.gate_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let up = layer.up_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            stat!("gate", gate.as_slice());
            stat!("gated(silu*up)", gated.as_slice());
            cap(&format!("layer{}.gate_proj", _li), gate.as_slice(), inter);
            cap(&format!("layer{}.up_proj", _li), up.as_slice(), inter);
            // GPU writes silu(gate)*up into one buffer; match both possible labels.
            cap(&format!("layer{}.fused_gate_up", _li), gated.as_slice(), inter);
            cap(&format!("layer{}.silu_mul", _li), gated.as_slice(), inter);
            if dbg {
                let g = gated.as_slice();
                let (mi, mv) = g.iter().enumerate().max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap()).map(|(i, v)| (i, *v)).unwrap_or((0, 0.0));
                eprintln!("  [CPU-TRACE] down_in argmax_col={} val={:.2}", mi, mv);
            }
            let ffn_out = layer.down_proj.mm(gated.as_slice(), seq_len, self.spec.intermediate_size, hidden);
            stat!("ffn_norm", normed2);
            stat!("ffn_out", ffn_out.as_slice());
            cap(&format!("layer{}.down_proj", _li), ffn_out.as_slice(), hidden);

            // Residual
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
            stat!("layer_out", (&h as &[f32]));
            cap(&format!("layer{}.ffn_out", _li), &h, hidden);
        }

        // Final RMSNorm
        let h_normed = ops::rms_norm(&h, &self.norm, self.spec.rms_norm_eps);
        cap("final_norm", h_normed.as_slice(), hidden);
        if infernix_core::env_on("INFERNIX_CPU_TRACE") {
            let hn = h_normed.as_slice();
            let last = &hn[(seq_len-1)*hidden..seq_len*hidden];
            let mx = last.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mn = last.iter().cloned().fold(f32::INFINITY, f32::min);
            eprintln!("  [CPU-TRACE] final_norm(last) min={:.3} max={:.3}", mn, mx);
        }

        // Get logits for the last token only (GGUF lm_head is [vocab, hidden])
        let last_hidden = &h_normed.as_slice()[(seq_len - 1) * hidden..seq_len * hidden];
        let logits = self.lm_head.mm(last_hidden, 1, hidden, self.spec.vocab_size);

        if crate::mitm::enabled() { crate::mitm::capture("logits", logits.as_slice()); }
        logits.as_slice().to_vec()
    }

    /// Incremental forward pass with KV cache.
    /// During prefill: processes all tokens, stores K/V in cache.
    /// During decode: processes only the new token, appends K/V to cache.
    /// Returns logits for the last token only.
    pub fn forward_incremental(&mut self, token_ids: &[u32], is_prefill: bool) -> Vec<f32> {
        let start_pos = if is_prefill { 0 } else { self.kv_seq_len };
        let h = self.embed(token_ids);
        let h = self.run_layers(h, start_pos, token_ids.len());
        self.head_logits(&h, token_ids.len())
    }

    /// Token embedding rows for `token_ids`, `[n x hidden]`.
    pub fn embed(&self, token_ids: &[u32]) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let mut h = vec![0.0f32; token_ids.len() * hidden];
        for (i, &tok) in token_ids.iter().enumerate() {
            // Image placeholder ids (above the vocabulary) stay zero; the
            // caller writes the image embeddings there.
            if tok as usize >= self.spec.vocab_size { continue; }
            if let Some(r) = self.embed_tokens.row(tok as usize, hidden) {
                h[i * hidden..(i + 1) * hidden].copy_from_slice(&r);
            }
        }
        h
    }

    /// Run this model's layers (all of them, or a distributed stage's range)
    /// over `seq_len` hidden rows that occupy positions `start_pos..`. The KV
    /// cache is first cut back to `start_pos`, so a caller can re-run from any
    /// earlier position (a new prompt, a prefix reuse, a rejected draft).
    /// Recurrent layers (Qwen3.5 / 3.8 DeltaNet): the state cannot rewind,
    /// so a cached prefix is only reusable when the next prompt extends it.
    pub fn is_recurrent(&self) -> bool { self.q35.is_some() }

    /// Recurrent state snapshot (empty for attention-only models: their KV
    /// cache is cut back by position instead).
    pub fn state_snapshot(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
        self.q35.as_ref().map(|q| q.snapshot()).unwrap_or_default()
    }

    pub fn state_restore(&mut self, snap: &[(Vec<f32>, Vec<f32>)]) {
        if let Some(q) = self.q35.as_mut() { q.restore(snap); }
    }

    /// Mark the next `run_layers` as a speculative verify batch (recurrent
    /// archs keep their pre-batch state; others need nothing).
    pub fn begin_verify(&mut self) {
        if let Some(q) = self.q35.as_mut() { q.begin_verify(); }
    }

    /// Settle to the first `keep` columns of the last verify batch.
    pub fn commit_verify(&mut self, keep: usize, start_pos: usize) {
        if let Some(q) = self.q35.as_mut() { q.commit_verify(keep); }
        self.kv_seq_len = self.kv_seq_len.min(start_pos + keep);
    }

    pub fn run_layers(&mut self, mut h: Vec<f32>, start_pos: usize, seq_len: usize) -> Vec<f32> {
        if let Some(q) = self.q35.as_mut() {
            let out = q.run(h, start_pos, seq_len, &mut self.kv_cache, self.oe.as_mut(), self.spec.rms_norm_eps);
            self.kv_seq_len = start_pos + seq_len;
            return out;
        }
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let head_dim = self.spec.head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_dim = num_heads * head_dim;
        let add_bias = |buf: &mut [f32], bias: &Option<Vec<f32>>, width: usize| {
            if let Some(bv) = bias {
                for row in buf.chunks_mut(width) {
                    for (x, b) in row.iter_mut().zip(bv.iter()) { *x += *b; }
                }
            }
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // RMSNorm before attention
            let normed = ops::rms_norm(&h, &layer.attn_norm, self.spec.rms_norm_eps);
            let normed = normed.as_slice();

            // Q, K, V projections (only for new tokens)
            let q = layer.q_proj.mm(normed, seq_len, hidden, q_dim);
            let k = layer.k_proj.mm(normed, seq_len, hidden, kv_dim);
            let v = layer.v_proj.mm(normed, seq_len, hidden, kv_dim);

            let mut q_data = q.as_slice().to_vec();
            let mut k_data = k.as_slice().to_vec();
            let mut v_data = v.as_slice().to_vec();
            add_bias(&mut q_data, &layer.q_bias, q_dim);
            add_bias(&mut k_data, &layer.k_bias, kv_dim);
            add_bias(&mut v_data, &layer.v_bias, kv_dim);

            if let Some(w) = &layer.q_norm { rms_heads(&mut q_data, w, self.spec.rms_norm_eps); }
            if let Some(w) = &layer.k_norm { rms_heads(&mut k_data, w, self.spec.rms_norm_eps); }
            // Apply RoPE to each position
            let ff = self.rope_freqs.as_deref();
            for i in 0..seq_len {
                let pos = start_pos + i;
                rope_row(&mut q_data[i * q_dim..(i + 1) * q_dim], head_dim, pos, self.spec.rope_theta, self.rope_adjacent, ff);
                rope_row(&mut k_data[i * kv_dim..(i + 1) * kv_dim], head_dim, pos, self.spec.rope_theta, self.rope_adjacent, ff);
            }
            // YaRN magnitude: mscale on both Q and K = mscale^2 on the logits.
            if self.rope_q_scale != 1.0 { for x in q_data.iter_mut() { *x *= self.rope_q_scale; } }

            // Store K/V in cache (cut back to start_pos first)
            let cache = &mut self.kv_cache[layer_idx];
            // OpusEdge: rows are the retained history, not positions 0..start_pos.
            let r0 = match self.oe.as_mut() { Some(o) => o.begin(layer_idx, start_pos), None => start_pos };
            cache.k.truncate(r0);
            cache.v.truncate(r0);
            cache.k.push(&k_data);
            cache.v.push(&v_data);
            if let Some(o) = self.oe.as_mut() { o.appended(layer_idx, start_pos, seq_len); }

            // Attention: Q attends to all cached K/V
            let total_len = start_pos + seq_len;
            // (batch 1, seq_q = the new rows, seq_k = cached + new; the causal
            // mask offsets by seq_k - seq_q). The old incremental forward passed
            // these as (batch = seq_len, seq_q = total, seq_k = seq_len), which
            // indexed past Q for any prompt longer than one token.
            let _ = total_len;
            let ghost = self.oe.as_ref().is_some_and(|o| o.has_ghost(layer_idx));
            let mut lse = if ghost { vec![0f32; seq_len * num_heads] } else { Vec::new() };
            let mut attn_out = attend_lse(&q_data, &cache.k, &cache.v, seq_len, num_heads, num_kv_heads, head_dim, r0,
                                          ghost.then_some(lse.as_mut_slice()));
            if ghost {
                self.oe.as_ref().unwrap().ghost_attend(layer_idx, &q_data, &mut attn_out, &lse, seq_len, num_heads, num_kv_heads, head_dim);
            }
            if let Some(o) = self.oe.as_mut() {
                if o.wants_mass(layer_idx) {
                    let sc = 1.0 / (head_dim as f32).sqrt();
                    let m = if seq_len == 1 {
                        crate::cpu_oe::decode_mass(&q_data, &cache.k, cache.k.rows(), num_heads, num_kv_heads, head_dim, sc)
                    } else {
                        crate::cpu_oe::chunk_mass(&q_data, &cache.k, r0, seq_len, num_heads, num_kv_heads, head_dim, sc,
                                                  crate::cpu_oe::obs_window())
                    };
                    o.add_mass(layer_idx, &m);
                }
                if let Some(keep) = o.evict(layer_idx) {
                    o.demote(layer_idx, &cache.k, &cache.v, &keep, head_dim);
                    crate::cpu_oe::retain(&mut cache.k, &mut cache.v, &keep);
                }
            }

            // Output projection
            let attn_proj = layer.o_proj.mm(&attn_out, seq_len, q_dim, hidden);

            // Residual connection
            let h_attn = ops::add(&h, attn_proj.as_slice());
            let h_attn_vec = h_attn.as_slice().to_vec();

            // RMSNorm before FFN
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, self.spec.rms_norm_eps);
            let normed2 = normed2.as_slice();

            // FFN: SiLU gated
            let gate = layer.gate_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let up = layer.up_proj.mm(normed2, seq_len, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            let ffn_out = layer.down_proj.mm(gated.as_slice(), seq_len, self.spec.intermediate_size, hidden);

            // Residual
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
        }

        // Update sequence length
        self.kv_seq_len = start_pos + seq_len;
        h
    }

    /// An empty per-sequence KV cache shaped like this model's.
    pub fn new_seq_kv(&self) -> Result<SeqKv> {
        let (nkv, hd) = match self.q35.as_ref() {
            Some(q) => q.kv_shape(),
            None => (self.spec.num_kv_heads, self.spec.head_dim),
        };
        let kv = (0..self.kv_cache.len()).map(|_| KvLayerCache::new(nkv, hd))
            .collect::<Result<Vec<_>>>()?;
        let rec = self.q35.as_ref().map(|q| q.snapshot().into_iter()
            .map(|(c, s)| (vec![0.0; c.len()], vec![0.0; s.len()])).collect()).unwrap_or_default();
        Ok(SeqKv { kv, len: 0, rec })
    }

    /// Exchange the model's KV cache with `s` (the model then forwards that
    /// sequence; swap again to put it back).
    #[cfg(test)]
    pub(crate) fn debug_kv_row(&self, layer: usize, j: usize, v: bool) -> Vec<f32> {
        let st = if v { &self.kv_cache[layer].v } else { &self.kv_cache[layer].k };
        let mut r = vec![0f32; st.row_len()];
        st.read(j, 0, &mut r);
        r
    }

    /// Tokens the model's KV holds.
    pub fn seq_len(&self) -> usize { self.kv_seq_len }

    /// The context length the model was trained for.
    pub fn context_length(&self) -> usize { self.spec.context_length }

    /// Context shift (llama.cpp --context-shift): drop KV positions
    /// `keep .. keep + discard` and move the later ones down, re-rotating
    /// their keys by `-discard` positions. Not possible for recurrent state
    /// or an OpusEdge cache; false then.
    pub fn context_shift(&mut self, keep: usize, discard: usize) -> bool {
        if self.q35.is_some() || self.oe.is_some() || discard == 0 || keep + discard > self.kv_seq_len {
            return false;
        }
        let n = self.kv_seq_len;
        let mask: Vec<bool> = (0..n).map(|i| i < keep || i >= keep + discard).collect();
        let hd = self.spec.head_dim;
        let (theta, adj) = (self.spec.rope_theta, self.rope_adjacent);
        let ff = self.rope_freqs.clone();
        for l in &mut self.kv_cache {
            l.k.retain(&mask);
            l.v.retain(&mask);
            let mut row = vec![0f32; l.k.row_len()];
            for j in keep..n - discard {
                l.k.read(j, 0, &mut row);
                rope_row_at(&mut row, hd, -(discard as f32), theta, adj, ff.as_deref());
                l.k.write(j, &row);
            }
        }
        self.kv_seq_len = n - discard;
        true
    }

    /// A copy of the sequence the model holds (KV and recurrent state).
    pub fn export_seq_kv(&self) -> SeqKv {
        SeqKv { kv: self.kv_cache.clone(), len: self.kv_seq_len, rec: self.state_snapshot() }
    }

    pub fn swap_seq_kv(&mut self, s: &mut SeqKv) {
        std::mem::swap(&mut self.kv_cache, &mut s.kv);
        std::mem::swap(&mut self.kv_seq_len, &mut s.len);
        if let Some(q) = self.q35.as_mut() { q.swap_state(&mut s.rec); }
    }

    /// Whether `run_layers_multi` serves this model (any stack without KV
    /// eviction: OpusEdge keeps one retained-row map per model).
    pub fn supports_multi(&self) -> bool { self.oe.is_none() }

    /// Whether this model takes image embeddings (`--mmproj`): the Qwen3.5
    /// stack with interleaved M-RoPE.
    pub fn supports_images(&self) -> bool { self.q35.is_some() }

    /// M-RoPE positions for image rows of the next `run_layers` call (row
    /// index within that call, [t, h, w]), and the shift text positions take
    /// after the image.
    pub fn set_image_positions(&mut self, rows: Vec<(usize, [i64; 3])>, text_shift: i64) {
        if let Some(q) = self.q35.as_mut() { q.mrope = rows; q.rope_off += text_shift; }
    }

    /// Set the accumulated image shift of text positions outright (a cached
    /// prefix was kept or cut).
    pub fn set_rope_off(&mut self, off: i64) {
        if let Some(q) = self.q35.as_mut() { q.rope_off = off; }
    }

    /// Text RoPE position of KV index `i` (KV index + the image shifts so far).
    pub fn rope_pos(&self, i: usize) -> i64 { i as i64 + self.q35.as_ref().map_or(0, |q| q.rope_off) }

    /// OpusEdge CAL: classify the request text into an integrity tier.
    pub fn oe_set_prompt(&mut self, prompt: &str) {
        if let Some(o) = self.oe.as_mut() { o.set_prompt(prompt); }
    }

    /// OpusEdge EB-AR: the step that drew `id` from `logits`.
    pub fn oe_after_pick(&mut self, logits: &[f32], id: u32) {
        if let Some(o) = self.oe.as_mut() {
            if o.oe.wants_entropy() {
                o.oe.observe_entropy(crate::opusedge::OpusEdge::token_entropy_term(logits, id as usize));
            }
        }
    }

    /// OpusEdge eviction summary, when the cache is on.
    pub fn oe_report(&self) -> Option<String> { self.oe.as_ref().map(|o| o.report()) }

    /// One decode step for several sequences: row `i` of `h` is sequence i's
    /// next token at position `pos[i]`, attending over `seqs[i]`. Every
    /// projection runs over all rows at once (one read of the weights for the
    /// whole batch, which is what a memory-bound CPU decode is limited by);
    /// RoPE, the KV append and attention are per row.
    pub fn run_layers_multi(&mut self, mut h: Vec<f32>, pos: &[usize], seqs: &mut [&mut SeqKv]) -> Vec<f32> {
        debug_assert!(self.supports_multi() && pos.len() == seqs.len());
        if let Some(q) = self.q35.as_mut() {
            let out = q.run_multi(h, pos, seqs, self.spec.rms_norm_eps);
            for (s, &p) in seqs.iter_mut().zip(pos) { s.len = p + 1; }
            return out;
        }
        let n = pos.len();
        let hidden = self.spec.hidden_size;
        let num_heads = self.spec.num_heads;
        let num_kv_heads = self.spec.num_kv_heads;
        let head_dim = self.spec.head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let q_dim = num_heads * head_dim;
        let eps = self.spec.rms_norm_eps;
        let add_bias = |buf: &mut [f32], bias: &Option<Vec<f32>>, width: usize| {
            if let Some(bv) = bias {
                for row in buf.chunks_mut(width) {
                    for (x, b) in row.iter_mut().zip(bv.iter()) { *x += *b; }
                }
            }
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = ops::rms_norm(&h, &layer.attn_norm, eps);
            let normed = normed.as_slice();
            let mut q_data = layer.q_proj.mm(normed, n, hidden, q_dim).as_slice().to_vec();
            let mut k_data = layer.k_proj.mm(normed, n, hidden, kv_dim).as_slice().to_vec();
            let mut v_data = layer.v_proj.mm(normed, n, hidden, kv_dim).as_slice().to_vec();
            add_bias(&mut q_data, &layer.q_bias, q_dim);
            add_bias(&mut k_data, &layer.k_bias, kv_dim);
            add_bias(&mut v_data, &layer.v_bias, kv_dim);
            if let Some(w) = &layer.q_norm { rms_heads(&mut q_data, w, eps); }
            if let Some(w) = &layer.k_norm { rms_heads(&mut k_data, w, eps); }
            let ff = self.rope_freqs.as_deref();
            for i in 0..n {
                rope_row(&mut q_data[i * q_dim..(i + 1) * q_dim], head_dim, pos[i], self.spec.rope_theta, self.rope_adjacent, ff);
                rope_row(&mut k_data[i * kv_dim..(i + 1) * kv_dim], head_dim, pos[i], self.spec.rope_theta, self.rope_adjacent, ff);
            }
            if self.rope_q_scale != 1.0 { for x in q_data.iter_mut() { *x *= self.rope_q_scale; } }
            // Each sequence: append its K/V row, attend over its own cache.
            // One sequence at a time: `attend` parallelizes inside on the shared
            // pool (a Rayon loop here competed with the spin pool for cores).
            let mut attn_out = vec![0f32; n * q_dim];
            for (i, (o, s)) in attn_out.chunks_mut(q_dim).zip(seqs.iter_mut()).enumerate() {
                let c = &mut s.kv[layer_idx];
                c.k.truncate(pos[i]);
                c.v.truncate(pos[i]);
                c.k.push(&k_data[i * kv_dim..(i + 1) * kv_dim]);
                c.v.push(&v_data[i * kv_dim..(i + 1) * kv_dim]);
                let a = attend(&q_data[i * q_dim..(i + 1) * q_dim], &c.k, &c.v, 1,
                               num_heads, num_kv_heads, head_dim, pos[i]);
                o.copy_from_slice(&a[..q_dim]);
            }
            let attn_proj = layer.o_proj.mm(&attn_out, n, q_dim, hidden);
            let h_attn_vec = ops::add(&h, attn_proj.as_slice()).as_slice().to_vec();
            let normed2 = ops::rms_norm(&h_attn_vec, &layer.ffn_norm, eps);
            let normed2 = normed2.as_slice();
            let gate = layer.gate_proj.mm(normed2, n, hidden, self.spec.intermediate_size);
            let up = layer.up_proj.mm(normed2, n, hidden, self.spec.intermediate_size);
            let silu_gate = ops::silu(gate.as_slice());
            let gated = ops::mul(silu_gate.as_slice(), up.as_slice());
            let ffn_out = layer.down_proj.mm(gated.as_slice(), n, self.spec.intermediate_size, hidden);
            h = ops::add(&h_attn_vec, ffn_out.as_slice()).as_slice().to_vec();
        }
        for (s, &p) in seqs.iter_mut().zip(pos) { s.len = p + 1; }
        h
    }

    /// Final RMSNorm + LM head on the last of `seq_len` hidden rows.
    /// Logits of rows `r0..r1` of `h` (`[rows, vocab]`), for scoring every
    /// position of a prefill (perplexity) without one huge vocab buffer.
    pub fn head_logits_rows(&self, h: &[f32], r0: usize, r1: usize) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let rows = &h[r0 * hidden..r1 * hidden];
        let normed = ops::rms_norm(rows, &self.norm, self.spec.rms_norm_eps);
        self.lm_head.mm(normed.as_slice(), r1 - r0, hidden, self.spec.vocab_size).as_slice().to_vec()
    }

    /// Final RMSNorm of `h` rows (what the LM head and an MTP drafter read).
    pub fn norm_rows(&self, h: &[f32]) -> Vec<f32> {
        ops::rms_norm(h, &self.norm, self.spec.rms_norm_eps).as_slice().to_vec()
    }

    /// LM head over `rows` already-normed rows: `[rows, vocab]` logits.
    pub fn lm_head_rows(&self, x: &[f32], rows: usize) -> Vec<f32> {
        self.lm_head.mm(x, rows, self.spec.hidden_size, self.spec.vocab_size).as_slice().to_vec()
    }

    /// Argmax of the LM head over one normed row, restricted to the first `n`
    /// vocabulary rows when the head is block-quantized (rows are contiguous,
    /// so the GEMV simply stops early); other layouts score the full head.
    /// A drafter's guess, verified against the full head, so a shortlist
    /// miss costs acceptance, never correctness.
    pub fn head_argmax_prefix(&self, x: &[f32], n: usize) -> u32 {
        let hidden = self.spec.hidden_size;
        let logits = match &self.lm_head {
            Mat::Q { fmt, rows, cols, data } if n < *rows && n > 0 => {
                let xrow = (cols / QK_K) * Q8_K_BYTES;
                let mut xq = vec![0u8; xrow];
                cpu_moe::quantize_row_q8_k(&x[..hidden], &mut xq);
                let mut out = vec![0f32; n];
                cpu_moe::cpu_gemv(*fmt, data, &xq, *cols, n, &mut out);
                out
            }
            _ => self.lm_head_rows(&x[..hidden], 1),
        };
        logits.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32).unwrap_or(0)
    }

    pub fn head_logits(&self, h: &[f32], seq_len: usize) -> Vec<f32> {
        let hidden = self.spec.hidden_size;
        let h_normed = ops::rms_norm(h, &self.norm, self.spec.rms_norm_eps);
        let last_hidden = &h_normed.as_slice()[(seq_len - 1) * hidden..seq_len * hidden];
        let logits = self.lm_head.mm(last_hidden, 1, hidden, self.spec.vocab_size);
        logits.as_slice().to_vec()
    }

    /// Generate tokens with KV cache — incremental forward pass.
    /// Processes prompt tokens first (prefill), then generates one token at a time
    /// using the cached K/V from previous tokens.
    pub fn generate(&mut self, prompt_ids: &[u32], max_new_tokens: usize) -> Vec<u32> {
        let vocab_size = self.spec.vocab_size;

        // Prefill: process all prompt tokens at once, populate KV cache
        let prefill_logits = self.forward_incremental(prompt_ids, true);

        // Initialize output with prompt IDs
        let mut all_ids = prompt_ids.to_vec();

        // Sample first token from prefill logits
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in prefill_logits.iter().take(vocab_size).enumerate() {
            if val > best_val {
                best_val = val;
                best_id = i as u32;
            }
        }
        all_ids.push(best_id);

        // Generate remaining tokens one at a time using incremental forward
        for _ in 1..max_new_tokens {
            // Decode: process only the new token
            let logits = self.forward_incremental(&[best_id], false);

            let mut best_id_new = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in logits.iter().take(vocab_size).enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id_new = i as u32;
                }
            }

            // Check for EOS token
            if best_id_new == self.spec.eos_token_id {
                break;
            }

            best_id = best_id_new;
            all_ids.push(best_id);
        }

        all_ids
    }
}

/// Qwen3.5 / 3.6 / 3.8 hybrid decoder on the CPU (GGUF arch `qwen35`): Gated
/// DeltaNet layers with one gated full-attention layer every
/// `full_attention_interval`, each followed by a SwiGLU FFN behind
/// `post_attention_norm`. Same math as the CUDA qwen35 path and llama.cpp's
/// `qwen35.cpp` / `delta-net-base.cpp` (algorithm only).
mod q35 {
    use super::{load_mat, load_mat_rows, Mat};
    use infernix_core::Result;
    use infernix_model::GgufReader;

    fn rms(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let d = w.len();
        for (row, o) in x.chunks(d).zip(out.chunks_mut(d)) {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let r = 1.0 / (ms + eps).sqrt();
            for ((v, g), y) in row.iter().zip(w).zip(o.iter_mut()) { *y = v * r * g; }
        }
    }
    fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
    fn silu(x: f32) -> f32 { x * sigmoid(x) }
    fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

    pub enum Mixer {
        Attn { wqg: Mat, wk: Mat, wv: Mat, wo: Mat, q_norm: Vec<f32>, k_norm: Vec<f32> },
        Gdn {
            wqkv: Mat, wz: Mat, wbeta: Mat, walpha: Mat, wout: Mat,
            conv_w: Vec<f32>, dt_bias: Vec<f32>, ssm_a: Vec<f32>, ssm_norm: Vec<f32>,
            /// Last `d_conv - 1` inputs per channel, oldest first.
            conv_state: Vec<f32>,
            /// `[h_v][s_k][s_v]` recurrent state.
            ssm_state: Vec<f32>,
            /// Verify mode: the state after the batch is built here while
            /// `ssm_state` keeps the state before it, so a rejected draft is
            /// undone by replaying only the accepted columns.
            scratch: Vec<f32>,
            conv0: Vec<f32>,
            /// Per verify column: raw conv input, normalized q|k|v, (beta, g).
            log_x: Vec<f32>, log_xc: Vec<f32>, log_bg: Vec<f32>,
        },
    }

    /// `f(a[i], b[i])` over two equal-length vectors, in parallel blocks when
    /// large (activations of a prefill chunk: ~1M SiLUs per layer).
    fn par_zip(a: &mut [f32], b: &[f32], f: impl Fn(&mut f32, f32) + Sync) {
        const B: usize = 16384;
        if a.len() <= B { for (x, y) in a.iter_mut().zip(b) { f(x, *y); } return; }
        let ap = a.as_mut_ptr() as usize;
        let n = a.len();
        crate::cpu_moe::par_for(n.div_ceil(B), |i| {
            let (lo, hi) = (i * B, ((i + 1) * B).min(n));
            // SAFETY: blocks are disjoint.
            let a = unsafe { std::slice::from_raw_parts_mut((ap as *mut f32).add(lo), hi - lo) };
            for (x, y) in a.iter_mut().zip(&b[lo..hi]) { f(x, *y); }
        });
    }

    /// One Gated DeltaNet head step on state `s` (`[s_k][s_v]`):
    /// S = g*S ; u = S^T k ; delta = b*(v - u) ; S += k delta^T ; o = S^T q*qs.
    /// `gdn_head` compiled for the widest vector unit this CPU has (the crate
    /// itself targets baseline x86-64, i.e. SSE2).
    #[allow(clippy::too_many_arguments)]
    fn gdn_head(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], b: f32, g: f32, qs: f32,
                o: Option<&mut [f32]>, sk: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use crate::cpu_moe::{cpu_isa, CpuIsa};
            match cpu_isa() {
                // SAFETY: the ISA tier was detected.
                CpuIsa::Avx512Vnni | CpuIsa::Avx512 => return unsafe { gdn_head_avx512(s, q, k, v, b, g, qs, o, sk) },
                CpuIsa::Avx2 => return unsafe { gdn_head_avx2(s, q, k, v, b, g, qs, o, sk) },
                _ => {}
            }
        }
        gdn_head_body(s, q, k, v, b, g, qs, o, sk)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gdn_head_avx512(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], b: f32, g: f32, qs: f32,
                              o: Option<&mut [f32]>, sk: usize) { gdn_head_body(s, q, k, v, b, g, qs, o, sk) }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gdn_head_avx2(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], b: f32, g: f32, qs: f32,
                            o: Option<&mut [f32]>, sk: usize) { gdn_head_body(s, q, k, v, b, g, qs, o, sk) }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn gdn_head_body(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], b: f32, g: f32, qs: f32,
                o: Option<&mut [f32]>, sk: usize) {
        let mut u = [0f32; 512];
        let u = &mut u[..sk];
        for i in 0..sk {
            let row = &mut s[i * sk..(i + 1) * sk];
            let ki = k[i];
            for (val, uj) in row.iter_mut().zip(u.iter_mut()) { *val *= g; *uj += *val * ki; }
        }
        for (uj, vj) in u.iter_mut().zip(v) { *uj = b * (vj - *uj); }
        match o {
            Some(o) => for i in 0..sk {
                let row = &mut s[i * sk..(i + 1) * sk];
                let (ki, qi) = (k[i], q[i] * qs);
                for ((r, d), oo) in row.iter_mut().zip(u.iter()).zip(o.iter_mut()) { *r += ki * d; *oo += *r * qi; }
            },
            None => for i in 0..sk {
                let row = &mut s[i * sk..(i + 1) * sk];
                let ki = k[i];
                for (r, d) in row.iter_mut().zip(u.iter()) { *r += ki * d; }
            },
        }
    }

    pub struct Layer {
        attn_norm: Vec<f32>,
        post_norm: Vec<f32>,
        ffn: Ffn,
        mixer: Mixer,
    }

    /// Feed-forward block: dense SwiGLU (qwen35) or routed experts plus a
    /// sigmoid-gated shared expert (qwen35moe, llama.cpp `build_layer_ffn`).
    pub enum Ffn {
        Dense { gate: Mat, up: Mat, down: Mat },
        Moe(Moe),
    }

    use crate::cpu_moe::{CpuQuantFormat, QK_K};

    /// One role (gate / up / down) of all routed experts: the 3-D GGUF tensor
    /// as stored (mapped, not copied); expert `e` at `e * stride`.
    pub struct Experts { fmt: CpuQuantFormat, data: super::WBytes, stride: usize, cols: usize, rows: usize }

    impl Experts {
        fn load(g: &GgufReader, name: &str) -> Result<Self> {
            let info = g.tensors.get(name).ok_or_else(|| infernix_core::InfernixError::ModelLoadError(
                format!("{name}: missing")))?;
            if info.shape.len() != 3 {
                return Err(infernix_core::InfernixError::ModelLoadError(format!("{name}: not a 3-D expert tensor")));
            }
            let (cols, rows, ne) = (info.shape[0], info.shape[1], info.shape[2]);
            let fmt = crate::dist::experts::cpu_fmt(info.dtype).filter(|_| cols % QK_K == 0)
                .ok_or_else(|| infernix_core::InfernixError::ModelLoadError(format!(
                    "{name}: {:?} with {cols} columns has no CPU expert kernel", info.dtype)))?;
            let data = super::WBytes::tensor(g, name)?;
            let stride = data.len() / ne.max(1);
            Ok(Experts { fmt, data, stride, cols, rows })
        }
        fn slab(&self, e: usize) -> &[u8] { &self.data[e * self.stride..(e + 1) * self.stride] }
    }

    pub struct Moe {
        /// Router [n_expert, d] in f32 (exact, as on the GPU path).
        router: Mat,
        gate: Experts, up: Experts, down: Experts,
        n_expert: usize, n_used: usize, w_scale: f32,
        /// Shared expert (gate, up, down, width) and its per-token gate [d].
        shexp: Option<(Mat, Mat, Mat, usize)>,
        shexp_gate: Option<Vec<f32>>,
    }

    impl Moe {
        fn load(g: &GgufReader, a: &str, p: &str, quant: bool) -> Result<Self> {
            let gate = Experts::load(g, &format!("{p}.ffn_gate_exps.weight"))?;
            let up = Experts::load(g, &format!("{p}.ffn_up_exps.weight"))?;
            let down = Experts::load(g, &format!("{p}.ffn_down_exps.weight"))?;
            let n_expert = g.get_usize(&format!("{a}.expert_count")).unwrap_or(gate.data.len() / gate.stride.max(1));
            let n_used = g.get_usize(&format!("{a}.expert_used_count")).unwrap_or(8).clamp(1, n_expert.max(1));
            let w_scale = g.get_f32(&format!("{a}.expert_weights_scale")).filter(|w| *w > 0.0).unwrap_or(1.0);
            let shexp = if g.tensors.contains_key(&format!("{p}.ffn_up_shexp.weight")) {
                let w = g.get_usize(&format!("{a}.expert_shared_feed_forward_length")).unwrap_or(up.rows);
                Some((load_mat(g, &format!("{p}.ffn_gate_shexp.weight"), quant)?,
                      load_mat(g, &format!("{p}.ffn_up_shexp.weight"), quant)?,
                      load_mat(g, &format!("{p}.ffn_down_shexp.weight"), quant)?, w))
            } else { None };
            let shexp_gate = g.load_tensor_f32(&format!("{p}.ffn_gate_inp_shexp.weight")).ok();
            Ok(Moe { router: load_mat(g, &format!("{p}.ffn_gate_inp.weight"), false)?,
                     gate, up, down, n_expert, n_used, w_scale, shexp, shexp_gate })
        }

        fn bytes(&self) -> usize {
            self.router.bytes() + self.gate.data.len() + self.up.data.len() + self.down.data.len()
                + self.shexp.as_ref().map_or(0, |(a, b, c, _)| a.bytes() + b.bytes() + c.bytes())
        }

        /// `x [n, d]` -> FFN output `[n, d]`. Routing as llama.cpp
        /// `build_moe_ffn(SILU, norm_w = true, w_scale, SOFTMAX)`: softmax over
        /// all experts, top-k, renormalized by the (clamped) top-k sum, times
        /// `expert_weights_scale`. Tokens are grouped per expert, so a prompt
        /// reads each selected expert once for all of its tokens.
        fn forward(&self, x: &[f32], n: usize, d: usize) -> Vec<f32> {
            let ne = self.n_expert;
            let logits = self.router.mm(x, n, d, ne);
            let logits = logits.as_slice();
            let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
            for t in 0..n {
                let l = &logits[t * ne..(t + 1) * ne];
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut p: Vec<f32> = l.iter().map(|v| (v - mx).exp()).collect();
                let s: f32 = p.iter().sum();
                for v in p.iter_mut() { *v /= s; }
                let mut idx: Vec<usize> = (0..ne).collect();
                idx.select_nth_unstable_by(self.n_used - 1, |&a, &b| p[b].total_cmp(&p[a]));
                let top = &idx[..self.n_used];
                let wsum = top.iter().map(|&e| p[e]).sum::<f32>().max(6.103515625e-5);
                for &e in top { by_expert[e].push((t, p[e] * self.w_scale / wsum)); }
            }
            // Q8_K rows of x, once.
            let xrow = (d / QK_K) * crate::cpu_moe::Q8_K_BYTES;
            let mut xq = vec![0u8; n * xrow];
            for t in 0..n { crate::cpu_moe::quantize_row_q8_k(&x[t * d..(t + 1) * d], &mut xq[t * xrow..(t + 1) * xrow]); }
            let active: Vec<usize> = (0..ne).filter(|&e| !by_expert[e].is_empty()).collect();
            use rayon::prelude::*;
            // One token (decode): flat (expert, row) passes over all selected
            // experts — fused gate/up/SwiGLU/requant, then down — instead of
            // one whole-expert chain per task, which left half the threads idle
            // at top-8 on a 16-thread host.
            let parts: Vec<(usize, Vec<f32>)> = if n == 1 && self.gate.rows % QK_K == 0
                && crate::cpu_moe::gateup_fuse_enabled() {
                let (inter, out_d) = (self.gate.rows, self.down.rows);
                let irow = crate::cpu_moe::q8k_row_bytes(inter);
                let mut aq = vec![0u8; active.len() * irow];
                crate::cpu_moe::cpu_gate_up_swiglu_q8k(
                    self.gate.fmt, &self.gate.data, self.gate.stride,
                    self.up.fmt, &self.up.data, self.up.stride,
                    &active, &xq, 0, &[], d, inter, &mut aq, irow);
                let mut dall = vec![0f32; active.len() * out_d];
                crate::cpu_moe::cpu_gemv_multi(self.down.fmt, &self.down.data, self.down.stride,
                    &active, &aq, irow, inter, out_d, &mut dall);
                active.iter().enumerate()
                    .map(|(i, &e)| (e, dall[i * out_d..(i + 1) * out_d].to_vec())).collect()
            } else { active.par_iter().map(|&e| {
                let toks = &by_expert[e];
                let m = toks.len();
                let (inter, out_d) = (self.gate.rows, self.down.rows);
                let mut sel = vec![0u8; m * xrow];
                for (i, &(t, _)) in toks.iter().enumerate() {
                    sel[i * xrow..(i + 1) * xrow].copy_from_slice(&xq[t * xrow..(t + 1) * xrow]);
                }
                let mut down = vec![0f32; m * out_d];
                if m == 1 {
                    crate::cpu_moe::cpu_expert_chain(self.gate.fmt, self.up.fmt, self.down.fmt,
                        self.gate.slab(e), self.up.slab(e), self.down.slab(e), &sel, d, inter, out_d, &mut down);
                } else {
                    let (mut g, mut u) = (vec![0f32; m * inter], vec![0f32; m * inter]);
                    crate::cpu_moe::cpu_gemm_rows(self.gate.fmt, self.gate.slab(e), &sel, m, self.gate.cols, inter, &mut g);
                    crate::cpu_moe::cpu_gemm_rows(self.up.fmt, self.up.slab(e), &sel, m, self.up.cols, inter, &mut u);
                    let irow = crate::cpu_moe::q8k_row_bytes(inter);
                    let mut aq = vec![0u8; m * irow];
                    for i in 0..m {
                        crate::cpu_moe::fused_swiglu_quantize_q8_k(&mut g[i * inter..(i + 1) * inter],
                            &u[i * inter..(i + 1) * inter], &mut aq[i * irow..(i + 1) * irow]);
                    }
                    crate::cpu_moe::cpu_gemm_rows(self.down.fmt, self.down.slab(e), &aq, m, inter, out_d, &mut down);
                }
                (e, down)
            }).collect() };
            let mut out = vec![0f32; n * d];
            for (e, down) in parts {
                for (i, &(t, w)) in by_expert[e].iter().enumerate() {
                    let o = &mut out[t * d..(t + 1) * d];
                    for (a, v) in o.iter_mut().zip(&down[i * d..(i + 1) * d]) {
                        // Same non-finite guard as the host-MoE accumulator.
                        if v.is_finite() { *a += w * v; }
                    }
                }
            }
            if let Some((sg, su, sd, w)) = &self.shexp {
                let gte = sg.mm(x, n, d, *w).as_slice().to_vec();
                let upv = su.mm(x, n, d, *w).as_slice().to_vec();
                let act: Vec<f32> = gte.iter().zip(&upv).map(|(a, b)| silu(*a) * b).collect();
                let sh = sd.mm(&act, n, *w, d);
                let sh = sh.as_slice();
                for t in 0..n {
                    let gate = self.shexp_gate.as_ref()
                        .map_or(1.0, |gv| sigmoid(super::dot(gv, &x[t * d..(t + 1) * d])));
                    for i in 0..d { out[t * d + i] += gate * sh[t * d + i]; }
                }
            }
            out
        }
    }

    impl Q35 {
        /// (KV heads, head dim) of the attention layers' cache rows.
        pub fn kv_shape(&self) -> (usize, usize) { (self.n_kv, self.head_dim) }
    }

    impl Layer {
        pub fn bytes(&self) -> usize {
            let m = match &self.mixer {
                Mixer::Attn { wqg, wk, wv, wo, .. } => wqg.bytes() + wk.bytes() + wv.bytes() + wo.bytes(),
                Mixer::Gdn { wqkv, wz, wbeta, walpha, wout, .. } =>
                    wqkv.bytes() + wz.bytes() + wbeta.bytes() + walpha.bytes() + wout.bytes(),
            };
            m + match &self.ffn {
                Ffn::Dense { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
                Ffn::Moe(moe) => moe.bytes(),
            }
        }
    }

    /// Which (t, h, w) stream rotary pair `i` turns with under interleaved
    /// M-RoPE: pairs cycle t, h, w while each section lasts (ggml IMROPE).
    fn imrope_section(s: &[usize; 4], i: usize) -> usize {
        if s.iter().all(|&x| x == 0) { return 0; }
        let sector = i % s.iter().sum::<usize>().max(1);
        match sector % 3 {
            1 if sector < 3 * s[1] => 1,
            2 if sector < 3 * s[2] => 2,
            _ => 0,
        }
    }

    pub struct Q35 {
        pub layers: Vec<Layer>,
        hidden: usize, ffn: usize,
        n_head: usize, n_kv: usize, head_dim: usize, n_rot: usize, theta: f32,
        /// Per-pair frequency multipliers (YaRN / linear; ones otherwise) and
        /// the logit factor applied to Q (`rope_scaling`).
        rope_mul: Vec<f32>, q_scale: f32,
        d_conv: usize, s_k: usize, h_k: usize, h_v: usize,
        /// Set by `begin_verify`: the next `run` is a speculative batch whose
        /// recurrent effect `commit_verify` settles to the accepted prefix.
        verify: bool,
        /// Columns of the batch run in verify mode (0 = none pending).
        verify_cols: usize,
        /// Interleaved M-RoPE (Qwen3-VL / 3.5): `rope.dimension_sections`
        /// (t, h, w, e) in rotary pairs.
        sections: [usize; 4],
        /// Image rows of the next `run`: (row index, [t, h, w] positions).
        /// Set by the caller, consumed by `run`.
        pub mrope: Vec<(usize, [i64; 3])>,
        /// Added to every text row's RoPE position: an image of r x c tokens
        /// advances the positions by max(r, c), not r * c.
        pub rope_off: i64,
    }

    impl Q35 {
        pub fn load(g: &GgufReader, lo: usize, hi: usize, quant: bool) -> Result<Self> {
            let a = g.architecture().to_string();
            let u = |k: &str, d: usize| g.get_usize(&format!("{a}.{k}")).unwrap_or(d);
            let hidden = u("embedding_length", 4096);
            let n_head = u("attention.head_count", 16);
            let n_kv = u("attention.head_count_kv", 2);
            let head_dim = u("attention.key_length", 256);
            let n_rot = u("rope.dimension_count", head_dim / 4);
            let rs = crate::rope_scaling::RopeScaling::from_gguf(g);
            let theta = rs.base(g.metadata.get(&format!("{a}.rope.freq_base")).and_then(|v| v.as_f32()).unwrap_or(1e7));
            let rope_mul = rs.pair_multipliers(n_rot, theta);
            let q_scale = rs.logit_scale();
            let d_conv = u("ssm.conv_kernel", 4);
            let s_k = u("ssm.state_size", 128);
            let h_k = u("ssm.group_count", 16);
            let h_v = u("ssm.time_step_rank", 32);
            let interval = u("full_attention_interval", 4);
            let ffn = u("feed_forward_length", 4 * hidden);
            let f = |n: String| g.load_tensor_f32(&n);
            // bartowski / Unsloth UD quants fuse the DeltaNet projections into
            // one tensor (`attn_qkv_gate` = qkv|gate, `ssm_beta_alpha` =
            // beta|alpha). Same rule as the CUDA loader: use the split pair
            // when it exists, else slice the merged rows (`INX_LINEAR_LAYOUT`,
            // `--linear-layout`, forces one form). Rows are self-contained
            // byte runs, so the slice is byte-identical to the split tensors.
            let layout = std::env::var("INX_LINEAR_LAYOUT").unwrap_or_default();
            let pair = |a: &str, b: &str, merged: &str, a_rows: usize| -> Result<(Mat, Mat)> {
                let has_split = g.tensors.contains_key(a) && g.tensors.contains_key(b);
                let has_merged = g.tensors.contains_key(merged);
                if has_split && layout != "merged" {
                    return Ok((load_mat(g, a, quant)?, load_mat(g, b, quant)?));
                }
                if has_merged {
                    let total = g.tensors.get(merged).map(|t| t.shape[1]).unwrap_or(0);
                    return Ok((load_mat_rows(g, merged, 0, a_rows, quant)?,
                               load_mat_rows(g, merged, a_rows, total, quant)?));
                }
                Err(infernix_core::InfernixError::ModelLoadError(format!(
                    "neither split ({a}, {b}) nor merged ({merged}) tensor present")))
            };
            let mut layers = Vec::new();
            for i in lo..hi {
                let p = format!("blk.{i}");
                let recurrent = (i + 1) % interval != 0;
                let mixer = if recurrent {
                    let conv_dim = 2 * h_k * s_k + h_v * s_k;
                    let (wqkv, wz) = pair(&format!("{p}.attn_qkv.weight"), &format!("{p}.attn_gate.weight"),
                                          &format!("{p}.attn_qkv_gate.weight"), conv_dim)?;
                    let (wbeta, walpha) = pair(&format!("{p}.ssm_beta.weight"), &format!("{p}.ssm_alpha.weight"),
                                               &format!("{p}.ssm_beta_alpha.weight"), h_v)?;
                    Mixer::Gdn {
                        wqkv, wz, wbeta, walpha,
                        wout: load_mat(g, &format!("{p}.ssm_out.weight"), quant)?,
                        conv_w: f(format!("{p}.ssm_conv1d.weight"))?,
                        dt_bias: f(format!("{p}.ssm_dt.bias"))?,
                        ssm_a: f(format!("{p}.ssm_a"))?,
                        ssm_norm: f(format!("{p}.ssm_norm.weight"))?,
                        conv_state: vec![0.0; conv_dim * (d_conv - 1)],
                        ssm_state: vec![0.0; h_v * s_k * s_k],
                        scratch: Vec::new(), conv0: Vec::new(),
                        log_x: Vec::new(), log_xc: Vec::new(), log_bg: Vec::new(),
                    }
                } else {
                    Mixer::Attn {
                        wqg: load_mat(g, &format!("{p}.attn_q.weight"), quant)?,
                        wk: load_mat(g, &format!("{p}.attn_k.weight"), quant)?,
                        wv: load_mat(g, &format!("{p}.attn_v.weight"), quant)?,
                        wo: load_mat(g, &format!("{p}.attn_output.weight"), quant)?,
                        q_norm: f(format!("{p}.attn_q_norm.weight"))?,
                        k_norm: f(format!("{p}.attn_k_norm.weight"))?,
                    }
                };
                layers.push(Layer {
                    attn_norm: f(format!("{p}.attn_norm.weight"))?,
                    post_norm: f(format!("{p}.post_attention_norm.weight"))?,
                    ffn: if g.tensors.contains_key(&format!("{p}.ffn_gate_inp.weight")) {
                        Ffn::Moe(Moe::load(g, &a, &p, quant)?)
                    } else {
                        Ffn::Dense {
                            gate: load_mat(g, &format!("{p}.ffn_gate.weight"), quant)?,
                            up: load_mat(g, &format!("{p}.ffn_up.weight"), quant)?,
                            down: load_mat(g, &format!("{p}.ffn_down.weight"), quant)?,
                        }
                    },
                    mixer,
                });
            }
            let sec = g.get_array_i32(&format!("{a}.rope.dimension_sections")).unwrap_or_default();
            let sections = std::array::from_fn(|i| sec.get(i).copied().unwrap_or(0).max(0) as usize);
            Ok(Q35 { layers, hidden, ffn, n_head, n_kv, head_dim, n_rot, theta, rope_mul, q_scale, d_conv, s_k, h_k, h_v,
                      verify: false, verify_cols: 0, sections, mrope: Vec::new(), rope_off: 0 })
        }

        /// Run the held layers over `n` rows at positions `pos0..`. Position 0
        /// clears the recurrent state; attention KV is cut back to `pos0`. A
        /// recurrent layer cannot rewind, so callers continue a sequence or
        /// restart it at 0.
        pub fn run(&mut self, mut h: Vec<f32>, pos0: usize, n: usize,
                   kv: &mut [super::KvLayerCache], mut oe: Option<&mut crate::cpu_oe::CpuOe>,
                   eps: f32) -> Vec<f32> {
            if pos0 == 0 && self.mrope.is_empty() { self.rope_off = 0; }
            let d = self.hidden;
            let mut x = vec![0f32; n * d];
            let prof = std::env::var("INFERNIX_DBG_Q35_PROF").is_ok() || infernix_core::env_on("INX_PROF");
            let t_run = std::time::Instant::now();
            let (mut t_mix, mut t_ffn) = (0f64, 0f64);
            let (mut t_attn, mut t_rec, mut t_conv) = (0f64, 0f64, 0f64);
            for (li, layer) in self.layers.iter_mut().enumerate() {
                let t_l = std::time::Instant::now();
                rms(&h, &layer.attn_norm, eps, &mut x);
                let out = match &mut layer.mixer {
                    Mixer::Attn { wqg, wk, wv, wo, q_norm, k_norm } => {
                        let (nh, nkv, hd) = (self.n_head, self.n_kv, self.head_dim);
                        let qg = wqg.mm(&x, n, d, nh * hd * 2).as_slice().to_vec();
                        let mut k = wk.mm(&x, n, d, nkv * hd).as_slice().to_vec();
                        let v = wv.mm(&x, n, d, nkv * hd).as_slice().to_vec();
                        let mut q = vec![0f32; n * nh * hd];
                        let mut gate = vec![0f32; n * nh * hd];
                        for t in 0..n {
                            for hh in 0..nh {
                                let src = &qg[(t * nh + hh) * 2 * hd..];
                                q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&src[..hd]);
                                gate[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
                            }
                        }
                        let qn = q.clone(); rms(&qn, q_norm, eps, &mut q);
                        let kn = k.clone(); rms(&kn, k_norm, eps, &mut k);
                        // Partial NEOX RoPE on the first n_rot dims of every head
                        // (text positions: every mRoPE section uses the same pos).
                        let half = self.n_rot / 2;
                        let mut img = self.mrope.iter().peekable();
                        for t in 0..n {
                            let text = (pos0 + t) as i64 + self.rope_off;
                            // Image rows carry (t, h, w); text rows the same
                            // position in every section.
                            let tw = match img.peek() { Some(&&(r, p)) if r == t => { img.next(); p } _ => [text; 3] };
                            for i in 0..half {
                                let fr = self.theta.powf(-2.0 * i as f32 / self.n_rot as f32) * self.rope_mul[i];
                                let pos = tw[imrope_section(&self.sections, i)] as f32;
                                let (sn, cs) = (pos * fr).sin_cos();
                                for (buf, heads) in [(&mut q, nh), (&mut k, nkv)] {
                                    for hh in 0..heads {
                                        let b = (t * heads + hh) * hd;
                                        let (a0, a1) = (buf[b + i], buf[b + i + half]);
                                        buf[b + i] = a0 * cs - a1 * sn;
                                        buf[b + i + half] = a0 * sn + a1 * cs;
                                    }
                                }
                            }
                        }
                        if self.q_scale != 1.0 { for x in q.iter_mut() { *x *= self.q_scale; } }
                        let c = &mut kv[li];
                        let kvd = nkv * hd;
                        let r0 = match oe.as_deref_mut() { Some(o) => o.begin(li, pos0), None => pos0 };
                        c.k.truncate(r0); c.v.truncate(r0);
                        c.k.push(&k); c.v.push(&v);
                        if let Some(o) = oe.as_deref_mut() { o.appended(li, pos0, n); }
                        let ta = std::time::Instant::now();
                        let ghost = oe.as_deref().is_some_and(|o| o.has_ghost(li));
                        let mut lse = if ghost { vec![0f32; n * nh] } else { Vec::new() };
                        let mut att = super::attend_lse(&q, &c.k, &c.v, n, nh, nkv, hd, r0, ghost.then_some(lse.as_mut_slice()));
                        if ghost { oe.as_deref().unwrap().ghost_attend(li, &q, &mut att, &lse, n, nh, nkv, hd); }
                        if let Some(o) = oe.as_deref_mut() {
                            if o.wants_mass(li) {
                                let sc = 1.0 / (hd as f32).sqrt();
                                let m = if n == 1 {
                                    crate::cpu_oe::decode_mass(&q, &c.k, c.k.rows(), nh, nkv, hd, sc)
                                } else {
                                    crate::cpu_oe::chunk_mass(&q, &c.k, r0, n, nh, nkv, hd, sc, crate::cpu_oe::obs_window())
                                };
                                o.add_mass(li, &m);
                            }
                            if let Some(keep) = o.evict(li) {
                                o.demote(li, &c.k, &c.v, &keep, hd);
                                crate::cpu_oe::retain(&mut c.k, &mut c.v, &keep);
                            }
                        }
                        t_attn += ta.elapsed().as_secs_f64();
                        for (a, g) in att.iter_mut().zip(&gate) { *a *= sigmoid(*g); }
                        wo.mm(&att, n, nh * hd, d).as_slice().to_vec()
                    }
                    Mixer::Gdn { wqkv, wz, wbeta, walpha, wout, conv_w, dt_bias, ssm_a, ssm_norm,
                                 conv_state, ssm_state, scratch, conv0, log_x, log_xc, log_bg } => {
                        let (sk, hk, hv, dc) = (self.s_k, self.h_k, self.h_v, self.d_conv);
                        let key_dim = hk * sk;
                        let vdim = hv * sk;
                        let conv_dim = 2 * key_dim + vdim;
                        if pos0 == 0 {
                            conv_state.iter_mut().for_each(|v| *v = 0.0);
                            ssm_state.iter_mut().for_each(|v| *v = 0.0);
                        }
                        let vmode = self.verify;
                        if vmode {
                            conv0.clear(); conv0.extend_from_slice(conv_state);
                            scratch.resize(ssm_state.len(), 0.0);
                            log_x.clear(); log_xc.clear(); log_bg.clear();
                        }
                        let qkv = wqkv.mm(&x, n, d, conv_dim).as_slice().to_vec();
                        let z = wz.mm(&x, n, d, vdim).as_slice().to_vec();
                        let beta = wbeta.mm(&x, n, d, hv).as_slice().to_vec();
                        let alpha = walpha.mm(&x, n, d, hv).as_slice().to_vec();
                        let mut o_all = vec![0f32; n * vdim];
                        let qscale = 1.0 / (sk as f32).sqrt();
                        // Phase 1, every column: causal depthwise conv over
                        // [state | x_t] + SiLU, L2-normalized q/k, (beta, g).
                        let tc = std::time::Instant::now();
                        let mut xc_all = vec![0f32; n * conv_dim];
                        let mut bg_all = vec![0f32; n * hv * 2];
                        // The conv is independent per channel: one task per
                        // block of channels runs its whole time series.
                        {
                            const CB: usize = 64;
                            let (xp, sp) = (xc_all.as_mut_ptr() as usize, conv_state.as_mut_ptr() as usize);
                            let qkv = &qkv[..];
                            crate::cpu_moe::par_for(conv_dim.div_ceil(CB), |cb| {
                                for c in cb * CB..((cb + 1) * CB).min(conv_dim) {
                                    // SAFETY: channel c's state and output column are touched by this task only.
                                    let st = unsafe { std::slice::from_raw_parts_mut((sp as *mut f32).add(c * (dc - 1)), dc - 1) };
                                    let w = &conv_w[c * dc..(c + 1) * dc];
                                    for t in 0..n {
                                        let xv = qkv[t * conv_dim + c];
                                        let mut acc = xv * w[dc - 1];
                                        for i in 0..dc - 1 { acc += st[i] * w[i]; }
                                        for i in 0..dc.saturating_sub(2) { st[i] = st[i + 1]; }
                                        if dc >= 2 { st[dc - 2] = xv; }
                                        unsafe { *(xp as *mut f32).add(t * conv_dim + c) = silu(acc); }
                                    }
                                }
                            });
                        }
                        // L2-normalize q and k per head (x / sqrt(sum x^2 + eps))
                        // and the (beta, g) gates, per token.
                        {
                            let (xp, bp) = (xc_all.as_mut_ptr() as usize, bg_all.as_mut_ptr() as usize);
                            let (beta, alpha) = (&beta[..], &alpha[..]);
                            crate::cpu_moe::par_for(n, |t| {
                                // SAFETY: token t's row of xc_all and bg_all belong to this task.
                                let xc = unsafe { std::slice::from_raw_parts_mut((xp as *mut f32).add(t * conv_dim), conv_dim) };
                                let bg = unsafe { std::slice::from_raw_parts_mut((bp as *mut f32).add(t * hv * 2), hv * 2) };
                                for hh in 0..2 * hk {
                                    let v = &mut xc[hh * sk..(hh + 1) * sk];
                                    let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() + eps).sqrt();
                                    v.iter_mut().for_each(|a| *a *= r);
                                }
                                for h in 0..hv {
                                    bg[h * 2] = sigmoid(beta[t * hv + h]);
                                    bg[h * 2 + 1] = (softplus(alpha[t * hv + h] + dt_bias[h]) * ssm_a[h]).exp();
                                }
                            });
                        }
                        t_conv += tc.elapsed().as_secs_f64();
                        let tr = std::time::Instant::now();
                        if vmode {
                            log_x.extend_from_slice(&qkv);
                            log_xc.extend_from_slice(&xc_all);
                            log_bg.extend_from_slice(&bg_all);
                        }
                        // Phase 2: one task per value head runs every column, so
                        // its 64 KB state stays in cache and the pool is woken
                        // once per layer. In verify mode the batch evolves
                        // `scratch`, seeded from the pre-batch state.
                        let op = o_all.as_mut_ptr() as usize;
                        let (xc_all, bg_all) = (&xc_all[..], &bg_all[..]);
                        let heads = |state: &mut [f32], src: Option<&[f32]>| {
                            let sp = state.as_mut_ptr() as usize;
                            crate::cpu_moe::par_for(state.len() / (sk * sk), |h| {
                                // SAFETY: each head task owns its sk x sk state block.
                                let s = unsafe { std::slice::from_raw_parts_mut((sp as *mut f32).add(h * sk * sk), sk * sk) };
                                if let Some(src) = src { s.copy_from_slice(&src[h * sk * sk..(h + 1) * sk * sk]); }
                                let kh = h % hk;
                                for t in 0..n {
                                    let xc = &xc_all[t * conv_dim..(t + 1) * conv_dim];
                                    // SAFETY: (t, h) output slices are disjoint across tasks.
                                    let o = unsafe { std::slice::from_raw_parts_mut(
                                        (op as *mut f32).add(t * vdim + h * sk), sk) };
                                    gdn_head(s, &xc[kh * sk..(kh + 1) * sk],
                                             &xc[key_dim + kh * sk..key_dim + (kh + 1) * sk],
                                             &xc[2 * key_dim + h * sk..2 * key_dim + (h + 1) * sk],
                                             bg_all[(t * hv + h) * 2], bg_all[(t * hv + h) * 2 + 1], qscale, Some(o), sk);
                                }
                            });
                        };
                        if vmode { heads(&mut scratch[..], Some(&ssm_state[..])); }
                        else { heads(&mut ssm_state[..], None); }
                        t_rec += tr.elapsed().as_secs_f64();
                        // Gated RMSNorm per value head: norm(o) * silu(z).
                        let mut normed = vec![0f32; n * vdim];
                        rms(&o_all, ssm_norm, eps, &mut normed);
                        par_zip(&mut normed, &z, |y, zz| *y *= silu(zz));
                        wout.mm(&normed, n, vdim, d).as_slice().to_vec()
                    }
                };
                for (a, b) in h.iter_mut().zip(&out) { *a += b; }
                let t_f = std::time::Instant::now();
                t_mix += (t_f - t_l).as_secs_f64();
                // FFN behind post_attention_norm, residual from before it.
                rms(&h, &layer.post_norm, eps, &mut x);
                match &layer.ffn {
                    Ffn::Dense { gate, up, down } => {
                        let mut act = gate.mm(&x, n, d, self.ffn).as_slice().to_vec();
                        let up = up.mm(&x, n, d, self.ffn).as_slice().to_vec();
                        par_zip(&mut act, &up, |g, u| *g = silu(*g) * u);
                        let down = down.mm(&act, n, self.ffn, d);
                        for (a, b) in h.iter_mut().zip(down.as_slice()) { *a += b; }
                    }
                    Ffn::Moe(moe) => {
                        let out = moe.forward(&x, n, d);
                        for (a, b) in h.iter_mut().zip(&out) { *a += b; }
                    }
                }
                t_ffn += t_f.elapsed().as_secs_f64();
            }
            if prof {
                use std::sync::atomic::Ordering::Relaxed;
                let (ns, by) = (super::MM_NS.swap(0, Relaxed), super::MM_BYTES.swap(0, Relaxed));
                eprintln!("[q35-prof] n={n} pos0={pos0} total={:.1}ms mixer={:.1}ms ffn={:.1}ms mm={:.1}ms ({:.1} GB/s) \
                           attn={:.1}ms gdn-rec={:.1}ms conv+gates={:.1}ms",
                          t_run.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                          ns as f64 / 1e6, by as f64 / ns.max(1) as f64, t_attn * 1e3, t_rec * 1e3, t_conv * 1e3);
            }
            if self.verify { self.verify = false; self.verify_cols = n; }
            self.mrope.clear();
            h
        }

        /// Exchange every recurrent layer's state with `rec` (O(1) per layer).
        pub fn swap_state(&mut self, rec: &mut [(Vec<f32>, Vec<f32>)]) {
            let mut it = rec.iter_mut();
            for l in self.layers.iter_mut() {
                if let Mixer::Gdn { conv_state, ssm_state, .. } = &mut l.mixer {
                    if let Some((c, s)) = it.next() {
                        std::mem::swap(conv_state, c);
                        std::mem::swap(ssm_state, s);
                    }
                }
            }
        }

        /// One decode step for several sequences: row `t` is sequence t's
        /// token at position `pos[t]`. Projections and FFN run over all rows
        /// (one read of the weights); attention reads `seqs[t]`'s KV, the
        /// DeltaNet conv and recurrence `seqs[t]`'s state.
        pub fn run_multi(&mut self, mut h: Vec<f32>, pos: &[usize], seqs: &mut [&mut super::SeqKv],
                         eps: f32) -> Vec<f32> {
            let n = pos.len();
            let d = self.hidden;
            let mut x = vec![0f32; n * d];
            let mut gi = 0usize;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                rms(&h, &layer.attn_norm, eps, &mut x);
                let out = match &mut layer.mixer {
                    Mixer::Attn { wqg, wk, wv, wo, q_norm, k_norm } => {
                        let (nh, nkv, hd) = (self.n_head, self.n_kv, self.head_dim);
                        let qg = wqg.mm(&x, n, d, nh * hd * 2).as_slice().to_vec();
                        let mut k = wk.mm(&x, n, d, nkv * hd).as_slice().to_vec();
                        let v = wv.mm(&x, n, d, nkv * hd).as_slice().to_vec();
                        let mut q = vec![0f32; n * nh * hd];
                        let mut gate = vec![0f32; n * nh * hd];
                        for t in 0..n {
                            for hh in 0..nh {
                                let src = &qg[(t * nh + hh) * 2 * hd..];
                                q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&src[..hd]);
                                gate[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
                            }
                        }
                        let qn = q.clone(); rms(&qn, q_norm, eps, &mut q);
                        let kn = k.clone(); rms(&kn, k_norm, eps, &mut k);
                        let half = self.n_rot / 2;
                        for t in 0..n {
                            let p = pos[t] as f32;
                            for i in 0..half {
                                let fr = self.theta.powf(-2.0 * i as f32 / self.n_rot as f32) * self.rope_mul[i];
                                let (sn, cs) = (p * fr).sin_cos();
                                for (buf, heads) in [(&mut q, nh), (&mut k, nkv)] {
                                    for hh in 0..heads {
                                        let b = (t * heads + hh) * hd;
                                        let (a0, a1) = (buf[b + i], buf[b + i + half]);
                                        buf[b + i] = a0 * cs - a1 * sn;
                                        buf[b + i + half] = a0 * sn + a1 * cs;
                                    }
                                }
                            }
                        }
                        if self.q_scale != 1.0 { for x in q.iter_mut() { *x *= self.q_scale; } }
                        let kvd = nkv * hd;
                        let qd = nh * hd;
                        let mut att = vec![0f32; n * qd];
                        for (t, (o, sq)) in att.chunks_mut(qd).zip(seqs.iter_mut()).enumerate() {
                            let c = &mut sq.kv[li];
                            c.k.truncate(pos[t]); c.v.truncate(pos[t]);
                            c.k.push(&k[t * kvd..(t + 1) * kvd]); c.v.push(&v[t * kvd..(t + 1) * kvd]);
                            let a = super::attend(&q[t * qd..(t + 1) * qd], &c.k, &c.v, 1, nh, nkv, hd, pos[t]);
                            o.copy_from_slice(&a[..qd]);
                        }
                        for (a, g) in att.iter_mut().zip(&gate) { *a *= sigmoid(*g); }
                        wo.mm(&att, n, nh * hd, d).as_slice().to_vec()
                    }
                    Mixer::Gdn { wqkv, wz, wbeta, walpha, wout, conv_w, dt_bias, ssm_a, ssm_norm, .. } => {
                        let (sk, hk, hv, dc) = (self.s_k, self.h_k, self.h_v, self.d_conv);
                        let key_dim = hk * sk;
                        let vdim = hv * sk;
                        let conv_dim = 2 * key_dim + vdim;
                        let qkv = wqkv.mm(&x, n, d, conv_dim).as_slice().to_vec();
                        let z = wz.mm(&x, n, d, vdim).as_slice().to_vec();
                        let beta = wbeta.mm(&x, n, d, hv).as_slice().to_vec();
                        let alpha = walpha.mm(&x, n, d, hv).as_slice().to_vec();
                        let qscale = 1.0 / (sk as f32).sqrt();
                        // This layer's state of every sequence (distinct buffers).
                        let cps: Vec<usize> = seqs.iter_mut().map(|s| s.rec[gi].0.as_mut_ptr() as usize).collect();
                        let sps: Vec<usize> = seqs.iter_mut().map(|s| s.rec[gi].1.as_mut_ptr() as usize).collect();
                        // Conv (one time step per sequence) + SiLU.
                        let mut xc_all = vec![0f32; n * conv_dim];
                        {
                            const CB: usize = 64;
                            let nb = conv_dim.div_ceil(CB);
                            let xp = xc_all.as_mut_ptr() as usize;
                            let (qkv, cps) = (&qkv[..], &cps[..]);
                            crate::cpu_moe::par_for(n * nb, |task| {
                                let (t, cb) = (task / nb, task % nb);
                                for c in cb * CB..((cb + 1) * CB).min(conv_dim) {
                                    // SAFETY: (sequence t, channel c) state and output are this task's only.
                                    let st = unsafe { std::slice::from_raw_parts_mut((cps[t] as *mut f32).add(c * (dc - 1)), dc - 1) };
                                    let w = &conv_w[c * dc..(c + 1) * dc];
                                    let xv = qkv[t * conv_dim + c];
                                    let mut acc = xv * w[dc - 1];
                                    for i in 0..dc - 1 { acc += st[i] * w[i]; }
                                    for i in 0..dc.saturating_sub(2) { st[i] = st[i + 1]; }
                                    if dc >= 2 { st[dc - 2] = xv; }
                                    unsafe { *(xp as *mut f32).add(t * conv_dim + c) = silu(acc); }
                                }
                            });
                        }
                        let mut bg_all = vec![0f32; n * hv * 2];
                        {
                            let (xp, bp) = (xc_all.as_mut_ptr() as usize, bg_all.as_mut_ptr() as usize);
                            let (beta, alpha) = (&beta[..], &alpha[..]);
                            crate::cpu_moe::par_for(n, |t| {
                                // SAFETY: token t's rows belong to this task.
                                let xc = unsafe { std::slice::from_raw_parts_mut((xp as *mut f32).add(t * conv_dim), conv_dim) };
                                let bg = unsafe { std::slice::from_raw_parts_mut((bp as *mut f32).add(t * hv * 2), hv * 2) };
                                for hh in 0..2 * hk {
                                    let v = &mut xc[hh * sk..(hh + 1) * sk];
                                    let r = 1.0 / (v.iter().map(|a| a * a).sum::<f32>() + eps).sqrt();
                                    v.iter_mut().for_each(|a| *a *= r);
                                }
                                for h in 0..hv {
                                    bg[h * 2] = sigmoid(beta[t * hv + h]);
                                    bg[h * 2 + 1] = (softplus(alpha[t * hv + h] + dt_bias[h]) * ssm_a[h]).exp();
                                }
                            });
                        }
                        // Recurrence: one task per (sequence, value head).
                        let mut o_all = vec![0f32; n * vdim];
                        {
                            let op = o_all.as_mut_ptr() as usize;
                            let (xc_all, bg_all, sps) = (&xc_all[..], &bg_all[..], &sps[..]);
                            crate::cpu_moe::par_for(n * hv, |task| {
                                let (t, h) = (task / hv, task % hv);
                                // SAFETY: (sequence t, head h) state block and output are this task's only.
                                let s = unsafe { std::slice::from_raw_parts_mut((sps[t] as *mut f32).add(h * sk * sk), sk * sk) };
                                let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(t * vdim + h * sk), sk) };
                                let kh = h % hk;
                                let xc = &xc_all[t * conv_dim..(t + 1) * conv_dim];
                                gdn_head(s, &xc[kh * sk..(kh + 1) * sk],
                                         &xc[key_dim + kh * sk..key_dim + (kh + 1) * sk],
                                         &xc[2 * key_dim + h * sk..2 * key_dim + (h + 1) * sk],
                                         bg_all[(t * hv + h) * 2], bg_all[(t * hv + h) * 2 + 1], qscale, Some(o), sk);
                            });
                        }
                        gi += 1;
                        let mut normed = vec![0f32; n * vdim];
                        rms(&o_all, ssm_norm, eps, &mut normed);
                        par_zip(&mut normed, &z, |y, zz| *y *= silu(zz));
                        wout.mm(&normed, n, vdim, d).as_slice().to_vec()
                    }
                };
                for (a, b) in h.iter_mut().zip(&out) { *a += b; }
                rms(&h, &layer.post_norm, eps, &mut x);
                match &layer.ffn {
                    Ffn::Dense { gate, up, down } => {
                        let mut act = gate.mm(&x, n, d, self.ffn).as_slice().to_vec();
                        let up = up.mm(&x, n, d, self.ffn).as_slice().to_vec();
                        par_zip(&mut act, &up, |g, u| *g = silu(*g) * u);
                        let down = down.mm(&act, n, self.ffn, d);
                        for (a, b) in h.iter_mut().zip(down.as_slice()) { *a += b; }
                    }
                    Ffn::Moe(moe) => {
                        let out = moe.forward(&x, n, d);
                        for (a, b) in h.iter_mut().zip(&out) { *a += b; }
                    }
                }
            }
            h
        }

        /// Copy of every recurrent layer's (conv, ssm) state.
        pub fn snapshot(&self) -> Vec<(Vec<f32>, Vec<f32>)> {
            self.layers.iter().filter_map(|l| match &l.mixer {
                Mixer::Gdn { conv_state, ssm_state, .. } => Some((conv_state.clone(), ssm_state.clone())),
                _ => None,
            }).collect()
        }

        /// Restore a [`Self::snapshot`].
        pub fn restore(&mut self, snap: &[(Vec<f32>, Vec<f32>)]) {
            let mut it = snap.iter();
            for l in self.layers.iter_mut() {
                if let Mixer::Gdn { conv_state, ssm_state, .. } = &mut l.mixer {
                    if let Some((c, s)) = it.next() { conv_state.copy_from_slice(c); ssm_state.copy_from_slice(s); }
                }
            }
        }

        /// The next `run` is a speculative batch: keep the pre-batch recurrent
        /// state so `commit_verify` can settle to any accepted prefix.
        pub fn begin_verify(&mut self) { self.verify = true; self.verify_cols = 0; }

        /// Settle the recurrent layers to the first `keep` columns of the last
        /// verify batch (attention KV is cut by the next run's `pos0`). `keep`
        /// equal to the batch adopts the evolved state; fewer replays the
        /// accepted columns from the pre-batch state, without the outputs.
        pub fn commit_verify(&mut self, keep: usize) {
            self.verify = false;
            let n = std::mem::take(&mut self.verify_cols);
            if n == 0 { return; }
            let keep = keep.min(n);
            use rayon::prelude::*;
            let (sk, hk, hv, dc) = (self.s_k, self.h_k, self.h_v, self.d_conv);
            let key_dim = hk * sk;
            let conv_dim = 2 * key_dim + hv * sk;
            for layer in self.layers.iter_mut() {
                let Mixer::Gdn { conv_state, ssm_state, scratch, conv0, log_x, log_xc, log_bg, .. } = &mut layer.mixer
                    else { continue };
                if keep == n {
                    std::mem::swap(ssm_state, scratch);
                    continue;
                }
                // Conv: the pre-batch window shifted by the kept raw inputs.
                conv_state.copy_from_slice(conv0);
                for t in 0..keep {
                    let xt = &log_x[t * conv_dim..(t + 1) * conv_dim];
                    for c in 0..conv_dim {
                        let st = &mut conv_state[c * (dc - 1)..(c + 1) * (dc - 1)];
                        for i in 0..dc.saturating_sub(2) { st[i] = st[i + 1]; }
                        if dc >= 2 { st[dc - 2] = xt[c]; }
                    }
                }
                // Recurrence: replay the kept columns on the pre-batch state.
                let (xc, bg) = (&log_xc[..], &log_bg[..]);
                ssm_state.par_chunks_mut(sk * sk).enumerate().for_each(|(h, s)| {
                    let kh = h % hk;
                    for t in 0..keep {
                        let row = &xc[t * conv_dim..(t + 1) * conv_dim];
                        let k = &row[key_dim + kh * sk..key_dim + (kh + 1) * sk];
                        let v = &row[2 * key_dim + h * sk..2 * key_dim + (h + 1) * sk];
                        let (b, g) = (bg[(t * hv + h) * 2], bg[(t * hv + h) * 2 + 1]);
                        gdn_head(s, &[], k, v, b, g, 0.0, None, sk);
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod verify_tests {
    use super::LlamaModel;

    /// A verify batch settled to its accepted prefix must leave the CPU
    /// forward exactly where plain one-token steps would have: same hidden
    /// rows for the next token, after a partial and after a full accept.
    /// Needs a qwen35 GGUF (`INX_TEST_QWEN35`, default the 0.8B in the cache).
    #[test]
    #[ignore]
    fn q35_verify_commit_matches_plain_steps() {
        let path = std::env::var("INX_TEST_QWEN35").unwrap_or_else(|_|
            format!("{}/.infernix/models/unsloth__Qwen3.5-0.8B-MTP-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf",
                    std::env::var("HOME").unwrap_or_default()));
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).expect("open gguf");
        let nl = LlamaModel::gguf_layer_count(&g);
        let load = || LlamaModel::from_gguf_range(&g, 0, nl, true, false, true).expect("load");
        let prompt: Vec<u32> = vec![151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198];
        let (a, b, c, d, x, y) = (785u32, 4226, 374, 220, 9707, 11);
        let step = |m: &mut LlamaModel, toks: &[u32], pos: usize| { let h = m.embed(toks); m.run_layers(h, pos, toks.len()) };
        let p = prompt.len();

        let mut r = load();
        step(&mut r, &prompt, 0);
        step(&mut r, &[a], p); step(&mut r, &[b], p + 1);
        let ref_c = step(&mut r, &[c], p + 2);
        let ref_d = step(&mut r, &[d], p + 3);

        let mut v = load();
        step(&mut v, &prompt, 0);
        v.begin_verify();
        step(&mut v, &[a, b, x, y], p);
        v.commit_verify(2, p);
        let got_c = step(&mut v, &[c], p + 2);
        let diff = |u: &[f32], w: &[f32]| u.iter().zip(w).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        let scale = ref_c.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(diff(&got_c, &ref_c) <= 1e-3 * scale.max(1.0), "partial accept: max diff {} (scale {scale})", diff(&got_c, &ref_c));

        // Full accept of a one-column batch, then a plain step.
        v.begin_verify();
        let _ = step(&mut v, &[d], p + 3);
        v.commit_verify(1, p + 3);
        let mut w = load();
        step(&mut w, &prompt, 0);
        step(&mut w, &[a, b, c], p);
        let ref_e = step(&mut w, &[d], p + 3);
        let _ = ref_d;
        let e = 7u32;
        let got_e = step(&mut v, &[e], p + 4);
        let ref_e2 = step(&mut w, &[e], p + 4);
        let _ = ref_e;
        assert!(diff(&got_e, &ref_e2) <= 1e-3 * scale.max(1.0), "full accept: max diff {}", diff(&got_e, &ref_e2));
    }
}

#[cfg(test)]
mod cpu_prof {
    use super::LlamaModel;

    /// Last-row logits of a 48-token prefill written as raw f32, to compare
    /// kernel sets on a real model (ignored; `INX_TEST_MODEL=<gguf>
    /// INX_DUMP=<file>`, e.g. once with `INX_CPU_ISA=dotprod` and once without).
    #[test]
    #[ignore]
    fn dump_prefill_logits() {
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        let out = std::env::var("INX_DUMP").expect("INX_DUMP");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let nl = LlamaModel::gguf_layer_count(&g);
        let mut m = LlamaModel::from_gguf_range(&g, 0, nl, true, true, true).unwrap();
        let prompt: Vec<u32> = (0..48).map(|i| 1000 + 37 * i).collect();
        let h = m.embed(&prompt);
        let h = m.run_layers(h, 0, prompt.len());
        let l = m.head_logits(&h, prompt.len());
        let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&out, bytes).unwrap();
    }

    /// Where a CPU decode step spends its time (ignored; `INX_TEST_MODEL`).
    #[test]
    #[ignore]
    fn cpu_decode_breakdown() {
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let nl = LlamaModel::gguf_layer_count(&g);
        let mut m = LlamaModel::from_gguf_range(&g, 0, nl, true, true, true).unwrap();
        let prompt: Vec<u32> = (0..32).map(|i| 1000 + i).collect();
        let h = m.embed(&prompt);
        let t = std::time::Instant::now();
        let h = m.run_layers(h, 0, prompt.len());
        let _ = m.head_logits(&h, prompt.len());
        eprintln!("prefill 32: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        use std::sync::atomic::Ordering::Relaxed;
        super::MM_NS.swap(0, Relaxed); super::MM_BYTES.swap(0, Relaxed);
        let (mut te, mut tl, mut th) = (0f64, 0f64, 0f64);
        for i in 0..20 {
            let (t0, t1, t2, t3) = crate::cpu_moe::in_pool(|| {
                let t0 = std::time::Instant::now();
                let h = m.embed(&[2000 + i]);
                let t1 = std::time::Instant::now();
                let h = m.run_layers(h, 32 + i as usize, 1);
                let t2 = std::time::Instant::now();
                let _ = m.head_logits(&h, 1);
                (t0, t1, t2, std::time::Instant::now())
            });
            te += (t1 - t0).as_secs_f64(); tl += (t2 - t1).as_secs_f64(); th += (t3 - t2).as_secs_f64();
        }
        let (ns, by) = (super::MM_NS.load(Relaxed), super::MM_BYTES.load(Relaxed));
        eprintln!("per token: embed {:.2} ms, layers {:.2} ms, head {:.2} ms; mm {:.2} ms at {:.1} GB/s; weights {:.0} MB",
                  te * 50.0, tl * 50.0, th * 50.0, ns as f64 / 20e6, by as f64 / ns.max(1) as f64, m.weight_bytes() as f64 / 1e6);
    }
}

#[cfg(test)]
mod decode_dump {
    /// Dump the first values of one 2D tensor per storage type, decoded both
    /// ways the CPU path decodes weights (`load_tensor_f32`, which feeds the
    /// Q8_0 requant, and `ggml_quant::decode`, the row decoder used for
    /// embedding tables), for `scripts/check_dequant.py` to compare against
    /// gguf-py. Ignored; `INX_TEST_MODEL=<gguf> INX_DUMP=<json>`.
    #[test]
    #[ignore]
    fn dump_decoded_tensors() {
        let path = std::env::var("INX_TEST_MODEL").expect("INX_TEST_MODEL");
        let out = std::env::var("INX_DUMP").expect("INX_DUMP");
        let g = infernix_model::GgufReader::open(std::path::Path::new(&path)).unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut names: Vec<_> = g.tensors.values().filter(|t| t.shape.len() == 2).collect();
        names.sort_by(|a, b| a.name.cmp(&b.name));
        let mut obj = serde_json::Map::new();
        for t in names {
            let key = format!("{:?}", t.dtype);
            if !seen.insert(key.clone()) { continue; }
            let cols = t.shape[0];
            let n = cols.min(4096);
            let a = g.load_tensor_f32(&t.name).map(|v| v[..n].to_vec()).unwrap_or_default();
            let b = infernix_tensor::ggml_quant::QFmt::from_dtype(t.dtype)
                .filter(|q| *q != infernix_tensor::ggml_quant::QFmt::F32).and_then(|q| {
                let rb = q.row_bytes(cols);
                g.tensor_bytes(&t.name).ok().map(|bytes| infernix_tensor::ggml_quant::decode(q, &bytes[..rb], cols)[..n].to_vec())
            }).unwrap_or_default();
            obj.insert(t.name.clone(), serde_json::json!({"dtype": key, "load_f32": a, "decode": b}));
        }
        std::fs::write(&out, serde_json::Value::Object(obj).to_string()).unwrap();
    }
}
