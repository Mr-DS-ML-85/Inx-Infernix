//! Image input (`--mmproj`, llama.cpp's multimodal projector GGUF): the
//! Qwen3-VL / Qwen3.5 vision tower (`clip.projector_type = qwen3vl_merger`,
//! what Unsloth and the Qwen3.5 / 3.8 / Ornith GGUFs ship) on the CPU.
//!
//! Image -> smart resize (sides multiples of patch * merge, 8..4096 merged
//! tokens) -> bicubic -> [-1, 1] -> 16x16 patches (the two temporal patch
//! kernels summed: a still image is both frames) -> + learned positions
//! (bilinear, align-corners, to the patch grid) -> N pre-LN ViT blocks with
//! 2-D RoPE (rows on the first quarter of each head's pairs, columns on the
//! next) and full attention -> post-LN -> 2x2 merge -> GELU MLP to the text
//! model's width. Tokens come out row-major over the merged grid.

use infernix_core::error::{InfernixError, Result};
use infernix_model::GgufReader;

use crate::llama::{load_mat, Mat};

struct Block {
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    qkv: Mat,
    qkv_b: Vec<f32>,
    out: Mat,
    out_b: Vec<f32>,
    up: Mat,
    up_b: Vec<f32>,
    down: Mat,
    down_b: Vec<f32>,
}

/// A loaded vision tower + projector.
pub struct VisionTower {
    d: usize,
    n_head: usize,
    ffn: usize,
    patch: usize,
    merge: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    /// Summed temporal patch kernels, [d, 3 * patch * patch].
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    /// Learned positions, [side * side, d], row-major over the grid.
    pos: Vec<f32>,
    pos_side: usize,
    blocks: Vec<Block>,
    post_ln: (Vec<f32>, Vec<f32>),
    mm0: Mat,
    mm0_b: Vec<f32>,
    mm2: Mat,
    mm2_b: Vec<f32>,
    /// Output width (the text model's hidden size).
    pub proj_dim: usize,
    min_tokens: usize,
    max_tokens: usize,
}

/// An encoded image: `rows * cols` embeddings of `proj_dim`, row-major.
#[derive(Clone)]
pub struct ImageEmbeds {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

fn err(m: String) -> InfernixError { InfernixError::ModelLoadError(m) }

impl VisionTower {
    pub fn load(path: &str) -> Result<Self> {
        let g = GgufReader::open(path)?;
        let ptype = g.get_str("clip.projector_type").unwrap_or("");
        if ptype != "qwen3vl_merger" {
            return Err(err(format!("{path}: projector '{ptype}' is not implemented (supported: qwen3vl_merger)")));
        }
        let u = |k: &str| g.get_usize(k).ok_or_else(|| err(format!("{path}: missing {k}")));
        let d = u("clip.vision.embedding_length")?;
        let n_head = u("clip.vision.attention.head_count")?;
        let ffn = u("clip.vision.feed_forward_length")?;
        let patch = u("clip.vision.patch_size")?;
        let n_layer = u("clip.vision.block_count")?;
        let merge = g.get_usize("clip.vision.spatial_merge_size").unwrap_or(2);
        let eps = g.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let arr3 = |k: &str, dflt: [f32; 3]| -> [f32; 3] {
            match g.metadata.get(k) {
                Some(infernix_model::gguf::MetadataValue::Array(v)) if v.len() == 3 => {
                    let f = |i: usize| v[i].as_f32().unwrap_or(dflt[i]);
                    [f(0), f(1), f(2)]
                }
                _ => dflt,
            }
        };
        if let Some(infernix_model::gguf::MetadataValue::Array(v)) = g.metadata.get("clip.vision.is_deepstack_layers") {
            if v.iter().any(|x| matches!(x, infernix_model::gguf::MetadataValue::Bool(true))) {
                return Err(err(format!("{path}: deepstack vision layers are not implemented")));
            }
        }
        let f32t = |n: &str| g.load_tensor_f32(n);
        let ln = |p: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((f32t(&format!("{p}.weight"))?, f32t(&format!("{p}.bias"))?)) };
        let quant = !infernix_core::env_on("INX_MMPROJ_F32");
        let mut patch_w = f32t("v.patch_embd.weight")?;
        if g.tensors.contains_key("v.patch_embd.weight.1") {
            for (a, b) in patch_w.iter_mut().zip(f32t("v.patch_embd.weight.1")?) { *a += b; }
        }
        let pos = f32t("v.position_embd.weight")?;
        let n_pos = pos.len() / d;
        let pos_side = (n_pos as f64).sqrt() as usize;
        if pos_side * pos_side != n_pos {
            return Err(err(format!("{path}: {n_pos} learned positions are not a square grid")));
        }
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = format!("v.blk.{il}");
            blocks.push(Block {
                ln1: ln(&format!("{p}.ln1"))?,
                ln2: ln(&format!("{p}.ln2"))?,
                qkv: load_mat(&g, &format!("{p}.attn_qkv.weight"), quant)?,
                qkv_b: f32t(&format!("{p}.attn_qkv.bias"))?,
                out: load_mat(&g, &format!("{p}.attn_out.weight"), quant)?,
                out_b: f32t(&format!("{p}.attn_out.bias"))?,
                up: load_mat(&g, &format!("{p}.ffn_up.weight"), quant)?,
                up_b: f32t(&format!("{p}.ffn_up.bias"))?,
                down: load_mat(&g, &format!("{p}.ffn_down.weight"), quant)?,
                down_b: f32t(&format!("{p}.ffn_down.bias"))?,
            });
        }
        let mm2_b = f32t("mm.2.bias")?;
        let proj_dim = mm2_b.len();
        // llama.cpp's Qwen-VL limits: 8 .. 4096 merged tokens per image.
        let env = |k: &str, dflt: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(dflt);
        Ok(VisionTower {
            d, n_head, ffn, patch, merge, eps,
            mean: arr3("clip.vision.image_mean", [0.5; 3]),
            std: arr3("clip.vision.image_std", [0.5; 3]),
            patch_b: f32t("v.patch_embd.bias")?,
            patch_w, pos, pos_side, blocks,
            post_ln: ln("v.post_ln")?,
            mm0: load_mat(&g, "mm.0.weight", quant)?,
            mm0_b: f32t("mm.0.bias")?,
            mm2: load_mat(&g, "mm.2.weight", quant)?,
            mm2_b, proj_dim,
            min_tokens: env("INX_IMAGE_MIN_TOKENS", 8),
            max_tokens: env("INX_IMAGE_MAX_TOKENS", 4096),
        })
    }

    /// Qwen's smart resize (transformers): each side rounded to a multiple of
    /// `factor`, then scaled to keep the pixel count within the token limits.
    fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let f = (self.patch * self.merge) as f64;
        let area = (self.patch * self.merge * self.patch * self.merge) as f64;
        let (min_px, max_px) = (self.min_tokens as f64 * area, self.max_tokens as f64 * area);
        let (w, h) = (w as f64, h as f64);
        // Python round(): half to even.
        let rnd = |x: f64| { let r = x.round(); if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - 1.0 } else { r } };
        let mut hb = rnd(h / f) * f;
        let mut wb = rnd(w / f) * f;
        if hb * wb > max_px {
            let beta = (h * w / max_px).sqrt();
            hb = (h / beta / f).floor() * f;
            wb = (w / beta / f).floor() * f;
        } else if hb * wb < min_px {
            let beta = (min_px / (h * w)).sqrt();
            hb = (h * beta / f).ceil() * f;
            wb = (w * beta / f).ceil() * f;
        }
        (wb.max(f) as usize, hb.max(f) as usize)
    }

    /// Load `--mmproj` (`INX_MMPROJ`) and encode the image file `path`.
    pub fn encode_file_with_env_mmproj(path: &str) -> Result<ImageEmbeds> {
        let mm = std::env::var("INX_MMPROJ").map_err(|_| InfernixError::InvalidRequest("--image needs --mmproj <projector.gguf>".into()))?;
        let t = std::time::Instant::now();
        let v = Self::load(&mm)?;
        let bytes = std::fs::read(path).map_err(|e| InfernixError::InvalidRequest(format!("--image {path}: {e}")))?;
        let e = v.encode_bytes(&bytes)?;
        eprintln!("[image] {path}: {}x{} = {} tokens, encoded in {:.1}s", e.rows, e.cols, e.rows * e.cols, t.elapsed().as_secs_f64());
        Ok(e)
    }

    /// Decode an image file's bytes and encode it.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<ImageEmbeds> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| InfernixError::InvalidRequest(format!("cannot decode image: {e}")))?
            .to_rgb8();
        let (w, h) = self.target_size(img.width() as usize, img.height() as usize);
        let img = image::imageops::resize(&img, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
        // Planar, normalised.
        let mut px = vec![0f32; 3 * w * h];
        for (x, y, p) in img.enumerate_pixels() {
            for c in 0..3 {
                px[c * w * h + y as usize * w + x as usize] = (p[c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        Ok(crate::cpu_moe::in_pool(|| self.encode_pixels(&px, w, h)))
    }

    fn encode_pixels(&self, px: &[f32], w: usize, h: usize) -> ImageEmbeds {
        let (d, p, m) = (self.d, self.patch, self.merge);
        let (gw, gh) = (w / p, h / p);
        let n = gw * gh;
        // Merge order: 2x2 groups row-major over the merged grid, each group
        // row-major inside. Patch (y, x) -> token index.
        let tok = |y: usize, x: usize| (((y / m) * (gw / m) + x / m) * m + y % m) * m + x % m;
        let kd = 3 * p * p;
        let mut patches = vec![0f32; n * kd];
        for y in 0..gh {
            for x in 0..gw {
                let t = tok(y, x);
                for c in 0..3 {
                    for ky in 0..p {
                        let src = &px[c * w * h + (y * p + ky) * w + x * p..][..p];
                        patches[t * kd + c * p * p + ky * p..][..p].copy_from_slice(src);
                    }
                }
            }
        }
        let prof = infernix_core::env_on("INX_PROF");
        let t0 = std::time::Instant::now();
        // Conv as a GEMM over the patch vectors.
        let mut hs = infernix_tensor::ops::matmul_transb(&patches, &self.patch_w, n, kd, d).as_slice().to_vec();
        let t_patch = t0.elapsed();
        let pos = self.positions(gw, gh);
        for y in 0..gh {
            for x in 0..gw {
                let t = tok(y, x);
                let row = &mut hs[t * d..(t + 1) * d];
                for j in 0..d { row[j] += self.patch_b[j] + pos[(y * gw + x) * d + j]; }
            }
        }
        // (row, col) of each token for the 2-D RoPE.
        let mut yx = vec![(0usize, 0usize); n];
        for y in 0..gh { for x in 0..gw { yx[tok(y, x)] = (y, x); } }
        let t1 = std::time::Instant::now();
        let mut t_attn = 0f64;
        for b in &self.blocks { t_attn += self.block(b, &mut hs, &yx); }
        let t_blocks = t1.elapsed();
        let t2 = std::time::Instant::now();
        layer_norm(&mut hs, &self.post_ln.0, &self.post_ln.1, self.eps);
        // 2x2 merge: m*m consecutive tokens form one row of m*m*d.
        let nm = n / (m * m);
        let x = self.mm0.mm(&hs, nm, d * m * m, self.mm0_b.len()).as_slice().to_vec();
        let mut x = add_bias(x, &self.mm0_b);
        gelu(&mut x);
        let out = self.mm2.mm(&x, nm, self.mm0_b.len(), self.proj_dim).as_slice().to_vec();
        if prof {
            eprintln!("[prof] vision {n} patches: patch embed {:.0} ms | {} blocks {:.0} ms (attention {:.0} ms) | merger {:.0} ms",
                      t_patch.as_secs_f64() * 1e3, self.blocks.len(), t_blocks.as_secs_f64() * 1e3, t_attn * 1e3,
                      t2.elapsed().as_secs_f64() * 1e3);
        }
        ImageEmbeds { rows: gh / m, cols: gw / m, data: add_bias(out, &self.mm2_b) }
    }

    /// Learned positions resized (bilinear, align corners) to a gw x gh grid.
    fn positions(&self, gw: usize, gh: usize) -> Vec<f32> {
        let (d, s) = (self.d, self.pos_side);
        if gw == s && gh == s { return self.pos.clone(); }
        let mut out = vec![0f32; gw * gh * d];
        let map = |i: usize, n: usize| if n > 1 { i as f32 * (s - 1) as f32 / (n - 1) as f32 } else { 0.0 };
        for y in 0..gh {
            let fy = map(y, gh);
            let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
            let y1 = (y0 + 1).min(s - 1);
            for x in 0..gw {
                let fx = map(x, gw);
                let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
                let x1 = (x0 + 1).min(s - 1);
                let at = |yy: usize, xx: usize| &self.pos[(yy * s + xx) * d..(yy * s + xx + 1) * d];
                let (a, b, c, e) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
                let o = &mut out[(y * gw + x) * d..(y * gw + x + 1) * d];
                for j in 0..d {
                    o[j] = (a[j] * (1.0 - tx) + b[j] * tx) * (1.0 - ty) + (c[j] * (1.0 - tx) + e[j] * tx) * ty;
                }
            }
        }
        out
    }

    /// One ViT block in place; returns the seconds spent in attention.
    fn block(&self, b: &Block, hs: &mut [f32], yx: &[(usize, usize)]) -> f64 {
        let (d, nh) = (self.d, self.n_head);
        let hd = d / nh;
        let n = hs.len() / d;
        let mut x = hs.to_vec();
        layer_norm(&mut x, &b.ln1.0, &b.ln1.1, self.eps);
        let qkv = add_bias(b.qkv.mm(&x, n, d, 3 * d).as_slice().to_vec(), &b.qkv_b);
        let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
        for t in 0..n {
            let r = &qkv[t * 3 * d..(t + 1) * 3 * d];
            q[t * d..(t + 1) * d].copy_from_slice(&r[..d]);
            k[t * d..(t + 1) * d].copy_from_slice(&r[d..2 * d]);
            v[t * d..(t + 1) * d].copy_from_slice(&r[2 * d..]);
        }
        // 2-D RoPE: pairs (j, j + hd/2); the first hd/4 pairs turn with the
        // row, the next hd/4 with the column, each section from frequency 0.
        let half = hd / 2;
        let quarter = hd / 4;
        let base = 10000f32.powf(-2.0 / half as f32);
        for (t, &(py, px)) in yx.iter().enumerate() {
            for j in 0..half {
                let (p, e) = if j < quarter { (py, j) } else { (px, j - quarter) };
                let (sn, cs) = (p as f32 * base.powi(e as i32)).sin_cos();
                for buf in [&mut q, &mut k] {
                    for hh in 0..nh {
                        let o = t * d + hh * hd;
                        let (a0, a1) = (buf[o + j], buf[o + j + half]);
                        buf[o + j] = a0 * cs - a1 * sn;
                        buf[o + j + half] = a0 * sn + a1 * cs;
                    }
                }
            }
        }
        let ta = std::time::Instant::now();
        let att = full_attention(&q, &k, &v, n, nh, hd);
        let t_att = ta.elapsed().as_secs_f64();
        let o = add_bias(b.out.mm(&att, n, d, d).as_slice().to_vec(), &b.out_b);
        for (h, a) in hs.iter_mut().zip(&o) { *h += a; }
        let mut x = hs.to_vec();
        layer_norm(&mut x, &b.ln2.0, &b.ln2.1, self.eps);
        let mut u = add_bias(b.up.mm(&x, n, d, self.ffn).as_slice().to_vec(), &b.up_b);
        gelu(&mut u);
        let f = add_bias(b.down.mm(&u, n, self.ffn, d).as_slice().to_vec(), &b.down_b);
        for (h, a) in hs.iter_mut().zip(&f) { *h += a; }
        t_att
    }
}

fn add_bias(mut x: Vec<f32>, b: &[f32]) -> Vec<f32> {
    for row in x.chunks_mut(b.len()) { for (a, c) in row.iter_mut().zip(b) { *a += c; } }
    x
}

fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let d = w.len();
    for row in x.chunks_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let r = 1.0 / (var + eps).sqrt();
        for ((v, g), c) in row.iter_mut().zip(w).zip(b) { *v = (*v - mean) * r * g + c; }
    }
}

/// GELU, tanh approximation (ggml_gelu).
fn gelu(x: &mut [f32]) {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    for v in x.iter_mut() { *v = 0.5 * *v * (1.0 + (C * (*v + 0.044715 * *v * *v * *v)).tanh()); }
}

/// Bidirectional softmax attention, all `n` tokens to all, per head.
fn full_attention(q: &[f32], k: &[f32], v: &[f32], n: usize, nh: usize, hd: usize) -> Vec<f32> {
    let d = nh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; n * d];
    let op = out.as_mut_ptr() as usize;
    crate::cpu_moe::par_for(n * nh, |th| {
        let (t, h) = (th / nh, th % nh);
        let qh = &q[t * d + h * hd..][..hd];
        let mut s = vec![0f32; n];
        let mut mx = f32::NEG_INFINITY;
        for (j, sj) in s.iter_mut().enumerate() {
            *sj = qh.iter().zip(&k[j * d + h * hd..][..hd]).map(|(a, b)| a * b).sum::<f32>() * scale;
            mx = mx.max(*sj);
        }
        let mut z = 0f32;
        for sj in s.iter_mut() { *sj = (*sj - mx).exp(); z += *sj; }
        // SAFETY: each (t, h) output slice belongs to one task.
        let o = unsafe { std::slice::from_raw_parts_mut((op as *mut f32).add(t * d + h * hd), hd) };
        for (j, &w) in s.iter().enumerate() {
            let w = w / z;
            for (a, b) in o.iter_mut().zip(&v[j * d + h * hd..][..hd]) { *a += w * b; }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    /// `INX_TEST_MMPROJ=<mmproj.gguf> INX_TEST_IMAGE=<jpg> cargo test --release
    /// -p infernix-engine --lib vision_encode -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn vision_encode() {
        let t = std::time::Instant::now();
        let v = super::VisionTower::load(&std::env::var("INX_TEST_MMPROJ").unwrap()).unwrap();
        let load = t.elapsed();
        let img = std::fs::read(std::env::var("INX_TEST_IMAGE").unwrap()).unwrap();
        let t = std::time::Instant::now();
        let e = v.encode_bytes(&img).unwrap();
        let n = e.rows * e.cols;
        let mean = e.data.iter().sum::<f32>() / e.data.len() as f32;
        let rms = (e.data.iter().map(|x| x * x).sum::<f32>() / e.data.len() as f32).sqrt();
        eprintln!("load {:.1}s, encode {:.2}s: {}x{} = {n} tokens x {}, mean {mean:.4} rms {rms:.4}, first {:?}",
                  load.as_secs_f64(), t.elapsed().as_secs_f64(), e.rows, e.cols, v.proj_dim, &e.data[..4]);
        assert!(e.data.iter().all(|x| x.is_finite()));
    }
}

/// The `--mmproj` tower (`INX_MMPROJ`), loaded on first use and shared.
pub fn tower() -> Result<&'static VisionTower> {
    static T: std::sync::OnceLock<std::result::Result<VisionTower, String>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mm = std::env::var("INX_MMPROJ").map_err(|_| "this server has no vision tower: start it with --mmproj <projector.gguf>".to_string())?;
        VisionTower::load(&mm).map_err(|e| e.to_string())
    }).as_ref().map_err(|e| InfernixError::InvalidRequest(e.clone()))
}

/// Encode `images` (encoded files, in prompt order) and expand each
/// `<|image_pad|>` of `ids` into that image's rows. Returns (first row,
/// embeddings) per image for the session's `set_image`.
pub fn attach(ids: &mut Vec<u32>, pad: Option<u32>, images: &[Vec<u8>]) -> Result<Vec<(usize, ImageEmbeds)>> {
    if images.is_empty() { return Ok(Vec::new()); }
    let pad = pad.ok_or_else(|| InfernixError::InvalidRequest("this model's tokenizer has no <|image_pad|> token".into()))?;
    let n_pads = ids.iter().filter(|&&t| t == pad).count();
    if n_pads != images.len() {
        return Err(InfernixError::InvalidRequest(format!(
            "{} images but {n_pads} image slots in the rendered prompt", images.len())));
    }
    let v = tower()?;
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        let e = v.encode_bytes(img)?;
        let at = expand_image_pad(ids, pad, &e).expect("counted above");
        out.push((at, e));
    }
    Ok(out)
}

/// Expand the image placeholder token `pad` in `ids` into one row per image
/// token (ids from `cpu_session::image_token_ids`); the row it starts at.
pub fn expand_image_pad(ids: &mut Vec<u32>, pad: u32, e: &ImageEmbeds) -> Option<usize> {
    let at = ids.iter().position(|&t| t == pad)?;
    ids.splice(at..at + 1, crate::cpu_session::image_token_ids(e));
    Some(at)
}
