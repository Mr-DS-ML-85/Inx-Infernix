//! Expert parallelism over the network: a worker holds a share of a MoE
//! model's routed experts (their GGUF bytes, still quantized) and computes
//! `sum_k w_k * expert_k(x)` for one activation row on request.
//!
//! This is `--defer-misses` with the host replaced by another machine: the
//! CUDA head keeps the trunk and its VRAM hot-expert cache, and a miss on an
//! expert some worker owns costs one 8 KB activation out and one 8 KB result
//! back instead of 2 MB of weights. Total expert capacity is the RAM of every
//! node in the ring, which is what lets a model larger than the head's RAM run.

use std::collections::HashMap;

use infernix_core::error::{InfernixError, Result};

use crate::cpu_moe::{self, CpuQuantFormat, QK_K, Q8_K_BYTES};

fn be(s: String) -> InfernixError { InfernixError::BackendError(s) }

/// One role (gate / up / down) of one layer: the owned experts' byte slices.
struct Role {
    fmt: CpuQuantFormat,
    /// Input width (columns) and output width (rows) of one expert matrix.
    cols: usize,
    rows: usize,
    data: HashMap<usize, Vec<u8>>,
}

struct LayerExperts { gate: Role, up: Role, down: Role }

#[derive(Default)]
pub struct ExpertStore {
    layers: HashMap<usize, LayerExperts>,
    pub bytes: usize,
}

/// The CPU kernel family for a GGUF dtype.
pub fn cpu_fmt(d: infernix_core::DType) -> Option<CpuQuantFormat> {
    use infernix_tensor::ggml_quant::QFmt;
    match QFmt::from_dtype(d)? {
        QFmt::Q4_K => Some(CpuQuantFormat::Q4K),
        QFmt::Q6_K => Some(CpuQuantFormat::Q6K),
        QFmt::F32 => None,
        q => Some(CpuQuantFormat::Gq(q)),
    }
}

/// GGUF names of a layer's routed expert tensors.
pub fn expert_tensor_names(layer: usize) -> [String; 3] {
    [format!("blk.{layer}.ffn_gate_exps.weight"),
     format!("blk.{layer}.ffn_up_exps.weight"),
     format!("blk.{layer}.ffn_down_exps.weight")]
}

impl ExpertStore {
    /// Copy experts `assignment[i].1` of layer `assignment[i].0` out of `gguf`.
    pub fn load(gguf: &infernix_model::GgufReader, assignment: &[(usize, Vec<usize>)]) -> Result<Self> {
        let mut st = ExpertStore::default();
        for (layer, experts) in assignment {
            if experts.is_empty() { continue; }
            let names = expert_tensor_names(*layer);
            let mut roles = Vec::with_capacity(3);
            for name in &names {
                let info = gguf.tensors.get(name).ok_or_else(|| be(format!("{name}: not in this GGUF")))?;
                if info.shape.len() != 3 { return Err(be(format!("{name}: not a 3D expert tensor"))); }
                let (cols, rows, ne) = (info.shape[0], info.shape[1], info.shape[2]);
                let fmt = cpu_fmt(info.dtype).ok_or_else(|| be(format!("{name}: {:?} has no CPU expert kernel", info.dtype)))?;
                if cols % QK_K != 0 { return Err(be(format!("{name}: {cols} columns, not a multiple of {QK_K}"))); }
                let all = gguf.tensor_bytes(name)?;
                let stride = all.len() / ne;
                let mut data = HashMap::new();
                for &e in experts {
                    if e >= ne { return Err(be(format!("{name}: expert {e} out of {ne}"))); }
                    let v = all[e * stride..(e + 1) * stride].to_vec();
                    st.bytes += v.len();
                    data.insert(e, v);
                }
                roles.push(Role { fmt, cols, rows, data });
            }
            let down = roles.pop().unwrap();
            let up = roles.pop().unwrap();
            let gate = roles.pop().unwrap();
            if gate.rows != up.rows || down.cols != gate.rows || down.rows != gate.cols {
                return Err(be(format!("layer {layer}: inconsistent expert shapes")));
            }
            st.layers.insert(*layer, LayerExperts { gate, up, down });
        }
        Ok(st)
    }

    /// `sum_i items[i].1 * expert_{items[i].0}(x)` for layer `layer`.
    pub fn compute(&self, layer: usize, x: &[f32], items: &[(usize, f32)]) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let l = self.layers.get(&layer).ok_or_else(|| be(format!("layer {layer}: no experts held here")))?;
        let (cols, ffn, hd) = (l.gate.cols, l.gate.rows, l.down.rows);
        if x.len() != cols { return Err(be(format!("activation width {} != {cols}", x.len()))); }
        let mut xq = vec![0u8; (cols / QK_K) * Q8_K_BYTES];
        cpu_moe::quantize_row_q8_k(x, &mut xq);
        let outs: Vec<Result<Vec<f32>>> = items.par_iter().map(|&(e, _)| {
            fn get<'a>(r: &'a Role, layer: usize, e: usize) -> Result<&'a Vec<u8>> {
                r.data.get(&e).ok_or_else(|| be(format!("layer {layer}: expert {e} not held here")))
            }
            let (g, u, d) = (get(&l.gate, layer, e)?, get(&l.up, layer, e)?, get(&l.down, layer, e)?);
            let mut out = vec![0f32; hd];
            cpu_moe::cpu_expert_chain(l.gate.fmt, l.up.fmt, l.down.fmt, g, u, d, &xq, cols, ffn, hd, &mut out);
            Ok(out)
        }).collect();
        let mut acc = vec![0f32; hd];
        for ((_, w), o) in items.iter().zip(outs) {
            for (a, v) in acc.iter_mut().zip(o?) { *a += w * v; }
        }
        Ok(acc)
    }
}

/// head -> worker: hold these experts of `model`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LoadExperts {
    pub model: String,
    pub file_size: u64,
    pub n_tensors: usize,
    /// (layer, expert ids) pairs.
    pub assignment: Vec<(usize, Vec<usize>)>,
}

/// Encode an expert request: `layer u32 | n u32 | (expert u32, weight f32) x n | f32 x[..]`.
pub fn experts_frame(layer: usize, items: &[(usize, f32)], x: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + items.len() * 8 + x.len() * 4);
    b.extend_from_slice(&(layer as u32).to_le_bytes());
    b.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for &(e, w) in items {
        b.extend_from_slice(&(e as u32).to_le_bytes());
        b.extend_from_slice(&w.to_le_bytes());
    }
    for v in x { b.extend_from_slice(&v.to_le_bytes()); }
    b
}

pub fn parse_experts(b: &[u8]) -> Result<(usize, Vec<(usize, f32)>, Vec<f32>)> {
    if b.len() < 8 { return Err(be("short experts frame".into())); }
    let layer = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let head = 8 + n * 8;
    if b.len() < head { return Err(be("short experts frame".into())); }
    let items = (0..n).map(|i| {
        let o = 8 + i * 8;
        (u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize,
         f32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()))
    }).collect();
    Ok((layer, items, super::proto::f32s(&b[head..])))
}
