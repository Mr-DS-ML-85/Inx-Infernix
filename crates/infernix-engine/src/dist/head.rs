//! Head node of the distributed pipeline: token embedding, its own share of
//! the layers, the remote stages in ring order, then the final norm + LM head
//! and sampling.

use std::time::Instant;

use infernix_core::error::{InfernixError, Result};

use super::proto::{self, Kind, Link, LoadShard, NodeInfo, TcpLink};
use crate::llama::LlamaModel;

pub struct RemoteStage {
    pub addr: String,
    pub node: NodeInfo,
    pub lo: usize,
    pub hi: usize,
    link: TcpLink,
}

pub struct DistModel {
    /// Embedding + LM head + layers `[0, local_hi)`.
    pub local: LlamaModel,
    pub stages: Vec<RemoteStage>,
    pub n_layers: usize,
    /// Wall time spent waiting on remote stages (network + their compute).
    pub remote_secs: f64,
}

fn be(s: String) -> InfernixError { InfernixError::BackendError(s) }

impl DistModel {
    /// Connect to `peers`, partition the layers by memory (exo ring), load the
    /// head's own share and tell every worker which blocks to hold.
    pub fn build(model_path: &std::path::Path, peers: &[String], token: &str,
                 head: &NodeInfo) -> Result<Self> {
        let gguf = infernix_model::GgufReader::open(model_path)?;
        let n_layers = LlamaModel::gguf_layer_count(&gguf);
        let file_size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);

        let mut links: Vec<(String, NodeInfo, TcpLink)> = Vec::new();
        for addr in peers {
            let mut l = TcpLink::connect(addr)?;
            proto::send_json(&mut l, Kind::Hello, &serde_json::json!({"version": proto::VERSION, "token": token}))?;
            let (k, b) = l.recv()?;
            if k != Kind::Hello {
                let msg: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                return Err(be(format!("{addr} refused the handshake: {}", msg.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
            }
            let v: serde_json::Value = proto::parse_json(&b)?;
            let node: NodeInfo = serde_json::from_value(v.get("node").cloned().unwrap_or_default())
                .map_err(|e| be(format!("{addr}: bad node info: {e}")))?;
            links.push((addr.clone(), node, l));
        }

        let mut mem = vec![head.mem_bytes];
        mem.extend(links.iter().map(|(_, n, _)| n.mem_bytes));
        let parts = super::node::partition(n_layers, &mem);
        let (h_lo, h_hi) = parts[0];
        eprintln!("[dist] {n_layers} layers over {} node(s), memory-weighted ring:", parts.len());
        eprintln!("[dist]   head ({}, {:.1} GB): layers {h_lo}..{h_hi}", head.node_id, head.mem_bytes as f64 / 1e9);

        let name = model_path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let mut stages = Vec::new();
        for ((addr, node, mut link), &(lo, hi)) in links.into_iter().zip(parts[1..].iter()) {
            eprintln!("[dist]   {addr} ({} {}, {:.1} GB): layers {lo}..{hi}", node.node_id, node.os, node.mem_bytes as f64 / 1e9);
            proto::send_json(&mut link, Kind::Load, &LoadShard {
                model: name.clone(), file_size, n_tensors: gguf.tensors.len(), lo, hi })?;
            stages.push(RemoteStage { addr, node, lo, hi, link });
        }
        // Load the head's share while the workers load theirs.
        let local = LlamaModel::from_gguf_range(&gguf, h_lo, h_hi, true, true)?;
        for s in stages.iter_mut() {
            let (k, b) = s.link.recv()?;
            if k != Kind::Ok {
                let msg: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                return Err(be(format!("{} could not load its shard: {}", s.addr,
                                      msg.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
            }
        }
        Ok(DistModel { local, stages, n_layers, remote_secs: 0.0 })
    }

    /// Logits for the last of `ids`, which occupy positions `pos0..`.
    pub fn forward(&mut self, ids: &[u32], pos0: usize) -> Result<Vec<f32>> {
        let n = ids.len();
        let hidden = self.local.spec.hidden_size;
        let h = self.local.embed(ids);
        let mut h = self.local.run_layers(h, pos0, n);
        for s in self.stages.iter_mut() {
            let t = Instant::now();
            s.link.send(Kind::Forward, &proto::forward_frame(0, pos0, n, hidden, &h))?;
            let (k, b) = s.link.recv()?;
            if k != Kind::Hidden {
                let msg: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                return Err(be(format!("{}: {}", s.addr, msg.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
            }
            h = proto::f32s(&b);
            self.remote_secs += t.elapsed().as_secs_f64();
        }
        Ok(self.local.head_logits(&h, n))
    }
}
