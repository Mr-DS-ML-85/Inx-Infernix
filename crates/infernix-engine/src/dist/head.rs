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
    load: LoadShard,
}

pub struct DistModel {
    /// Embedding + LM head + layers `[0, local_hi)`.
    pub local: LlamaModel,
    pub stages: Vec<RemoteStage>,
    pub n_layers: usize,
    /// Wall time spent waiting on remote stages (network + their compute).
    pub remote_secs: f64,
    /// Every token the ring has processed, in position order: after a worker
    /// reconnects (its KV cache is gone) the ring re-prefills from these.
    history: Vec<u32>,
    token: String,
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
            let load = LoadShard { model: name.clone(), file_size, n_tensors: gguf.tensors.len(), lo, hi };
            proto::send_json(&mut link, Kind::Load, &load)?;
            stages.push(RemoteStage { addr, node, lo, hi, link, load });
        }
        // Load the head's share while the workers load theirs.
        let local = LlamaModel::from_gguf_range(&gguf, h_lo, h_hi, true, true, true)?;
        for s in stages.iter_mut() {
            let (k, b) = s.link.recv()?;
            if k != Kind::Ok {
                let msg: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                return Err(be(format!("{} could not load its shard: {}", s.addr,
                                      msg.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
            }
        }
        Ok(DistModel { local, stages, n_layers, remote_secs: 0.0, history: Vec::new(), token: token.to_string() })
    }

    /// Logits for the last of `ids`, which occupy positions `pos0..`. A stage
    /// that drops is reconnected (handshake + reload, with backoff) and the
    /// whole history is re-prefilled through the ring, so a worker on flaky
    /// Wi-Fi costs a stall, not the conversation.
    pub fn forward(&mut self, ids: &[u32], pos0: usize) -> Result<Vec<f32>> {
        self.history.truncate(pos0);
        self.history.extend_from_slice(ids);
        match self.forward_once(ids, pos0) {
            Ok(l) => Ok(l),
            Err((Some(i), e)) => {
                eprintln!("[dist] stage {} lost ({e}); reconnecting", self.stages[i].addr);
                self.reconnect(i)?;
                let all = self.history.clone();
                self.forward_once(&all, 0).map_err(|(_, e)| e)
            }
            Err((None, e)) => Err(e),
        }
    }

    fn reconnect(&mut self, i: usize) -> Result<()> {
        let s = &mut self.stages[i];
        let mut last = String::new();
        for attempt in 0..10u64 {
            if attempt > 0 { std::thread::sleep(std::time::Duration::from_millis(500 * attempt)); }
            let r = (|| -> Result<TcpLink> {
                let mut l = TcpLink::connect(&s.addr)?;
                proto::send_json(&mut l, Kind::Hello, &serde_json::json!({"version": proto::VERSION, "token": self.token}))?;
                let (k, _) = l.recv()?;
                if k != Kind::Hello { return Err(be("handshake refused".into())); }
                proto::send_json(&mut l, Kind::Load, &s.load)?;
                let (k, b) = l.recv()?;
                if k != Kind::Ok {
                    let v: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                    return Err(be(v.get("error").and_then(|e| e.as_str()).unwrap_or("?").to_string()));
                }
                Ok(l)
            })();
            match r {
                Ok(l) => { s.link = l; eprintln!("[dist] {} reconnected", s.addr); return Ok(()); }
                Err(e) => last = e.to_string(),
            }
        }
        Err(be(format!("{}: could not reconnect: {last}", s.addr)))
    }

    /// One pass through the ring; on failure, which stage failed (None = local).
    fn forward_once(&mut self, ids: &[u32], pos0: usize) -> std::result::Result<Vec<f32>, (Option<usize>, InfernixError)> {
        let n = ids.len();
        let hidden = self.local.spec.hidden_size;
        let h = self.local.embed(ids);
        let mut h = self.local.run_layers(h, pos0, n);
        for (i, s) in self.stages.iter_mut().enumerate() {
            let t = Instant::now();
            s.link.send(Kind::Forward, &proto::forward_frame(0, pos0, n, hidden, &h)).map_err(|e| (Some(i), e))?;
            let (k, b) = s.link.recv().map_err(|e| (Some(i), e))?;
            if k != Kind::Hidden {
                let msg: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
                return Err((None, be(format!("{}: {}", s.addr, msg.get("error").and_then(|e| e.as_str()).unwrap_or("?")))));
            }
            h = proto::f32s(&b);
            self.remote_secs += t.elapsed().as_secs_f64();
        }
        Ok(self.local.head_logits(&h, n))
    }
}
