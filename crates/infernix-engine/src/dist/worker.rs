//! `inx worker`: one pipeline stage server (llama.cpp's `rpc-server` role,
//! but a stage holds its own layers and KV cache instead of executing remote
//! ops one by one, so a token costs one round trip per stage, not per op).

use std::net::TcpListener;

use infernix_core::error::{InfernixError, Result};

use super::proto::{self, Kind, Link, LoadShard, NodeInfo, TcpLink};
use crate::llama::LlamaModel;

pub struct WorkerConfig {
    pub listen: String,
    pub token: String,
    pub node: NodeInfo,
    /// Directories searched for a model the head names by file name.
    pub model_dirs: Vec<std::path::PathBuf>,
    pub announce: bool,
}

/// Serve stages forever: one connection = one head = one shard + KV cache.
pub fn serve(cfg: WorkerConfig) -> Result<()> {
    let listener = TcpListener::bind(&cfg.listen)
        .map_err(|e| InfernixError::BackendError(format!("worker bind {}: {e}", cfg.listen)))?;
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(super::node::WORKER_PORT);
    eprintln!("[worker] {} ({} {} / {} threads / {:.1} GB offered / {:.1} GB/s Q4_K / {} kernels{}) listening on {}",
              cfg.node.node_id, cfg.node.os, cfg.node.arch, cfg.node.threads, cfg.node.mem_bytes as f64 / 1e9,
              cfg.node.gemv_gbps, crate::cpu_moe::cpu_kernels_label(),
              if cfg.node.rdma.is_empty() { String::new() } else { format!(" / RDMA devices: {}", cfg.node.rdma.join(",")) },
              cfg.listen);
    if !cfg.node.rdma.is_empty() {
        eprintln!("[worker] RDMA hardware present; activations still use TCP (verbs transport not built yet)");
    }
    if cfg.announce { super::node::announce_forever(cfg.node.clone(), port); }
    let cfg = std::sync::Arc::new(cfg);
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let cfg = cfg.clone();
        std::thread::spawn(move || {
            let mut link = match TcpLink::new(stream) { Ok(l) => l, Err(_) => return };
            let peer = link.peer();
            match session(&cfg, &mut link) {
                Ok(()) => eprintln!("[worker] {peer}: session closed"),
                Err(e) => eprintln!("[worker] {peer}: {e}"),
            }
        });
    }
    Ok(())
}

fn find_model(cfg: &WorkerConfig, name: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(name);
    if p.is_file() { return Some(p.to_path_buf()); }
    let file = p.file_name()?.to_owned();
    for d in &cfg.model_dirs {
        let direct = d.join(&file);
        if direct.is_file() { return Some(direct); }
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let c = e.path().join(&file);
                if c.is_file() { return Some(c); }
            }
        }
    }
    None
}

fn session(cfg: &WorkerConfig, link: &mut TcpLink) -> Result<()> {
    // Handshake: version + shared token, before anything else is accepted.
    let (k, b) = link.recv()?;
    if k != Kind::Hello { return Err(InfernixError::BackendError("expected hello".into())); }
    let hello: serde_json::Value = proto::parse_json(&b)?;
    let ver = hello.get("version").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let tok = hello.get("token").and_then(|v| v.as_str()).unwrap_or("");
    if ver != proto::VERSION || !proto::token_eq(tok, &cfg.token) {
        let _ = proto::send_json(link, Kind::Err, &serde_json::json!({"error": "version or token mismatch"}));
        return Err(InfernixError::BackendError("rejected: version or token mismatch".into()));
    }
    proto::send_json(link, Kind::Hello, &serde_json::json!({"version": proto::VERSION, "node": cfg.node}))?;

    let mut stage: Option<LlamaModel> = None;
    // Recurrent state saved at a prompt boundary (`Snapshot` save/restore).
    let mut snap: Option<Vec<(Vec<f32>, Vec<f32>)>> = None;
    let mut experts: Option<super::experts::ExpertStore> = None;
    loop {
        let (k, b) = match link.recv() { Ok(x) => x, Err(_) => return Ok(()) };
        match k {
            Kind::Load => {
                let req: LoadShard = proto::parse_json(&b)?;
                let r = (|| -> Result<LlamaModel> {
                    let path = find_model(cfg, &req.model).ok_or_else(|| InfernixError::BackendError(
                        format!("model '{}' not found on this node (searched {:?})", req.model, cfg.model_dirs)))?;
                    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    if size != req.file_size {
                        return Err(InfernixError::BackendError(format!(
                            "{} is {size} bytes here, {} on the head: not the same model file", path.display(), req.file_size)));
                    }
                    let gguf = infernix_model::GgufReader::open(&path)?;
                    if gguf.tensors.len() != req.n_tensors {
                        return Err(InfernixError::BackendError("tensor count differs from the head's model".into()));
                    }
                    eprintln!("[worker] loading layers {}..{} of {}", req.lo, req.hi, path.display());
                    LlamaModel::from_gguf_range(&gguf, req.lo, req.hi, false, false, true)
                })();
                match r {
                    Ok(m) => {
                        eprintln!("[worker] stage ready: {:.2} GB of weights", m.weight_bytes() as f64 / 1e9);
                        stage = Some(m);
                        proto::send_json(link, Kind::Ok, &serde_json::json!({}))?;
                    }
                    Err(e) => proto::send_json(link, Kind::Err, &serde_json::json!({"error": e.to_string()}))?,
                }
            }
            Kind::Forward => {
                let (_seq, pos0, n, hidden, rows) = proto::parse_forward(&b)?;
                let Some(m) = stage.as_mut() else {
                    proto::send_json(link, Kind::Err, &serde_json::json!({"error": "no shard loaded"}))?;
                    continue;
                };
                if hidden != m.spec.hidden_size {
                    proto::send_json(link, Kind::Err, &serde_json::json!({"error": "hidden size mismatch"}))?;
                    continue;
                }
                let out = m.run_layers(rows, pos0, n);
                link.send(Kind::Hidden, &proto::f32_bytes(&out))?;
            }
            Kind::LoadExperts => {
                let req: super::experts::LoadExperts = proto::parse_json(&b)?;
                let r = (|| -> Result<super::experts::ExpertStore> {
                    let path = find_model(cfg, &req.model).ok_or_else(|| InfernixError::BackendError(
                        format!("model '{}' not found on this node (searched {:?})", req.model, cfg.model_dirs)))?;
                    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    if size != req.file_size {
                        return Err(InfernixError::BackendError(format!(
                            "{} is {size} bytes here, {} on the head: not the same model file", path.display(), req.file_size)));
                    }
                    let gguf = infernix_model::GgufReader::open(&path)?;
                    if gguf.tensors.len() != req.n_tensors {
                        return Err(InfernixError::BackendError("tensor count differs from the head's model".into()));
                    }
                    let n: usize = req.assignment.iter().map(|(_, e)| e.len()).sum();
                    eprintln!("[worker] loading {n} experts over {} layers of {}", req.assignment.len(), path.display());
                    let st = super::experts::ExpertStore::load(&gguf, &req.assignment)?;
                    eprintln!("[worker] {:.2} GB of experts resident", st.bytes as f64 / 1e9);
                    Ok(st)
                })();
                match r {
                    Ok(st) => { experts = Some(st); proto::send_json(link, Kind::Ok, &serde_json::json!({}))?; }
                    Err(e) => proto::send_json(link, Kind::Err, &serde_json::json!({"error": e.to_string()}))?,
                }
            }
            Kind::Experts => {
                let r = (|| -> Result<Vec<f32>> {
                    let st = experts.as_ref().ok_or_else(|| InfernixError::BackendError("no experts loaded".into()))?;
                    let (layer, items, x) = super::experts::parse_experts(&b)?;
                    st.compute(layer, &x, &items)
                })();
                match r {
                    Ok(out) => link.send(Kind::Hidden, &proto::f32_bytes(&out))?,
                    Err(e) => proto::send_json(link, Kind::Err, &serde_json::json!({"error": e.to_string()}))?,
                }
            }
            Kind::Snapshot => {
                let v: serde_json::Value = proto::parse_json(&b)?;
                let op = v.get("op").and_then(|o| o.as_str()).unwrap_or("");
                match (op, stage.as_mut()) {
                    ("save", Some(m)) => { snap = Some(m.state_snapshot()); proto::send_json(link, Kind::Ok, &serde_json::json!({}))?; }
                    ("restore", Some(m)) => match snap.as_ref() {
                        Some(sv) => { m.state_restore(sv); proto::send_json(link, Kind::Ok, &serde_json::json!({}))?; }
                        None => proto::send_json(link, Kind::Err, &serde_json::json!({"error": "no snapshot"}))?,
                    },
                    _ => proto::send_json(link, Kind::Err, &serde_json::json!({"error": "bad snapshot request"}))?,
                }
            }
            other => {
                proto::send_json(link, Kind::Err, &serde_json::json!({"error": format!("unexpected {other:?}")}))?;
            }
        }
    }
}
