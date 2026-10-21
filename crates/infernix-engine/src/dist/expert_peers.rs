//! Head side of network expert parallelism: which node owns each routed
//! expert, and the request/response calls the MoE decode path makes.
//!
//! Configured once per process from `--expert-peers host:port,...` (env
//! `INX_EXPERT_PEERS`) and `--dist-token` (`INX_DIST_TOKEN`); the CUDA loader
//! calls [`init`] after the routed experts are known.

use std::sync::{Mutex, OnceLock};

use infernix_core::error::{InfernixError, Result};

use super::experts::LoadExperts;
use super::proto::{self, Kind, Link, TcpLink};

fn be(s: String) -> InfernixError { InfernixError::BackendError(s) }

/// Connect + version/token handshake; returns the link and the node's info.
fn handshake(addr: &str, token: &str) -> Result<(TcpLink, super::proto::NodeInfo)> {
    let mut l = TcpLink::connect(addr)?;
    proto::send_json(&mut l, Kind::Hello, &serde_json::json!({"version": proto::VERSION, "token": token}))?;
    let (k, b) = l.recv()?;
    let v: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
    if k != Kind::Hello {
        return Err(be(format!("{addr} refused the handshake: {}", v.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
    }
    let node = serde_json::from_value(v.get("node").cloned().unwrap_or_default())
        .map_err(|e| be(format!("{addr}: bad node info: {e}")))?;
    Ok((l, node))
}

/// Send `load` and wait for the worker to have the experts resident.
fn load_experts(l: &mut TcpLink, addr: &str, load: &LoadExperts) -> Result<()> {
    proto::send_json(l, Kind::LoadExperts, load)?;
    let (k, b) = l.recv()?;
    if k != Kind::Ok {
        let v: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
        return Err(be(format!("{addr} could not load its experts: {}", v.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
    }
    Ok(())
}

/// One expert worker: its link (None after a failure until reconnected), what
/// it was told to load, and the last request (replayed after a reconnect).
struct Conn {
    link: Option<TcpLink>,
    load: LoadExperts,
    last: Vec<u8>,
}

pub struct ExpertPeers {
    pub addrs: Vec<String>,
    links: Vec<Mutex<Conn>>,
    token: String,
    /// `owner[layer * n_expert + e]`: 0 = this host, `i` = `links[i - 1]`.
    owner: Vec<u8>,
    n_expert: usize,
    /// Experts per node (head first), for the load report.
    pub counts: Vec<usize>,
}

static PEERS: OnceLock<Option<ExpertPeers>> = OnceLock::new();

/// The process-wide expert ring, if `--expert-peers` configured one.
pub fn get() -> Option<&'static ExpertPeers> {
    PEERS.get().and_then(|p| p.as_ref())
}

/// Whether `--expert-peers` was given (checked before the cache is sized:
/// remote-owned misses must be deferred, never promoted).
pub fn requested() -> bool {
    std::env::var("INX_EXPERT_PEERS").map(|v| !v.trim().is_empty()).unwrap_or(false)
}

/// Connect to the expert workers and hand each a memory-weighted share of
/// every MoE layer's experts. Idempotent; an error is fatal to the load (a
/// half-configured ring would silently compute on the wrong node set).
pub fn init(model_path: &str, moe_layers: &[usize], n_layers: usize, n_expert: usize) -> Result<()> {
    if PEERS.get().is_some() || !requested() { return Ok(()); }
    let peers: Vec<String> = std::env::var("INX_EXPERT_PEERS").unwrap_or_default()
        .split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let token = std::env::var("INX_DIST_TOKEN").ok().filter(|t| !t.is_empty())
        .ok_or_else(|| be("--expert-peers needs --dist-token (or INX_DIST_TOKEN)".into()))?;
    let head_mem = super::node::available_mem_bytes(
        std::env::var("INX_DIST_MEM_GB").ok().and_then(|v| v.parse::<f64>().ok()));

    let mut links = Vec::new();
    let mut mem = vec![head_mem];
    for addr in &peers {
        let (l, node) = handshake(addr, &token)?;
        mem.push(node.mem_bytes);
        eprintln!("[expert-peers] {addr}: {} {} {}, {:.1} GB offered", node.node_id, node.os, node.arch, node.mem_bytes as f64 / 1e9);
        links.push(l);
    }

    // Each MoE layer's experts split by memory, contiguous per node (exo's rule
    // applied to experts instead of layers).
    let ranges = super::node::partition(n_expert, &mem);
    let mut owner = vec![0u8; n_layers * n_expert];
    let mut counts = vec![0usize; mem.len()];
    let mut assign: Vec<Vec<(usize, Vec<usize>)>> = vec![Vec::new(); links.len()];
    for &l in moe_layers {
        for (node, &(lo, hi)) in ranges.iter().enumerate() {
            for e in lo..hi { owner[l * n_expert + e] = node as u8; }
            counts[node] += hi - lo;
            if node > 0 { assign[node - 1].push((l, (lo..hi).collect())); }
        }
    }
    let file_size = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let name = std::path::Path::new(model_path).file_name()
        .map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let n_tensors = infernix_model::GgufReader::open(model_path)?.tensors.len();
    let loads: Vec<LoadExperts> = assign.into_iter().map(|a| LoadExperts {
        model: name.clone(), file_size, n_tensors, assignment: a }).collect();
    // All workers load in parallel: send every request, then collect.
    for (l, ld) in links.iter_mut().zip(&loads) { proto::send_json(l, Kind::LoadExperts, ld)?; }
    for (l, addr) in links.iter_mut().zip(&peers) {
        let (k, b) = l.recv()?;
        if k != Kind::Ok {
            let v: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
            return Err(be(format!("{addr} could not load its experts: {}", v.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
        }
    }
    eprintln!("[expert-peers] routed experts per MoE layer: head {}..{}{}",
              ranges[0].0, ranges[0].1,
              peers.iter().zip(&ranges[1..]).map(|(a, r)| format!(", {a} {}..{}", r.0, r.1)).collect::<String>());
    let conns = links.into_iter().zip(loads)
        .map(|(l, load)| Mutex::new(Conn { link: Some(l), load, last: Vec::new() })).collect();
    let _ = PEERS.set(Some(ExpertPeers { addrs: peers, links: conns, token, owner, n_expert, counts }));
    Ok(())
}

impl ExpertPeers {
    /// Node owning expert `e` of `layer` (0 = this host).
    pub fn owner(&self, layer: usize, e: usize) -> usize {
        self.owner.get(layer * self.n_expert + e).copied().unwrap_or(0) as usize
    }

    pub fn n_nodes(&self) -> usize { self.links.len() + 1 }

    /// Re-establish `node`'s link after a failure: handshake, reload its
    /// experts. Retries with backoff for ~30 s (a phone that dropped off Wi-Fi).
    fn reconnect(&self, node: usize, c: &mut Conn) -> Result<()> {
        let addr = &self.addrs[node - 1];
        let mut last_err = String::new();
        for attempt in 0..10u64 {
            if attempt > 0 { std::thread::sleep(std::time::Duration::from_millis(500 * attempt)); }
            match handshake(addr, &self.token).and_then(|(mut l, _)| load_experts(&mut l, addr, &c.load).map(|_| l)) {
                Ok(l) => {
                    eprintln!("[expert-peers] {addr}: reconnected (attempt {})", attempt + 1);
                    c.link = Some(l);
                    return Ok(());
                }
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(be(format!("{addr}: lost and could not reconnect: {last_err}")))
    }

    /// Send one layer's request to `node` (>= 1); the reply is read by `recv`.
    pub fn send(&self, node: usize, layer: usize, items: &[(usize, f32)], x: &[f32]) -> Result<()> {
        let mut c = self.links[node - 1].lock().unwrap();
        c.last = super::experts::experts_frame(layer, items, x);
        let frame = c.last.clone();
        let ok = c.link.as_mut().map(|l| l.send(Kind::Experts, &frame).is_ok()).unwrap_or(false);
        if !ok {
            c.link = None;
            self.reconnect(node, &mut c)?;
            c.link.as_mut().unwrap().send(Kind::Experts, &frame)?;
        }
        Ok(())
    }

    /// The weighted expert sum `node` computed for the last `send`.
    pub fn recv(&self, node: usize) -> Result<Vec<f32>> {
        let mut c = self.links[node - 1].lock().unwrap();
        let first = c.link.as_mut().map(|l| l.recv());
        let (k, b) = match first {
            Some(Ok(r)) => r,
            _ => {
                // Link died between send and reply: reconnect and replay.
                c.link = None;
                self.reconnect(node, &mut c)?;
                let frame = c.last.clone();
                let l = c.link.as_mut().unwrap();
                l.send(Kind::Experts, &frame)?;
                l.recv()?
            }
        };
        if k != Kind::Hidden {
            let v: serde_json::Value = proto::parse_json(&b).unwrap_or_default();
            return Err(be(format!("{}: {}", self.addrs[node - 1], v.get("error").and_then(|e| e.as_str()).unwrap_or("?"))));
        }
        Ok(proto::f32s(&b))
    }
}
