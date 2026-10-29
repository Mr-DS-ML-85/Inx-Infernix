//! Wire protocol of the distributed pipeline (`inx worker` <-> head).
//!
//! Every message is one frame: `u32 length (LE, bytes after this field) |
//! u8 kind | payload`. Control messages carry JSON; activations travel as raw
//! little-endian f32 so a stage boundary costs one copy, not a serialization.
//! The handshake is the first frame on every connection and must carry the
//! shared token: a worker computes on behalf of whoever reaches its port, so an
//! unauthenticated one would be an open compute service (llama.cpp's RPC server
//! warns about exactly this).

use std::io::{Read, Write};

use infernix_core::error::{InfernixError, Result};

/// Protocol version; a mismatch is refused at the handshake.
/// 2: `Snapshot` (prompt-boundary state save/restore) and `NodeInfo::gemv_gbps`.
pub const VERSION: u32 = 2;
/// Largest frame accepted (activations of a 64K-token prefill chunk at 8K hidden).
pub const MAX_FRAME: usize = 2 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// head -> worker: `{"version", "token"}`; worker -> head: `{"version", "node"}` (NodeInfo).
    Hello = 1,
    /// head -> worker: `LoadShard` JSON; worker -> head: `Ok` once the shard is resident.
    Load = 2,
    /// head -> worker: `seq u64 | pos0 u32 | n u32 | hidden u32 | f32[n*hidden]`.
    Forward = 3,
    /// worker -> head: `f32[n*hidden]`, the stage's output rows.
    Hidden = 4,
    /// worker -> head: plain acknowledgement (JSON, may be `{}`).
    Ok = 5,
    /// either way: `{"error": "..."}`; the sender keeps the connection open.
    Err = 6,
    /// head -> worker: `experts::LoadExperts` JSON; reply `Ok` / `Err`.
    LoadExperts = 7,
    /// head -> worker: `experts::experts_frame`; reply `Hidden` (the weighted sum).
    Experts = 8,
    /// head -> worker: `{"op": "save" | "restore", "pos": n}`; reply `Ok`. Save
    /// keeps the stage's recurrent state as it is now (after the head forwarded
    /// up to `pos`); restore puts it back so the next `Forward` resumes at
    /// `pos`. Hybrid models (Qwen3.5 / 3.8) need it to reuse a conversation
    /// prefix: their state cannot rewind the way a KV cache is cut.
    Snapshot = 9,
}

impl Kind {
    fn from_u8(b: u8) -> Result<Kind> {
        Ok(match b {
            1 => Kind::Hello, 2 => Kind::Load, 3 => Kind::Forward, 4 => Kind::Hidden,
            5 => Kind::Ok, 6 => Kind::Err, 7 => Kind::LoadExperts, 8 => Kind::Experts, 9 => Kind::Snapshot,
            _ => return Err(InfernixError::BackendError(format!("dist: unknown frame kind {b}"))),
        })
    }
}

/// A byte stream between two nodes. TCP today; an RDMA transport (RoCE /
/// soft-RoCE / RDMA over Thunderbolt) implements the same two calls.
pub trait Link: Send {
    fn send(&mut self, kind: Kind, payload: &[u8]) -> Result<()>;
    fn recv(&mut self) -> Result<(Kind, Vec<u8>)>;
}

fn io(what: &str, e: std::io::Error) -> InfernixError {
    InfernixError::BackendError(format!("dist {what}: {e}"))
}

/// TCP link: Nagle off (one activation frame per token must not wait for an
/// ACK), one `write_all` per frame.
pub struct TcpLink {
    pub stream: std::net::TcpStream,
    buf: Vec<u8>,
}

impl TcpLink {
    pub fn new(stream: std::net::TcpStream) -> Result<Self> {
        stream.set_nodelay(true).map_err(|e| io("nodelay", e))?;
        Ok(TcpLink { stream, buf: Vec::new() })
    }

    /// Head side: connect with a 10 s timeout and a read timeout of
    /// `--dist-timeout-s` (default 180 s), so a worker that slept or left the
    /// network surfaces as an error the head reconnects from, instead of a
    /// hang. Workers' accepted links keep no read timeout: they idle between
    /// requests.
    pub fn connect(addr: &str) -> Result<Self> {
        use std::net::ToSocketAddrs;
        let sa = addr.to_socket_addrs().map_err(|e| io(&format!("resolve {addr}"), e))?
            .next().ok_or_else(|| InfernixError::BackendError(format!("dist: no address for {addr}")))?;
        let s = std::net::TcpStream::connect_timeout(&sa, std::time::Duration::from_secs(10))
            .map_err(|e| io(&format!("connect {addr}"), e))?;
        let secs = std::env::var("INX_DIST_TIMEOUT_S").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(180);
        if secs > 0 {
            s.set_read_timeout(Some(std::time::Duration::from_secs(secs))).map_err(|e| io("timeout", e))?;
            s.set_write_timeout(Some(std::time::Duration::from_secs(secs))).map_err(|e| io("timeout", e))?;
        }
        Self::new(s)
    }

    pub fn peer(&self) -> String {
        self.stream.peer_addr().map(|a| a.to_string()).unwrap_or_else(|_| "?".into())
    }
}

impl Link for TcpLink {
    fn send(&mut self, kind: Kind, payload: &[u8]) -> Result<()> {
        self.buf.clear();
        self.buf.extend_from_slice(&((payload.len() + 1) as u32).to_le_bytes());
        self.buf.push(kind as u8);
        self.buf.extend_from_slice(payload);
        self.stream.write_all(&self.buf).map_err(|e| io("send", e))
    }

    fn recv(&mut self) -> Result<(Kind, Vec<u8>)> {
        let mut len = [0u8; 4];
        self.stream.read_exact(&mut len).map_err(|e| io("recv", e))?;
        let len = u32::from_le_bytes(len) as usize;
        if len == 0 || len > MAX_FRAME {
            return Err(InfernixError::BackendError(format!("dist: bad frame length {len}")));
        }
        let mut body = vec![0u8; len];
        self.stream.read_exact(&mut body).map_err(|e| io("recv", e))?;
        let kind = Kind::from_u8(body[0])?;
        body.remove(0);
        Ok((kind, body))
    }
}

/// What a node offers the ring (exo partitions by `mem_bytes`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NodeInfo {
    pub node_id: String,
    pub os: String,
    pub arch: String,
    pub backend: String,
    pub threads: usize,
    /// Memory this node offers for weights + KV (bytes).
    pub mem_bytes: u64,
    /// RDMA-capable interfaces seen on this host (reported, not yet used).
    pub rdma: Vec<String>,
    /// Measured quantized-GEMV throughput (GB/s of Q4_K weights): the ring
    /// gives layers in proportion to it, so a phone does not set the pace.
    #[serde(default)]
    pub gemv_gbps: f64,
}

/// head -> worker: hold blocks `[lo, hi)` of `model`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LoadShard {
    /// File name or path; the worker resolves it against its own disk.
    pub model: String,
    /// Size of the head's GGUF: the worker refuses a different file.
    pub file_size: u64,
    pub n_tensors: usize,
    pub lo: usize,
    pub hi: usize,
}

pub fn send_json<T: serde::Serialize>(l: &mut dyn Link, kind: Kind, v: &T) -> Result<()> {
    let b = serde_json::to_vec(v).map_err(|e| InfernixError::BackendError(format!("dist json: {e}")))?;
    l.send(kind, &b)
}

pub fn parse_json<T: serde::de::DeserializeOwned>(b: &[u8]) -> Result<T> {
    serde_json::from_slice(b).map_err(|e| InfernixError::BackendError(format!("dist json: {e}")))
}

/// Encode a `Forward` request.
pub fn forward_frame(seq: u64, pos0: usize, n: usize, hidden: usize, h: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20 + h.len() * 4);
    b.extend_from_slice(&seq.to_le_bytes());
    b.extend_from_slice(&(pos0 as u32).to_le_bytes());
    b.extend_from_slice(&(n as u32).to_le_bytes());
    b.extend_from_slice(&(hidden as u32).to_le_bytes());
    for x in h { b.extend_from_slice(&x.to_le_bytes()); }
    b
}

/// Decode a `Forward` request: (seq, pos0, n, hidden, rows).
pub fn parse_forward(b: &[u8]) -> Result<(u64, usize, usize, usize, Vec<f32>)> {
    if b.len() < 20 { return Err(InfernixError::BackendError("dist: short forward frame".into())); }
    let seq = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let pos0 = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let hidden = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
    let rows = f32s(&b[20..]);
    if rows.len() != n * hidden {
        return Err(InfernixError::BackendError(format!(
            "dist: forward carries {} floats, expected {n} x {hidden}", rows.len())));
    }
    Ok((seq, pos0, n, hidden, rows))
}

pub fn f32_bytes(h: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(h.len() * 4);
    for x in h { b.extend_from_slice(&x.to_le_bytes()); }
    b
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Constant-time token comparison (a mismatch must not leak a prefix length).
pub fn token_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() { return false; }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}
