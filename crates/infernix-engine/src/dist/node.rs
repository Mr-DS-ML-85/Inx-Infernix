//! Local node facts, exo-style memory-weighted ring partitioning, and LAN
//! discovery.

use std::net::UdpSocket;
use std::time::{Duration, Instant};

use super::proto::NodeInfo;

/// UDP port workers announce themselves on (exo uses broadcast the same way:
/// no coordinator, every node can find every other).
pub const DISCOVERY_PORT: u16 = 50051;
/// Default TCP port of `inx worker`.
pub const WORKER_PORT: u16 = 50052;

/// Bytes of memory this node can offer: `--dist-mem-gb` when given, else the
/// kernel's MemAvailable (Linux / Android), else 70% of physical RAM (macOS:
/// `sysctl hw.memsize`; Windows: free physical memory from CIM), else 4 GB.
pub fn available_mem_bytes(override_gb: Option<f64>) -> u64 {
    if let Some(g) = override_gb { return (g * 1e9) as u64; }
    let run = |cmd: &str, args: &[&str]| -> Option<u64> {
        let o = std::process::Command::new(cmd).args(args).output().ok()?;
        String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok()
    };
    if cfg!(target_os = "macos") {
        if let Some(b) = run("sysctl", &["-n", "hw.memsize"]) { return b / 10 * 7; }
    }
    if cfg!(target_os = "windows") {
        if let Some(kb) = run("powershell", &["-NoProfile", "-Command",
            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"]) { return kb * 1024; }
    }
    available_mem_bytes_linux(override_gb)
}

fn available_mem_bytes_linux(override_gb: Option<f64>) -> u64 {
    if let Some(g) = override_gb { return (g * 1e9) as u64; }
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                    return kb * 1024;
                }
            }
        }
    }
    4_000_000_000
}

/// RDMA devices visible to the kernel (`/sys/class/infiniband`: InfiniBand,
/// RoCE NICs and soft-RoCE `rxe` links all register there).
pub fn rdma_devices() -> Vec<String> {
    std::fs::read_dir("/sys/class/infiniband")
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned())).collect())
        .unwrap_or_default()
}

pub fn local_node(node_id: &str, mem_gb: Option<f64>) -> NodeInfo {
    NodeInfo {
        node_id: node_id.to_string(),
        os: host_os(),
        arch: std::env::consts::ARCH.to_string(),
        backend: "cpu".into(),
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        mem_bytes: available_mem_bytes(mem_gb),
        rdma: rdma_devices(),
    }
}

/// OS name for the node report. A static musl build reports "linux" on a
/// phone too; Android is recognized by its system partition.
pub fn host_os() -> String {
    if std::env::consts::OS == "android" || std::env::var_os("ANDROID_ROOT").is_some()
        || std::path::Path::new("/system/build.prop").exists() {
        return "android".into();
    }
    std::env::consts::OS.to_string()
}

/// exo's ring memory-weighted partitioning: node `i` runs a contiguous block
/// of layers proportional to its memory, in ring order. Largest-remainder
/// rounding; every node with non-zero memory gets at least one layer while
/// there are layers to give.
pub fn partition(n_layers: usize, mem: &[u64]) -> Vec<(usize, usize)> {
    let n = mem.len();
    if n == 0 { return Vec::new(); }
    let total: f64 = mem.iter().map(|&m| m as f64).sum::<f64>().max(1.0);
    let exact: Vec<f64> = mem.iter().map(|&m| m as f64 / total * n_layers as f64).collect();
    let mut share: Vec<usize> = exact.iter().map(|&x| x.floor() as usize).collect();
    let mut left = n_layers - share.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| (exact[b] - exact[b].floor()).partial_cmp(&(exact[a] - exact[a].floor())).unwrap());
    for &i in order.iter().cycle().take(n * 2) {
        if left == 0 { break; }
        share[i] += 1;
        left -= 1;
    }
    // At least one layer per node when possible: take from the largest share.
    for i in 0..n {
        if share[i] == 0 && mem[i] > 0 {
            if let Some(j) = (0..n).max_by_key(|&j| share[j]).filter(|&j| share[j] > 1) {
                share[j] -= 1;
                share[i] += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut lo = 0;
    for s in share { out.push((lo, lo + s)); lo += s; }
    out
}

/// Worker side: announce `info` + the TCP port every two seconds until the
/// process exits.
pub fn announce_forever(info: NodeInfo, tcp_port: u16) {
    std::thread::spawn(move || {
        let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else { return };
        let _ = sock.set_broadcast(true);
        let msg = serde_json::json!({ "inx": 1, "port": tcp_port, "node": info }).to_string();
        loop {
            let _ = sock.send_to(msg.as_bytes(), ("255.255.255.255", DISCOVERY_PORT));
            std::thread::sleep(Duration::from_secs(2));
        }
    });
}

/// Head side: listen for announcements for `secs` seconds; returns
/// `"ip:port"` of every distinct worker heard.
pub fn discover(secs: f64) -> Vec<(String, NodeInfo)> {
    let mut out: Vec<(String, NodeInfo)> = Vec::new();
    let Ok(sock) = UdpSocket::bind(("0.0.0.0", DISCOVERY_PORT)) else {
        eprintln!("[dist] discovery: UDP port {DISCOVERY_PORT} unavailable");
        return out;
    };
    let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));
    let end = Instant::now() + Duration::from_secs_f64(secs);
    let mut buf = [0u8; 4096];
    while Instant::now() < end {
        let Ok((n, from)) = sock.recv_from(&mut buf) else { continue };
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&buf[..n]) else { continue };
        if v.get("inx").and_then(|x| x.as_u64()) != Some(1) { continue; }
        let (Some(port), Some(node)) = (v.get("port").and_then(|p| p.as_u64()), v.get("node")) else { continue };
        let Ok(info) = serde_json::from_value::<NodeInfo>(node.clone()) else { continue };
        let addr = format!("{}:{}", from.ip(), port);
        if !out.iter().any(|(a, _)| *a == addr) { out.push((addr, info)); }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::partition;

    #[test]
    fn partition_is_contiguous_and_complete() {
        for (n, mem) in [(16usize, vec![8u64, 8]), (28, vec![16, 4, 4]), (5, vec![1, 1, 1, 1, 1, 1]), (32, vec![1, 0, 3])] {
            let p = partition(n, &mem);
            assert_eq!(p.first().unwrap().0, 0);
            assert_eq!(p.last().unwrap().1, n);
            for w in p.windows(2) { assert_eq!(w[0].1, w[1].0); }
        }
        assert_eq!(partition(16, &[6, 2]), vec![(0, 12), (12, 16)]);
        assert_eq!(partition(24, &[16, 4, 4]), vec![(0, 16), (16, 20), (20, 24)]);
    }
}
