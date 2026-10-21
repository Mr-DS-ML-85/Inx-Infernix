//! Name resolution that also works where the C library's resolver cannot.
//!
//! A static musl binary resolves names from `/etc/resolv.conf`. Android has no
//! such file (bionic asks the system's netd; Termux keeps its own copy under
//! `$PREFIX/etc/resolv.conf`), so on a phone every lookup fails with "Try
//! again" while `curl` works. [`connect`] first tries the system resolver and,
//! when it fails, sends the DNS query itself (UDP, A then AAAA) to the
//! nameservers in Termux's / the system's resolv.conf, then to public ones.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::time::Duration;

/// Connect to `host:port`, falling back to direct DNS queries.
pub fn connect(host: &str, port: u16) -> std::io::Result<TcpStream> {
    let sys_err = match (host, port).to_socket_addrs() {
        Ok(addrs) => {
            let mut last = None;
            for a in addrs {
                match TcpStream::connect_timeout(&a, Duration::from_secs(15)) {
                    Ok(s) => return Ok(s),
                    Err(e) => last = Some(e),
                }
            }
            last.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no addresses"))
        }
        Err(e) => e,
    };
    let ips = resolve(host);
    if ips.is_empty() { return Err(sys_err); }
    let mut last = sys_err;
    for ip in ips {
        match TcpStream::connect_timeout(&SocketAddr::new(ip, port), Duration::from_secs(15)) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Nameservers: Termux's resolv.conf, the system's, then public resolvers.
fn nameservers() -> Vec<IpAddr> {
    let mut files = Vec::new();
    if let Ok(p) = std::env::var("PREFIX") { files.push(format!("{p}/etc/resolv.conf")); }
    files.push("/data/data/com.termux/files/usr/etc/resolv.conf".into());
    files.push("/etc/resolv.conf".into());
    let mut out: Vec<IpAddr> = Vec::new();
    for f in files {
        if let Ok(s) = std::fs::read_to_string(&f) {
            for l in s.lines() {
                let mut it = l.split_whitespace();
                if it.next() == Some("nameserver") {
                    if let Some(ip) = it.next().and_then(|v| v.parse().ok()) {
                        if !out.contains(&ip) { out.push(ip); }
                    }
                }
            }
        }
    }
    for ip in [IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1)), IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))] {
        if !out.contains(&ip) { out.push(ip); }
    }
    out
}

/// A and AAAA records for `host` (IPv4 first), or empty.
pub fn resolve(host: &str) -> Vec<IpAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() { return vec![ip]; }
    for ns in nameservers() {
        let mut ips = query(ns, host, 1);
        ips.extend(query(ns, host, 28));
        if !ips.is_empty() { return ips; }
    }
    Vec::new()
}

/// One recursive query of type `qtype` (1 = A, 28 = AAAA) to `ns`.
fn query(ns: IpAddr, host: &str, qtype: u16) -> Vec<IpAddr> {
    let bind = if ns.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" };
    let Ok(sock) = UdpSocket::bind(bind) else { return Vec::new() };
    let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
    let id = (std::process::id() as u16) ^ qtype ^ (host.len() as u16).wrapping_mul(31);
    let mut pkt = Vec::with_capacity(32 + host.len());
    pkt.extend_from_slice(&id.to_be_bytes());
    pkt.extend_from_slice(&[0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0]); // RD; 1 question
    for label in host.trim_end_matches('.').split('.') {
        if label.is_empty() || label.len() > 63 { return Vec::new(); }
        pkt.push(label.len() as u8);
        pkt.extend_from_slice(label.as_bytes());
    }
    pkt.push(0);
    pkt.extend_from_slice(&qtype.to_be_bytes());
    pkt.extend_from_slice(&[0, 1]);
    if sock.send_to(&pkt, SocketAddr::new(ns, 53)).is_err() { return Vec::new(); }
    let mut buf = [0u8; 1500];
    let Ok((n, _)) = sock.recv_from(&mut buf) else { return Vec::new() };
    parse_answers(&buf[..n], id)
}

/// Skip a (possibly compressed) name starting at `i`; returns the index after it.
fn skip_name(b: &[u8], mut i: usize) -> Option<usize> {
    loop {
        let l = *b.get(i)? as usize;
        if l == 0 { return Some(i + 1); }
        if l & 0xC0 == 0xC0 { return Some(i + 2); }
        i += 1 + l;
    }
}

fn parse_answers(b: &[u8], id: u16) -> Vec<IpAddr> {
    let mut out = Vec::new();
    if b.len() < 12 || u16::from_be_bytes([b[0], b[1]]) != id || b[3] & 0x0F != 0 { return out; }
    let qd = u16::from_be_bytes([b[4], b[5]]) as usize;
    let an = u16::from_be_bytes([b[6], b[7]]) as usize;
    let mut i = 12;
    for _ in 0..qd {
        let Some(j) = skip_name(b, i) else { return out };
        i = j + 4;
    }
    for _ in 0..an {
        let Some(j) = skip_name(b, i) else { return out };
        if j + 10 > b.len() { return out; }
        let ty = u16::from_be_bytes([b[j], b[j + 1]]);
        let len = u16::from_be_bytes([b[j + 8], b[j + 9]]) as usize;
        let d = j + 10;
        if d + len > b.len() { return out; }
        match (ty, len) {
            (1, 4) => out.push(IpAddr::V4(Ipv4Addr::new(b[d], b[d + 1], b[d + 2], b[d + 3]))),
            (28, 16) => {
                let mut a = [0u8; 16];
                a.copy_from_slice(&b[d..d + 16]);
                out.push(IpAddr::V6(Ipv6Addr::from(a)));
            }
            _ => {}
        }
        i = d + len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_and_compressed_names() {
        // Response to "a.b" A: one answer with a compression pointer.
        let resp = [
            0x12, 0x34, 0x81, 0x80, 0, 1, 0, 1, 0, 0, 0, 0,
            1, b'a', 1, b'b', 0, 0, 1, 0, 1,
            0xC0, 12, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 10, 0, 0, 7,
        ];
        assert_eq!(parse_answers(&resp, 0x1234), vec![IpAddr::V4(Ipv4Addr::new(10, 0, 0, 7))]);
        assert!(parse_answers(&resp, 0x9999).is_empty());
    }

    /// Live query bypassing the system resolver (ignored: needs network).
    #[test]
    #[ignore]
    fn live_query_resolves() {
        let ips = resolve("huggingface.co");
        assert!(!ips.is_empty(), "no addresses");
        eprintln!("huggingface.co -> {ips:?}");
    }
}
