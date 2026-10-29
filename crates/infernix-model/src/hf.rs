//! HuggingFace Hub access — pure-Rust HTTPS downloader (no C/C++).
//!
//! TLS is provided by `rustls` (protocol) + `rustls-rustcrypto` (the crypto
//! primitives, implemented entirely in Rust via the RustCrypto crates — no
//! aws-lc-rs/ring C or assembly) + `webpki-roots` (Mozilla trust anchors as
//! static Rust data). We speak HTTP/1.1 directly over the TLS stream: request
//! line + headers, redirect following, and the body streamed to a sink
//! (Content-Length, chunked, or read-to-close).
//!
//! Auth: the `Authorization: Bearer <token>` header is sent ONLY to the HF
//! endpoint host. HF `resolve/` URLs answer with a 302 to a pre-signed CDN link
//! on a different host; forwarding the bearer there would both leak the token
//! and break the signed request, so it is dropped on every cross-host hop. Both
//! authenticated (gated repos, `HF_TOKEN`) and anonymous downloads work.
//!
//! Endpoint is configurable via `HF_ENDPOINT` (mirrors); token comes from
//! `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use infernix_core::error::{InfernixError, Result};

const MAX_REDIRECTS: usize = 10;
const USER_AGENT: &str = concat!("infernix/", env!("CARGO_PKG_VERSION"));

// ── Config / environment ─────────────────────────────────────────────────

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".to_string())
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|s| !s.is_empty())
}

/// Build a resolve URL for a file inside a repo.
pub fn resolve_url(repo: &str, revision: &str, filename: &str) -> String {
    format!("{}/{}/resolve/{}/{}", endpoint(), repo, revision, filename)
}

// ── URL parsing ──────────────────────────────────────────────────────────

#[derive(Clone)]
struct Url {
    raw: String,
    host: String,
    port: u16,
    path: String,
    is_https: bool,
}

fn parse_url(raw: &str) -> Result<Url> {
    let (scheme, rest) = raw
        .split_once("://")
        .ok_or_else(|| InfernixError::ConfigError(format!("bad URL (no scheme): {raw}")))?;
    let is_https = match scheme {
        "https" => true,
        "http" => false,
        other => return Err(InfernixError::ConfigError(format!("unsupported URL scheme: {other}"))),
    };
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    // Drop any userinfo ("user:pass@host").
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.is_empty() && !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => (
            h.to_string(),
            p.parse::<u16>()
                .map_err(|_| InfernixError::ConfigError(format!("bad port in URL: {raw}")))?,
        ),
        _ => (authority.to_string(), if is_https { 443 } else { 80 }),
    };
    if host.is_empty() {
        return Err(InfernixError::ConfigError(format!("empty host in URL: {raw}")));
    }
    let path = if path.is_empty() { "/".to_string() } else { path.to_string() };
    Ok(Url { raw: raw.to_string(), host, port, path, is_https })
}

/// Resolve a `Location` header (absolute, root-relative, or path-relative)
/// against the URL it was returned from.
fn resolve_redirect(base: &str, loc: &str) -> Result<String> {
    let loc = loc.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Ok(loc.to_string());
    }
    let b = parse_url(base)?;
    let scheme = if b.is_https { "https" } else { "http" };
    let mut authority = b.host.clone();
    if (b.is_https && b.port != 443) || (!b.is_https && b.port != 80) {
        authority.push(':');
        authority.push_str(&b.port.to_string());
    }
    if loc.starts_with('/') {
        Ok(format!("{scheme}://{authority}{loc}"))
    } else {
        let dir = match b.path.rfind('/') {
            Some(i) => &b.path[..=i],
            None => "/",
        };
        Ok(format!("{scheme}://{authority}{dir}{loc}"))
    }
}

// ── TLS / socket ─────────────────────────────────────────────────────────

/// Install RustCrypto as the process-wide rustls crypto provider.
///
/// `tls_config` below names its provider explicitly and so does not need this.
/// Consumers that let rustls pick — notably `reqwest`, which we build with the
/// `-no-provider` feature precisely so it cannot drag in `ring` (C plus hand
/// written assembly) — will panic on first use unless a default is installed.
/// Call this once, early, before any outbound HTTPS.
///
/// Idempotent: `install_default` returns `Err` when a provider is already set,
/// which is not a failure for our purposes, so the result is discarded. That
/// also makes the function safe to call from several entry points.
pub fn install_crypto_provider() {
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
}

/// Process-wide rustls client config built on the pure-Rust RustCrypto provider
/// with the Mozilla root set. Built once.
fn tls_config() -> Arc<rustls::ClientConfig> {
    static CFG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CFG.get_or_init(|| {
        let root_store = rustls::RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
        };
        let cfg = rustls::ClientConfig::builder_with_provider(Arc::new(rustls_rustcrypto::provider()))
            .with_safe_default_protocol_versions()
            .expect("rustls: default protocol versions")
            .with_root_certificates(root_store)
            .with_no_client_auth();
        Arc::new(cfg)
    })
    .clone()
}

/// Read + Write transport — a plain TCP socket or a rustls TLS stream over one.
trait ReadWrite: Read + Write + Send {}
impl<T: Read + Write + Send> ReadWrite for T {}

fn connect_stream(url: &Url) -> Result<Box<dyn ReadWrite>> {
    let tcp = crate::dns::connect(&url.host, url.port).map_err(InfernixError::IoError)?;
    tcp.set_nodelay(true).ok();
    if url.is_https {
        let server_name = rustls::pki_types::ServerName::try_from(url.host.clone())
            .map_err(|_| InfernixError::ConfigError(format!("invalid TLS server name: {}", url.host)))?;
        let conn = rustls::ClientConnection::new(tls_config(), server_name)
            .map_err(|e| InfernixError::ConfigError(format!("TLS setup failed: {e}")))?;
        Ok(Box::new(rustls::StreamOwned::new(conn, tcp)))
    } else {
        Ok(Box::new(tcp))
    }
}

// ── HTTP/1.1 ─────────────────────────────────────────────────────────────

fn header_get<'a>(headers: &'a [(String, String)], key: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn write_request<S: Write + ?Sized>(stream: &mut S, url: &Url, token: Option<&str>) -> Result<()> {
    let mut req = String::with_capacity(256);
    req.push_str("GET ");
    req.push_str(&url.path);
    req.push_str(" HTTP/1.1\r\n");
    req.push_str("Host: ");
    req.push_str(&url.host);
    if (url.is_https && url.port != 443) || (!url.is_https && url.port != 80) {
        req.push(':');
        req.push_str(&url.port.to_string());
    }
    req.push_str("\r\n");
    req.push_str("User-Agent: ");
    req.push_str(USER_AGENT);
    req.push_str("\r\n");
    req.push_str("Accept: */*\r\n");
    req.push_str("Accept-Encoding: identity\r\n");
    if let Some(t) = token {
        req.push_str("Authorization: Bearer ");
        req.push_str(t);
        req.push_str("\r\n");
    }
    req.push_str("Connection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).map_err(InfernixError::IoError)?;
    stream.flush().map_err(InfernixError::IoError)?;
    Ok(())
}

/// A small buffered reader over a transport: parses the response head and
/// streams the body, without pulling in a buffering dependency.
struct BufStream<'a, R: Read + ?Sized> {
    inner: &'a mut R,
    buf: Vec<u8>,
    start: usize,
    end: usize,
}

impl<'a, R: Read + ?Sized> BufStream<'a, R> {
    fn new(inner: &'a mut R) -> Self {
        Self { inner, buf: vec![0u8; 64 * 1024], start: 0, end: 0 }
    }

    /// Ensure the buffer holds at least one unread byte. `Ok(false)` at EOF.
    fn fill(&mut self) -> Result<bool> {
        if self.start < self.end {
            return Ok(true);
        }
        match self.inner.read(&mut self.buf) {
            Ok(0) => {
                self.start = 0;
                self.end = 0;
                Ok(false)
            }
            Ok(n) => {
                self.start = 0;
                self.end = n;
                Ok(true)
            }
            // A peer that closes the TCP connection without a TLS close_notify
            // shows up as UnexpectedEof; for `Connection: close` that's a normal
            // end of stream, not an error.
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                self.start = 0;
                self.end = 0;
                Ok(false)
            }
            Err(e) => Err(InfernixError::IoError(e)),
        }
    }

    fn read_line(&mut self) -> Result<String> {
        let mut out = Vec::new();
        loop {
            if self.start >= self.end && !self.fill()? {
                if out.is_empty() {
                    return Err(InfernixError::ConfigError("unexpected EOF reading HTTP line".into()));
                }
                break;
            }
            let b = self.buf[self.start];
            self.start += 1;
            if b == b'\n' {
                break;
            }
            out.push(b);
            if out.len() > 64 * 1024 {
                return Err(InfernixError::ConfigError("HTTP header line too long".into()));
            }
        }
        if out.last() == Some(&b'\r') {
            out.pop();
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    /// Parse "HTTP/1.1 <code> <reason>" + headers (lowercased keys).
    fn read_head(&mut self) -> Result<(u16, Vec<(String, String)>)> {
        let status_line = self.read_line()?;
        let mut parts = status_line.splitn(3, ' ');
        let _http = parts.next();
        let code = parts
            .next()
            .and_then(|c| c.parse::<u16>().ok())
            .ok_or_else(|| InfernixError::ConfigError(format!("bad HTTP status line: {status_line}")))?;
        let mut headers = Vec::new();
        loop {
            let line = self.read_line()?;
            if line.is_empty() {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
            }
        }
        Ok((code, headers))
    }

    /// Copy exactly `n` bytes from the stream into `sink`.
    fn copy_n(&mut self, mut n: u64, sink: &mut dyn Write) -> Result<()> {
        while n > 0 {
            if self.start >= self.end && !self.fill()? {
                return Err(InfernixError::ConfigError(format!(
                    "connection closed with {n} bytes of body remaining"
                )));
            }
            let avail = (self.end - self.start) as u64;
            let take = avail.min(n) as usize;
            sink.write_all(&self.buf[self.start..self.start + take]).map_err(InfernixError::IoError)?;
            self.start += take;
            n -= take as u64;
        }
        Ok(())
    }

    /// Copy until the stream closes.
    fn copy_to_eof(&mut self, sink: &mut dyn Write) -> Result<()> {
        loop {
            if self.start >= self.end && !self.fill()? {
                break;
            }
            sink.write_all(&self.buf[self.start..self.end]).map_err(InfernixError::IoError)?;
            self.start = self.end;
        }
        Ok(())
    }

    /// Stream the response body to `sink`, honoring chunked / content-length /
    /// connection-close framing.
    fn stream_body(&mut self, headers: &[(String, String)], sink: &mut dyn Write) -> Result<()> {
        let chunked = header_get(headers, "transfer-encoding")
            .map(|v| v.to_ascii_lowercase().contains("chunked"))
            .unwrap_or(false);
        if chunked {
            loop {
                let line = self.read_line()?;
                let size_str = line.split(';').next().unwrap_or("").trim();
                if size_str.is_empty() {
                    continue;
                }
                let size = u64::from_str_radix(size_str, 16)
                    .map_err(|_| InfernixError::ConfigError(format!("bad chunk size: {size_str}")))?;
                if size == 0 {
                    // Consume trailers up to the blank line.
                    while !self.read_line()?.is_empty() {}
                    break;
                }
                self.copy_n(size, sink)?;
                let _ = self.read_line()?; // trailing CRLF after each chunk
            }
        } else if let Some(len) = header_get(headers, "content-length").and_then(|v| v.trim().parse::<u64>().ok()) {
            DL_TOTAL.store(len, std::sync::atomic::Ordering::Relaxed);
            self.copy_n(len, sink)?;
        } else {
            self.copy_to_eof(sink)?;
        }
        Ok(())
    }
}

enum Hop {
    Done,
    Redirect(String),
}

/// One request/response. On 2xx the body is streamed to `sink`; on 3xx the
/// resolved redirect target is returned.
fn do_request(url: &Url, token: Option<&str>, sink: &mut dyn Write) -> Result<Hop> {
    let mut stream = connect_stream(url)?;
    write_request(&mut *stream, url, token)?;
    let mut bs = BufStream::new(&mut *stream);
    let (status, headers) = bs.read_head()?;
    match status {
        200..=299 => {
            bs.stream_body(&headers, sink)?;
            Ok(Hop::Done)
        }
        300..=399 => {
            let loc = header_get(&headers, "location")
                .ok_or_else(|| InfernixError::ConfigError(format!("HTTP {status} without Location: {}", url.raw)))?;
            Ok(Hop::Redirect(resolve_redirect(&url.raw, loc)?))
        }
        401 | 403 => Err(InfernixError::ConfigError(format!(
            "HTTP {status} for {} (gated/private repo? set HF_TOKEN)",
            url.raw
        ))),
        404 => Err(InfernixError::ConfigError(format!("HTTP 404 not found: {}", url.raw))),
        other => Err(InfernixError::ConfigError(format!("HTTP {other} for {}", url.raw))),
    }
}

/// Drive a GET through redirects into `sink`. The bearer token is attached only
/// when the current hop's host matches the HF endpoint host; cross-host hops
/// (the CDN) are anonymous, so a pre-signed link is never clobbered and the
/// token never leaves huggingface.co.
fn http_stream(raw_url: &str, sink: &mut dyn Write) -> Result<()> {
    let token = hf_token();
    let auth_host = parse_url(&endpoint()).map(|u| u.host).unwrap_or_default();
    let mut current = raw_url.to_string();
    for _ in 0..MAX_REDIRECTS {
        let url = parse_url(&current)?;
        let send = token.as_deref().filter(|_| url.host == auth_host);
        match do_request(&url, send, sink)? {
            Hop::Done => return Ok(()),
            Hop::Redirect(next) => current = next,
        }
    }
    Err(InfernixError::ConfigError(format!("too many redirects for {raw_url}")))
}

/// GET a URL and return the body as a string.
pub fn http_get_string(url: &str) -> Result<String> {
    let mut buf: Vec<u8> = Vec::new();
    http_stream(url, &mut buf)?;
    String::from_utf8(buf).map_err(|e| InfernixError::ConfigError(format!("non-UTF8 response body: {e}")))
}

/// Content-Length of the body being downloaded (0 = unknown), for progress.
static DL_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Writer that reports download progress on stderr: an in-place line on a
/// terminal (size, %, speed, ETA), a line every 10% otherwise (logs, Termux
/// pipes).
struct Progress<W: Write> {
    inner: W,
    name: String,
    done: u64,
    start: std::time::Instant,
    last: std::time::Instant,
    last_decile: u64,
    tty: bool,
}

impl<W: Write> Progress<W> {
    fn new(inner: W, name: String) -> Self {
        use std::io::IsTerminal;
        DL_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::Instant::now();
        Progress { inner, name, done: 0, start: now, last: now, last_decile: 0, tty: std::io::stderr().is_terminal() }
    }

    fn report(&mut self, finish: bool) {
        let total = DL_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
        let secs = self.start.elapsed().as_secs_f64().max(1e-3);
        let rate = self.done as f64 / secs;
        let mb = |b: u64| b as f64 / 1e6;
        let line = if total > 0 {
            let pct = 100.0 * self.done as f64 / total as f64;
            let eta = if rate > 0.0 { (total.saturating_sub(self.done)) as f64 / rate } else { 0.0 };
            format!("  {}: {:.0}/{:.0} MB ({pct:.0}%)  {:.1} MB/s  ETA {:.0}s", self.name, mb(self.done), mb(total), rate / 1e6, eta)
        } else {
            format!("  {}: {:.0} MB  {:.1} MB/s", self.name, mb(self.done), rate / 1e6)
        };
        if self.tty {
            eprint!("\r{line}\x1b[K");
            if finish { eprintln!(); }
        } else {
            let decile = if total > 0 { self.done * 10 / total } else { self.done / 100_000_000 };
            if finish || decile > self.last_decile { eprintln!("{line}"); self.last_decile = decile; }
        }
    }
}

impl<W: Write> Write for Progress<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.done += n as u64;
        if self.last.elapsed().as_millis() >= 250 {
            self.last = std::time::Instant::now();
            self.report(false);
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> { self.inner.flush() }
}

/// Download a URL to a destination path (streamed to disk via a `.part` file,
/// atomically renamed on success), with progress on stderr.
pub fn http_download(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(InfernixError::IoError)?;
    }
    let mut tmp_os = dest.as_os_str().to_owned();
    tmp_os.push(".part");
    let tmp = PathBuf::from(tmp_os);

    let file = std::fs::File::create(&tmp).map_err(InfernixError::IoError)?;
    let name = dest.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let mut writer = Progress::new(std::io::BufWriter::with_capacity(1 << 20, file), name);
    match http_stream(url, &mut writer) {
        Ok(()) => {
            use std::io::Write as _;
            writer.report(true);
            writer.flush().map_err(InfernixError::IoError)?;
            drop(writer);
            std::fs::rename(&tmp, dest).map_err(InfernixError::IoError)?;
            Ok(())
        }
        Err(e) => {
            drop(writer);
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

// ── HF Hub helpers ───────────────────────────────────────────────────────

/// List the files (rfilename) in a repo via the HF API.
pub fn list_repo_files(repo: &str) -> Result<Vec<String>> {
    let url = format!("{}/api/models/{}", endpoint(), repo);
    let body = http_get_string(&url)?;
    let json: serde_json::Value = serde_json::from_str(&body)
        .map_err(|e| InfernixError::ConfigError(format!("bad HF API response: {}", e)))?;
    let mut files = Vec::new();
    if let Some(siblings) = json.get("siblings").and_then(|s| s.as_array()) {
        for s in siblings {
            if let Some(f) = s.get("rfilename").and_then(|f| f.as_str()) {
                files.push(f.to_string());
            }
        }
    }
    Ok(files)
}

/// Extract a chat template from a tokenizer_config.json body. Handles both the
/// plain-string form and the newer `[{name, template}, ...]` array form.
pub fn chat_template_from_tokenizer_config(json_text: &str) -> Option<String> {
    let json: serde_json::Value = serde_json::from_str(json_text).ok()?;
    let ct = json.get("chat_template")?;
    match ct {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(arr) => {
            // prefer the entry named "default", else first
            let mut fallback = None;
            for entry in arr {
                let name = entry.get("name").and_then(|n| n.as_str());
                let tmpl = entry.get("template").and_then(|t| t.as_str());
                if let Some(t) = tmpl {
                    if name == Some("default") {
                        return Some(t.to_string());
                    }
                    if fallback.is_none() {
                        fallback = Some(t.to_string());
                    }
                }
            }
            fallback
        }
        _ => None,
    }
}

/// Download a repo's chat template from its tokenizer_config.json.
pub fn chat_template_from_repo(repo: &str, revision: &str) -> Result<String> {
    let url = resolve_url(repo, revision, "tokenizer_config.json");
    let body = http_get_string(&url)?;
    chat_template_from_tokenizer_config(&body)
        .ok_or_else(|| InfernixError::ConfigError(format!("no chat_template in {}/tokenizer_config.json", repo)))
}

/// Pick the best GGUF file in a repo for an optional quantization tag
/// (e.g. "Q4_K_M"). Returns the rfilename. Prefers the first shard of a split.
pub fn pick_gguf_file(files: &[String], quant: Option<&str>) -> Option<String> {
    let ggufs: Vec<&String> = files.iter().filter(|f| f.to_lowercase().ends_with(".gguf")).collect();
    if ggufs.is_empty() {
        return None;
    }
    // filter by quant tag if given
    let pool: Vec<&String> = match quant {
        Some(q) => {
            let qlc = q.to_lowercase();
            let m: Vec<&String> = ggufs.iter().filter(|f| f.to_lowercase().contains(&qlc)).copied().collect();
            if m.is_empty() {
                ggufs.clone()
            } else {
                m
            }
        }
        None => ggufs.clone(),
    };
    // prefer shard 1 of a split set, else shortest name (usually the base file)
    if let Some(first) = pool.iter().find(|f| f.contains("00001-of-")) {
        return Some((*first).clone());
    }
    pool.iter().min_by_key(|f| f.len()).map(|f| (*f).clone())
}

/// Destination directory for a downloaded repo: <models_dir>/<repo-sanitized>.
pub fn repo_cache_dir(models_dir: &Path, repo: &str) -> PathBuf {
    models_dir.join(repo.replace('/', "__"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_https_url() {
        let u = parse_url("https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/x.gguf").unwrap();
        assert!(u.is_https);
        assert_eq!(u.host, "huggingface.co");
        assert_eq!(u.port, 443);
        assert_eq!(u.path, "/Qwen/Qwen2.5-0.5B/resolve/main/x.gguf");
    }

    #[test]
    fn parses_host_port_and_http() {
        let u = parse_url("http://localhost:8080/api/models/foo").unwrap();
        assert!(!u.is_https);
        assert_eq!(u.host, "localhost");
        assert_eq!(u.port, 8080);
        assert_eq!(u.path, "/api/models/foo");
    }

    #[test]
    fn redirect_resolution() {
        // absolute
        assert_eq!(
            resolve_redirect("https://huggingface.co/a/b", "https://cdn-lfs.hf.co/x").unwrap(),
            "https://cdn-lfs.hf.co/x"
        );
        // root-relative
        assert_eq!(
            resolve_redirect("https://huggingface.co/a/b", "/c/d").unwrap(),
            "https://huggingface.co/c/d"
        );
        // path-relative
        assert_eq!(
            resolve_redirect("https://huggingface.co/a/b", "d").unwrap(),
            "https://huggingface.co/a/d"
        );
    }

    // ── Live network tests (real TLS to huggingface.co + CDN). Run with:
    //    cargo test -p infernix-model --lib -- --ignored --nocapture
    #[test]
    #[ignore = "network"]
    fn live_api_list() {
        let files = list_repo_files("Qwen/Qwen2.5-0.5B-Instruct-GGUF").expect("list repo");
        assert!(files.iter().any(|f| f.to_lowercase().ends_with(".gguf")), "no gguf in {files:?}");
    }

    #[test]
    #[ignore = "network"]
    fn live_download_cdn_redirect() {
        // gpt2/config.json: resolve/ 302s to the CDN on a different host, so this
        // exercises the cross-host redirect + Authorization-drop + body streaming.
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("config.json");
        let url = resolve_url("openai-community/gpt2", "main", "config.json");
        http_download(&url, &dest).expect("download config.json");
        let bytes = std::fs::read(&dest).unwrap();
        assert!(bytes.len() > 100, "suspiciously small: {} bytes", bytes.len());
        assert!(serde_json::from_slice::<serde_json::Value>(&bytes).is_ok(), "not valid JSON");
        // .part must be cleaned up by the atomic rename
        let mut part = dest.as_os_str().to_owned();
        part.push(".part");
        assert!(!std::path::Path::new(&part).exists(), ".part left behind");
    }
}
