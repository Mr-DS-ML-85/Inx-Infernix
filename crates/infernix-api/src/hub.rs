//! `serve --multiple-model`: several models behind one server, one resident
//! at a time (llama-swap style).
//!
//! A request names its model; when it is not the resident one, the server
//! waits for the requests in flight on the resident model, unloads it, loads
//! the requested one and serves every request already waiting for it
//! together. Fairness: a request that arrives while an earlier request for a
//! *different* model is waiting queues behind it (so a busy model cannot
//! starve the others), and switches happen in arrival order. Requests for the resident model run
//! concurrently as usual (`--parallel`).

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use infernix_engine::InfernixEngine;

/// One servable model.
#[derive(Clone, Debug)]
pub struct ModelEntry {
    /// Name clients use (`/v1/models` id).
    pub id: String,
    pub path: String,
    /// Per-model `--mmproj`.
    pub mmproj: Option<String>,
}

pub type Loader = Arc<dyn Fn(ModelEntry) -> Pin<Box<dyn Future<Output = anyhow::Result<InfernixEngine>> + Send>> + Send + Sync>;

struct State {
    current: Option<usize>,
    engine: Option<Arc<InfernixEngine>>,
    inflight: usize,
    loading: bool,
    /// Waiting requests: (arrival ticket, model index), by arrival.
    waiting: VecDeque<(u64, usize)>,
    next_ticket: u64,
    /// Tickets up to this one had arrived when the resident model was
    /// loaded: those for it run together, whatever else is waiting.
    admit_until: u64,
}

pub struct Hub {
    pub models: Vec<ModelEntry>,
    /// Single-model serve: every model name maps to the one model.
    single: bool,
    loader: Option<Loader>,
    st: Mutex<State>,
    notify: tokio::sync::Notify,
}

/// A request's hold on the resident model; dropping it lets a switch proceed.
pub struct Lease {
    pub engine: Arc<InfernixEngine>,
    pub model_id: String,
    hub: Arc<Hub>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.hub.st.lock().unwrap();
        s.inflight -= 1;
        drop(s);
        self.hub.notify.notify_waiters();
    }
}

impl Hub {
    /// One preloaded model (plain `serve`).
    pub fn single(engine: Arc<InfernixEngine>, entry: ModelEntry) -> Arc<Hub> {
        Arc::new(Hub {
            models: vec![entry],
            single: true,
            loader: None,
            st: Mutex::new(State { current: Some(0), engine: Some(engine), inflight: 0, loading: false,
                                   waiting: VecDeque::new(), next_ticket: 0, admit_until: 0 }),
            notify: tokio::sync::Notify::new(),
        })
    }

    /// Several models, loaded on demand (`preload` = index loaded at start).
    pub fn multi(models: Vec<ModelEntry>, loader: Loader, preload: Option<(usize, InfernixEngine)>) -> Arc<Hub> {
        let (current, engine) = match preload { Some((i, e)) => (Some(i), Some(Arc::new(e))), None => (None, None) };
        Arc::new(Hub {
            models, single: false, loader: Some(loader),
            st: Mutex::new(State { current, engine, inflight: 0, loading: false, waiting: VecDeque::new(), next_ticket: 0, admit_until: 0 }),
            notify: tokio::sync::Notify::new(),
        })
    }

    /// The model a request's `model` field names: exact id, then a
    /// case-insensitive substring of the id or file name. Empty = the
    /// resident model (or the first).
    pub fn resolve(&self, name: &str) -> Option<usize> {
        if self.single { return Some(0); }
        if name.is_empty() {
            return Some(self.st.lock().unwrap().current.unwrap_or(0));
        }
        if let Some(i) = self.models.iter().position(|m| m.id == name) { return Some(i); }
        let n = name.to_ascii_lowercase();
        let n = n.rsplit('/').next().unwrap_or(&n).trim_end_matches(".gguf").to_string();
        self.models.iter().position(|m| {
            let id = m.id.to_ascii_lowercase();
            let file = std::path::Path::new(&m.path).file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            id.contains(&n) || file.contains(&n) || n.contains(&id)
        })
    }

    /// The resident engine, if any (status endpoints; no lease).
    pub fn current(&self) -> Option<(String, Arc<InfernixEngine>)> {
        let s = self.st.lock().unwrap();
        Some((self.models[s.current?].id.clone(), s.engine.clone()?))
    }

    /// Wait for model `m` to be resident and hold it for one request.
    pub async fn acquire(self: &Arc<Hub>, m: usize) -> anyhow::Result<Lease> {
        let ticket = {
            let mut s = self.st.lock().unwrap();
            s.next_ticket += 1;
            s.next_ticket
        };
        let mut queued = false;
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let switch_to = {
                let mut s = self.st.lock().unwrap();
                // An earlier request for another model is waiting: queue behind it.
                let blocked = s.waiting.iter().any(|w| w.1 != m && w.0 < ticket);
                if s.current == Some(m) && !s.loading && (!blocked || ticket <= s.admit_until) {
                    s.inflight += 1;
                    s.waiting.retain(|w| w.0 != ticket);
                    let engine = s.engine.clone().expect("resident model has an engine");
                    return Ok(Lease { engine, model_id: self.models[m].id.clone(), hub: self.clone() });
                }
                let first = s.waiting.iter().map(|w| w.0).min().map_or(true, |t| t >= ticket);
                if s.inflight == 0 && !s.loading && (first || !queued) && !blocked && self.loader.is_some() {
                    s.loading = true;
                    s.waiting.retain(|w| w.0 != ticket);
                    Some(s.engine.take())
                } else {
                    if !queued { s.waiting.push_back((ticket, m)); queued = true; }
                    None
                }
            };
            if let Some(old) = switch_to {
                // Unload first: both rarely fit in VRAM at once.
                if let Some(old) = old {
                    let from = self.st.lock().unwrap().current.map(|i| self.models[i].id.clone()).unwrap_or_default();
                    eprintln!("[models] unloading {from}");
                    drop(old);
                }
                let entry = self.models[m].clone();
                eprintln!("[models] loading {} ({})", entry.id, entry.path);
                let t0 = std::time::Instant::now();
                let r = (self.loader.as_ref().unwrap())(entry.clone()).await;
                let mut s = self.st.lock().unwrap();
                s.loading = false;
                match r {
                    Ok(e) => {
                        eprintln!("[models] {} ready in {:.1}s", entry.id, t0.elapsed().as_secs_f64());
                        let e = Arc::new(e);
                        s.current = Some(m);
                        s.engine = Some(e.clone());
                        s.inflight += 1;
                        s.admit_until = s.next_ticket;
                        drop(s);
                        self.notify.notify_waiters();
                        return Ok(Lease { engine: e, model_id: entry.id, hub: self.clone() });
                    }
                    Err(err) => {
                        s.current = None;
                        drop(s);
                        self.notify.notify_waiters();
                        return Err(anyhow::anyhow!("loading model {}: {err}", entry.id));
                    }
                }
            }
            notified.await;
        }
    }
}

/// Models for `--multiple-model SPEC`: `all` (every GGUF under the models
/// directories), a `.json` file, or comma-separated names / paths.
pub fn catalog(spec: &str, models_dirs: &[std::path::PathBuf],
               resolve: &dyn Fn(&str) -> anyhow::Result<String>) -> anyhow::Result<Vec<ModelEntry>> {
    let id_of = |p: &str| std::path::Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or(p).to_string();
    let mut out: Vec<ModelEntry> = Vec::new();
    if spec == "all" {
        for d in models_dirs {
            let mut stack = vec![d.clone()];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&dir) else { continue };
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() { stack.push(p); continue; }
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !name.ends_with(".gguf") || name.starts_with("mmproj") || name.starts_with("mtp-")
                        || name.contains("imatrix") { continue; }
                    // Split models are listed by their first shard.
                    if name.contains("-of-") && !name.contains("-00001-of-") { continue; }
                    let path = p.to_string_lossy().to_string();
                    out.push(ModelEntry { id: id_of(&path), path, mmproj: None });
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
    } else if spec.ends_with(".json") {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(spec)?)?;
        let list = v.get("models").cloned().unwrap_or(v);
        let item = |id: Option<&str>, x: &serde_json::Value| -> anyhow::Result<ModelEntry> {
            let (path, mm, id2) = match x {
                serde_json::Value::String(s) => (s.clone(), None, None),
                o => (o.get("path").or(o.get("model")).and_then(|p| p.as_str())
                        .ok_or_else(|| anyhow::anyhow!("{spec}: model entry without \"path\""))?.to_string(),
                      o.get("mmproj").and_then(|p| p.as_str()).map(str::to_string),
                      o.get("id").or(o.get("name")).and_then(|p| p.as_str()).map(str::to_string)),
            };
            let path = resolve(&path)?;
            Ok(ModelEntry { id: id2.or(id.map(str::to_string)).unwrap_or_else(|| id_of(&path)), path, mmproj: mm })
        };
        match &list {
            serde_json::Value::Array(a) => for x in a { out.push(item(None, x)?); },
            serde_json::Value::Object(o) => for (k, x) in o { out.push(item(Some(k), x)?); },
            _ => anyhow::bail!("{spec}: expected a list of models or an id -> model map"),
        }
    } else {
        for name in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let path = resolve(name)?;
            out.push(ModelEntry { id: id_of(&path), path, mmproj: None });
        }
    }
    if out.is_empty() { anyhow::bail!("--multiple-model {spec}: no models found"); }
    let mut seen = std::collections::HashSet::new();
    for m in &mut out {
        let base = m.id.clone();
        let mut k = 2;
        while !seen.insert(m.id.clone()) { m.id = format!("{base}-{k}"); k += 1; }
    }
    Ok(out)
}
