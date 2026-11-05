//! `-ot` / `--override-tensor <regex>=<buffer>` (llama.cpp): place the
//! tensors whose name matches on a device. inx places at the granularity it
//! owns, routed-expert slabs: `=CPU` keeps them in host RAM (what
//! `--cpu-moe` / `--n-cpu-moe` do), `=CUDA0` / `=GPU` keeps them in VRAM.
//! A rule matching anything else is reported once, never silently ignored.

use std::sync::OnceLock;

struct Rule { re: regex::Regex, host: bool, src: String }

fn rules() -> &'static [Rule] {
    static R: OnceLock<Vec<Rule>> = OnceLock::new();
    R.get_or_init(|| {
        let spec = std::env::var("INX_OVERRIDE_TENSOR").unwrap_or_default();
        spec.split(',').map(str::trim).filter(|s| !s.is_empty()).filter_map(|r| {
            let (pat, dev) = r.rsplit_once('=')?;
            let host = match dev.trim().to_ascii_uppercase().as_str() {
                "CPU" | "HOST" => true,
                d if d.starts_with("CUDA") || d == "GPU" => false,
                d => { eprintln!("[ot] {r}: unknown buffer '{d}' (CPU, CUDA0, GPU)"); return None; }
            };
            match regex::Regex::new(pat) {
                Ok(re) => Some(Rule { re, host, src: r.to_string() }),
                Err(e) => { eprintln!("[ot] {r}: bad regex: {e}"); None }
            }
        }).collect()
    })
}

/// The placement `-ot` asks for this tensor: `Some(true)` host RAM,
/// `Some(false)` GPU, `None` no rule matches (first match wins, as llama.cpp).
pub fn host_for(name: &str) -> Option<bool> {
    rules().iter().find(|r| r.re.is_match(name)).map(|r| r.host)
}

/// After loading: name the rules that matched tensors inx does not place
/// per tensor (everything but routed experts), once.
pub fn report_unplaced<'a>(names: impl Iterator<Item = &'a String>) {
    static DONE: OnceLock<()> = OnceLock::new();
    if rules().is_empty() || DONE.set(()).is_err() { return; }
    let mut seen = std::collections::BTreeSet::new();
    for n in names {
        if n.contains("_exps.") { continue; }
        if let Some(r) = rules().iter().find(|r| r.re.is_match(n)) { seen.insert(r.src.clone()); }
    }
    for r in seen {
        eprintln!("[ot] {r}: matches non-expert tensors, which inx places per layer (-ngl / --pof), not per tensor; left as is");
    }
}
