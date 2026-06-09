//! MITM correctness hook — instant per-op GPU-vs-CPU bug catch.
//!
//! The CPU forward (`llama.rs`) is the trusted f32 oracle. When `INFERNIX_MITM=1`
//! it captures every op's output (last sequence position) into a shared store
//! keyed by a stable label ("layer0.q_proj", "layer3.attn_out", ...). The GPU
//! forward (`llama_cuda.rs`) then downloads each op's buffer and compares it
//! against the matching CPU reference, printing cosine similarity + max abs error
//! in forward order. The FIRST op whose cosine falls below threshold is the
//! culprit kernel — everything downstream inherits its corruption.
//!
//! Usage: run the same prompt through both paths in one process (see `main.rs`
//! CPU-oracle block). Capture CPU refs first, set the target position, then run
//! the GPU forward; divergences print live.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// cosine below this at an op = structural divergence (the bug), not quant noise.
const DIVERGE_COS: f64 = 0.99;
/// cosine in [DIVERGE_COS, MINOR_COS) = worth noting (precision drift), not fatal.
const MINOR_COS: f64 = 0.9995;

static ENABLED: OnceLock<bool> = OnceLock::new();
static TARGET_POS: AtomicUsize = AtomicUsize::new(0);
static FIRST_DIVERGENCE_FOUND: AtomicBool = AtomicBool::new(false);
/// Monotonic op counter so prints reflect true forward order across layers.
static OP_SEQ: AtomicI64 = AtomicI64::new(0);

fn store() -> &'static Mutex<HashMap<String, Vec<f32>>> {
    static STORE: OnceLock<Mutex<HashMap<String, Vec<f32>>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// True when correctness MITM is on (`INFERNIX_MITM=1`). Cached after first read.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("INFERNIX_MITM").is_ok())
}

/// Position the GPU should compare against — the CPU captures only this position.
pub fn set_target_pos(pos: usize) {
    TARGET_POS.store(pos, Ordering::Relaxed);
}

fn target_pos() -> usize {
    TARGET_POS.load(Ordering::Relaxed)
}

/// Reset between prompts: drop refs, re-arm first-divergence banner, zero seq.
pub fn reset() {
    if let Ok(mut s) = store().lock() {
        s.clear();
    }
    FIRST_DIVERGENCE_FOUND.store(false, Ordering::Relaxed);
    OP_SEQ.store(0, Ordering::Relaxed);
}

/// CPU oracle side: record this op's output for `label` (last-position slice).
pub fn capture(label: &str, data: &[f32]) {
    if !enabled() {
        return;
    }
    if let Ok(mut s) = store().lock() {
        s.insert(label.to_string(), data.to_vec());
    }
}

fn metrics(gpu: &[f32], cpu: &[f32]) -> (f64, f32, usize, usize, usize) {
    let n = gpu.len().min(cpu.len());
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nc = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut max_abs_idx = 0usize;
    let (mut gi, mut gmax) = (0usize, f32::NEG_INFINITY);
    let (mut ci, mut cmax) = (0usize, f32::NEG_INFINITY);
    for i in 0..n {
        let (a, b) = (gpu[i], cpu[i]);
        dot += a as f64 * b as f64;
        ng += (a as f64) * (a as f64);
        nc += (b as f64) * (b as f64);
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
            max_abs_idx = i;
        }
        if a > gmax {
            gmax = a;
            gi = i;
        }
        if b > cmax {
            cmax = b;
            ci = i;
        }
    }
    let cos = if ng > 0.0 && nc > 0.0 {
        dot / (ng.sqrt() * nc.sqrt())
    } else if ng == 0.0 && nc == 0.0 {
        1.0
    } else {
        0.0
    };
    (cos, max_abs, max_abs_idx, gi, ci)
}

/// GPU side: compare this op's downloaded buffer against the CPU reference.
/// No-op unless MITM is on, `pos` is the target position, and a ref exists.
/// Prints one line per op in forward order; the first divergence gets a banner.
pub fn compare_at(label: &str, gpu: &[f32], pos: usize) {
    if !enabled() || pos != target_pos() {
        return;
    }
    let cpu = match store().lock() {
        Ok(s) => match s.get(label) {
            Some(v) => v.clone(),
            None => return,
        },
        Err(_) => return,
    };

    let seq = OP_SEQ.fetch_add(1, Ordering::Relaxed);

    // GPU shared scratch buffers are sized to the largest op (intermediate dim);
    // a hidden-dim op writes only the first cpu.len() elements, the tail is stale.
    // Compare the valid overlap. Only a GPU buffer SHORTER than the ref is a real
    // length error.
    if gpu.len() < cpu.len() {
        eprintln!(
            "  [MITM] #{:03} {:28} LEN TOO SHORT gpu={} cpu={}",
            seq,
            label,
            gpu.len(),
            cpu.len()
        );
        return;
    }
    let gpu = &gpu[..cpu.len()];

    let (cos, max_abs, max_abs_idx, gi, ci) = metrics(gpu, &cpu);
    let mark = if cos < DIVERGE_COS {
        "DIVERGE"
    } else if cos < MINOR_COS {
        "~minor "
    } else {
        "ok     "
    };

    eprintln!(
        "  [MITM] #{:03} {:28} {} cos={:.6} maxabs={:.5}@{} argmax g={} c={}",
        seq, label, mark, cos, max_abs, max_abs_idx, gi, ci
    );

    if cos < DIVERGE_COS && !FIRST_DIVERGENCE_FOUND.swap(true, Ordering::Relaxed) {
        eprintln!("  ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        eprintln!("  ┃ [MITM] FIRST DIVERGENCE at '{}' (cos={:.6})", label, cos);
        eprintln!("  ┃ This op's kernel is the bug — downstream ops inherit it.");
        let k = gpu.len().min(8);
        let g: Vec<String> = gpu[..k].iter().map(|v| format!("{:.4}", v)).collect();
        let c: Vec<String> = cpu[..k].iter().map(|v| format!("{:.4}", v)).collect();
        eprintln!("  ┃   gpu[..{}] = [{}]", k, g.join(", "));
        eprintln!("  ┃   cpu[..{}] = [{}]", k, c.join(", "));
        // Also show the worst element so layout bugs (wrong index) are obvious.
        eprintln!(
            "  ┃   worst @ {}: gpu={:.4} cpu={:.4}",
            max_abs_idx, gpu[max_abs_idx], cpu[max_abs_idx]
        );
        eprintln!("  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    }
}
