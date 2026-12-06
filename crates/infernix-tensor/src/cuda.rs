//! CUDA tensor storage and kernel launcher — cudarc 0.19 API.

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaContext, CudaStream, CudaSlice};
#[cfg(feature = "cuda")]
use cudarc::nvrtc::safe::compile_ptx_with_opts;
#[cfg(feature = "cuda")]
use std::sync::Arc;

// ─────────────────────── MITM kernel-launch tracer ───────────────────────
//
// Every kernel launch in the engine is preceded by
// `ctx.get_module(m)?.load_function(k)?`, so hooking `load_function` catches
// every launch without touching the ~85 launch sites. `get_module` returns a
// `TracedModule` whose inherent `load_function` records the (module, kernel)
// pair and then delegates; `Deref` keeps every other `CudaModule` method
// available, so the wrapper is source-compatible with the raw Arc.
//
// This exists because nsys cannot answer "which kernels does THIS model fire,
// and how many times per token" without a profiling run, and because inside a
// captured CUDA graph the launch is replayed rather than re-issued — the trace
// records the capture, which is exactly what you want when verifying that
// arch/format-gated kernel loading pruned what it claimed to prune.
//
//   INFERNIX_TRACE_LAUNCH=1       counts per (module, kernel)
//   INFERNIX_TRACE_LAUNCH=order   counts + the ordered launch sequence
//
// Disabled cost is one relaxed atomic load per launch.

/// Set once at startup from the env; a relaxed load gates the whole tracer.
#[cfg(feature = "cuda")]
pub static TRACE_LAUNCH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "cuda")]
static TRACE_ORDER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct LaunchTrace {
    /// (phase, module, kernel) -> times the function was resolved for launch.
    ///
    /// Phase matters more than it looks. Decode runs from a captured CUDA
    /// graph, so `load_function` fires only while the graph is being CAPTURED,
    /// never on replay. That makes the `decode-graph` phase count exactly the
    /// per-token kernel budget — the number this engine is trying to drive
    /// down — while `prefill` and `decode-warmup` counts scale with prompt
    /// length and would otherwise swamp it.
    pub counts: std::collections::HashMap<(String, String, String), u64>,
    /// Ordered launch sequence; only populated under `=order`.
    pub order: Vec<(String, String, String)>,
    /// Per-phase invocation counts, for dividing into a per-step budget.
    pub steps: std::collections::HashMap<String, u64>,
    /// Every module brought online: (phase, module, nvrtc?, cost).
    ///
    /// The point of recording the phase is that a compile outside `startup` is
    /// a stall charged to a live token. Arch/format/model gating is supposed to
    /// decide the whole module set before the first forward pass; anything that
    /// shows up later means a gate was missed and the resolver fell back to a
    /// lazy NVRTC invocation mid-generation.
    pub compiles: Vec<(String, String, bool, std::time::Duration)>,
}

/// Note a module coming online. `nvrtc` distinguishes a real source compile
/// from loading a pre-built PTX file.
#[cfg(feature = "cuda")]
pub fn mitm_record_compile(name: &str, cost: std::time::Duration, nvrtc: bool) {
    use std::sync::atomic::Ordering;
    if !TRACE_LAUNCH.load(Ordering::Relaxed) { return; }
    let phase = cur_phase();
    trace_cell().lock().unwrap()
        .compiles.push((phase, name.to_string(), nvrtc, cost));
}

#[cfg(feature = "cuda")]
static TRACE: std::sync::OnceLock<std::sync::Mutex<LaunchTrace>> = std::sync::OnceLock::new();

#[cfg(feature = "cuda")]
fn trace_cell() -> &'static std::sync::Mutex<LaunchTrace> {
    TRACE.get_or_init(|| std::sync::Mutex::new(LaunchTrace::default()))
}

/// Read `INFERNIX_TRACE_LAUNCH` and arm the tracer. Idempotent.
#[cfg(feature = "cuda")]
pub fn mitm_init_from_env() {
    use std::sync::atomic::Ordering;
    match std::env::var("INFERNIX_TRACE_LAUNCH") {
        Ok(v) if !v.is_empty() && v != "0" && v != "false" => {
            TRACE_LAUNCH.store(true, Ordering::Relaxed);
            if v == "order" {
                TRACE_ORDER.store(true, Ordering::Relaxed);
            }
            eprintln!("[mitm] kernel-launch trace armed (mode={v})");
        }
        _ => {}
    }
}

/// The phase launches are currently attributed to.
#[cfg(feature = "cuda")]
static PHASE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

#[cfg(feature = "cuda")]
fn cur_phase() -> String {
    let p = PHASE.lock().unwrap();
    if p.is_empty() { "startup".to_string() } else { p.clone() }
}

/// While pinned, `mitm_phase` is ignored — used to hold one label across a
/// region (CUDA graph capture) whose inner code sets its own phase.
#[cfg(feature = "cuda")]
static PHASE_PINNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Attribute subsequent launches to `phase` and count one step of it.
/// Cheap no-op unless the tracer is armed, and ignored while pinned.
#[cfg(feature = "cuda")]
pub fn mitm_phase(phase: &str) {
    use std::sync::atomic::Ordering;
    if !TRACE_LAUNCH.load(Ordering::Relaxed) { return; }
    if PHASE_PINNED.load(Ordering::Relaxed) { return; }
    *PHASE.lock().unwrap() = phase.to_string();
    *trace_cell().lock().unwrap().steps.entry(phase.to_string()).or_insert(0) += 1;
}

/// Phase that was current when `mitm_phase_pin` was called, restored on unpin.
/// Without this the pinned label leaks forward and every subsequent launch
/// (per-token embedding lookup, argmax) is misattributed to the pinned phase.
#[cfg(feature = "cuda")]
static PHASE_SAVED: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Force `phase` and ignore nested `mitm_phase` calls until `mitm_phase_unpin`.
#[cfg(feature = "cuda")]
pub fn mitm_phase_pin(phase: &str) {
    use std::sync::atomic::Ordering;
    if !TRACE_LAUNCH.load(Ordering::Relaxed) { return; }
    let mut cur = PHASE.lock().unwrap();
    *PHASE_SAVED.lock().unwrap() = cur.clone();
    *cur = phase.to_string();
    drop(cur);
    *trace_cell().lock().unwrap().steps.entry(phase.to_string()).or_insert(0) += 1;
    PHASE_PINNED.store(true, Ordering::Relaxed);
}

#[cfg(feature = "cuda")]
pub fn mitm_phase_unpin() {
    use std::sync::atomic::Ordering;
    if !TRACE_LAUNCH.load(Ordering::Relaxed) { return; }
    PHASE_PINNED.store(false, Ordering::Relaxed);
    *PHASE.lock().unwrap() = PHASE_SAVED.lock().unwrap().clone();
}

/// Mark a forward-pass boundary so per-token counts can be derived.
#[cfg(feature = "cuda")]
pub fn mitm_mark_step() {
    mitm_phase("decode");
}

/// Consume the trace and print a per-kernel report. `label` names the phase.
#[cfg(feature = "cuda")]
pub fn mitm_report(label: &str) {
    use std::sync::atomic::Ordering;
    if !TRACE_LAUNCH.load(Ordering::Relaxed) { return; }
    let t = trace_cell().lock().unwrap();
    eprintln!("\n[mitm] === launch trace: {label} ===");
    eprintln!("[mitm] NOTE: counts are kernels ISSUED to the driver. Decode replays a\n\
               [mitm]       captured CUDA graph, so the 'decode-graph' phase below is one\n\
               [mitm]       full token's kernel budget; replayed tokens re-issue nothing.");

    // Phases in a fixed, meaningful order; unknown phases appended.
    let mut phases: Vec<String> = t.counts.keys().map(|(p, _, _)| p.clone()).collect();
    phases.sort();
    phases.dedup();
    let rank = |p: &str| match p {
        "startup" => 0, "prefill" => 1, "decode-warmup" => 2,
        "decode-graph" => 3, "decode-replay" => 4, "decode" => 5, _ => 6,
    };
    phases.sort_by_key(|p| (rank(p), p.clone()));

    for phase in &phases {
        let steps = t.steps.get(phase).copied().unwrap_or(0);
        let mut rows: Vec<_> = t.counts.iter()
            .filter(|((p, _, _), _)| p == phase)
            .map(|((_, m, k), n)| (m, k, *n))
            .collect();
        // Heaviest launch count first — that is the thing worth fusing away.
        rows.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)).then(a.1.cmp(b.1)));
        let total: u64 = rows.iter().map(|r| r.2).sum();
        eprintln!("[mitm]");
        eprintln!("[mitm] -- phase '{phase}' ({steps} invocations, {} distinct kernels) --",
                  rows.len());
        if steps > 0 {
            eprintln!("[mitm] {:>9}  {:>9}  {:<26} {}", "launches", "per-inv", "module", "kernel");
        } else {
            eprintln!("[mitm] {:>9}  {:>9}  {:<26} {}", "launches", "", "module", "kernel");
        }
        for (m, k, n) in &rows {
            if steps > 0 {
                eprintln!("[mitm] {:>9}  {:>9.2}  {:<26} {}", n, *n as f64 / steps as f64, m, k);
            } else {
                eprintln!("[mitm] {:>9}  {:>9}  {:<26} {}", n, "", m, k);
            }
        }
        if steps > 0 {
            eprintln!("[mitm] {:>9}  {:>9.2}  {:<26} TOTAL", total, total as f64 / steps as f64, "");
        } else {
            eprintln!("[mitm] {:>9}  {:>9}  {:<26} TOTAL", total, "", "");
        }
    }
    // --- Module gating audit -------------------------------------------
    // Two failure modes the arch/format/model gates are supposed to prevent:
    //   1. a module compiled but never launched  -> wasted NVRTC at load
    //   2. a module compiled outside 'startup'   -> NVRTC stall on a live token
    // Both are "kernel overhead" in the sense that matters; neither shows up
    // in a timing profile as anything but unexplained latency.
    if !t.compiles.is_empty() {
        let launched: std::collections::HashSet<&String> =
            t.counts.keys().map(|(_, m, _)| m).collect();
        let mut wasted: Vec<(&String, std::time::Duration)> = Vec::new();
        let mut late: Vec<(&String, &String, std::time::Duration)> = Vec::new();
        let mut total = std::time::Duration::ZERO;
        for (phase, name, _nvrtc, cost) in &t.compiles {
            total += *cost;
            if !launched.contains(name) { wasted.push((name, *cost)); }
            if phase != "startup" { late.push((phase, name, *cost)); }
        }
        eprintln!("[mitm]");
        eprintln!("[mitm] -- module gating audit ({} modules, {:.1} ms total compile) --",
                  t.compiles.len(), total.as_secs_f64() * 1e3);
        if late.is_empty() {
            eprintln!("[mitm]   OK: every module compiled during 'startup' \
                       (no NVRTC stall on a live token)");
        } else {
            late.sort_by(|a, b| b.2.cmp(&a.2));
            eprintln!("[mitm]   LATE COMPILES ({}) -- these stall a live token:", late.len());
            for (phase, name, cost) in &late {
                eprintln!("[mitm]     {:>8.1} ms  [{}] {}", cost.as_secs_f64() * 1e3, phase, name);
            }
        }
        if wasted.is_empty() {
            eprintln!("[mitm]   OK: every compiled module was launched \
                       (gating pruned exactly what it should)");
        } else {
            wasted.sort_by(|a, b| b.1.cmp(&a.1));
            let sum: std::time::Duration = wasted.iter().map(|w| w.1).sum();
            eprintln!("[mitm]   COMPILED BUT NEVER LAUNCHED ({}, {:.1} ms wasted at load):",
                      wasted.len(), sum.as_secs_f64() * 1e3);
            for (name, cost) in &wasted {
                eprintln!("[mitm]     {:>8.1} ms  {}", cost.as_secs_f64() * 1e3, name);
            }
        }
    }

    if TRACE_ORDER.load(Ordering::Relaxed) && !t.order.is_empty() {
        eprintln!("[mitm] --- ordered sequence ({} entries) ---", t.order.len());
        for (i, (p, m, k)) in t.order.iter().enumerate() {
            eprintln!("[mitm] {:>6}  [{}] {}::{}", i, p, m, k);
        }
    }
}

/// A `CudaModule` that records which kernels get resolved for launch.
#[cfg(feature = "cuda")]
pub struct TracedModule {
    inner: Arc<cudarc::driver::safe::CudaModule>,
    name: String,
}

#[cfg(feature = "cuda")]
impl TracedModule {
    /// Resolve a kernel, recording the launch. Shadows the inherent
    /// `CudaModule::load_function` reached through `Deref` (inherent methods
    /// win over deref), so existing call sites are traced unchanged.
    pub fn load_function(&self, kernel: &str)
        -> Result<cudarc::driver::safe::CudaFunction, cudarc::driver::DriverError>
    {
        use std::sync::atomic::Ordering;
        if TRACE_LAUNCH.load(Ordering::Relaxed) {
            let phase = cur_phase();
            let mut t = trace_cell().lock().unwrap();
            *t.counts.entry((phase.clone(), self.name.clone(), kernel.to_string()))
                .or_insert(0) += 1;
            if TRACE_ORDER.load(Ordering::Relaxed) {
                t.order.push((phase, self.name.clone(), kernel.to_string()));
            }
        }
        self.inner.load_function(kernel)
    }
}

#[cfg(feature = "cuda")]
impl std::ops::Deref for TracedModule {
    type Target = Arc<cudarc::driver::safe::CudaModule>;
    fn deref(&self) -> &Self::Target { &self.inner }
}

/// CUDA device context.
#[cfg(feature = "cuda")]
pub struct CudaContextWrapper {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub stream_q: Option<Arc<CudaStream>>,
    pub stream_k: Option<Arc<CudaStream>>,
    pub stream_v: Option<Arc<CudaStream>>,
    pub stream_q_event: Option<cudarc::driver::safe::CudaEvent>,
    pub stream_k_event: Option<cudarc::driver::safe::CudaEvent>,
    pub stream_v_event: Option<cudarc::driver::safe::CudaEvent>,
    modules: std::sync::RwLock<std::collections::HashMap<String, Arc<cudarc::driver::safe::CudaModule>>>,
    /// Optional artifacts already found stale (or unreadable) this session, so
    /// `ensure_optional_module` does not re-read and re-warn on every lookup.
    optional_denied: std::sync::RwLock<std::collections::HashSet<String>>,
}

/// Directory holding the checked-in `.ptx` artifacts and the `.cu` sources
/// they were compiled from. One definition: the two kernel loaders used to
/// each carry their own `concat!`.
#[cfg(feature = "cuda")]
pub const KERNEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/cuda/kernels");

/// Modules that ship a checked-in `.ptx` but have **no** always-load site —
/// nothing asked for them at startup, so they were dead bytes in the tree.
/// They are now bound lazily: the first `has_module` / `get_module` of one of
/// these names loads the artifact instead of returning `None`, and it goes
/// through [`CudaContextWrapper::load_ptx_file_checked`] so a file that has
/// drifted from its `.cu` is refused rather than trusted.
///
/// `(module name, artifact file, manifest the artifact must still have)`.
/// The manifest is the reviewable form of that module's ABI — one `name:argc`
/// per entry. `cargo test -p infernix-tensor --features cuda` asserts it
/// against both the `.ptx` on disk and its sibling `.cu`, so editing either
/// source without updating this line fails the test.
#[cfg(feature = "cuda")]
pub const OPTIONAL_PTX_ARTIFACTS: &[(&str, &str, &str)] = &[
    ("gemv_f32", "gemv_f32.ptx", "gemv_f32:5"),
];

/// Compute capability `(major, minor)` of CUDA device `ordinal`, queried
/// through the driver lib cudarc has already dlopened (`cuDeviceGet` +
/// `cuDeviceGetAttribute`). Works without a context; every driver since the
/// 2.x era supports both entry points. `None` when the driver or the device
/// cannot be reached - callers keep their legacy fallback paths.
#[cfg(feature = "cuda")]
pub fn device_compute_capability(ordinal: usize) -> Option<(u32, u32)> {
    use cudarc::driver::sys;
    unsafe {
        let mut device: sys::CUdevice = 0;
        if sys::cuDeviceGet(&mut device, ordinal as i32) != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        let (mut major, mut minor) = (0i32, 0i32);
        if sys::cuDeviceGetAttribute(
            &mut major,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        ) != sys::CUresult::CUDA_SUCCESS
        {
            return None;
        }
        if sys::cuDeviceGetAttribute(
            &mut minor,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        ) != sys::CUresult::CUDA_SUCCESS
        {
            return None;
        }
        Some((major as u32, minor as u32))
    }
}

/// PTX target (`sm_XX`) for a compute-capability pair. This is the single
/// mapping used everywhere a driver-verifiable arch is needed: NVRTC's
/// `--gpu-architecture` in [`CudaContextWrapper::load_ptx`] and artifact
/// regeneration. Unknown generations fall back to `sm_80`, the widest
/// JIT-compatible baseline for Ampere-and-later drivers.
#[cfg(feature = "cuda")]
pub fn arch_from_cc(major: u32, minor: u32) -> &'static str {
    match (major, minor) {
        (3, 0) => "sm_30",
        (3, 2) => "sm_32",
        (3, 5) => "sm_35",
        (3, 7) => "sm_37",
        (5, 0) => "sm_50",
        (5, 2) => "sm_52",
        (5, 3) => "sm_53",
        (6, 0) => "sm_60",
        (6, 1) => "sm_61",
        (6, 2) => "sm_62",
        (7, 0) => "sm_70",
        (7, 2) => "sm_72",
        (7, 5) => "sm_75",
        (8, 0) => "sm_80",
        (8, 6) => "sm_86",
        (8, 7) => "sm_87",
        (8, 9) => "sm_89",
        (9, 0) => "sm_90",
        (10, 0) => "sm_100",
        (10, 3) => "sm_103",
        (12, 0) => "sm_120",
        // Unknown future cc: keep the previous default. It JITs everywhere
        // Ampere-and-later, which is where an unmapable cc can appear.
        _ => "sm_80",
    }
}

#[cfg(feature = "cuda")]
impl CudaContextWrapper {
    pub fn new(device_ordinal: usize) -> Result<Self, String> {
        let ctx = CudaContext::new(device_ordinal)
            .map_err(|e| format!("CUDA device {} failed: {}", device_ordinal, e))?;
        // CRITICAL for CUDA graph capture:
        // cudarc's event_tracking=true + new_stream() triggers is_managing_stream_synchronization(),
        // which makes device_ptr()/device_ptr_mut() call stream.wait(read/write) events.
        // During graph capture, these waits create dependencies on uncaptured work (Error 905),
        // and record_err() swallows the error, silently invalidating the capture (Error 901).
        // Since we only use ONE stream for everything, cross-stream sync is unnecessary.
        unsafe { ctx.disable_event_tracking(); }
        // Arm the MITM launch tracer before any module is loaded, so the very
        // first kernel resolution is recorded.
        mitm_init_from_env();
        // Non-blocking stream — stream 0 is forbidden for graph capture (Error 900).
        let stream = ctx.new_stream()
            .map_err(|e| format!("Failed to create non-blocking CUDA stream: {}", e))?;
        Ok(Self {
            ctx,
            stream,
            stream_q: None,
            stream_k: None,
            stream_v: None,
            stream_q_event: None,
            stream_k_event: None,
            stream_v_event: None,
            modules: std::sync::RwLock::new(std::collections::HashMap::new()),
            optional_denied: std::sync::RwLock::new(std::collections::HashSet::new()),
        })
    }

    /// Create a blocking CUDA stream suitable for graph capture.
    pub fn new_blocking_stream(&self) -> Result<Arc<CudaStream>, String> {
        self.ctx.new_stream().map_err(|e| format!("Stream creation failed: {}", e))
    }

    /// Detect this device's compute capability as an NVRTC arch string
    /// (e.g. "sm_70"). Volta (sm_70) through Blackwell (sm_120) are the
    /// supported range; anything newer compiles at the highest known minor of
    /// its major so forward compatibility rides NVIDIA's JIT fallback.
    ///
    /// The old code hard-coded `sm_80` for every GPU. That works through PTX
    /// forward-compat on sm_86/sm_89, but Volta (sm_70) devices CANNOT JIT
    /// sm_80 PTX (driver rejects compute_80 IR), and per-arch compilation
    /// leaves SASS-level scheduling on the table for everything else.
    pub fn detected_arch(&self) -> &'static str {
        // Compute capability read straight from the driver is the ground
        // truth: it works for any GPU generation regardless of the marketing
        // name, needs no context, and guarantees the arch we NVRTC-emit is
        // something the driver's own ptxas knows how to JIT. The name table
        // below missed Kepler/Maxwell/Pascal entirely, so a GT 710 fell into
        // the `sm_80` default and every inline-NVRTC module failed to load on
        // driver 470 with CUDA_ERROR_INVALID_PTX (issue #2).
        if let Some((major, minor)) = device_compute_capability(0) {
            return arch_from_cc(major, minor);
        }

        // cudarc keeps `cu_device` crate-private and the driver query above
        // failed (no libcuda / no device) — fall back to mapping the device
        // NAME; every NVIDIA name embeds the generation ("RTX 4060" -> Ada
        // sm_89, "V100" -> Volta sm_70, "H100" -> Hopper sm_90, "RTX 5090" ->
        // Blackwell sm_120). Unknown names fall back to sm_80, which every
        // Ampere+ driver JITs.
        let name = self.ctx.name().unwrap_or_default().to_lowercase();
        let has = |k: &str| name.contains(k);
        let arch = if has("gt 7") || has("gtx 7") || has("gk") || has("kepler") || has("titan z") {
            "sm_35"
        } else if has("gt 8") || has("gt 9") || has("gtx 9") || has("gt 750") || has("gtx 745") || has("maxwell") || has("gm") {
            "sm_52"
        } else if has("v100") || has("volta") || has("titan v") {
            "sm_70"
        } else if has("t4") || has("turing") || (has("gtx 16") || has("gtx 20")) || has("mx450") {
            "sm_75"
        } else if has("gtx 10") || has("pascal") || has("p100") || has("p40") || has("p4 ") {
            "sm_61"
        } else if has("a100") || has("a30") || has("a40") || has("a10") || has("a2") || has("a16") || has("ampere") || has("ga100") || has("ga10") {
            "sm_80"
        } else if has("rtx 30") || has("3060") || has("3070") || has("3080") || has("3090") || has("a6000") || has("cmp") {
            "sm_86"
        } else if has("rtx 40") || has("4060") || has("4070") || has("4080") || has("4090") || has("l4") || has("l40") || has("ada") {
            "sm_89"
        } else if has("rtx 50") || has("5060") || has("5070") || has("5080") || has("5090") || has("b100") || has("b200") || has("blackwell") || has("grace") {
            "sm_120"
        } else if has("h100") || has("h200") || has("hopper") || has("gh200") {
            "sm_90"
        } else {
            // Unknown: sm_80 is the widest JIT-compatible baseline for
            // Ampere-and-later drivers.
            "sm_80"
        };
        arch
    }

    pub fn load_ptx(&self, name: &str, ptx_source: &str) -> Result<(), String> {
        let arch = self.detected_arch();
        let opts = cudarc::nvrtc::safe::CompileOptions {
            arch: Some(arch),
            use_fast_math: Some(true),
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let ptx = compile_ptx_with_opts(ptx_source, opts)
            .map_err(|e| format!("PTX compile failed for {}: {}", name, e))?;
        let module = self.ctx.load_module(ptx)
            .map_err(|e| format!("Load PTX failed for {}: {}", name, e))?;
        mitm_record_compile(name, t0.elapsed(), true);
        self.modules.write().unwrap().insert(name.to_string(), module);
        Ok(())
    }

    /// Load a pre-compiled PTX file from disk.
    pub fn load_ptx_file(&self, name: &str, path: &str) -> Result<(), String> {
        let ptx_src = std::fs::read_to_string(path)
            .map_err(|e| format!("Read PTX file {}: {}", path, e))?;
        let t0 = std::time::Instant::now();
        let ptx = cudarc::nvrtc::safe::Ptx::from_src(&ptx_src);
        let module = self.ctx.load_module(ptx)
            .map_err(|e| format!("Load PTX module {}: {}", path, e))?;
        mitm_record_compile(name, t0.elapsed(), false);
        self.modules.write().unwrap().insert(name.to_string(), module);
        Ok(())
    }

    /// Load a checked-in PTX file **only if it is still the compiled form of
    /// `inline_source`**.
    ///
    /// The `.ptx` files under `src/cuda/kernels/` are precompiled artifacts of
    /// the inline NVRTC sources in this module; they exist purely to skip an
    /// NVRTC pass at startup. Every launch site pushes its arguments according
    /// to the *inline* signature, so a checked-in PTX that has drifted — a
    /// kernel renamed or removed, or a parameter added (e.g.
    /// `flash_attn_decode_f32` gaining `kv_stride`) — would still resolve under
    /// `load_function` and then read its arguments misaligned. That failure is
    /// silent and numerical, not a load error: the stale `flash_attn.ptx` here
    /// turned GPT-2's attention output into exact zeros.
    ///
    /// Returns `Ok(false)` when the file was skipped as stale, which leaves the
    /// caller's `if !has_module(..) { load_ptx(inline) }` fallback to compile
    /// the up-to-date source instead.
    pub fn load_ptx_file_checked(
        &self, name: &str, path: &str, inline_source: &str,
    ) -> Result<bool, String> {
        let ptx_src = std::fs::read_to_string(path)
            .map_err(|e| format!("Read PTX file {}: {}", path, e))?;
        let disk = kernel_manifest(&ptx_src);
        let want = kernel_manifest(inline_source);
        if disk != want {
            tracing::warn!(
                "stale PTX {name} at {path}: entries [{disk}] != source [{want}] \
                 — skipping it, recompiling the inline source"
            );
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let ptx = cudarc::nvrtc::safe::Ptx::from_src(&ptx_src);
        let module = self.ctx.load_module(ptx)
            .map_err(|e| format!("Load PTX module {}: {}", path, e))?;
        mitm_record_compile(name, t0.elapsed(), false);
        self.modules.write().unwrap().insert(name.to_string(), module);
        Ok(true)
    }

    /// Load `name`, preferring the checked-in `{name}.ptx` when one exists and
    /// still matches `source`; otherwise NVRTC-compile `source`.
    ///
    /// Drop-in for the `if !has_module(name) { load_ptx(name, source) }` pattern
    /// that both kernel loaders spelled by hand: one place now decides whether
    /// a precompiled artifact is used, and a drifted one is never loaded.
    /// Idempotent — returns immediately if the module is already in memory.
    pub fn load_kernel(&self, name: &str, source: &str) -> Result<(), String> {
        if self.modules.read().unwrap().contains_key(name) {
            return Ok(());
        }
        let path = format!("{KERNEL_DIR}/{name}.ptx");
        if std::path::Path::new(&path).exists() {
            match self.load_ptx_file_checked(name, &path, source) {
                Ok(true) => return Ok(()),
                // Stale relative to `source` — NVRTC the current one instead.
                Ok(false) => {}
                Err(e) => tracing::warn!("precompiled {name} unusable ({e}) — compiling instead"),
            }
        }
        self.load_ptx(name, source)
    }

    /// Bind one of the [`OPTIONAL_PTX_ARTIFACTS`] on first request for its
    /// module name. No-op for any other name, for modules already in memory,
    /// and for files already refused this session (so the warning fires once).
    fn ensure_optional_module(&self, name: &str) {
        let Some((_, file, want)) = OPTIONAL_PTX_ARTIFACTS.iter().find(|e| e.0 == name) else {
            return;
        };
        if self.modules.read().unwrap().contains_key(name)
            || self.optional_denied.read().unwrap().contains(name)
        {
            return;
        }
        let path = format!("{KERNEL_DIR}/{file}");
        let loaded = std::fs::read_to_string(&path)
            .map_err(|e| format!("Read PTX file {path}: {e}"))
            .and_then(|src| {
                let got = kernel_manifest(&src);
                if got != *want {
                    return Err(format!("stale: entries [{got}] != expected [{want}]"));
                }
                let t0 = std::time::Instant::now();
                let module = self
                    .ctx
                    .load_module(cudarc::nvrtc::safe::Ptx::from_src(&src))
                    .map_err(|e| format!("Load PTX module {path}: {e}"))?;
                mitm_record_compile(name, t0.elapsed(), false);
                Ok(module)
            });
        match loaded {
            Ok(module) => {
                self.modules.write().unwrap().insert(name.to_string(), module);
            }
            Err(e) => {
                tracing::warn!("optional kernel module {name} unavailable: {e}");
                self.optional_denied.write().unwrap().insert(name.to_string());
            }
        }
    }

    /// Check if a module is loaded.
    pub fn has_module(&self, name: &str) -> bool {
        if self.modules.read().unwrap().contains_key(name) {
            return true;
        }
        self.ensure_optional_module(name);
        self.modules.read().unwrap().contains_key(name)
    }

    /// Fetch a module for launching. Returns a `TracedModule` so that the
    /// `.load_function(k)` every call site already performs is recorded by the
    /// MITM tracer. `Deref` exposes the underlying `CudaModule` unchanged.
    pub fn get_module(&self, name: &str) -> Option<TracedModule> {
        if let Some(inner) = self.modules.read().unwrap().get(name).cloned() {
            return Some(TracedModule { inner, name: name.to_string() });
        }
        // Miss path only: bind a lazily-loaded optional artifact, then retry.
        self.ensure_optional_module(name);
        self.modules.read().unwrap().get(name).cloned()
            .map(|inner| TracedModule { inner, name: name.to_string() })
    }

    /// Untraced module fetch. Used by `try_load_kernel`'s availability probe,
    /// which resolves a function only to test that it exists — counting that
    /// as a launch would inflate every traced kernel by its probe count.
    pub fn get_module_raw(&self, name: &str) -> Option<Arc<cudarc::driver::safe::CudaModule>> {
        if let Some(m) = self.modules.read().unwrap().get(name).cloned() {
            return Some(m);
        }
        self.ensure_optional_module(name);
        self.modules.read().unwrap().get(name).cloned()
    }

    /// Try to load a kernel from a chain of `(module_name, ptx_source)`
    /// candidates, in order. The first one that NVRTC-compiles + module-loads
    /// wins; any failure causes a `[kernel] standalone X failed → falling
    /// back` log line and the next candidate in the chain is tried.
    ///
    /// Caller layout:
    /// ```ignore
    /// ctx.try_load_kernel("add_into_split_f32", &[
    ///     // Preferred: small standalone module with just this one function
    ///     ("elementwise_add_into_split", ELEMENTWISE_ADD_INTO_SPLIT_KERNEL),
    ///     // Fallback: the giant elementwise module with all 9 functions
    ///     ("elementwise", ELEMENTWISE_KERNEL),
    /// ])?;
    /// ```
    ///
    /// Returns the module name that succeeded, so the host helper can
    /// `get_module(returned_name).load_function(kernel_name)`. The returned
    /// name is cached in `self.modules` and survives across subsequent
    /// `has_module(name)` queries.
    pub fn try_load_kernel(&self, kernel_name: &str,
                            chain: &[(&str, &str)]) -> Result<String, String> {
        let quiet = infernix_core::env_on("INFERNIX_KERNEL_QUIET");
        // Debug knob: skip the standalone shard(s), force the giant fallback.
        // Useful for verifying that the fallback safety net works even when
        // every standalone would compile successfully.
        let force_giant = infernix_core::env_on("INFERNIX_FORCE_GIANT_KERNELS");
        let effective_chain: &[(&str, &str)] = if force_giant && chain.len() > 1 {
            if !quiet {
                eprintln!("[kernel] FORCE_GIANT for '{}' — skipping {} standalone candidates",
                    kernel_name, chain.len() - 1);
            }
            &chain[chain.len() - 1..]   // only the last (= giant) candidate
        } else {
            chain
        };
        let mut last_err: Option<String> = None;
        for (mod_name, ptx) in effective_chain {
            // Already loaded? Verify the kernel is callable from it, then done.
            if self.has_module(mod_name) {
                if let Some(module) = self.get_module_raw(mod_name) {
                    if module.load_function(kernel_name).is_ok() {
                        return Ok((*mod_name).to_string());
                    }
                }
            }
            // Try to compile + load.
            match self.load_ptx(mod_name, ptx) {
                Ok(()) => {
                    if let Some(module) = self.get_module_raw(mod_name) {
                        if module.load_function(kernel_name).is_ok() {
                            if !quiet {
                                eprintln!("[kernel] resolved '{}' → {}",
                                    kernel_name, mod_name);
                            }
                            return Ok((*mod_name).to_string());
                        }
                    }
                    last_err = Some(format!("module {mod_name} loaded but {kernel_name} not found"));
                }
                Err(e) => {
                    last_err = Some(format!("module {mod_name}: {e}"));
                    if !quiet {
                        eprintln!("[kernel] standalone {} failed ({}) — falling back",
                            mod_name, e.lines().next().unwrap_or(""));
                    }
                }
            }
        }
        Err(format!(
            "no candidate in chain compiled+loaded for kernel '{}': last error = {}",
            kernel_name,
            last_err.unwrap_or_else(|| "(empty chain)".into()),
        ))
    }

    pub fn loaded_modules(&self) -> Vec<String> {
        self.modules.read().unwrap().keys().cloned().collect()
    }

    pub fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>, String> {
        // Name the buffer and its size: "GPU alloc failed" alone left a serve-only
        // OOM unattributable, because all three allocators printed the same line.
        self.stream.alloc_zeros::<f32>(len)
            .map_err(|e| format!("GPU alloc failed (alloc_f32 {len} elem = {} MiB): {e}", (len * core::mem::size_of::<f32>()) >> 20))
    }

    pub fn alloc_i32(&self, len: usize) -> Result<CudaSlice<i32>, String> {
        // Name the buffer and its size: "GPU alloc failed" alone left a serve-only
        // OOM unattributable, because all three allocators printed the same line.
        self.stream.alloc_zeros::<i32>(len)
            .map_err(|e| format!("GPU alloc failed (alloc_i32 {len} elem = {} MiB): {e}", (len * core::mem::size_of::<i32>()) >> 20))
    }

    /// Zeroed `len`-byte device buffer. Used for Q8_1 activation scratch and
    /// any other raw byte-stream device storage.
    pub fn alloc_u8(&self, len: usize) -> Result<CudaSlice<u8>, String> {
        // Name the buffer and its size: "GPU alloc failed" alone left a serve-only
        // OOM unattributable, because all three allocators printed the same line.
        self.stream.alloc_zeros::<u8>(len)
            .map_err(|e| format!("GPU alloc failed (alloc_u8 {len} elem = {} MiB): {e}", (len * core::mem::size_of::<u8>()) >> 20))
    }

    /// Zeroed signed-byte buffer — INT8 KV cache quants.
    pub fn alloc_i8(&self, len: usize) -> Result<CudaSlice<i8>, String> {
        self.stream.alloc_zeros::<i8>(len)
            .map_err(|e| format!("GPU alloc failed: {}", e))
    }

    /// Zeroed f16 buffer — INT8 KV cache per-head scales.
    pub fn alloc_f16(&self, len: usize) -> Result<CudaSlice<half::f16>, String> {
        self.stream.alloc_zeros::<half::f16>(len)
            .map_err(|e| format!("GPU alloc failed: {}", e))
    }

    pub fn host_to_device_i32(&self, data: &[i32]) -> Result<CudaSlice<i32>, String> {
        self.stream.clone_htod(data)
            .map_err(|e| format!("H2D copy failed: {}", e))
    }

    /// Copy host data into a pre-allocated device buffer (no allocation).
    pub fn memcpy_htod_i32(&self, data: &[i32], dst: &mut CudaSlice<i32>) -> Result<(), String> {
        self.stream.memcpy_htod(data, dst)
            .map_err(|e| format!("H2D memcpy failed: {}", e))
    }

    /// Copy f32 host data into a pre-allocated device buffer (no allocation).
    /// Used by the CPU MoE compute path (Session J) to push the accumulator
    /// back to GPU after the per-expert host GEMVs complete.
    pub fn memcpy_htod_f32(&self, data: &[f32], dst: &mut CudaSlice<f32>) -> Result<(), String> {
        self.stream.memcpy_htod(data, dst)
            .map_err(|e| format!("H2D memcpy f32 failed: {}", e))
    }

    /// H2D into a SUB-RANGE of a device buffer. Counterpart to
    /// `memcpy_dtoh_f32_view`; `memcpy_htod_f32` writes the whole `CudaSlice`.
    pub fn memcpy_htod_f32_view(
        &self,
        data: &[f32],
        dst: &mut cudarc::driver::safe::CudaViewMut<'_, f32>,
    ) -> Result<(), String> {
        self.stream.memcpy_htod(data, dst)
            .map_err(|e| format!("H2D memcpy f32 view failed: {}", e))
    }

    /// Copy u8 host data into a pre-allocated device buffer (no allocation).
    /// Used by the GPU expert cache to promote a host expert slab into VRAM.
    pub fn memcpy_htod_u8(&self, data: &[u8], dst: &mut CudaSlice<u8>) -> Result<(), String> {
        self.stream.memcpy_htod(data, dst)
            .map_err(|e| format!("H2D memcpy u8 failed: {}", e))
    }

    /// H2D into a SUB-RANGE of a device u8 buffer — one expert's quantized
    /// bundle lands at its slot offset inside the cache's contiguous pool.
    pub fn memcpy_htod_u8_view(
        &self,
        data: &[u8],
        dst: &mut cudarc::driver::safe::CudaViewMut<'_, u8>,
    ) -> Result<(), String> {
        self.stream.memcpy_htod(data, dst)
            .map_err(|e| format!("H2D memcpy u8 view failed: {}", e))
    }

    /// Page-lock (pin) a host range so H2D transfers out of it are true DMA.
    ///
    /// This is the single-GPU case of the CPU-bypass transfer path: from
    /// PAGEABLE memory — which every mmap'd GGUF slab is — `cudaMemcpyAsync`
    /// is synchronous with respect to the host. The driver stages the bytes
    /// through a bounce buffer and the calling thread blocks for the whole
    /// transfer, so a 2 MB expert promotion stalls the CPU for the duration and
    /// cannot overlap anything. Pinned, the same call returns immediately and
    /// the copy proceeds on the stream.
    ///
    /// `cuMemHostRegister` is not wrapped by cudarc 0.19, so this binds it
    /// directly. `PORTABLE` makes the mapping usable across contexts;
    /// `READONLY` lets the driver skip copy-on-write bookkeeping, which is all
    /// we ever need (weights are read-only for the life of the process).
    ///
    /// Costs: page-locking pins physical pages, so this RAM cannot be
    /// reclaimed. Callers MUST budget it.
    pub fn host_register_readonly(&self, ptr: *mut u8, bytes: usize) -> Result<(), String> {
        const CU_MEMHOSTREGISTER_PORTABLE: u32 = 0x01;
        const CU_MEMHOSTREGISTER_READONLY: u32 = 0x08;
        // SAFETY: `ptr..ptr+bytes` must be a live host allocation for the whole
        // call — the caller guarantees it (it owns the mmap). The driver
        // validates the range and returns an error rather than faulting.
        //
        // Degrade the flags rather than give up: READONLY lets the driver skip
        // copy-on-write bookkeeping, but it is rejected outright with
        // CUDA_ERROR_NOT_SUPPORTED on some driver/OS combinations, and plain
        // PORTABLE pinning still buys the thing we actually need — a DMA-capable
        // source, which is what turns a host-blocking staged copy into an async
        // stream copy.
        let mut last = cudarc::driver::sys::CUresult::CUDA_SUCCESS;
        // DEVICEMAP first: the decode kernels can then read a non-resident
        // expert straight out of this page-locked copy (zero-copy over PCIe).
        const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;
        for flags in [CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READONLY,
                      CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
                      CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_READONLY,
                      CU_MEMHOSTREGISTER_PORTABLE,
                      0] {
            last = unsafe {
                cudarc::driver::sys::cuMemHostRegister_v2(
                    ptr as *mut core::ffi::c_void,
                    bytes,
                    flags,
                )
            };
            if last == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Ok(());
            }
            // Only an unsupported-flag rejection is worth retrying; a bad
            // pointer or a too-small range will fail identically every time.
            if last != cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_SUPPORTED {
                break;
            }
        }
        Err(format!("cuMemHostRegister_v2 failed: {last:?}"))
    }

    /// Device address of a range registered with DEVICEMAP (`None` when it
    /// was pinned without the mapping, e.g. on a driver that refused the flag).
    /// Page-lock a range that the DEVICE WILL WRITE (mapped doorbells).
    ///
    /// `host_register_readonly` deliberately tries `CU_MEMHOSTREGISTER_READONLY`
    /// first, which is right for an expert slab the GPU only reads and wrong for
    /// a handshake word or a doorbell payload: the device's stores then target a
    /// page mapped read-only. Nothing rejects those stores at launch time — the
    /// run continues with an undefined buffer — so the only visible symptom is a
    /// model that degrades for no reason. That is exactly how this was found.
    pub fn host_register_mapped(&self, ptr: *mut u8, bytes: usize) -> Result<(), String> {
        const PORTABLE: u32 = 0x01;
        const DEVICEMAP: u32 = 0x02;
        let mut last = cudarc::driver::sys::CUresult::CUDA_SUCCESS;
        for flags in [PORTABLE | DEVICEMAP, DEVICEMAP, PORTABLE, 0] {
            last = unsafe {
                cudarc::driver::sys::cuMemHostRegister_v2(
                    ptr as *mut core::ffi::c_void, bytes, flags)
            };
            if last == cudarc::driver::sys::CUresult::CUDA_SUCCESS { return Ok(()); }
        }
        Err(format!("cuMemHostRegister(mapped) failed: {last:?}"))
    }

    pub fn host_device_ptr(&self, ptr: *const u8) -> Option<u64> {
        let mut d: cudarc::driver::sys::CUdeviceptr = 0;
        let rc = unsafe {
            cudarc::driver::sys::cuMemHostGetDevicePointer_v2(&mut d, ptr as *mut core::ffi::c_void, 0)
        };
        (rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS && d != 0).then_some(d as u64)
    }

    /// Release a page-locked range. The memory MUST stay valid and unmodified
    /// between register and unregister.
    pub fn host_unregister(&self, ptr: *mut u8) -> Result<(), String> {
        // SAFETY: caller guarantees this matches a live registration.
        let rc = unsafe { cudarc::driver::sys::cuMemHostUnregister(ptr as *mut core::ffi::c_void) };
        if rc != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuMemHostUnregister failed: {rc:?}"));
        }
        Ok(())
    }

    /// Bytes still allowed to be page-locked on this host.
    ///
    /// Page-locking is charged against RLIMIT_MEMLOCK; 0 means unlimited. This
    /// is read from `/proc/self/limits` rather than a libc binding so the crate
    /// keeps its zero-foreign-dependency rule. A hard limit is NOT the real
    /// budget — physical RAM is — so callers still budget explicitly; this only
    /// makes an externally-capped environment visible up front instead of
    /// failing later at register time.
    pub fn host_registerable_bytes(&self) -> Result<u64, String> {
        let limits = std::fs::read_to_string("/proc/self/limits")
            .map_err(|e| format!("read /proc/self/limits: {e}"))?;
        for line in limits.lines() {
            let Some(rest) = line.strip_prefix("Max locked memory") else { continue };
            let mut parts = rest.split_whitespace();
            let _soft = parts.next();
            // "unlimited" or "<soft> <hard>"
            let value = parts.next().unwrap_or("unlimited");
            if value.eq_ignore_ascii_case("unlimited") {
                return Ok(u64::MAX);
            }
            let kb: u64 = value.parse().unwrap_or(0);
            return Ok(kb.saturating_mul(1024));
        }
        Ok(u64::MAX)
    }

    /// Copy i32 device data into a host slice (no allocation).
    /// Mirrors `memcpy_htod_i32`; used by the CPU MoE path to pull the
    /// top-k expert ids back to host.
    pub fn memcpy_dtoh_i32(&self, src: &CudaSlice<i32>, dst: &mut [i32]) -> Result<(), String> {
        self.stream.memcpy_dtoh(src, dst)
            .map_err(|e| format!("D2H memcpy i32 failed: {}", e))
    }

    /// Copy f32 device data into a host slice (no allocation). Used by CPU MoE
    /// to avoid a per-token `Vec<f32>` allocation churn — caller owns the dst buf.
    pub fn memcpy_dtoh_f32(&self, src: &CudaSlice<f32>, dst: &mut [f32]) -> Result<(), String> {
        self.stream.memcpy_dtoh(src, dst)
            .map_err(|e| format!("D2H memcpy f32 failed: {}", e))
    }

    /// D2H of a SUB-RANGE of a device buffer.
    ///
    /// `memcpy_dtoh_f32` copies the whole `CudaSlice`, so a buffer sized for the
    /// largest chunk pays full price on every short one. The batched-prefill MoE
    /// path pulls one `m x n_embd` activation block per layer out of a buffer
    /// sized for the maximum `m`; without this it would move the maximum every
    /// time regardless of the prompt.
    pub fn memcpy_dtoh_f32_view(
        &self,
        src: &cudarc::driver::safe::CudaView<'_, f32>,
        dst: &mut [f32],
    ) -> Result<(), String> {
        self.stream.memcpy_dtoh(src, dst)
            .map_err(|e| format!("D2H memcpy f32 view failed: {}", e))
    }

    /// D2H of a sub-range of an i32 device buffer. See `memcpy_dtoh_f32_view`.
    pub fn memcpy_dtoh_i32_view(
        &self,
        src: &cudarc::driver::safe::CudaView<'_, i32>,
        dst: &mut [i32],
    ) -> Result<(), String> {
        self.stream.memcpy_dtoh(src, dst)
            .map_err(|e| format!("D2H memcpy i32 view failed: {}", e))
    }

    pub fn host_to_device(&self, data: &[f32]) -> Result<CudaSlice<f32>, String> {
        self.stream.clone_htod(data)
            .map_err(|e| format!("H2D copy failed: {}", e))
    }

    pub fn host_to_device_f16(&self, data: &[half::f16]) -> Result<CudaSlice<half::f16>, String> {
        self.stream.clone_htod(data)
            .map_err(|e| format!("H2D copy f16 failed: {}", e))
    }

    pub fn device_to_host(&self, slice: &CudaSlice<f32>) -> Result<Vec<f32>, String> {
        self.stream.clone_dtoh(slice)
            .map_err(|e| format!("D2H copy failed: {}", e))
    }

    pub fn host_to_device_u8(&self, data: &[u8]) -> Result<CudaSlice<u8>, String> {
        self.stream.clone_htod(data)
            .map_err(|e| format!("H2D copy u8 failed: {}", e))
    }

    pub fn device_to_host_u8(&self, slice: &CudaSlice<u8>) -> Result<Vec<u8>, String> {
        self.stream.clone_dtoh(slice)
            .map_err(|e| format!("D2H copy u8 failed: {}", e))
    }

    pub fn sync(&self) -> Result<(), String> {
        self.stream.synchronize()
            .map_err(|e| format!("Sync failed: {}", e))
    }

    /// Create a new non-blocking CUDA stream for concurrent kernel execution.
    /// Used to run independent operations (e.g. Q/K/V projections) in parallel.
    /// Uses the raw CUDA driver FFI since cudarc 0.19 doesn't expose stream creation.
    pub fn create_stream(&self) -> Result<Arc<CudaStream>, String> {
        use cudarc::driver::sys;

        // Compile-time layout check: CudaStream must be (CUstream, Arc<CudaContext>)
        {
            type ExpectedLayout = (sys::CUstream, Arc<CudaContext>);
            assert_eq!(
                std::mem::size_of::<CudaStream>(),
                std::mem::size_of::<ExpectedLayout>(),
                "CudaStream layout mismatch — cudarc version may have changed"
            );
        }

        unsafe {
            let mut raw_stream: sys::CUstream = std::ptr::null_mut();
            // CU_STREAM_NON_BLOCKING = 0x01
            let res = sys::cuStreamCreate(&mut raw_stream, 0x01u32);
            if res != sys::CUresult::CUDA_SUCCESS {
                return Err(format!("cuStreamCreate failed: CUDA error {:?}", res));
            }
            // Construct CudaStream via transmute since cudarc 0.19 doesn't expose a
            // public stream constructor. CudaStream wraps exactly (CUstream, Arc<CudaContext>).
            // The Drop impl on CudaStream will call cuStreamDestroy for non-null handles.
            let stream: CudaStream = std::mem::transmute((raw_stream, self.ctx.clone()));
            Ok(Arc::new(stream))
        }
    }

    /// Query free and total device memory in bytes via the CUDA driver.
    /// One-time call (used at model load to size the KV cache to fit VRAM);
    /// never on the hot path, so the FFI round-trip cost is irrelevant.
    /// Returns (free_bytes, total_bytes).
    pub fn mem_get_info(&self) -> Result<(usize, usize), String> {
        use cudarc::driver::sys;
        unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;
            let res = sys::cuMemGetInfo_v2(&mut free, &mut total);
            if res != sys::CUresult::CUDA_SUCCESS {
                return Err(format!("cuMemGetInfo_v2 failed: CUDA error {:?}", res));
            }
            Ok((free, total))
        }
    }
}


/// RMSNorm kernel source.
#[cfg(feature = "cuda")]
pub const RMS_NORM_KERNEL: &str = r#"
extern "C" __global__ void rms_norm_f32(
    float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    int N, int C, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    const float* x = inp + row * C;
    float* y = out + row * C;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        ss += x[i] * x[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);
    __shared__ float shared_ss[32];
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();
    ss = shared_ss[0];

    float scale = rsqrtf(ss / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        y[i] = x[i] * scale * weight[i];
}
"#;

/// RoPE kernel source — single-tensor, called separately for Q and K.
/// Follows llama.cpp pattern: each thread handles one (seq, head, dim_pair).
/// Layout: [batch, seq_len, num_heads, head_dim] flattened.
#[cfg(feature = "cuda")]
pub const ROPE_KERNEL: &str = r#"
extern "C" __global__ void rope_f32(
    float* __restrict__ data,
    const int* __restrict__ pos_buf,
    int num_heads, int head_dim,
    float freq_base
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = data[base];
    float x1 = data[base + half_dim];
    data[base]            = x0 * cos_val - x1 * sin_val;
    data[base + half_dim] = x0 * sin_val + x1 * cos_val;
}
"#;

/// **Prefill kernels** — tensor-core GEMM over quantized weights plus the
/// column-batched RoPE / KV-store / bias launches that let a whole prompt chunk
/// move through a layer in a fixed number of launches.
///
/// `prefill_gemm_f16mma`: `Y[n][rows] (+)= X[n][cols] · W[rows][cols]ᵀ` with W in
/// its GGUF block format. Each 64×64 weight tile is dequantized ONCE into
/// shared memory (f16) and reused by 64 prompt tokens through
/// `mma.sync.m16n8k16` (f16 in, f32 accumulate) — the same idea as llama.cpp's
/// MMQ / vLLM's Marlin (weight tile reuse across the token dimension), written
/// independently. Decode keeps its dp4a GEMVs: at one token the weight read is
/// the whole cost and a tile has nothing to be reused by.
///
/// Format codes: 0=F32, 1=Q8_0, 2=Q5_0, 3=Q4_K, 4=Q6_K. Requires sm_80+
/// (m16n8k16); on older parts the module fails to compile and prefill keeps
/// the dp4a N-column path.
#[cfg(feature = "cuda")]
/// `PREFILL_KERNEL` with the generic GGML decoder it calls for formats past Q6_K.
pub fn prefill_kernel_source() -> String {
    crate::ggml_quant::cuda_source() + PREFILL_KERNEL + &small_tile_q8mma() + &gemv_mqd_source()
}

/// ggml_quant codes with a word-native `mq_unpack32w` decode, i.e. the
/// formats `gemv_mqd_<code>` is instantiated for.
pub const MQD_CODES: [u32; 10] = [1, 2, 5, 6, 7, 8, 9, 10, 18, 19];

/// Direct-load dp4a GEMV for 1..16 Q8_1 activation columns, any format in
/// [`MQD_CODES`]: weights decode straight from global memory into registers
/// through the GEMM's `mq_unpack32w` (w = sc*q - mn per 16 or 32 values).
/// The generic `gemv_dq8` stages every row chunk through shared memory and
/// keeps one load round trip in flight per warp (Q3_K ffn_down 896x4864:
/// 91 GB/s). Grid ceil(rows/8), block 256, one warp per row, one 32-value
/// group per lane.
fn gemv_mqd_source() -> String {
    let body = r#"
template <int FMT>
__device__ __forceinline__ void gemv_mqd_body(
    float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W,
    int rows, int cols, int row_bytes, int accumulate, int ncols, int x_stride, int y_stride
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const unsigned char* r = W + (size_t)row * row_bytes;
    const int nb = cols / 32;
    const bool s16 = mq_split16(FMT);
    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; c++) acc[c] = 0.0f;
    for (int g = lane; g < nb; g += 32) {
        unsigned int qw[8]; float sc[2], mn[2];
        mq_unpack32w(FMT, r, g * 32, qw, sc, mn);
        const float m1 = s16 ? mn[1] : mn[0];
        #pragma unroll
        for (int c = 0; c < 16; c++) {
            if (c < ncols) {
                const unsigned char* xb = xq + (size_t)c * x_stride + (size_t)g * 36;
                const int* xw = (const int*)xb;
                int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    const int v = __ldg(xw + w);
                    s0 = __dp4a((int)qw[w], v, s0); x0 = __dp4a(v, 0x01010101, x0);
                }
                #pragma unroll
                for (int w = 4; w < 8; w++) {
                    const int v = __ldg(xw + w);
                    s1 = __dp4a((int)qw[w], v, s1); x1 = __dp4a(v, 0x01010101, x1);
                }
                acc[c] += pg_ld_h(xb + 32) * (sc[0] * (float)s0 + sc[1] * (float)s1
                                              - mn[0] * (float)x0 - m1 * (float)x1);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 16; c++) {
        if (c < ncols) {
            float v = acc[c];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) {
                float* dst = y + (size_t)c * y_stride + row;
                *dst = accumulate ? *dst + v : v;
            }
        }
    }
}
"#;
    let wrappers: String = MQD_CODES.iter().map(|c| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_mqd_{c}(\
         float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W, \
         int rows, int cols, int row_bytes, int accumulate, int ncols, int x_stride, int y_stride) \
         {{ gemv_mqd_body<{c}>(y, xq, W, rows, cols, row_bytes, accumulate, ncols, x_stride, y_stride); }}\n")).collect();
    body.to_string() + &wrappers
}

/// A second instantiation of the int8 GEMM (`prefill_gemm_q8mma_s`) with a
/// 64-row x 32-token block tile and 32x16 warp tiles (128 threads), for
/// decode batches: the prefill tile (128x64) gives a narrow matrix only a
/// handful of blocks per call. Generated from the same source with the tile
/// macros redefined and the kernel-local names suffixed.
fn small_tile_q8mma() -> String {
    let a = PREFILL_KERNEL.find("// Block tile MQ_BM weight rows").expect("q8mma tile section");
    let b = PREFILL_KERNEL.find("extern \"C\" __global__ void mq_splitk_reduce(").expect("q8mma end");
    let sec = &PREFILL_KERNEL[a..b];
    let sec = sec.replace("#define MQ_BM 128", "#define MQ_BM 64")
        .replace("#define MQ_BN 64", "#define MQ_BN 32")
        .replace("#define MQ_WNT 32", "#define MQ_WNT 16")
        .replace("mq_frags(", "mq_frags_s(")
        .replace("MqStage", "MqStageS")
        .replace("prefill_gemm_q8mma(", "prefill_gemm_q8mma_s(");
    let undef = ["MQ_BM", "MQ_BN", "MQ_WNT", "MQ_NI", "MQ_NT", "MQ_W6U", "MQ_XU", "MQ_STAGE_BYTES"]
        .iter().map(|m| format!("#undef {m}\n")).collect::<String>();
    format!("\n{undef}{sec}\n")
}

/// Decode-in-kernel GEMV for any GGML weight type (`ggml_quant` codes): one
/// warp per output row walks the row in 32-weight groups, so no format is ever
/// re-quantized or widened to reach a GPU kernel. `ncols` (1..=8) activation
/// columns share each decoded group (speculative verify / batched decode).
pub fn gemv_dq_source() -> String {
    // One instantiation per format, `gemv_dq_f32_<code>`: with the format a
    // compile-time constant the decoded group stays in registers (a runtime
    // switch spilled it to local memory; every format ran at ~200 us).
    let wrappers8: String = crate::ggml_quant::ALL.iter().filter(|f| **f != crate::ggml_quant::QFmt::F32).map(|f| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_dq8_f32_{c}(\
         float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W, \
         int rows, int cols, int row_bytes, int accumulate) \
         {{ gemv_dq8_body<{c}>(y, xq, W, rows, cols, row_bytes, accumulate); }}\n",
        c = f.code())).collect();
    // Expert-indexed variant (MoE): weight slab = W + ids[k_idx] * stride.
    let wrappers8_id: String = crate::ggml_quant::ALL.iter().filter(|f| **f != crate::ggml_quant::QFmt::F32).map(|f| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_dq8_id_f32_{c}(\
         float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W, \
         const int* __restrict__ ids, int k_idx, unsigned long long stride, \
         int rows, int cols, int row_bytes, int accumulate) \
         {{ const int e = ids[k_idx]; if (e < 0) return; \
            gemv_dq8_body<{c}>(y, xq, W + (size_t)e * stride, rows, cols, row_bytes, accumulate); }}\n",
        c = f.code())).collect();
    // GROUPED variant: one launch covers every selected expert, `blockIdx.y`
    // picking the rank. Same body, same math — only the grid changes, so a
    // layer's whole routed chain drops from 5 launches per expert to one per
    // projection. Output row base is `y_stride` per rank and the expert is
    // `ids[blockIdx.y]` (a VRAM pool slot); a negative id is a deferred miss
    // and contributes nothing, exactly like `gemv_dq8_id_f32_*`'s `e < 0`.
    let wrappers8_gid: String = crate::ggml_quant::ALL.iter().filter(|f| **f != crate::ggml_quant::QFmt::F32).map(|f| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_dq8_gid_f32_{c}(\
         float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W, \
         const int* __restrict__ ids, unsigned long long stride, int y_stride, int xq_stride, \
         int rows, int cols, int row_bytes) \
         {{ const int e = ids[blockIdx.y]; if (e < 0) return; \
            gemv_dq8_body<{c}>(y + (size_t)blockIdx.y * (size_t)y_stride, \
                               xq + (size_t)blockIdx.y * (size_t)xq_stride, \
                               W + (size_t)e * stride, rows, cols, row_bytes, 0); }}\n",
        c = f.code())).collect();
    let wrappers8n: String = crate::ggml_quant::ALL.iter().filter(|f| **f != crate::ggml_quant::QFmt::F32).map(|f| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_dq8n_f32_{c}(\
         float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W, \
         int rows, int cols, int row_bytes, int accumulate, int ncols, int x_stride, int y_stride) \
         {{ gemv_dq8n_body<{c}>(y, xq, W, rows, cols, row_bytes, accumulate, ncols, x_stride, y_stride); }}\n",
        c = f.code())).collect();
    let wrappers: String = wrappers8 + &wrappers8n + &wrappers8_id + &wrappers8_gid + &crate::ggml_quant::ALL.iter().map(|f| format!(
        "extern \"C\" __global__ void __launch_bounds__(256) gemv_dq_f32_{c}(\
         float* __restrict__ y, const float* __restrict__ x, const unsigned char* __restrict__ W, \
         int rows, int cols, int row_bytes, int ncols, int x_stride, int y_stride, int accumulate) \
         {{ gemv_dq_body<{c}>(y, x, W, rows, cols, row_bytes, ncols, x_stride, y_stride, accumulate); }}\n",
        c = f.code())).collect::<String>();
    crate::ggml_quant::cuda_source() + GEMV_DQ_SMEM
        + &GEMV_DQ_KERNEL.replace("@WRAPPERS@", &wrappers).replace("@F32", &crate::ggml_quant::QFmt::F32.code().to_string())
        + GEMV_IQ4NL_KERNEL
}

/// IQ4_NL GEMV for 1..8 Q8_1 activation columns, weights read straight from
/// global memory (the generic gemv_dq8 stages every row through shared
/// memory first: ~66 GB/s on an 896x896 matrix). One warp per row, each lane
/// a 32-value group: 18-byte block = f16 d + 16 bytes of 4-bit indices into
/// the IQ4_NL table (looked up four at a time with byte permutes).
const GEMV_IQ4NL_KERNEL: &str = r#"
__device__ __forceinline__ unsigned int iqn_ld32(const unsigned char* p) {
    return (unsigned int)*(const unsigned short*)p | ((unsigned int)*(const unsigned short*)(p + 2) << 16);
}
__device__ __forceinline__ unsigned int iqn_lut(unsigned int v) {
    const unsigned int t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const unsigned int v7 = v & 0x07070707u;
    const unsigned int sel = (v7 & 0x7u) | ((v7 >> 4) & 0x70u) | ((v7 >> 8) & 0x700u) | ((v7 >> 12) & 0x7000u);
    const unsigned int lo = __byte_perm(t0, t1, sel), hi = __byte_perm(t2, t3, sel);
    const unsigned int mask = ((v >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~mask) | (hi & mask);
}
extern "C" __global__ void __launch_bounds__(256) gemv_iq4nl_n(
    float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W,
    int rows, int cols, int row_bytes, int accumulate, int ncols, int x_stride, int y_stride
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const unsigned char* r = W + (size_t)row * row_bytes;
    const int nb = cols / 32;
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    for (int g = lane; g < nb; g += 32) {
        const unsigned char* b = r + (size_t)g * 18;
        const float d = gq_h(b);
        int q[8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned int w = iqn_ld32(b + 2 + 4 * j);
            q[j] = (int)iqn_lut(w & 0x0F0F0F0Fu);
            q[j + 4] = (int)iqn_lut((w >> 4) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c < ncols) {
                const unsigned char* xb = xq + (size_t)c * x_stride + (size_t)g * 36;
                // Q8_1 blocks are 36 bytes apart: 4-byte alignment only.
                const int* xw = (const int*)xb;
                int s = 0;
                #pragma unroll
                for (int w = 0; w < 8; w++) s = __dp4a(q[w], __ldg(xw + w), s);
                acc[c] += d * gq_h(xb + 32) * (float)s;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c < ncols) {
            float v = acc[c];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) {
                float* dst = y + (size_t)c * y_stride + row;
                *dst = accumulate ? *dst + v : v;
            }
        }
    }
}
"#;

/// dp4a `gemv_dq8` for `fmt` (one column, x as Q8_1 blocks): kernel name and
/// dynamic smem, or None when the format has no integer form.
pub fn gemv_dq8_launch(fmt: crate::ggml_quant::QFmt, cols: usize) -> Option<(String, u32)> {
    if fmt == crate::ggml_quant::QFmt::F32 || cols % 32 != 0 { return None; }
    Some((format!("gemv_dq8_f32_{}", fmt.code()), 0))
}

/// Kernel name of the `gemv_dq` instantiation for `fmt`.
pub fn gemv_dq_kernel_name(fmt: crate::ggml_quant::QFmt) -> String {
    format!("gemv_dq_f32_{}", fmt.code())
}

/// Shared-memory floats the launch provided (`%dynamic_smem_size`).
const GEMV_DQ_SMEM: &str = r#"
__device__ __forceinline__ int gq_smem_halves() {
    unsigned int b; asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(b)); return (int)(b / 2);
}
"#;

/// Dynamic shared memory for a `gemv_dq_f32` launch: the activation if it fits
/// the default 48 KB, else 0 (the kernel then reads it from global memory).
/// Any x_stride works when staged; unstaged needs 16-byte-aligned columns.
pub fn gemv_dq_smem_bytes(ncols: usize, cols: usize) -> u32 {
    // 48 KB per block minus the 8 x 1104 B static weight chunks.
    let b = ncols * cols * 2;
    if b <= 48 * 1024 - 8 * 1104 { b as u32 } else { 0 }
}

const GEMV_DQ_KERNEL: &str = r#"
// Grid ceil(rows/8), block 256 (8 warps, one row each). Each warp walks its row
// in 1024-weight chunks: the chunk's bytes are copied to shared memory with
// coalesced loads (lanes reading their own 18-34 B block straight from global
// memory was the bottleneck), then lane L decodes 32-group L of the chunk.
// x: when dynamic smem holds ncols*cols halves it is staged once per block as
// f16, element-major per 32-group (xs[c*cols + e*G + g]) so the 32 lanes read
// consecutive words; otherwise lanes read f32 x from global memory (16-byte
// aligned columns, x_stride floats apart). y columns are y_stride apart.
#define GQ_CHUNK 1024
#define GQ_CHUNK_BYTES 1104   /* Q8_0: 32 blocks x 34 B = 1088, rounded up */
template <int FMT>
__device__ __forceinline__ void gemv_dq_body(
    float* __restrict__ y, const float* __restrict__ x, const unsigned char* __restrict__ W,
    int rows, int cols, int row_bytes, int ncols, int x_stride, int y_stride, int accumulate
) {
    extern __shared__ float4 gq_xs4[];
    __shared__ __align__(16) unsigned char wbuf[8][GQ_CHUNK_BYTES];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    const int G = cols / 32;
    const bool staged = ncols * cols <= gq_smem_halves();
    unsigned short* xs = (unsigned short*)gq_xs4;
    if (staged) {
        for (int i = threadIdx.x; i < ncols * cols; i += blockDim.x) {
            const int c = i / cols, r = i - c * cols;
            float v = x[(size_t)c * x_stride + r];
            unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
            xs[c * cols + (r & 31) * G + (r >> 5)] = h;
        }
        __syncthreads();
    }
    if (row >= rows) return;
    const int bw = gq_bw(FMT), bb = (FMT == @F32) ? 128 : gq_bb(FMT);
    const unsigned char* r = W + (size_t)row * row_bytes;
    unsigned char* buf = wbuf[warp];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    float w[32];
    for (int c0 = 0; c0 < cols; c0 += GQ_CHUNK) {
        const int nw = min(GQ_CHUNK, cols - c0);
        const int nbytes = nw / bw * bb;
        const unsigned char* src = r + (size_t)(c0 / bw) * bb;
        if ((((size_t)src) & 3) == 0 && (nbytes & 3) == 0) {
            for (int i = lane; i < nbytes / 4; i += 32) ((int*)buf)[i] = __ldg((const int*)src + i);
        } else {
            for (int i = lane; i < nbytes; i += 32) buf[i] = __ldg(src + i);
        }
        __syncwarp();
        if (lane * 32 < nw) {
            gq_deq32(FMT, buf, lane * 32, w);
            const int g = (c0 >> 5) + lane;
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                if (c < ncols) {
                    float s = 0.0f;
                    if (staged) {
                        const unsigned short* xc = xs + c * cols + g;
                        #pragma unroll
                        for (int e = 0; e < 32; e++) {
                            float xv; asm("cvt.f32.f16 %0, %1;" : "=f"(xv) : "h"(xc[e * G]));
                            s += w[e] * xv;
                        }
                    } else {
                        const float4* xp = (const float4*)(x + (size_t)c * x_stride + g * 32);
                        #pragma unroll
                        for (int q = 0; q < 8; q++) {
                            float4 v = xp[q];
                            s += w[4*q] * v.x + w[4*q+1] * v.y + w[4*q+2] * v.z + w[4*q+3] * v.w;
                        }
                    }
                    acc[c] += s;
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c < ncols) {
            float v = acc[c];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (lane == 0) {
                float* dst = y + (size_t)c * y_stride + row;
                *dst = accumulate ? *dst + v : v;
            }
        }
    }
}

// dp4a variant (one activation column). x arrives pre-quantized as Q8_1
// blocks (`quantize_q8_1_f32_blocks`: 32 int8 + f16 d at byte 32, 36 B per
// 32 values), so no block re-reads or re-quantizes the activation. Each lane
// turns its weight group into int8 codes with per-16 (d, m) (`gq_deq32_i8`):
//   y += dx * (d0*dot(q[0:16], xq) + d1*dot(q[16:32], xq) + m0*sum0 + m1*sum1).
template <int FMT>
__device__ __forceinline__ void gemv_dq8_body(
    float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W,
    int rows, int cols, int row_bytes, int accumulate
) {
    __shared__ __align__(16) unsigned char wbuf[8][GQ_CHUNK_BYTES];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int bw = gq_bw(FMT), bb = gq_bb(FMT);
    const unsigned char* r = W + (size_t)row * row_bytes;
    unsigned char* buf = wbuf[warp];
    float acc = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += GQ_CHUNK) {
        const int nw = min(GQ_CHUNK, cols - c0);
        const int nbytes = nw / bw * bb;
        const unsigned char* src = r + (size_t)(c0 / bw) * bb;
        if ((((size_t)src) & 3) == 0 && (nbytes & 3) == 0) {
            for (int i = lane; i < nbytes / 4; i += 32) ((int*)buf)[i] = __ldg((const int*)src + i);
        } else {
            for (int i = lane; i < nbytes; i += 32) buf[i] = __ldg(src + i);
        }
        __syncwarp();
        if (lane * 32 < nw) {
            int q4[8]; float d[2], m[2];
            gq_deq32_i8(FMT, buf, lane * 32, q4, d, m);
            const int g = (c0 >> 5) + lane;
            const int* xw = (const int*)(xq + (size_t)g * 36);
            int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
            #pragma unroll
            for (int w = 0; w < 4; w++) { const int v = __ldg(xw + w); s0 = __dp4a(q4[w], v, s0); x0 = __dp4a(v, 0x01010101, x0); }
            #pragma unroll
            for (int w = 4; w < 8; w++) { const int v = __ldg(xw + w); s1 = __dp4a(q4[w], v, s1); x1 = __dp4a(v, 0x01010101, x1); }
            const float dx = gq_h(xq + (size_t)g * 36 + 32);
            acc += dx * (d[0] * (float)s0 + d[1] * (float)s1 + m[0] * (float)x0 + m[1] * (float)x1);
        }
        __syncwarp();
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) y[row] = accumulate ? y[row] + acc : acc;
}

// Multi-column dp4a variant: each decoded weight group is applied to `ncols`
// (<= 16) activation columns (column c at xq + c*x_stride, output row c at
// y + c*y_stride), so the weights stream once for all of them instead of
// once per column (MMVQ-style; batched decode and N-column prefill).
template <int FMT>
__device__ __forceinline__ void gemv_dq8n_body(
    float* __restrict__ y, const unsigned char* __restrict__ xq, const unsigned char* __restrict__ W,
    int rows, int cols, int row_bytes, int accumulate, int ncols, int x_stride, int y_stride
) {
    __shared__ __align__(16) unsigned char wbuf[8][GQ_CHUNK_BYTES];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int bw = gq_bw(FMT), bb = gq_bb(FMT);
    const unsigned char* r = W + (size_t)row * row_bytes;
    unsigned char* buf = wbuf[warp];
    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; c++) acc[c] = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += GQ_CHUNK) {
        const int nw = min(GQ_CHUNK, cols - c0);
        const int nbytes = nw / bw * bb;
        const unsigned char* src = r + (size_t)(c0 / bw) * bb;
        if ((((size_t)src) & 3) == 0 && (nbytes & 3) == 0) {
            for (int i = lane; i < nbytes / 4; i += 32) ((int*)buf)[i] = __ldg((const int*)src + i);
        } else {
            for (int i = lane; i < nbytes; i += 32) buf[i] = __ldg(src + i);
        }
        __syncwarp();
        if (lane * 32 < nw) {
            int q4[8]; float d[2], m[2];
            gq_deq32_i8(FMT, buf, lane * 32, q4, d, m);
            const int g = (c0 >> 5) + lane;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                if (c < ncols) {
                    const unsigned char* xb = xq + (size_t)c * x_stride + (size_t)g * 36;
                    const int* xw = (const int*)xb;
                    int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; w++) { const int v = __ldg(xw + w); s0 = __dp4a(q4[w], v, s0); x0 = __dp4a(v, 0x01010101, x0); }
                    #pragma unroll
                    for (int w = 4; w < 8; w++) { const int v = __ldg(xw + w); s1 = __dp4a(q4[w], v, s1); x1 = __dp4a(v, 0x01010101, x1); }
                    acc[c] += gq_h(xb + 32) * (d[0] * (float)s0 + d[1] * (float)s1 + m[0] * (float)x0 + m[1] * (float)x1);
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int c = 0; c < 16; c++) {
        if (c < ncols) {
            float v = acc[c];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (lane == 0) {
                float* dst = y + (size_t)c * y_stride + row;
                *dst = accumulate ? *dst + v : v;
            }
        }
    }
}
@WRAPPERS@
"#;

pub const PREFILL_KERNEL: &str = r#"
#define PG_BM 64
#define PG_BN 64
#define PG_BK 64
#define PG_LDS (PG_BK + 8)

__device__ __forceinline__ float pg_h2f(unsigned short h) {
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}
__device__ __forceinline__ unsigned short pg_f2h(float f) {
    unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h;
}
__device__ __forceinline__ unsigned int pg_pack(float a, float b) {
    return (unsigned int)pg_f2h(a) | ((unsigned int)pg_f2h(b) << 16);
}
__device__ __forceinline__ float pg_ld_h(const unsigned char* p) {
    return pg_h2f((unsigned short)p[0] | ((unsigned short)p[1] << 8));
}

// Dequantize the 32 consecutive weights starting at column k0 (k0 % 32 == 0)
// of one row. Block layouts follow the GGUF format definitions.
__device__ __forceinline__ void pg_deq32(int fmt, const unsigned char* row, int k0, float* y) {
    if (fmt == 0) {
        const float* r = (const float*)row + k0;
        #pragma unroll
        for (int j = 0; j < 32; j++) y[j] = r[j];
    } else if (fmt == 1) {                       // Q8_0: d(f16) + 32 x int8
        const unsigned char* b = row + (k0 / 32) * 34;
        float d = pg_ld_h(b);
        #pragma unroll
        for (int j = 0; j < 32; j++) y[j] = d * (float)(signed char)b[2 + j];
    } else if (fmt == 2) {                       // Q5_0: d + qh(u32) + 16 nibble bytes
        const unsigned char* b = row + (k0 / 32) * 22;
        float d = pg_ld_h(b);
        unsigned int qh = (unsigned int)b[2] | ((unsigned int)b[3] << 8)
                        | ((unsigned int)b[4] << 16) | ((unsigned int)b[5] << 24);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int q = b[6 + j];
            int x0 = (q & 0xF) | (((qh >> j) & 1) << 4);
            int x1 = (q >> 4)  | (((qh >> (j + 16)) & 1) << 4);
            y[j]      = d * (float)(x0 - 16);
            y[j + 16] = d * (float)(x1 - 16);
        }
    } else if (fmt == 3) {                       // Q4_K: 144-byte superblock of 256
        const unsigned char* b = row + (k0 / 256) * 144;
        int sub = (k0 % 256) / 32;
        float d = pg_ld_h(b), dmin = pg_ld_h(b + 2);
        const unsigned char* sc = b + 4;
        int s, m;
        if (sub < 4) { s = sc[sub] & 63; m = sc[sub + 4] & 63; }
        else {
            s = (sc[sub + 4] & 0xF) | ((sc[sub - 4] >> 6) << 4);
            m = (sc[sub + 4] >> 4)  | ((sc[sub]     >> 6) << 4);
        }
        float ds = d * (float)s, dm = dmin * (float)m;
        const unsigned char* qs = b + 16 + 32 * (sub / 2);
        int shift = (sub & 1) * 4;
        #pragma unroll
        for (int j = 0; j < 32; j++) y[j] = ds * (float)((qs[j] >> shift) & 0xF) - dm;
    } else if (fmt == 4) {                       // Q6_K: 210-byte superblock of 256
        const unsigned char* b = row + (k0 / 256) * 210;
        int e = k0 % 256, h = e / 128, qq = (e % 128) / 32;
        const unsigned char* ql = b + 64 * h;
        const unsigned char* qh = b + 128 + 32 * h;
        const signed char* sc = (const signed char*)(b + 192) + 8 * h;
        float d = pg_ld_h(b + 208);
        int lo_off = (qq & 1) * 32, lo_shift = (qq >> 1) * 4, hi_shift = qq * 2;
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            int q = ((ql[l + lo_off] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            y[l] = d * (float)sc[l / 16 + 2 * qq] * (float)(q - 32);
        }
    } else {                                     // every other GGML type
        gq_deq32(fmt, row, k0, y);
    }
}

__device__ __forceinline__ void pg_mma(float* c, const unsigned int* a, const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Grid (ceil(rows/64), ceil(n/64)), block 128 (2x2 warps, 32x32 warp tiles).
// Preconditions: cols % 64 == 0; X rows 16-byte aligned (cols % 4 == 0).
extern "C" __global__ void __launch_bounds__(128) prefill_gemm_f16mma(
    float* __restrict__ Y, const float* __restrict__ X,
    const unsigned char* __restrict__ W,
    int rows, int cols, int n, int row_bytes, int fmt, int y_stride, int accumulate
) {
    __shared__ __align__(16) unsigned short Ws[PG_BM * PG_LDS];
    __shared__ __align__(16) unsigned short Xs[PG_BN * PG_LDS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int m_blk = blockIdx.x * PG_BM, n_blk = blockIdx.y * PG_BN;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += PG_BK) {
        // Activations: 64 tokens x 64 k, f32 -> f16.
        for (int i = tid; i < PG_BN * (PG_BK / 4); i += 128) {
            int r = i / (PG_BK / 4), c4 = (i % (PG_BK / 4)) * 4;
            int tok = n_blk + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < n) v = *(const float4*)(X + (size_t)tok * cols + k0 + c4);
            unsigned int* dst = (unsigned int*)&Xs[r * PG_LDS + c4];
            dst[0] = pg_pack(v.x, v.y);
            dst[1] = pg_pack(v.z, v.w);
        }
        // Weights: 64 rows x 64 k, one 32-wide group per thread.
        {
            int r = tid >> 1, half = tid & 1, row = m_blk + r;
            float y[32];
            if (row < rows) pg_deq32(fmt, W + (size_t)row * row_bytes, k0 + half * 32, y);
            else {
                #pragma unroll
                for (int j = 0; j < 32; j++) y[j] = 0.0f;
            }
            unsigned int* dst = (unsigned int*)&Ws[r * PG_LDS + half * 32];
            #pragma unroll
            for (int j = 0; j < 16; j++) dst[j] = pg_pack(y[2 * j], y[2 * j + 1]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < PG_BK; kk += 16) {
            unsigned int a[2][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r0 = wm + mi * 16 + g;
                a[mi][0] = *(const unsigned int*)&Ws[r0 * PG_LDS + kk + 2 * t];
                a[mi][1] = *(const unsigned int*)&Ws[(r0 + 8) * PG_LDS + kk + 2 * t];
                a[mi][2] = *(const unsigned int*)&Ws[r0 * PG_LDS + kk + 8 + 2 * t];
                a[mi][3] = *(const unsigned int*)&Ws[(r0 + 8) * PG_LDS + kk + 8 + 2 * t];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int c0 = wn + ni * 8 + g;
                b[ni][0] = *(const unsigned int*)&Xs[c0 * PG_LDS + kk + 2 * t];
                b[ni][1] = *(const unsigned int*)&Xs[c0 * PG_LDS + kk + 8 + 2 * t];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) pg_mma(acc[mi][ni], a[mi], b[ni]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int row0 = m_blk + wm + mi * 16 + g;
            int col0 = n_blk + wn + ni * 8 + 2 * t;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int row = row0 + (q >> 1) * 8, tok = col0 + (q & 1);
                if (row < rows && tok < n) {
                    float* o = Y + (size_t)tok * y_stride + row;
                    *o = accumulate ? (*o + acc[mi][ni][q]) : acc[mi][ni][q];
                }
            }
        }
    }
}

// ── int8 tensor-core GEMM (MMQ-style) ──
// Y[n][rows] (+)= X·Wᵀ with X pre-quantized to Q8_1 (32 int8 + f16 d + f16 sum
// per 32 values, per token row) and W in its GGUF format. Every 32-wide
// weight sub-block is unpacked to int8 q plus an f32 scale s and offset m with
// w = s*q - m (Q4_K: s=d*sc, m=dmin*min; Q6_K: s=d*sc, q-32; Q5_0: s=d, q-16;
// Q8_0: s=d). One mma.m16n8k32.s8 yields the integer dot of a sub-block, so
//   acc += s_w * d_x * dot(q_w, q_x) - m_w * sum_x
// — the scales are applied once per 32 MACs in f32, never dequantized. int8
// tensor throughput is ~4x f16-with-f32-accumulate on GeForce parts.
// Grid (ceil(rows/64), ceil(n/64)), block 128 (2x2 warps of 32x32).
// Preconditions: cols % 128 == 0; fmt in {1 Q8_0, 2 Q5_0, 3 Q4_K, 4 Q6_K}.
#define MQ_BK 128
#define MQ_SB (MQ_BK / 32)
#define MQ_LD (MQ_BK + 16)

// Formats whose scales cover 16 values (two per 32-wide group): Q6_K,
// Q2_K, Q3_K. sc[0]/sc[1] (and mn[0]/mn[1]) are then the two halves'.
__device__ __forceinline__ bool mq_split16(int fmt) {
    return fmt == 4 || fmt == 8 || fmt == 9 || fmt == 12 || fmt == 13 || fmt == 17;
}

// 32-bit load from a 2-byte-aligned address (ggml blocks are only 2-aligned).
__device__ __forceinline__ unsigned int mq_ld32(const unsigned char* p) {
    return (unsigned int)*(const unsigned short*)p | ((unsigned int)*(const unsigned short*)(p + 2) << 16);
}
// Bits 0..3 of x to bit 0 of bytes 0..3.
__device__ __forceinline__ unsigned int mq_spread4(unsigned int x) {
    return (x & 1u) | ((x & 2u) << 7) | ((x & 4u) << 14) | ((x & 8u) << 21);
}
// IQ4_NL / IQ4_XS non-linear values for four 4-bit indices (one per byte),
// via two byte permutes over the 16-entry table and a per-byte select.
__device__ __forceinline__ unsigned int mq_iq4(unsigned int v) {
    const unsigned int t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const unsigned int v7 = v & 0x07070707u;
    const unsigned int sel = (v7 & 0x7u) | ((v7 >> 4) & 0x70u) | ((v7 >> 8) & 0x700u) | ((v7 >> 12) & 0x7000u);
    const unsigned int lo = __byte_perm(t0, t1, sel), hi = __byte_perm(t2, t3, sel);
    const unsigned int mask = ((v >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~mask) | (hi & mask);
}
__device__ __forceinline__ void mq_unpack32(int fmt, const unsigned char* row, int k0,
                                            signed char* q, float* sc, float* mn);
// Word-vectorized unpack of the 32-wide group at k0 into qw[8] (four int8
// per word, the MMA operand layout), w = sc*q - mn. Same codes as
// mq_unpack32, plus 18 IQ4_NL and 19 IQ4_XS.
__device__ __forceinline__ void mq_unpack32w(int fmt, const unsigned char* row, int k0,
                                             unsigned int* qw, float* sc, float* mn) {
    mn[0] = mn[1] = 0.0f;
    const int sub = (k0 % 256) / 32;
    if (fmt == 1) {
        const unsigned char* b = row + (k0 / 32) * 34;
        sc[0] = pg_ld_h(b);
        #pragma unroll
        for (int j = 0; j < 8; j++) qw[j] = mq_ld32(b + 2 + 4 * j);
    } else if (fmt == 2 || fmt == 7) {
        // Q5_0: d qh[4] qs[16], q - 16.  Q5_1: d m qh[4] qs[16], w = d*q + m.
        const unsigned char* b = row + (k0 / 32) * (fmt == 2 ? 22 : 24);
        sc[0] = pg_ld_h(b);
        if (fmt == 7) mn[0] = -pg_ld_h(b + 2);
        const unsigned char* hp = b + (fmt == 2 ? 2 : 4);
        const unsigned int qh = mq_ld32(hp);
        const unsigned int off = fmt == 2 ? 0x10101010u : 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned int w = mq_ld32(hp + 4 + 4 * j);
            qw[j]     = __vsub4((w & 0x0F0F0F0Fu)        | (mq_spread4(qh >> (4 * j)) << 4), off);
            qw[j + 4] = __vsub4(((w >> 4) & 0x0F0F0F0Fu) | (mq_spread4(qh >> (16 + 4 * j)) << 4), off);
        }
    } else if (fmt == 5 || fmt == 6 || fmt == 18) {
        // Q4_0: d qs[16], q - 8.  Q4_1: d m qs[16].  IQ4_NL: d qs[16], table.
        const unsigned char* b = row + (k0 / 32) * (fmt == 6 ? 20 : 18);
        sc[0] = pg_ld_h(b);
        if (fmt == 6) mn[0] = -pg_ld_h(b + 2);
        const unsigned char* qs = b + (fmt == 6 ? 4 : 2);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned int w = mq_ld32(qs + 4 * j);
            const unsigned int lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
            if (fmt == 18)     { qw[j] = mq_iq4(lo); qw[j + 4] = mq_iq4(hi); }
            else if (fmt == 5) { qw[j] = __vsub4(lo, 0x08080808u); qw[j + 4] = __vsub4(hi, 0x08080808u); }
            else               { qw[j] = lo; qw[j + 4] = hi; }
        }
    } else if (fmt == 19) {
        // IQ4_XS: d scales_h(u16) scales_l[4] qs[128]; 6-bit scale - 32.
        const unsigned char* b = row + (k0 / 256) * 136;
        const int sh = *(const unsigned short*)(b + 2);
        const int ls = ((b[4 + sub / 2] >> (4 * (sub & 1))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
        sc[0] = pg_ld_h(b) * (float)(ls - 32);
        const unsigned char* qs = b + 8 + 16 * sub;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned int w = mq_ld32(qs + 4 * j);
            qw[j] = mq_iq4(w & 0x0F0F0F0Fu); qw[j + 4] = mq_iq4((w >> 4) & 0x0F0F0F0Fu);
        }
    } else if (fmt == 10) {
        // Q5_K: d dmin scales[12] qh[32] qs[128].
        const unsigned char* b = row + (k0 / 256) * 176;
        const float d = pg_ld_h(b), dmin = pg_ld_h(b + 2);
        const unsigned char* scb = b + 4;
        int s, m;
        if (sub < 4) { s = scb[sub] & 63; m = scb[sub + 4] & 63; }
        else {
            s = (scb[sub + 4] & 0xF) | ((scb[sub - 4] >> 6) << 4);
            m = (scb[sub + 4] >> 4)  | ((scb[sub]     >> 6) << 4);
        }
        sc[0] = d * (float)s; mn[0] = dmin * (float)m;
        const unsigned char* ql = b + 48 + 32 * (sub / 2);
        const int shift = (sub & 1) * 4;
        #pragma unroll
        for (int j = 0; j < 8; j++)
            qw[j] = ((mq_ld32(ql + 4 * j) >> shift) & 0x0F0F0F0Fu)
                  | (((mq_ld32(b + 16 + 4 * j) >> sub) & 0x01010101u) << 4);
    } else if (fmt == 8 || fmt == 9) {
        // Q2_K: scales[16] qs[64] d dmin.  Q3_K: hmask[32] qs[64] scales[12] d.
        const int n = sub / 4, j2 = sub % 4;
        const unsigned char* b = row + (k0 / 256) * (fmt == 8 ? 84 : 110);
        const unsigned char* qs = b + (fmt == 8 ? 16 : 32) + 32 * n;
        if (fmt == 8) {
            const float d = pg_ld_h(b + 80), dmin = pg_ld_h(b + 82);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int scv = b[8 * n + 2 * j2 + h];
                sc[h] = d * (float)(scv & 0xF); mn[h] = dmin * (float)(scv >> 4);
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) qw[j] = (mq_ld32(qs + 4 * j) >> (2 * j2)) & 0x03030303u;
        } else {
            const float d = pg_ld_h(b + 108);
            const unsigned char* scb = b + 96;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int is = 8 * n + 2 * j2 + h;
                const int lo = is < 8 ? (scb[is] & 0xF) : (scb[is - 8] >> 4);
                const int hi = (scb[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                sc[h] = d * (float)((lo | (hi << 4)) - 32);
            }
            const int bit = 4 * n + j2;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const unsigned int qv = (mq_ld32(qs + 4 * j) >> (2 * j2)) & 0x03030303u;
                const unsigned int hv = (mq_ld32(b + 4 * j) >> bit) & 0x01010101u;
                qw[j] = __vsub4(qv | (hv << 2), 0x04040404u);
            }
        }
    } else {
        // Q4_K / Q6_K (their D4 fast paths are elsewhere): byte unpack.
        signed char q[32];
        mq_unpack32(fmt, row, k0, q, sc, mn);
        #pragma unroll
        for (int j = 0; j < 8; j++)
            qw[j] = (unsigned int)(unsigned char)q[4 * j]
                  | ((unsigned int)(unsigned char)q[4 * j + 1] << 8)
                  | ((unsigned int)(unsigned char)q[4 * j + 2] << 16)
                  | ((unsigned int)(unsigned char)q[4 * j + 3] << 24);
    }
    if (!mq_split16(fmt)) { sc[1] = sc[0]; mn[1] = 0.0f; }
}

// w = sc*q - mn for each value of the 32-wide group at k0. Codes are the
// ggml_quant ones: 1 Q8_0, 2 Q5_0, 3 Q4_K, 4 Q6_K, 5 Q4_0, 6 Q4_1, 7 Q5_1,
// 8 Q2_K, 9 Q3_K, 10 Q5_K.
__device__ __forceinline__ void mq_unpack32(int fmt, const unsigned char* row, int k0,
                                            signed char* q, float* sc, float* mn) {
    mn[1] = 0.0f;
    if (fmt >= 11 && fmt <= 19) {
        int packed[8]; float d[2], m[2];
        if (gq_deq32_i8(fmt, row, k0, packed, d, m)) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const unsigned int v = (unsigned int)packed[i];
                q[4 * i]     = (signed char)(v & 0xFFu);
                q[4 * i + 1] = (signed char)((v >> 8) & 0xFFu);
                q[4 * i + 2] = (signed char)((v >> 16) & 0xFFu);
                q[4 * i + 3] = (signed char)((v >> 24) & 0xFFu);
            }
            sc[0] = d[0]; sc[1] = d[1];
            mn[0] = -m[0]; mn[1] = -m[1];
            return;
        }
    }
    if (fmt == 5 || fmt == 6) {
        const int bb = fmt == 5 ? 18 : 20;
        const unsigned char* b = row + (k0 / 32) * bb;
        *sc = pg_ld_h(b);
        *mn = fmt == 5 ? 0.0f : -pg_ld_h(b + 2);
        const unsigned char* qs = b + (fmt == 5 ? 2 : 4);
        const int off = fmt == 5 ? 8 : 0;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            q[j]      = (signed char)((qs[j] & 0xF) - off);
            q[j + 16] = (signed char)((qs[j] >> 4) - off);
        }
        return;
    }
    if (fmt == 7) {
        const unsigned char* b = row + (k0 / 32) * 24;
        *sc = pg_ld_h(b); *mn = -pg_ld_h(b + 2);
        unsigned int qh = (unsigned int)b[4] | ((unsigned int)b[5] << 8)
                        | ((unsigned int)b[6] << 16) | ((unsigned int)b[7] << 24);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int v = b[8 + j];
            q[j]      = (signed char)((v & 0xF) | (((qh >> j) & 1) << 4));
            q[j + 16] = (signed char)((v >> 4)  | (((qh >> (j + 16)) & 1) << 4));
        }
        return;
    }
    if (fmt == 10) {
        const unsigned char* b = row + (k0 / 256) * 176;
        int sub = (k0 % 256) / 32;
        float d = pg_ld_h(b), dmin = pg_ld_h(b + 2);
        const unsigned char* scb = b + 4;
        int s, m;
        if (sub < 4) { s = scb[sub] & 63; m = scb[sub + 4] & 63; }
        else {
            s = (scb[sub + 4] & 0xF) | ((scb[sub - 4] >> 6) << 4);
            m = (scb[sub + 4] >> 4)  | ((scb[sub]     >> 6) << 4);
        }
        *sc = d * (float)s; *mn = dmin * (float)m;
        const unsigned char* qh = b + 16;
        const unsigned char* ql = b + 48 + 32 * (sub / 2);
        int shift = (sub & 1) * 4;
        #pragma unroll
        for (int l = 0; l < 32; l++)
            q[l] = (signed char)(((ql[l] >> shift) & 0xF) | (((qh[l] >> sub) & 1) << 4));
        return;
    }
    if (fmt == 8 || fmt == 9) {
        // Q2_K: scales[16] qs[64] d dmin. Q3_K: hmask[32] qs[64] scales[12] d.
        // Value e of the block: half n = e/128, shift 2j with j = (e%128)/32,
        // byte qs[32n + e%32]; scale index 8n + 2j + (e%32 >= 16).
        const int bb = fmt == 8 ? 84 : 110;
        const unsigned char* b = row + (k0 / 256) * bb;
        int sub = (k0 % 256) / 32, n = sub / 4, j = sub % 4;
        const unsigned char* qs = b + (fmt == 8 ? 16 : 32) + 32 * n;
        if (fmt == 8) {
            float d = pg_ld_h(b + 80), dmin = pg_ld_h(b + 82);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int scv = b[8 * n + 2 * j + h];
                sc[h] = d * (float)(scv & 0xF); mn[h] = dmin * (float)(scv >> 4);
            }
            #pragma unroll
            for (int l = 0; l < 32; l++) q[l] = (signed char)((qs[l] >> (2 * j)) & 3);
        } else {
            float d = pg_ld_h(b + 108);
            const unsigned char* scb = b + 96;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int is = 8 * n + 2 * j + h;
                int lo = is < 8 ? (scb[is] & 0xF) : (scb[is - 8] >> 4);
                int hi = (scb[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                sc[h] = d * (float)((lo | (hi << 4)) - 32); mn[h] = 0.0f;
            }
            const unsigned char* hm = b;
            const int bit = 4 * n + j;
            #pragma unroll
            for (int l = 0; l < 32; l++)
                q[l] = (signed char)(((qs[l] >> (2 * j)) & 3) - (((hm[l] >> bit) & 1) ? 0 : 4));
        }
        return;
    }
    if (fmt == 1) {
        const unsigned char* b = row + (k0 / 32) * 34;
        *sc = pg_ld_h(b); *mn = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) q[j] = (signed char)b[2 + j];
    } else if (fmt == 2) {
        const unsigned char* b = row + (k0 / 32) * 22;
        *sc = pg_ld_h(b); *mn = 0.0f;
        unsigned int qh = (unsigned int)b[2] | ((unsigned int)b[3] << 8)
                        | ((unsigned int)b[4] << 16) | ((unsigned int)b[5] << 24);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int v = b[6 + j];
            q[j]      = (signed char)(((v & 0xF) | (((qh >> j) & 1) << 4)) - 16);
            q[j + 16] = (signed char)(((v >> 4)  | (((qh >> (j + 16)) & 1) << 4)) - 16);
        }
    } else if (fmt == 3) {
        const unsigned char* b = row + (k0 / 256) * 144;
        int sub = (k0 % 256) / 32;
        float d = pg_ld_h(b), dmin = pg_ld_h(b + 2);
        const unsigned char* scb = b + 4;
        int s, m;
        if (sub < 4) { s = scb[sub] & 63; m = scb[sub + 4] & 63; }
        else {
            s = (scb[sub + 4] & 0xF) | ((scb[sub - 4] >> 6) << 4);
            m = (scb[sub + 4] >> 4)  | ((scb[sub]     >> 6) << 4);
        }
        *sc = d * (float)s; *mn = dmin * (float)m;
        const unsigned char* qs = b + 16 + 32 * (sub / 2);
        int shift = (sub & 1) * 4;
        #pragma unroll
        for (int j = 0; j < 32; j++) q[j] = (signed char)((qs[j] >> shift) & 0xF);
    } else {
        // Q6_K: a 32-wide group spans two 16-element scale groups, so this
        // returns both scales (sc[0] for elements 0..15, sc[1] for 16..31);
        // the GEMM computes the two halves' dots separately.
        const unsigned char* b = row + (k0 / 256) * 210;
        int e = k0 % 256, h = e / 128, qq = (e % 128) / 32;
        const unsigned char* ql = b + 64 * h;
        const unsigned char* qh = b + 128 + 32 * h;
        const signed char* scs = (const signed char*)(b + 192) + 8 * h;
        float d = pg_ld_h(b + 208);
        int lo_off = (qq & 1) * 32, lo_shift = (qq >> 1) * 4, hi_shift = qq * 2;
        #pragma unroll
        for (int l = 0; l < 32; l++) {
            int v = ((ql[l + lo_off] >> lo_shift) & 0xF) | (((qh[l] >> hi_shift) & 3) << 4);
            q[l] = (signed char)(v - 32);
        }
        sc[0] = d * (float)scs[2 * qq];        // elements 0..15
        sc[1] = d * (float)scs[1 + 2 * qq];    // elements 16..31
        *mn = 0.0f;
    }
}

__device__ __forceinline__ void mq_mma(int* c, const unsigned int* a, const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// m16n8k16 int8 MMA: A = {row g, row g+8} x k 4t..4t+3, B = k 4t..4t+3 x col g.
__device__ __forceinline__ void mq_mma16(int* c, unsigned int a0, unsigned int a1, unsigned int b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Block tile MQ_BM weight rows x MQ_BN tokens; warps of 32 rows x MQ_WNT
// tokens (MQ_NI n8 tiles), (MQ_BM/32) x (MQ_BN/MQ_WNT) of them.
#define MQ_BM 128
#define MQ_BN 64
#define MQ_WNT 32
#define MQ_NI (MQ_WNT / 8)
// m16n8k32 int8 fragments for a warp's 32x32 tile at k-offset kk, via
// ldmatrix: each 8x8 b16 matrix is 8 rows x 16 int8, which is exactly the
// MMA's per-lane layout (row lane/4, bytes 4*(lane%4)..+3). A: per mi the
// four matrices are rows {+0,+8} x k {+0,+16}; B: per ni pair, tokens
// {+0,+8} x k {+0,+16}. The 144-byte row stride keeps all 8 rows of a
// matrix on distinct banks.
__device__ __forceinline__ void mq_frags(unsigned int a[2][4], unsigned int b[MQ_NI][2],
                                         const signed char* Wq, const signed char* Xs,
                                         int wm, int wn, int kk, int lane) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const signed char* p = Wq + (wm + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * MQ_LD + kk + (lane >> 4) * 16;
        const unsigned sa = (unsigned)__cvta_generic_to_shared(p);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(sa));
    }
    #pragma unroll
    for (int np = 0; np < MQ_NI / 2; np++) {
        const signed char* p = Xs + (wn + np * 16 + (lane & 7) + (lane >> 4) * 8) * MQ_LD + kk + ((lane >> 3) & 1) * 16;
        const unsigned sb = (unsigned)__cvta_generic_to_shared(p);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[2 * np][0]), "=r"(b[2 * np][1]), "=r"(b[2 * np + 1][0]), "=r"(b[2 * np + 1][1]) : "r"(sb));
    }
}

#define MQ_NT ((MQ_BM / 32) * (MQ_BN / MQ_WNT) * 32)
#define MQ_W6U (MQ_BM * 8 / MQ_NT)
#define MQ_XU (MQ_BN * MQ_SB / MQ_NT)
// One pipeline stage. Fields only the generic (non-D4) path reads share
// storage with those only the D4 paths read: a launch uses one or the
// other.
struct MqStage {
    signed char Wq[MQ_BM * MQ_LD];
    signed char Xs[MQ_BN * MQ_LD];
    float Xd[MQ_BN][MQ_SB];
    float Wdd[MQ_BM], Wdm[MQ_BM];
    union {
        // Generic path: per-16 scales and mins, and each 16-half's activation
        // sum (d x integer sum) for the formats with per-16 mins.
        struct { float Ws[MQ_BM][MQ_SB][2]; float Wm[MQ_BM][MQ_SB][2]; float Xsum[MQ_BN][MQ_SB][2]; } g;
        // D4: integer 6-bit scales/mins (Q6_K: the two half scales), the
        // Q4_K mins packed int8 x4 and activation sums int16 x4 for __dp2a.
        struct { int Wsi[MQ_BM][MQ_SB], Wmi[MQ_BM][MQ_SB]; unsigned char Wm8[MQ_BM][MQ_SB]; short Xs16[MQ_BN][MQ_SB]; } d;
    };
};
#define MQ_STAGE_BYTES (MQ_BM * MQ_LD + MQ_BN * MQ_LD + MQ_BN * MQ_SB * 4 + MQ_BM * 8 \
    + ((MQ_BM * MQ_SB * 16 + MQ_BN * MQ_SB * 8) > (MQ_BM * MQ_SB * 9 + MQ_BN * MQ_SB * 2) \
       ? (MQ_BM * MQ_SB * 16 + MQ_BN * MQ_SB * 8) : (MQ_BM * MQ_SB * 9 + MQ_BN * MQ_SB * 2)))
static_assert(sizeof(MqStage) == MQ_STAGE_BYTES, "MqStage layout changed: update mq_stage_bytes in llama_cuda.rs");
extern "C" __global__ void __launch_bounds__(MQ_NT) prefill_gemm_q8mma(
    float* __restrict__ Y, const unsigned char* __restrict__ Xq,
    const unsigned char* __restrict__ W,
    int rows, int cols, int n, int row_bytes, int fmt, int y_stride, int accumulate,
    int d4, int kchunk, float* __restrict__ part
) {
    // Split-K (gridDim.z > 1): this block covers k in [kbeg, kend) and writes
    // its partial sums to part[z][tok][row]; mq_splitk_reduce adds the slices
    // in a fixed order (deterministic, unlike atomics). Fills the GPU when the
    // row x token tiles cannot.
    const int kbeg = blockIdx.z * kchunk, kend = min(cols, kbeg + kchunk);
    if (kbeg >= kend) return;
    // Two MqStage buffers in dynamic shared memory (2 x 39424 bytes): the
    // next k-step is unpacked into one while the MMAs read the other, with a
    // single barrier per k-step.
    extern __shared__ __align__(16) unsigned char mq_smem[];
    MqStage* st = (MqStage*)mq_smem;
    const bool q4d4 = (fmt == 3) && d4;
    const bool q6d4 = (fmt == 4) && d4;
    // 32-value block formats without a min term, D4 activations: one
    // activation scale per k-step, so the per-sub-block epilogue is a single
    // FMA with the row's weight scale and the activation scale is applied
    // once per k-step (the generic epilogue read ~40 scale values from shared
    // memory per sub-block: Q8_0/Q5_0/IQ4_NL ran at ~15 TOPS against ~28 for
    // Q4_K's D4 path).
    const bool nm32 = d4 && (fmt == 1 || fmt == 2 || fmt == 5 || fmt == 18);
    // Q3_K with D4 activations: integer 6-bit half scales and one d per
    // 256-block (constant over a 128-wide k-step), so it takes Q6_K's int32
    // accumulation (the generic float epilogue ran it at ~11 TOPS).
    const bool q3d4 = d4 && fmt == 9;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int m_blk = blockIdx.x * MQ_BM, n_blk = blockIdx.y * MQ_BN;
    const int wm = (warp / (MQ_BN / MQ_WNT)) * 32, wn = (warp % (MQ_BN / MQ_WNT)) * MQ_WNT;
    const int xrow_bytes = (cols / 32) * 36;
    const bool q6 = (fmt == 4);

    float acc[2][MQ_NI][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < MQ_NI; j++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f;

    // Register double buffer: the next k-step's activation blocks (and Q4_K
    // weight bytes) are loaded from global memory into registers while this
    // k-step's MMAs run, then stored to shared memory after the barrier.
    // MQ_BN x MQ_SB activation tasks: 2 per thread; MQ_BM x MQ_SB/2 Q4_K
    // tasks: 1 per thread of the first 2*MQ_BM.
    unsigned int xr[MQ_XU][9];
    unsigned int wr[3 * MQ_W6U + 3 > 12 ? 3 * MQ_W6U + 3 : 12];
    auto load_x = [&](int kb) {
        #pragma unroll
        for (int u = 0; u < MQ_XU; u++) {
            int i = tid + u * MQ_NT, r = i / MQ_SB, sb = i % MQ_SB, tok = n_blk + r;
            if (tok < n) {
                const unsigned int* src = (const unsigned int*)(Xq + (size_t)tok * xrow_bytes + (size_t)(kb / 32 + sb) * 36);
                #pragma unroll
                for (int j = 0; j < 9; j++) xr[u][j] = src[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 9; j++) xr[u][j] = 0u;
            }
        }
    };
    auto load_w4 = [&](int kb) {
        int r = tid >> 1, pr = tid & 1, row = m_blk + r, k = kb + pr * 64;
        if (tid < 2 * MQ_BM && row < rows) {
            const unsigned char* b = W + (size_t)row * row_bytes + (size_t)(k / 256) * 144;
            int sub = (k % 256) / 32;
            const uint4* qv = (const uint4*)(b + 16 + 32 * (sub / 2));
            uint4 v0 = qv[0], v1 = qv[1];
            wr[0] = v0.x; wr[1] = v0.y; wr[2] = v0.z; wr[3] = v0.w;
            wr[4] = v1.x; wr[5] = v1.y; wr[6] = v1.z; wr[7] = v1.w;
            const unsigned int* hd = (const unsigned int*)b;
            wr[8] = hd[0]; wr[9] = hd[1]; wr[10] = hd[2]; wr[11] = hd[3];
        }
    };
    // Q6_K (D4 path): task = (row, 4-column group j) over the k-step's half
    // block: words ql[4j..], ql[4j+32..] and qh[4j..] (wr[3u..3u+2]); the
    // first 64 threads also fetch their row's 8 scales and d (wr[6..8]).
    // Blocks are 210 bytes, so only 2-byte alignment holds: u16 pairs.
    auto ld32u = [](const unsigned char* p) {
        return (unsigned int)*(const unsigned short*)p | ((unsigned int)*(const unsigned short*)(p + 2) << 16);
    };
    auto load_w6 = [&](int kb) {
        const int h = (kb % 256) / 128;
        #pragma unroll
        for (int u = 0; u < MQ_W6U; u++) {
            int i = tid + u * MQ_NT, r = i >> 3, j = i & 7, row = m_blk + r;
            if (row < rows) {
                const unsigned char* b = W + (size_t)row * row_bytes + (size_t)(kb / 256) * 210;
                wr[3 * u]     = ld32u(b + 64 * h + 4 * j);
                wr[3 * u + 1] = ld32u(b + 64 * h + 32 + 4 * j);
                wr[3 * u + 2] = ld32u(b + 128 + 32 * h + 4 * j);
            }
        }
        if (tid < MQ_BM && m_blk + tid < rows) {
            const unsigned char* b = W + (size_t)(m_blk + tid) * row_bytes + (size_t)(kb / 256) * 210;
            wr[3 * MQ_W6U] = ld32u(b + 192 + 8 * h); wr[3 * MQ_W6U + 1] = ld32u(b + 196 + 8 * h);
            wr[3 * MQ_W6U + 2] = *(const unsigned short*)(b + 208);
        }
    };
    auto load_w = [&](int kb) {
        if (fmt == 3) load_w4(kb);
        else if (q6d4) load_w6(kb);
    };
    load_x(kbeg);
    load_w(kbeg);

    auto store_stage = [&](MqStage& S, int k0) {
        // Activations: 64 tokens x MQ_SB Q8_1 blocks, from the registers.
        #pragma unroll
        for (int u = 0; u < MQ_XU; u++) {
            int i = tid + u * MQ_NT, r = i / MQ_SB, sb = i % MQ_SB;
            unsigned int* dst = (unsigned int*)&S.Xs[r * MQ_LD + sb * 32];
            int ilo = 0, ihi = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                ilo = __dp4a((int)xr[u][j], 0x01010101, ilo);
                ihi = __dp4a((int)xr[u][j + 4], 0x01010101, ihi);
            }
            const int isum = ilo + ihi;
            // 128-bit stores: eight scalar words at r*36 + sb*8 + j hit the
            // same banks 4-way across a warp's (r, sb) tasks.
            reinterpret_cast<uint4*>(dst)[0] = make_uint4(xr[u][0], xr[u][1], xr[u][2], xr[u][3]);
            reinterpret_cast<uint4*>(dst)[1] = make_uint4(xr[u][4], xr[u][5], xr[u][6], xr[u][7]);
            const float xdv = pg_h2f((unsigned short)(xr[u][8] & 0xFFFFu));
            S.Xd[r][sb] = xdv;
            if (q4d4 || q6d4 || q3d4) S.d.Xs16[r][sb] = (short)isum;
            else { S.g.Xsum[r][sb][0] = xdv * (float)ilo; S.g.Xsum[r][sb][1] = xdv * (float)ihi; }
        }
        // Weights: 64 rows x MQ_SB sub-blocks, unpacked to int8 + scales.
        if (fmt == 3) {
          // Q4_K fast path: one task = (row, sub-block pair). The pair shares
          // 32 contiguous, 16-byte-aligned quant bytes (low nibbles = first
          // sub-block, high = second): two 16-byte loads, and the int8 lanes
          // fall out four at a time as w & 0x0F0F0F0F / (w >> 4) & 0x0F0F0F0F.
          if (tid < 2 * MQ_BM) {
            int r = tid >> 1, pr = tid & 1, row = m_blk + r;
            int k = k0 + pr * 64;
            unsigned int* dlo = (unsigned int*)&S.Wq[r * MQ_LD + pr * 64];
            unsigned int* dhi = dlo + 8;
            if (row < rows) {
                int sub = (k % 256) / 32;                      // even
                unsigned int lo[8], hi[8];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    lo[j] = wr[j] & 0x0F0F0F0Fu;
                    hi[j] = (wr[j] >> 4) & 0x0F0F0F0Fu;
                }
                reinterpret_cast<uint4*>(dlo)[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                reinterpret_cast<uint4*>(dlo)[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
                reinterpret_cast<uint4*>(dhi)[0] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                reinterpret_cast<uint4*>(dhi)[1] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
                float d = pg_h2f((unsigned short)(wr[8] & 0xFFFFu));
                float dmin = pg_h2f((unsigned short)(wr[8] >> 16));
                // Scale bytes straight from the prefetched words: an indexed
                // byte array with this runtime sub-block index lived in local
                // memory.
                const unsigned int w9 = wr[9], w10 = wr[10], w11 = wr[11];
                auto scb = [&](int i) -> int {
                    const unsigned int w = i < 4 ? w9 : (i < 8 ? w10 : w11);
                    return (int)((w >> (8 * (i & 3))) & 0xFFu);
                };
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    int sb2 = sub + h, s, m;
                    if (sb2 < 4) { s = scb(sb2) & 63; m = scb(sb2 + 4) & 63; }
                    else {
                        s = (scb(sb2 + 4) & 0xF) | ((scb(sb2 - 4) >> 6) << 4);
                        m = (scb(sb2 + 4) >> 4)  | ((scb(sb2)     >> 6) << 4);
                    }
                    if (!q4d4) {
                        S.g.Ws[r][2 * pr + h][0] = d * (float)s;
                        S.g.Ws[r][2 * pr + h][1] = d * (float)s;
                        S.g.Wm[r][2 * pr + h][0] = dmin * (float)m; S.g.Wm[r][2 * pr + h][1] = 0.0f;
                    } else {
                        S.d.Wsi[r][2 * pr + h] = s;
                        S.d.Wm8[r][2 * pr + h] = (unsigned char)m;
                    }
                }
                if (pr == 0) { S.Wdd[r] = d; S.Wdm[r] = dmin; }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) { dlo[j] = 0u; dhi[j] = 0u; }
                if (!q4d4) {
                    S.g.Ws[r][2 * pr][0] = S.g.Ws[r][2 * pr][1] = S.g.Ws[r][2 * pr + 1][0] = S.g.Ws[r][2 * pr + 1][1] = 0.0f;
                    S.g.Wm[r][2 * pr][0] = S.g.Wm[r][2 * pr][1] = S.g.Wm[r][2 * pr + 1][0] = S.g.Wm[r][2 * pr + 1][1] = 0.0f;
                } else {
                    S.d.Wsi[r][2 * pr] = S.d.Wsi[r][2 * pr + 1] = 0;
                    S.d.Wm8[r][2 * pr] = S.d.Wm8[r][2 * pr + 1] = 0;
                }
                if (pr == 0) { S.Wdd[r] = 0.0f; S.Wdm[r] = 0.0f; }
            }
          }
        } else if (q6d4) {
            #pragma unroll
            for (int u = 0; u < MQ_W6U; u++) {
                int i = tid + u * MQ_NT, r = i >> 3, j = i & 7;
                unsigned int* dst = (unsigned int*)&S.Wq[r * MQ_LD + 4 * j];
                if (m_blk + r < rows) {
                    const unsigned int l0 = wr[3 * u], l1 = wr[3 * u + 1], hb = wr[3 * u + 2];
                    // 6-bit codes minus 32, four lanes per op; sub-block qq
                    // of the k-step lands at byte offset 32*qq.
                    dst[0]  = __vsub4((l0 & 0x0F0F0F0Fu)        | ((hb & 0x03030303u) << 4),        0x20202020u);
                    dst[8]  = __vsub4((l1 & 0x0F0F0F0Fu)        | (((hb >> 2) & 0x03030303u) << 4), 0x20202020u);
                    dst[16] = __vsub4(((l0 >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4), 0x20202020u);
                    dst[24] = __vsub4(((l1 >> 4) & 0x0F0F0F0Fu) | (((hb >> 6) & 0x03030303u) << 4), 0x20202020u);
                } else {
                    dst[0] = dst[8] = dst[16] = dst[24] = 0u;
                }
            }
            if (tid < MQ_BM) {
                const int r = tid;
                if (m_blk + r < rows) {
                    #pragma unroll
                    for (int qq = 0; qq < MQ_SB; qq++) {
                        const unsigned int w = wr[3 * MQ_W6U + qq / 2];
                        S.d.Wsi[r][qq] = (int)(signed char)(w >> (16 * (qq & 1)));
                        S.d.Wmi[r][qq] = (int)(signed char)(w >> (16 * (qq & 1) + 8));
                    }
                    S.Wdd[r] = pg_h2f((unsigned short)wr[3 * MQ_W6U + 2]);
                } else {
                    #pragma unroll
                    for (int qq = 0; qq < MQ_SB; qq++) { S.d.Wsi[r][qq] = 0; S.d.Wmi[r][qq] = 0; }
                    S.Wdd[r] = 0.0f;
                }
            }
        } else
        for (int i = tid; i < MQ_BM * MQ_SB; i += MQ_NT) {
            int r = i / MQ_SB, sb = i % MQ_SB, row = m_blk + r;
            unsigned int qw[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            float sc[2] = {0.0f, 0.0f}, mnv[2] = {0.0f, 0.0f};
            if (row < rows) mq_unpack32w(fmt, W + (size_t)row * row_bytes, k0 + sb * 32, qw, sc, mnv);
            uint4* dst = (uint4*)&S.Wq[r * MQ_LD + sb * 32];
            dst[0] = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            dst[1] = make_uint4(qw[4], qw[5], qw[6], qw[7]);
            if (q3d4) {
                // The two 16-wide half scales as integers (6-bit, minus 32)
                // and the block d; q6d4's compute consumes them.
                int s2[2] = {0, 0}; float dq = 0.0f;
                if (row < rows) {
                    const unsigned char* b = W + (size_t)row * row_bytes + (size_t)((k0 + sb * 32) / 256) * 110;
                    const int sub = ((k0 + sb * 32) % 256) / 32, n3 = sub / 4, j3 = sub % 4;
                    const unsigned char* scb = b + 96;
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int is = 8 * n3 + 2 * j3 + h;
                        const int lo = is < 8 ? (scb[is] & 0xF) : (scb[is - 8] >> 4);
                        const int hi = (scb[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                        s2[h] = (lo | (hi << 4)) - 32;
                    }
                    dq = pg_ld_h(b + 108);
                }
                S.d.Wsi[r][sb] = s2[0]; S.d.Wmi[r][sb] = s2[1];
                if (sb == 0) S.Wdd[r] = dq;
                continue;
            }
            S.g.Ws[r][sb][0] = sc[0]; S.g.Ws[r][sb][1] = sc[1];
            S.g.Wm[r][sb][0] = mnv[0]; S.g.Wm[r][sb][1] = mnv[1];
            if (q6d4) {
                // Integer scales of the two 16-wide halves and the block d.
                int s0 = 0, s1 = 0; float dq = 0.0f;
                if (row < rows) {
                    const unsigned char* b = W + (size_t)row * row_bytes + (size_t)((k0 + sb * 32) / 256) * 210;
                    int e = (k0 + sb * 32) % 256, h = e / 128, qq = (e % 128) / 32;
                    const signed char* scs = (const signed char*)(b + 192) + 8 * h;
                    s0 = scs[2 * qq]; s1 = scs[1 + 2 * qq]; dq = pg_ld_h(b + 208);
                }
                S.d.Wsi[r][sb] = s0; S.d.Wmi[r][sb] = s1;
                if (sb == 0) S.Wdd[r] = dq;
            }
        }
    };
    auto compute_stage = [&](MqStage& C) {
        if (q4d4) {
            // One activation scale per k-step (128 values): the four sub-block
            // dots times their 6-bit scales, and the integer mins times the
            // integer activation sums, accumulate in int32; one float epilogue
            // per k-step instead of one per sub-block.
            int ci[2][MQ_NI][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) ci[mi][ni][r] = 0;
            #pragma unroll
            for (int sb = 0; sb < MQ_SB; sb++) {
                const int kk = sb * 32;
                unsigned int a[2][4], b[MQ_NI][2];
                int wsi[2][2];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) wsi[mi][hh] = C.d.Wsi[wm + mi * 16 + g + hh * 8][sb];
                mq_frags(a, b, C.Wq, C.Xs, wm, wn, kk, lane);
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < MQ_NI; ni++) {
                        int c[4] = {0, 0, 0, 0};
                        mq_mma(c, a[mi], b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) ci[mi][ni][r] += wsi[mi][r >> 1] * c[r];
                    }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        int row = wm + mi * 16 + g + (r >> 1) * 8;
                        int tok = wn + ni * 8 + 2 * t + (r & 1);
                        float dx = C.Xd[tok][0];
                        // Σ_sb min·Σx over the k-step: two dp2a on the packed
                        // int8 mins and int16 sums.
                        const int wm4 = *(const int*)C.d.Wm8[row];
                        const int x01 = *(const int*)&C.d.Xs16[tok][0], x23 = *(const int*)&C.d.Xs16[tok][2];
                        const int cm = __dp2a_lo(x01, wm4, __dp2a_hi(x23, wm4, 0));
                        acc[mi][ni][r] += dx * (C.Wdd[row] * (float)ci[mi][ni][r] - C.Wdm[row] * (float)cm);
                    }
        } else if (q6d4 || q3d4) {
            // Q6_K (and Q3_K): two k16 MMAs per sub-block (one per 16-wide scale group),
            // scaled and summed in int32 across the k-step (D4 activations:
            // one activation scale per k-step; the -32 offset is in the codes).
            int ci[2][MQ_NI][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) ci[mi][ni][r] = 0;
            #pragma unroll
            for (int sb = 0; sb < MQ_SB; sb++) {
                const int kk = sb * 32;
                unsigned int a[2][4], b[MQ_NI][2];
                int slo[2][2], shi[2][2];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        int row = wm + mi * 16 + g + hh * 8;
                        slo[mi][hh] = C.d.Wsi[row][sb]; shi[mi][hh] = C.d.Wmi[row][sb];
                    }
                mq_frags(a, b, C.Wq, C.Xs, wm, wn, kk, lane);
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < MQ_NI; ni++) {
                        int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                        mq_mma16(cl, a[mi][0], a[mi][1], b[ni][0]);
                        mq_mma16(ch, a[mi][2], a[mi][3], b[ni][1]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            int hh = r >> 1;
                            ci[mi][ni][r] += slo[mi][hh] * cl[r] + shi[mi][hh] * ch[r];
                        }
                    }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        int row = wm + mi * 16 + g + (r >> 1) * 8;
                        int tok = wn + ni * 8 + 2 * t + (r & 1);
                        acc[mi][ni][r] += C.Xd[tok][0] * C.Wdd[row] * (float)ci[mi][ni][r];
                    }
        } else if (nm32) {
            float cf[2][MQ_NI][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++) cf[mi][ni][r] = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < MQ_SB; sb++) {
                const int kk = sb * 32;
                unsigned int a[2][4], b[MQ_NI][2];
                float ws[2][2];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) ws[mi][hh] = C.g.Ws[wm + mi * 16 + g + hh * 8][sb][0];
                mq_frags(a, b, C.Wq, C.Xs, wm, wn, kk, lane);
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < MQ_NI; ni++) {
                        int c[4] = {0, 0, 0, 0};
                        mq_mma(c, a[mi], b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) cf[mi][ni][r] += ws[mi][r >> 1] * (float)c[r];
                    }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++)
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                        acc[mi][ni][r] += C.Xd[wn + ni * 8 + 2 * t + (r & 1)][0] * cf[mi][ni][r];
        } else
        #pragma unroll
        for (int sb = 0; sb < MQ_SB; sb++) {
            const int kk = sb * 32;
            unsigned int a[2][4], b[MQ_NI][2];
            // This lane's scales for the sub-block: 4 rows (2 m-tiles x g/g+8)
            // and 8 tokens (4 n-tiles x 2t/2t+1), hoisted out of the MAC loop.
            float ws0[2][2], ws1[2][2], wm0[2][2], wm1[2][2], xd[MQ_NI][2], xs0[MQ_NI][2], xs1[MQ_NI][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int row = wm + mi * 16 + g + hh * 8;
                    ws0[mi][hh] = C.g.Ws[row][sb][0]; ws1[mi][hh] = C.g.Ws[row][sb][1];
                    wm0[mi][hh] = C.g.Wm[row][sb][0]; wm1[mi][hh] = C.g.Wm[row][sb][1];
                }
            #pragma unroll
            for (int ni = 0; ni < MQ_NI; ni++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    int tok = wn + ni * 8 + 2 * t + e;
                    xd[ni][e] = C.Xd[tok][sb];
                    xs0[ni][e] = C.g.Xsum[tok][sb][0]; xs1[ni][e] = C.g.Xsum[tok][sb][1];
                }
            mq_frags(a, b, C.Wq, C.Xs, wm, wn, kk, lane);
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                #pragma unroll
                for (int ni = 0; ni < MQ_NI; ni++) {
                    if (!mq_split16(fmt)) {
                        int c[4] = {0, 0, 0, 0};
                        mq_mma(c, a[mi], b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            int hh = r >> 1, e = r & 1;
                            acc[mi][ni][r] += ws0[mi][hh] * xd[ni][e] * (float)c[r]
                                            - wm0[mi][hh] * (xs0[ni][e] + xs1[ni][e]);
                        }
                    } else {
                        // Two k16 halves with separate weight scales: zero the
                        // other half of A so one k32 mma yields each half's dot.
                        unsigned int alo[4] = {a[mi][0], a[mi][1], 0u, 0u};
                        unsigned int ahi[4] = {0u, 0u, a[mi][2], a[mi][3]};
                        int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                        mq_mma(cl, alo, b[ni]);
                        mq_mma(ch, ahi, b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            int hh = r >> 1, e = r & 1;
                            acc[mi][ni][r] += xd[ni][e] *
                                (ws0[mi][hh] * (float)cl[r] + ws1[mi][hh] * (float)ch[r])
                                - (wm0[mi][hh] * xs0[ni][e] + wm1[mi][hh] * xs1[ni][e]);
                        }
                    }
                }
            }
        }
    };
    store_stage(st[0], kbeg);
    if (kbeg + MQ_BK < kend) { load_x(kbeg + MQ_BK); load_w(kbeg + MQ_BK); }
    __syncthreads();
    int stg = 0;
    for (int k0 = kbeg; k0 < kend; k0 += MQ_BK, stg ^= 1) {
        if (k0 + MQ_BK < kend) {
            store_stage(st[stg ^ 1], k0 + MQ_BK);
            if (k0 + 2 * MQ_BK < kend) { load_x(k0 + 2 * MQ_BK); load_w(k0 + 2 * MQ_BK); }
        }
        compute_stage(st[stg]);
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < MQ_NI; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = m_blk + wm + mi * 16 + g + (r >> 1) * 8;
                int tok = n_blk + wn + ni * 8 + 2 * t + (r & 1);
                if (row < rows && tok < n) {
                    float* o = Y + (size_t)tok * y_stride + row;
                    if (gridDim.z > 1) part[((size_t)blockIdx.z * n + tok) * rows + row] = acc[mi][ni][r];
                    else *o = accumulate ? (*o + acc[mi][ni][r]) : acc[mi][ni][r];
                }
            }
}

// Split-K reduction for prefill_gemm_q8mma: Y[tok][row] (+)= sum over the
// ks slices of part[z][tok][row], always in slice order.
extern "C" __global__ void mq_splitk_reduce(
    float* __restrict__ Y, const float* __restrict__ part,
    int rows, int n, int y_stride, int ks, int accumulate
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const int tok = i / rows, row = i % rows;
    float s = 0.0f;
    for (int z = 0; z < ks; z++) s += part[(size_t)z * rows * n + i];
    float* o = Y + (size_t)tok * y_stride + row;
    *o = accumulate ? (*o + s) : s;
}

extern "C" __global__ void __launch_bounds__(128) prefill_gemm_q8mma_grouped(
    float* __restrict__ Y, const unsigned char* __restrict__ Xq,
    const unsigned char* __restrict__ pool, const int* __restrict__ x_index,
    const int* __restrict__ tile_slot, const int* __restrict__ tile_p0,
    const int* __restrict__ tile_np, unsigned long long expert_stride,
    int rows, int cols, int row_bytes, int fmt, int y_stride, int accumulate,
    const int* __restrict__ tile_range
) {
    // tile_range (optional, device): this launch covers tiles [lo, hi); the
    // grid is an upper bound and the blocks past hi exit (device-grouped MoE,
    // no host readback of the routing).
    int tile = blockIdx.y;
    if (tile_range != nullptr) {
        tile += tile_range[0];
        if (tile >= tile_range[1]) return;
    }
    __shared__ __align__(16) signed char Wq[64 * MQ_LD];
    __shared__ __align__(16) signed char Xs[64 * MQ_LD];
    __shared__ float Ws[64][MQ_SB][2], Wm[64][MQ_SB];
    __shared__ float Xd[64][MQ_SB], Xsum[64][MQ_SB];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    // Grouped (MoE prefill): tile blockIdx.y is one expert's run of n <= 64
    // (token, slot) pairs starting at pair p0. Activation row r of the tile is
    // Xq row x_index[p0 + r] (identity when x_index is null); output rows are
    // pair-major. The weights are that expert's slab: pool + slot * stride.
    const int m_blk = blockIdx.x * 64, n_blk = 0;
    const int p0 = tile_p0[tile], n = tile_np[tile];
    const unsigned char* __restrict__ W = pool + (size_t)tile_slot[tile] * expert_stride;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int xrow_bytes = (cols / 32) * 36;
    const bool split16 = mq_split16(fmt);

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[i][j][r] = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += MQ_BK) {
        // Activations: 64 tokens x MQ_SB Q8_1 blocks.
        for (int i = tid; i < 64 * MQ_SB; i += 128) {
            int r = i / MQ_SB, sb = i % MQ_SB, tok = n_blk + r;
            unsigned int* dst = (unsigned int*)&Xs[r * MQ_LD + sb * 32];
            if (tok < n) {
                const unsigned char* blk = Xq + (size_t)(x_index ? x_index[p0 + tok] : p0 + tok) * xrow_bytes + (size_t)(k0 / 32 + sb) * 36;
                const unsigned int* src = (const unsigned int*)blk;
                #pragma unroll
                for (int j = 0; j < 8; j++) dst[j] = src[j];
                Xd[r][sb] = pg_ld_h(blk + 32);
                Xsum[r][sb] = pg_ld_h(blk + 34);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) dst[j] = 0u;
                Xd[r][sb] = 0.0f; Xsum[r][sb] = 0.0f;
            }
        }
        // Weights: 64 rows x MQ_SB sub-blocks, unpacked to int8 + scales.
        if (fmt == 3) {
          // Q4_K fast path: one task = (row, sub-block pair). The pair shares
          // 32 contiguous, 16-byte-aligned quant bytes (low nibbles = first
          // sub-block, high = second): two 16-byte loads, and the int8 lanes
          // fall out four at a time as w & 0x0F0F0F0F / (w >> 4) & 0x0F0F0F0F.
          for (int i = tid; i < 64 * (MQ_SB / 2); i += 128) {
            int r = i / (MQ_SB / 2), pr = i % (MQ_SB / 2), row = m_blk + r;
            int k = k0 + pr * 64;
            unsigned int* dlo = (unsigned int*)&Wq[r * MQ_LD + pr * 64];
            unsigned int* dhi = dlo + 8;
            if (row < rows) {
                const unsigned char* b = W + (size_t)row * row_bytes + (size_t)(k / 256) * 144;
                int sub = (k % 256) / 32;                      // even
                const uint4* qv = (const uint4*)(b + 16 + 32 * (sub / 2));
                uint4 v0 = qv[0], v1 = qv[1];
                unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    dlo[j] = w[j] & 0x0F0F0F0Fu;
                    dhi[j] = (w[j] >> 4) & 0x0F0F0F0Fu;
                }
                float d = pg_ld_h(b), dmin = pg_ld_h(b + 2);
                const unsigned char* scb = b + 4;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    int sb2 = sub + h, s, m;
                    if (sb2 < 4) { s = scb[sb2] & 63; m = scb[sb2 + 4] & 63; }
                    else {
                        s = (scb[sb2 + 4] & 0xF) | ((scb[sb2 - 4] >> 6) << 4);
                        m = (scb[sb2 + 4] >> 4)  | ((scb[sb2]     >> 6) << 4);
                    }
                    Ws[r][2 * pr + h][0] = d * (float)s;
                    Ws[r][2 * pr + h][1] = d * (float)s;
                    Wm[r][2 * pr + h] = dmin * (float)m;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) { dlo[j] = 0u; dhi[j] = 0u; }
                Ws[r][2 * pr][0] = Ws[r][2 * pr][1] = Ws[r][2 * pr + 1][0] = Ws[r][2 * pr + 1][1] = 0.0f;
                Wm[r][2 * pr] = Wm[r][2 * pr + 1] = 0.0f;
            }
          }
        } else
        for (int i = tid; i < 64 * MQ_SB; i += 128) {
            int r = i / MQ_SB, sb = i % MQ_SB, row = m_blk + r;
            signed char q[32]; float sc[2] = {0.0f, 0.0f}, mnv[2] = {0.0f, 0.0f};
            if (row < rows) {
                mq_unpack32(fmt, W + (size_t)row * row_bytes, k0 + sb * 32, q, sc, mnv);
                if (!mq_split16(fmt)) { sc[1] = sc[0]; mnv[1] = 0.0f; }
            } else {
                #pragma unroll
                for (int j = 0; j < 32; j++) q[j] = 0;
            }
            unsigned int* dst = (unsigned int*)&Wq[r * MQ_LD + sb * 32];
            #pragma unroll
            for (int j = 0; j < 8; j++)
                dst[j] = (unsigned int)(unsigned char)q[4 * j]
                       | ((unsigned int)(unsigned char)q[4 * j + 1] << 8)
                       | ((unsigned int)(unsigned char)q[4 * j + 2] << 16)
                       | ((unsigned int)(unsigned char)q[4 * j + 3] << 24);
            Ws[r][sb][0] = sc[0]; Ws[r][sb][1] = sc[1]; Wm[r][sb] = mnv[0];
        }
        __syncthreads();

        #pragma unroll
        for (int sb = 0; sb < MQ_SB; sb++) {
            const int kk = sb * 32;
            unsigned int a[2][4], b[4][2];
            // This lane's scales for the sub-block: 4 rows (2 m-tiles x g/g+8)
            // and 8 tokens (4 n-tiles x 2t/2t+1), hoisted out of the MAC loop.
            float ws0[2][2], ws1[2][2], wmn[2][2], xd[4][2], xs[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    int row = wm + mi * 16 + g + hh * 8;
                    ws0[mi][hh] = Ws[row][sb][0]; ws1[mi][hh] = Ws[row][sb][1]; wmn[mi][hh] = Wm[row][sb];
                }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    int tok = wn + ni * 8 + 2 * t + e;
                    xd[ni][e] = Xd[tok][sb]; xs[ni][e] = Xsum[tok][sb];
                }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r0 = wm + mi * 16 + g;
                a[mi][0] = *(const unsigned int*)&Wq[r0 * MQ_LD + kk + 4 * t];
                a[mi][1] = *(const unsigned int*)&Wq[(r0 + 8) * MQ_LD + kk + 4 * t];
                a[mi][2] = *(const unsigned int*)&Wq[r0 * MQ_LD + kk + 16 + 4 * t];
                a[mi][3] = *(const unsigned int*)&Wq[(r0 + 8) * MQ_LD + kk + 16 + 4 * t];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int c0 = wn + ni * 8 + g;
                b[ni][0] = *(const unsigned int*)&Xs[c0 * MQ_LD + kk + 4 * t];
                b[ni][1] = *(const unsigned int*)&Xs[c0 * MQ_LD + kk + 16 + 4 * t];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    if (!split16) {
                        int c[4] = {0, 0, 0, 0};
                        mq_mma(c, a[mi], b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            int hh = r >> 1, e = r & 1;
                            acc[mi][ni][r] += ws0[mi][hh] * xd[ni][e] * (float)c[r]
                                            - wmn[mi][hh] * xs[ni][e];
                        }
                    } else {
                        // Two k16 halves with separate weight scales: zero the
                        // other half of A so one k32 mma yields each half's dot.
                        unsigned int alo[4] = {a[mi][0], a[mi][1], 0u, 0u};
                        unsigned int ahi[4] = {0u, 0u, a[mi][2], a[mi][3]};
                        int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                        mq_mma(cl, alo, b[ni]);
                        mq_mma(ch, ahi, b[ni]);
                        #pragma unroll
                        for (int r = 0; r < 4; r++) {
                            int hh = r >> 1, e = r & 1;
                            acc[mi][ni][r] += xd[ni][e] *
                                (ws0[mi][hh] * (float)cl[r] + ws1[mi][hh] * (float)ch[r]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = m_blk + wm + mi * 16 + g + (r >> 1) * 8;
                int tok = n_blk + wn + ni * 8 + 2 * t + (r & 1);
                if (row < rows && tok < n) {
                    float* o = Y + (size_t)(p0 + tok) * y_stride + row;
                    *o = accumulate ? (*o + acc[mi][ni][r]) : acc[mi][ni][r];
                }
            }
}

// MoE prefill combine: hidden[t][i] += sum_k w[t*k+kx] * eout[pair(t,kx)][i],
// pair(t,kx) = tok_pairs[t*k+kx]. Deterministic (fixed kx order, no atomics);
// a non-finite contribution is dropped, as in moe_scale_accum_f32.
// hidden[c][i] += down[c][i] * sigmoid(gate[c]) for the m columns of a
// prefill chunk: the shared expert's gated residual add, batched.
extern "C" __global__ void prefill_shexp_add_f32(
    float* __restrict__ hidden, const float* __restrict__ down,
    const float* __restrict__ gate, const int n, const int m
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * m) return;
    const float g = 1.0f / (1.0f + expf(-gate[i / n]));
    hidden[i] += down[i] * g;
}

// Device-side MoE grouping (Strata's fused path: no host readback of the
// routing). One block, n_expert <= 1024. ids: p = n_tok * k routed ids.
// e2slot[e]: the expert's weight slot (cache or ring), -1 = not on the GPU.
// e_batch[e]: its compute batch (non-decreasing in e, every batch non-empty).
// Writes the pair tables, the tiles (<= 64 pairs, one expert each) and
// batch_tiles[b] = first tile of batch b, batch_tiles[n_batches] = total.
extern "C" __global__ void __launch_bounds__(1024) moe_group_dev(
    const int* __restrict__ ids, int p, int k, int n_expert,
    const int* __restrict__ e2slot, const int* __restrict__ e_batch, int n_batches,
    int* __restrict__ pair_tok, int* __restrict__ tok_pairs,
    int* __restrict__ tile_slot, int* __restrict__ tile_p0, int* __restrict__ tile_np,
    int* __restrict__ batch_tiles
) {
    __shared__ int cnt[1024], start[1024], tst[1024], fill[1024];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        const int e = ids[j];
        if (e >= 0 && e < n_expert) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0, ts = 0, b = 0;
        for (int i = 0; i <= n_batches; i++) batch_tiles[i] = -1;
        for (int e = 0; e < n_expert; e++) {
            start[e] = s; s += cnt[e];
            tst[e] = ts;
            const int eb = e_batch[e];
            if (eb >= 0 && eb < n_batches && batch_tiles[eb] < 0) batch_tiles[eb] = ts;
            if (e2slot[e] >= 0 && cnt[e] > 0) ts += (cnt[e] + 63) / 64;
            b = eb;
        }
        batch_tiles[n_batches] = ts;
        for (int i = n_batches - 1; i >= 0; i--) if (batch_tiles[i] < 0) batch_tiles[i] = batch_tiles[i + 1];
        (void)b;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < p; j += blockDim.x) {
        const int e = ids[j];
        if (e < 0 || e >= n_expert) { tok_pairs[j] = 0; continue; }
        const int q = start[e] + atomicAdd(&fill[e], 1);
        pair_tok[q] = j / k;
        tok_pairs[j] = q;
    }
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const int sl = e2slot[e], c = cnt[e];
        if (sl < 0 || c == 0) continue;
        for (int t = 0; t * 64 < c; t++) {
            const int idx = tst[e] + t;
            tile_slot[idx] = sl;
            tile_p0[idx] = start[e] + t * 64;
            tile_np[idx] = min(64, c - t * 64);
        }
    }
}

extern "C" __global__ void moe_combine_pairs_f32(
    float* __restrict__ hidden, const float* __restrict__ eout, const float* __restrict__ w,
    const int* __restrict__ tok_pairs, int k, int dim, int n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * dim) return;
    const int t = (int)(idx / dim), i = (int)(idx % dim);
    float acc = 0.0f;
    for (int kx = 0; kx < k; kx++) {
        const float a = w[t * k + kx] * eout[(long long)tok_pairs[t * k + kx] * dim + i];
        acc += isfinite(a) ? a : 0.0f;
    }
    hidden[idx] += acc;
}

// ── Column-batched position-dependent ops (grid.y = column) ──
// Same arithmetic as the single-token rope / rope_longrope / store kernels;
// `has_ff` selects the per-pair frequency divisors, `has_bt` the paged map.

__device__ __forceinline__ float pg_theta(int pos, int d, int head_dim, float freq_base,
                                          const float* ff, int has_ff) {
    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float th = (float)pos * powf(theta_scale, (float)d);
    if (has_ff) { float f = ff[d]; if (f > 0.0f) th = th / f; }
    return th;
}

extern "C" __global__ void prefill_rope_n_f32(
    float* __restrict__ data, const int* __restrict__ pos, const float* __restrict__ ff,
    int has_ff, int num_heads, int head_dim, float freq_base, int stride
) {
    int c = blockIdx.y, half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * half) return;
    int d = idx % half, h = idx / half;
    float s, co; sincosf(pg_theta(pos[c], d, head_dim, freq_base, ff, has_ff), &s, &co);
    float* x = data + (size_t)c * stride + h * head_dim + d;
    float x0 = x[0], x1 = x[half];
    x[0]    = x0 * co - x1 * s;
    x[half] = x0 * s + x1 * co;
}

__device__ __forceinline__ size_t pg_slot(const int* bt, int has_bt, int bs, int p, int kv_dim) {
    if (!has_bt) return (size_t)p * (size_t)kv_dim;
    return ((size_t)bt[p / bs] * bs + (p % bs)) * (size_t)kv_dim;
}

extern "C" __global__ void prefill_rope_store_n_f16(
    unsigned short* __restrict__ cache, const float* __restrict__ src,
    const int* __restrict__ pos, const float* __restrict__ ff, int has_ff,
    const int* __restrict__ bt, int has_bt, int bs,
    int num_heads, int head_dim, int kv_dim, float freq_base
) {
    int c = blockIdx.y, half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * half) return;
    int d = idx % half, h = idx / half, p = pos[c];
    float s, co; sincosf(pg_theta(p, d, head_dim, freq_base, ff, has_ff), &s, &co);
    const float* x = src + (size_t)c * kv_dim + h * head_dim + d;
    float x0 = x[0], x1 = x[half];
    unsigned short* o = cache + pg_slot(bt, has_bt, bs, p, kv_dim) + h * head_dim + d;
    o[0]    = pg_f2h(x0 * co - x1 * s);
    o[half] = pg_f2h(x0 * s + x1 * co);
}

extern "C" __global__ void prefill_store_n_f16(
    unsigned short* __restrict__ cache, const float* __restrict__ src,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs, int kv_dim
) {
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    cache[pg_slot(bt, has_bt, bs, pos[c], kv_dim) + i] = pg_f2h(src[(size_t)c * kv_dim + i]);
}

// OpusEdge ghost tier (block size 1): a table entry e <= -2 names int4 ghost
// slot g = -(e+2). Keys carry per-channel scale/min per 32-token group, values
// per-token scale/min per 32 channels (same layout the decode kernel reads).
__device__ __forceinline__ void pg_ghost_kv(
    const unsigned char* gkq, const float* gks, const unsigned char* gvq, const float* gvs,
    int g, int kvh, int head_dim, int kv_dim, int d, unsigned short& kh, unsigned short& vh
) {
    const unsigned char kb = gkq[(size_t)g * (kv_dim / 2) + kvh * (head_dim / 2) + (d >> 1)];
    const float* ks = gks + ((size_t)(g >> 5) * kv_dim + kvh * head_dim) * 2;
    const float kn = (float)((d & 1) ? (kb >> 4) : (kb & 15));
    kh = pg_f2h(kn * ks[2 * d] + ks[2 * d + 1]);
    const unsigned char vb = gvq[(size_t)g * (kv_dim / 2) + kvh * (head_dim / 2) + (d >> 1)];
    const float* vs = gvs + (size_t)g * (kv_dim / 16) + ((kvh * head_dim + d) >> 5) * 2;
    const float vn = (float)((d & 1) ? (vb >> 4) : (vb & 15));
    vh = pg_f2h(vn * vs[0] + vs[1]);
}

// ── Causal flash attention for a prefill chunk (f16 KV cache) ──
// Grid (ceil(n/FA_QT), num_heads), block 128. A block owns FA_QT consecutive
// query columns of one head and streams the K/V history through shared memory
// in FA_KT-key tiles, so each tile is read once per FA_QT queries instead of
// once per query (what reusing the decode kernel costs: O(n^2) cache reads).
// Online softmax; key j is visible to query c iff j <= pos[c].
// Thread map: query qi = tid / 8, lane-in-row r = tid % 8 (8 lanes per query,
// all inside one warp, so row reductions are 3 shuffles).
#define FA_QT 16
#define FA_KT 16
#define FA_MAXD 256

extern "C" __global__ void __launch_bounds__(128) prefill_flash_attn_f16(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ k_cache, const unsigned short* __restrict__ v_cache,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, int head_dim, float scale,
    const unsigned char* __restrict__ gkq, const float* __restrict__ gks,
    const unsigned char* __restrict__ gvq, const float* __restrict__ gvs
) {
    __shared__ float Qs[FA_QT][FA_MAXD];
    // +2 halves per row: keys r and r+8 of one query land in different banks.
    __shared__ unsigned short Ks[FA_KT][FA_MAXD + 2];
    __shared__ unsigned short Vs[FA_KT][FA_MAXD + 2];
    __shared__ float Ps[FA_QT][FA_KT];
    // Paged keys whose table entry is negative (OpusEdge evicted / ghost)
    // are masked; reading them would index the pool with a negative slot.
    __shared__ unsigned char Kok[FA_KT];

    const int tid = threadIdx.x, qi = tid >> 3, r = tid & 7;
    const int c0 = blockIdx.x * FA_QT, h = blockIdx.y;
    const int kvh = h / (num_heads / num_kv_heads);
    const int q_rows = num_heads * head_dim, kv_dim = num_kv_heads * head_dim;
    const int c = c0 + qi;
    const bool live = c < n;
    const int my_pos = live ? pos[c] : -1;
    const int last = min(c0 + FA_QT, n) - 1;
    const int max_pos = pos[last];

    for (int i = tid; i < FA_QT * head_dim; i += 128) {
        int qq = i / head_dim, d = i % head_dim;
        Qs[qq][d] = (c0 + qq < n) ? q[(size_t)(c0 + qq) * q_rows + h * head_dim + d] * scale : 0.0f;
    }

    float m = -1e30f, l = 0.0f;
    float o[FA_MAXD / 8];
    const int nd = (head_dim + 7) / 8;
    for (int i = 0; i < nd; i++) o[i] = 0.0f;

    for (int j0 = 0; j0 <= max_pos; j0 += FA_KT) {
        __syncthreads();
        for (int i = tid; i < FA_KT * head_dim; i += 128) {
            int kk = i / head_dim, d = i % head_dim, j = j0 + kk;
            unsigned short kv = 0, vv = 0;
            const int e = (has_bt && j <= max_pos) ? bt[j / bs] : 0;
            const bool ghost = gkq != nullptr && j <= max_pos && e <= -2;
            if (j <= max_pos && e >= 0) {
                size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
                size_t off = slot * kv_dim + kvh * head_dim + d;
                kv = k_cache[off]; vv = v_cache[off];
            } else if (ghost) {
                pg_ghost_kv(gkq, gks, gvq, gvs, -(e + 2), kvh, head_dim, kv_dim, d, kv, vv);
            }
            if (d == 0) Kok[kk] = (e >= 0) || ghost;
            Ks[kk][d] = kv; Vs[kk][d] = vv;
        }
        __syncthreads();

        // Scores for keys r and r+8 of this tile.
        float sc[2];
        float tmax = -1e30f;
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            int kk = r + 8 * t, j = j0 + kk;
            float acc = 0.0f;
            for (int d = 0; d < head_dim; d++) acc += Qs[qi][d] * pg_h2f(Ks[kk][d]);
            sc[t] = (live && j <= my_pos && Kok[kk]) ? acc : -1e30f;
            tmax = fmaxf(tmax, sc[t]);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
        float m_new = fmaxf(m, tmax);
        float alpha = __expf(m - m_new);
        float psum = 0.0f;
        #pragma unroll
        for (int t = 0; t < 2; t++) {
            float pv = (sc[t] <= -1e29f) ? 0.0f : __expf(sc[t] - m_new);
            Ps[qi][r + 8 * t] = pv;
            psum += pv;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
        l = l * alpha + psum;
        m = m_new;
        __syncwarp();
        for (int i = 0; i < nd; i++) {
            int d = r + 8 * i;
            if (d < head_dim) {
                float acc = o[i] * alpha;
                for (int kk = 0; kk < FA_KT; kk++) acc += Ps[qi][kk] * pg_h2f(Vs[kk][d]);
                o[i] = acc;
            }
        }
    }
    if (live) {
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        for (int i = 0; i < nd; i++) {
            int d = r + 8 * i;
            if (d < head_dim) out[(size_t)c * q_rows + h * head_dim + d] = o[i] * inv;
        }
    }
}

// ── Tensor-core causal flash attention (FlashAttention-2 shape) ──
// Grid (ceil(n/64), num_heads), block 128: warp w owns query rows
// c0+16w .. c0+16w+15 of head h. Q lives in registers as m16n8k16 A fragments
// (pre-scaled, f16); K/V tiles of FA2_KT keys are shared by all 64 queries.
// S = Q·Kᵀ and O += P·V both run on mma; P never leaves registers (the C
// fragment of S is laid out exactly as the A fragment P needs). head_dim must
// be a multiple of 16 and <= 128 (O + Q fragments stay in registers).
#define FA2_KT 32
#define FA2_MAXD 128

extern "C" __global__ void __launch_bounds__(128) prefill_flash_attn_mma_f16(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ k_cache, const unsigned short* __restrict__ v_cache,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, int head_dim, float scale,
    const unsigned char* __restrict__ gkq, const float* __restrict__ gks,
    const unsigned char* __restrict__ gvq, const float* __restrict__ gvs
) {
    __shared__ __align__(16) unsigned short Ks[FA2_KT][FA2_MAXD + 8];   // [key][d]
    __shared__ __align__(16) unsigned short Vt[FA2_MAXD][FA2_KT + 8];   // [d][key]
    __shared__ unsigned char Kok[FA2_KT];   // negative table entry → masked

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int c0 = blockIdx.x * 64, h = blockIdx.y;
    const int kvh = h / (num_heads / num_kv_heads);
    const int q_rows = num_heads * head_dim, kv_dim = num_kv_heads * head_dim;
    const int ksteps = head_dim / 16, dtiles = head_dim / 8;

    const int rowA = c0 + warp * 16 + g, rowB = rowA + 8;   // this lane's two query rows
    const int posA = rowA < n ? pos[rowA] : -1;
    const int posB = rowB < n ? pos[rowB] : -1;
    const int last = min(c0 + 64, n) - 1;
    const int max_pos = pos[last];

    // Q fragments (scale folded in).
    unsigned int qa[FA2_MAXD / 16][4];
    for (int ks = 0; ks < ksteps; ks++) {
        int d0 = ks * 16 + 2 * t;
        const float* qA = q + (size_t)rowA * q_rows + h * head_dim;
        const float* qB = q + (size_t)rowB * q_rows + h * head_dim;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if (rowA < n) { a0 = qA[d0]; a1 = qA[d0 + 1]; a2 = qA[d0 + 8]; a3 = qA[d0 + 9]; }
        if (rowB < n) { b0 = qB[d0]; b1 = qB[d0 + 1]; b2 = qB[d0 + 8]; b3 = qB[d0 + 9]; }
        qa[ks][0] = pg_pack(a0 * scale, a1 * scale);
        qa[ks][1] = pg_pack(b0 * scale, b1 * scale);
        qa[ks][2] = pg_pack(a2 * scale, a3 * scale);
        qa[ks][3] = pg_pack(b2 * scale, b3 * scale);
    }

    float o[FA2_MAXD / 8][4];
    for (int i = 0; i < dtiles; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -1e30f, mB = -1e30f, lA = 0.0f, lB = 0.0f;

    for (int j0 = 0; j0 <= max_pos; j0 += FA2_KT) {
        __syncthreads();
        // K tile as [key][d] (pairs of halves), V tile transposed to [d][key].
        for (int i = tid; i < FA2_KT * (head_dim / 2); i += 128) {
            int kk = i / (head_dim / 2), d = (i % (head_dim / 2)) * 2, j = j0 + kk;
            unsigned int kv = 0, vv = 0;
            const int e = (has_bt && j <= max_pos) ? bt[j / bs] : 0;
            const bool ghost = gkq != nullptr && j <= max_pos && e <= -2;
            if (j <= max_pos && e >= 0) {
                size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
                size_t off = slot * kv_dim + kvh * head_dim + d;
                kv = *(const unsigned int*)(k_cache + off);
                vv = *(const unsigned int*)(v_cache + off);
            } else if (ghost) {
                unsigned short k0, v0, k1, v1;
                pg_ghost_kv(gkq, gks, gvq, gvs, -(e + 2), kvh, head_dim, kv_dim, d, k0, v0);
                pg_ghost_kv(gkq, gks, gvq, gvs, -(e + 2), kvh, head_dim, kv_dim, d + 1, k1, v1);
                kv = (unsigned int)k0 | ((unsigned int)k1 << 16);
                vv = (unsigned int)v0 | ((unsigned int)v1 << 16);
            }
            if (d == 0) Kok[kk] = (e >= 0) || ghost;
            *(unsigned int*)&Ks[kk][d] = kv;
            Vt[d][kk] = (unsigned short)(vv & 0xFFFF);
            Vt[d + 1][kk] = (unsigned short)(vv >> 16);
        }
        __syncthreads();

        // S = Q·Kᵀ: 16 rows x FA2_KT keys = FA2_KT/8 n-tiles.
        float sc[FA2_KT / 8][4];
        #pragma unroll
        for (int nt = 0; nt < FA2_KT / 8; nt++) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            for (int ks = 0; ks < ksteps; ks++) {
                unsigned int b[2];
                b[0] = *(const unsigned int*)&Ks[nt * 8 + g][ks * 16 + 2 * t];
                b[1] = *(const unsigned int*)&Ks[nt * 8 + g][ks * 16 + 8 + 2 * t];
                pg_mma(sc[nt], qa[ks], b);
            }
        }
        // Causal mask + online softmax (rows A = g, B = g+8; 4 lanes per row).
        float tmA = -1e30f, tmB = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < FA2_KT / 8; nt++) {
            int j = j0 + nt * 8 + 2 * t;
            const bool ok0 = Kok[nt * 8 + 2 * t], ok1 = Kok[nt * 8 + 2 * t + 1];
            if (j     > posA || !ok0) sc[nt][0] = -1e30f;
            if (j + 1 > posA || !ok1) sc[nt][1] = -1e30f;
            if (j     > posB || !ok0) sc[nt][2] = -1e30f;
            if (j + 1 > posB || !ok1) sc[nt][3] = -1e30f;
            tmA = fmaxf(tmA, fmaxf(sc[nt][0], sc[nt][1]));
            tmB = fmaxf(tmB, fmaxf(sc[nt][2], sc[nt][3]));
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        float mnA = fmaxf(mA, tmA), mnB = fmaxf(mB, tmB);
        float alA = __expf(mA - mnA), alB = __expf(mB - mnB);
        float psA = 0.0f, psB = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < FA2_KT / 8; nt++) {
            sc[nt][0] = sc[nt][0] <= -1e29f ? 0.0f : __expf(sc[nt][0] - mnA);
            sc[nt][1] = sc[nt][1] <= -1e29f ? 0.0f : __expf(sc[nt][1] - mnA);
            sc[nt][2] = sc[nt][2] <= -1e29f ? 0.0f : __expf(sc[nt][2] - mnB);
            sc[nt][3] = sc[nt][3] <= -1e29f ? 0.0f : __expf(sc[nt][3] - mnB);
            psA += sc[nt][0] + sc[nt][1];
            psB += sc[nt][2] + sc[nt][3];
        }
        psA += __shfl_xor_sync(0xffffffff, psA, 1);
        psA += __shfl_xor_sync(0xffffffff, psA, 2);
        psB += __shfl_xor_sync(0xffffffff, psB, 1);
        psB += __shfl_xor_sync(0xffffffff, psB, 2);
        lA = lA * alA + psA; lB = lB * alB + psB;
        mA = mnA; mB = mnB;
        for (int i = 0; i < dtiles; i++) {
            o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB;
        }
        // O += P·V: P's S-fragments become A fragments, 16 keys per k-step.
        #pragma unroll
        for (int kk = 0; kk < FA2_KT / 16; kk++) {
            unsigned int pa[4];
            pa[0] = pg_pack(sc[2 * kk][0], sc[2 * kk][1]);
            pa[1] = pg_pack(sc[2 * kk][2], sc[2 * kk][3]);
            pa[2] = pg_pack(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
            pa[3] = pg_pack(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
            for (int dt = 0; dt < dtiles; dt++) {
                unsigned int b[2];
                b[0] = *(const unsigned int*)&Vt[dt * 8 + g][kk * 16 + 2 * t];
                b[1] = *(const unsigned int*)&Vt[dt * 8 + g][kk * 16 + 8 + 2 * t];
                pg_mma(o[dt], pa, b);
            }
        }
    }
    float iA = lA > 0.0f ? 1.0f / lA : 0.0f, iB = lB > 0.0f ? 1.0f / lB : 0.0f;
    for (int dt = 0; dt < dtiles; dt++) {
        int d = dt * 8 + 2 * t;
        if (rowA < n) {
            float* oA = out + (size_t)rowA * q_rows + h * head_dim + d;
            oA[0] = o[dt][0] * iA; oA[1] = o[dt][1] * iA;
        }
        if (rowB < n) {
            float* oB = out + (size_t)rowB * q_rows + h * head_dim + d;
            oB[0] = o[dt][2] * iB; oB[1] = o[dt][3] * iB;
        }
    }
}

// Tensor-core causal prefill attention for head_dim up to 256, over an f16
// or a quantized KV cache. Same FlashAttention-2 shape as
// prefill_flash_attn_mma_f16 (64 query rows per block, 32-key tiles, m16n8k16
// mma), with two changes:
//  - the output is split into 128-dim chunks across blockIdx.z, so Q (all of
//    head_dim, for the scores) and O (one chunk) fit in registers at hd=256;
//    the scores are recomputed per chunk;
//  - the K/V tile loader dequantizes the cache into the f16 shared tiles.
// kvmode: 0 f16 K/V; 1 int4 KIVI K + rotated int4 V; 2 int8 K + rotated int4 V
// (k8v4); 3 int8 K + int8 V. Modes 1/2 leave the output in the rotated V
// basis: the caller applies kvrot_inverse_rows afterwards.
// KIVI groups count as closed relative to the last stored position pos[n-1].
#define FA3_KT 32
__device__ __forceinline__ int fa3_nib(unsigned int v) { return (int)v - (int)((v & 8u) << 1); }
template <int MAXD, int DO>
__device__ __forceinline__ void fa3_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, int head_dim, float scale,
    int kvmode, int kivi_res_off, float softcap, int window
) {
    __shared__ __align__(16) unsigned short Ks[FA3_KT][MAXD + 8];
    __shared__ __align__(16) unsigned short Vt[DO][FA3_KT + 8];
    __shared__ unsigned char Kok[FA3_KT];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int c0 = blockIdx.x * 64, h = blockIdx.y, dc = blockIdx.z * DO;
    const int kvh = h / (num_heads / num_kv_heads);
    const int q_rows = num_heads * head_dim, kv_dim = num_kv_heads * head_dim;
    const size_t head_off = (size_t)kvh * head_dim;
    const int ksteps = head_dim / 16, dtiles = min(DO, head_dim - dc) / 8;
    const int G = head_dim / 32;

    const int rowA = c0 + warp * 16 + g, rowB = rowA + 8;
    const int posA = rowA < n ? pos[rowA] : -1;
    const int posB = rowB < n ? pos[rowB] : -1;
    const int last = min(c0 + 64, n) - 1;
    const int max_pos = pos[last];
    const int kivi_done = ((pos[n - 1] + 1) >> 5) << 5;

    unsigned int qa[MAXD / 16][4];
    for (int k = 0; k < ksteps; k++) {
        int d0 = k * 16 + 2 * t;
        const float* qA = q + (size_t)rowA * q_rows + h * head_dim;
        const float* qB = q + (size_t)rowB * q_rows + h * head_dim;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if (rowA < n) { a0 = qA[d0]; a1 = qA[d0 + 1]; a2 = qA[d0 + 8]; a3 = qA[d0 + 9]; }
        if (rowB < n) { b0 = qB[d0]; b1 = qB[d0 + 1]; b2 = qB[d0 + 8]; b3 = qB[d0 + 9]; }
        qa[k][0] = pg_pack(a0 * scale, a1 * scale);
        qa[k][1] = pg_pack(b0 * scale, b1 * scale);
        qa[k][2] = pg_pack(a2 * scale, a3 * scale);
        qa[k][3] = pg_pack(b2 * scale, b3 * scale);
    }
    float o[DO / 8][4];
    for (int i = 0; i < DO / 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float mA = -1e30f, mB = -1e30f, lA = 0.0f, lB = 0.0f;

    // Sliding window: query p sees keys (p - window, p]. Tiles wholly before
    // the first query row's window are skipped.
    const int first_pos = pos[c0];
    const int j_start = window > 0 ? (max(0, first_pos - window + 1) / FA3_KT) * FA3_KT : 0;
    for (int j0 = j_start; j0 <= max_pos; j0 += FA3_KT) {
        __syncthreads();
        // K tile [key][d], all of head_dim.
        for (int i = tid; i < FA3_KT * (head_dim / 2); i += 128) {
            const int kk = i / (head_dim / 2), d = (i % (head_dim / 2)) * 2, j = j0 + kk;
            const int e = (has_bt && j <= max_pos) ? bt[j / bs] : 0;
            unsigned int kv = 0;
            if (j <= max_pos && e >= 0) {
                const size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
                const size_t off = slot * kv_dim + head_off + d;
                if (kvmode == 0) {
                    kv = *(const unsigned int*)((const unsigned short*)kp + off);
                } else if (kvmode == 1) {
                    if (j >= kivi_done) {
                        kv = *(const unsigned int*)(ks + kivi_res_off + (size_t)(j & 31) * kv_dim + head_off + d);
                    } else {
                        const unsigned int b = kp[off >> 1];
                        const unsigned short* cs = ks + ((size_t)(j >> 5) * kv_dim + head_off + d) * 2;
                        kv = pg_pack((float)(b & 15u) * pg_h2f(cs[0]) + pg_h2f(cs[1]),
                                     (float)(b >> 4) * pg_h2f(cs[2]) + pg_h2f(cs[3]));
                    }
                } else {
                    const float sk = pg_h2f(ks[slot * num_kv_heads + kvh]);
                    kv = pg_pack((float)(signed char)kp[off] * sk, (float)(signed char)kp[off + 1] * sk);
                }
            }
            if (d == 0) Kok[kk] = (j <= max_pos) && e >= 0;
            *(unsigned int*)&Ks[kk][d] = kv;
        }
        // V tile [d][key], this block's output chunk only.
        for (int i = tid; i < FA3_KT * (DO / 2); i += 128) {
            const int kk = i / (DO / 2), dl = (i % (DO / 2)) * 2, d = dc + dl, j = j0 + kk;
            const int e = (has_bt && j <= max_pos) ? bt[j / bs] : 0;
            float v0 = 0.0f, v1 = 0.0f;
            if (d < head_dim && j <= max_pos && e >= 0) {
                const size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
                const size_t off = slot * kv_dim + head_off + d;
                if (kvmode == 0) {
                    const unsigned int vv = *(const unsigned int*)((const unsigned short*)vp + off);
                    v0 = pg_h2f((unsigned short)(vv & 0xFFFF)); v1 = pg_h2f((unsigned short)(vv >> 16));
                } else if (kvmode == 3) {
                    const float sv = pg_h2f(vs[slot * num_kv_heads + kvh]);
                    v0 = (float)(signed char)vp[off] * sv; v1 = (float)(signed char)vp[off + 1] * sv;
                } else {
                    const unsigned int b = vp[off >> 1];
                    const float sv = pg_h2f(vs[(slot * num_kv_heads + kvh) * G + (d >> 5)]);
                    v0 = (float)fa3_nib(b & 15u) * sv; v1 = (float)fa3_nib(b >> 4) * sv;
                }
            }
            Vt[dl][kk] = pg_f2h(v0);
            Vt[dl + 1][kk] = pg_f2h(v1);
        }
        __syncthreads();

        float sc[FA3_KT / 8][4];
        #pragma unroll
        for (int nt = 0; nt < FA3_KT / 8; nt++) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            for (int k = 0; k < ksteps; k++) {
                unsigned int b[2];
                b[0] = *(const unsigned int*)&Ks[nt * 8 + g][k * 16 + 2 * t];
                b[1] = *(const unsigned int*)&Ks[nt * 8 + g][k * 16 + 8 + 2 * t];
                pg_mma(sc[nt], qa[k], b);
            }
        }
        float tmA = -1e30f, tmB = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < FA3_KT / 8; nt++) {
            int j = j0 + nt * 8 + 2 * t;
            const bool ok0 = Kok[nt * 8 + 2 * t], ok1 = Kok[nt * 8 + 2 * t + 1];
            if (softcap > 0.0f) {
                #pragma unroll
                for (int r = 0; r < 4; r++) sc[nt][r] = softcap * tanhf(sc[nt][r] / softcap);
            }
            const int loA = window > 0 ? posA - window + 1 : -1, loB = window > 0 ? posB - window + 1 : -1;
            if (j     > posA || j     < loA || !ok0) sc[nt][0] = -1e30f;
            if (j + 1 > posA || j + 1 < loA || !ok1) sc[nt][1] = -1e30f;
            if (j     > posB || j     < loB || !ok0) sc[nt][2] = -1e30f;
            if (j + 1 > posB || j + 1 < loB || !ok1) sc[nt][3] = -1e30f;
            tmA = fmaxf(tmA, fmaxf(sc[nt][0], sc[nt][1]));
            tmB = fmaxf(tmB, fmaxf(sc[nt][2], sc[nt][3]));
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        float mnA = fmaxf(mA, tmA), mnB = fmaxf(mB, tmB);
        float alA = __expf(mA - mnA), alB = __expf(mB - mnB);
        float psA = 0.0f, psB = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < FA3_KT / 8; nt++) {
            sc[nt][0] = sc[nt][0] <= -1e29f ? 0.0f : __expf(sc[nt][0] - mnA);
            sc[nt][1] = sc[nt][1] <= -1e29f ? 0.0f : __expf(sc[nt][1] - mnA);
            sc[nt][2] = sc[nt][2] <= -1e29f ? 0.0f : __expf(sc[nt][2] - mnB);
            sc[nt][3] = sc[nt][3] <= -1e29f ? 0.0f : __expf(sc[nt][3] - mnB);
            psA += sc[nt][0] + sc[nt][1];
            psB += sc[nt][2] + sc[nt][3];
        }
        psA += __shfl_xor_sync(0xffffffff, psA, 1);
        psA += __shfl_xor_sync(0xffffffff, psA, 2);
        psB += __shfl_xor_sync(0xffffffff, psB, 1);
        psB += __shfl_xor_sync(0xffffffff, psB, 2);
        lA = lA * alA + psA; lB = lB * alB + psB;
        mA = mnA; mB = mnB;
        for (int i = 0; i < dtiles; i++) {
            o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB;
        }
        #pragma unroll
        for (int kk = 0; kk < FA3_KT / 16; kk++) {
            unsigned int pa[4];
            pa[0] = pg_pack(sc[2 * kk][0], sc[2 * kk][1]);
            pa[1] = pg_pack(sc[2 * kk][2], sc[2 * kk][3]);
            pa[2] = pg_pack(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
            pa[3] = pg_pack(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
            for (int dt = 0; dt < dtiles; dt++) {
                unsigned int b[2];
                b[0] = *(const unsigned int*)&Vt[dt * 8 + g][kk * 16 + 2 * t];
                b[1] = *(const unsigned int*)&Vt[dt * 8 + g][kk * 16 + 8 + 2 * t];
                pg_mma(o[dt], pa, b);
            }
        }
    }
    float iA = lA > 0.0f ? 1.0f / lA : 0.0f, iB = lB > 0.0f ? 1.0f / lB : 0.0f;
    for (int dt = 0; dt < dtiles; dt++) {
        int d = dc + dt * 8 + 2 * t;
        if (rowA < n) {
            float* oA = out + (size_t)rowA * q_rows + h * head_dim + d;
            oA[0] = o[dt][0] * iA; oA[1] = o[dt][1] * iA;
        }
        if (rowB < n) {
            float* oB = out + (size_t)rowB * q_rows + h * head_dim + d;
            oB[0] = o[dt][2] * iB; oB[1] = o[dt][3] * iB;
        }
    }
}

// grid ((n+63)/64, num_heads, ceil(head_dim/128)), 128 threads. head_dim % 16
// == 0, <= 256.
extern "C" __global__ void __launch_bounds__(128) prefill_flash_attn_mma_q(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, int head_dim, float scale,
    int kvmode, int kivi_res_off, float softcap, int window
) {
    if (head_dim <= 128)
        fa3_body<128, 128>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                           head_dim, scale, kvmode, kivi_res_off, softcap, window);
    else
        fa3_body<256, 128>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                           head_dim, scale, kvmode, kivi_res_off, softcap, window);
}

// Pipelined tensor-core causal prefill attention over an f16 KV cache, for
// head_dim 128 or 256 (`prefill_fa2_f16_d128` / `_d256`). Versus
// prefill_flash_attn_mma_q (the general/quantized kernel), three changes, all
// after llama.cpp's fattn-mma-f16 (algorithm only):
//  - one block covers the whole head: no blockIdx.z output split, so the
//    scores Q·Kᵀ are computed and K is read once instead of once per 128 dims;
//  - K and V tiles arrive by cp.async in a two-stage pipeline: V_j loads
//    while the scores of tile j are computed, K_{j+1} while P·V_j runs;
//  - V stays [key][d] in shared memory and its B fragments come from
//    ldmatrix.x4.trans, so the tile is a straight 16-byte copy.
// At 32k context on Ornith the split-output kernel was 72% of prefill GPU
// time (2.4 TFLOPS). Grid (ceil(n/64), num_heads), block 128.
#define FB_KT 32
__device__ __forceinline__ void fb_cp16(void* smem, const void* gsrc, bool ok) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int sz = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gsrc), "r"(sz));
}
__device__ __forceinline__ void fb_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void fb_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

template <int D>
__device__ __forceinline__ void fb_load_tile(
    unsigned short (*T)[D + 8], const unsigned short* __restrict__ cache, int j0, int max_pos,
    const int* __restrict__ bt, int has_bt, int bs, int kv_dim, size_t head_off, int tid,
    unsigned char* ok_out
) {
    constexpr int CH = D / 8;
    #pragma unroll 2
    for (int i = tid; i < FB_KT * CH; i += 128) {
        const int kk = i / CH, c = (i % CH) * 8, j = j0 + kk;
        int e = 0;
        bool ok = j <= max_pos;
        if (ok && has_bt) { e = bt[j / bs]; ok = e >= 0; }
        const size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
        const unsigned short* src = ok ? cache + slot * kv_dim + head_off + c : cache;
        fb_cp16(&T[kk][c], src, ok);
        if (ok_out != nullptr && c == 0) ok_out[kk] = ok;
    }
}

// Quantized K or V tile -> f16 [key][d] shared tile, synchronously (the
// cache formats of prefill_flash_attn_mma_q: kvmode 1 KIVI int4 K / rotated
// int4 V, 2 int8 K / rotated int4 V, 3 int8 K / int8 V). `is_k` picks the K
// or V format; `ok_out` (K only) records which keys exist.
template <int D>
__device__ __forceinline__ void fq_load_tile(
    unsigned short (*T)[D + 8], bool is_k, const unsigned char* __restrict__ cp,
    const unsigned short* __restrict__ cs, int kvmode, int kivi_res_off, int kivi_done,
    int j0, int max_pos, const int* __restrict__ bt, int has_bt, int bs, int kv_dim,
    size_t head_off, int num_kv_heads, int kvh, int tid, unsigned char* ok_out
) {
    constexpr int G = D / 32;
    // 8 dims per thread-step: one 4-byte (int4) or 8-byte (int8) load, one
    // scale lookup and one 16-byte shared store, instead of four of each.
    #pragma unroll 2
    for (int i = tid; i < FB_KT * (D / 8); i += 128) {
        const int kk = i / (D / 8), d = (i % (D / 8)) * 8, j = j0 + kk;
        int e = 0;
        bool ok = j <= max_pos;
        if (ok && has_bt) { e = bt[j / bs]; ok = e >= 0; }
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
            const size_t slot = has_bt ? ((size_t)e * bs + (j % bs)) : (size_t)j;
            const size_t off = slot * kv_dim + head_off + d;
            float f[8];
            if (is_k && kvmode == 1 && j >= kivi_done) {
                w = *(const uint4*)(cs + kivi_res_off + (size_t)(j & 31) * kv_dim + head_off + d);
            } else {
                if (is_k && kvmode == 1) {
                    const unsigned int b = *(const unsigned int*)(cp + (off >> 1));
                    const unsigned short* c = cs + ((size_t)(j >> 5) * kv_dim + head_off + d) * 2;
                    const uint4 c0 = *(const uint4*)c, c1 = *(const uint4*)(c + 8);
                    const unsigned short* h = (const unsigned short*)&c0;
                    const unsigned short* h1 = (const unsigned short*)&c1;
                    #pragma unroll
                    for (int t = 0; t < 8; t++) {
                        const unsigned short sc = t < 4 ? h[2 * t] : h1[2 * (t - 4)];
                        const unsigned short mn = t < 4 ? h[2 * t + 1] : h1[2 * (t - 4) + 1];
                        f[t] = (float)((b >> (4 * t)) & 15u) * pg_h2f(sc) + pg_h2f(mn);
                    }
                } else if (is_k || kvmode == 3) {
                    const float sc = pg_h2f(cs[slot * num_kv_heads + kvh]);
                    const uint2 q = *(const uint2*)(cp + off);
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        f[t]     = (float)(signed char)((q.x >> (8 * t)) & 255u) * sc;
                        f[t + 4] = (float)(signed char)((q.y >> (8 * t)) & 255u) * sc;
                    }
                } else {
                    const unsigned int b = *(const unsigned int*)(cp + (off >> 1));
                    const float sc = pg_h2f(cs[(slot * num_kv_heads + kvh) * G + (d >> 5)]);
                    #pragma unroll
                    for (int t = 0; t < 8; t++) f[t] = (float)fa3_nib((b >> (4 * t)) & 15u) * sc;
                }
                w = make_uint4(pg_pack(f[0], f[1]), pg_pack(f[2], f[3]), pg_pack(f[4], f[5]), pg_pack(f[6], f[7]));
            }
        }
        if (ok_out != nullptr && d == 0) ok_out[kk] = ok;
        *(uint4*)&T[kk][d] = w;
    }
}

// H: accumulate O = P·V in f16 (mma ...f16.f16.f16.f16), as llama.cpp's
// MMA flash attention does on Turing+. On GeForce parts f16-accumulate MMAs
// issue at twice the f32-accumulate rate, and O takes D/4 registers instead
// of D/2. The running max is offset by ln 8 (FA_MAX_OFF) so P, and with it
// O and the row sum, sit 8x below the f16 range; O/l is unchanged.
#define FA_MAX_OFF (3.0f * 0.6931f)
__device__ __forceinline__ void pg_mma_h(unsigned int* c, const unsigned int* a, const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned int pg_hmul2(unsigned int x, unsigned int s) {
    unsigned int r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(s)); return r;
}
template <int D, bool H>
__device__ __forceinline__ void fb_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kb, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vb, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window,
    int kvmode, int kivi_res_off
) {
    const unsigned short* kp = (const unsigned short*)kb;
    const unsigned short* vp = (const unsigned short*)vb;
    __shared__ __align__(16) unsigned short Ks[FB_KT][D + 8];
    __shared__ __align__(16) unsigned short Vs[FB_KT][D + 8];
    __shared__ unsigned char Kok[FB_KT];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int c0 = blockIdx.x * 64, h = blockIdx.y;
    const int kvh = h / (num_heads / num_kv_heads);
    const int q_rows = num_heads * D, kv_dim = num_kv_heads * D;
    const size_t head_off = (size_t)kvh * D;

    const int rowA = c0 + warp * 16 + g, rowB = rowA + 8;
    const int posA = rowA < n ? pos[rowA] : -1;
    const int posB = rowB < n ? pos[rowB] : -1;
    const int max_pos = pos[min(c0 + 64, n) - 1];
    const int kivi_done = ((pos[n - 1] + 1) >> 5) << 5;

    unsigned int qa[D / 16][4];
    #pragma unroll
    for (int k = 0; k < D / 16; k++) {
        const int d0 = k * 16 + 2 * t;
        const float* qA = q + (size_t)rowA * q_rows + h * D;
        const float* qB = q + (size_t)rowB * q_rows + h * D;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if (rowA < n) { a0 = qA[d0]; a1 = qA[d0 + 1]; a2 = qA[d0 + 8]; a3 = qA[d0 + 9]; }
        if (rowB < n) { b0 = qB[d0]; b1 = qB[d0 + 1]; b2 = qB[d0 + 8]; b3 = qB[d0 + 9]; }
        qa[k][0] = pg_pack(a0 * scale, a1 * scale);
        qa[k][1] = pg_pack(b0 * scale, b1 * scale);
        qa[k][2] = pg_pack(a2 * scale, a3 * scale);
        qa[k][3] = pg_pack(b2 * scale, b3 * scale);
    }
    float o[D / 8][4];
    unsigned int oh[H ? D / 8 : 1][2];
    if constexpr (H) {
        #pragma unroll
        for (int i = 0; i < D / 8; i++) { oh[i][0] = oh[i][1] = 0u; }
    } else {
        #pragma unroll
        for (int i = 0; i < D / 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    }
    float mA = -1e30f, mB = -1e30f, lA = 0.0f, lB = 0.0f;

    const int first_pos = pos[c0];
    const int j_start = window > 0 ? (max(0, first_pos - window + 1) / FB_KT) * FB_KT : 0;
    // f16: cp.async, overlapped with compute. Quantized: dequantized in place
    // (synchronous), the two-block occupancy hides part of the latency.
    auto load_k = [&](int jj) {
        if (kvmode == 0) { fb_load_tile<D>(Ks, kp, jj, max_pos, bt, has_bt, bs, kv_dim, head_off, tid, Kok); fb_commit(); }
        else fq_load_tile<D>(Ks, true, kb, ks, kvmode, kivi_res_off, kivi_done, jj, max_pos, bt, has_bt, bs,
                             kv_dim, head_off, num_kv_heads, kvh, tid, Kok);
    };
    auto load_v = [&](int jj) {
        if (kvmode == 0) { fb_load_tile<D>(Vs, vp, jj, max_pos, bt, has_bt, bs, kv_dim, head_off, tid, nullptr); fb_commit(); }
        else fq_load_tile<D>(Vs, false, vb, vs, kvmode, kivi_res_off, kivi_done, jj, max_pos, bt, has_bt, bs,
                             kv_dim, head_off, num_kv_heads, kvh, tid, nullptr);
    };
    if (j_start <= max_pos) load_k(j_start);
    for (int j0 = j_start; j0 <= max_pos; j0 += FB_KT) {
        fb_wait_all();
        __syncthreads();                       // K_j landed; every warp finished P·V_{j-1}
        load_v(j0);

        float sc[FB_KT / 8][4];
        #pragma unroll
        for (int nt = 0; nt < FB_KT / 8; nt++) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            #pragma unroll
            for (int k = 0; k < D / 16; k++) {
                unsigned int b[2];
                b[0] = *(const unsigned int*)&Ks[nt * 8 + g][k * 16 + 2 * t];
                b[1] = *(const unsigned int*)&Ks[nt * 8 + g][k * 16 + 8 + 2 * t];
                pg_mma(sc[nt], qa[k], b);
            }
        }
        float tmA = -1e30f, tmB = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < FB_KT / 8; nt++) {
            const int j = j0 + nt * 8 + 2 * t;
            const bool ok0 = Kok[nt * 8 + 2 * t], ok1 = Kok[nt * 8 + 2 * t + 1];
            if (softcap > 0.0f) {
                #pragma unroll
                for (int r = 0; r < 4; r++) sc[nt][r] = softcap * tanhf(sc[nt][r] / softcap);
            }
            const int loA = window > 0 ? posA - window + 1 : -1, loB = window > 0 ? posB - window + 1 : -1;
            if (j     > posA || j     < loA || !ok0) sc[nt][0] = -1e30f;
            if (j + 1 > posA || j + 1 < loA || !ok1) sc[nt][1] = -1e30f;
            if (j     > posB || j     < loB || !ok0) sc[nt][2] = -1e30f;
            if (j + 1 > posB || j + 1 < loB || !ok1) sc[nt][3] = -1e30f;
            tmA = fmaxf(tmA, fmaxf(sc[nt][0], sc[nt][1]));
            tmB = fmaxf(tmB, fmaxf(sc[nt][2], sc[nt][3]));
        }
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 1));
        tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffff, tmA, 2));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 1));
        tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffff, tmB, 2));
        if constexpr (H) { tmA += FA_MAX_OFF; tmB += FA_MAX_OFF; }
        const float mnA = fmaxf(mA, tmA), mnB = fmaxf(mB, tmB);
        const float alA = __expf(mA - mnA), alB = __expf(mB - mnB);
        float psA = 0.0f, psB = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < FB_KT / 8; nt++) {
            sc[nt][0] = sc[nt][0] <= -1e29f ? 0.0f : __expf(sc[nt][0] - mnA);
            sc[nt][1] = sc[nt][1] <= -1e29f ? 0.0f : __expf(sc[nt][1] - mnA);
            sc[nt][2] = sc[nt][2] <= -1e29f ? 0.0f : __expf(sc[nt][2] - mnB);
            sc[nt][3] = sc[nt][3] <= -1e29f ? 0.0f : __expf(sc[nt][3] - mnB);
            psA += sc[nt][0] + sc[nt][1];
            psB += sc[nt][2] + sc[nt][3];
        }
        psA += __shfl_xor_sync(0xffffffff, psA, 1);
        psA += __shfl_xor_sync(0xffffffff, psA, 2);
        psB += __shfl_xor_sync(0xffffffff, psB, 1);
        psB += __shfl_xor_sync(0xffffffff, psB, 2);
        lA = lA * alA + psA; lB = lB * alB + psB;
        mA = mnA; mB = mnB;
        if constexpr (H) {
            const unsigned int sA = pg_pack(alA, alA), sB = pg_pack(alB, alB);
            #pragma unroll
            for (int i = 0; i < D / 8; i++) { oh[i][0] = pg_hmul2(oh[i][0], sA); oh[i][1] = pg_hmul2(oh[i][1], sB); }
        } else {
            #pragma unroll
            for (int i = 0; i < D / 8; i++) { o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB; }
        }

        fb_wait_all();
        __syncthreads();                       // V_j landed; every warp is done with K_j
        if (j0 + FB_KT <= max_pos) load_k(j0 + FB_KT);

        #pragma unroll
        for (int kk = 0; kk < FB_KT / 16; kk++) {
            unsigned int pa[4];
            pa[0] = pg_pack(sc[2 * kk][0], sc[2 * kk][1]);
            pa[1] = pg_pack(sc[2 * kk][2], sc[2 * kk][3]);
            pa[2] = pg_pack(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
            pa[3] = pg_pack(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
            const unsigned short* rowp = &Vs[kk * 16 + (lane & 15)][(lane >> 4) * 8];
            #pragma unroll
            for (int dp = 0; dp < D / 16; dp++) {
                unsigned int b[4];
                const unsigned s = (unsigned)__cvta_generic_to_shared(rowp + dp * 16);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(s));
                if constexpr (H) {
                    pg_mma_h(oh[2 * dp], pa, b);
                    pg_mma_h(oh[2 * dp + 1], pa, b + 2);
                } else {
                    pg_mma(o[2 * dp], pa, b);
                    pg_mma(o[2 * dp + 1], pa, b + 2);
                }
            }
        }
    }
    const float iA = lA > 0.0f ? 1.0f / lA : 0.0f, iB = lB > 0.0f ? 1.0f / lB : 0.0f;
    if constexpr (H) {
        #pragma unroll
        for (int i = 0; i < D / 8; i++) {
            o[i][0] = pg_h2f((unsigned short)(oh[i][0] & 0xFFFFu)); o[i][1] = pg_h2f((unsigned short)(oh[i][0] >> 16));
            o[i][2] = pg_h2f((unsigned short)(oh[i][1] & 0xFFFFu)); o[i][3] = pg_h2f((unsigned short)(oh[i][1] >> 16));
        }
    }
    #pragma unroll
    for (int dt = 0; dt < D / 8; dt++) {
        const int d = dt * 8 + 2 * t;
        if (rowA < n) {
            float* oA = out + (size_t)rowA * q_rows + h * D + d;
            *(float2*)oA = make_float2(o[dt][0] * iA, o[dt][1] * iA);
        }
        if (rowB < n) {
            float* oB = out + (size_t)rowB * q_rows + h * D + d;
            *(float2*)oB = make_float2(o[dt][2] * iB, o[dt][3] * iB);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) prefill_fa2_f16_d256(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<256, false>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2_f16_d128(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<128, false>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2_f16_d64(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<64, false>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
// Quantized caches (kvmode 1/2/3, same arguments as prefill_flash_attn_mma_q
// minus head_dim). Modes 1/2 leave the output in the rotated V basis.
extern "C" __global__ void __launch_bounds__(128) prefill_fa2_q_d256(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<256, false>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2_q_d128(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<128, false>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2_q_d64(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<64, false>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}

// f16-accumulate variants (fb_body<D, true>), same arguments.
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_f16_d256(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<256, true>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_f16_d128(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<128, true>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_f16_d64(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned char* __restrict__ vp,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, float softcap, int window
) {
    fb_body<64, true>(out, q, kp, nullptr, vp, nullptr, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, 0, 0);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_q_d256(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<256, true>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_q_d128(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<128, true>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}
extern "C" __global__ void __launch_bounds__(128) prefill_fa2h_q_d64(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ kp, const unsigned short* __restrict__ ks,
    const unsigned char* __restrict__ vp, const unsigned short* __restrict__ vs,
    const int* __restrict__ pos, const int* __restrict__ bt, int has_bt, int bs,
    int n, int num_heads, int num_kv_heads, float scale, int kvmode, int kivi_res_off,
    float softcap, int window
) {
    fb_body<64, true>(out, q, kp, ks, vp, vs, pos, bt, has_bt, bs, n, num_heads, num_kv_heads,
                 scale, softcap, window, kvmode, kivi_res_off);
}

// x[c*len + i] += b[i] for every column c.
extern "C" __global__ void prefill_add_bias_n(float* __restrict__ x, const float* __restrict__ b,
                                              int len, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len * n) return;
    x[i] += b[i % len];
}
"#;

/// **Phi-3/3.5/4 longrope** — separate PTX module so we only NVRTC-compile
/// it for models that have `rope_factors_long`/`rope_factors_short`
/// tensors (Phi family). Standard llama/qwen models skip this entirely.
///
/// Loaded by `kernel_dispatch::load_arch_gated` only when
/// `arch_variant.rope_long_factors == true`.
#[cfg(feature = "cuda")]
pub const ROPE_LONGROPE_KERNEL: &str = r#"
// RoPE with per-channel longrope/shortrope frequency scaling factors.
// Phi-3/3.5/4 use this to extend the trained 4k context to 128k:
//   freq_factors[d] is loaded from `<arch>.rope_factors_long.weight` (or
//   short variant depending on position vs n_ctx_orig). The standard RoPE
//   theta is divided by this per-channel factor — effectively stretching
//   the rotation period for high-d channels so they encode positions far
//   beyond the training context without numerical aliasing.
//
// Algorithm: theta = pos * freq_base^(-2d/head_dim) / freq_factors[d].
// Reference: llama.cpp src/models/phi3.cpp + ggml_rope_ext.
//   (Implementation written independently — no source copied.)
extern "C" __global__ void rope_longrope_f32(
    float* __restrict__ data,
    const int*   __restrict__ pos_buf,
    const float* __restrict__ freq_factors,
    int num_heads, int head_dim,
    float freq_base
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float base_theta = (float)pos * powf(theta_scale, (float)d);
    float ff = freq_factors[d];
    float theta = (ff > 0.0f) ? (base_theta / ff) : base_theta;
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = data[base];
    float x1 = data[base + half_dim];
    data[base]            = x0 * cos_val - x1 * sin_val;
    data[base + half_dim] = x0 * sin_val + x1 * cos_val;
}

extern "C" __global__ void rope_longrope_and_store_cache_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    const int*   __restrict__ pos_buf,
    const float* __restrict__ freq_factors,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float base_theta = (float)pos * powf(theta_scale, (float)d);
    float ff = freq_factors[d];
    float theta = (ff > 0.0f) ? (base_theta / ff) : base_theta;
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int kbase = head_idx * head_dim + d;
    float x0 = src[kbase];
    float x1 = src[kbase + half_dim];
    int offset = pos * kv_dim;
    cache[offset + kbase]            = x0 * cos_val - x1 * sin_val;
    cache[offset + kbase + half_dim] = x0 * sin_val + x1 * cos_val;
}

// f16-cache variants of the factor-scaled RoPE + K store — the CLI's default
// KV dtype, so a model carrying `rope_freqs` (Llama-3.1+) needs these on the
// main decode path, not just the f32 fallback. `block_table == nullptr` keeps
// the contiguous cache map; non-null resolves through the PagedAttention map.
__device__ __forceinline__ unsigned short ff_f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ void rope_ff_store_f16_body(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const float*    __restrict__ freq_factors,
    const int*      __restrict__ block_table,
    int block_size,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    if (idx >= num_heads * half_dim) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float base_theta = (float)pos * powf(theta_scale, (float)d);
    float ff = freq_factors[d];
    float theta = (ff > 0.0f) ? (base_theta / ff) : base_theta;
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int kbase = head_idx * head_dim + d;
    float x0 = src[kbase];
    float x1 = src[kbase + half_dim];
    size_t offset;
    if (block_table == nullptr) {
        offset = (size_t)pos * (size_t)kv_dim;
    } else {
        int slot = block_table[pos / block_size] * block_size + (pos % block_size);
        offset = (size_t)slot * (size_t)kv_dim;
    }
    cache[offset + kbase]            = ff_f32_to_f16(x0 * cos_val - x1 * sin_val);
    cache[offset + kbase + half_dim] = ff_f32_to_f16(x0 * sin_val + x1 * cos_val);
}

extern "C" __global__ void rope_longrope_and_store_cache_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const float*    __restrict__ freq_factors,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    rope_ff_store_f16_body(cache, src, pos_buf, freq_factors, nullptr, 0,
                           num_heads, head_dim, kv_dim, freq_base);
}

extern "C" __global__ void rope_longrope_and_store_cache_paged_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const float*    __restrict__ freq_factors,
    const int*      __restrict__ block_table,
    int block_size,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    rope_ff_store_f16_body(cache, src, pos_buf, freq_factors, block_table, block_size,
                           num_heads, head_dim, kv_dim, freq_base);
}
"#;

/// **Multi-section / IM-RoPE** — used by Qwen 2-VL / Qwen 3-VL / Qwen 3.5 /
/// Qwen 3.5-MoE / Qwen3-Next / Kimi Linear. Partitions the rotated dimensions
/// into up to 4 sections (`sections[4]`), each section reading its own
/// position stream from `pos_buf[0..4]`. For pure text models all 4 streams
/// hold the same value (just the token position); vision models pass
/// (t, h, w, extra) per-image-patch positions.
///
/// Two variants:
///   * **Standard mRoPE** (`is_imrope = 0`): each section is a contiguous
///     range of pair indices (sections.v[0] then v[1] then v[2] then v[3]).
///   * **IM-RoPE** (`is_imrope = 1`, Qwen3): interleaves t/h/w in modulo-3
///     fashion within their caps; everything past the caps is the "extra"
///     stream.
///
/// References (algorithm shape — independent reimplementation, no source copy):
///   - llama.cpp `ggml/src/ggml-cuda/rope.cu:184-268` (rope_multi template)
///   - llama.cpp `src/models/qwen35moe.cpp:324` (Qcur = ggml_rope_multi …)
///
/// inx single-token decode layout matches `rope_f32` above: data is
/// `[num_heads, head_dim]` flattened; this kernel rotates each head's
/// half-dim pair in place.
#[cfg(feature = "cuda")]
pub const ROPE_MULTI_KERNEL: &str = r#"
extern "C" __global__ void rope_multi_f32(
    float* __restrict__ data,
    const int* __restrict__ pos_buf,    // [4] position streams (text: all equal)
    const int* __restrict__ sections,   // [4] section pair-counts (sum == n_dims/2 typically)
    int num_heads, int head_dim,
    float freq_base,
    int is_imrope                       // 0 = standard mrope, 1 = Qwen3 IMRoPE
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;

    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    if (sect_dims <= 0) sect_dims = half_dim;   // safety: treat as single section
    int sec_w = sections[0] + sections[1];

    int sector = d % sect_dims;
    int pos_stream;
    if (is_imrope != 0) {
        // Qwen3 IMRoPE: modulo-3 interleaving within section caps
        int mod3 = sector % 3;
        if (mod3 == 0 && sector < 3 * sections[0])      pos_stream = 0;  // t
        else if (mod3 == 1 && sector < 3 * sections[1]) pos_stream = 1;  // h
        else if (mod3 == 2 && sector < 3 * sections[2]) pos_stream = 2;  // w
        else                                            pos_stream = 3;  // extra
    } else {
        // Standard mRoPE: contiguous ranges
        if (sector < sections[0])                   pos_stream = 0;
        else if (sector < sec_w)                    pos_stream = 1;
        else if (sector < sec_w + sections[2])      pos_stream = 2;
        else                                        pos_stream = 3;
    }

    int pos = pos_buf[pos_stream];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);

    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = data[base];
    float x1 = data[base + half_dim];
    data[base]            = x0 * cos_val - x1 * sin_val;
    data[base + half_dim] = x0 * sin_val + x1 * cos_val;
}

// Same as `rope_multi_f32` but writes the rotated K vector directly into the
// KV cache slot at `pos * kv_dim` — fused K-projection-output flow used by
// `gpu_rope_multi_and_store` to avoid the round-trip through scratch.
//
// Layout note: src is `[num_heads, head_dim]` (Kcur after the K projection),
// cache is `[max_seq, kv_dim]` row-major where kv_dim = num_kv_heads*head_dim.
extern "C" __global__ void rope_multi_and_store_cache_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    const int* __restrict__ pos_buf,
    const int* __restrict__ sections,
    int num_heads, int head_dim, int kv_dim,
    float freq_base,
    int is_imrope
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;

    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    if (sect_dims <= 0) sect_dims = half_dim;
    int sec_w = sections[0] + sections[1];

    int sector = d % sect_dims;
    int pos_stream;
    if (is_imrope != 0) {
        int mod3 = sector % 3;
        if (mod3 == 0 && sector < 3 * sections[0])      pos_stream = 0;
        else if (mod3 == 1 && sector < 3 * sections[1]) pos_stream = 1;
        else if (mod3 == 2 && sector < 3 * sections[2]) pos_stream = 2;
        else                                            pos_stream = 3;
    } else {
        if (sector < sections[0])                   pos_stream = 0;
        else if (sector < sec_w)                    pos_stream = 1;
        else if (sector < sec_w + sections[2])      pos_stream = 2;
        else                                        pos_stream = 3;
    }

    int pos = pos_buf[pos_stream];
    // For KV-cache writes, the cache slot index is the TEXT position (stream 0).
    int kv_slot = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);

    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int kbase = head_idx * head_dim + d;
    float x0 = src[kbase];
    float x1 = src[kbase + half_dim];
    int offset = kv_slot * kv_dim;
    cache[offset + kbase]            = x0 * cos_val - x1 * sin_val;
    cache[offset + kbase + half_dim] = x0 * sin_val + x1 * cos_val;
}

// **Partial multi-section rotary** for Qwen3.5-MoE Standard attention layers.
//
// Critical difference vs `rope_multi_f32`: only the first `n_rot` dims of each
// `head_dim`-wide head rotate; dims [n_rot, head_dim) pass through untouched
// (partial rotary, n_rot < head_dim). Pairing follows ggml NEOX:
//   pair (d, d + n_rot/2) for d in [0, n_rot/2)
// theta_scale uses n_rot (not head_dim) as the exponent base period.
//
// Multi-section / IMRoPE sector logic is identical to rope_multi_f32 but the
// section pair-counts sum to n_rot/2 (e.g. [11,11,10,0] -> 32 == 64/2).
extern "C" __global__ void rope_multi_partial_f32(
    float* __restrict__ data,
    const int* __restrict__ pos_buf,    // [4] position streams (text: all equal)
    const int* __restrict__ sections,   // [4] section pair-counts (sum == n_rot/2)
    int num_heads, int head_dim, int n_rot,
    float freq_base,
    const float* __restrict__ freq_mul, // [n_rot/2] per-pair multiplier (YaRN; ones otherwise)
    int is_imrope
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rot = n_rot / 2;
    int total = num_heads * half_rot;
    if (idx >= total) return;

    int d = idx % half_rot;
    int head_idx = idx / half_rot;

    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    if (sect_dims <= 0) sect_dims = half_rot;
    int sec_w = sections[0] + sections[1];

    int sector = d % sect_dims;
    int pos_stream;
    if (is_imrope != 0) {
        int mod3 = sector % 3;
        if (mod3 == 0 && sector < 3 * sections[0])      pos_stream = 0;
        else if (mod3 == 1 && sector < 3 * sections[1]) pos_stream = 1;
        else if (mod3 == 2 && sector < 3 * sections[2]) pos_stream = 2;
        else                                            pos_stream = 3;
    } else {
        if (sector < sections[0])                   pos_stream = 0;
        else if (sector < sec_w)                    pos_stream = 1;
        else if (sector < sec_w + sections[2])      pos_stream = 2;
        else                                        pos_stream = 3;
    }

    int pos = pos_buf[pos_stream];

    float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)pos * powf(theta_scale, (float)d) * freq_mul[d];

    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = data[base];
    float x1 = data[base + half_rot];
    data[base]           = x0 * cos_val - x1 * sin_val;
    data[base + half_rot] = x0 * sin_val + x1 * cos_val;
}

extern "C" __global__ void rope_multi_partial_n_f32(
    float* __restrict__ data,
    const int* __restrict__ pos_buf,    // [4] position streams (text: all equal)
    const int* __restrict__ sections,   // [4] section pair-counts (sum == n_rot/2)
    int num_heads, int head_dim, int n_rot,
    float freq_base,
    const float* __restrict__ freq_mul, // [n_rot/2] per-pair multiplier (YaRN; ones otherwise)
    int is_imrope,
    int stride
) {
    // Column-batched: grid.y = column c; data row at c*stride, positions at
    // pos_buf[4*c .. 4*c+4]. Arithmetic identical to rope_multi_partial_f32.
    data += (long long)blockIdx.y * stride;
    pos_buf += 4 * blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rot = n_rot / 2;
    int total = num_heads * half_rot;
    if (idx >= total) return;

    int d = idx % half_rot;
    int head_idx = idx / half_rot;

    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    if (sect_dims <= 0) sect_dims = half_rot;
    int sec_w = sections[0] + sections[1];

    int sector = d % sect_dims;
    int pos_stream;
    if (is_imrope != 0) {
        int mod3 = sector % 3;
        if (mod3 == 0 && sector < 3 * sections[0])      pos_stream = 0;
        else if (mod3 == 1 && sector < 3 * sections[1]) pos_stream = 1;
        else if (mod3 == 2 && sector < 3 * sections[2]) pos_stream = 2;
        else                                            pos_stream = 3;
    } else {
        if (sector < sections[0])                   pos_stream = 0;
        else if (sector < sec_w)                    pos_stream = 1;
        else if (sector < sec_w + sections[2])      pos_stream = 2;
        else                                        pos_stream = 3;
    }

    int pos = pos_buf[pos_stream];

    float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    float theta = (float)pos * powf(theta_scale, (float)d) * freq_mul[d];

    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = data[base];
    float x1 = data[base + half_rot];
    data[base]           = x0 * cos_val - x1 * sin_val;
    data[base + half_rot] = x0 * sin_val + x1 * cos_val;
}
"#;

/// **Qwen 3.5 / 3.5-MoE / 3-Next Gated DeltaNet 1D-conv step** —
/// single-token autoregressive depthwise causal conv1d for the **linear
/// attention** layers (NOT SSM / NOT Mamba — `LLM_TENSOR_SSM_A_NOSCAN`
/// in llama-arch.h:446 says "MUL instead of SSM_SCAN").
///
/// Naming note: llama.cpp reuses `SSM_*`-prefixed GGUF schema slots (KV
/// keys like `<arch>.ssm.conv_kernel`, tensor names like `blk.N.ssm_conv1d`)
/// as convenient storage for Gated DeltaNet parameters. **The algorithm
/// is `Gated DeltaNet` (Yang et al.), NOT state-space models.** We follow
/// the GGUF naming for metadata reads but call the kernel `gdn_*` for
/// clarity.
///
/// Differs from `ssm_conv_step_f32` (Falcon-H1 / Mamba2) in two ways:
///   1. **No bias term** — qwen35moe.cpp:88 loads `ssm_conv1d.weight` only,
///      no `.bias` sibling exists in the GGUF.
///   2. **No SiLU inside** — `delta-net-base.cpp:419-420` applies `ggml_silu`
///      separately AFTER the conv, so the kernel emits the raw linear sum.
///
/// State layout: `conv_state[conv_dim][d_conv-1]` channel-major, the same
/// shape Mamba2 uses for ITS conv state — we can re-use the existing
/// `conv_state: Vec<CudaSlice<f32>>` allocation slot on LlamaGpuModel.
///
/// Algorithm (per channel `c`):
///   xc[c] = sum_{j=0..d_conv-1} st[j] * w[c,j]  +  xnew[c] * w[c, d_conv-1]
///   st    = st[1..] || xnew[c]
///
/// Reference: ggml/src/ggml-cuda/ssm-conv.cu (which llama.cpp shares between
/// Mamba2 and Gated DeltaNet — same arithmetic, different bias/silu options).
/// Independent reimplementation — no source copied.
#[cfg(feature = "cuda")]
pub const GDN_CONV_QWEN35_KERNEL: &str = r#"
extern "C" __global__ void gdn_conv_step_qwen35_f32(
    float* __restrict__ xc,            // [conv_dim] output
    float* __restrict__ conv_state,    // [conv_dim * (d_conv - 1)] rolling history
    const float* __restrict__ x_new,   // [conv_dim] new input (qkv_mixed for this token)
    const float* __restrict__ w,       // [conv_dim * d_conv] channel-major kernel
    int conv_dim, int d_conv
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float xnew = x_new[c];
    const float* wc  = w + c * d_conv;
    float*       st  = conv_state + c * (d_conv - 1);

    // The new sample contributes via the last kernel tap; history taps multiply
    // the (d_conv-1) cached values. No bias, no activation — caller applies SiLU.
    float acc = xnew * wc[d_conv - 1];
    for (int j = 0; j < d_conv - 1; j++) {
        acc += st[j] * wc[j];
    }
    xc[c] = acc;

    // Shift state left, append the new sample. For d_conv=4 this is 3 stores.
    for (int j = 0; j < d_conv - 2; j++) {
        st[j] = st[j + 1];
    }
    st[d_conv - 2] = xnew;
}

// Whole prefill chunk in one launch: x is [n][conv_dim] (qkv-mixed columns),
// rewritten in place with silu(conv(x)). One thread per channel walks the
// tokens in order with the (d_conv-1)-sample window in registers, so the
// recurrence carries exactly as n calls of the step kernel would; the state is
// read once and written once. Requires d_conv <= 9.
extern "C" __global__ void gdn_conv_silu_batch_f32(
    float* __restrict__ x, float* __restrict__ conv_state, const float* __restrict__ w,
    int conv_dim, int d_conv, int n
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float* wc = w + (long long)c * d_conv;
    float* st = conv_state + (long long)c * (d_conv - 1);
    const int dm1 = d_conv - 1;
    float win[8];
    for (int j = 0; j < dm1; j++) win[j] = st[j];
    for (int t = 0; t < n; t++) {
        const long long at = (long long)t * conv_dim + c;
        const float xn = x[at];
        float acc = xn * wc[dm1];
        for (int j = 0; j < dm1; j++) acc += win[j] * wc[j];
        for (int j = 0; j + 1 < dm1; j++) win[j] = win[j + 1];
        win[dm1 - 1] = xn;
        x[at] = acc / (1.0f + expf(-acc));
    }
    for (int j = 0; j < dm1; j++) st[j] = win[j];
}

// Token-tiled variant: the (d_conv-1) inputs preceding each tile of `tt`
// tokens are first copied (unconvolved) into `halo[tile][j][c]` -- tile 0's
// from the conv state -- so every tile then convolves in parallel and in
// place. The last tile's window ends holding the chunk's final inputs, which
// become the new state. Grid (ceil(conv_dim/128), tiles).
extern "C" __global__ void gdn_conv_halo_f32(
    float* __restrict__ halo, const float* __restrict__ x, const float* __restrict__ conv_state,
    int conv_dim, int d_conv, int n, int tt
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, tile = blockIdx.y;
    if (c >= conv_dim) return;
    const int dm1 = d_conv - 1, t0 = tile * tt;
    for (int j = 0; j < dm1; j++) {
        const int t = t0 - dm1 + j;
        halo[((long long)tile * dm1 + j) * conv_dim + c] =
            t >= 0 ? x[(long long)t * conv_dim + c] : conv_state[(long long)c * dm1 + (dm1 + t)];
    }
}

extern "C" __global__ void gdn_conv_silu_tiled_f32(
    float* __restrict__ x, float* __restrict__ conv_state, const float* __restrict__ w,
    const float* __restrict__ halo, int conv_dim, int d_conv, int n, int tt
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, tile = blockIdx.y;
    if (c >= conv_dim) return;
    const int dm1 = d_conv - 1, t0 = tile * tt, t1 = min(n, t0 + tt);
    float wc[9], win[8];
    for (int j = 0; j <= dm1; j++) wc[j] = w[(long long)c * d_conv + j];
    for (int j = 0; j < dm1; j++) win[j] = halo[((long long)tile * dm1 + j) * conv_dim + c];
    for (int t = t0; t < t1; t++) {
        const long long at = (long long)t * conv_dim + c;
        const float xn = x[at];
        float acc = xn * wc[dm1];
        for (int j = 0; j < dm1; j++) acc += win[j] * wc[j];
        for (int j = 0; j + 1 < dm1; j++) win[j] = win[j + 1];
        win[dm1 - 1] = xn;
        x[at] = acc / (1.0f + expf(-acc));
    }
    if (t1 == n) {
        // Fewer than d_conv-1 tokens in the whole chunk: the halo already
        // shifted the old state in, so `win` is still the right window.
        for (int j = 0; j < dm1; j++) conv_state[(long long)c * dm1 + j] = win[j];
    }
}

// Multi-sequence decode: one token per column, column `col` of x
// ([n][conv_dim]) convolved against its own sequence's state at
// states[col], rewritten in place with silu(conv(x)). Grid
// (ceil(conv_dim/256), n).
extern "C" __global__ void gdn_conv_silu_multi_f32(
    float* __restrict__ x, const unsigned long long* __restrict__ states,
    const float* __restrict__ w, int conv_dim, int d_conv
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
    if (c >= conv_dim) return;
    const int dm1 = d_conv - 1;
    float* st = (float*)states[col] + (long long)c * dm1;
    const float* wc = w + (long long)c * d_conv;
    float* xr = x + (long long)col * conv_dim;
    const float xn = xr[c];
    float acc = xn * wc[dm1];
    for (int j = 0; j < dm1; j++) acc += st[j] * wc[j];
    for (int j = 0; j + 1 < dm1; j++) st[j] = st[j + 1];
    if (dm1 > 0) st[dm1 - 1] = xn;
    xr[c] = acc / (1.0f + expf(-acc));
}
"#;

/// **Qwen 3.5 Gated DeltaNet single-token step** — the linear-attention
/// "core" that updates the recurrent state and produces the per-head output
/// for one decode token. This is the autoregressive (n_tokens=1) path from
/// `delta-net-base.cpp:289-371` (`build_delta_net_autoregressive`).
///
/// Variant: **GDA (Gated Delta Attention)** — g is per V-head `[H_v]`. Qwen
/// 3.5 / 3.5-MoE / 3-Next use this. Kimi Linear uses KDA (g is per state-dim
/// `[S_v, H_v]`) — that's a separate kernel for a later session.
///
/// Inputs (single-token decode, n_seqs=1):
///   - q, k:    `[S_v, H_k]` post-L2-normed (S_k == S_v in DeltaNet)
///   - v:       `[S_v, H_v]`
///   - g:       `[H_v]` — per-head gate (already includes the softplus·A)
///   - beta:    `[H_v]` — sigmoid(beta_raw)
///   - state:   `[S_v, S_v, H_v]` — recurrent state, modified in place
///   - out:     `[S_v, H_v]` — output, written
///   - scale:   `1/sqrt(S_v)` applied to q inside the kernel
///
/// Grouped K: `H_v % H_k == 0`. Each V head h reads K from head
/// `hk = h * H_k / H_v` (V heads grouped by `H_v/H_k`).
///
/// State layout: `state[s1, s2, h] = state[s1 * S_v * H_v + s2 * H_v + h]`.
/// One thread = one (s2, h) pair. 4096 threads for Qwopus 3.6 (S_v=128, H_v=32).
///
/// Algorithm (5 fused steps per (s2, h)):
///   1. g_exp = exp(g[h])
///   2. for s1: state[s1,s2,h] *= g_exp; sk += state[s1,s2,h] * k[s1,hk]
///   3. d = (v[s2,h] - sk) * beta[h]
///   4. for s1: state[s1,s2,h] += k[s1,hk] * d;  (update state)
///   5. for s1: o += state[s1,s2,h] * (q[s1,hk] * scale);   out[s2,h] = o
///
/// Reference: delta-net-base.cpp:289-371 (build_delta_net_autoregressive).
/// Independent reimplementation — no source copied.
#[cfg(feature = "cuda")]
pub const GDN_STEP_QWEN35_KERNEL: &str = r#"
extern "C" __global__ void gdn_step_gda_qwen35_f32(
    float* __restrict__ state,         // [H_v][S_v*S_v] head-major, modified in place
    float* __restrict__ out,           // [H_v][S_v] head-major  (out[h*S_v + s2])
    const float* __restrict__ q,       // [H_k][S_v] head-major post-L2-norm (q[hk*S_v + s1])
    const float* __restrict__ k,       // [H_k][S_v] head-major post-L2-norm
    const float* __restrict__ v,       // [H_v][S_v] head-major  (v[h*S_v + s2])
    const float* __restrict__ g,       // [H_v] per-head gate (log-decay; kernel exps it)
    const float* __restrict__ beta,    // [H_v] per-head beta
    float scale,                       // 1/sqrt(S_v)
    int S_v, int H_v, int H_k
) {
    // HEAD-MAJOR layout throughout to match the conv output (per-head contiguous),
    // gpu_l2_norm_per_head, and gpu_rms_norm_per_head. One thread = one (h, s2).
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = S_v * H_v;
    if (idx >= total) return;

    const int h  = idx / S_v;              // V-head (slow, head-major)
    const int s2 = idx % S_v;              // value/state column for this head
    // GQA grouping matches llama.cpp's ggml_repeat (block-tiling => modulo).
    // qwen35moe.cpp:466-467 repeats k_conv from H_k to H_v heads, so V-head h
    // reads K/Q head (h % H_k), NOT (h / (H_v/H_k)).
    const int hk = h % H_k;

    const float  g_exp  = __expf(g[h]);
    const float  beta_h = beta[h];
    const float* qh = q + (long)hk * S_v;      // head hk's S_v contiguous q components
    const float* kh = k + (long)hk * S_v;      // head hk's S_v contiguous k components
    float*       sh = state + (long)h * S_v * S_v; // head h's S_v x S_v state matrix

    // ── Pass 1: decay column s2, sk = sum_s1 state[s1,s2]*k[s1]
    float sk = 0.0f;
    for (int s1 = 0; s1 < S_v; s1++) {
        const int sidx = s1 * S_v + s2;
        float sval = sh[sidx] * g_exp;
        sh[sidx] = sval;                       // write decayed state
        sk += sval * kh[s1];
    }

    // ── Residual delta
    const float d = (v[(long)h * S_v + s2] - sk) * beta_h;

    // ── Pass 2: state += k * d  AND  out = sum_s1 (state · (q * scale))
    float o = 0.0f;
    for (int s1 = 0; s1 < S_v; s1++) {
        const int sidx = s1 * S_v + s2;
        const float kv = kh[s1];
        float new_state = sh[sidx] + kv * d;
        sh[sidx] = new_state;
        o += new_state * (qh[s1] * scale);
    }

    out[(long)h * S_v + s2] = o;
}

// v2: same math, state read once and written once, 8x the threads.
//
// Algebra: with S' = g*S + k*d,
//   sk = g * sum_s1 S[s1,s2] k[s1]        sq = sum_s1 S[s1,s2] q[s1]
//   d  = (v - sk) * beta                  o  = scale * (g*sq + d*(k.q))
// so both reductions come from ONE read of the column and the update needs no
// re-read. Grid (H_v, S_v/32), block 256: lane = column within a 32-wide
// tile (coalesced rows), warp = one of 8 row groups of S_v/8 rows, held in
// registers between the reduction and the write-back. v1 ran one serial
// thread per column (S_v*H_v threads, two dependent passes): latency-bound,
// not bandwidth-bound. Requires S_v % 32 == 0 and S_v <= 256.
__device__ __forceinline__ void gdn_v2_body(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    float scale, int S_v, int H_v, int H_k
) {
    __shared__ float ks[256], qs[256];
    __shared__ float red_k[8][32], red_q[8][32], kq_part[8];
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int h = blockIdx.x, s2 = blockIdx.y * 32 + lane;
    const int hk = h % H_k;
    const int rows = S_v / 8, r0 = grp * rows;

    float kq = 0.0f;
    for (int i = tid; i < S_v; i += 256) {
        float kv = k[(long)hk * S_v + i], qv = q[(long)hk * S_v + i];
        ks[i] = kv; qs[i] = qv; kq += kv * qv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) kq += __shfl_xor_sync(0xffffffff, kq, off);
    if (lane == 0) kq_part[grp] = kq;
    __syncthreads();

    float* sh = state + (long)h * S_v * S_v;
    float sreg[32];
    float pk = 0.0f, pq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        if (j < rows) {
            int s1 = r0 + j;
            float sv = sh[(long)s1 * S_v + s2];
            sreg[j] = sv;
            pk += sv * ks[s1];
            pq += sv * qs[s1];
        }
    }
    red_k[grp][lane] = pk;
    red_q[grp][lane] = pq;
    __syncthreads();

    float sk = 0.0f, sq = 0.0f, kqt = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) { sk += red_k[w][lane]; sq += red_q[w][lane]; kqt += kq_part[w]; }
    const float g_exp = __expf(g[h]);
    sk *= g_exp;
    const float d = (v[(long)h * S_v + s2] - sk) * beta[h];

    #pragma unroll
    for (int j = 0; j < 32; j++) {
        if (j < rows) {
            int s1 = r0 + j;
            sh[(long)s1 * S_v + s2] = g_exp * sreg[j] + ks[s1] * d;
        }
    }
    if (grp == 0) out[(long)h * S_v + s2] = scale * (g_exp * sq + d * kqt);
}
extern "C" __global__ void __launch_bounds__(256) gdn_step_gda_qwen35_v2(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    float scale, int S_v, int H_v, int H_k
) {
    gdn_v2_body(state, out, q, k, v, g, beta, scale, S_v, H_v, H_k);
}

// Multi-sequence decode (`--parallel`): one token for each of gridDim.z
// independent sequences. Column c reads q/k/v from row c of xc ([n][conv_dim],
// post conv/L2), its gates from row c of g/beta ([n][H_v]), steps the state
// at states[c] (one per batch slot) and writes row c of out ([n][H_v*S_v]).
extern "C" __global__ void __launch_bounds__(256) gdn_step_multi_qwen35_v2(
    const unsigned long long* __restrict__ states, float* __restrict__ out,
    const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ g, const float* __restrict__ beta,
    float scale, int S_v, int H_v, int H_k
) {
    const int c = blockIdx.z;
    const float* x = xc + (long long)c * conv_dim;
    gdn_v2_body((float*)states[c], out + (long long)c * H_v * S_v, x, x + key_dim, x + 2 * key_dim,
                g + (long long)c * H_v, beta + (long long)c * H_v, scale, S_v, H_v, H_k);
}

// Prefill: the v2 step over every token of a chunk in ONE launch, with this
// thread's slice of the state held in registers from the first token to the
// last — the state is read once and written once per chunk, not per token.
// xc is [n][conv_dim] post-conv/L2 (q at 0, k at key_dim, v at 2*key_dim);
// g/beta are [n][H_v]; out is [n][H_v*S_v].
extern "C" __global__ void __launch_bounds__(256) gdn_scan_qwen35_v2(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ g, const float* __restrict__ beta,
    float scale, int S_v, int H_v, int H_k, int n
) {
    __shared__ float ks[256], qs[256];
    __shared__ float red_k[8][32], red_q[8][32], kq_part[8];
    const int tid = threadIdx.x, lane = tid & 31, grp = tid >> 5;
    const int h = blockIdx.x, s2 = blockIdx.y * 32 + lane;
    const int hk = h % H_k;
    const int rows = S_v / 8, r0 = grp * rows;

    float* sh = state + (long)h * S_v * S_v;
    float sreg[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) if (j < rows) sreg[j] = sh[(long)(r0 + j) * S_v + s2];

    for (int t = 0; t < n; t++) {
        const float* col = xc + (long long)t * conv_dim;
        __syncthreads();                       // previous token's readers of ks/qs/red are done
        float kq = 0.0f;
        for (int i = tid; i < S_v; i += 256) {
            float kv = col[key_dim + (long)hk * S_v + i], qv = col[(long)hk * S_v + i];
            ks[i] = kv; qs[i] = qv; kq += kv * qv;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kq += __shfl_xor_sync(0xffffffff, kq, off);
        if (lane == 0) kq_part[grp] = kq;
        __syncthreads();
        float pk = 0.0f, pq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            if (j < rows) { int s1 = r0 + j; pk += sreg[j] * ks[s1]; pq += sreg[j] * qs[s1]; }
        }
        red_k[grp][lane] = pk; red_q[grp][lane] = pq;
        __syncthreads();
        float sk = 0.0f, sq = 0.0f, kqt = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) { sk += red_k[w][lane]; sq += red_q[w][lane]; kqt += kq_part[w]; }
        const float g_exp = __expf(g[(long long)t * H_v + h]);
        sk *= g_exp;
        const float d = (col[2 * key_dim + (long)h * S_v + s2] - sk) * beta[(long long)t * H_v + h];
        #pragma unroll
        for (int j = 0; j < 32; j++) if (j < rows) sreg[j] = g_exp * sreg[j] + ks[r0 + j] * d;
        if (grp == 0) out[(long long)t * H_v * S_v + (long)h * S_v + s2] = scale * (g_exp * sq + d * kqt);
    }
    #pragma unroll
    for (int j = 0; j < 32; j++) if (j < rows) sh[(long)(r0 + j) * S_v + s2] = sreg[j];
}
"#;

/// **Chunked Gated DeltaNet prefill on tensor cores** (sm_80+, head dim 128).
///
/// `gdn_scan_qwen35_v2` walks the tokens one at a time: three block barriers
/// and a dependent global load per token, so it is latency-bound (17% of an
/// 8k Ornith prefill). This kernel takes 16 tokens per step with the
/// WY/UT form of the delta rule that FLA (vLLM/SGLang) and llama.cpp's
/// `gated-delta-net-mma` use. Algorithm only; the code is written here. With
/// γ the in-chunk prefix sum of the log decay and S0 the state at chunk start:
///
///   A_ij = β_i e^(γ_i-γ_j) k_i·k_j  (j<i)    P_ij = e^(γ_i-γ_j) q_i·k_j  (j<=i)
///   U    = (I+A)^-1 · β⊙(V - e^γ ⊙ K S0)      (the per-token d_i, all at once)
///   O    = scale · (e^γ ⊙ Q S0 + P U)
///   S    = e^γ_C S0 + Kᵀ (e^(γ_C-γ) ⊙ U)
///
/// Every product is an m16n8k8 3xTF32 MMA with f32 accumulation. A block owns
/// one head and a GVS-column slice of the value dim; each warp owns 8 of
/// those columns of the state end to end (KS/QS, U, O and the update touch
/// only its own columns), so the only block barriers per chunk are the shared
/// K/Q/γ/β load and the 16x16 inverse. Same arguments as `gdn_scan_qwen35_v2`
/// minus S_v (fixed 128). Grid (H_v, 128/GVS), block GDN_NW*32.
#[cfg(feature = "cuda")]
pub const GDN_CHUNK_KERNEL: &str = r#"
#define GC 16
#define GD 128
#define GDN_NW 4
#define GVS (GDN_NW * 8)
#define NT (GDN_NW * 32)
#define KLD (GD + 4)
#define SLD (GVS + 8)
#define TLD 20

__device__ __forceinline__ unsigned tf32(float x) {
    unsigned r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x)); return r;
}
__device__ __forceinline__ void mma_raw(float c[4], const unsigned a[4], const unsigned b[2]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// 3xTF32: x = hi + lo with both halves TF32, and a*b ~ hi*hi + hi*lo + lo*hi
// (the lo*lo term is below f32 rounding). A single TF32 product (10-bit
// mantissa) roughly doubled the prefill logit error against the per-token
// reference; this split brings the products back to ~f32 accuracy.
__device__ __forceinline__ void mma_tf32(float c[4], const float a[4], const float b[2]) {
    unsigned ah[4], al[4], bh[2], bl[2];
    #pragma unroll
    for (int i = 0; i < 4; i++) { ah[i] = tf32(a[i]); al[i] = tf32(a[i] - __uint_as_float(ah[i])); }
    #pragma unroll
    for (int i = 0; i < 2; i++) { bh[i] = tf32(b[i]); bl[i] = tf32(b[i] - __uint_as_float(bh[i])); }
    mma_raw(c, al, bh);
    mma_raw(c, ah, bl);
    mma_raw(c, ah, bh);
}
// A fragment of a 16x8 tile whose element (r, k) lives at M[r*rs + k*ks].
__device__ __forceinline__ void frag_a(float a[4], const float* M, int rs, int ks, int gq, int tq) {
    a[0] = M[gq * rs + tq * ks];       a[1] = M[(gq + 8) * rs + tq * ks];
    a[2] = M[gq * rs + (tq + 4) * ks]; a[3] = M[(gq + 8) * rs + (tq + 4) * ks];
}
// B fragment of an 8x8 tile whose element (k, n) lives at M[k*ks + n*ns].
__device__ __forceinline__ void frag_b(float b[2], const float* M, int ks, int ns, int gq, int tq) {
    b[0] = M[tq * ks + gq * ns]; b[1] = M[(tq + 4) * ks + gq * ns];
}

extern "C" __global__ void __launch_bounds__(NT) gdn_chunk_tf32_qwen35(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ g, const float* __restrict__ beta,
    float scale, int H_v, int H_k, int n
) {
    __shared__ __align__(16) float Ks[GC * KLD];
    __shared__ __align__(16) float Qs[GC * KLD];
    __shared__ float Ss[GD * SLD];
    __shared__ float Us[GC * SLD];
    __shared__ float Am[GC * TLD], Pm[GC * TLD], Tm[GC * TLD];
    __shared__ float gam[GC], bet[GC];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, hk = h % H_k;
    const int c0 = blockIdx.y * GVS, nc = warp * 8;
    float* sh = state + (long long)h * GD * GD;

    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        Ss[r * SLD + c] = sh[(long long)r * GD + c0 + c];
    }

    for (int t0 = 0; t0 < n; t0 += GC) {
        const int nt = min(GC, n - t0);
        __syncthreads();
        for (int i = tid; i < GC * (GD / 4); i += NT) {
            const int r = i / (GD / 4), c4 = (i % (GD / 4)) * 4;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv;
            if (r < nt) {
                const float* row = xc + (long long)(t0 + r) * conv_dim + (long long)hk * GD + c4;
                qv = *reinterpret_cast<const float4*>(row);
                kv = *reinterpret_cast<const float4*>(row + key_dim);
            }
            *reinterpret_cast<float4*>(&Ks[r * KLD + c4]) = kv;
            *reinterpret_cast<float4*>(&Qs[r * KLD + c4]) = qv;
        }
        for (int i = tid; i < GC * GVS; i += NT) {
            const int r = i / GVS, c = i % GVS;
            Us[r * SLD + c] = r < nt
                ? xc[(long long)(t0 + r) * conv_dim + 2LL * key_dim + (long long)h * GD + c0 + c] : 0.f;
        }
        if (warp == 0) {
            // Padding rows: k=q=v=0, β=0, log-decay 0 — they leave the state alone.
            float gv = lane < nt ? g[(long long)(t0 + lane) * H_v + h] : 0.f;
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const float y = __shfl_up_sync(0xffffffffu, gv, o);
                if (lane >= o) gv += y;
            }
            if (lane < GC) {
                gam[lane] = gv;
                bet[lane] = lane < nt ? beta[(long long)(t0 + lane) * H_v + h] : 0.f;
            }
        }
        __syncthreads();

        // A = masked β e^Δγ KKᵀ and P = masked e^Δγ QKᵀ, as four 16x8 jobs.
        for (int job = warp; job < 4; job += GDN_NW) {
            const float* L = job < 2 ? Ks : Qs;
            const int n0 = (job & 1) * 8;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll 4
            for (int k0 = 0; k0 < GD; k0 += 8) {
                float a[4], b[2];
                frag_a(a, L + k0, KLD, 1, gq, tq);
                frag_b(b, Ks + n0 * KLD + k0, 1, KLD, gq, tq);
                mma_tf32(c, a, b);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = gq + (e >> 1) * 8, j = n0 + 2 * tq + (e & 1);
                if (job < 2) Am[i * TLD + j] = j < i ? bet[i] * __expf(gam[i] - gam[j]) * c[e] : 0.f;
                else         Pm[i * TLD + j] = j <= i ? __expf(gam[i] - gam[j]) * c[e] : 0.f;
            }
        }

        // K·S0 and Q·S0 on this warp's 8 state columns.
        float ks[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k0 = 0; k0 < GD; k0 += 8) {
            float ak[4], aq[4], b[2];
            frag_a(ak, Ks + k0, KLD, 1, gq, tq);
            frag_a(aq, Qs + k0, KLD, 1, gq, tq);
            frag_b(b, Ss + k0 * SLD + nc, SLD, 1, gq, tq);
            mma_tf32(ks, ak, b);
            mma_tf32(qs, aq, b);
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8, col = nc + 2 * tq + (e & 1);
            const float eg = __expf(gam[i]);
            Us[i * SLD + col] = bet[i] * (Us[i * SLD + col] - eg * ks[e]);
            qs[e] *= eg;
        }
        __syncthreads();

        // T = (I+A)^-1 (unit lower triangular), one column per thread.
        if (tid < GC) {
            const int j = tid;
            float x[GC];
            #pragma unroll
            for (int i = 0; i < GC; i++) {
                float s = i == j ? 1.f : 0.f;
                #pragma unroll
                for (int jj = 0; jj < i; jj++) s -= Am[i * TLD + jj] * x[jj];
                x[i] = i < j ? 0.f : s;
                Tm[i * TLD + j] = x[i];
            }
        }
        __syncthreads();

        // U = T · RHS
        float u[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < GC; k0 += 8) {
            float a[4], b[2];
            frag_a(a, Tm + k0, TLD, 1, gq, tq);
            frag_b(b, Us + k0 * SLD + nc, SLD, 1, gq, tq);
            mma_tf32(u, a, b);
        }
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; e++) Us[(gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)] = u[e];
        __syncwarp();

        // O = e^γ QS + P U
        #pragma unroll
        for (int k0 = 0; k0 < GC; k0 += 8) {
            float a[4], b[2];
            frag_a(a, Pm + k0, TLD, 1, gq, tq);
            frag_b(b, Us + k0 * SLD + nc, SLD, 1, gq, tq);
            mma_tf32(qs, a, b);
        }
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int i = gq + hh * 8;
            if (i < nt) {
                float2 o2 = make_float2(scale * qs[2 * hh], scale * qs[2 * hh + 1]);
                *reinterpret_cast<float2*>(&out[(long long)(t0 + i) * H_v * GD + (long long)h * GD
                                                + c0 + nc + 2 * tq]) = o2;
            }
        }

        // S = e^γ_C S0 + Kᵀ (e^(γ_C-γ) ⊙ U)
        const float gl = gam[GC - 1];
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8;
            Us[i * SLD + nc + 2 * tq + (e & 1)] = u[e] * __expf(gl - gam[i]);
        }
        __syncwarp();
        const float egl = __expf(gl);
        #pragma unroll 2
        for (int m0 = 0; m0 < GD; m0 += 16) {
            float c[4];
            #pragma unroll
            for (int e = 0; e < 4; e++)
                c[e] = egl * Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)];
            #pragma unroll
            for (int k0 = 0; k0 < GC; k0 += 8) {
                float a[4], b[2];
                frag_a(a, Ks + k0 * KLD + m0, 1, KLD, gq, tq);
                frag_b(b, Us + k0 * SLD + nc, SLD, 1, gq, tq);
                mma_tf32(c, a, b);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++)
                Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)] = c[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        sh[(long long)r * GD + c0 + c] = Ss[r * SLD + c];
    }
}

// ── WY split: everything that does not depend on the recurrent state ──
// With T = (I+A)^-1, U = T·β⊙(V - e^γ⊙K S0) = Ũ - W S0 where
//   Ũ = T·(β⊙V)   and   W = T·(βe^γ⊙K).
// `gdn_wy_prep_qwen35` computes Ũ, W, the masked decayed P and γ for every
// chunk and head in parallel (grid (H_v, ceil(n/GC))); the sequential
// `gdn_chunk_wy_qwen35` is then left with W S0, Q S0, P U and the state
// update. Scratch `wy` layout for an n-token call: Ũ [n][H_v][GD], W
// [n][H_v][GD], P [n][H_v][GC] (row i of its chunk), γ [n][H_v].
extern "C" __global__ void __launch_bounds__(NT) gdn_wy_prep_qwen35(
    float* __restrict__ wy, const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ g, const float* __restrict__ beta, int H_v, int H_k, int n
) {
    __shared__ __align__(16) float Ks[GC * KLD];
    __shared__ __align__(16) float Qs[GC * KLD];
    __shared__ __align__(16) float Vs[GC * KLD];
    __shared__ __align__(16) float Bk[GC * KLD];
    __shared__ float Am[GC * TLD], Tm[GC * TLD];
    __shared__ float gam[GC], bet[GC];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, hk = h % H_k, t0 = blockIdx.y * GC;
    const int nt = min(GC, n - t0);
    float* Ug = wy;
    float* Wg = wy + (long long)n * H_v * GD;
    float* Pg = wy + 2LL * n * H_v * GD;
    float* Gg = Pg + (long long)n * H_v * GC;

    for (int i = tid; i < GC * (GD / 4); i += NT) {
        const int r = i / (GD / 4), c4 = (i % (GD / 4)) * 4;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv, vv = kv;
        if (r < nt) {
            const float* row = xc + (long long)(t0 + r) * conv_dim;
            qv = *reinterpret_cast<const float4*>(row + (long long)hk * GD + c4);
            kv = *reinterpret_cast<const float4*>(row + key_dim + (long long)hk * GD + c4);
            vv = *reinterpret_cast<const float4*>(row + 2LL * key_dim + (long long)h * GD + c4);
        }
        *reinterpret_cast<float4*>(&Ks[r * KLD + c4]) = kv;
        *reinterpret_cast<float4*>(&Qs[r * KLD + c4]) = qv;
        *reinterpret_cast<float4*>(&Vs[r * KLD + c4]) = vv;
    }
    if (warp == 0) {
        float gv = lane < nt ? g[(long long)(t0 + lane) * H_v + h] : 0.f;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffffu, gv, o);
            if (lane >= o) gv += y;
        }
        if (lane < GC) {
            gam[lane] = gv;
            bet[lane] = lane < nt ? beta[(long long)(t0 + lane) * H_v + h] : 0.f;
            if (lane < nt) Gg[(long long)(t0 + lane) * H_v + h] = gv;
        }
    }
    __syncthreads();
    for (int i = tid; i < GC * GD; i += NT) {
        const int r = i / GD, c = i % GD;
        Vs[r * KLD + c] *= bet[r];
        Bk[r * KLD + c] = Ks[r * KLD + c] * bet[r] * __expf(gam[r]);
    }

    // A = masked β e^Δγ KKᵀ (to shared) and P = masked e^Δγ QKᵀ (to global).
    for (int job = warp; job < 4; job += GDN_NW) {
        const float* L = job < 2 ? Ks : Qs;
        const int n0 = (job & 1) * 8;
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k0 = 0; k0 < GD; k0 += 8) {
            float a[4], b[2];
            frag_a(a, L + k0, KLD, 1, gq, tq);
            frag_b(b, Ks + n0 * KLD + k0, 1, KLD, gq, tq);
            mma_tf32(c, a, b);
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8, j = n0 + 2 * tq + (e & 1);
            if (job < 2) Am[i * TLD + j] = j < i ? bet[i] * __expf(gam[i] - gam[j]) * c[e] : 0.f;
            else if (i < nt)
                Pg[((long long)(t0 + i) * H_v + h) * GC + j] = j <= i ? __expf(gam[i] - gam[j]) * c[e] : 0.f;
        }
    }
    __syncthreads();
    if (tid < GC) {
        const int j = tid;
        float x[GC];
        #pragma unroll
        for (int i = 0; i < GC; i++) {
            float s = i == j ? 1.f : 0.f;
            #pragma unroll
            for (int jj = 0; jj < i; jj++) s -= Am[i * TLD + jj] * x[jj];
            x[i] = i < j ? 0.f : s;
            Tm[i * TLD + j] = x[i];
        }
    }
    __syncthreads();

    // Ũ = T·(β⊙V), W = T·(βe^γ⊙K): warp w owns columns 32w..32w+31.
    #pragma unroll
    for (int nb = 0; nb < 4; nb++) {
        const int n0 = warp * 32 + nb * 8;
        float u[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < GC; k0 += 8) {
            float a[4], bu[2], bw[2];
            frag_a(a, Tm + k0, TLD, 1, gq, tq);
            frag_b(bu, Vs + k0 * KLD + n0, KLD, 1, gq, tq);
            frag_b(bw, Bk + k0 * KLD + n0, KLD, 1, gq, tq);
            mma_tf32(u, a, bu);
            mma_tf32(w, a, bw);
        }
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int i = gq + hh * 8;
            if (i < nt) {
                const long long o = ((long long)(t0 + i) * H_v + h) * GD + n0 + 2 * tq;
                *reinterpret_cast<float2*>(&Ug[o]) = make_float2(u[2 * hh], u[2 * hh + 1]);
                *reinterpret_cast<float2*>(&Wg[o]) = make_float2(w[2 * hh], w[2 * hh + 1]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(NT) gdn_chunk_wy_qwen35(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ wy, float scale, int H_v, int H_k, int n
) {
    // Q, K and W are read as MMA fragments straight from global (L1-shared
    // by the 4 warps). Staging them in shared memory took the block to ~41
    // KB: two blocks per SM, so H_v x 4 blocks ran in two sequential waves.
    __shared__ float Ss[GD * SLD];
    __shared__ float Us[GC * SLD];
    __shared__ float Pm[GC * TLD];
    __shared__ float gam[GC];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, hk = h % H_k;
    const int c0 = blockIdx.y * GVS, nc = warp * 8;
    float* sh = state + (long long)h * GD * GD;
    const float* Ug = wy;
    const float* Wg = wy + (long long)n * H_v * GD;
    const float* Pg = wy + 2LL * n * H_v * GD;
    const float* Gg = Pg + (long long)n * H_v * GC;

    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        Ss[r * SLD + c] = sh[(long long)r * GD + c0 + c];
    }

    for (int t0 = 0; t0 < n; t0 += GC) {
        const int nt = min(GC, n - t0);
        __syncthreads();
        for (int i = tid; i < GC * GVS; i += NT) {
            const int r = i / GVS, c = i % GVS;
            Us[r * SLD + c] = r < nt ? Ug[((long long)(t0 + r) * H_v + h) * GD + c0 + c] : 0.f;
        }
        for (int i = tid; i < GC * GC; i += NT) {
            const int r = i / GC, c = i % GC;
            Pm[r * TLD + c] = r < nt ? Pg[((long long)(t0 + r) * H_v + h) * GC + c] : 0.f;
        }
        // Padding rows carry the last valid γ (their log-decay is 0).
        if (tid < GC) gam[tid] = Gg[(long long)(t0 + min(tid, nt - 1)) * H_v + h];
        __syncthreads();

        // W·S0 and Q·S0 on this warp's 8 state columns.
        // Rows past the chunk end are clamped: they only feed output rows
        // that are never written.
        const float* q0 = xc + (long long)(t0 + min(gq, nt - 1)) * conv_dim + (long long)hk * GD;
        const float* q1 = xc + (long long)(t0 + min(gq + 8, nt - 1)) * conv_dim + (long long)hk * GD;
        // W rows past the chunk end must be 0 (their U, and so the state
        // update, must vanish): predicate rather than clamp.
        const float w0m = gq < nt ? 1.f : 0.f, w1m = gq + 8 < nt ? 1.f : 0.f;
        const float* w0 = Wg + ((long long)(t0 + min(gq, nt - 1)) * H_v + h) * GD;
        const float* w1 = Wg + ((long long)(t0 + min(gq + 8, nt - 1)) * H_v + h) * GD;
        // Four independent accumulator sets per product: a single chain of
        // 16 k-steps x 3 dependent MMAs left the tensor pipe idle on latency.
        float wsp[4][4], qsp[4][4];
        #pragma unroll
        for (int p = 0; p < 4; p++)
            #pragma unroll
            for (int e = 0; e < 4; e++) { wsp[p][e] = 0.f; qsp[p][e] = 0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < GD; k0 += 32) {
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                const int kk = k0 + 8 * p;
                float aw[4], aq[4], b[2];
                aw[0] = w0m * w0[kk + tq]; aw[1] = w1m * w1[kk + tq];
                aw[2] = w0m * w0[kk + tq + 4]; aw[3] = w1m * w1[kk + tq + 4];
                aq[0] = q0[kk + tq]; aq[1] = q1[kk + tq]; aq[2] = q0[kk + tq + 4]; aq[3] = q1[kk + tq + 4];
                frag_b(b, Ss + kk * SLD + nc, SLD, 1, gq, tq);
                mma_tf32(wsp[p], aw, b);
                mma_tf32(qsp[p], aq, b);
            }
        }
        float ws[4], qs[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            ws[e] = (wsp[0][e] + wsp[1][e]) + (wsp[2][e] + wsp[3][e]);
            qs[e] = (qsp[0][e] + qsp[1][e]) + (qsp[2][e] + qsp[3][e]);
        }
        float u[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8, col = nc + 2 * tq + (e & 1);
            u[e] = Us[i * SLD + col] - ws[e];
            Us[i * SLD + col] = u[e];
            qs[e] *= __expf(gam[i]);
        }
        __syncwarp();

        // O = e^γ QS + P U
        #pragma unroll
        for (int k0 = 0; k0 < GC; k0 += 8) {
            float a[4], b[2];
            frag_a(a, Pm + k0, TLD, 1, gq, tq);
            frag_b(b, Us + k0 * SLD + nc, SLD, 1, gq, tq);
            mma_tf32(qs, a, b);
        }
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int i = gq + hh * 8;
            if (i < nt) {
                float2 o2 = make_float2(scale * qs[2 * hh], scale * qs[2 * hh + 1]);
                *reinterpret_cast<float2*>(&out[(long long)(t0 + i) * H_v * GD + (long long)h * GD
                                                + c0 + nc + 2 * tq]) = o2;
            }
        }

        // S = e^γ_C S0 + Kᵀ (e^(γ_C-γ) ⊙ U)
        const float gl = gam[GC - 1];
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8;
            Us[i * SLD + nc + 2 * tq + (e & 1)] = u[e] * __expf(gl - gam[i]);
        }
        __syncwarp();
        const float egl = __expf(gl);
        // K as the A operand of Kᵀ U: element (m, token) — tokens tq, tq+4
        // (and +8), zero past the chunk end.
        const float* kb = xc + (long long)t0 * conv_dim + key_dim + (long long)hk * GD;
        float kmask[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) kmask[j] = tq + 4 * j < nt ? 1.f : 0.f;
        const float* kr[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) kr[j] = kb + (long long)min(tq + 4 * j, nt - 1) * conv_dim;
        #pragma unroll
        for (int m0 = 0; m0 < GD; m0 += 16) {
            float c[4];
            #pragma unroll
            for (int e = 0; e < 4; e++)
                c[e] = egl * Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)];
            #pragma unroll
            for (int k0 = 0; k0 < GC; k0 += 8) {
                float a[4], b[2];
                const int j0 = k0 / 4;
                a[0] = kmask[j0] * kr[j0][m0 + gq];         a[1] = kmask[j0] * kr[j0][m0 + gq + 8];
                a[2] = kmask[j0 + 1] * kr[j0 + 1][m0 + gq]; a[3] = kmask[j0 + 1] * kr[j0 + 1][m0 + gq + 8];
                frag_b(b, Us + k0 * SLD + nc, SLD, 1, gq, tq);
                mma_tf32(c, a, b);
            }
            #pragma unroll
            for (int e = 0; e < 4; e++)
                Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)] = c[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        sh[(long long)r * GD + c0 + c] = Ss[r * SLD + c];
    }
}

// ── 3xBF16 variant of the WY scan (llama.cpp's GDN MMA scheme) ──
// x = hi + lo with both halves bf16; a*b ~ hi*hi + hi*lo + lo*hi on
// m16n8k16 bf16 MMAs: twice the K per instruction of the TF32 m16n8k8 and
// twice the tensor rate. Fragments are given as value pairs along k:
// A {(g,2t),(g,2t+1)}, {(g+8,..)}, {(g,2t+8),(g,2t+9)}, {(g+8,..)};
// B {(2t,g),(2t+1,g)}, {(2t+8,g),(2t+9,g)}.
__device__ __forceinline__ unsigned bf2(float lo, float hi) {
    unsigned r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void bsplit(float x, float y, unsigned& h, unsigned& l) {
    h = bf2(x, y);
    l = bf2(x - __uint_as_float(h << 16), y - __uint_as_float(h & 0xFFFF0000u));
}
__device__ __forceinline__ void mma_bf_raw(float c[4], const unsigned a[4], const unsigned b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf3(float c[4], const float a[8], const float b[4]) {
    unsigned ah[4], al[4], bh[2], bl[2];
    #pragma unroll
    for (int i = 0; i < 4; i++) bsplit(a[2 * i], a[2 * i + 1], ah[i], al[i]);
    #pragma unroll
    for (int i = 0; i < 2; i++) bsplit(b[2 * i], b[2 * i + 1], bh[i], bl[i]);
    mma_bf_raw(c, al, bh);
    mma_bf_raw(c, ah, bl);
    mma_bf_raw(c, ah, bh);
}

extern "C" __global__ void __launch_bounds__(NT) gdn_chunk_wy_bf_qwen35(
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ wy, float scale, int H_v, int H_k, int n
) {
    // Q, K and W are read as MMA fragments straight from global (L1-shared
    // by the 4 warps). Staging them in shared memory took the block to ~41
    // KB: two blocks per SM, so H_v x 4 blocks ran in two sequential waves.
    __shared__ float Ss[GD * SLD];
    __shared__ float Us[GC * SLD];
    __shared__ float Pm[GC * TLD];
    __shared__ float gam[GC];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, hk = h % H_k;
    const int c0 = blockIdx.y * GVS, nc = warp * 8;
    float* sh = state + (long long)h * GD * GD;
    const float* Ug = wy;
    const float* Wg = wy + (long long)n * H_v * GD;
    const float* Pg = wy + 2LL * n * H_v * GD;
    const float* Gg = Pg + (long long)n * H_v * GC;

    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        Ss[r * SLD + c] = sh[(long long)r * GD + c0 + c];
    }

    for (int t0 = 0; t0 < n; t0 += GC) {
        const int nt = min(GC, n - t0);
        __syncthreads();
        for (int i = tid; i < GC * GVS; i += NT) {
            const int r = i / GVS, c = i % GVS;
            Us[r * SLD + c] = r < nt ? Ug[((long long)(t0 + r) * H_v + h) * GD + c0 + c] : 0.f;
        }
        for (int i = tid; i < GC * GC; i += NT) {
            const int r = i / GC, c = i % GC;
            Pm[r * TLD + c] = r < nt ? Pg[((long long)(t0 + r) * H_v + h) * GC + c] : 0.f;
        }
        // Padding rows carry the last valid γ (their log-decay is 0).
        if (tid < GC) gam[tid] = Gg[(long long)(t0 + min(tid, nt - 1)) * H_v + h];
        __syncthreads();

        // W·S0 and Q·S0 on this warp's 8 state columns.
        // Rows past the chunk end are clamped: they only feed output rows
        // that are never written.
        const float* q0 = xc + (long long)(t0 + min(gq, nt - 1)) * conv_dim + (long long)hk * GD;
        const float* q1 = xc + (long long)(t0 + min(gq + 8, nt - 1)) * conv_dim + (long long)hk * GD;
        // W rows past the chunk end must be 0 (their U, and so the state
        // update, must vanish): predicate rather than clamp.
        const float w0m = gq < nt ? 1.f : 0.f, w1m = gq + 8 < nt ? 1.f : 0.f;
        const float* w0 = Wg + ((long long)(t0 + min(gq, nt - 1)) * H_v + h) * GD;
        const float* w1 = Wg + ((long long)(t0 + min(gq + 8, nt - 1)) * H_v + h) * GD;
        // Four independent accumulator sets per product: a single chain of
        // 16 k-steps x 3 dependent MMAs left the tensor pipe idle on latency.
        float wsp[4][4], qsp[4][4];
        #pragma unroll
        for (int p = 0; p < 4; p++)
            #pragma unroll
            for (int e = 0; e < 4; e++) { wsp[p][e] = 0.f; qsp[p][e] = 0.f; }
        #pragma unroll
        for (int kk = 0; kk < GD; kk += 16) {
            const int p = (kk / 16) & 3;
            const float2 wa = *reinterpret_cast<const float2*>(w0 + kk + 2 * tq);
            const float2 wb = *reinterpret_cast<const float2*>(w1 + kk + 2 * tq);
            const float2 wc = *reinterpret_cast<const float2*>(w0 + kk + 2 * tq + 8);
            const float2 wd = *reinterpret_cast<const float2*>(w1 + kk + 2 * tq + 8);
            const float2 qa = *reinterpret_cast<const float2*>(q0 + kk + 2 * tq);
            const float2 qb = *reinterpret_cast<const float2*>(q1 + kk + 2 * tq);
            const float2 qc = *reinterpret_cast<const float2*>(q0 + kk + 2 * tq + 8);
            const float2 qd = *reinterpret_cast<const float2*>(q1 + kk + 2 * tq + 8);
            const float aw[8] = {w0m * wa.x, w0m * wa.y, w1m * wb.x, w1m * wb.y,
                                 w0m * wc.x, w0m * wc.y, w1m * wd.x, w1m * wd.y};
            const float aq[8] = {qa.x, qa.y, qb.x, qb.y, qc.x, qc.y, qd.x, qd.y};
            const float* sb = Ss + (kk + 2 * tq) * SLD + nc + gq;
            const float b[4] = {sb[0], sb[SLD], sb[8 * SLD], sb[9 * SLD]};
            mma_bf3(wsp[p], aw, b);
            mma_bf3(qsp[p], aq, b);
        }
        float ws[4], qs[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            ws[e] = (wsp[0][e] + wsp[1][e]) + (wsp[2][e] + wsp[3][e]);
            qs[e] = (qsp[0][e] + qsp[1][e]) + (qsp[2][e] + qsp[3][e]);
        }
        float u[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8, col = nc + 2 * tq + (e & 1);
            u[e] = Us[i * SLD + col] - ws[e];
            Us[i * SLD + col] = u[e];
            qs[e] *= __expf(gam[i]);
        }
        __syncwarp();

        // O = e^γ QS + P U
        {
            const float* pa = Pm + gq * TLD + 2 * tq;
            const float a[8] = {pa[0], pa[1], pa[8 * TLD], pa[8 * TLD + 1],
                                pa[8], pa[9], pa[8 * TLD + 8], pa[8 * TLD + 9]};
            const float* ub = Us + 2 * tq * SLD + nc + gq;
            const float b[4] = {ub[0], ub[SLD], ub[8 * SLD], ub[9 * SLD]};
            mma_bf3(qs, a, b);
        }
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int i = gq + hh * 8;
            if (i < nt) {
                float2 o2 = make_float2(scale * qs[2 * hh], scale * qs[2 * hh + 1]);
                *reinterpret_cast<float2*>(&out[(long long)(t0 + i) * H_v * GD + (long long)h * GD
                                                + c0 + nc + 2 * tq]) = o2;
            }
        }

        // S = e^γ_C S0 + Kᵀ (e^(γ_C-γ) ⊙ U)
        const float gl = gam[GC - 1];
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8;
            Us[i * SLD + nc + 2 * tq + (e & 1)] = u[e] * __expf(gl - gam[i]);
        }
        __syncwarp();
        const float egl = __expf(gl);
        // K as the A operand of Kᵀ U: element (m, token), tokens 2tq, 2tq+1,
        // 2tq+8, 2tq+9; zero past the chunk end.
        const float* kb = xc + (long long)t0 * conv_dim + key_dim + (long long)hk * GD;
        float kmask[4];
        const float* kr[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int tk = 2 * tq + (j & 1) + 8 * (j >> 1);
            kmask[j] = tk < nt ? 1.f : 0.f;
            kr[j] = kb + (long long)min(tk, nt - 1) * conv_dim;
        }
        const float* ub = Us + 2 * tq * SLD + nc + gq;
        const float bu[4] = {ub[0], ub[SLD], ub[8 * SLD], ub[9 * SLD]};
        #pragma unroll
        for (int m0 = 0; m0 < GD; m0 += 16) {
            float c[4];
            #pragma unroll
            for (int e = 0; e < 4; e++)
                c[e] = egl * Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)];
            const float a[8] = {kmask[0] * kr[0][m0 + gq],     kmask[1] * kr[1][m0 + gq],
                                kmask[0] * kr[0][m0 + gq + 8], kmask[1] * kr[1][m0 + gq + 8],
                                kmask[2] * kr[2][m0 + gq],     kmask[3] * kr[3][m0 + gq],
                                kmask[2] * kr[2][m0 + gq + 8], kmask[3] * kr[3][m0 + gq + 8]};
            mma_bf3(c, a, bu);
            #pragma unroll
            for (int e = 0; e < 4; e++)
                Ss[(m0 + gq + (e >> 1) * 8) * SLD + nc + 2 * tq + (e & 1)] = c[e];
        }
    }
    __syncthreads();
    for (int i = tid; i < GD * GVS; i += NT) {
        const int r = i / GVS, c = i % GVS;
        sh[(long long)r * GD + c0 + c] = Ss[r * SLD + c];
    }
}

extern "C" __global__ void __launch_bounds__(NT) gdn_wy_prep_bf_qwen35(
    float* __restrict__ wy, const float* __restrict__ xc, int conv_dim, int key_dim,
    const float* __restrict__ g, const float* __restrict__ beta, int H_v, int H_k, int n
) {
    __shared__ __align__(16) float Ks[GC * KLD];
    __shared__ __align__(16) float Qs[GC * KLD];
    __shared__ __align__(16) float Vs[GC * KLD];
    __shared__ __align__(16) float Bk[GC * KLD];
    __shared__ float Am[GC * TLD], Tm[GC * TLD];
    __shared__ float gam[GC], bet[GC];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, hk = h % H_k, t0 = blockIdx.y * GC;
    const int nt = min(GC, n - t0);
    float* Ug = wy;
    float* Wg = wy + (long long)n * H_v * GD;
    float* Pg = wy + 2LL * n * H_v * GD;
    float* Gg = Pg + (long long)n * H_v * GC;

    for (int i = tid; i < GC * (GD / 4); i += NT) {
        const int r = i / (GD / 4), c4 = (i % (GD / 4)) * 4;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = kv, vv = kv;
        if (r < nt) {
            const float* row = xc + (long long)(t0 + r) * conv_dim;
            qv = *reinterpret_cast<const float4*>(row + (long long)hk * GD + c4);
            kv = *reinterpret_cast<const float4*>(row + key_dim + (long long)hk * GD + c4);
            vv = *reinterpret_cast<const float4*>(row + 2LL * key_dim + (long long)h * GD + c4);
        }
        *reinterpret_cast<float4*>(&Ks[r * KLD + c4]) = kv;
        *reinterpret_cast<float4*>(&Qs[r * KLD + c4]) = qv;
        *reinterpret_cast<float4*>(&Vs[r * KLD + c4]) = vv;
    }
    if (warp == 0) {
        float gv = lane < nt ? g[(long long)(t0 + lane) * H_v + h] : 0.f;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffffu, gv, o);
            if (lane >= o) gv += y;
        }
        if (lane < GC) {
            gam[lane] = gv;
            bet[lane] = lane < nt ? beta[(long long)(t0 + lane) * H_v + h] : 0.f;
            if (lane < nt) Gg[(long long)(t0 + lane) * H_v + h] = gv;
        }
    }
    __syncthreads();
    for (int i = tid; i < GC * GD; i += NT) {
        const int r = i / GD, c = i % GD;
        Vs[r * KLD + c] *= bet[r];
        Bk[r * KLD + c] = Ks[r * KLD + c] * bet[r] * __expf(gam[r]);
    }

    // A = masked β e^Δγ KKᵀ (to shared) and P = masked e^Δγ QKᵀ (to global).
    for (int job = warp; job < 4; job += GDN_NW) {
        const float* L = job < 2 ? Ks : Qs;
        const int n0 = (job & 1) * 8;
        float cp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int k0 = 0; k0 < GD; k0 += 16) {
            const float* la = L + gq * KLD + k0 + 2 * tq;
            const float a[8] = {la[0], la[1], la[8 * KLD], la[8 * KLD + 1],
                                la[8], la[9], la[8 * KLD + 8], la[8 * KLD + 9]};
            // B(k, n) = K[n0 + n][k]: pairs along k are contiguous.
            const float* kbp = Ks + (n0 + gq) * KLD + k0 + 2 * tq;
            const float b[4] = {kbp[0], kbp[1], kbp[8], kbp[9]};
            mma_bf3(cp[(k0 / 16) & 1], a, b);
        }
        float c[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) c[e] = cp[0][e] + cp[1][e];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = gq + (e >> 1) * 8, j = n0 + 2 * tq + (e & 1);
            if (job < 2) Am[i * TLD + j] = j < i ? bet[i] * __expf(gam[i] - gam[j]) * c[e] : 0.f;
            else if (i < nt)
                Pg[((long long)(t0 + i) * H_v + h) * GC + j] = j <= i ? __expf(gam[i] - gam[j]) * c[e] : 0.f;
        }
    }
    __syncthreads();
    if (tid < GC) {
        const int j = tid;
        float x[GC];
        #pragma unroll
        for (int i = 0; i < GC; i++) {
            float s = i == j ? 1.f : 0.f;
            #pragma unroll
            for (int jj = 0; jj < i; jj++) s -= Am[i * TLD + jj] * x[jj];
            x[i] = i < j ? 0.f : s;
            Tm[i * TLD + j] = x[i];
        }
    }
    __syncthreads();

    // Ũ = T·(β⊙V), W = T·(βe^γ⊙K): warp w owns columns 32w..32w+31.
    #pragma unroll
    for (int nb = 0; nb < 4; nb++) {
        const int n0 = warp * 32 + nb * 8;
        float u[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
        {
            const float* ta = Tm + gq * TLD + 2 * tq;
            const float a[8] = {ta[0], ta[1], ta[8 * TLD], ta[8 * TLD + 1],
                                ta[8], ta[9], ta[8 * TLD + 8], ta[8 * TLD + 9]};
            const float* vb = Vs + 2 * tq * KLD + n0 + gq;
            const float* kb2 = Bk + 2 * tq * KLD + n0 + gq;
            const float bu[4] = {vb[0], vb[KLD], vb[8 * KLD], vb[9 * KLD]};
            const float bw[4] = {kb2[0], kb2[KLD], kb2[8 * KLD], kb2[9 * KLD]};
            mma_bf3(u, a, bu);
            mma_bf3(w, a, bw);
        }
        #pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int i = gq + hh * 8;
            if (i < nt) {
                const long long o = ((long long)(t0 + i) * H_v + h) * GD + n0 + 2 * tq;
                *reinterpret_cast<float2*>(&Ug[o]) = make_float2(u[2 * hh], u[2 * hh + 1]);
                *reinterpret_cast<float2*>(&Wg[o]) = make_float2(w[2 * hh], w[2 * hh + 1]);
            }
        }
    }
}

"#;

/// **Per-head L2 normalization** — used by Gated DeltaNet to replace softmax.
/// Normalizes each head's vector to unit L2 norm (with epsilon for stability).
/// `delta-net-base.cpp:453-454` calls `ggml_l2_norm` on q and k right before
/// the linear-attention step:
///   ```cpp
///   q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
///   k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);
///   ```
///
/// Layout: `x[head_dim × n_heads]` row-major where `x[h*head_dim + d]` is the
/// d-th component of head h's vector. One block per head; warp-shuffle reduction.
///
/// Algorithm:
///   inv_norm = rsqrt(sum_d(x[h, d]²) + eps)
///   x[h, d] *= inv_norm   for every d
///
/// Independent reimplementation — no source copied.
#[cfg(feature = "cuda")]
pub const L2_NORM_PER_HEAD_KERNEL: &str = r#"
extern "C" __global__ void l2_norm_per_head_f32(
    float* __restrict__ x,
    int head_dim, int n_heads,
    float eps
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;

    const int tid = threadIdx.x;
    float* xh = x + (long long)h * head_dim;

    // Per-thread partial sum of squares.
    float sumsq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const float v = xh[d];
        sumsq += v * v;
    }
    // Intra-warp reduce.
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sumsq += __shfl_xor_sync(0xffffffff, sumsq, o);
    }
    // Cross-warp reduce: warp leaders stage into shared, warp 0 finalizes.
    // Without this the block only sums warp 0's lanes (32 of head_dim elems),
    // silently truncating the L2 norm when blockDim.x > 32 (e.g. head_dim=128).
    __shared__ float s_warp[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = sumsq;
    __syncthreads();

    __shared__ float s_inv_norm;
    if (tid == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_warp[w];
        s_inv_norm = rsqrtf(tot + eps);
    }
    __syncthreads();

    const float inv_norm = s_inv_norm;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        xh[d] *= inv_norm;
    }
}

// Per-head L2 norm of the q and k regions of every column of a [n][conv_dim]
// buffer: q heads at offset 0, k heads at key_dim. Block b handles column
// b / (2*n_heads), region (b / n_heads) % 2, head b % n_heads.
extern "C" __global__ void l2_norm_qk_batch_f32(
    float* __restrict__ x, int conv_dim, int key_dim, int head_dim, int n_heads, float eps
) {
    const int b = blockIdx.x;
    const int t = b / (2 * n_heads), r = (b / n_heads) % 2, h = b % n_heads;
    float* xh = x + (long long)t * conv_dim + (r ? key_dim : 0) + (long long)h * head_dim;
    const int tid = threadIdx.x;
    float sumsq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) { float v = xh[d]; sumsq += v * v; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sumsq += __shfl_xor_sync(0xffffffff, sumsq, o);
    __shared__ float s_warp[32];
    __shared__ float s_inv;
    if ((tid & 31) == 0) s_warp[tid >> 5] = sumsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int)((blockDim.x + 31) >> 5); ++w) tot += s_warp[w];
        s_inv = rsqrtf(tot + eps);
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) xh[d] *= s_inv;
}
"#;


/// Element-wise CUDA kernels.
#[cfg(feature = "cuda")]
pub const ELEMENTWISE_KERNEL: &str = r#"
extern "C" __global__ void add_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] + b[idx];
}

// Store a vector into KV cache at a given offset.
// cache: [max_seq_len * kv_dim], src: [kv_dim], offset = pos * kv_dim, n = kv_dim
extern "C" __global__ void store_to_cache_f32(float* __restrict__ cache, const float* __restrict__ src, int offset, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    cache[offset + idx] = src[idx];
}

// Gemma-family input embedding scale: embed_buf[i] *= scale.
// Gemma2/3 multiply the token embedding by sqrt(n_embd) before the first
// transformer layer (llama.cpp src/models/gemma2.cpp embed_scale).
extern "C" __global__ void scale_inplace_f32(
    float* __restrict__ buf, float scale, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    buf[idx] *= scale;
}

// Logit / attention softcap (Gemma2): out = tanh(x / cap) * cap.
// Bounded gradient version of clipping; preserves order so argmax/top-k are
// equivalent to the unsoftcapped logits, but bounds the dynamic range. We
// apply it to final logits when arch_variant.final_logit_softcap > 0.
extern "C" __global__ void softcap_inplace_f32(
    float* __restrict__ buf, float cap, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    float inv = 1.0f / cap;
    buf[idx] = tanhf(x * inv) * cap;
}

// Batched n=2 residual add for the speculative-decode batched FFN path.
// Adds src[0..n) into a0 and src[n..2n) into a1 in ONE launch, replacing
// two sequential add_f32 calls + their double launch overhead.
//   a0 : [n] f32 — token 0 running hidden state (read+write).
//   a1 : [n] f32 — token 1 running hidden state (read+write).
//   src: [2n] f32 — concatenated FFN-down outputs [t0 | t1].
extern "C" __global__ void add_into_split_f32(
    float* __restrict__ a0,
    float* __restrict__ a1,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a0[idx] += src[idx];
    a1[idx] += src[idx + n];
}
"#;

// ─────────────────────────────────────────────────────────────────────────
// ELEMENTWISE — STANDALONE FALLBACK SHARDS
//
// The ELEMENTWISE_KERNEL string above is the *giant* aggregate: 9 unrelated
// kernels (silu, add, mul, scale, store_to_cache, scaled_add, add_into_split,
// scale_inplace, softcap_inplace) in one NVRTC compilation unit. That's good
// for a single fast load when all 9 are used, but it has two failure modes:
//
//   1. If ANY kernel in the file has a syntax error in some future driver,
//      NONE of the 9 work — single point of failure.
//   2. If a model only uses 1 of the 9, we still NVRTC-compile all 9.
//
// To address both, each of these "STANDALONE" string consts holds the
// single kernel function. Host helpers use `ctx.try_load_kernel(name, &[
//     (small_module, STANDALONE_SHARD),
//     ("elementwise", ELEMENTWISE_KERNEL),  // fallback
// ])` — the small shard wins if it compiles, the giant kicks in if not.
//
// This is the demonstration. Adding the remaining ~60 kernels follows the
// same pattern mechanically. The giant module stays as the fallback so a
// busted shard never kills the model.
// ─────────────────────────────────────────────────────────────────────────

/// Standalone shard for `scale_inplace_f32` (Gemma input embed scale).
#[cfg(feature = "cuda")]
pub const ELEMENTWISE_SCALE_INPLACE_SHARD: &str = r#"
extern "C" __global__ void scale_inplace_f32(
    float* __restrict__ buf, float scale, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    buf[idx] *= scale;
}
"#;

/// Standalone shard for `softcap_inplace_f32` (Gemma2 final logit softcap).
#[cfg(feature = "cuda")]
pub const ELEMENTWISE_SOFTCAP_INPLACE_SHARD: &str = r#"
extern "C" __global__ void softcap_inplace_f32(
    float* __restrict__ buf, float cap, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    float inv = 1.0f / cap;
    buf[idx] = tanhf(x * inv) * cap;
}
"#;

/// Standalone shard for `add_into_split_f32` (n=2 spec-decode batched residual).
#[cfg(feature = "cuda")]
pub const ELEMENTWISE_ADD_INTO_SPLIT_SHARD: &str = r#"
extern "C" __global__ void add_into_split_f32(
    float* __restrict__ a0,
    float* __restrict__ a1,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a0[idx] += src[idx];
    a1[idx] += src[idx + n];
}
"#;

/// FlashAttention-style tiled attention kernel (f32) with online softmax.
/// Avoids O(n^2) attention matrix; supports GQA (num_kv_heads < num_heads).
/// Grid:  (ceil(seq_len / 32), batch * num_heads)
/// Block: (256,)
/// Shared mem: ((2*32 + 32) * head_dim + 32*32 + 2*32) * 4 bytes
///   head_dim=64  => ~28 KB (fits default 48 KB)
///   head_dim=128 => ~52 KB (needs cudaFuncSetAttribute for >48 KB)
#[cfg(feature = "cuda")]
pub const FLASH_ATTN_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

extern "C" __global__ void flash_attn_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int seq_len,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,
    const int BR_,
    const int BC_
) {
    const int BR = BR_;
    const int BC = BC_;
    if (BR <= 0 || BC <= 0) return;
    const int tile_idx  = blockIdx.x;
    const int bh        = blockIdx.y;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int q_start    = tile_idx * BR;
    const int q_end      = min(q_start + BR, seq_len);
    const int num_q_rows = q_end - q_start;
    if (num_q_rows <= 0) return;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem  = smem;
    float* KV_smem = Q_smem + (size_t)BR * head_dim;
    float* P_smem  = KV_smem + (size_t)BC * head_dim;
    float* m_smem  = P_smem + (size_t)BR * BC;
    float* l_smem  = m_smem + BR;
    float* O_smem  = l_smem + BR;

    const int q_seq_stride  = num_heads * head_dim;
    const int kv_seq_stride = num_kv_heads * head_dim;
    const int q_base  = (size_t)batch_idx * seq_len * q_seq_stride
                      + (size_t)q_start * q_seq_stride
                      + (size_t)head_idx * head_dim;
    const int kv_base = (size_t)batch_idx * seq_len * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    // Load Q tile, init O/m/l
    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS) {
        int r = i / head_dim;
        int d = i % head_dim;
        Q_smem[r * head_dim + d] = q[q_base + (size_t)r * q_seq_stride + d];
    }
    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS)
        O_smem[i] = 0.0f;
    for (int i = tid; i < BR; i += NUM_THREADS) {
        m_smem[i] = -1e30f;
        l_smem[i] = 0.0f;
    }
    __syncthreads();

    // Loop over KV tiles
    const int num_kv_tiles = (seq_len + BC - 1) / BC;
    for (int jt = 0; jt < num_kv_tiles; jt++) {
        const int kv_start    = jt * BC;
        const int kv_end      = min(kv_start + BC, seq_len);
        const int num_kv_rows = kv_end - kv_start;

        // Load K
        for (int i = tid; i < num_kv_rows * head_dim; i += NUM_THREADS) {
            int r = i / head_dim;
            int d = i % head_dim;
            KV_smem[r * head_dim + d] = k[kv_base + (size_t)(kv_start + r) * kv_seq_stride + d];
        }
        __syncthreads();

        // Compute S, online softmax, store P, rescale O
        for (int qr_off = 0; qr_off < num_q_rows; qr_off += num_warps) {
            int row = qr_off + warp_id;
            if (row >= num_q_rows) break;

            float s_val = 0.0f;
            if (lane_id < num_kv_rows) {
                const float* qp = Q_smem  + (size_t)row * head_dim;
                const float* kp = KV_smem + (size_t)lane_id * head_dim;
                for (int d = 0; d < head_dim; d++)
                    s_val += qp[d] * kp[d];
                s_val *= scale;
            } else {
                s_val = -1e30f;
            }

            float m_old = m_smem[row];
            float s_max = s_val;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                s_max = fmaxf(s_max, __shfl_down_sync(0xffffffff, s_max, off));
            s_max = __shfl_sync(0xffffffff, s_max, 0);
            float m_new = fmaxf(m_old, s_max);

            float p_val = (lane_id < num_kv_rows) ? expf(s_val - m_new) : 0.0f;
            float p_sum = p_val;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                p_sum += __shfl_down_sync(0xffffffff, p_sum, off);
            p_sum = __shfl_sync(0xffffffff, p_sum, 0);

            float alpha = expf(m_old - m_new);
            l_smem[row] = alpha * l_smem[row] + p_sum;
            m_smem[row] = m_new;

            if (lane_id < num_kv_rows)
                P_smem[(size_t)row * BC + lane_id] = p_val;

            for (int d = lane_id; d < head_dim; d += WARP_SIZE)
                O_smem[(size_t)row * head_dim + d] *= alpha;
        }
        __syncthreads();

        // Load V (overwrites K in KV_smem)
        for (int i = tid; i < num_kv_rows * head_dim; i += NUM_THREADS) {
            int r = i / head_dim;
            int d = i % head_dim;
            KV_smem[r * head_dim + d] = v[kv_base + (size_t)(kv_start + r) * kv_seq_stride + d];
        }
        __syncthreads();

        // O += P @ V
        for (int row = warp_id; row < num_q_rows; row += num_warps) {
            for (int d_base = 0; d_base < head_dim; d_base += WARP_SIZE) {
                int d = d_base + lane_id;
                if (d >= head_dim) continue;
                float acc = 0.0f;
                for (int c = 0; c < num_kv_rows; c++)
                    acc += P_smem[(size_t)row * BC + c] * KV_smem[(size_t)c * head_dim + d];
                O_smem[(size_t)row * head_dim + d] += acc;
            }
        }
        __syncthreads();
    }

    // Final: O /= l, write to global
    const int out_base = (size_t)batch_idx * seq_len * q_seq_stride
                       + (size_t)q_start * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int i = tid; i < num_q_rows * head_dim; i += NUM_THREADS) {
        int r = i / head_dim;
        int d = i % head_dim;
        out[out_base + (size_t)r * q_seq_stride + d] =
            O_smem[(size_t)r * head_dim + d] / l_smem[r];
    }
}

// Decode-optimized attention: Q_len=1, iterate over KV with online softmax.
// Flash-decoding (see GRAPH_ATTN_DECODE_KERNEL): 8 warps each run an independent
// online-softmax over a strided KV subset (no per-position block sync), then one
// cross-warp max-rescale merge. Same math as the serial version, ~8× less serial
// work and 1 sync instead of 2 per KV position.
// Grid:  (batch * num_heads,)
// Block: (256,)
// Shared: (head_dim + 2*num_warps + num_warps*head_dim) floats.
extern "C" __global__ void flash_attn_decode_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int kv_len,      // number of KV rows to attend (window length)
    const int kv_stride,   // rows allocated in the K/V slab (== kv_len for
                           //  full-cache attention; > kv_len when the window
                           //  sits in the tail of a larger cache — SWA)
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale
) {
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;   // 8 (compile-time)

    extern __shared__ float smem[];
    float* Q_smem = smem;                         // [head_dim]
    float* s_m    = Q_smem + head_dim;            // [num_warps]
    float* s_l    = s_m + num_warps;              // [num_warps]
    float* s_O    = s_l + num_warps;              // [num_warps * head_dim]

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_seq_stride = num_kv_heads * head_dim;
    const int kv_base = (size_t)batch_idx * kv_stride * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    float m_w = -1e30f, l_w = 0.0f;
    // o_w holds this warp's running output for its slot-strided dims. head_dim up
    // to 256 -> ceil(256/32)=8 slots. IMPORTANT: initialize with a *runtime*-bounded
    // loop (not #pragma unroll). Unrolled constant-index init keeps o_w in registers,
    // but the variable-`slot`-indexed accumulation/write-back below forces o_w into
    // local memory -> the two storages alias differently and idle warps (kv_len <
    // num_warps) write uninitialized local memory into s_O, corrupting the combine.
    float o_w[8];
    const int n_slots = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    for (int s = 0; s < n_slots; s++) o_w[s] = 0.0f;

    for (int j = warp_id; j < kv_len; j += num_warps) {
        const float* k_j = k + kv_base + (size_t)j * kv_seq_stride;
        float partial = 0.0f;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE)
            partial += Q_smem[d] * __ldg(&k_j[d]);
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);
        float s_j = __shfl_sync(0xffffffff, partial, 0) * scale;

        float m_new = fmaxf(m_w, s_j);
        float alpha = expf(m_w - m_new);
        float p_j   = expf(s_j - m_new);
        l_w = alpha * l_w + p_j;

        const float* v_j = v + kv_base + (size_t)j * kv_seq_stride;
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            o_w[slot] = alpha * o_w[slot] + p_j * __ldg(&v_j[d]);
            slot++;
        }
        m_w = m_new;
    }

    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    {
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            s_O[warp_id * head_dim + d] = o_w[slot];
            slot++;
        }
    }
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++)
            num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
}
"#;

/// Sorted `entry(param_count)` fingerprint of a CUDA-C or PTX translation unit.
///
/// This is the cheap staleness test behind [`CudaContextWrapper::load_ptx_file_checked`]:
/// both a checked-in `.ptx` and the inline NVRTC source it was compiled from
/// yield the same list, so a checked-in artifact that has drifted from the
/// source the launch sites were written against is rejected instead of silently
/// shadowing it. Comments are stripped first — CUDA-C parameter lists and PTX
/// both carry `//` comments whose brackets contain commas.
///
/// Accepts either dialect (they are told apart by `__global__`), so one call
/// fingerprints both sides of the comparison.
pub fn kernel_manifest(src: &str) -> String {
    let stripped = strip_cuda_comments(src);
    let mut entries: Vec<(String, usize)> = if stripped.contains("__global__") {
        parse_cuda_entries(&stripped)
    } else {
        parse_ptx_entries(&stripped)
    };
    entries.sort();
    entries.into_iter()
        .map(|(name, argc)| format!("{name}:{argc}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Blank out `//`-to-EOL and `/* ... */` comments, preserving byte offsets of
/// everything else (newlines are kept so line-based PTX parsing still works).
fn strip_cuda_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0usize;
    let mut in_line = false;
    let mut in_block = false;
    while i < b.len() {
        if in_line {
            if b[i] == b'\n' {
                in_line = false;
                out.push(b'\n');
            }
            i += 1;
            continue;
        }
        if in_block {
            if b[i] == b'*' && i + 1 < b.len() && b[i + 1] == b'/' {
                in_block = false;
                i += 2;
                continue;
            }
            if b[i] == b'\n' {
                out.push(b'\n');
            }
            i += 1;
            continue;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            in_line = true;
            i += 2;
            continue;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            in_block = true;
            i += 2;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `extern "C" __global__ void name(params)` → `(name, param_count)`.
fn parse_cuda_entries(src: &str) -> Vec<(String, usize)> {
    let mut entries = Vec::new();
    let mut rest = src;
    while let Some(p) = rest.find("__global__") {
        let after = &rest[p + "__global__".len()..];
        let sig = after.trim_start();
        let sig = sig.strip_prefix("void").map(str::trim_start).unwrap_or(sig);
        let name: String = sig.chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        // Offset of `sig` inside `rest`, so the scan can resume after the ')'.
        let base = p + "__global__".len() + (after.len() - sig.len());
        let mut resume = None;
        if !name.is_empty() {
            if let Some(op) = sig[name.len()..].find('(') {
                let start = name.len() + op + 1;
                let b = sig.as_bytes();
                let mut depth = 1usize;
                let mut commas = 0usize;
                let mut j = start;
                while j < b.len() {
                    match b[j] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        b',' if depth == 1 => commas += 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                    j += 1;
                }
                if depth == 0 {
                    let inner = sig[start..j].trim();
                    let argc = if inner.is_empty() { 0 } else { commas + 1 };
                    entries.push((name, argc));
                    resume = Some(base + j + 1);
                }
            }
        }
        match resume {
            Some(n) => rest = &rest[n..],
            None => rest = &rest[base..],
        }
    }
    entries
}

/// `.visible .entry name(` + one `.param` line per argument → `(name, argc)`.
fn parse_ptx_entries(src: &str) -> Vec<(String, usize)> {
    let mut entries = Vec::new();
    let mut cur: Option<(String, usize)> = None;
    for line in src.lines() {
        let t = line.trim();
        if let Some(idx) = t.find(".entry ") {
            let after = &t[idx + ".entry ".len()..];
            let name: String = after.chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                cur = Some((name, 0));
            }
        }
        if t.starts_with(".param") {
            if let Some(c) = cur.as_mut() {
                c.1 += 1;
            }
        }
        // Multi-line signature closes with a bare `)`; a single-line one has
        // both delimiters on the `.entry` line and is handled here too.
        if t == ")" || (t.ends_with(')') && t.starts_with(".entry")) {
            if let Some(c) = cur.take() {
                entries.push(c);
            }
        }
    }
    entries
}

/// Compute shared memory bytes for flash_attn_f32 kernel launch.
/// Layout: Q[BR*D] + KV[BC*D] (reused for K then V) + P[BR*BC] + m[BR] + l[BR] + O[BR*D]
#[cfg(feature = "cuda")]
pub fn flash_attn_smem_bytes(head_dim: usize) -> usize {
    let br = 32usize;
    let bc = 32usize;
    ((2 * br + bc) * head_dim + br * bc + 2 * br) * std::mem::size_of::<f32>()
}

/// PagedAttention decode kernel — same as flash_attn_decode_f32 but with block table indirection.
/// KV cache layout: [num_blocks, block_size, num_kv_heads, head_dim]
/// Block table: [batch, max_blocks_per_seq] -> physical block IDs
#[cfg(feature = "cuda")]
pub const FLASH_ATTN_PAGED_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

extern "C" __global__ void flash_attn_decode_paged_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k_pool,
    const float* __restrict__ v_pool,
    const int* __restrict__ block_table,
    const int kv_len,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,
    const int block_size,
    const int max_blocks_per_seq
) {
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    float m_running = -1e30f;
    float l_running = 0.0f;

    int dims_per_warp = (head_dim + num_warps - 1) / num_warps;
    int d_start = warp_id * dims_per_warp;
    int d_end   = min(d_start + dims_per_warp, head_dim);

    float O_reg[64];
    for (int i = 0; i < 64; i++) O_reg[i] = 0.0f;

    const int kv_dim = num_kv_heads * head_dim;
    const int block_stride = block_size * kv_dim;
    const int* my_block_table = block_table + batch_idx * max_blocks_per_seq;

    float* warp_smem = Q_smem + head_dim;

    for (int j = 0; j < kv_len; j++) {
        int logical_block = j / block_size;
        int slot = j - logical_block * block_size;
        int physical_block = my_block_table[logical_block];
        if (physical_block < 0) continue;   // evicted (block-uniform: no barrier skew)

        int block_offset = physical_block * block_stride + slot * kv_dim + kv_head_idx * head_dim;
        const float* k_j = k_pool + block_offset;

        float partial = 0.0f;
        for (int d = tid; d < head_dim; d += NUM_THREADS)
            partial += Q_smem[d] * __ldg(&k_j[d]);

        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);

        if (lane_id == 0) warp_smem[warp_id] = partial;
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane_id < num_warps) ? warp_smem[lane_id] : 0.0f;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                val += __shfl_down_sync(0xffffffff, val, off);
            if (lane_id == 0) warp_smem[0] = val;
        }
        __syncthreads();
        float s_j = warp_smem[0] * scale;

        float m_new = fmaxf(m_running, s_j);
        float alpha = expf(m_running - m_new);
        float p_j   = expf(s_j - m_new);

        l_running = alpha * l_running + p_j;
        for (int i = 0; i < (d_end - d_start); i++) O_reg[i] *= alpha;
        m_running = m_new;

        const float* v_j = v_pool + block_offset;
        for (int i = 0; i < (d_end - d_start); i++)
            O_reg[i] += p_j * __ldg(&v_j[d_start + i]);
    }

    float inv_l = 1.0f / l_running;
    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int i = 0; i < (d_end - d_start); i++)
        out[out_base + d_start + i] = O_reg[i] * inv_l;
}
"#;



/// Q4_K quantized GEMV kernel — optimized with multi-row processing and shared Q8.
///
/// Key optimizations (llama.cpp-inspired):
/// 1. Multi-row processing (4 rows per block) — amortizes input Q8 quantization across rows
/// 2. Pre-quantized input in shared memory — quantize once, reuse for all 4 rows
/// 3. Vectorized Q8 reads from shared memory — 2x int32 loads instead of 8x byte loads
/// 4. dp4a for both dot product AND q8_sum — 2 dp4a per term, no scalar add chain
/// 5. Per-row weight offset: data[row * num_blocks * 144 + b * 144]
/// 6. Input register caching — avoids double global memory reads in Phase 1
/// 7. __ldg() texture-cache loads for read-only weight data in Phase 2
/// 8. Software prefetch of next block's (d, dmin, scales) to overlap compute + memory
/// 9. Eliminated unused group_sums — saves num_blocks*32 bytes shared memory
///
/// Grid:  (ceil(rows / 4), 1, 1)
/// Block: (256, 1, 1) = 8 warps, 2 warps per row
/// Shared memory: cols + num_blocks*4 + 128 bytes  (Q8 + block_din + warp_sums)
///
/// Q4_K block layout (144 bytes per 256 weights):
///   [0-1]   d    (f16) — global scale
///   [2-3]   dmin (f16) — global min scale
///   [4-15]  scales[12] — 8 scales + 8 mins, 6-bit packed
///   [16-143] qs[128]   — 256 x 4-bit weights, packed 2 per byte
#[cfg(feature = "cuda")]
pub const GEMV_Q4K_KERNEL: &str = r#"
typedef signed char int8_t;
typedef unsigned char uint8_t;

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char *q,
                                                  unsigned char &sc, unsigned char &m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const signed char * a8 = (const signed char *) &a;
    const signed char * b8 = (const signed char *) &b;
    c += a8[0] * b8[0];
    c += a8[1] * b8[1];
    c += a8[2] * b8[2];
    c += a8[3] * b8[3];
    return c;
#endif
}

__device__ __forceinline__ float f16_to_f32_dev(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    unsigned int f32_bits;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32_bits = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __int_as_float(f32_bits);
}

extern "C" __global__ void gemv_q4k_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    const unsigned char* __restrict__ data,
    int rows, int cols, int num_blocks
) {
    // Block handles rows [row_start, row_start + 4)
    const int row_start = blockIdx.x * 4;
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int num_warps = blockDim.x / 32;  // 8

    // ── Shared memory layout ──
    // NOTE: group_sums removed — was computed but never read in Phase 2.
    // Saves num_blocks * 32 bytes vs previous version.
    extern __shared__ char smem[];
    int8_t* q8 = (int8_t*)smem;                              // cols bytes
    int smem_off = (cols + 3) & ~3;                           // align to 4 bytes
    float* block_din = (float*)(smem + smem_off);             // num_blocks floats
    smem_off += num_blocks * 4;
    float* warp_sums = (float*)(smem + smem_off);             // 32 floats (4 rows * 8 warps)

    // ================================================================
    // Phase 1: Pre-quantize input to Q8 in shared memory
    // All warps cooperatively process all num_blocks Q4_K blocks.
    // Each warp handles blocks: warp_id, warp_id+8, warp_id+16, ...
    // This phase is done ONCE and shared across all 4 output rows.
    // ================================================================
    for (int b = warp_id; b < num_blocks; b += num_warps) {
        const int base = b * 256;

        // Cache 8 input values in registers to avoid double global reads
        float vals[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int idx = base + lane_id * 8 + i;
            vals[i] = (idx < cols) ? input[idx] : 0.0f;
        }

        // Find amax over 256 elements (each thread handles 8)
        float famax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float av = fabsf(vals[i]);
            if (av > famax) famax = av;
        }
        // Warp-level max reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffff, famax, offset);
            if (other > famax) famax = other;
        }
        float amax = __shfl_sync(0xffffffff, famax, 0);

        float d_in = amax / 127.0f;
        float id = (d_in != 0.0f) ? 1.0f / d_in : 0.0f;
        if (lane_id == 0) block_din[b] = d_in;

        // Quantize 8 cached values to Q8 and store to shared memory
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float v = vals[i] * id;
            int q = __float2int_rn(v);
            q = max(-127, min(127, q));
            q8[base + lane_id * 8 + i] = (int8_t)q;
        }
    }
    __syncthreads();

    // ================================================================
    // Phase 2: Compute dot products for 4 rows using pre-quantized Q8
    // Assign 2 warps per row (8 warps / 4 rows = 2 warps/row).
    //
    // Each warp iterates over its assigned Q4_K blocks (stride by 2).
    // Uses __ldg() for texture-cache reads of weight data + prefetch.
    // ================================================================
    const int warps_per_row = num_warps / 4;           // 2
    const int my_row_offset = warp_id / warps_per_row; // 0..3
    const int my_warp_in_row = warp_id % warps_per_row;// 0 or 1
    const int my_row = row_start + my_row_offset;

    float sum = 0.0f;

    if (my_row < rows) {
        // Correct per-row weight offset: row r's data at data[r * num_blocks * 144]
        const int row_data_base = my_row * num_blocks * 144;

        // Prefetch: load first block's metadata into registers before the loop
        int first_b = my_warp_in_row;
        float pf_d_w = 0.0f, pf_dmin_w = 0.0f;
        const unsigned char* pf_scales = nullptr;
        const unsigned char* pf_qs = nullptr;
        float pf_d_in = 0.0f;
        if (first_b < num_blocks) {
            int pf_off = row_data_base + first_b * 144;
            pf_d_w = f16_to_f32_dev(__ldg((const unsigned short*)(data + pf_off)));
            pf_dmin_w = f16_to_f32_dev(__ldg((const unsigned short*)(data + pf_off + 2)));
            pf_scales = data + pf_off + 4;
            pf_qs = data + pf_off + 16;
            pf_d_in = block_din[first_b];
        }

        for (int b = my_warp_in_row; b < num_blocks; b += warps_per_row) {
            const int off = row_data_base + b * 144;
            const int base = b * 256;

            // Use prefetched metadata
            float d_w = pf_d_w;
            float dmin_w = pf_dmin_w;
            const unsigned char* scales = pf_scales;
            const unsigned char* qs = pf_qs;
            float d_in = pf_d_in;

            // Prefetch NEXT block's metadata into registers (overlaps dp4a below)
            int next_b = b + warps_per_row;
            if (next_b < num_blocks) {
                int next_off = row_data_base + next_b * 144;
                pf_d_w = f16_to_f32_dev(__ldg((const unsigned short*)(data + next_off)));
                pf_dmin_w = f16_to_f32_dev(__ldg((const unsigned short*)(data + next_off + 2)));
                pf_scales = data + next_off + 4;
                pf_qs = data + next_off + 16;
                pf_d_in = block_din[next_b];
            }

            // Get scale/min for this thread's group (8 groups of 4 threads)
            int group = lane_id >> 2;
            unsigned char sc_val, m_val;
            get_scale_min_k4(group, scales, sc_val, m_val);

            // Load 4 weight bytes via __ldg (texture cache, read-only)
            int packed = __ldg((const int*)(qs + lane_id * 4));
            int lo = packed & 0x0F0F0F0F;
            int hi = (packed >> 4) & 0x0F0F0F0F;

            // Read pre-quantized Q8 from shared memory (vectorized: 2 loads vs 8)
            int base_q8 = base + lane_id * 8;
            int w0 = *(int*)&q8[base_q8];
            int w1 = *(int*)&q8[base_q8 + 4];

            // Pack even-position Q8 values (bytes 0,2,4,6) for dp4a with lo nibbles
            int q8_lo = (w0 & 0x000000FF)
                      | ((w0 & 0x00FF0000) >> 8)
                      | ((w1 & 0x000000FF) << 16)
                      | ((w1 & 0x00FF0000) << 8);

            // Pack odd-position Q8 values (bytes 1,3,5,7) for dp4a with hi nibbles
            int q8_hi = ((w0 & 0x0000FF00) >> 8)
                      | ((w0 & 0xFF000000) >> 16)
                      | ((w1 & 0x0000FF00) << 8)
                      | ((w1 & 0xFF000000));

            // dp4a: 4-way int8 dot product (uses __dp4a on sm_61+)
            int dot_lo = ggml_cuda_dp4a(lo, q8_lo, 0);
            int dot_hi = ggml_cuda_dp4a(hi, q8_hi, 0);

            // q8_sum for this thread's 8 values using dp4a trick
            int ones = 0x01010101;
            int q8_sum = ggml_cuda_dp4a(w0, ones, 0) + ggml_cuda_dp4a(w1, ones, 0);

            // Accumulate: weight = d_w * sc * q4 - dmin_w * m
            sum += d_in * (d_w * (float)sc_val * (float)(dot_lo + dot_hi)
                         - dmin_w * (float)m_val * (float)q8_sum);
        }
    }

    // ================================================================
    // Phase 3: Warp + row reduction
    // ================================================================
    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane_id == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    // Final reduction per row (sum the 2 warps assigned to each row)
    if (lane_id == 0) {
        float row_sum = 0.0f;
        int warp_start = my_row_offset * warps_per_row;
        #pragma unroll
        for (int w = 0; w < warps_per_row; w++) {
            row_sum += warp_sums[warp_start + w];
        }
        if (my_row < rows) {
            output[my_row] = row_sum;
        }
    }
}
"#;

/// Simple f32 GEMV kernel — for small projection matrices (Q/K/V/O).
/// Uses float4 vectorized loads to reduce instruction count 4x.
/// output[rows] = input[cols] * weight[rows, cols]
#[cfg(feature = "cuda")]
pub const GEMV_F32_KERNEL: &str = r#"
extern "C" __global__ void gemv_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int rows,
    int cols
) {
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int num_warps = blockDim.x / 32;
    int rows_per_block = 4;
    int row_start = blockIdx.x * rows_per_block;

    // Number of float4 elements for vectorized loads
    int cols4 = cols / 4;
    int remainder = cols - cols4 * 4;

    for (int r = 0; r < rows_per_block; r++) {
        int row = row_start + r;
        if (row >= rows) return;
        float sum = 0.0f;
        const float* w = weight + row * cols;

        // Vectorized float4 loads — 4 elements per load
        const float4* input4 = reinterpret_cast<const float4*>(input);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int j = tid; j < cols4; j += blockDim.x) {
            float4 in_val = input4[j];
            float4 w_val = w4[j];
            sum += in_val.x * w_val.x + in_val.y * w_val.y
                 + in_val.z * w_val.z + in_val.w * w_val.w;
        }

        // Handle remaining elements
        int base = cols4 * 4;
        for (int j = tid; j < remainder; j += blockDim.x)
            sum += input[base + j] * w[base + j];

        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        __shared__ float shared[32];
        if (lane_id == 0) shared[warp_id] = sum;
        __syncthreads();
        if (warp_id == 0) {
            sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (lane_id == 0) output[row] = sum;
        }
        __syncthreads();
    }
}
"#;

/// KV cache store kernel — copies K/V vectors into cache at a given position offset.
/// Loaded as a separate NVRTC module so it's always available even when elementwise.ptx is stale.
#[cfg(feature = "cuda")]
pub const KV_CACHE_KERNEL: &str = r#"
extern "C" __global__ void store_to_cache_f32(float* __restrict__ cache, const float* __restrict__ src, int offset, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    cache[offset + idx] = src[idx];
}
"#;

/// Three in-place bias adds in ONE launch: q += bq, k += bk, v += bv.
///
/// Q/K/V bias vectors are tiny — 896/128/128 floats on Qwen2.5-0.5B, so 1152
/// elements total, well under a single wave. Three separate `add_f32` launches
/// therefore cost far more in launch overhead (~1 us each) than in memory
/// traffic (~4.6 KB total). Flattening them into one grid retires all three
/// for the price of one launch.
///
/// The per-element arithmetic is unchanged, so output is bit-identical.
/// Separate module so it's always available even when elementwise.ptx is stale.
#[cfg(feature = "cuda")]
pub const ADD_BIAS3_KERNEL: &str = r#"
extern "C" __global__ void add_bias3_f32(
    float* __restrict__ q, const float* __restrict__ bq, int nq,
    float* __restrict__ k, const float* __restrict__ bk, int nk,
    float* __restrict__ v, const float* __restrict__ bv, int nv
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nq) { q[idx] += bq[idx]; return; }
    idx -= nq;
    if (idx < nk) { k[idx] += bk[idx]; return; }
    idx -= nk;
    if (idx < nv) { v[idx] += bv[idx]; }
}
"#;

/// F16 embedding lookup kernel — reads f16 embedding table, outputs f32.
/// Separate module so it's always available even when elementwise.ptx is stale.
/// Uses manual f16→f32 conversion (no cuda_fp16.h needed for NVRTC).
#[cfg(feature = "cuda")]
pub const COPY_EMBEDDING_F16_KERNEL: &str = r#"
typedef unsigned short ushort;

__device__ __forceinline__ float f16_to_f32_emb(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1F;
    unsigned int mant = h & 0x3FF;
    unsigned int f32_bits;
    if (exp == 0) {
        if (mant == 0) {
            f32_bits = sign << 31;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32_bits = (sign << 31) | 0x7F800000 | (mant << 13);
    } else {
        f32_bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __int_as_float(f32_bits);
}

extern "C" __global__ void
copy_embedding_f16(
    float* __restrict__ output,
    const ushort* __restrict__ embed_table,
    int token_id, int hidden_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_size) return;
    output[idx] = f16_to_f32_emb(embed_table[token_id * hidden_size + idx]);
}
"#;

/// Graph-compatible KV cache store — reads pos from GPU-side pos_buf.
/// Eliminates the need to pass offset as a kernel argument (required for CUDA graph replay).
#[cfg(feature = "cuda")]
pub const GRAPH_STORE_CACHE_KERNEL: &str = r#"
extern "C" __global__ void store_to_cache_pos_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    const int* __restrict__ pos_buf,
    int kv_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kv_dim) return;
    int offset = pos_buf[0] * kv_dim;
    cache[offset + idx] = src[idx];
}
"#;

// ═══════════════════════════════════════════════════════════════════════════
// F16 KV CACHE — store/rope-store/flash-attn-decode that reads/writes f16.
//
// Why: OLMoE bench reports 91% of DRAM ceiling with f32 KV. Going past the
// wall requires shrinking per-token DRAM. KV is 50% of decode DRAM on dense
// models with full KV; the KV BW is what dominates as kv_len grows. f16 KV
// halves K and V traffic in the attention kernel → directly raises the
// memory-bound tok/s ceiling reported by the bench.
//
// Layout: cache is `[max_seq_len × kv_dim]` shorts, with the K/V f16 stored
// AS unsigned short. We use inline PTX cvt.rn.f16.f32 / cvt.f32.f16 for the
// conversions so we don't need cuda_fp16.h at NVRTC time. Matches the f16
// embedding kernel pattern already in this file.
// ═══════════════════════════════════════════════════════════════════════════

/// V cache store (f32 src → f16 cache at pos). Companion to
/// `store_to_cache_pos_f32`. Graph-compatible: pos read from pos_buf.
#[cfg(feature = "cuda")]
pub const GRAPH_STORE_CACHE_F16_KERNEL: &str = r#"
__device__ __forceinline__ unsigned short f32_to_f16_kv(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

extern "C" __global__ void store_to_cache_pos_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    int kv_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kv_dim) return;
    int offset = pos_buf[0] * kv_dim;
    cache[offset + idx] = f32_to_f16_kv(src[idx]);
}

// PagedAttention store (vLLM). The cache becomes a pool of fixed-size blocks
// and each sequence holds a BLOCK TABLE mapping its logical block index to a
// physical block id, so logical position j lands at
//
//     slot(j) = block_table[j / block_size] * block_size + (j % block_size)
//
// Contiguous per-sequence KV reserves max_seq_len slots whether or not the
// sequence uses them, which is precisely what limits this engine to one
// sequence at a time. Paged wastes at most block_size-1 slots per sequence, so
// many sequences share one pool. The attention arithmetic is unchanged — only
// the address map differs.
extern "C" __global__ void store_to_cache_paged_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int kv_dim,
    int block_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kv_dim) return;
    const int pos  = pos_buf[0];
    const int slot = block_table[pos / block_size] * block_size + (pos % block_size);
    cache[(size_t)slot * (size_t)kv_dim + idx] = f32_to_f16_kv(src[idx]);
}

// Batched paged store: S sequences, one new position each, in one launch.
//
// grid.y is the sequence. Each sequence carries its own position (pos_buf[s])
// and its own row of the block table, which is what lets sequences of DIFFERENT
// lengths share one pool — the property continuous batching needs and that a
// single contiguous cache cannot express. `src` is the packed activation,
// column-major by sequence.
extern "C" __global__ void store_to_cache_paged_batch_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int kv_dim,
    int block_size,
    int max_blocks_per_seq
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kv_dim) return;
    const int s    = blockIdx.y;
    const int pos  = pos_buf[s];
    const int* bt  = block_table + (size_t)s * max_blocks_per_seq;
    const int slot = bt[pos / block_size] * block_size + (pos % block_size);
    cache[(size_t)slot * (size_t)kv_dim + idx] =
        f32_to_f16_kv(src[(size_t)s * (size_t)kv_dim + idx]);
}
"#;

/// Fused RoPE + f16 K cache store. Same math as `rope_and_store_cache_f32`
/// but the destination cache is `unsigned short` (f16 bits).
#[cfg(feature = "cuda")]
pub const FUSED_ROPE_STORE_F16_KERNEL: &str = r#"
__device__ __forceinline__ unsigned short f32_to_f16_kr(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

// `block_table == nullptr` keeps the contiguous address map, so the existing
// entry point is unchanged; non-null resolves the destination through the
// PagedAttention map. Only the final store address differs — the RoPE
// arithmetic is untouched.
__device__ __forceinline__ size_t kv_store_base_f16(
    const int* block_table, int block_size, int pos, int kv_dim
) {
    if (block_table == nullptr) return (size_t)pos * (size_t)kv_dim;
    const int slot = block_table[pos / block_size] * block_size + (pos % block_size);
    return (size_t)slot * (size_t)kv_dim;
}

__device__ __forceinline__ void rope_and_store_f16_body(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int block_size,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = src[base];
    float x1 = src[base + half_dim];
    float r0 = x0 * cos_val - x1 * sin_val;
    float r1 = x0 * sin_val + x1 * cos_val;

    size_t offset = kv_store_base_f16(block_table, block_size, pos, kv_dim);
    cache[offset + base]            = f32_to_f16_kr(r0);
    cache[offset + base + half_dim] = f32_to_f16_kr(r1);
}

extern "C" __global__ void rope_and_store_cache_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    rope_and_store_f16_body(cache, src, pos_buf, nullptr, 0,
                            num_heads, head_dim, kv_dim, freq_base);
}

extern "C" __global__ void rope_and_store_cache_paged_f16(
    unsigned short* __restrict__ cache,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int block_size,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    rope_and_store_f16_body(cache, src, pos_buf, block_table, block_size,
                            num_heads, head_dim, kv_dim, freq_base);
}
"#;

/// INT8 KV cache — store + flash-decode.
///
/// Halves KV memory against f16, which on a hybrid model whose context cost is
/// dominated by a handful of attention layers is the difference between a
/// context that fits and one that does not. Measured on Ornith-1.0-9B (8 of 32
/// layers carry KV): f16 costs 34,360 bytes/token and fits ~72k tokens in the
/// 2.48 GB left after weights; int8 costs ~17,400 and fits ~136k.
///
/// The alternative — offloading layers to host RAM — was measured against the
/// same target and rejected: reaching 200k context that way requires moving
/// 4.39 GB of 5.70 GB (77% of layers) to the CPU, i.e. ~25 of 32 layers on
/// host per token. That fits, and is unusably slow.
///
/// Scale granularity is per (slot, kv_head): one f16 for each head's
/// `head_dim` values. Coarser than llama.cpp's q8_0 (one scale per 32), and
/// deliberately so — a KV head's values share a magnitude scale, the attention
/// kernel already iterates one kv_head per block so the scale is a single
/// broadcast load rather than one per 32 elements, and it keeps the row
/// contiguous so the existing uint-wide load pattern survives.
///
/// Layout per layer:
///   quant  [num_slots * kv_dim]        i8
///   scale  [num_slots * num_kv_heads]  f16
#[cfg(feature = "cuda")]
pub const KV_Q8_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

__device__ __forceinline__ float f16_to_f32_q8(unsigned short h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f32_to_f16_q8(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ int kv_slot_q8(
    const int* block_table, int block_size, int pos
) {
    if (block_table == nullptr) return pos;
    return block_table[pos / block_size] * block_size + (pos % block_size);
}

// One block per KV head. Reduces absmax over that head's head_dim values,
// writes the f16 scale and the int8 quants.
//
// Symmetric quantization (no zero point): K and V are centred near zero after
// RMSNorm and RoPE, so an asymmetric range would spend a bit encoding an offset
// that is almost always ~0.
__device__ __forceinline__ void store_kv_q8_body(
    signed char*    __restrict__ quant,
    unsigned short* __restrict__ scale,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int block_size, int num_kv_heads, int head_dim, int seq
) {
    const int h   = blockIdx.x;
    if (h >= num_kv_heads) return;
    const int pos  = pos_buf[seq];
    const int slot = kv_slot_q8(block_table, block_size, pos);
    const int kv_dim = num_kv_heads * head_dim;
    const float* row = src + (size_t)seq * kv_dim + (size_t)h * head_dim;

    __shared__ float s_max[NUM_THREADS / WARP_SIZE];
    float m = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) m = fmaxf(m, fabsf(row[d]));
    #pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) s_max[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < blockDim.x / WARP_SIZE) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, off));
        if (lane == 0) s_max[0] = t;
    }
    __syncthreads();

    const float absmax = s_max[0];
    // An all-zero head would divide by zero; emit scale 0 so dequant yields 0.
    const float sc  = absmax > 0.0f ? absmax / 127.0f : 0.0f;
    const float inv = absmax > 0.0f ? 127.0f / absmax : 0.0f;
    if (threadIdx.x == 0) scale[(size_t)slot * num_kv_heads + h] = f32_to_f16_q8(sc);

    signed char* q = quant + (size_t)slot * kv_dim + (size_t)h * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = row[d] * inv;
        // rintf gives round-half-to-even, matching the f16 path's cvt.rn.
        int qi = (int)rintf(v);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[d] = (signed char)qi;
    }
}

extern "C" __global__ void store_to_cache_q8(
    signed char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    int num_kv_heads, int head_dim
) {
    store_kv_q8_body(quant, scale, src, pos_buf, nullptr, 0, num_kv_heads, head_dim, 0);
}

extern "C" __global__ void store_to_cache_q8_paged(
    signed char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    const int* __restrict__ block_table, int block_size,
    int num_kv_heads, int head_dim
) {
    store_kv_q8_body(quant, scale, src, pos_buf, block_table, block_size,
                     num_kv_heads, head_dim, 0);
}

// Flash decode over an int8 KV cache. Same online-softmax recurrence and the
// same warp-strided position map as the f16 kernel; only the dequant differs.
// Logical position -> pool slot; -1 when the position's block was evicted
// (OpusEdge KV eviction writes -1 into the block table).
__device__ __forceinline__ int oe_slot_q(const int* bt, int bs, int j) {
    const int b = bt[j / bs];
    return b < 0 ? -1 : b * bs + (j % bs);
}

// Split-K decode ("flash-decoding"). gridDim.y > 1 splits a sequence's
// positions into contiguous slices, one per blockIdx.y, so long contexts use
// every SM instead of one block per head. Slices are whole 256-position
// iterations, so a short context still lands in slice 0 only. Each slice
// writes (max, denominator, unnormalized output) to `part`, and
// attn_split_combine merges them. Ranges come from pos_buf on the device, so
// a captured graph stays valid as the sequence grows.
__device__ __forceinline__ void attn_split_range(int kv_len, int& jb, int& je) {
    const int ns = gridDim.y;
    if (ns == 1) { jb = 0; je = kv_len; return; }
    int chunk = (kv_len + ns - 1) / ns;
    chunk = ((chunk + 255) >> 8) << 8;
    jb = min(kv_len, (int)blockIdx.y * chunk);
    je = min(kv_len, jb + chunk);
}
__device__ __forceinline__ bool attn_split_store(float* part, const float* s_m, const float* s_l,
        const float* s_O, int bh, int head_dim, int num_warps) {
    if (gridDim.y == 1) return false;
    float gm = -1e30f;
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float* pp = part + ((size_t)bh * gridDim.y + blockIdx.y) * (head_dim + 2);
    if (threadIdx.x == 0) { pp[0] = gm; pp[1] = gden; }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float num = 0.0f;
        for (int w = 0; w < num_warps; w++) num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        pp[2 + d] = num;
    }
    return true;
}

__device__ __forceinline__ void flash_decode_q8kv_body_v1(
    float*             __restrict__ out,
    const float*       __restrict__ q,
    const signed char* __restrict__ k_q,
    const unsigned short* __restrict__ k_s,
    const signed char* __restrict__ v_q,
    const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf,
    const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale
,
    float* __restrict__ part
) {
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int kv_len    = pos_buf[batch_idx] + 1;
    int jb, je; attn_split_range(kv_len, jb, je);
    const int* seq_bt   = (block_table == nullptr)
        ? nullptr : block_table + (size_t)batch_idx * max_blocks_per_seq;

    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m = Q_smem + head_dim;
    float* s_l = s_m + num_warps;
    float* s_O = s_l + num_warps;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_dim = num_kv_heads * head_dim;
    const size_t head_off = (size_t)kv_head_idx * head_dim;

    float m_w = -1e30f, l_w = 0.0f;
    float o_w[8];
    { const int n = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
      for (int s = 0; s < n; s++) o_w[s] = 0.0f; }

    for (int j0 = jb + warp_id; j0 < je; j0 += num_warps * WARP_SIZE) {
        const int my_j = j0 + num_warps * lane_id;
        float s_j = -1e30f;
        const int kslot = (my_j >= je) ? -1
            : (seq_bt == nullptr) ? my_j : oe_slot_q(seq_bt, block_size, my_j);
        if (kslot >= 0) {
            const int slot = kslot;
            const signed char* kj = k_q + (size_t)slot * kv_dim + head_off;
            const float ks = f16_to_f32_q8(k_s[(size_t)slot * num_kv_heads + kv_head_idx]);
            float acc = 0.0f, acc1 = 0.0f;
            // char4 loads: 4 int8 per transaction, dual accumulators to break
            // the serial FMA dependency, same shape as the f16 uint4 path.
            if ((head_dim & 3) == 0) {
                const char4* k4 = reinterpret_cast<const char4*>(kj);
                const int n4 = head_dim >> 2;
                for (int i = 0; i < n4; i++) {
                    const char4 kk = k4[i];
                    const int d = i << 2;
                    acc  += Q_smem[d+0] * (float)kk.x;
                    acc1 += Q_smem[d+1] * (float)kk.y;
                    acc  += Q_smem[d+2] * (float)kk.z;
                    acc1 += Q_smem[d+3] * (float)kk.w;
                }
            } else {
                for (int d = 0; d < head_dim; d++) acc += Q_smem[d] * (float)kj[d];
            }
            s_j = (acc + acc1) * ks * scale;
        }

        float bmax = s_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, off));
        const float m_new = fmaxf(m_w, bmax);
        const float p_j = expf(s_j - m_new);
        float psum = p_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            psum += __shfl_xor_sync(0xffffffff, psum, off);
        const float alpha = expf(m_w - m_new);
        l_w = alpha * l_w + psum;
        { const int n = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
          for (int s = 0; s < n; s++) o_w[s] *= alpha; }
        m_w = m_new;

        const int jn = min(WARP_SIZE, (je - j0 + num_warps - 1) / num_warps);
        for (int jj = 0; jj < jn; jj++) {
            const float pj = __shfl_sync(0xffffffff, p_j, jj);
            const int vj = j0 + num_warps * jj;
            const int slot = (seq_bt == nullptr) ? vj : oe_slot_q(seq_bt, block_size, vj);
            if (slot < 0) continue;   // evicted: p_j is 0 and the slot is not ours
            const signed char* vjp = v_q + (size_t)slot * kv_dim + head_off;
            const float vs = f16_to_f32_q8(v_s[(size_t)slot * num_kv_heads + kv_head_idx]);
            int sidx = 0;
            for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
                o_w[sidx] += pj * (float)vjp[d] * vs;
                sidx++;
            }
        }
    }

    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    { int sidx = 0;
      for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
          s_O[warp_id * head_dim + d] = o_w[sidx]; sidx++; } }
    __syncthreads();

    if (attn_split_store(part, s_m, s_l, s_O, bh, head_dim, num_warps)) return;
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    const float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++) num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
}

// Defined after the warp-cooperative template below (int8 K and V through it).
__device__ void flash_decode_q8kv_body(
    float* __restrict__ out, const float* __restrict__ q,
    const signed char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const signed char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale, float* __restrict__ part, const float softcap, const int window);

extern "C" __global__ void flash_attn_decode_q8kv(
    float* __restrict__ out, const float* __restrict__ q,
    const signed char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const signed char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q8kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf, nullptr, 0, 0,
                           num_heads, num_kv_heads, head_dim, scale, part, softcap, window);
}

extern "C" __global__ void flash_attn_decode_q8kv_paged(
    float* __restrict__ out, const float* __restrict__ q,
    const signed char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const signed char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q8kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf,
                           block_table, block_size, max_blocks_per_seq,
                           num_heads, num_kv_heads, head_dim, scale, part, softcap, window);
}

// ─── INT4 KV ────────────────────────────────────────────────────────────────
//
// Quarter of f16, half of int8: ~4x the context of f16 for the same VRAM.
// Same per-(slot, kv_head) scale as int8, values packed two per byte.
//
// The magnitude range is only [-7, 7], so the quantization step is 8x coarser
// than int8's. int8 already diverges from an f32 reference partway through a
// greedy generation on this model; int4 will diverge sooner. It is offered for
// the case where the choice is "int4 or the context does not fit", not as a
// default — see the roadmap for the measured int8 numbers.
//
// `head_dim` is even on every supported arch and a head's base offset is
// h*head_dim, so a head never starts mid-byte and packing stays simple.
// Randomized Hadamard rotation of one head vector (TurboQuant / QuaRot idea):
// y = H.D.x / sqrt(n) with a fixed +-1 diagonal D. It is orthogonal, so q.k is
// unchanged when both are rotated, and it spreads outlier channels (Qwen2 keys)
// across all coordinates before the single per-head int4 scale is chosen.
// n must be a power of two <= KVROT_MAX; all threads of the block must call.
#define KVROT_MAX 512
__device__ __forceinline__ bool kvrot_ok(int n) { return n > 0 && n <= KVROT_MAX && (n & (n - 1)) == 0; }
__device__ __forceinline__ float kvrot_sign(int d) { return ((((unsigned)d * 2654435761u) >> 31) & 1u) ? -1.0f : 1.0f; }
__device__ void kvrot_fwht(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
            const int j = (i / len) * 2 * len + (i % len);
            const float a = x[j], b = x[j + len];
            x[j] = a + b; x[j + len] = a - b;
        }
        __syncthreads();
    }
}
__device__ void kvrot_forward(float* x, int n) {
    for (int d = threadIdx.x; d < n; d += blockDim.x) x[d] *= kvrot_sign(d);
    __syncthreads();
    kvrot_fwht(x, n);
    const float r = rsqrtf((float)n);
    for (int d = threadIdx.x; d < n; d += blockDim.x) x[d] *= r;
    __syncthreads();
}
__device__ void kvrot_inverse(float* x, int n) {
    kvrot_fwht(x, n);
    const float r = rsqrtf((float)n);
    for (int d = threadIdx.x; d < n; d += blockDim.x) x[d] *= r * kvrot_sign(d);
    __syncthreads();
}

// INT4 KV layout: per (slot, kv_head), KVQ4_G(head_dim) groups of equal size
// (32 values when head_dim allows, else the whole head), each with its own f16
// scale at scale[(slot*num_kv_heads + h)*G + g]. q4_0 rounding: d = (value of
// largest |x|) / -8, codes -8..7 as two's-complement nibbles.
#ifndef KVROT
#define KVROT 1
#endif
__device__ __forceinline__ int KVQ4_G(int head_dim) { return (head_dim % 32 == 0) ? head_dim / 32 : 1; }

__device__ __forceinline__ void store_kv_q4_body(
    unsigned char*  __restrict__ quant,
    unsigned short* __restrict__ scale,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int block_size, int num_kv_heads, int head_dim, int seq
) {
    const int h = blockIdx.x;
    if (h >= num_kv_heads) return;
    const int pos    = pos_buf[seq];
    const int slot   = kv_slot_q8(block_table, block_size, pos);
    const int kv_dim = num_kv_heads * head_dim;
    const float* src_row = src + (size_t)seq * kv_dim + (size_t)h * head_dim;
    __shared__ float s_row[KVROT_MAX];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) s_row[d] = src_row[d];
    __syncthreads();
    if (KVROT && kvrot_ok(head_dim)) kvrot_forward(s_row, head_dim);

    const int G = KVQ4_G(head_dim), gs = head_dim / G;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const size_t base = (size_t)slot * (size_t)kv_dim + (size_t)h * head_dim;
    for (int g = warp; g < G; g += blockDim.x / WARP_SIZE) {
        const float* x = s_row + g * gs;
        float am = 0.0f, mv = 0.0f;
        for (int e = lane; e < gs; e += WARP_SIZE) { const float a = fabsf(x[e]); if (a > am) { am = a; mv = x[e]; } }
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float oa = __shfl_xor_sync(0xffffffff, am, off), ov = __shfl_xor_sync(0xffffffff, mv, off);
            if (oa > am || (oa == am && ov < mv)) { am = oa; mv = ov; }   // ties: one agreed value
        }
        const float dq  = mv / -8.0f;
        const float inv = dq != 0.0f ? 1.0f / dq : 0.0f;
        if (lane == 0) scale[((size_t)slot * num_kv_heads + h) * G + g] = f32_to_f16_q8(dq);
        for (int p = lane; p < gs / 2; p += WARP_SIZE) {
            int q0 = (int)rintf(x[2*p + 0] * inv), q1 = (int)rintf(x[2*p + 1] * inv);
            q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
            q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
            quant[((base + (size_t)g * gs) >> 1) + p] = (unsigned char)((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

extern "C" __global__ void store_to_cache_q4(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    int num_kv_heads, int head_dim
) {
    store_kv_q4_body(quant, scale, src, pos_buf, nullptr, 0, num_kv_heads, head_dim, 0);
}

extern "C" __global__ void store_to_cache_q4_paged(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    const int* __restrict__ block_table, int block_size,
    int num_kv_heads, int head_dim
) {
    store_kv_q4_body(quant, scale, src, pos_buf, block_table, block_size,
                     num_kv_heads, head_dim, 0);
}

// KIVI keys (per-channel int4 over 32-token groups). The key-scale buffer of a
// layer holds, per group g = pos/32, a (scale, min) f16 pair per channel at
// ks[(g*kv_dim + c)*2], and from element `res_off` a ring of the newest 32
// key rows as f16 (row pos%32). A key row is written to the ring; when the
// group's 32nd row lands, the whole group is quantized per channel into the
// int4 slots of its 32 positions (asymmetric: k = n*scale + min, n in 0..15).
__device__ __forceinline__ void store_k_kivi_body(
    unsigned char*  __restrict__ quant,
    unsigned short* __restrict__ ks,
    const float*    __restrict__ src,
    const int*      __restrict__ pos_buf,
    const int*      __restrict__ block_table,
    int block_size, int num_kv_heads, int head_dim, int res_off
) {
    const int h = blockIdx.x;
    if (h >= num_kv_heads) return;
    const int pos = pos_buf[0];
    const int kv_dim = num_kv_heads * head_dim;
    unsigned short* ring = ks + res_off;
    const float* row = src + (size_t)h * head_dim;
    // Each thread owns channel pairs (2p, 2p+1) of this head for both the
    // ring write and the group quantization, so no synchronization is needed.
    for (int p = threadIdx.x; p < head_dim / 2; p += blockDim.x) {
        const int c = h * head_dim + 2 * p;
        ring[(size_t)(pos & 31) * kv_dim + c]     = f32_to_f16_q8(row[2 * p]);
        ring[(size_t)(pos & 31) * kv_dim + c + 1] = f32_to_f16_q8(row[2 * p + 1]);
        if ((pos & 31) != 31) continue;
        const int g = pos >> 5;
        float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f};
        for (int t = 0; t < 32; t++)
            for (int k = 0; k < 2; k++) {
                const float v = f16_to_f32_q8(ring[(size_t)t * kv_dim + c + k]);
                lo[k] = fminf(lo[k], v); hi[k] = fmaxf(hi[k], v);
            }
        float sc[2], inv[2];
        for (int k = 0; k < 2; k++) {
            sc[k] = (hi[k] - lo[k]) / 15.0f;
            inv[k] = sc[k] > 0.0f ? 1.0f / sc[k] : 0.0f;
            ks[((size_t)g * kv_dim + c + k) * 2]     = f32_to_f16_q8(sc[k]);
            ks[((size_t)g * kv_dim + c + k) * 2 + 1] = f32_to_f16_q8(lo[k]);
        }
        for (int t = 0; t < 32; t++) {
            int n[2];
            for (int k = 0; k < 2; k++) {
                const float v = f16_to_f32_q8(ring[(size_t)t * kv_dim + c + k]);
                n[k] = (int)rintf((v - lo[k]) * inv[k]);
                n[k] = n[k] < 0 ? 0 : (n[k] > 15 ? 15 : n[k]);
            }
            const int slot = kv_slot_q8(block_table, block_size, g * 32 + t);
            quant[((size_t)slot * kv_dim + c) >> 1] = (unsigned char)(n[0] | (n[1] << 4));
        }
    }
}

extern "C" __global__ void store_k_kivi(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ ks,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    int num_kv_heads, int head_dim, int res_off
) {
    store_k_kivi_body(quant, ks, src, pos_buf, nullptr, 0, num_kv_heads, head_dim, res_off);
}

// Batched stores for a prefill chunk: `n` columns (src column c at
// src + c*kv_dim, position pos[c]); block_table may be null (contiguous).
// int8 / rotated-int4 values: grid (num_kv_heads, n).
extern "C" __global__ void store_to_cache_q8_n(
    signed char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos,
    const int* __restrict__ block_table, int block_size, int num_kv_heads, int head_dim
) {
    store_kv_q8_body(quant, scale, src, pos, block_table, block_size, num_kv_heads, head_dim, blockIdx.y);
}
extern "C" __global__ void store_to_cache_q4_n(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ scale,
    const float* __restrict__ src, const int* __restrict__ pos,
    const int* __restrict__ block_table, int block_size, int num_kv_heads, int head_dim
) {
    store_kv_q4_body(quant, scale, src, pos, block_table, block_size, num_kv_heads, head_dim, blockIdx.y);
}
// KIVI keys for `n` consecutive columns: grid (num_kv_heads). Each thread owns
// the same channel pairs in every column, so walking the columns in order
// inside one block keeps the 32-token ring dependency with no barrier.
extern "C" __global__ void store_k_kivi_n(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ ks,
    const float* __restrict__ src, const int* __restrict__ pos,
    const int* __restrict__ block_table, int block_size,
    int num_kv_heads, int head_dim, int res_off, int n
) {
    const int kv_dim = num_kv_heads * head_dim;
    for (int c = 0; c < n; c++)
        store_k_kivi_body(quant, ks, src + (size_t)c * kv_dim, pos + c, block_table, block_size,
                          num_kv_heads, head_dim, res_off);
}

extern "C" __global__ void store_k_kivi_paged(
    unsigned char* __restrict__ quant, unsigned short* __restrict__ ks,
    const float* __restrict__ src, const int* __restrict__ pos_buf,
    const int* __restrict__ block_table, int block_size,
    int num_kv_heads, int head_dim, int res_off
) {
    store_k_kivi_body(quant, ks, src, pos_buf, block_table, block_size, num_kv_heads, head_dim, res_off);
}

// Sign-extend a 4-bit two's-complement nibble to int.
__device__ __forceinline__ int nib_to_int(unsigned int nib) {
    return (nib & 0x8u) ? (int)(nib | ~0xFu) : (int)nib;
}

__device__ __forceinline__ void flash_decode_q4kv_body_v1(
    float*                __restrict__ out,
    const float*          __restrict__ q,
    const unsigned char*  __restrict__ k_q,
    const unsigned short* __restrict__ k_s,
    const unsigned char*  __restrict__ v_q,
    const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf,
    const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale, const bool k8, const int kivi_res_off
,
    float* __restrict__ part
) {
    // kivi_res_off > 0: K uses the KIVI per-channel layout (see store_k_kivi).
    // k8: K is int8 with one scale per (slot, kv_head), stored unrotated
    // (`store_to_cache_q8`); V stays rotated int4 (the K8V4 layout).
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int kv_len    = pos_buf[batch_idx] + 1;
    int jb, je; attn_split_range(kv_len, jb, je);
    const int* seq_bt   = (block_table == nullptr)
        ? nullptr : block_table + (size_t)batch_idx * max_blocks_per_seq;

    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m = Q_smem + head_dim;
    float* s_l = s_m + num_warps;
    float* s_O = s_l + num_warps;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) Q_smem[d] = q[q_base + d];
    __syncthreads();
    const bool rot = KVROT && kvrot_ok(head_dim);   // V (and K unless k8) stored rotated
    const int G = KVQ4_G(head_dim), gs = head_dim / G;
    const bool kivi = kivi_res_off > 0;
    if (rot && !k8 && !kivi) kvrot_forward(Q_smem, head_dim);
    const int kivi_done = (kv_len >> 5) << 5;   // positions in quantized groups

    const int kv_dim = num_kv_heads * head_dim;
    const size_t head_off = (size_t)kv_head_idx * head_dim;

    float m_w = -1e30f, l_w = 0.0f;
    float o_w[8];
    { const int n = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
      for (int s = 0; s < n; s++) o_w[s] = 0.0f; }

    for (int j0 = jb + warp_id; j0 < je; j0 += num_warps * WARP_SIZE) {
        const int my_j = j0 + num_warps * lane_id;
        float s_j = -1e30f;
        const int kslot = (my_j >= je) ? -1
            : (seq_bt == nullptr) ? my_j : oe_slot_q(seq_bt, block_size, my_j);
        if (kslot >= 0) {
            const int slot = kslot;
            const size_t nb = ((size_t)slot * (size_t)kv_dim + head_off) >> 1;
            const unsigned short* ksg = k_s + ((size_t)slot * num_kv_heads + kv_head_idx) * (k8 ? 1 : G);
            float tot = 0.0f;
            if (kivi) {
                if (my_j >= kivi_done) {   // newest, still-open group: f16 ring
                    const unsigned short* rr = k_s + kivi_res_off + (size_t)(my_j & 31) * kv_dim + head_off;
                    for (int d = 0; d < head_dim; d++) tot += Q_smem[d] * f16_to_f32_q8(rr[d]);
                } else {
                    const unsigned short* cs = k_s + ((size_t)(my_j >> 5) * kv_dim + head_off) * 2;
                    for (int p = 0; p < head_dim / 2; p++) {
                        const unsigned int b = k_q[nb + p];
                        tot += Q_smem[2*p]     * ((float)(b & 0xFu) * f16_to_f32_q8(cs[4*p])     + f16_to_f32_q8(cs[4*p + 1]));
                        tot += Q_smem[2*p + 1] * ((float)(b >> 4)   * f16_to_f32_q8(cs[4*p + 2]) + f16_to_f32_q8(cs[4*p + 3]));
                    }
                }
            } else if (k8) {
                const signed char* kr = (const signed char*)k_q + (size_t)slot * kv_dim + head_off;
                for (int d = 0; d < head_dim; d++) tot += Q_smem[d] * (float)kr[d];
                tot *= f16_to_f32_q8(ksg[0]);
            } else for (int g = 0; g < G; g++) {
                float acc = 0.0f, acc1 = 0.0f;
                for (int p = g * gs / 2; p < (g + 1) * gs / 2; p++) {
                    const unsigned int b = k_q[nb + p];
                    acc  += Q_smem[2*p + 0] * (float)nib_to_int(b & 0xFu);
                    acc1 += Q_smem[2*p + 1] * (float)nib_to_int((b >> 4) & 0xFu);
                }
                tot += (acc + acc1) * f16_to_f32_q8(ksg[g]);
            }
            s_j = tot * scale;
        }

        float bmax = s_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, off));
        const float m_new = fmaxf(m_w, bmax);
        const float p_j = expf(s_j - m_new);
        float psum = p_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            psum += __shfl_xor_sync(0xffffffff, psum, off);
        const float alpha = expf(m_w - m_new);
        l_w = alpha * l_w + psum;
        { const int n = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
          for (int s = 0; s < n; s++) o_w[s] *= alpha; }
        m_w = m_new;

        const int jn = min(WARP_SIZE, (je - j0 + num_warps - 1) / num_warps);
        for (int jj = 0; jj < jn; jj++) {
            const float pj = __shfl_sync(0xffffffff, p_j, jj);
            const int vj = j0 + num_warps * jj;
            const int slot = (seq_bt == nullptr) ? vj : oe_slot_q(seq_bt, block_size, vj);
            if (slot < 0) continue;   // evicted: p_j is 0 and the slot is not ours
            const size_t nb = ((size_t)slot * (size_t)kv_dim + head_off) >> 1;
            const unsigned short* vsg = v_s + ((size_t)slot * num_kv_heads + kv_head_idx) * G;
            int sidx = 0;
            for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
                const unsigned int b = v_q[nb + (d >> 1)];
                const unsigned int nib = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
                o_w[sidx] += pj * (float)nib_to_int(nib) * f16_to_f32_q8(vsg[d / gs]);
                sidx++;
            }
        }
    }

    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    { int sidx = 0;
      for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
          s_O[warp_id * head_dim + d] = o_w[sidx]; sidx++; } }
    __syncthreads();

    if (attn_split_store(part, s_m, s_l, s_O, bh, head_dim, num_warps)) return;
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    const float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++) num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        if (rot) Q_smem[d] = num * inv; else out[out_base + d] = num * inv;
    }
    if (rot) {
        __syncthreads();
        kvrot_inverse(Q_smem, head_dim);   // V was stored rotated
        for (int d = tid; d < head_dim; d += NUM_THREADS) out[out_base + d] = Q_smem[d];
    }
}

// Warp-cooperative decode for the two int4-V layouts the engine uses (KIVI
// int4 keys, k8v4 int8 keys). One warp walks one position at a time with the
// lanes splitting head_dim, so each K/V row is a single coalesced read and the
// score is a warp reduction; v1 had every lane walk a whole row alone (byte
// loads, and 4 scale loads per KIVI element pair), which left decode attention
// latency-bound at ~10x its memory time. A warp takes 4 positions per
// iteration, all inside one 32-token KIVI group, so the per-channel key
// scales are loaded once per iteration.
// NB-byte vector load into 32-bit words (NB = 1..32, naturally aligned).
template <int NB>
__device__ __forceinline__ void ldvec(const void* p, unsigned int* w) {
    if (NB == 1)       w[0] = *(const unsigned char*)p;
    else if (NB == 2)  w[0] = *(const unsigned short*)p;
    else if (NB == 4)  w[0] = *(const unsigned int*)p;
    else if (NB == 8)  { const uint2 t = *(const uint2*)p; w[0] = t.x; w[1] = t.y; }
    else {
        #pragma unroll
        for (int c = 0; c < NB / 16; c++) {
            const uint4 t = ((const uint4*)p)[c];
            w[4*c] = t.x; w[4*c + 1] = t.y; w[4*c + 2] = t.z; w[4*c + 3] = t.w;
        }
    }
}
__device__ __forceinline__ unsigned int wbyte(const unsigned int* w, int i) { return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
__device__ __forceinline__ unsigned short whalf(const unsigned int* w, int i) { return (unsigned short)(w[i >> 1] >> (16 * (i & 1))); }

template <int EPL>   // elements per lane = head_dim / 32
__device__ __forceinline__ void flash_decode_q4kv_v2_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale, const bool k8, const int kivi_res_off, const bool v8, float* __restrict__ part,
    const bool f16kv = false, const float softcap = 0.0f, const int window = 0
) {
    // softcap > 0: Gemma-2 logit softcap, s = cap * tanh(s / cap) after scale.
    // window > 0: sliding-window layer, only the last `window` positions.
    // v8: int8 values with one scale per (slot, kv head), unrotated (the int8 cache).
    // f16kv: plain f16 K and V rows (k_q / v_q hold the f16 caches); other flags ignored.
    constexpr int P = 4;
    const int bh = blockIdx.x;
    const int batch_idx = bh / num_heads, head_idx = bh % num_heads;
    const int kv_len = pos_buf[batch_idx] + 1;
    // Window: start at kv_len - window, rounded down to a 32-position
    // group (KIVI groups and the warp layout are 32-aligned); the positions
    // before the exact start are masked below.
    const int w_lo = window > 0 ? max(0, kv_len - window) : 0;
    int jb, je; attn_split_range(kv_len - (w_lo & ~31), jb, je);
    jb += (w_lo & ~31); je += (w_lo & ~31);
    const int* seq_bt = (block_table == nullptr) ? nullptr : block_table + (size_t)batch_idx * max_blocks_per_seq;
    const int kvh = head_idx / (num_heads / num_kv_heads);
    const int tid = threadIdx.x, warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;
    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m = Q_smem + head_dim;
    float* s_l = s_m + num_warps;
    float* s_O = s_l + num_warps;

    const int kv_dim = num_kv_heads * head_dim;
    const size_t head_off = (size_t)kvh * head_dim;
    const int d0 = lane_id * EPL;
    const size_t q_base = (size_t)batch_idx * num_heads * head_dim + (size_t)head_idx * head_dim;
    float qr[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; i++) qr[i] = q[q_base + d0 + i];
    const int kivi_done = (kv_len >> 5) << 5;
    const int G = head_dim / 32;
    const int vg = d0 >> 5;   // this lane's V scale group

    float m = -1e30f, l = 0.0f, o[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; i++) o[i] = 0.0f;
    // KIVI: q.(n*s + m) = sum (q*s)*n + sum q*m, both per-group constants.
    float qs[EPL], qm = 0.0f;
    constexpr int NW = (EPL * 4 + 3) / 4;   // words for 2*EPL halves / up to EPL bytes

    // A warp owns whole 32-token groups (slice starts are multiples of 256),
    // so KIVI's per-channel scales load once per 32 positions.
    for (int g0 = jb + warp_id * 32; g0 < je; g0 += num_warps * 32) {
        const bool closed = !f16kv && !k8 && g0 + 32 <= kivi_done;
        if (closed) {
            unsigned int w[NW];
            ldvec<4 * EPL>(k_s + ((size_t)(g0 >> 5) * kv_dim + head_off + d0) * 2, w);
            qm = 0.0f;
            #pragma unroll
            for (int i = 0; i < EPL; i++) {
                qs[i] = qr[i] * f16_to_f32_q8(whalf(w, 2*i));
                qm   += qr[i] * f16_to_f32_q8(whalf(w, 2*i + 1));
            }
        }
        const int gend = min(je, g0 + 32);
        for (int j0 = g0; j0 < gend; j0 += P) {
        float sc[P], vv[P][EPL], vsc[P];
        bool ok[P];
        #pragma unroll
        for (int p = 0; p < P; p++) {
            const int j = j0 + p;
            const int slot = (j >= gend || j < w_lo) ? -1 : (seq_bt == nullptr) ? j : oe_slot_q(seq_bt, block_size, j);
            ok[p] = slot >= 0;            // warp-uniform: every lane has the same j
            sc[p] = 0.0f;
            if (!ok[p]) continue;
            const size_t row = (size_t)slot * kv_dim + head_off + d0;
            float dot = 0.0f;
            if (f16kv) {
                unsigned int w[NW];
                ldvec<2 * EPL>((const unsigned short*)k_q + row, w);
                #pragma unroll
                for (int i = 0; i < EPL; i++) dot += qr[i] * f16_to_f32_q8(whalf(w, i));
            } else if (k8) {
                unsigned int w[NW];
                ldvec<EPL>(k_q + row, w);
                #pragma unroll
                for (int i = 0; i < EPL; i++) dot += qr[i] * (float)(signed char)wbyte(w, i);
                dot *= f16_to_f32_q8(k_s[(size_t)slot * num_kv_heads + kvh]);
            } else if (!closed) {         // open group: f16 ring, by logical position
                unsigned int w[NW];
                ldvec<2 * EPL>(k_s + kivi_res_off + (size_t)(j & 31) * kv_dim + head_off + d0, w);
                #pragma unroll
                for (int i = 0; i < EPL; i++) dot += qr[i] * f16_to_f32_q8(whalf(w, i));
            } else {
                unsigned int w[NW];
                ldvec<EPL / 2>(k_q + (row >> 1), w);
                dot = qm;
                #pragma unroll
                for (int i = 0; i < EPL / 2; i++) {
                    const unsigned int b = wbyte(w, i);
                    dot += qs[2*i] * (float)(b & 0xFu) + qs[2*i + 1] * (float)(b >> 4);
                }
            }
            sc[p] = dot;
            unsigned int w[NW];
            if (f16kv) {
                ldvec<2 * EPL>((const unsigned short*)v_q + row, w);
                vsc[p] = 1.0f;
                #pragma unroll
                for (int i = 0; i < EPL; i++) vv[p][i] = f16_to_f32_q8(whalf(w, i));
            } else if (v8) {
                ldvec<EPL>(v_q + row, w);
                vsc[p] = f16_to_f32_q8(v_s[(size_t)slot * num_kv_heads + kvh]);
                #pragma unroll
                for (int i = 0; i < EPL; i++) vv[p][i] = (float)(signed char)wbyte(w, i);
            } else {
                ldvec<EPL / 2>(v_q + (row >> 1), w);
                vsc[p] = f16_to_f32_q8(v_s[((size_t)slot * num_kv_heads + kvh) * G + vg]);
                #pragma unroll
                for (int i = 0; i < EPL / 2; i++) {
                    const unsigned int b = wbyte(w, i);
                    vv[p][2*i]     = (float)nib_to_int(b & 0xFu);
                    vv[p][2*i + 1] = (float)nib_to_int((b >> 4) & 0xFu);
                }
            }
        }
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            #pragma unroll
            for (int p = 0; p < P; p++) sc[p] += __shfl_xor_sync(0xffffffff, sc[p], off);
        }
        float m_new = m;
        #pragma unroll
        for (int p = 0; p < P; p++) {
            sc[p] *= scale;
            if (softcap > 0.0f) sc[p] = softcap * tanhf(sc[p] / softcap);
            if (ok[p]) m_new = fmaxf(m_new, sc[p]);
        }
        const float alpha = expf(m - m_new);
        l *= alpha;
        #pragma unroll
        for (int i = 0; i < EPL; i++) o[i] *= alpha;
        #pragma unroll
        for (int p = 0; p < P; p++) {
            if (!ok[p]) continue;
            const float e = expf(sc[p] - m_new);
            l += e;
            const float ev = e * vsc[p];
            #pragma unroll
            for (int i = 0; i < EPL; i++) o[i] += ev * vv[p][i];
        }
        m = m_new;
        }
    }

    if (lane_id == 0) { s_m[warp_id] = m; s_l[warp_id] = l; }
    #pragma unroll
    for (int i = 0; i < EPL; i++) s_O[warp_id * head_dim + d0 + i] = o[i];
    __syncthreads();
    if (attn_split_store(part, s_m, s_l, s_O, bh, head_dim, num_warps)) return;

    float gm = -1e30f;
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    const float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;
    const bool rot = !f16kv && !v8 && KVROT && kvrot_ok(head_dim);   // int4 V stored rotated
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        for (int w = 0; w < num_warps; w++) num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        if (rot) Q_smem[d] = num * inv; else out[q_base + d] = num * inv;
    }
    if (rot) {
        __syncthreads();
        kvrot_inverse(Q_smem, head_dim);
        for (int d = tid; d < head_dim; d += NUM_THREADS) out[q_base + d] = Q_smem[d];
    }
}

__device__ __forceinline__ void flash_decode_q4kv_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale, const bool k8, const int kivi_res_off, float* __restrict__ part,
    const float softcap = 0.0f, const int window = 0
) {
    if (k8 || kivi_res_off > 0) {
        #define Q4V2(E) flash_decode_q4kv_v2_body<E>(out, q, k_q, k_s, v_q, v_s, pos_buf, block_table, \
            block_size, max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, k8, kivi_res_off, false, part, \
            false, softcap, window)
        if (head_dim == 64)  { Q4V2(2); return; }
        if (head_dim == 128) { Q4V2(4); return; }
        if (head_dim == 256) { Q4V2(8); return; }
        #undef Q4V2
    }
    flash_decode_q4kv_body_v1(out, q, k_q, k_s, v_q, v_s, pos_buf, block_table, block_size,
        max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, k8, kivi_res_off, part);
}

extern "C" __global__ void flash_attn_decode_q4kv(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const int kivi_res_off
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q4kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf, nullptr, 0, 0,
                           num_heads, num_kv_heads, head_dim, scale, false, kivi_res_off, part, softcap, window);
}

extern "C" __global__ void flash_attn_decode_k8v4(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const int /*kivi_res_off: K is int8 here*/
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q4kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf, nullptr, 0, 0,
                           num_heads, num_kv_heads, head_dim, scale, true, 0, part, softcap, window);
}

extern "C" __global__ void flash_attn_decode_q4kv_paged(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const int kivi_res_off
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q4kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf,
                           block_table, block_size, max_blocks_per_seq,
                           num_heads, num_kv_heads, head_dim, scale, false, kivi_res_off, part, softcap, window);
}

extern "C" __global__ void flash_attn_decode_k8v4_paged(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const int /*kivi_res_off: K is int8 here*/
,
    float* __restrict__ part
,
    const float softcap, const int window
) {
    flash_decode_q4kv_body(out, q, k_q, k_s, v_q, v_s, pos_buf,
                           block_table, block_size, max_blocks_per_seq,
                           num_heads, num_kv_heads, head_dim, scale, true, 0, part, softcap, window);
}


__device__ void flash_decode_q8kv_body(
    float* __restrict__ out, const float* __restrict__ q,
    const signed char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const signed char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim,
    const float scale, float* __restrict__ part, const float softcap, const int window
) {
    const unsigned char* kq = (const unsigned char*)k_q;
    const unsigned char* vq = (const unsigned char*)v_q;
    #define Q8V2(E) flash_decode_q4kv_v2_body<E>(out, q, kq, k_s, vq, v_s, pos_buf, block_table, \
        block_size, max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, true, 0, true, part, \
        false, softcap, window)
    if (head_dim == 64)  { Q8V2(2); return; }
    if (head_dim == 128) { Q8V2(4); return; }
    if (head_dim == 256) { Q8V2(8); return; }
    #undef Q8V2
    flash_decode_q8kv_body_v1(out, q, k_q, k_s, v_q, v_s, pos_buf, block_table, block_size,
        max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, part);
}

// Prefill attention over a quantized cache (int8, k8v4, int4/KIVI). The
// chunk's K/V are stored first; then one block takes one query head and TQ
// consecutive query columns, so every K/V row is read once per tile instead of
// once per column. Scores: each lane owns one position of a 32-token group and
// dots its whole K row against the TQ queries held in shared memory (no
// shuffle reductions). Softmax: once per group and query. Values: lanes span
// head_dim, the group's probabilities come from shared memory. Each column is
// masked causally by its own position. KIVI groups count as closed relative to
// the LAST stored position (`pos[n_cols-1]`).
template <int EPL, int TQ>
__device__ __forceinline__ void prefill_qkv_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos, const int* __restrict__ block_table, const int block_size,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const bool k8, const bool v8, const int kivi_res_off, const int n_cols
) {
    const int head_idx = blockIdx.x;
    const int c0 = blockIdx.y * TQ;
    const int nq = min(TQ, n_cols - c0);
    const int kvh = head_idx / (num_heads / num_kv_heads);
    const int tid = threadIdx.x, warp_id = tid / WARP_SIZE, lane_id = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;
    const int kv_dim = num_kv_heads * head_dim;
    const size_t head_off = (size_t)kvh * head_dim;
    const int d0 = lane_id * EPL;
    const int q_stride = num_heads * head_dim;
    const int G = head_dim / 32, vg = d0 >> 5;
    const int kivi_done = ((pos[n_cols - 1] + 1) >> 5) << 5;
    constexpr int NW = (EPL * 4 + 3) / 4;

    extern __shared__ float smem[];
    float* Qs  = smem;                          // [TQ][head_dim]
    float* Ps  = Qs + TQ * head_dim;            // [num_warps][32][TQ]
    float* s_m = Ps + num_warps * 32 * TQ;      // [num_warps][TQ]
    float* s_l = s_m + num_warps * TQ;
    float* s_x = s_l + num_warps * TQ;          // [head_dim]
    float* s_O = s_x + head_dim;                // [num_warps][TQ][head_dim]
    for (int e = tid; e < TQ * head_dim; e += NUM_THREADS) {
        const int t = e / head_dim, d = e % head_dim;
        Qs[e] = (t < nq) ? q[(size_t)(c0 + t) * q_stride + (size_t)head_idx * head_dim + d] : 0.0f;
    }
    int qp[TQ];
    int je = 0;
    float m[TQ], l[TQ], o[TQ][EPL];
    #pragma unroll
    for (int t = 0; t < TQ; t++) {
        qp[t] = (t < nq) ? pos[c0 + t] : -1;
        je = max(je, qp[t] + 1);
        m[t] = -1e30f; l[t] = 0.0f;
        #pragma unroll
        for (int i = 0; i < EPL; i++) o[t][i] = 0.0f;
    }
    __syncthreads();
    float* Pw = Ps + warp_id * 32 * TQ;

    for (int g0 = warp_id * 32; g0 < je; g0 += num_warps * 32) {
        const bool closed = !k8 && g0 + 32 <= kivi_done;
        const int j = g0 + lane_id;
        const int slot = (j >= je) ? -1 : (block_table == nullptr) ? j : oe_slot_q(block_table, block_size, j);
        float sc[TQ];
        #pragma unroll
        for (int t = 0; t < TQ; t++) sc[t] = 0.0f;
        float ks = 1.0f;
        if (slot >= 0) {
            const size_t row = (size_t)slot * kv_dim + head_off;
            const unsigned short* cs = k_s + ((size_t)(g0 >> 5) * kv_dim + head_off) * 2;
            const unsigned short* rr = k_s + kivi_res_off + (size_t)(j & 31) * kv_dim + head_off;
            for (int d = 0; d < head_dim; d += 8) {
                float kf[8];
                unsigned int w[4];
                if (k8) {
                    ldvec<8>(k_q + row + d, w);
                    #pragma unroll
                    for (int i = 0; i < 8; i++) kf[i] = (float)(signed char)wbyte(w, i);
                } else if (!closed) {
                    ldvec<16>(rr + d, w);
                    #pragma unroll
                    for (int i = 0; i < 8; i++) kf[i] = f16_to_f32_q8(whalf(w, i));
                } else {
                    unsigned int sw[8];
                    ldvec<4>(k_q + ((row + d) >> 1), w);
                    ldvec<32>(cs + 2 * d, sw);    // same address in every lane: broadcast
                    #pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const unsigned int b = wbyte(w, i >> 1);
                        const float n = (float)((i & 1) ? (b >> 4) : (b & 0xFu));
                        kf[i] = n * f16_to_f32_q8(whalf(sw, 2*i)) + f16_to_f32_q8(whalf(sw, 2*i + 1));
                    }
                }
                #pragma unroll
                for (int t = 0; t < TQ; t++) {
                    const float4 qa = *(const float4*)(Qs + t * head_dim + d);
                    const float4 qb = *(const float4*)(Qs + t * head_dim + d + 4);
                    sc[t] += qa.x * kf[0] + qa.y * kf[1] + qa.z * kf[2] + qa.w * kf[3]
                           + qb.x * kf[4] + qb.y * kf[5] + qb.z * kf[6] + qb.w * kf[7];
                }
            }
            if (k8) ks = f16_to_f32_q8(k_s[(size_t)slot * num_kv_heads + kvh]);
        }
        // One online-softmax step per query for the whole group.
        #pragma unroll
        for (int t = 0; t < TQ; t++) {
            const float s = (slot >= 0 && j <= qp[t]) ? sc[t] * ks * scale : -1e30f;
            float gmax = s;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, off));
            const float mn = fmaxf(m[t], gmax);
            const float p = (s > -1e29f) ? expf(s - mn) : 0.0f;
            float psum = p;
            #pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
                psum += __shfl_xor_sync(0xffffffff, psum, off);
            const float a = expf(m[t] - mn);
            l[t] = l[t] * a + psum;
            #pragma unroll
            for (int i = 0; i < EPL; i++) o[t][i] *= a;
            m[t] = mn;
            Pw[lane_id * TQ + t] = p;
        }
        __syncwarp();
        const int gend = min(32, je - g0);
        for (int jj = 0; jj < gend; jj++) {
            const int sl = __shfl_sync(0xffffffff, slot, jj);
            if (sl < 0) continue;
            const size_t row = (size_t)sl * kv_dim + head_off + d0;
            float vf[EPL], vs;
            unsigned int w[NW];
            if (v8) {
                ldvec<EPL>(v_q + row, w);
                vs = f16_to_f32_q8(v_s[(size_t)sl * num_kv_heads + kvh]);
                #pragma unroll
                for (int i = 0; i < EPL; i++) vf[i] = (float)(signed char)wbyte(w, i);
            } else {
                ldvec<EPL / 2>(v_q + (row >> 1), w);
                vs = f16_to_f32_q8(v_s[((size_t)sl * num_kv_heads + kvh) * G + vg]);
                #pragma unroll
                for (int i = 0; i < EPL / 2; i++) {
                    const unsigned int b = wbyte(w, i);
                    vf[2*i] = (float)nib_to_int(b & 0xFu); vf[2*i + 1] = (float)nib_to_int((b >> 4) & 0xFu);
                }
            }
            #pragma unroll
            for (int t = 0; t < TQ; t++) {
                const float pv = Pw[jj * TQ + t] * vs;
                #pragma unroll
                for (int i = 0; i < EPL; i++) o[t][i] += pv * vf[i];
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int t = 0; t < TQ; t++) {
        if (lane_id == 0) { s_m[warp_id * TQ + t] = m[t]; s_l[warp_id * TQ + t] = l[t]; }
        #pragma unroll
        for (int i = 0; i < EPL; i++) s_O[((size_t)warp_id * TQ + t) * head_dim + d0 + i] = o[t][i];
    }
    __syncthreads();
    const bool rot = !v8 && KVROT && kvrot_ok(head_dim);
    for (int t = 0; t < nq; t++) {
        float gm = -1e30f, gden = 0.0f;
        for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w * TQ + t]);
        for (int w = 0; w < num_warps; w++) gden += expf(s_m[w * TQ + t] - gm) * s_l[w * TQ + t];
        const float inv = gden > 0.0f ? 1.0f / gden : 0.0f;
        for (int d = tid; d < head_dim; d += NUM_THREADS) {
            float num = 0.0f;
            for (int w = 0; w < num_warps; w++)
                num += expf(s_m[w * TQ + t] - gm) * s_O[((size_t)w * TQ + t) * head_dim + d];
            s_x[d] = num * inv;
        }
        __syncthreads();
        if (rot) kvrot_inverse(s_x, head_dim);
        float* orow = out + (size_t)(c0 + t) * q_stride + (size_t)head_idx * head_dim;
        for (int d = tid; d < head_dim; d += NUM_THREADS) orow[d] = s_x[d];
        __syncthreads();
    }
}

// Warp-cooperative f16-KV decode (head_dim 64/128/256), contiguous when
// block_table is null, paged otherwise. Same grid/smem/split-K contract as
// flash_attn_decode_q4kv. OpusEdge ghost/mass decode stays on the
// graph_attn_f16 kernels.
// GQA-grouped f16 decode attention (paged or contiguous KV), one block per
// (sequence, KV head, slice): all G query heads sharing the KV head are
// served from ONE pass over its K/V (the per-head kernels re-streamed it G
// times with 4-byte lane loads). QK: lane = key, each lane dots its K row
// (16-byte loads) against the G queries in shared memory -- no per-key warp
// reductions. PV: lane = head dim, probabilities broadcast by shuffle.
// Output: final rows (gridDim.y == 1) or split partials in the
// attn_split_combine_q layout [row][slice][m, l, o[HD]].
// Grid (n_seq * num_kv_heads, n_split), block 128. G <= 8, HD 64 or 128.
template <int HD>
__device__ __forceinline__ void attn_gqa_body(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ kc, const unsigned short* __restrict__ vc,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    int block_size, int max_blocks_per_seq, int num_heads, int num_kv_heads,
    float scale, float* __restrict__ part
) {
    constexpr int EPL = HD / 32, NW = 4;
    const int G = num_heads / num_kv_heads;
    const int seq = blockIdx.x / num_kv_heads, kvh = blockIdx.x % num_kv_heads;
    const int nsplit = gridDim.y, split = blockIdx.y;
    const int kv_len = pos_buf[seq] + 1;
    const int per = (((kv_len + nsplit - 1) / nsplit) + 31) & ~31;
    const int jb = split * per, je = min(kv_len, jb + per);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_dim = num_kv_heads * HD;
    const int* bt = block_table == nullptr ? nullptr : block_table + (size_t)seq * max_blocks_per_seq;

    __shared__ __align__(16) float qs[8][HD];
    __shared__ float wm[NW][8], wl[NW][8];
    __shared__ float wo[NW][8][HD];
    for (int i = tid; i < G * HD; i += NW * 32) {
        const int h = i / HD, d = i % HD;
        qs[h][d] = q[((size_t)seq * num_heads + kvh * G + h) * HD + d] * scale;
    }
    __syncthreads();

    float m[8], l[8], o[8][EPL];
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        m[h] = -1e30f; l[h] = 0.0f;
        #pragma unroll
        for (int e = 0; e < EPL; e++) o[h][e] = 0.0f;
    }
    for (int g0 = jb + warp * 32; g0 < je; g0 += NW * 32) {
        const int j = g0 + lane;
        int slot = -1;
        if (j < je) slot = bt == nullptr ? j : oe_slot_q(bt, block_size, j);
        float sc[8];
        #pragma unroll
        for (int h = 0; h < 8; h++) sc[h] = 0.0f;
        if (slot >= 0) {
            const uint4* kr = (const uint4*)(kc + (size_t)slot * kv_dim + (size_t)kvh * HD);
            #pragma unroll
            for (int c = 0; c < HD / 8; c++) {
                const uint4 w = __ldg(kr + c);
                const unsigned int ww[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    const float k0 = f16_to_f32_q8((unsigned short)(ww[t] & 0xFFFFu));
                    const float k1 = f16_to_f32_q8((unsigned short)(ww[t] >> 16));
                    const int d = c * 8 + 2 * t;
                    #pragma unroll
                    for (int h = 0; h < 8; h++)
                        if (h < G) sc[h] += qs[h][d] * k0 + qs[h][d + 1] * k1;
                }
            }
        }
        float p[8];
        #pragma unroll
        for (int h = 0; h < 8; h++) {
            if (h >= G) { p[h] = 0.0f; continue; }
            float s = slot >= 0 ? sc[h] : -1e30f, mx = s;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[h], mx), al = __expf(m[h] - mn);
            float pv = slot >= 0 ? __expf(s - mn) : 0.0f, ps = pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            l[h] = l[h] * al + ps; m[h] = mn; p[h] = pv;
            #pragma unroll
            for (int e = 0; e < EPL; e++) o[h][e] *= al;
        }
        const int gend = min(32, je - g0);
        // V rows in batches of VB: issue every load of the batch first (all in
        // flight at once), then the FMAs. A load-then-use loop over a runtime
        // trip count kept one global load in flight per warp, ~375 ns a key.
        constexpr int VB = 8;
        #pragma unroll 1
        for (int k0 = 0; k0 < gend; k0 += VB) {
            uint2 vw[VB];
            #pragma unroll
            for (int b = 0; b < VB; b++) {
                const int jj = g0 + k0 + b;
                vw[b] = make_uint2(0u, 0u);
                if (k0 + b < gend) {
                    const int vs = bt == nullptr ? jj : oe_slot_q(bt, block_size, jj);
                    const unsigned short* vr = vc + (size_t)vs * kv_dim + (size_t)kvh * HD + lane * EPL;
                    if (EPL == 2) vw[b].x = __ldg((const unsigned int*)vr);
                    else vw[b] = __ldg((const uint2*)vr);
                }
            }
            #pragma unroll
            for (int b = 0; b < VB; b++) {
                float v[EPL];
                v[0] = f16_to_f32_q8((unsigned short)(vw[b].x & 0xFFFFu));
                v[1] = f16_to_f32_q8((unsigned short)(vw[b].x >> 16));
                if (EPL == 4) {
                    v[2 % EPL] = f16_to_f32_q8((unsigned short)(vw[b].y & 0xFFFFu));
                    v[3 % EPL] = f16_to_f32_q8((unsigned short)(vw[b].y >> 16));
                }
                // Lanes past gend hold p = 0, so a padded slot adds nothing.
                #pragma unroll
                for (int h = 0; h < 8; h++) {
                    if (h < G) {
                        const float pk = __shfl_sync(0xffffffffu, p[h], (k0 + b) & 31);
                        #pragma unroll
                        for (int e = 0; e < EPL; e++) o[h][e] += pk * v[e];
                    }
                }
            }
        }
    }
    // Merge the warps' online-softmax states per head.
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 8; h++) { wm[warp][h] = m[h]; wl[warp][h] = l[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 8; h++)
        #pragma unroll
        for (int e = 0; e < EPL; e++) wo[warp][h][lane * EPL + e] = o[h][e];
    __syncthreads();
    for (int i = tid; i < G * HD; i += NW * 32) {
        const int h = i / HD, d = i % HD;
        float M = -1e30f;
        #pragma unroll
        for (int w = 0; w < NW; w++) M = fmaxf(M, wm[w][h]);
        float L = 0.0f, Ov = 0.0f;
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            const float f = __expf(wm[w][h] - M);
            L += f * wl[w][h]; Ov += f * wo[w][h][d];
        }
        const size_t row = (size_t)seq * num_heads + kvh * G + h;
        if (nsplit == 1) {
            out[row * HD + d] = L > 0.0f ? Ov / L : 0.0f;
        } else {
            float* pp = part + (row * nsplit + split) * (HD + 2);
            if (d == 0) { pp[0] = M; pp[1] = L; }
            pp[2 + d] = Ov;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) attn_decode_gqa_f16_d64(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ kc, const unsigned short* __restrict__ vc,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    int block_size, int max_blocks_per_seq, int num_heads, int num_kv_heads, float scale, float* __restrict__ part
) { attn_gqa_body<64>(out, q, kc, vc, pos_buf, block_table, block_size, max_blocks_per_seq, num_heads, num_kv_heads, scale, part); }
extern "C" __global__ void __launch_bounds__(128) attn_decode_gqa_f16_d128(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ kc, const unsigned short* __restrict__ vc,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    int block_size, int max_blocks_per_seq, int num_heads, int num_kv_heads, float scale, float* __restrict__ part
) { attn_gqa_body<128>(out, q, kc, vc, pos_buf, block_table, block_size, max_blocks_per_seq, num_heads, num_kv_heads, scale, part); }

extern "C" __global__ void flash_attn_decode_f16kv_v3(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned short* __restrict__ k, const unsigned short* __restrict__ v,
    const int* __restrict__ pos_buf, const int* __restrict__ block_table,
    const int block_size, const int max_blocks_per_seq,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    float* __restrict__ part, const float softcap, const int window
) {
    const unsigned char* kb = (const unsigned char*)k;
    const unsigned char* vb = (const unsigned char*)v;
    #define F16V3(E) flash_decode_q4kv_v2_body<E>(out, q, kb, nullptr, vb, nullptr, pos_buf, block_table, \
        block_size, max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, false, 0, false, part, true, \
        softcap, window)
    if (head_dim == 64) F16V3(2);
    else if (head_dim == 128) F16V3(4);
    else if (head_dim == 256) F16V3(8);
    #undef F16V3
}

// grid (num_heads, ceil(n_cols / TQ)), 256 threads, TQ = 4 for head_dim 256
// else 8; smem = (TQ*hd + 8*32*TQ + 2*8*TQ + hd + 8*TQ*hd) floats.
// head_dim must be 64, 128 or 256.
extern "C" __global__ void flash_attn_prefill_qkv(
    float* __restrict__ out, const float* __restrict__ q,
    const unsigned char* __restrict__ k_q, const unsigned short* __restrict__ k_s,
    const unsigned char* __restrict__ v_q, const unsigned short* __restrict__ v_s,
    const int* __restrict__ pos, const int* __restrict__ block_table, const int block_size,
    const int num_heads, const int num_kv_heads, const int head_dim, const float scale,
    const int k8, const int v8, const int kivi_res_off, const int n_cols
) {
    #define PQ(E, T) prefill_qkv_body<E, T>(out, q, k_q, k_s, v_q, v_s, pos, block_table, block_size, \
        num_heads, num_kv_heads, head_dim, scale, k8 != 0, v8 != 0, kivi_res_off, n_cols)
    if (head_dim == 64) PQ(2, 8);
    else if (head_dim == 128) PQ(4, 8);
    else if (head_dim == 256) PQ(8, 4);
    #undef PQ
}

// Undo the int4-V Hadamard rotation on `rows` attention outputs in place
// (one block per row; after the tensor-core prefill attention).
extern "C" __global__ void kvrot_inverse_rows(float* __restrict__ x, const int head_dim) {
    __shared__ float r[KVROT_MAX];
    float* row = x + (size_t)blockIdx.x * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) r[d] = row[d];
    __syncthreads();
    kvrot_inverse(r, head_dim);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) row[d] = r[d];
}

extern "C" __global__ void attn_split_combine_q(
    float* __restrict__ out, const float* __restrict__ part,
    const int n_split, const int head_dim, const int rot
) {
    const int bh = blockIdx.x;
    const float* p = part + (size_t)bh * n_split * (head_dim + 2);
    __shared__ float x[512];
    float M = -1e30f;
    for (int s = 0; s < n_split; s++) M = fmaxf(M, p[s * (head_dim + 2)]);
    float den = 0.0f;
    for (int s = 0; s < n_split; s++) den += expf(p[s * (head_dim + 2)] - M) * p[s * (head_dim + 2) + 1];
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    float sx[16];
    int k = 0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x, k++) {
        float num = 0.0f;
        for (int s = 0; s < n_split; s++) num += expf(p[s * (head_dim + 2)] - M) * p[s * (head_dim + 2) + 2 + d];
        sx[k] = num * inv;
    }
    if (rot && KVROT && kvrot_ok(head_dim)) {   // V was stored rotated
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) x[d] = sx[(d - threadIdx.x) / blockDim.x];
        __syncthreads();
        kvrot_inverse(x, head_dim);
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out[(size_t)bh * head_dim + d] = x[d];
        return;
    }
    k = 0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x, k++) out[(size_t)bh * head_dim + d] = sx[k];
}
"#;

/// Flash-decode attention reading f16 K/V cache (dequantize inline).
/// Same algorithm as `flash_attn_decode_pos_f32` but K and V are
/// `unsigned short` (f16 bits). Dequant cost is ~1 PTX instruction per
/// element, hides behind the existing memory read.
#[cfg(feature = "cuda")]
pub const GRAPH_ATTN_DECODE_F16_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

__device__ __forceinline__ float f16_to_f32_kv(unsigned short h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

extern "C" __global__ void flash_attn_decode_pos_f16kv(
    float*                __restrict__ out,
    const float*          __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int*            __restrict__ pos_buf,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale
) {
    const int kv_len = pos_buf[0] + 1;
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m    = Q_smem + head_dim;
    float* s_l    = s_m + num_warps;
    float* s_O    = s_l + num_warps;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_seq_stride = num_kv_heads * head_dim;
    const int kv_base = (size_t)batch_idx * kv_len * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    float m_w = -1e30f, l_w = 0.0f;
    // Runtime-bounded init keeps o_w in local memory consistently with the
    // variable-`slot`-indexed accumulation/write-back (see flash_attn_decode_f32:
    // unrolled constant-index init would alias to registers and leak uninitialized
    // local memory into s_O for idle warps when kv_len < num_warps).
    float o_w[8];
    {
        const int n_slots = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
        for (int s = 0; s < n_slots; s++) o_w[s] = 0.0f;
    }

    for (int j = warp_id; j < kv_len; j += num_warps) {
        const unsigned short* k_j = k + kv_base + (size_t)j * kv_seq_stride;
        float partial = 0.0f;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE)
            partial += Q_smem[d] * f16_to_f32_kv(__ldg(&k_j[d]));
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);
        float s_j = __shfl_sync(0xffffffff, partial, 0) * scale;

        float m_new = fmaxf(m_w, s_j);
        float alpha = expf(m_w - m_new);
        float p_j   = expf(s_j - m_new);
        l_w = alpha * l_w + p_j;

        const unsigned short* v_j = v + kv_base + (size_t)j * kv_seq_stride;
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            o_w[slot] = alpha * o_w[slot] + p_j * f16_to_f32_kv(__ldg(&v_j[d]));
            slot++;
        }
        m_w = m_new;
    }

    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    {
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            s_O[warp_id * head_dim + d] = o_w[slot];
            slot++;
        }
    }
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++)
            num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
}

// ── v2: lane-parallel positions ────────────────────────────────────────────
//
// Same math, inverted parallelism. The kernel above assigns one KV position
// per WARP per iteration: the dot product is spread across 32 lanes, so every
// single position pays a 5-shfl reduction chain plus two expf, serially. At
// decode kv_len (tens to hundreds) with tiny per-position work, nsys showed
// it at 11 us median / 11.4% of decode GPU time while touching ~33 KB — pure
// dependent-chain latency, not bandwidth.
//
// Here each LANE owns one position, so a warp retires 32 positions per
// iteration with ONE max-reduce, ONE sum-reduce, and 32 expf running in
// parallel. Layout consequences, both favorable on this cache:
//   - dot: lane j reads K[j][0..head_dim) serially. One K row is
//     head_dim*2 B (128 B at head_dim=64) = one cache line per lane; after
//     the d=0 touch the rest is L1.
//   - accumulate: p_j is broadcast lane-to-lane via __shfl_sync (no smem),
//     and V[j][d] is read with lanes spanning d — fully coalesced.
//
// Cross-warp combine, smem layout, and the launch signature are IDENTICAL to
// the kernel above, so the host side swaps only the function name
// (INFERNIX_NO_FA_V2=1 restores v1 for A/B).
// Shared body for the contiguous and paged f16 decode kernels.
//
// `block_table == nullptr` selects the contiguous layout and reproduces the
// original addressing exactly; non-null selects PagedAttention, where logical
// position j maps to
//     slot(j) = block_table[j / block_size] * block_size + (j % block_size)
// and the sequence offset is carried by the table rather than by batch_idx.
//
// One body with two entry points rather than two kernels: this file already
// contains a `flash_attn_decode_paged_f32` that was written as a separate copy,
// is referenced nowhere, and has since drifted to a different flash structure
// and the wrong KV dtype. Sharing the body is what stops that recurring.

// Split-K decode ("flash-decoding"). gridDim.y > 1 splits a sequence's
// positions into contiguous slices, one per blockIdx.y, so long contexts use
// every SM instead of one block per head. Slices are whole 256-position
// iterations, so a short context still lands in slice 0 only. Each slice
// writes (max, denominator, unnormalized output) to `part`, and
// attn_split_combine merges them. Ranges come from pos_buf on the device, so
// a captured graph stays valid as the sequence grows.
__device__ __forceinline__ void attn_split_range(int kv_len, int& jb, int& je) {
    const int ns = gridDim.y;
    if (ns == 1) { jb = 0; je = kv_len; return; }
    int chunk = (kv_len + ns - 1) / ns;
    chunk = ((chunk + 255) >> 8) << 8;
    jb = min(kv_len, (int)blockIdx.y * chunk);
    je = min(kv_len, jb + chunk);
}
__device__ __forceinline__ bool attn_split_store(float* part, const float* s_m, const float* s_l,
        const float* s_O, int bh, int head_dim, int num_warps) {
    if (gridDim.y == 1) return false;
    float gm = -1e30f;
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float* pp = part + ((size_t)bh * gridDim.y + blockIdx.y) * (head_dim + 2);
    if (threadIdx.x == 0) { pp[0] = gm; pp[1] = gden; }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float num = 0.0f;
        for (int w = 0; w < num_warps; w++) num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        pp[2 + d] = num;
    }
    return true;
}

// Logical position -> pool slot; -1 when the position's block was evicted
// (OpusEdge KV eviction writes -1 into the block table).
__device__ __forceinline__ int oe_slot_h(const int* bt, int bs, int j) {
    const int b = bt[j / bs];
    return b < 0 ? -1 : b * bs + (j % bs);
}
__device__ __forceinline__ void flash_decode_f16kv_body(
    float*                __restrict__ out,
    const float*          __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int*            __restrict__ pos_buf,
    const int*            __restrict__ block_table,
    const int block_size,
    const int max_blocks_per_seq,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,
    float* __restrict__ score_buf,
    float* __restrict__ mass_acc,
    const unsigned char* __restrict__ gkq,
    const float*         __restrict__ gks,
    const unsigned char* __restrict__ gvq,
    const float*         __restrict__ gvs
,
    float* __restrict__ part
) {
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    // OpusEdge attention mass (heavy-hitter signal): when `mass_acc` is set,
    // each position's softmax probability is added to mass_acc[pos], summed
    // over heads and layers. `score_buf` holds this head's raw logits between
    // the two passes. Only the paged entry point passes them.
    const int oe_max_len = max_blocks_per_seq * block_size;
    const int head_idx  = bh % num_heads;
    // Per-sequence length. Batched decode runs S sequences at DIFFERENT
    // positions in one launch, so the length has to be read per sequence — a
    // single kv_len is what forces one-request-at-a-time. The contiguous entry
    // point launches with grid = num_heads, so batch_idx is 0 and this is
    // exactly the old pos_buf[0].
    const int kv_len = pos_buf[batch_idx] + 1;
    int jb, je; attn_split_range(kv_len, jb, je);
    // Each sequence owns a row of the block table.
    const int* seq_block_table = (block_table == nullptr)
        ? nullptr : block_table + (size_t)batch_idx * max_blocks_per_seq;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m    = Q_smem + head_dim;
    float* s_l    = s_m + num_warps;
    float* s_O    = s_l + num_warps;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_seq_stride = num_kv_heads * head_dim;
    // Paged: the block table already encodes where this sequence's KV lives, so
    // the batch term drops out and only the head offset remains.
    const size_t kv_base = (block_table == nullptr)
        ? ((size_t)batch_idx * (size_t)kv_len * kv_seq_stride
           + (size_t)kv_head_idx * head_dim)
        : ((size_t)kv_head_idx * head_dim);

    float m_w = -1e30f, l_w = 0.0f;
    // Slots this lane actually writes. The scalar paths below advance `slot`
    // by 1 per element -> ceil(head_dim/32). The uint fast paths advance it by
    // 2 per uint (2 halves), and a lane walks d2 = lane + 32*s, so it touches
    // 2*ceil(head_dim/64) slots. Those differ exactly when head_dim/32 is odd
    // (16, 32, 96, 160, 224): at head_dim=16 the old ceil(h/32)=1 bound left
    // o_w[1] un-initialised and skipped the alpha rescale, so o_w[1]
    // accumulated raw p_j on top of garbage and the write-back shipped it to
    // every odd output component — silent garbage attention for any head_dim
    // that is not a multiple of 64. 2*ceil(h/64) >= ceil(h/32) for all h, so
    // this bound covers both layouts. Runtime-bounded (not #pragma unroll):
    // same local-memory-consistency reasoning as v1. Sized 16 so the bound
    // stays in range up to head_dim=512 (it is forced into local memory by the
    // variable-slot indexing, so the extra elements cost 32 B of stack, not
    // registers).
    float o_w[16];
    const int n_slots = 2 * ((head_dim + 63) / 64);
    for (int s = 0; s < n_slots; s++) o_w[s] = 0.0f;

    // Warp-strided position map: warp w, lane l, iter it handles
    //   j = w + num_warps*(32*it + l)
    // Complete partition of [0, kv_len). Unlike a contiguous 32-tile per
    // warp, ALL warps have work from kv_len >= num_warps — critical at
    // short contexts where a tile map leaves 6-7 of 8 warps idle.
    for (int j0 = jb + warp_id; j0 < je; j0 += num_warps * WARP_SIZE) {
        const int my_j = j0 + num_warps * lane_id;

        // Per-lane dot: full Q.K for ONE position. K row read is this
        // lane's own contiguous line; Q_smem[d] is a broadcast (no bank
        // conflicts). Fast path: uint4 loads (8 halves each) + dual
        // accumulators to break the serial FMA chain. head_dim % 8 == 0
        // guarantees 16-byte row alignment (rows are head_dim-multiples
        // from a cudaMalloc base). Warp-uniform branch: head_dim is a
        // kernel arg, so no divergence.
        float s_j = -1e30f;
        const int k_slot = (my_j >= je) ? -1
            : (block_table == nullptr) ? my_j : oe_slot_h(seq_block_table, block_size, my_j);
        // OpusEdge ghost tier: a table entry <= -2 is an int4 ghost slot
        // (block size 1). Keys: per-channel scale/min per 32-token group.
        const int k_ent = (gkq == nullptr || my_j >= je) ? 0 : seq_block_table[my_j];
        if (k_slot < 0 && k_ent <= -2) {
            const int g = -(k_ent + 2);
            const unsigned char* qr = gkq + (size_t)g * (kv_seq_stride / 2) + kv_head_idx * (head_dim / 2);
            const float* sc = gks + ((size_t)(g >> 5) * kv_seq_stride + kv_head_idx * head_dim) * 2;
            float acc = 0.0f;
            for (int d = 0; d < head_dim; d += 2) {
                const unsigned char b = qr[d >> 1];
                acc += Q_smem[d]     * ((float)(b & 15) * sc[2 * d]     + sc[2 * d + 1]);
                acc += Q_smem[d + 1] * ((float)(b >> 4) * sc[2 * d + 2] + sc[2 * d + 3]);
            }
            s_j = acc * scale;
        }
        if (k_slot >= 0) {
            const unsigned short* k_j = k + kv_base + (size_t)k_slot * kv_seq_stride;
            float acc = 0.0f;
            if ((head_dim & 7) == 0) {
                const uint4* k4 = reinterpret_cast<const uint4*>(k_j);
                float acc1 = 0.0f;
                const int n4 = head_dim >> 3;
                for (int i = 0; i < n4; i++) {
                    const uint4 kk = __ldg(&k4[i]);
                    const int d = i << 3;
                    acc  += Q_smem[d+0] * f16_to_f32_kv((unsigned short)(kk.x & 0xffff));
                    acc1 += Q_smem[d+1] * f16_to_f32_kv((unsigned short)(kk.x >> 16));
                    acc  += Q_smem[d+2] * f16_to_f32_kv((unsigned short)(kk.y & 0xffff));
                    acc1 += Q_smem[d+3] * f16_to_f32_kv((unsigned short)(kk.y >> 16));
                    acc  += Q_smem[d+4] * f16_to_f32_kv((unsigned short)(kk.z & 0xffff));
                    acc1 += Q_smem[d+5] * f16_to_f32_kv((unsigned short)(kk.z >> 16));
                    acc  += Q_smem[d+6] * f16_to_f32_kv((unsigned short)(kk.w & 0xffff));
                    acc1 += Q_smem[d+7] * f16_to_f32_kv((unsigned short)(kk.w >> 16));
                }
                acc += acc1;
            } else {
                for (int d = 0; d < head_dim; d++)
                    acc += Q_smem[d] * f16_to_f32_kv(__ldg(&k_j[d]));
            }
            s_j = acc * scale;
        }
        if (mass_acc != nullptr && my_j < kv_len)
            score_buf[(size_t)bh * oe_max_len + my_j] = s_j;

        // One online-softmax step for all 32 positions at once.
        float bmax = s_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, off));
        const float m_new = fmaxf(m_w, bmax);
        const float p_j   = expf(s_j - m_new);       // 0 for masked lanes
        float psum = p_j;
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            psum += __shfl_xor_sync(0xffffffff, psum, off);
        const float alpha = expf(m_w - m_new);
        l_w = alpha * l_w + psum;
        for (int s = 0; s < n_slots; s++) o_w[s] *= alpha;
        m_w = m_new;

        // V accumulate: broadcast each lane's p_j, read V[j][d] with lanes
        // spanning d (coalesced). Warp-uniform bound on the kv_len tail:
        // lane jj's position j0 + num_warps*jj is valid iff < kv_len.
        const int jn = min(WARP_SIZE, (je - j0 + num_warps - 1) / num_warps);
        if ((head_dim & 7) == 0) {
            // uint loads: 2 halves per load, lanes span uint index d2.
            // Slot layout: slot 2s   <-> d = 2*(lane + 32s)
            //              slot 2s+1 <-> d = 2*(lane + 32s) + 1
            const int hd2 = head_dim >> 1;
            for (int jj = 0; jj < jn; jj++) {
                const float pj = __shfl_sync(0xffffffff, p_j, jj);
                const int v_j_log = j0 + num_warps * jj;
                const int v_slot = (block_table == nullptr) ? v_j_log
                    : oe_slot_h(seq_block_table, block_size, v_j_log);
                if (v_slot < 0) {
                    const int ent = (gvq == nullptr) ? -1 : seq_block_table[v_j_log];
                    if (ent <= -2) {   // ghost V: per-token scale/min per 32 channels
                        const int g = -(ent + 2);
                        const unsigned char* qr = gvq + (size_t)g * (kv_seq_stride / 2) + kv_head_idx * (head_dim / 2);
                        const float* sc = gvs + (size_t)g * (kv_seq_stride / 16);
                        int slot = 0;
                        for (int d2 = lane_id; d2 < hd2; d2 += WARP_SIZE) {
                            const unsigned char b = qr[d2];
                            const float* s2 = sc + ((kv_head_idx * head_dim + 2 * d2) >> 5) * 2;
                            o_w[slot]     += pj * ((float)(b & 15) * s2[0] + s2[1]);
                            o_w[slot + 1] += pj * ((float)(b >> 4) * s2[0] + s2[1]);
                            slot += 2;
                        }
                    }
                    continue;   // evicted (or ghost, done above)
                }
                const unsigned int* v_j2 = reinterpret_cast<const unsigned int*>(
                    v + kv_base + (size_t)v_slot * kv_seq_stride);
                int slot = 0;
                for (int d2 = lane_id; d2 < hd2; d2 += WARP_SIZE) {
                    const unsigned int vv = __ldg(&v_j2[d2]);
                    o_w[slot]     += pj * f16_to_f32_kv((unsigned short)(vv & 0xffff));
                    o_w[slot + 1] += pj * f16_to_f32_kv((unsigned short)(vv >> 16));
                    slot += 2;
                }
            }
        } else {
            for (int jj = 0; jj < jn; jj++) {
                const float pj = __shfl_sync(0xffffffff, p_j, jj);
                const int v_j_log = j0 + num_warps * jj;
                const int v_slot = (block_table == nullptr) ? v_j_log
                    : oe_slot_h(seq_block_table, block_size, v_j_log);
                if (v_slot < 0) {
                    const int ent = (gvq == nullptr) ? -1 : seq_block_table[v_j_log];
                    if (ent <= -2) {
                        const int g = -(ent + 2);
                        const unsigned char* qr = gvq + (size_t)g * (kv_seq_stride / 2) + kv_head_idx * (head_dim / 2);
                        const float* sc = gvs + (size_t)g * (kv_seq_stride / 16);
                        int slot = 0;
                        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
                            const unsigned char b = qr[d >> 1];
                            const float* s2 = sc + ((kv_head_idx * head_dim + d) >> 5) * 2;
                            o_w[slot] += pj * ((float)((d & 1) ? (b >> 4) : (b & 15)) * s2[0] + s2[1]);
                            slot++;
                        }
                    }
                    continue;
                }
                const unsigned short* v_j = v + kv_base + (size_t)v_slot * kv_seq_stride;
                int slot = 0;
                for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
                    o_w[slot] += pj * f16_to_f32_kv(__ldg(&v_j[d]));
                    slot++;
                }
            }
        }
    }

    // Cross-warp combine — identical to v1, but the s_O scatter must match
    // whichever o_w slot layout the V loop used.
    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    if ((head_dim & 7) == 0) {
        const int hd2 = head_dim >> 1;
        int slot = 0;
        for (int d2 = lane_id; d2 < hd2; d2 += WARP_SIZE) {
            s_O[warp_id * head_dim + 2 * d2]     = o_w[slot];
            s_O[warp_id * head_dim + 2 * d2 + 1] = o_w[slot + 1];
            slot += 2;
        }
    } else {
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            s_O[warp_id * head_dim + d] = o_w[slot];
            slot++;
        }
    }
    __syncthreads();

    if (attn_split_store(part, s_m, s_l, s_O, bh, head_dim, num_warps)) return;
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++)
            num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
    if (mass_acc != nullptr) {
        for (int j = tid; j < kv_len; j += NUM_THREADS) {
            const float s = score_buf[(size_t)bh * oe_max_len + j];
            if (s > -1e29f)
                atomicAdd(&mass_acc[(size_t)batch_idx * oe_max_len + j], expf(s - gm) * inv);
        }
    }
}

// Contiguous entry point. Signature unchanged, so every existing call site is
// untouched and this stays bit-identical to the pre-paging kernel.
extern "C" __global__ void flash_attn_decode_pos_f16kv_v2(
    float*                __restrict__ out,
    const float*          __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int*            __restrict__ pos_buf,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale
,
    float* __restrict__ part
) {
    flash_decode_f16kv_body(out, q, k, v, pos_buf, nullptr, 0, 0,
                            num_heads, num_kv_heads, head_dim, scale, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, part);
}

// PagedAttention entry point (vLLM). `k_pool`/`v_pool` are the block pool;
// `block_table` maps this sequence's logical block index to a physical block id.
extern "C" __global__ void flash_attn_decode_paged_f16kv(
    float*                __restrict__ out,
    const float*          __restrict__ q,
    const unsigned short* __restrict__ k_pool,
    const unsigned short* __restrict__ v_pool,
    const int*            __restrict__ pos_buf,
    const int*            __restrict__ block_table,
    const int block_size,
    const int max_blocks_per_seq,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale,
    float* __restrict__ score_buf,
    float* __restrict__ mass_acc,
    const unsigned char* __restrict__ gkq,
    const float*         __restrict__ gks,
    const unsigned char* __restrict__ gvq,
    const float*         __restrict__ gvs
,
    float* __restrict__ part
) {
    flash_decode_f16kv_body(out, q, k_pool, v_pool, pos_buf, block_table,
                            block_size, max_blocks_per_seq,
                            num_heads, num_kv_heads, head_dim, scale, score_buf, mass_acc,
                            gkq, gks, gvq, gvs, part);
}

extern "C" __global__ void attn_split_combine_f16(
    float* __restrict__ out, const float* __restrict__ part,
    const int n_split, const int head_dim, const int rot
) {
    const int bh = blockIdx.x;
    const float* p = part + (size_t)bh * n_split * (head_dim + 2);
    __shared__ float x[512];
    float M = -1e30f;
    for (int s = 0; s < n_split; s++) M = fmaxf(M, p[s * (head_dim + 2)]);
    float den = 0.0f;
    for (int s = 0; s < n_split; s++) den += expf(p[s * (head_dim + 2)] - M) * p[s * (head_dim + 2) + 1];
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    float sx[16];
    int k = 0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x, k++) {
        float num = 0.0f;
        for (int s = 0; s < n_split; s++) num += expf(p[s * (head_dim + 2)] - M) * p[s * (head_dim + 2) + 2 + d];
        sx[k] = num * inv;
    }
    k = 0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x, k++) out[(size_t)bh * head_dim + d] = sx[k];
}
"#;

/// Fused RoPE + KV Cache Store — applies RoPE to K in-place, then stores to cache.
/// Eliminates 1 kernel launch per layer (RoPE_K + store_K → 1 fused kernel).
/// Graph-compatible: reads pos from pos_buf, uses freq_base as kernel arg.
/// Grid: (ceil(num_heads * head_dim/2 / 256), 1, 1), Block: (256, 1, 1)
#[cfg(feature = "cuda")]
pub const FUSED_ROPE_STORE_KERNEL: &str = r#"
extern "C" __global__ void rope_and_store_cache_f32(
    float* __restrict__ cache,
    const float* __restrict__ src,
    const int* __restrict__ pos_buf,
    int num_heads, int head_dim, int kv_dim,
    float freq_base
) {
    int half_dim = head_dim / 2;
    int total = num_heads * half_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = idx % half_dim;
    int head_idx = idx / half_dim;
    int pos = pos_buf[0];

    float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    float theta = (float)pos * powf(theta_scale, (float)d);
    float cos_val, sin_val;
    sincosf(theta, &sin_val, &cos_val);

    int base = head_idx * head_dim + d;
    float x0 = src[base];
    float x1 = src[base + half_dim];
    float r0 = x0 * cos_val - x1 * sin_val;
    float r1 = x0 * sin_val + x1 * cos_val;

    int offset = pos * kv_dim;
    cache[offset + base] = r0;
    cache[offset + base + half_dim] = r1;
}
"#;



/// Fused Residual Add + RMSNorm — single kernel does both in one pass over hidden_dim.
/// Replaces 2 kernel launches (add_f32 + rms_norm_f32) with 1.
/// Grid: (1, 1, 1), Block: (256, 1, 1)
#[cfg(feature = "cuda")]
pub const FUSED_RESIDUAL_RMSNORM_KERNEL: &str = r#"
extern "C" __global__ void fused_residual_rmsnorm(
    float* __restrict__ output,
    float* __restrict__ hidden,
    const float* __restrict__ residual,
    const float* __restrict__ norm_weight,
    int hidden_dim, float eps
) {
    int tid = threadIdx.x;

    // Step 1: Residual add (hidden += residual)
    for (int d = tid; d < hidden_dim; d += blockDim.x)
        hidden[d] += residual[d];
    __syncthreads();

    // Step 2: RMSNorm(hidden) -> output
    float ss = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x)
        ss += hidden[d] * hidden[d];
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);
    __shared__ float shared_ss[32];
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();
    float rms = rsqrtf(shared_ss[0] / (float)hidden_dim + eps);
    for (int d = tid; d < hidden_dim; d += blockDim.x)
        output[d] = hidden[d] * rms * norm_weight[d];
}

// Rows-batched form of the above: one block per row, grid=(n_rows,1,1).
//
// The batched prefill (forward_prefill_chunk) keeps its activations column-major
// and contiguous, so row c is exactly [c*hidden_dim, (c+1)*hidden_dim). Offsetting
// the three row-varying pointers by blockIdx.x therefore covers the whole chunk in
// one launch instead of one launch per column. norm_weight is shared by every row
// and is NOT offset.
//
// Math is identical to the single-row kernel above, including the reduction shape,
// so a chunk of n rows produces the same values the n separate launches did.
extern "C" __global__ void fused_residual_rmsnorm_rows(
    float* __restrict__ output,
    float* __restrict__ hidden,
    const float* __restrict__ residual,
    const float* __restrict__ norm_weight,
    int hidden_dim, float eps
) {
    const long long row_off = (long long)blockIdx.x * (long long)hidden_dim;
    float* __restrict__ h = hidden + row_off;
    const float* __restrict__ r = residual + row_off;
    float* __restrict__ o = output + row_off;

    int tid = threadIdx.x;

    for (int d = tid; d < hidden_dim; d += blockDim.x)
        h[d] += r[d];
    __syncthreads();

    float ss = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x)
        ss += h[d] * h[d];
    for (int offset = 16; offset > 0; offset >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, offset);
    __shared__ float shared_ss[32];
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    if (lane_id == 0) shared_ss[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        ss = (lane_id < (blockDim.x + 31) / 32) ? shared_ss[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            ss += __shfl_down_sync(0xffffffff, ss, offset);
        if (lane_id == 0) shared_ss[0] = ss;
    }
    __syncthreads();
    float rms = rsqrtf(shared_ss[0] / (float)hidden_dim + eps);
    for (int d = tid; d < hidden_dim; d += blockDim.x)
        o[d] = h[d] * rms * norm_weight[d];
}
"#;

/// Fused SiLU+Mul — single kernel: output = silu(gate) * up.
/// Replaces the 2-step silu_f32 + mul_f32 with a single launch.
#[cfg(feature = "cuda")]
pub const FUSED_SILU_MUL_KERNEL: &str = r#"
extern "C" __global__ void fused_silu_mul_f32(
    float* __restrict__ output,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    float u = up[idx];
    output[idx] = (g / (1.0f + expf(-g))) * u;
}
"#;

/// **Qwen 3.5 Gated DeltaNet small in-place activations** — two micro-kernels
/// used inside the LinearGdn layer dispatcher per qwen35moe.cpp:387-398.
///
/// `sigmoid_inplace_f32` is the standard logistic: `x = 1 / (1 + exp(-x))`.
/// Used at qwen35moe.cpp:387 (`beta = sigmoid(beta_raw)`).
///
/// `softplus_inplace_f32` is the smooth ReLU: `x = log(1 + exp(x))`. Used at
/// qwen35moe.cpp:395 (`alpha_softplus = softplus(alpha + ssm_dt)`). Numerically
/// stable for large x via the `x > 20 ? x : log1p(exp(x))` shortcut.
///
/// Independent reimplementation. No source copied.
#[cfg(feature = "cuda")]
pub const QWEN35_ELEMENTWISE_KERNEL: &str = r#"
extern "C" __global__ void sigmoid_inplace_f32(
    float* __restrict__ buf, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    // Standard logistic sigmoid; tolerant of large negative x via expf.
    buf[idx] = 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void softplus_inplace_f32(
    float* __restrict__ buf, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    // Numerical stability: for large x, softplus(x) ≈ x so skip exp.
    // log1pf is exp-free path log(1+y) which is accurate when y is small.
    buf[idx] = (x > 20.0f) ? x : log1pf(expf(x));
}

// Bias-add then softplus, both in place. Used at qwen35moe.cpp:394-395:
//   alpha_biased   = alpha + ssm_dt_bias
//   alpha_softplus = softplus(alpha_biased)
// One launch instead of two saves a kernel-launch round trip on the
// per-token decode path.
extern "C" __global__ void add_bias_softplus_inplace_f32(
    float* __restrict__ buf,           // [n] read+write
    const float* __restrict__ bias,    // [n] add-in
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx] + bias[idx];
    buf[idx] = (x > 20.0f) ? x : log1pf(expf(x));
}

// Plain SiLU in place: buf[i] = x * sigmoid(x). Used after the Gated DeltaNet
// conv1d (delta-net-base.cpp:421 `ggml_silu(conv_output)`) — a standalone SiLU,
// NOT the gated silu*up fusion. Also used elsewhere a raw SiLU is needed.
extern "C" __global__ void silu_inplace_f32(
    float* __restrict__ buf, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    buf[idx] = x / (1.0f + expf(-x));
}

// Both Gated-DeltaNet gates for N packed token columns, in ONE launch:
//   beta[c*nv + h] = sigmoid(beta_raw[c*nv + h])
//   g[c*nv + h]    = softplus(alpha[c*nv + h] + dt_bias[h]) * ssm_a[h]
//
// `dt_bias` and `ssm_a` are per-HEAD vectors of length nv, shared by every
// column, so the index into them is `idx % nv`. That is exactly why the
// single-token kernels above cannot simply be called with n = N*nv: they read
// `bias[idx]` / `other[idx]` and would run off the end of a length-nv vector
// for every column past the first.
//
// The batched prefill calls this once per layer instead of five times per
// token per layer (two device-to-device copies plus sigmoid, add-bias-softplus
// and multiply), which on a 24-recurrent-layer model is the largest single
// source of launch overhead in the serial section.
extern "C" __global__ void gdn_gates_batch_f32(
    float* __restrict__ beta,          // [total] read+write, raw -> sigmoid
    float* __restrict__ g,             // [total] read+write, raw -> gate
    const float* __restrict__ dt_bias, // [nv] per-head
    const float* __restrict__ ssm_a,   // [nv] per-head, already -exp(A_log)
    int nv, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int h = idx % nv;
    beta[idx] = 1.0f / (1.0f + expf(-beta[idx]));
    float x = g[idx] + dt_bias[h];
    g[idx] = ((x > 20.0f) ? x : log1pf(expf(x))) * ssm_a[h];
}

// buf[i] *= sigmoid(gate[0]) — the shared-expert scalar gate, entirely on device.
//
// This replaces a cuStreamSynchronize + 4-byte device-to-host read + host expf
// per MoE layer per token. On a 40-layer model that is 40 full pipeline stalls
// per token: the GPU drains, the CPU reads one float, computes a sigmoid, and
// the GPU refills. Prefilling 1814 tokens meant ~72,000 of them, and it is why
// prefill on the routed-MoE 35B ran at decode speed with no amortization.
//
// `gate` is the raw logit still in device memory; the sigmoid happens here.
extern "C" __global__ void sigmoid_scale_inplace_f32(
    float* __restrict__ buf, const float* __restrict__ gate, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float s = 1.0f / (1.0f + expf(-gate[0]));
    buf[idx] *= s;
}

// Element-wise in-place multiply: buf[i] *= other[i]. Used at qwen35moe.cpp:400
//   gate = softplus(alpha + ssm_dt) * ssm_a   (ssm_a == -exp(A_log), len n_v_heads)
extern "C" __global__ void mul_inplace_f32(
    float* __restrict__ buf, const float* __restrict__ other, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    buf[idx] *= other[idx];
}

// De-interleave the Qwen3.5 standard-attn fused Q+gate projection. `wq` outputs
// `head_dim*2` per head, interleaved [q_head0 | gate_head0 | q_head1 | ...]
// (qwen35moe.cpp:296-320 — Qcur view at offset 0, gate view at offset head_dim,
// both with nb1 = 2*head_dim). This splits it into two contiguous
// [head_dim, n_head] buffers so the per-head RMSNorm / RoPE / attention kernels
// (which assume a contiguous head-major layout) can consume them directly.
extern "C" __global__ void qwen35_split_qg_f32(
    const float* __restrict__ qg,   // [head_dim*2 * n_head] interleaved
    float* __restrict__ q,          // [head_dim * n_head] contiguous
    float* __restrict__ gate,       // [head_dim * n_head] contiguous
    int head_dim, int n_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = head_dim * n_head;
    if (idx >= total) return;
    int h = idx / head_dim;
    int d = idx % head_dim;
    int src = h * 2 * head_dim + d;
    q[idx]    = qg[src];
    gate[idx] = qg[src + head_dim];
}

// All columns of a [n][2*head_dim*n_head] interleaved Q+gate buffer at once.
extern "C" __global__ void qwen35_split_qg_n_f32(
    const float* __restrict__ qg, float* __restrict__ q, float* __restrict__ gate,
    int head_dim, int n_head, int n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long per = (long long)head_dim * n_head;
    if (idx >= per * n) return;
    const long long t = idx / per;
    const int r = (int)(idx % per);
    const int h = r / head_dim, d = r % head_dim;
    const long long src = t * 2 * per + (long long)h * 2 * head_dim + d;
    q[idx]    = qg[src];
    gate[idx] = qg[src + head_dim];
}
"#;

/// **Qwen3.8-Flash-Next (arch `qwen4exp`) operator kernels.**
///
/// This arch replaces every layer norm with a *hyper-connection*: the residual
/// stream is a stack of `hc` (=4) parallel `n_embd`-wide streams, and each
/// sub-block reads a mean of gated stream norms and scatters its output back
/// with a per-stream weight. Source: `llama.cpp/src/models/qwen4exp.cpp`
/// `build_hc_mix` (348-414) and `build_hc_combine` (417-447).
///
/// Also here: the per-token-layer-embedding (PLE) gate and its dilated causal
/// convolution (`build_ple`, 1472-1560).
#[cfg(feature = "cuda")]
pub const QWEN4EXP_OPS_KERNEL: &str = r#"
// Grouped RMSNorm with a per-stream gamma: one CUDA block per stream.
//   dst[c*n_embd + i] = src[c*n_embd + i] / sqrt(mean(src[c]^2) + eps) * gamma[c*n_embd + i]
// llama.cpp folds the `(1 + w)` into the gamma at conversion time, so `gamma`
// is used as-is. ggml normalises over ne0 only, i.e. within one stream.
extern "C" __global__ void hc_norm_gamma_f32(
    const float* __restrict__ src,
    const float* __restrict__ gamma,
    float* __restrict__ dst,
    int n_embd, int hc, float eps
) {
    const int c = blockIdx.x;
    if (c >= hc) return;
    __shared__ float red[256];
    const long long base = (long long)c * n_embd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = src[base + i];
        acc += v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[base + i] = src[base + i] * scale * gamma[base + i];
    }
}

// Collapse the hc gated streams into the sub-block's input, in one pass:
//   out[i] = (1/hc) * sum_c xn[c*n_embd+i] * sigmoid(gate[c*n_embd+i])
// build_hc_mix: `ggml_mul(xn, sigmoid(gate))` then the mean over the streams.
extern "C" __global__ void hc_mix_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_embd, int hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const long long o = (long long)c * n_embd + i;
        s += xn[o] * (1.0f / (1.0f + expf(-gate[o])));
    }
    out[i] = s / (float)hc;
}

// Scatter one sub-block output back into every residual stream:
//   res[c*n_embd+i] += blk[i] * 2*sigmoid(inject[c] / hc)
// The 2x centres the weight on 1, so a zero injection is a plain residual add.
// The `/hc` is part of the reference (`build_hc_combine` scales the injection
// by `1/hc` BEFORE the sigmoid and by 2 after); without it every block output
// enters the residual up to `hc` times too strongly.
extern "C" __global__ void hc_combine_f32(
    float* __restrict__ res,
    const float* __restrict__ blk,
    const float* __restrict__ inject,
    int n_embd, int hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + expf(-inject[c] / (float) hc));
        res[(long long)c * n_embd + i] += blk[i] * w;
    }
}

// ── batched (chunked-prefill) hyper-connection ops ─────────────────────────
// Same arithmetic as the three batch-1 kernels above; the token rides blockIdx.y
// so one launch covers a whole prefill chunk. `t` selects the token's slice of
// the `[n_tok][hc][n_embd]` residual block. Verified against the batch-1
// kernels by `tests/hc_batch.rs`.
extern "C" __global__ void hc_norm_gamma_batch_f32(
    const float* __restrict__ src,
    const float* __restrict__ gamma,
    float* __restrict__ dst,
    int n_tok, int n_embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    if (c >= hc || t >= n_tok) return;
    __shared__ float red[256];
    const long long base = ((long long)t * hc + c) * n_embd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = src[base + i];
        acc += v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        // `gamma` is the per-STREAM weight, shape [hc][n_embd] (10240 on
        // Flash-Next) — shared by every token but NOT by every stream. Indexing
        // it at `base+i`, which carries the token offset, ran 40 MB past the
        // tensor for every token after the first and filled the normed
        // activations with 3e38 garbage from the very first chunk.
        dst[base + i] = src[base + i] * scale * gamma[(long long)c * n_embd + i];
    }
}

extern "C" __global__ void hc_mix_batch_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_tok, int n_embd, int hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_embd || t >= n_tok) return;
    const long long tb = (long long)t * hc * n_embd;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const long long o = tb + (long long)c * n_embd + i;
        s += xn[o] * (1.0f / (1.0f + expf(-gate[o])));
    }
    out[(long long)t * n_embd + i] = s / (float)hc;
}

extern "C" __global__ void hc_combine_batch_f32(
    float* __restrict__ res,
    const float* __restrict__ blk,
    const float* __restrict__ inject,
    int n_tok, int n_embd, int hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= n_embd || t >= n_tok) return;
    const long long tb = (long long)t * hc * n_embd;
    const float b = blk[(long long)t * n_embd + i];
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + expf(-inject[(long long)t * hc + c] / (float) hc));
        res[tb + (long long)c * n_embd + i] += b * w;
    }
}

// buf[i] *= s
extern "C" __global__ void scale_inplace_f32(float* __restrict__ buf, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    buf[i] *= s;
}

// PLE per-stream gate. One block per stream:
//   s = <key_c, query_c> / sqrt(n_embd)
//   gate_c = sigmoid( sgn(s) * sqrt(max(|s|, 1e-6)) )
// build_ple: the signed square root is what the reference applies before the
// sigmoid, and ggml_sgn(0) == 0, so an exactly-zero dot maps to sigmoid(0)=0.5.
extern "C" __global__ void ple_gate_f32(
    const float* __restrict__ key,
    const float* __restrict__ query,
    float* __restrict__ out,
    int n_embd, int hc, float inv_sqrt_embd
) {
    const int c = blockIdx.x;
    if (c >= hc) return;
    __shared__ float red[256];
    const long long base = (long long)c * n_embd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        acc += key[base + i] * query[base + i];
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float s = red[0] * inv_sqrt_embd;
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        out[c] = 1.0f / (1.0f + expf(-sg * mag));
    }
}

// Broadcast the PLE value across the streams, scaled by each stream's gate:
//   out[c*n_embd+i] = value[i] * gate[c]
extern "C" __global__ void ple_vgate_f32(
    const float* __restrict__ value,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_embd, int hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float v = value[i];
    for (int c = 0; c < hc; ++c) out[(long long)c * n_embd + i] = v * gate[c];
}

// PLE dilated causal depthwise conv, one thread per channel, single token.
//   out[c] = silu( sum_k w[k*hc_dim + c] * in[t - (kern-1-k)*dilation] )
// `hist` holds the `(kern-1)*dilation` frames BEFORE the current token, one
// frame per token, oldest first; the frame at delay 0 is the current input.
// Every tap therefore reads a distinct token: delays are 0, dilation,
// 2*dilation, ... up to (kern-1)*dilation, exactly the reference's
// `ggml_view_3d(..., hist - (kern-1-k)*dil)`. The window then advances by ONE
// frame, not by `dilation`, because each decode step consumes one token.
// ggml_conv_1d_dw is unreliable for this reversed, dilated tap order, which is
// why llama.cpp writes it as a sum of shifted copies; at one token per step the
// sum is the whole kernel.
extern "C" __global__ void ple_conv_step_f32(
    float* __restrict__ out,
    float* __restrict__ hist,
    const float* __restrict__ x,
    const float* __restrict__ w,
    int hc_dim, int kern, int dilation
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    const int hist_len = (kern - 1) * dilation;
    float sum = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int d = (kern - 1 - k) * dilation;
        const float v = (d == 0) ? x[c] : hist[(long long)(hist_len - d) * hc_dim + c];
        sum += w[(long long)k * hc_dim + c] * v;
    }
    out[c] = sum / (1.0f + expf(-sum));
    for (int j = 0; j + 1 < hist_len; ++j) {
        hist[(long long)j * hc_dim + c] = hist[(long long)(j + 1) * hc_dim + c];
    }
    if (hist_len > 0) {
        hist[(long long)(hist_len - 1) * hc_dim + c] = x[c];
    }
}
"#;

/// **Fused Sigmoid+Mul** — single kernel: `output = up * sigmoid(gate)`.
/// Used by Qwen 3.5 standard-attn layers (qwen35moe.cpp:348-351):
///   `attn = attn * ggml_sigmoid(gate)`
/// where `gate` is the second half of the wq projection (per-head Q+gate
/// split, see Session E orchestration).
///
/// Sigmoid is `1 / (1 + exp(-x))`. Independent reimplementation.
#[cfg(feature = "cuda")]
pub const FUSED_SIGMOID_MUL_KERNEL: &str = r#"
extern "C" __global__ void fused_sigmoid_mul_f32(
    float* __restrict__ output,
    const float* __restrict__ up,    // the attention output
    const float* __restrict__ gate,  // the gate input (becomes sigmoid'd)
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    float u = up[idx];
    output[idx] = u * (1.0f / (1.0f + expf(-g)));
}
"#;

/// Graph-compatible decode attention — reads kv_len from GPU-side pos_buf.
/// Identical to flash_attn_decode_f32 but takes pos_buf instead of kv_len.
/// Required for CUDA graph capture (pos changes each call, must be read from GPU memory).
///
/// Flash-decoding design (Dao et al. "Flash-Decoding for long-context inference"):
/// the single block per (batch,head) was serial over all KV positions with TWO
/// __syncthreads() per position and only `head_dim` of 256 threads active in the
/// QK dot — the #1 GPU consumer. Here each of the 8 warps runs an INDEPENDENT
/// online-softmax over a strided subset of KV positions (zero block syncs inside
/// the loop, all 32 lanes busy per warp), then a single cross-warp max-rescale
/// merge combines the 8 partials. ~8× fewer serial iterations and 512→1 syncs
/// per layer at seq-len 256.
#[cfg(feature = "cuda")]
pub const GRAPH_ATTN_DECODE_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

extern "C" __global__ void flash_attn_decode_pos_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ pos_buf,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const float scale
) {
    const int kv_len = pos_buf[0] + 1;
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;   // 8 (compile-time)

    // Shared: Q row, then each warp's partial {m, l} and O accumulator.
    extern __shared__ float smem[];
    float* Q_smem = smem;                         // [head_dim]
    float* s_m    = Q_smem + head_dim;            // [num_warps]
    float* s_l    = s_m + num_warps;              // [num_warps]
    float* s_O    = s_l + num_warps;              // [num_warps * head_dim]

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_seq_stride = num_kv_heads * head_dim;
    const int kv_base = (size_t)batch_idx * kv_len * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    // Each warp owns the strided KV subset j = warp_id, warp_id+8, ... ; each
    // lane owns head-dim components d = lane_id, lane_id+32, ... (<=8 for D<=256).
    float m_w = -1e30f, l_w = 0.0f;
    // o_w holds this warp's running output for its slot-strided dims. head_dim up
    // to 256 -> ceil(256/32)=8 slots. IMPORTANT: initialize with a *runtime*-bounded
    // loop (not #pragma unroll). Unrolled constant-index init keeps o_w in registers,
    // but the variable-`slot`-indexed accumulation/write-back below forces o_w into
    // local memory -> the two storages alias differently and idle warps (kv_len <
    // num_warps) write uninitialized local memory into s_O, corrupting the combine.
    float o_w[8];
    const int n_slots = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    for (int s = 0; s < n_slots; s++) o_w[s] = 0.0f;

    for (int j = warp_id; j < kv_len; j += num_warps) {
        const float* k_j = k + kv_base + (size_t)j * kv_seq_stride;
        float partial = 0.0f;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE)
            partial += Q_smem[d] * __ldg(&k_j[d]);
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);
        float s_j = __shfl_sync(0xffffffff, partial, 0) * scale;  // dot broadcast

        float m_new = fmaxf(m_w, s_j);
        float alpha = expf(m_w - m_new);
        float p_j   = expf(s_j - m_new);
        l_w = alpha * l_w + p_j;

        const float* v_j = v + kv_base + (size_t)j * kv_seq_stride;
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            o_w[slot] = alpha * o_w[slot] + p_j * __ldg(&v_j[d]);
            slot++;
        }
        m_w = m_new;
    }

    // Publish each warp's partial to shared (m,l identical across the warp's lanes).
    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    {
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            s_O[warp_id * head_dim + d] = o_w[slot];
            slot++;
        }
    }
    __syncthreads();

    // Cross-warp combine: global max, then rescale-and-sum each warp's partial.
    // Empty warps (kv_len < num_warps) carry m=-1e30 so exp(m-gm)=0 → no effect.
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++)
            num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
}
"#;

/// **Gemma2 attention softcap** — separate PTX module so we only
/// NVRTC-compile it for models with non-zero `attn_logit_softcapping`
/// (Gemma2 family). Non-Gemma models skip this entirely.
///
/// Loaded by `kernel_dispatch::load_arch_gated` only when
/// `arch_variant.attn_softcap > 0`.
#[cfg(feature = "cuda")]
pub const GRAPH_ATTN_SOFTCAP_KERNEL: &str = r#"
#define WARP_SIZE 32
#define NUM_THREADS 256

// Gemma2 attention-logit softcap variant.
//
// Identical online-softmax layout as flash_attn_decode_pos_f32 but BEFORE
// the running-max update we apply the tanh-based softcap:
//     s = tanh(s / cap) * cap
// to the raw QK·scale score. Bounds attention logits at ±cap, preventing
// late-layer attention from blowing up on 27B-class Gemma2 where logit
// magnitudes hit triple-digits without it.
//
// Reference: llama.cpp src/models/gemma2.cpp uses ggml_scale + ggml_tanh +
// ggml_scale around the QK product (~lines 169-172 of gemma2.cpp + the
// matching block at the attention-score step). Implemented independently
// in our online-softmax structure — no source copied.
extern "C" __global__ void flash_attn_decode_pos_softcap_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int*   __restrict__ pos_buf,
    const int   num_heads,
    const int   num_kv_heads,
    const int   head_dim,
    const float scale,
    const float softcap     // Gemma2 attn_logit_softcapping (e.g. 50.0)
) {
    const int kv_len = pos_buf[0] + 1;
    const int bh        = blockIdx.x;
    const int batch_idx = bh / num_heads;
    const int head_idx  = bh % num_heads;
    const int group_size  = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / group_size;

    const int tid       = threadIdx.x;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    const int num_warps = NUM_THREADS / WARP_SIZE;

    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* s_m    = Q_smem + head_dim;
    float* s_l    = s_m + num_warps;
    float* s_O    = s_l + num_warps;

    const int q_seq_stride = num_heads * head_dim;
    const int q_base = (size_t)batch_idx * q_seq_stride
                     + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS)
        Q_smem[d] = q[q_base + d];
    __syncthreads();

    const int kv_seq_stride = num_kv_heads * head_dim;
    const int kv_base = (size_t)batch_idx * kv_len * kv_seq_stride
                      + (size_t)kv_head_idx * head_dim;

    const float inv_cap = 1.0f / softcap;
    float m_w = -1e30f, l_w = 0.0f;
    // Runtime-bounded init keeps o_w in local memory consistently with the
    // variable-`slot`-indexed accumulation/write-back (see flash_attn_decode_f32:
    // unrolled constant-index init would alias to registers and leak uninitialized
    // local memory into s_O for idle warps when kv_len < num_warps).
    float o_w[8];
    {
        const int n_slots = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
        for (int s = 0; s < n_slots; s++) o_w[s] = 0.0f;
    }

    for (int j = warp_id; j < kv_len; j += num_warps) {
        const float* k_j = k + kv_base + (size_t)j * kv_seq_stride;
        float partial = 0.0f;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE)
            partial += Q_smem[d] * __ldg(&k_j[d]);
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
            partial += __shfl_down_sync(0xffffffff, partial, off);
        // Soft-capped score: tanh(s/cap) * cap. Symmetric, monotonic,
        // bounded at ±cap. Preserves argmax order; only changes magnitude.
        float raw = __shfl_sync(0xffffffff, partial, 0) * scale;
        float s_j = tanhf(raw * inv_cap) * softcap;

        float m_new = fmaxf(m_w, s_j);
        float alpha = expf(m_w - m_new);
        float p_j   = expf(s_j - m_new);
        l_w = alpha * l_w + p_j;

        const float* v_j = v + kv_base + (size_t)j * kv_seq_stride;
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            o_w[slot] = alpha * o_w[slot] + p_j * __ldg(&v_j[d]);
            slot++;
        }
        m_w = m_new;
    }

    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    {
        int slot = 0;
        for (int d = lane_id; d < head_dim; d += WARP_SIZE) {
            s_O[warp_id * head_dim + d] = o_w[slot];
            slot++;
        }
    }
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gm = fmaxf(gm, s_m[w]);
    float gden = 0.0f;
    #pragma unroll
    for (int w = 0; w < num_warps; w++) gden += expf(s_m[w] - gm) * s_l[w];
    float inv = (gden > 0.0f) ? 1.0f / gden : 0.0f;

    const int out_base = (size_t)batch_idx * q_seq_stride
                       + (size_t)head_idx * head_dim;
    for (int d = tid; d < head_dim; d += NUM_THREADS) {
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < num_warps; w++)
            num += expf(s_m[w] - gm) * s_O[w * head_dim + d];
        out[out_base + d] = num * inv;
    }
}
"#;

/// Dynamic loading for CUDA graph APIs (not exposed by cudarc 0.19 safe wrappers).
#[cfg(feature = "cuda")]
/// Lazy libcuda.so loader for CUDA-graph symbols not exposed by `cudarc`.
///
/// SAFETY invariant (`static_mut_refs` lint suppressed at module scope):
///   1. `ensure_loaded()` is called at the top of EVERY public function before
///      any `FN_*.as_ref()` access, so the statics are always fully initialised
///      by the time they're read.
///   2. The statics are written EXACTLY ONCE inside `ensure_loaded()` and
///      guarded by the `LOADED` flag which is set last.
///   3. All public entry points require `unsafe fn` — the caller upholds the
///      condition that no two threads call an entry point during initialisation
///      (in practice inx serialises CUDA-graph capture on the single stream-
///      owning thread that also owns `CudaContextWrapper`).
///   4. Once initialised, all reads through `as_ref()` observe an immutable
///      `Option<fn>` — the fn pointer itself is `Copy`, so no aliased mutation.
///
/// The proper fix is to migrate this module to `std::sync::OnceLock<Fns>` with
/// a single struct holding every fn pointer. That's a mechanical refactor and
/// is tracked as follow-up (~40 LOC). Until then the lint is silenced at
/// module scope with the invariants above making the safety explicit rather
/// than hidden in a per-line attribute.
#[allow(static_mut_refs)]
pub mod cuda_graph_sys {
    use std::os::raw::{c_char, c_uint};

    pub type CUgraph = *mut core::ffi::c_void;
    pub type CUgraphExec = *mut core::ffi::c_void;
    pub type CUgraphNode = *mut core::ffi::c_void;
    pub type CUstream = *mut core::ffi::c_void;

    pub const CUDA_SUCCESS: c_uint = 0;
    pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_uint = 0;
    pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_uint = 1;
    pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 2;

    static mut LIB: Option<libloading::Library> = None;
    static mut FN_BEGIN: Option<unsafe extern "C" fn(CUstream, c_uint) -> c_uint> = None;
    static mut FN_END: Option<unsafe extern "C" fn(CUstream, *mut CUgraph) -> c_uint> = None;
    static mut FN_INSTANTIATE: Option<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut CUgraphNode, *mut c_char, usize) -> c_uint> = None;
    static mut FN_LAUNCH: Option<unsafe extern "C" fn(CUgraphExec, CUstream) -> c_uint> = None;
    static mut FN_EXEC_DESTROY: Option<unsafe extern "C" fn(CUgraphExec) -> c_uint> = None;
    static mut FN_GRAPH_DESTROY: Option<unsafe extern "C" fn(CUgraph) -> c_uint> = None;
    static mut FN_STREAM_CREATE: Option<unsafe extern "C" fn(*mut CUstream, c_uint) -> c_uint> = None;
    static mut FN_STREAM_DESTROY: Option<unsafe extern "C" fn(CUstream) -> c_uint> = None;
    static mut FN_EVENT_CREATE: Option<unsafe extern "C" fn(*mut CUevent, c_uint) -> c_uint> = None;
    static mut FN_EVENT_DESTROY: Option<unsafe extern "C" fn(CUevent) -> c_uint> = None;
    static mut FN_EVENT_RECORD: Option<unsafe extern "C" fn(CUevent, CUstream) -> c_uint> = None;
    static mut FN_EVENT_SYNC: Option<unsafe extern "C" fn(CUevent) -> c_uint> = None;
    static mut FN_EVENT_ELAPSED: Option<unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> c_uint> = None;
    static mut FN_DEVICE_SYNC: Option<unsafe extern "C" fn() -> c_uint> = None;
    pub type CUevent = *mut core::ffi::c_void;
    static mut LOADED: bool = false;

    unsafe fn ensure_loaded() {
        if LOADED { return; }
        let lib = libloading::Library::new("libcuda.so")
            .or_else(|_| libloading::Library::new("nvcuda.dll"));
        if let Ok(lib) = lib {
            FN_BEGIN = lib.get::<unsafe extern "C" fn(CUstream, c_uint) -> c_uint>(b"cuStreamBeginCapture_v2").ok().map(|s| *s);
            FN_END = lib.get::<unsafe extern "C" fn(CUstream, *mut CUgraph) -> c_uint>(b"cuStreamEndCapture").ok().map(|s| *s);
            FN_INSTANTIATE = lib.get::<unsafe extern "C" fn(*mut CUgraphExec, CUgraph, *mut CUgraphNode, *mut c_char, usize) -> c_uint>(b"cuGraphInstantiate").ok().map(|s| *s);
            FN_LAUNCH = lib.get::<unsafe extern "C" fn(CUgraphExec, CUstream) -> c_uint>(b"cuGraphLaunch").ok().map(|s| *s);
            FN_EXEC_DESTROY = lib.get::<unsafe extern "C" fn(CUgraphExec) -> c_uint>(b"cuGraphExecDestroy").ok().map(|s| *s);
            FN_GRAPH_DESTROY = lib.get::<unsafe extern "C" fn(CUgraph) -> c_uint>(b"cuGraphDestroy").ok().map(|s| *s);
            FN_STREAM_CREATE = lib.get::<unsafe extern "C" fn(*mut CUstream, c_uint) -> c_uint>(b"cuStreamCreate").ok().map(|s| *s);
            FN_STREAM_DESTROY = lib.get::<unsafe extern "C" fn(CUstream) -> c_uint>(b"cuStreamDestroy").ok().map(|s| *s);
            FN_EVENT_CREATE = lib.get::<unsafe extern "C" fn(*mut CUevent, c_uint) -> c_uint>(b"cuEventCreate").ok().map(|s| *s);
            FN_EVENT_DESTROY = lib.get::<unsafe extern "C" fn(CUevent) -> c_uint>(b"cuEventDestroy").ok().map(|s| *s);
            FN_EVENT_RECORD = lib.get::<unsafe extern "C" fn(CUevent, CUstream) -> c_uint>(b"cuEventRecord").ok().map(|s| *s);
            FN_EVENT_SYNC = lib.get::<unsafe extern "C" fn(CUevent) -> c_uint>(b"cuEventSynchronize").ok().map(|s| *s);
            FN_EVENT_ELAPSED = lib.get::<unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> c_uint>(b"cuEventElapsedTime").ok().map(|s| *s);
            FN_DEVICE_SYNC = lib.get::<unsafe extern "C" fn() -> c_uint>(b"cuCtxSynchronize").ok().map(|s| *s);
            LIB = Some(lib);
        }
        LOADED = true;
    }

    pub unsafe fn begin_capture(stream: CUstream, mode: c_uint) -> Result<(), String> {
        ensure_loaded();
        let f = FN_BEGIN.as_ref().ok_or("cuStreamBeginCapture not available")?;
        let res = f(stream, mode);
        if res != CUDA_SUCCESS { Err(format!("cuStreamBeginCapture: CUDA {}", res)) } else { Ok(()) }
    }

    /// Synchronize ALL streams on the device — resolves cross-stream dependencies.
    /// Must be called before cuStreamBeginCapture if any cross-stream work exists.
    pub unsafe fn device_synchronize() -> Result<(), String> {
        ensure_loaded();
        let f = FN_DEVICE_SYNC.as_ref().ok_or("cuDeviceSynchronize not available")?;
        let res = f();
        if res != CUDA_SUCCESS { Err(format!("cuDeviceSynchronize: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn end_capture(stream: CUstream, graph: *mut CUgraph) -> Result<(), String> {
        ensure_loaded();
        let f = FN_END.as_ref().ok_or("cuStreamEndCapture not available")?;
        let res = f(stream, graph);
        if res != CUDA_SUCCESS { Err(format!("cuStreamEndCapture: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn instantiate(exec: *mut CUgraphExec, graph: CUgraph) -> Result<(), String> {
        ensure_loaded();
        let f = FN_INSTANTIATE.as_ref().ok_or("cuGraphInstantiate not available")?;
        let res = f(exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0);
        if res != CUDA_SUCCESS { Err(format!("cuGraphInstantiate: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn launch(exec: CUgraphExec, stream: CUstream) -> Result<(), String> {
        ensure_loaded();
        let f = FN_LAUNCH.as_ref().ok_or("cuGraphLaunch not available")?;
        let res = f(exec, stream);
        if res != CUDA_SUCCESS { Err(format!("cuGraphLaunch: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn exec_destroy(exec: CUgraphExec) {
        ensure_loaded();
        if let Some(f) = FN_EXEC_DESTROY { f(exec); }
    }
    pub unsafe fn graph_destroy(graph: CUgraph) {
        ensure_loaded();
        if let Some(f) = FN_GRAPH_DESTROY { f(graph); }
    }
    /// Create a blocking stream (CU_STREAM_DEFAULT=0) — required for CUDA graph capture.
    pub unsafe fn stream_create(stream: *mut CUstream) -> Result<(), String> {
        ensure_loaded();
        let f = FN_STREAM_CREATE.as_ref().ok_or("cuStreamCreate not available")?;
        let res = f(stream, 0); // CU_STREAM_DEFAULT = 0 (blocking)
        if res != CUDA_SUCCESS { Err(format!("cuStreamCreate: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn stream_destroy(stream: CUstream) {
        ensure_loaded();
        if let Some(f) = FN_STREAM_DESTROY { f(stream); }
    }
    pub unsafe fn event_create(event: *mut CUevent) -> Result<(), String> {
        ensure_loaded();
        let f = FN_EVENT_CREATE.as_ref().ok_or("cuEventCreate not available")?;
        let res = f(event, 0); // CU_EVENT_DEFAULT
        if res != CUDA_SUCCESS { Err(format!("cuEventCreate: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn event_destroy(event: CUevent) {
        ensure_loaded();
        if let Some(f) = FN_EVENT_DESTROY { f(event); }
    }
    pub unsafe fn event_record(event: CUevent, stream: CUstream) -> Result<(), String> {
        ensure_loaded();
        let f = FN_EVENT_RECORD.as_ref().ok_or("cuEventRecord not available")?;
        let res = f(event, stream);
        if res != CUDA_SUCCESS { Err(format!("cuEventRecord: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn event_synchronize(event: CUevent) -> Result<(), String> {
        ensure_loaded();
        let f = FN_EVENT_SYNC.as_ref().ok_or("cuEventSynchronize not available")?;
        let res = f(event);
        if res != CUDA_SUCCESS { Err(format!("cuEventSynchronize: CUDA {}", res)) } else { Ok(()) }
    }
    pub unsafe fn event_elapsed(start: CUevent, end: CUevent) -> Result<f32, String> {
        ensure_loaded();
        let f = FN_EVENT_ELAPSED.as_ref().ok_or("cuEventElapsedTime not available")?;
        let mut ms: f32 = 0.0;
        let res = f(&mut ms, start, end);
        if res != CUDA_SUCCESS { Err(format!("cuEventElapsedTime: CUDA {}", res)) } else { Ok(ms) }
    }
}

/// CUDA graph capture and replay — eliminates kernel launch overhead.
#[cfg(feature = "cuda")]
pub struct CudaGraph {
    graph: cuda_graph_sys::CUgraph,
    exec: cuda_graph_sys::CUgraphExec,
}

#[cfg(feature = "cuda")]
unsafe impl Send for CudaGraph {}
#[cfg(feature = "cuda")]
unsafe impl Sync for CudaGraph {}

#[cfg(feature = "cuda")]
impl CudaGraph {
    /// Capture all kernel launches on the given stream into a CUDA graph.
    /// Uses RELAXED mode (llama.cpp pattern) — captures only operations on the
    /// specified stream, allows cross-stream dependencies to resolve naturally.
    pub fn capture<F: FnOnce()>(stream: cuda_graph_sys::CUstream, f: F) -> Result<Self, String> {
        unsafe {
            cuda_graph_sys::begin_capture(stream, cuda_graph_sys::CU_STREAM_CAPTURE_MODE_RELAXED)?;
            f();
            let mut graph: cuda_graph_sys::CUgraph = std::ptr::null_mut();
            cuda_graph_sys::end_capture(stream, &mut graph)?;
            let mut exec: cuda_graph_sys::CUgraphExec = std::ptr::null_mut();
            cuda_graph_sys::instantiate(&mut exec, graph)?;
            Ok(Self { graph, exec })
        }
    }

    /// Replay the captured graph on the given stream.
    pub fn replay(&self, stream: cuda_graph_sys::CUstream) -> Result<(), String> {
        unsafe { cuda_graph_sys::launch(self.exec, stream)?; }
        Ok(())
    }
}

/// Page-locked host memory the device addresses directly (`cuMemHostAlloc`
/// with DEVICEMAP): kernels read and write it over PCIe while the host reads
/// and writes it in place. The verify window's doorbell words and per-layer
/// routing rows live here.
#[cfg(feature = "cuda")]
pub struct MappedHost {
    host: *mut u8,
    dev: u64,
    bytes: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for MappedHost {}
#[cfg(feature = "cuda")]
unsafe impl Sync for MappedHost {}

#[cfg(feature = "cuda")]
impl MappedHost {
    /// Zeroed. The context must be current on this thread.
    pub fn new(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self, String> {
        use cudarc::driver::sys;
        ctx.bind_to_thread().map_err(|e| format!("mapped alloc bind: {e}"))?;
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, bytes.max(64),
            sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE) };
        if r != sys::CUresult::CUDA_SUCCESS { return Err(format!("cuMemHostAlloc({bytes}): {r:?}")); }
        let mut d: sys::CUdeviceptr = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, p, 0) };
        if r != sys::CUresult::CUDA_SUCCESS {
            unsafe { sys::cuMemFreeHost(p); }
            return Err(format!("cuMemHostGetDevicePointer: {r:?}"));
        }
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes.max(64)); }
        Ok(Self { host: p as *mut u8, dev: d as u64, bytes })
    }
    pub fn host_ptr(&self) -> *mut u8 { self.host }
    pub fn dev_ptr(&self) -> u64 { self.dev }
    pub fn len(&self) -> usize { self.bytes }
    pub fn is_empty(&self) -> bool { self.bytes == 0 }
}

#[cfg(feature = "cuda")]
impl Drop for MappedHost {
    fn drop(&mut self) {
        unsafe { cudarc::driver::sys::cuMemFreeHost(self.host as *mut core::ffi::c_void); }
    }
}

/// Synchronize ALL CUDA streams on the device. Resolves cross-stream dependencies.
/// Call before cuStreamBeginCapture to avoid CUDA 900 errors.
#[cfg(feature = "cuda")]
pub fn cuda_device_synchronize() -> Result<(), String> {
    unsafe { cuda_graph_sys::device_synchronize() }
}

/// Get the raw CUstream handle from an Arc<CudaStream>.
#[cfg(feature = "cuda")]
pub fn raw_stream_handle(stream: &Arc<CudaStream>) -> cuda_graph_sys::CUstream {
    stream.cu_stream() as *mut core::ffi::c_void
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() { cuda_graph_sys::exec_destroy(self.exec); }
            if !self.graph.is_null() { cuda_graph_sys::graph_destroy(self.graph); }
        }
    }
}

// ═══ TurboQuant CUDA Kernels ═══
// Fused WHT + Lloyd-Max quantization for KV cache compression.
// One block per KV vector (d=64..256), shared memory butterfly.



/// Unified quantized GEMV kernel — supports Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K.
/// All use dp4a for direct integer dot product (no dequantization to f32).
#[cfg(feature = "cuda")]
pub const GEMV_QUANT_KERNEL: &str = include_str!("cuda/kernels/gemv_quant.cu");

/// F32 GEMV + Argmax — always needed regardless of model quant format.
#[cfg(feature = "cuda")]
pub const GEMV_F32_BASE_KERNEL: &str = include_str!("cuda/kernels/gemv_f32_argmax.cu");

/// F16 GEMV — for LM head (272MB f16 vs 544MB f32, 2x bandwidth savings).
#[cfg(feature = "cuda")]
pub const GEMV_F16_KERNEL: &str = include_str!("cuda/kernels/gemv_f16.cu");

/// F16 GEMV v2 — optimized for Ada Lovelace: __half2 intrinsics, 8 rows/block.
#[cfg(feature = "cuda")]
pub const GEMV_F16_V2_KERNEL: &str = include_str!("cuda/kernels/gemv_f16_v2.cu");

/// Persistent LM head — 48 blocks, input in smem, loops through all rows.
/// Eliminates 151936 block launches for the LM head bottleneck.
#[cfg(feature = "cuda")]
pub const LM_HEAD_PERSISTENT_KERNEL: &str = include_str!("cuda/kernels/lm_head_persistent.cu");

/// Per-format GEMV kernels — compiled only when model uses that format.
#[cfg(feature = "cuda")]
pub const GEMV_Q8_0_KERNEL: &str = include_str!("cuda/kernels/gemv_q8_0.cu");
#[cfg(feature = "cuda")]
pub const GEMV_Q5_0_KERNEL: &str = include_str!("cuda/kernels/gemv_q5_0.cu");
#[cfg(feature = "cuda")]
pub const GEMV_Q6K_KERNEL: &str = include_str!("cuda/kernels/gemv_q6k.cu");
#[cfg(feature = "cuda")]
pub const GEMV_FUSED_GATE_UP_Q5_0_KERNEL: &str = include_str!("cuda/kernels/gemv_fused_gate_up_q5_0.cu");
#[cfg(feature = "cuda")]
pub const GEMV_FUSED_GATE_UP_Q4K_KERNEL: &str = include_str!("cuda/kernels/gemv_fused_gate_up_q4k.cu");
#[cfg(feature = "cuda")]
pub const GEMV_FUSED_QKV_Q5_0_KERNEL: &str = include_str!("cuda/kernels/gemv_fused_qkv_q5_0.cu");
#[cfg(feature = "cuda")]
pub const GEMV_FUSED_QKV_MIXED_KERNEL: &str = include_str!("cuda/kernels/gemv_fused_qkv_mixed.cu");

/// Unified GEMV kernel — handles ALL quantization formats in a single module.
/// One load, one entry point, format dispatched at runtime via format_id parameter.
/// Also includes fused gate+up for Q4_K and Q5_0.
#[cfg(feature = "cuda")]
pub const GEMV_UNIFIED_KERNEL: &str = include_str!("cuda/kernels/gemv_unified.cu");

/// Mamba2 SSM decode-step kernels (Falcon-H1 hybrid, Mamba2). Single-token
/// recurrence — the prefill path simply steps once per prompt token. Math
/// mirrors ggml's ssm_scan_f32_group (ggml-cuda/ssm-scan.cu):
///   dt' = softplus(dt + dt_bias)   (passthrough above 20, like ggml)
///   dA  = exp(dt' * A[h])          (A is a per-head SCALAR in Mamba2)
///   s   = s*dA + B[g,s]*x*dt';  y = Σ_s s*C[g,s];  y = silu(z)·(y + D[h]·x)
/// All state lives in device buffers → CUDA-graph-safe.
#[cfg(feature = "cuda")]
pub const MAMBA_KERNEL: &str = r#"
// Depthwise causal conv1d, single decode step, channel-major rolling state.
//   conv_state: [conv_dim][d_conv-1]   (channel-major, thread-owned)
//   w:          [conv_dim][d_conv]     (GGUF ne0=d_conv is contiguous per channel)
//   xc[c] = silu( sum_j st[j]*w[j] + xbc_new[c]*w[d_conv-1] + b[c] ),
//   then the state shifts left and appends xbc_new[c].
extern "C" __global__ void ssm_conv_step_f32(
    float* __restrict__ xc,
    float* __restrict__ conv_state,
    const float* __restrict__ zx, int xbc_off,
    const float* __restrict__ w,
    const float* __restrict__ b,
    int conv_dim, int d_conv
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const float xnew = zx[xbc_off + c];
    const float* wc = w + c * d_conv;
    float* st = conv_state + c * (d_conv - 1);
    float acc = xnew * wc[d_conv - 1] + b[c];
    for (int j = 0; j < d_conv - 1; j++) acc += st[j] * wc[j];
    xc[c] = acc / (1.0f + expf(-acc));   // SiLU
    for (int j = 0; j < d_conv - 2; j++) st[j] = st[j + 1];
    st[d_conv - 2] = xnew;
}

// Mamba2 SSD single-step scan. One warp per (head, p) row; lanes stride the
// d_state axis. state layout: [n_head][head_dim][d_state] (contiguous states).
//   x  = xc[row],   B = xc[b_off + g*d_state + s],  C = xc[c_off + g*d_state + s]
//   dt = zx[dt_off + h] + dt_bias[h]
extern "C" __global__ void ssm_scan_step_f32(
    float* __restrict__ y,
    float* __restrict__ state,
    const float* __restrict__ xc,
    const float* __restrict__ zx, int dt_off,
    const float* __restrict__ dt_bias,
    const float* __restrict__ A,
    int b_off, int c_off,
    int n_head, int head_dim, int d_state, int n_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;   // h*head_dim + p
    if (row >= n_head * head_dim) return;
    const int h = row / head_dim;
    const int g = h / (n_head / n_group);

    const float dt_raw = zx[dt_off + h] + dt_bias[h];
    const float dt_sp = (dt_raw <= 20.0f) ? log1pf(expf(dt_raw)) : dt_raw;
    const float dA = expf(dt_sp * A[h]);
    const float x_dt = xc[row] * dt_sp;

    float* st = state + (long long)row * d_state;
    const float* Bg = xc + b_off + g * d_state;
    const float* Cg = xc + c_off + g * d_state;

    float sum = 0.0f;
    for (int s = lane; s < d_state; s += 32) {
        const float v = st[s] * dA + Bg[s] * x_dt;
        st[s] = v;
        sum += v * Cg[s];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) y[row] = sum;
}

// ── Mamba1 single-step scan (llama.cpp build_mamba_layer / ggml SSM_SCAN
//    Mamba-1 branch, ggml-cpu/ops.cpp:9944-9965) ─────────────────────────────
// One warp per d_inner channel. Layouts (d_inner=H, d_state=S, dt_rank=R):
//   xdb (ssm_x·x output): dt=[0,R) | B=[R,R+S) | C=[R+S,R+2S)
//   x   = xc[i]                       (conv+SiLU output, [H])
//   A   = a[i*S + s]                  (per-channel decay, [H][S])
//   D   = d[i]                        (per-channel skip, [H])
//   dt  = ssm_dt·dt_in + dt_bias[i]   (per-channel! NOT per-head like Mamba2)
//   state[i][s] = state[i][s]·exp(softplus(dt)·A[i][s]) + B[s]·x·softplus(dt)
//   y[i] = Σ_s state[i][s]·C[s]
// The Mamba2 gate kernel then applies y = silu(z)·(y + D·x) with head_dim=1.
// Mamba1 gate: y[i] = silu(z[i]) * (y[i] + D[i] * x[i]), z at zx[z_off..]
// (Mamba1 in_proj is x|z — z sits in the SECOND half, unlike Mamba2).
extern "C" __global__ void mamba1_gate_f32(
    float* __restrict__ y,
    const float* __restrict__ xc,
    const float* __restrict__ zx, int z_off,
    const float* __restrict__ D,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = y[i] + D[i] * xc[i];
    const float z = zx[z_off + i];
    y[i] = (z / (1.0f + expf(-z))) * v;
}

extern "C" __global__ void mamba1_scan_step_f32(
    float* __restrict__ y,
    float* __restrict__ state,          // [H][S] row-major per channel
    const float* __restrict__ xc,       // x, [H]
    const float* __restrict__ xdb,      // dt|B|C, [R+2S]
    const float* __restrict__ dt_w,     // ssm_dt weight [H][R] row-major
    const float* __restrict__ dt_bias,  // [H]
    const float* __restrict__ A,        // [H][S]
    int H, int S, int R
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int i = blockIdx.x * warps_per_block + warp;   // channel
    if (i >= H) return;

    // dt = ssm_dt·dt_in + bias — warp-reduce the R-length dot product
    float dtp = 0.0f;
    const float* dtrow = dt_w + (long long)i * R;
    for (int r = lane; r < R; r += 32) dtp += dtrow[r] * xdb[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dtp += __shfl_down_sync(0xffffffff, dtp, o);
    dtp = __shfl_sync(0xffffffff, dtp, 0);
    const float dt_raw = dtp + dt_bias[i];
    const float dt_sp = (dt_raw <= 20.0f) ? log1pf(expf(dt_raw)) : dt_raw;

    const float x = xc[i];
    const float x_dt = x * dt_sp;
    const float* Ai = A + (long long)i * S;
    float* st = state + (long long)i * S;
    const float* Bg = xdb + R;
    const float* Cg = xdb + R + S;

    float sum = 0.0f;
    for (int s = lane; s < S; s += 32) {
        const float v = st[s] * expf(dt_sp * Ai[s]) + Bg[s] * x_dt;
        st[s] = v;
        sum += v * Cg[s];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) y[i] = sum;
}

// y[i] = silu(z[i]) * (y[i] + D[i/head_dim] * x[i])   over n = n_head*head_dim
extern "C" __global__ void mamba2_gate_f32(
    float* __restrict__ y,
    const float* __restrict__ xc,     // x  (conv output, first d_inner)
    const float* __restrict__ zx,     // z  (in_proj output, first d_inner)
    const float* __restrict__ D,
    int n, int head_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = y[i] + D[i / head_dim] * xc[i];
    const float z = zx[i];
    y[i] = (z / (1.0f + expf(-z))) * v;
}
"#;

// ═══════════════════════════════════════════════════════════════════════════
// Q8_1 activation pre-quantize — port of llama.cpp/ggml/src/ggml-cuda/quantize.cu
//                                  `quantize_q8_1` (file lines 4-52 at master).
//
// Why: every quantized GEMV path (mmvq) wants the activation in Q8_1 form to
// shrink the per-block DRAM read from 4 B/col (f32) → 1.125 B/col. Running
// this ONCE per FFN (before gate, up, down, q, k, v, o) replaces the per-row
// re-quantize logic that lives inside our `gemv_bigrows_256_*` kernels, and
// is the foundation of the full mmvq port (P1.2).
//
// Block layout (matches `block_q8_1` in ggml/src/ggml-common.h:248-258):
//   ┌──────────────────────────────────────────────┐
//   │  qs[0..31]  : 32 × int8 quants                │  32 B
//   │  ds         : half2 (d, s)                    │   4 B
//   └──────────────────────────────────────────────┘  total 36 B / 32 weights
//
//   d = amax(x) / 127                  (the per-block delta)
//   q = round(x / d)  clamped to ±127  (signed-int8 quants)
//   s = Σ x_i                          (raw sum — used by MMQ; MMVQ reads only d)
//
// Launch:  block_dim = (32, 1, 1)  — one warp per Q8_1 block
//          grid_dim  = (cols/32, 1, 1)
//   Each warp owns ONE 32-weight block; lane i handles element i.
// ═══════════════════════════════════════════════════════════════════════════
#[cfg(feature = "cuda")]
pub const QUANTIZE_Q8_1_KERNEL: &str = r#"
// Inline PTX f32→f16 (round-to-nearest-even). Avoids needing <cuda_fp16.h>
// at NVRTC time — same pattern as gemv_f16_v2.cu in this crate.
__device__ __forceinline__ unsigned short f32_to_f16_rn(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

extern "C" __global__ void quantize_q8_1_f32_blocks(
    const float* __restrict__ x,   // [cols] input activations
    char*        __restrict__ vy,  // output Q8_1 byte buffer base
    int          cols,             // must be a multiple of 32
    unsigned long long vy_byte_offset   // start of THIS call's Q8_1 row inside vy
) {
    // One warp per Q8_1 block — block_dim=(32,1,1), grid_dim=(cols/32,1,1).
    const int ib  = blockIdx.x;            // block index
    const int iqs = threadIdx.x;           // lane within block (0..31)
    const int idx = ib * 32 + iqs;
    if (idx >= cols) return;

    // 32-byte qs + 4-byte ds (half2 = two u16) = 36 bytes per block.
    char* y = vy + vy_byte_offset + ib * 36;
    signed char*    qs = (signed char*)y;
    unsigned short* ds = (unsigned short*)(y + 32);   // [d_u16, sum_u16]

    // Load this lane's f32 value; reduce amax + sum across the 32-lane warp.
    const float xi = x[idx];
    float amax = fabsf(xi);
    float sum  = xi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        sum  +=             __shfl_xor_sync(0xffffffff, sum,  o);
    }

    // Per-block delta + quantize this lane.
    const float d  = amax / 127.0f;
    const float id = (amax == 0.0f) ? 0.0f : (1.0f / d);
    int q = __float2int_rn(xi * id);
    if (q < -127) q = -127;
    if (q >  127) q =  127;
    qs[iqs] = (signed char)q;

    // Lane 0 stores the (d, sum) half2 at the end of the block.
    if (iqs == 0) {
        ds[0] = f32_to_f16_rn(d);
        ds[1] = f32_to_f16_rn(sum);
    }
}

// Prefill Q8_1 with ONE scale per 128 values (llama.cpp MMQ "D4" layout):
// same 36-byte blocks as quantize_q8_1_f32_blocks (d at 32, float sum at 34),
// but the four blocks of each 128-group share d = amax(128) / 127, so a GEMM
// can accumulate the group's four sub-block dots in int32 and apply the
// activation scale once. block_dim = 128, grid = total / 128.
extern "C" __global__ void quantize_q8_1_d4_blocks(
    const float* __restrict__ x, char* __restrict__ vy, int total
) {
    __shared__ float wmax[4];
    const int g = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int idx = g * 128 + tid;
    const float xi = idx < total ? x[idx] : 0.0f;
    float amax = fabsf(xi), sum = xi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    if (idx >= total) return;
    const float d = amax / 127.0f;
    const float id = (amax == 0.0f) ? 0.0f : (1.0f / d);
    int q = __float2int_rn(xi * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    char* y = vy + (size_t)(g * 4 + warp) * 36;
    ((signed char*)y)[lane] = (signed char)q;
    if (lane == 0) {
        unsigned short* ds = (unsigned short*)(y + 32);
        ds[0] = f32_to_f16_rn(d);
        ds[1] = f32_to_f16_rn(sum);
    }
}

// silu(gate) * up, quantized straight to D4 Q8_1 blocks (the down
// projection's input): the f32 SwiGLU output never round-trips through
// memory. Same SwiGLU expression as fused_silu_mul_f32, same quantization as
// quantize_q8_1_d4_blocks. Grid total/128, block 128.
extern "C" __global__ void swiglu_quantize_d4_blocks(
    const float* __restrict__ gate, const float* __restrict__ up, char* __restrict__ vy, int total
) {
    __shared__ float wmax[4];
    const int g = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int idx = g * 128 + tid;
    float xi = 0.0f;
    if (idx < total) { const float gv = gate[idx]; xi = (gv / (1.0f + expf(-gv))) * up[idx]; }
    float amax = fabsf(xi), sum = xi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    if (idx >= total) return;
    const float d = amax / 127.0f;
    const float id = (amax == 0.0f) ? 0.0f : (1.0f / d);
    int q = __float2int_rn(xi * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    char* y = vy + (size_t)(g * 4 + warp) * 36;
    ((signed char*)y)[lane] = (signed char)q;
    if (lane == 0) {
        unsigned short* ds = (unsigned short*)(y + 32);
        ds[0] = f32_to_f16_rn(d);
        ds[1] = f32_to_f16_rn(sum);
    }
}

// Same as quantize_q8_1_f32_blocks but reads row `x_elem_offset / cols` of a
// MULTI-ROW source buffer, writing this call's Q8_1 row at `vy_byte_offset`.
//
// Needed by the batched MoE: a group of tokens sharing one expert is scattered
// across the [n_tok * hidden] activation buffer (token t owns offset t*hidden),
// so each column must be quantized in place rather than from a compacted copy.
// Offsets are always multiples of `cols`, so no bounds logic changes.
extern "C" __global__ void quantize_q8_1_f32_blocks_off(
    const float* __restrict__ x,
    char*        __restrict__ vy,
    int          cols,
    unsigned long long vy_byte_offset,
    unsigned long long x_elem_offset
) {
    const int ib  = blockIdx.x;
    const int iqs = threadIdx.x;
    const int idx = ib * 32 + iqs;
    if (idx >= cols) return;

    char* y = vy + vy_byte_offset + ib * 36;
    signed char*    qs = (signed char*)y;
    unsigned short* ds = (unsigned short*)(y + 32);

    const float xi = x[x_elem_offset + idx];

    float amax = fabsf(xi);
    float sum  = xi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        sum  +=             __shfl_xor_sync(0xffffffff, sum,  o);
    }

    // Per-block delta + quantize this lane.
    const float d  = amax / 127.0f;
    const float id = (amax == 0.0f) ? 0.0f : (1.0f / d);
    int q = __float2int_rn(xi * id);
    if (q < -127) q = -127;
    if (q >  127) q =  127;
    qs[iqs] = (signed char)q;

    // Lane 0 stores the (d, sum) half2 at the end of the block.
    if (iqs == 0) {
        ds[0] = f32_to_f16_rn(d);
        ds[1] = f32_to_f16_rn(sum);
    }
}
"#;

// ═══════════════════════════════════════════════════════════════════════════
// Q4_K mmvq — port of llama.cpp `mul_mat_vec_q<Q4_K, ncols_dst=1, !fusion>`
//
// Reference:
//   ggml/src/ggml-cuda/mmvq.cu        lines 475-672  (mul_mat_vec_q template)
//   ggml/src/ggml-cuda/vecdotq.cuh    lines 501-527  (vec_dot_q4_K_q8_1_impl_vmmq)
//   ggml/src/ggml-cuda/vecdotq.cuh    lines 864-908  (vec_dot_q4_K_q8_1 wrapper)
//
// Geometry (Turing/Ada @ ncols_dst=1, Q4_K family):
//   qi  = QI4_K   = 32          (int32s per Q4_K block)
//   vdr = VDR_Q4_K_Q8_1_MMVQ = 2
//   nwarps = 2                  (calc_nwarps Q4_K @ Turing)
//   rows_per_cuda_block = 1     (ncols_dst=1)
//   blocks_per_iter = vdr * nwarps * warp_size / qi = 2*2*32/32 = 4
//
// Launch: grid = (rows, 1, 1)
//          block = (warp_size=32, nwarps=2, 1) = 64 threads
//
// Each thread:
//   * tid = 32 * threadIdx.y + threadIdx.x ∈ [0,63]
//   * iqs (kqs in C++) = vdr * (tid % 16) = 0,2,4,…,30 (per-block lane offset)
//   * kbx_start = tid / 16, then stride by blocks_per_iter=4
//   * per call to vec_dot: 8 dp4a → 64 Q4 weights × 32 Q8_1 quants partial
//   * 16 lanes (per kbx) cover the 4 distinct bq8_offsets (0,2,4,6) and the
//     4 distinct q4_offsets (0,4,8,12) — so all 256 weights of one Q4_K block
//     are touched once per kbx iter.
//
// Final reduction: partial sums in 2-warp shared-mem buffer, warp_reduce_sum,
// lane 0 of warp 0 writes the single output row.
// ═══════════════════════════════════════════════════════════════════════════
#[cfg(feature = "cuda")]
pub const GEMV_Q4K_MMVQ_KERNEL: &str = r#"
// f16 → f32 conversion (inline PTX, avoids cuda_fp16.h at NVRTC time).
__device__ __forceinline__ float f16_to_f32_mmvq(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

// 2-byte-aligned 32-bit load — port of `get_int_b2` (vecdotq.cuh:18-25).
// Q5_0/Q6_K block fields are NOT 4-byte aligned (qh at +2, qs at +6, etc.),
// so reading as `(const int*)ptr` triggers CUDA_ERROR_MISALIGNED_ADDRESS on
// sm_8x. Two u16 reads do the same load without alignment requirements.
__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const unsigned short* x16 = (const unsigned short*)x;
    return ((int)x16[2*i32 + 0]) | ((int)x16[2*i32 + 1] << 16);
}

// vec_dot_q4_K_q8_1_impl_vmmq — port of vecdotq.cuh:501-527
//   v[0..1]  = 8 bytes of Q4_K qs (16 nibbles → 32 weights via QR4_K=2 unroll)
//   u[0..3]  = 16 bytes of Q8_1 qs (32 q8 quants from 2 Q8_1 blocks)
//   sc[0..1] = 6-bit unsigned scales (one per QR4_K iter)
//   m[0..1]  = 6-bit unsigned mins
//   dm_x, dm_y = (d, dmin) from Q4_K block header
//   d8[0..1] = Q8_1 deltas (one per Q8_1 block touched)
__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int* v, const int* u,
    const unsigned char* sc, const unsigned char* m,
    float dm_x, float dm_y, const float* d8
) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {                          // QR4_K = 2
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;      // 4 q4 nibbles
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = __dp4a(v1i, u[2*i+1], __dp4a(v0i, u[2*i+0], 0));        // Σ q4·q8
        const int dot2 = __dp4a(0x01010101, u[2*i+1], __dp4a(0x01010101, u[2*i+0], 0));  // Σ q8

        sumf_d += d8[i] * (float)(dot1 * (int)sc[i]);
        sumf_m += d8[i] * (float)(dot2 * (int)m[i]);
    }
    return dm_x * sumf_d - dm_y * sumf_m;
}

// vec_dot_q4_K_q8_1 (vecdotq.cuh:864-907) — extracts v, u, sc, m, d8 from
// the byte-stream Q4_K block + the Q8_1 row, then calls the impl.
//   vbq    = pointer to the START of the Q4_K row (rows × num_blocks × 144 B).
//   kbx    = which Q4_K block within this row.
//   vbq8_1 = pointer to the START of the Q8_1 row (num_blocks × 8 Q8_1 × 36 B).
//            kby_off is added by the caller (= kbx * 8) so the lane just indexes
//            bq8_offset + i from here.
//   iqs    = vdr * (tid % 16) ∈ {0,2,…,30}
__device__ __forceinline__ float vec_dot_q4_K_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,           // already shifted by kby = kbx*8 by caller
    int iqs
) {
    const char* bq4_K = vbq + kbx * 144;

    int v[2];
    int u[4];                 // 2 × QR4_K = 4 ints from Q8_1
    float d8[2];

    // bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2)) = 2 * (iqs/8)   ∈ {0,2,4,6}
    const int bq8_offset = 2 * ((iqs/2) / 4);

    // q4 read: bq4_K->qs is at offset 16 (after d, dmin, scales[12]).
    // q4 = (const int*)(bq4_K->qs + 16*bq8_offset + 4*((iqs/2)%4))
    const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((iqs/2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    // Scales/mins (6-bit packed in 12-byte buffer at offset 4). Same shuffle
    // used by vec_dot_q4_K_q8_1 and our existing dot_q4k helper.
    const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
    unsigned short aux[2];
    const int j = bq8_offset / 2;
    if (j < 2) {
        aux[0] = scales[j+0] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
    }
    const unsigned char* sc = (const unsigned char*)aux;
    const unsigned char* m  = sc + 2;

    // d, dmin at offset 0..3 (two f16 halves of dm.x, dm.y).
    const unsigned short* dm = (const unsigned short*)bq4_K;
    const float dm_x = f16_to_f32_mmvq(dm[0]);
    const float dm_y = f16_to_f32_mmvq(dm[1]);

    // Two Q8_1 blocks at indices bq8_offset + 0..1.
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const char* bq8i = vbq8_1 + (bq8_offset + i) * 36;
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);                    // d (low half of ds)

        const int* q8 = (const int*)bq8i + ((iqs/2) % 4);  // ints index, not bytes
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm_x, dm_y, d8);
}

// mul_mat_vec_q<Q4_K, ncols_dst=1, has_fusion=false, nwarps=4>
//   weights : [rows × num_blocks × 144]  Q4_K bytes
//   acts    : [num_blocks × 8 × 36]       Q8_1 bytes (pre-quantized by P1.1)
//   output  : [rows] f32
//
// num_blocks = cols / 256.   warp_size=32, nwarps=4 → 128 threads/block.
//
// Per llama.cpp's `calc_nwarps`, the non-Turing generic tuning for Q4_K is
// nwarps=4 (the Q4_K block has 256 weights → 8 q8_1 blocks → blocks_per_iter
// = vdr*nwarps*warp/qi = 2*4*32/32 = 8). 128 threads give the SM more warps
// to hide the dp4a latency vs the nwarps=2 path. Opt-in via
// `INFERNIX_MMVQ_NWARPS=4` so we can A/B against the nwarps=2 path before
// promoting it to default.
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32_nw4(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..127]
    constexpr int blocks_per_iter = 8;                // vdr*nwarps*warp/qi
    // kbx_init still mod 16 — 16 threads per Q4_K block as before; the extra
    // warps simply move further down the kbx axis per iteration.
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }

    // 4-warp reduction: warps 1,2,3 stash their partials, warp 0 sums them
    // (3 entries) then reduces within the warp via shfl_down_sync.
    __shared__ float tmp_shared[3][32];      // nwarps-1 = 3
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    #pragma unroll
    for (int l = 0; l < 3; ++l) {
        tmp += tmp_shared[l][threadIdx.x];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    }
    if (threadIdx.x == 0) {
        dst[row0] = tmp;
    }
}

// mul_mat_vec_q<Q4_K, ncols_dst=1, has_fusion=false>
//   weights : [rows × num_blocks × 144]  Q4_K bytes
//   acts    : [num_blocks × 8 × 36]       Q8_1 bytes (pre-quantized by P1.1)
//   output  : [rows] f32
//
// num_blocks = cols / 256.   warp_size=32, nwarps=2 → 64 threads/block.
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32(
    const char*  __restrict__ vx,    // Q4_K weight rows (rows × num_blocks × 144)
    const char*  __restrict__ vy,    // Q8_1 pre-quantized activation row (num_blocks*8*36 B)
    float*       __restrict__ dst,   // [rows]
    int          rows,
    int          num_blocks          // = cols / 256
) {
    const int row0 = blockIdx.x;                 // rows_per_cuda_block = 1
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..63]
    // Initial kbx + stride from C++ mmvq.cu lines 572-583.
    constexpr int blocks_per_iter = 4;           // vdr*nwarps*warp_size/qi
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);         // vdr=2

    // Per-row weight base.
    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;                 // q8_1 blocks per q4_K block = 8
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }

    // Warp-level partial sums → shared-mem buffer (one row per warp − 1) →
    // warp-0 final reduce → lane 0 writes the output row. Same layout as the
    // C++ mmvq template (mmvq.cu lines 594-642).
    __shared__ float tmp_shared[1][1][32];       // [nwarps-1][rows_per_cuda_block][warp_size]
    if (threadIdx.y > 0) {
        tmp_shared[threadIdx.y - 1][0][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    // Warp 0: combine all warp partials, then warp_reduce_sum.
    #pragma unroll
    for (int l = 0; l < 1; ++l) {                // nwarps - 1 = 1
        tmp += tmp_shared[l][0][threadIdx.x];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    }
    if (threadIdx.x == 0) {
        dst[row0] = tmp;
    }
}

// ─── P2.1 ──────────────────────────────────────────────────────────────────
// Q4_K mmvq with ncols_dst=2 — port of `mul_mat_vec_q<Q4_K, ncols_dst=2>`
// (mmvq.cu lines 565-590, the multi-col inner loop).
//
// Same vec_dot, same launch geometry as ncols_dst=1 (block_dim=(32,2,1) = 64
// threads, nwarps=2), but each thread accumulates TWO partial sums — one per
// activation column. The weight row read is SHARED across the 2 outputs,
// so the per-token weight DRAM read effectively halves for batched decode.
// This is the kernel-level unlock for speculative decoding (n-gram draft at
// N=2) and for the multi-token prefill path.
//
// vy layout: two consecutive Q8_1 activation rows packed in the same buffer.
//   col 0 starts at vy + 0
//   col 1 starts at vy + act_stride_bytes  (= num_blocks * 8 * 36)
// dst layout: dst[0..rows] = col 0 results, dst[rows..2*rows] = col 1.
extern "C" __global__ void gemv_q4k_mmvq_n2_q8_1_f32(
    const char*  __restrict__ vx,        // Q4_K weights
    const char*  __restrict__ vy,        // 2 packed Q8_1 activation rows
    unsigned long long act_stride_bytes, // bytes between the 2 activation rows
    float*       __restrict__ dst,       // [2 * rows] f32 output
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;
    const char* vy_col0 = vy;
    const char* vy_col1 = vy + act_stride_bytes;

    // Two partial sums — one per activation column.
    float tmp0 = 0.0f, tmp1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        // SAME weight row read, used twice (against col 0 + col 1 activations).
        // vec_dot_q4_K_q8_1_lane re-reads weight bytes per call but the L1 hit
        // on the second call makes the effective DRAM traffic ~1x weights.
        tmp0 += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                        vy_col0 + (long long)kby * 36, kqs);
        tmp1 += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                        vy_col1 + (long long)kby * 36, kqs);
    }

    // 2-warp reduce → warp 0 → lane 0 writes both outputs.
    __shared__ float sm0[32];
    __shared__ float sm1[32];
    if (threadIdx.y > 0) {
        sm0[threadIdx.x] = tmp0;
        sm1[threadIdx.x] = tmp1;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp0 += sm0[threadIdx.x];
    tmp1 += sm1[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp0 += __shfl_down_sync(0xffffffff, tmp0, o);
        tmp1 += __shfl_down_sync(0xffffffff, tmp1, o);
    }
    if (threadIdx.x == 0) {
        dst[row0]              = tmp0;     // col 0
        dst[(long long)rows + row0] = tmp1;     // col 1
    }
}

// ─── P1.3 ──────────────────────────────────────────────────────────────────
// Fused gate+up with shared Q8_1 input  (mmvq has_fusion=true SwiGLU path)
//
// Reference:  mmvq.cu lines 526-668 (has_fusion fork + GLU switch on line 652).
// Reads the SAME Q8_1 activation buffer twice — once against the gate row,
// once against the up row — then writes silu(gate_dot) * up_dot for the row.
// Saves a launch + a full read of the activation versus running two separate
// mmvq calls + a silu_mul fixup.
//
// Inputs:
//   gate_w / up_w : Q4_K weights, both [rows × num_blocks × 144 B].
//   q8_1_act      : Q8_1 pre-quantized activation row (cols/256 × 8 × 36 B).
//   dst           : [rows] f32, output of silu(gate·x)*(up·x) per row.
extern "C" __global__ void gemv_q4k_mmvq_gate_up_silu_mul_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row = gate_w + (long long)row0 * num_blocks * 144;
    const char* u_row = up_w   + (long long)row0 * num_blocks * 144;

    float tmp_g = 0.0f, tmp_u = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8 = q8_1_act + (long long)kby * 36;
        tmp_g += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8, kqs);
        tmp_u += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8, kqs);
    }

    // Cross-warp partial-sum reduce  (nwarps=2 ⇒ tmp_shared[1][32] per stream).
    __shared__ float sg[32];
    __shared__ float su[32];
    if (threadIdx.y == 1) {
        sg[threadIdx.x] = tmp_g;
        su[threadIdx.x] = tmp_u;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    tmp_g += sg[threadIdx.x];
    tmp_u += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tmp_g += __shfl_down_sync(0xffffffff, tmp_g, o);
        tmp_u += __shfl_down_sync(0xffffffff, tmp_u, o);
    }
    if (threadIdx.x == 0) {
        // SwiGLU = silu(gate_dot) * up_dot
        const float silu_g = tmp_g / (1.0f + __expf(-tmp_g));
        dst[row0] = silu_g * tmp_u;
    }
}

// ─── P2.2 ──────────────────────────────────────────────────────────────────
// Q4_K mmvq fused gate+up with ncols_dst=2 — the FFN-batched kernel that
// unlocks speculative decode at N=2.
//
// Reads ONE pair (gate_row, up_row) of weights, against TWO packed Q8_1
// activation rows. Per output row, computes:
//   gate_dot[c]  = gate_row · act[c]       (c = 0, 1)
//   up_dot[c]    = up_row   · act[c]
//   dst[c][row]  = silu(gate_dot[c]) * up_dot[c]
//
// Weight DRAM read PER OUTPUT TOKEN ≈ half what the ncols_dst=1 version
// does (one weight pair is consumed by 2 output tokens). FFN is ~half of
// per-layer time → expected effective per-token speedup ≈ 1.5× when paired
// with N=2 spec decode (gated on acceptance rate).
//
// Inputs:
//   gate_w / up_w : Q4_K weights, both [rows × num_blocks × 144 B].
//   q8_1_act      : 2 packed Q8_1 activation rows, offset by `act_stride_bytes`.
//   dst           : [2 * rows] f32 — col 0 fills dst[0..rows), col 1 fills [rows..2*rows).
extern "C" __global__ void gemv_q4k_mmvq_n2_gate_up_silu_mul_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;        // [0..63]
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row = gate_w + (long long)row0 * num_blocks * 144;
    const char* u_row = up_w   + (long long)row0 * num_blocks * 144;
    const char* act0  = q8_1_act;
    const char* act1  = q8_1_act + act_stride_bytes;

    // Four partial sums per thread: (gate|up) × (act0|act1).
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8_0 = act0 + (long long)kby * 36;
        const char* bq8_1 = act1 + (long long)kby * 36;
        // Weight row is read ONCE per kbx — the L1 hit on the 2nd/3rd/4th
        // call below covers the 2× activation reuse.
        g0 += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8_0, kqs);
        g1 += vec_dot_q4_K_q8_1_lane(g_row, kbx, bq8_1, kqs);
        u0 += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8_0, kqs);
        u1 += vec_dot_q4_K_q8_1_lane(u_row, kbx, bq8_1, kqs);
    }

    // Two-warp partial-sum reduction (nwarps=2).
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        const float silu_g1 = g1 / (1.0f + __expf(-g1));
        dst[row0]                  = silu_g0 * u0;            // col 0
        dst[(long long)rows + row0] = silu_g1 * u1;           // col 1
    }
}

// ─── T25 ───────────────────────────────────────────────────────────────────
// Q4_K mmvq fused gate+up + SwiGLU with **nrows_per_block=2**.
//
// Independent reimplementation of llama.cpp's mmvq.cu `rows_per_cuda_block=2`
// dispatch for Q4_K fused gate+up. See repo NOTICE — algorithm referenced,
// no source copied.
//
// Why this exists:
//   The 1-row-per-block fused kernel above launches one block per output
//   row. Every block re-reads the SAME activation row from L2 (or DRAM if
//   evicted). On Qwen 2.5 0.5B (intermediate=4864, hidden=896) that's
//   4864 redundant 1 KB activation reads = ~4.8 MB wasted DRAM per FFN.
//   At 24 layers × 297 tok/s baseline the savings show up as ~+10% tps
//   when each block instead handles 2 weight rows from the same activation.
//
// Per thread we now carry FOUR partial sums:
//   g0 = gate_row0 · act,    g1 = gate_row1 · act
//   u0 = up_row0   · act,    u1 = up_row1   · act
// The activation read inside `vec_dot_q4_K_q8_1_lane` is identical across
// the four calls — the L1 cache amortizes it (and on Ada the second/third/
// fourth `vec_dot` call hits in registers after the first iteration warmups).
//
// Grid: (ceil(rows/2), 1, 1)
// Block: (32, 2, 1) — same nwarps=2 layout as the 1-row kernel
//
// Inputs/outputs match `gemv_q4k_mmvq_gate_up_silu_mul_f32`; just `dst`
// gets two writes per block instead of one.
extern "C" __global__ void gemv_q4k_mmvq_gate_up_silu_mul_nrows2_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= rows) return;
    const bool have_row1 = (row0 + 1) < rows;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* g_row0 = gate_w + (long long)(row0    ) * num_blocks * 144;
    const char* g_row1 = gate_w + (long long)(row0 + 1) * num_blocks * 144;
    const char* u_row0 = up_w   + (long long)(row0    ) * num_blocks * 144;
    const char* u_row1 = up_w   + (long long)(row0 + 1) * num_blocks * 144;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        const char* bq8 = q8_1_act + (long long)kby * 36;
        // Activation chunk `bq8` is reused FOUR times here — each
        // `vec_dot_q4_K_q8_1_lane` re-reads the same q8_1 bytes from
        // L1 after the first call warms it.
        g0 += vec_dot_q4_K_q8_1_lane(g_row0, kbx, bq8, kqs);
        u0 += vec_dot_q4_K_q8_1_lane(u_row0, kbx, bq8, kqs);
        if (have_row1) {
            g1 += vec_dot_q4_K_q8_1_lane(g_row1, kbx, bq8, kqs);
            u1 += vec_dot_q4_K_q8_1_lane(u_row1, kbx, bq8, kqs);
        }
    }

    // Cross-warp partial-sum reduction — same nwarps=2 layout as the
    // 1-row kernel; we just have four sums instead of two.
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        dst[row0] = silu_g0 * u0;
        if (have_row1) {
            const float silu_g1 = g1 / (1.0f + __expf(-g1));
            dst[row0 + 1] = silu_g1 * u1;
        }
    }
}

// ─── P1.4 Q5_0 mmvq ──────────────────────────────────────────────────────
//
// Reference:
//   vecdotq.cuh:172-198    (vec_dot_q5_0_q8_1_impl<vdr>)
//   vecdotq.cuh:757-775    (vec_dot_q5_0_q8_1)
//   mmvq.cu                (mul_mat_vec_q template, non-K-quant @ Turing)
//
// Constants (Q5_0): QK5_0=32, QR5_0=2, QI5_0=4, VDR_Q5_0_Q8_1_MMVQ=2.
// Turing @ ncols_dst=1, non-K-quant: nwarps=4, rows_per_cuda_block=1,
//   qi/vdr = 2 → blocks_per_iter = vdr * nwarps * warp_size / qi = 2*4*32/4 = 64.
// kbx_init = tid/2; kqs = vdr*(tid%2) ∈ {0,2}.
//
// Block layout (block_q5_0 in ggml-common.h:218-224):
//   d  : ggml_half  (2 B at offset 0)
//   qh : uint8[4]   (4 B at offset 2)
//   qs : uint8[16]  (16 B at offset 6)
//   total = 22 B / 32 weights.
//
// Per-call vec_dot covers vdr=2 q8_1-ints worth = 16 weights × 2 lanes/block
// → each q5_0 block fully covered.

// Q5_0 vec_dot — port of vecdotq.cuh:172-198 + 757-775.
__device__ __forceinline__ float vec_dot_q5_0_q8_1_lane(
    const char* vbq, int kbx,           // q5_0 row pointer + block index
    const char* vbq8_1,                  // q8_1 row pointer (caller offsets by kby = kbx)
    int iqs                              // 0 or 2 (vdr*(tid%2))
) {
    const char* bq5 = vbq + kbx * 22;

    // d (f16 at offset 0).
    const unsigned short* d_p = (const unsigned short*)bq5;
    const float d5 = f16_to_f32_mmvq(d_p[0]);

    // qh is 4 bytes at offset 2 (2-byte-aligned; needs get_int_b2).
    const int qh_int = get_int_b2(bq5 + 2, 0);

    // qs is 16 bytes at offset 6 (2-byte-aligned, NOT 4-byte) → 4 ints
    // accessed via get_int_b2 indexing.
    int vl[2], vh[2];
    int  u[4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {                 // VDR=2
        vl[i] = get_int_b2(bq5 + 6, iqs + i);
        vh[i] = qh_int >> (4 * (iqs + i));
    }

    // q8_1 qs is 32 bytes (8 ints) at offset 0; ds (half2) at offset 32.
    const int* q8_qs = (const int*)vbq8_1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[2*i+0] = q8_qs[iqs + i];
        u[2*i+1] = q8_qs[iqs + i + 4];            // +QI5_0=4
    }
    const unsigned short* ds = (const unsigned short*)(vbq8_1 + 32);
    const float d8 = f16_to_f32_mmvq(ds[0]);
    const float s8 = f16_to_f32_mmvq(ds[1]);

    // vec_dot_q5_0_q8_1_impl — exact port (vecdotq.cuh:172-198).
    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int vi0 = (vl[i] >>  0) & 0x0F0F0F0F;
        vi0    |= (vh[i] <<  4) & 0x00000010;
        vi0    |= (vh[i] << 11) & 0x00001000;
        vi0    |= (vh[i] << 18) & 0x00100000;
        vi0    |= (vh[i] << 25) & 0x10000000;
        sumi = __dp4a(vi0, u[2*i+0], sumi);

        int vi1 = (vl[i] >>  4) & 0x0F0F0F0F;
        vi1    |= (vh[i] >> 12) & 0x00000010;
        vi1    |= (vh[i] >>  5) & 0x00001000;
        vi1    |= (vh[i] <<  2) & 0x00100000;
        vi1    |= (vh[i] <<  9) & 0x10000000;
        sumi = __dp4a(vi1, u[2*i+1], sumi);
    }
    // Final form: d5 * (sumi * d8 - (16*vdr/QI5_0) * s8) = d5 * (sumi*d8 - 8*s8)
    return d5 * (sumi * d8 - 8.0f * s8);
}

// Q5_0 mmvq dense GEMV. 128 threads = 4 warps × 32.
// Pair of lanes (tid%2 == 0 / 1) cover one q5_0 block with kqs={0,2}.
extern "C" __global__ void gemv_q5_0_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 32
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..127]
    constexpr int blocks_per_iter = 64;                 // vdr*nwarps*warp/qi
    const int kbx_init = tid / 2;
    const int kqs      = 2 * (tid % 2);                 // 0 or 2

    const char* vx_row = vx + (long long)row0 * num_blocks * 22;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;                            // qk/QK8_1 = 32/32 = 1
        tmp += vec_dot_q5_0_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    // 4-warp reduce → warp_0 → lane_0 writes.
    __shared__ float sm[3][32];                         // nwarps-1 = 3
    if (threadIdx.y > 0) {
        sm[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── Q5_0 mmvq fused gate+up (nrows_per_block=2) ─────────────────────────
//
// Same has_fusion=true SwiGLU fusion as the Q4_K kernels above (mmvq.cu
// 526-668), instantiated for Q5_0. Exists because unfusing Q5_0 gate/up
// (two dense mmvq launches + silu_mul) beat the legacy one-warp-per-row
// fused kernel by +46% — but paid for it by quantizing and streaming the
// SAME activation twice per FFN (quantize_q8_1 went to 132 launches/token,
// gemv_q5_0_mmvq to 96). This kernel keeps the mmvq dot path that made the
// unfused route fast while going back to ONE quantize + ONE activation
// stream + ONE launch, and drops the separate silu_mul launch too.
//
// Layout: nwarps=2 (64 threads), NOT the dense Q5_0 kernel's nwarps=4.
// blocks_per_iter = vdr*nwarps*warp/qi = 2*2*32/4 = 32. Gate/up cols on
// models that hit this path are small (Qwen2.5-0.5B: 896 → 28 q5_0
// blocks) — at nwarps=4 half of the 128 threads would never see a block;
// at nwarps=2, 56 of 64 lanes are live.
//
// nrows_per_block=2 (T25 pattern): one block emits rows (2b, 2b+1), so
// each activation chunk is reused FOUR times (gate/up × row0/row1) from
// L1 after the first vec_dot warms it.
extern "C" __global__ void gemv_q5_0_mmvq_gate_up_silu_mul_nrows2_f32(
    const char*  __restrict__ gate_w,
    const char*  __restrict__ up_w,
    const char*  __restrict__ q8_1_act,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks       // = cols / 32
) {
    const int row0 = blockIdx.x * 2;
    if (row0 >= rows) return;
    const bool have_row1 = (row0 + 1) < rows;

    const int tid = 32 * threadIdx.y + threadIdx.x;   // [0..63]
    constexpr int blocks_per_iter = 32;               // vdr*nwarps*warp/qi
    const int kbx_init = tid / 2;
    const int kqs      = 2 * (tid % 2);               // 0 or 2

    const char* g_row0 = gate_w + (long long)(row0    ) * num_blocks * 22;
    const char* g_row1 = gate_w + (long long)(row0 + 1) * num_blocks * 22;
    const char* u_row0 = up_w   + (long long)(row0    ) * num_blocks * 22;
    const char* u_row1 = up_w   + (long long)(row0 + 1) * num_blocks * 22;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        // kby = kbx (qk/QK8_1 = 32/32 = 1), 36 B per q8_1 block.
        const char* bq8 = q8_1_act + (long long)kbx * 36;
        g0 += vec_dot_q5_0_q8_1_lane(g_row0, kbx, bq8, kqs);
        u0 += vec_dot_q5_0_q8_1_lane(u_row0, kbx, bq8, kqs);
        if (have_row1) {
            g1 += vec_dot_q5_0_q8_1_lane(g_row1, kbx, bq8, kqs);
            u1 += vec_dot_q5_0_q8_1_lane(u_row1, kbx, bq8, kqs);
        }
    }

    // Cross-warp partial-sum reduce — same nwarps=2 layout as the Q4_K
    // nrows2 kernel above.
    __shared__ float sg0[32], sg1[32], su0[32], su1[32];
    if (threadIdx.y == 1) {
        sg0[threadIdx.x] = g0;
        sg1[threadIdx.x] = g1;
        su0[threadIdx.x] = u0;
        su1[threadIdx.x] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;
    g0 += sg0[threadIdx.x];
    g1 += sg1[threadIdx.x];
    u0 += su0[threadIdx.x];
    u1 += su1[threadIdx.x];

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        g0 += __shfl_down_sync(0xffffffff, g0, o);
        g1 += __shfl_down_sync(0xffffffff, g1, o);
        u0 += __shfl_down_sync(0xffffffff, u0, o);
        u1 += __shfl_down_sync(0xffffffff, u1, o);
    }
    if (threadIdx.x == 0) {
        const float silu_g0 = g0 / (1.0f + __expf(-g0));
        dst[row0] = silu_g0 * u0;
        if (have_row1) {
            const float silu_g1 = g1 / (1.0f + __expf(-g1));
            dst[row0 + 1] = silu_g1 * u1;
        }
    }
}

// ─── P1.4 Q6_K mmvq ──────────────────────────────────────────────────────
//
// Reference:
//   vecdotq.cuh:624-644    (vec_dot_q6_K_q8_1_impl_mmvq)
//   vecdotq.cuh:956-980    (vec_dot_q6_K_q8_1)
//
// Constants (Q6_K): QK_K=256, QR6_K=2, QI6_K=32, VDR_Q6_K_Q8_1_MMVQ=1.
// Turing K-quant @ ncols_dst=1: nwarps=2, rows_per_cuda_block=1,
//   qi/vdr = 32 → blocks_per_iter = 1*2*32/32 = 2.
// kbx_init = tid/32 (warp_id); kqs = vdr*(tid%32) = tid%32 ∈ [0,31].
//
// Block layout (block_q6_K in ggml-common.h:352-360):
//   ql      : uint8[128]  (lower 4 bits, offset 0)
//   qh      : uint8[64]   (upper 2 bits, offset 128)
//   scales  : int8[16]    (signed scales, offset 192)
//   d       : ggml_half   (offset 208)
//   total = 210 B / 256 weights.
__device__ __forceinline__ float vec_dot_q6_K_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,                  // base Q8_1 ptr (caller offsets by kby = kbx*8)
    int iqs                              // tid % 32 ∈ [0..31]
) {
    const char* bq6 = vbq + kbx * 210;        // 210 % 4 != 0 — bq6 is only 2-byte aligned.

    const int bq8_offset   = 2 * 2 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift     = 2 * ((iqs % 16) / 8);

    // All int reads via get_int_b2 to tolerate the 2-byte block stride.
    const int vl = get_int_b2(bq6, iqs);
    const int vh = get_int_b2(bq6 + 128, 8 * (iqs / 16) + (iqs % 16) % 8) >> vh_shift;

    // scales (16 int8 at offset 192) — byte access, alignment-agnostic.
    const signed char* scales = (const signed char*)(bq6 + 192) + scale_offset;

    // d at offset 208 (f16) — 2-byte access, alignment-agnostic.
    const unsigned short* d_p = (const unsigned short*)(bq6 + 208);
    const float d = f16_to_f32_mmvq(d_p[0]);

    int   u[2];
    float d8[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {            // QR6_K = 2
        // Each Q8_1 block is 36 B (4-byte aligned), so bq8i is 4-byte aligned
        // and `(int*)bq8i` is safe. Kept as get_int_b2 for symmetry / future
        // tolerance if the buffer is ever re-laid-out.
        const char* bq8i = vbq8_1 + (bq8_offset + 2*i) * 36;
        u[i] = get_int_b2(bq8i, iqs % 8);    // iqs % QI8_1
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);
    }

    // vec_dot_q6_K_q8_1_impl_mmvq — exact port (vecdotq.cuh:624-644).
    float sumf = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = (int)scales[4*i];
        const int vil = (vl >> (4*i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4*i)) << 4) & 0x30303030;
        const int vi  = __vsubss4((vil | vih), 0x20202020);     // - 32 element-wise
        sumf += d8[i] * (float)(__dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

// ─── Q8_0 mmvq ──────────────────────────────────────────────────────────
//
// Reference:  vecdotq.cuh:243-255 (vec_dot_q8_0_q8_1_impl), 797-811 (wrapper).
//
// Constants: QK8_0=32, QR8_0=1, QI8_0=8, VDR_Q8_0_Q8_1_MMVQ=2.
// nwarps=4 @ Turing/Ada non-K-quant, ncols_dst=1, rows_per_cuda_block=1.
//   qi/vdr = 4 → blocks_per_iter = vdr*nwarps*warp_size/qi = 2*4*32/8 = 32.
//   kbx_init = tid / 4; kqs = vdr * (tid % 4) ∈ {0,2,4,6}.
//
// Block layout (block_q8_0 in ggml-common.h:241-246):
//   d  : ggml_half  (2 B at offset 0)
//   qs : int8[32]   (32 B at offset 2)
//   total = 34 B / 32 weights. 2-byte aligned only — reads via get_int_b2.
__device__ __forceinline__ float vec_dot_q8_0_q8_1_lane(
    const char* vbq, int kbx,
    const char* vbq8_1,                  // q8_1 block ptr (caller offsets by kby = kbx)
    int iqs                              // 0, 2, 4, or 6 = vdr*(tid%4)
) {
    const char* bq8 = vbq + kbx * 34;

    // d at offset 0 (2-byte aligned read).
    const unsigned short* d_p = (const unsigned short*)bq8;
    const float dw = f16_to_f32_mmvq(d_p[0]);

    // qs at offset 2 — read 2 ints (vdr=2) starting at iqs.
    int v[2];
    int u[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        v[i] = get_int_b2(bq8 + 2, iqs + i);
    }

    // Q8_1 qs is 32 bytes (8 ints) at offset 0; ds at offset 32.
    const int* q8_1_qs = (const int*)vbq8_1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = q8_1_qs[iqs + i];
    }
    const unsigned short* ds = (const unsigned short*)(vbq8_1 + 32);
    const float da = f16_to_f32_mmvq(ds[0]);

    int sumi = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        sumi = __dp4a(v[i], u[i], sumi);
    }
    return dw * da * (float)sumi;
}

extern "C" __global__ void gemv_q8_0_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 32
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..127]
    constexpr int blocks_per_iter = 32;
    const int kbx_init = tid / 4;
    const int kqs      = 2 * (tid % 4);

    const char* vx_row = vx + (long long)row0 * num_blocks * 34;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;                            // qk/QK8_1 = 32/32 = 1
        tmp += vec_dot_q8_0_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float sm[3][32];
    if (threadIdx.y > 0) sm[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── P1.5 Q4_K MoE mmvq (mul_mat_id variant) ────────────────────────────
//
// Reference:  mmvq.cu lines 510-512  (channel_x = ids[channel_dst] for
//             ncols_dst==1 && ids != nullptr — the expert-indirect path).
//
// Same Q4_K dot product as gemv_q4k_mmvq_q8_1_f32 but the weight pointer is
// offset by `ids[k_idx] * expert_stride` first. Lets the MoE forward loop
// run one mmvq launch per (k, projection) instead of routing through the
// slower gemv_bigrows_256_id_f32 path.
extern "C" __global__ void gemv_q4k_mmvq_id_q8_1_f32(
    const char*  __restrict__ vx,                  // expert slab base
    const char*  __restrict__ vy,                  // Q8_1 activation
    const int*   __restrict__ ids,                 // selected expert ids
    int                       k_idx,
    unsigned long long        expert_stride,       // bytes per expert
    float*       __restrict__ dst,
    int                       rows,
    int                       num_blocks
) {
    // Pick the right expert's weight slab.
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;

    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx_expert + (long long)row0 * num_blocks * 144;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float tmp_shared[1][32];
    if (threadIdx.y > 0) tmp_shared[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += tmp_shared[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}


// ─── MoE batched weighted accumulate (member list) ───────────────────────
//
//   acc      [n_tok * n]                  per-token accumulator
//   inp      [ncols * n]                  expert outputs, column c = one member
//   w        [n_tok * n_used]             router weights, (token, slot)
//   members  [n_members]                  packed t*n_used + kx per member
//
// Accumulates column `col` ONLY into the tokens that actually selected this
// expert — the member list, not every token in the batch. (Looping over all
// n_tok would cross-contaminate: token t would pick up experts it never routed
// to, and the error grows with the token's index.)
extern "C" __global__ void moe_scale_accum_batch_f32(
    float*       __restrict__ acc,
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const int*   __restrict__ members,
    int                      member_off,
    int                      col,
    int                      n_members,
    int                      n_used,
    int                      n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_members * n;
    if (idx >= total) return;
    const int c = idx / n;
    const int r = idx - c * n;
    const int m = members[member_off + c];
    const int t = m / n_used;
    const int kx = m - t * n_used;
    acc[(long long)t * n + r] += w[(long long)t * n_used + kx] * inp[(long long)col * n + r];
}



// Q6_K mmvq dense GEMV. 64 threads = 2 warps × 32. blocks_per_iter = 2.
extern "C" __global__ void gemv_q6k_mmvq_q8_1_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks        // = cols / 256
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;     // [0..63]
    constexpr int blocks_per_iter = 2;
    const int kbx_init = tid / 32;
    const int kqs      = tid % 32;                      // vdr=1

    const char* vx_row = vx + (long long)row0 * num_blocks * 210;

    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;                        // qk/QK8_1 = 256/32 = 8
        tmp += vec_dot_q6_K_q8_1_lane(vx_row, kbx,
                                       vy + (long long)kby * 36, kqs);
    }

    __shared__ float sm[1][32];
    if (threadIdx.y > 0) sm[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += sm[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] = tmp;
}

// ─── P5 Persistent FFN — down_proj + residual fused into one launch ──────────
//
// Identical dot-product math to the dense gemv_*_mmvq_q8_1_f32 kernels above,
// but the final write is `dst[row] += tmp` instead of `dst[row] = tmp`. This
// lets the dense-FFN down projection write straight into the residual buffer
// (`hidden`), eliminating the separate add_f32 launch + its full hidden-dim
// read+write of VRAM. Each CUDA block owns one output row (grid = rows), so the
// `+=` has a single writer per element — no atomics, no race. Used only when
// the layer has no post-FFN norm (Gemma2/3 sandwich norm keeps the split path).
extern "C" __global__ void gemv_q4k_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);
    const char* vx_row = vx + (long long)row0 * num_blocks * 144;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q4_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float tmp_shared[1][1][32];
    if (threadIdx.y > 0) tmp_shared[threadIdx.y - 1][0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 1; ++l) tmp += tmp_shared[l][0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

extern "C" __global__ void gemv_q6k_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 2;
    const int kbx_init = tid / 32;
    const int kqs      = tid % 32;
    const char* vx_row = vx + (long long)row0 * num_blocks * 210;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;
        tmp += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float sm[1][32];
    if (threadIdx.y > 0) sm[0][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    tmp += sm[0][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

extern "C" __global__ void gemv_q8_0_mmvq_q8_1_f32_radd(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 32;
    const int kbx_init = tid / 4;
    const int kqs      = 2 * (tid % 4);
    const char* vx_row = vx + (long long)row0 * num_blocks * 34;
    float tmp = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx;
        tmp += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy + (long long)kby * 36, kqs);
    }
    __shared__ float sm[3][32];
    if (threadIdx.y > 0) sm[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sm[l][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tmp += __shfl_down_sync(0xffffffff, tmp, o);
    if (threadIdx.x == 0) dst[row0] += tmp;
}

// ─── MMQ-style batched prefill primitive ─────────────────────────────────────
// gemv_q4k_mmvq_ncols_f32 — N-token batched Q4_K GEMM.
//
// Generalizes the n2 kernel to an arbitrary column count (1..MMVQ_MAX_NCOLS).
// The decisive change vs. calling the GEMV N times: each Q4_K weight block's
// decoded components (v[2], 6-bit scales sc[2]/mins m[2], dm.x/dm.y) are
// extracted ONCE per kbx iteration and then reused across every activation
// column. So an N-token prompt reads each weight byte from DRAM ~1x instead of
// ~Nx — this is the prefill win (weights read once, not once per token).
//
//   vx                : Q4_K weights  [rows × num_blocks × 144]
//   vy                : N packed Q8_1 columns, base of column 0
//   act_stride_bytes  : byte stride between consecutive activation columns
//   dst               : [ncols × rows] f32, column-major over rows
//                       (dst[c*rows + row] = weight_row · activation_col_c)
//   rows, num_blocks  : geometry; num_blocks = cols/256
//   ncols             : live column count, 1..MMVQ_MAX_NCOLS
//
// Launch: grid = (rows,1,1)  block = (32, 2, 1)   (nwarps=2, blocks_per_iter=4)
// Per-thread register array width (float tmp[MMVQ_MAX_NCOLS]) and the shared
// reduction staging width. Must be >= PREFILL_MAX_N on the Rust side; the
// batched prefill's eligibility screen assumes they match.
//
// Cost of raising it: MMVQ_MAX_NCOLS registers per thread, plus the cross-warp
// reduction below iterates the FULL width rather than the live `ncols`, so a
// short tail chunk pays for the unused lanes. The main accumulate loop does
// honor `ncols`, which is where the time actually goes.
#ifndef MMVQ_MAX_NCOLS
#define MMVQ_MAX_NCOLS 8
#endif

// Activation-only half of the Q4_K·Q8_1 dot: weight-derived v/sc/m/dm are
// passed in (extracted once by the caller); this only touches the Q8_1 column.
//   vbq8_1 : already shifted to (column base + kby*36) by the caller.
__device__ __forceinline__ float vec_dot_q4_K_q8_1_act(
    const int* v, const unsigned char* sc, const unsigned char* m,
    float dm_x, float dm_y, int bq8_offset,
    const char* vbq8_1, int iqs
) {
    int u[4];
    float d8[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const char* bq8i = vbq8_1 + (bq8_offset + i) * 36;
        const unsigned short* ds = (const unsigned short*)(bq8i + 32);
        d8[i] = f16_to_f32_mmvq(ds[0]);
        const int* q8 = (const int*)bq8i + ((iqs/2) % 4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm_x, dm_y, d8);
}

template <int NC>
__device__ __forceinline__ void gemv_q4k_mmvq_ncols_f32_body(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx + (long long)row0 * num_blocks * 144;

    float tmp[NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c) tmp[c] = 0.0f;

    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;

        // ---- weight decode: ONCE per block, reused across all columns ----
        const char* bq4_K = vx_row + kbx * 144;
        const int bq8_offset = 2 * ((kqs/2) / 4);
        const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((kqs/2) % 4));
        int v[2]; v[0] = q4[0]; v[1] = q4[4];
        const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
        unsigned short aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j+0] & 0x3f3f;
            aux[1] = scales[j+2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
        }
        const unsigned char* sc = (const unsigned char*)aux;
        const unsigned char* m  = sc + 2;
        const unsigned short* dm = (const unsigned short*)bq4_K;
        const float dm_x = f16_to_f32_mmvq(dm[0]);
        const float dm_y = f16_to_f32_mmvq(dm[1]);

        // ---- accumulate against each activation column ----
        for (int c = 0; c < NC; ++c) {
            const char* vy_col = vy + (long long)c * act_stride_bytes
                                    + (long long)kby * 36;
            tmp[c] += vec_dot_q4_K_q8_1_act(v, sc, m, dm_x, dm_y,
                                            bq8_offset, vy_col, kqs);
        }
    }

    // 2-warp reduce → warp 0 → lane 0 writes all columns for this row.
    __shared__ float sm[NC][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) sm[c][threadIdx.x] = tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c = 0; c < NC; ++c) tmp[c] += sm[c][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int c = 0; c < NC; ++c)
            tmp[c] += __shfl_down_sync(0xffffffff, tmp[c], o);
    }
    if (threadIdx.x == 0) {
        for (int c = 0; c < NC; ++c)
            dst[(long long)c * rows + row0] = tmp[c];
    }
}

// Column count as a template constant: a runtime `ncols` loop indexing
// tmp[] forced the accumulators into local memory (measured: 2 columns
// cost 1.8x one column instead of ~1.1x).
extern "C" __global__ void gemv_q4k_mmvq_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks,
    int ncols
) {
    if ((int)blockIdx.x >= rows) return;
    switch (ncols) {
    case 1: gemv_q4k_mmvq_ncols_f32_body<1>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 2: gemv_q4k_mmvq_ncols_f32_body<2>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 3: gemv_q4k_mmvq_ncols_f32_body<3>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 4: gemv_q4k_mmvq_ncols_f32_body<4>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 5: gemv_q4k_mmvq_ncols_f32_body<5>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 6: gemv_q4k_mmvq_ncols_f32_body<6>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 7: gemv_q4k_mmvq_ncols_f32_body<7>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 8: gemv_q4k_mmvq_ncols_f32_body<8>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    default: break;
    }
}

// Q6_K sibling of gemv_q4k_mmvq_id_ncols_f32. Ornith-style models ship
// gate/up = Q4_K but down = Q6_K, so the batched MoE needs BOTH — the Q4_K-only
// version silently bails on every real qwen35moe checkpoint.
// Q6_K re-derives its ql/qh per block inside vec_dot_q6_K_q8_1_lane, so there is
// nothing to hoist out of the column loop here (unlike Q4_K); the win still
// comes from reading the slab once per group instead of once per token.
extern "C" __global__ void gemv_q6k_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 2;
    const int kbx_init = tid/32;
    const int kqs = tid%32;
    const char* vx_row = vx_expert + (long long)row0*num_blocks*210;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx*8;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[1][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[0][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[0][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff, tmp[c], o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}


// Slot-indirect + N-column sibling of `gemv_q5_0_mmvq_ncols_f32`, generated from it so the two
// stay in lockstep. Lets one cached expert serve several batched tokens
// with a single weight pass.
extern "C" __global__ void gemv_q5_0_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 64;
    const int kbx_init = tid/2;
    const int kqs = 2*(tid%2);
    const char* vx_row = vx_expert + (long long)row0*num_blocks*22;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q5_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

// Slot-indirect + N-column sibling of `gemv_q8_0_mmvq_ncols_f32`, generated from it so the two
// stay in lockstep. Lets one cached expert serve several batched tokens
// with a single weight pass.
extern "C" __global__ void gemv_q8_0_mmvq_id_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    const int* __restrict__ ids, int k_idx, unsigned long long expert_stride,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 32;
    const int kbx_init = tid/4;
    const int kqs = 2*(tid%4);
    const char* vx_row = vx_expert + (long long)row0*num_blocks*34;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}
// ─── MoE batched: slot-indirect AND N-token (the continuous-batching kernel) ──
//
// Merges the two mechanisms the MoE forward needs but which previously existed
// only separately:
//   * `gemv_q4k_mmvq_id_q8_1_f32`      — weight slab chosen from ids[k_idx]
//   * `gemv_q4k_mmvq_ncols_f32`        — N activation columns, weights read ~1x
//
// Continuous batching needs both at once: several sequences (one token each) can
// select the SAME expert, and that expert's slab must be read from DRAM once and
// reused across every column that wants it. The weight decode (v/sc/m/dm) is
// hoisted out of the column loop exactly as in the ncols kernel, so an expert
// serving c tokens costs ~1 weight pass instead of c.
//
//   vx                : expert pool base (slot s slab at vx + s*expert_stride)
//   vy                : Q8_1 activation columns, base of column 0
//   ids, k_idx        : slot table + index selecting this expert's slab
//   expert_stride     : bytes per slot
//   act_stride_bytes  : byte stride between activation columns
//   dst               : [ncols × rows] f32, column-major (dst[c*rows + row])
//   ncols             : live column count, 1..MMVQ_MAX_NCOLS
//
// Launch: grid = (rows,1,1)  block = (32, 2, 1)
extern "C" __global__ void gemv_q4k_mmvq_id_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    const int*   __restrict__ ids,
    int                       k_idx,
    unsigned long long        expert_stride,
    unsigned long long        act_stride_bytes,
    float*       __restrict__ dst,
    int                       rows,
    int                       num_blocks,
    int                       ncols
) {
    const char* vx_expert = vx + (unsigned long long)ids[k_idx] * expert_stride;

    const int row0 = blockIdx.x;
    if (row0 >= rows) return;

    const int tid = 32 * threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 4;
    const int kbx_init = tid / 16;
    const int kqs      = 2 * (tid % 16);

    const char* vx_row = vx_expert + (long long)row0 * num_blocks * 144;

    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) tmp[c] = 0.0f;

    for (int kbx = kbx_init; kbx < num_blocks; kbx += blocks_per_iter) {
        const int kby = kbx * 8;

        // ---- weight decode: ONCE per block, reused across all columns ----
        const char* bq4_K = vx_row + kbx * 144;
        const int bq8_offset = 2 * ((kqs/2) / 4);
        const int* q4 = (const int*)(bq4_K + 16 + 16*bq8_offset + 4*((kqs/2) % 4));
        int v[2]; v[0] = q4[0]; v[1] = q4[4];
        const unsigned short* scales = (const unsigned short*)(bq4_K + 4);
        unsigned short aux[2];
        const int j = bq8_offset / 2;
        if (j < 2) {
            aux[0] = scales[j+0] & 0x3f3f;
            aux[1] = scales[j+2] & 0x3f3f;
        } else {
            aux[0] = ((scales[j+2] >> 0) & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
            aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j  ] & 0xc0c0) >> 2);
        }
        const unsigned char* sc = (const unsigned char*)aux;
        const unsigned char* m  = sc + 2;
        const unsigned short* dm = (const unsigned short*)bq4_K;
        const float dm_x = f16_to_f32_mmvq(dm[0]);
        const float dm_y = f16_to_f32_mmvq(dm[1]);

        for (int c = 0; c < ncols; ++c) {
            const char* vy_col = vy + (long long)c * act_stride_bytes
                                    + (long long)kby * 36;
            tmp[c] += vec_dot_q4_K_q8_1_act(v, sc, m, dm_x, dm_y,
                                            bq8_offset, vy_col, kqs);
        }
    }

    __shared__ float sm[MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) sm[c][threadIdx.x] = tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c = 0; c < MMVQ_MAX_NCOLS; ++c) tmp[c] += sm[c][threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int c = 0; c < MMVQ_MAX_NCOLS; ++c)
            tmp[c] += __shfl_down_sync(0xffffffff, tmp[c], o);
    }
    if (threadIdx.x == 0) {
        for (int c = 0; c < ncols; ++c)
            dst[(long long)c * rows + row0] = tmp[c];
    }
}

// ─── N-token batched GEMM for the remaining stable formats ───────────────────
// Same weights-read-~1x-via-L1 strategy as the n2 kernel, generalized to
// MMVQ_MAX_NCOLS columns. Each reuses the exact, already-validated single-column
// vec_dot_*_lane helper, looped over the activation columns. Output is
// column-major: dst[c*rows + row]. Reduction width matches each format's
// single-column kernel (Q5_0/Q8_0 nwarps=4, Q6_K nwarps=2).

extern "C" __global__ void gemv_q5_0_mmvq_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 64;
    const int kbx_init = tid/2;
    const int kqs = 2*(tid%2);
    const char* vx_row = vx + (long long)row0*num_blocks*22;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q5_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

extern "C" __global__ void gemv_q8_0_mmvq_ncols_f32(
    const char* __restrict__ vx, const char* __restrict__ vy,
    unsigned long long act_stride_bytes, float* __restrict__ dst,
    int rows, int num_blocks, int ncols
) {
    const int row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 32;
    const int kbx_init = tid/4;
    const int kqs = 2*(tid%4);
    const char* vx_row = vx + (long long)row0*num_blocks*34;
    float tmp[MMVQ_MAX_NCOLS];
    #pragma unroll
    for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx;
        for (int c=0;c<ncols;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q8_0_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[3][MMVQ_MAX_NCOLS][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) sm[threadIdx.y-1][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int l=0;l<3;++l)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=sm[l][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<MMVQ_MAX_NCOLS;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<ncols;++c) dst[(long long)c*rows+row0]=tmp[c];
}

template <int NC>
__device__ __forceinline__ void gemv_q6k_mmvq_ncols_f32_body(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks
) {
    const int row0 = blockIdx.x;
    const int tid = 32*threadIdx.y + threadIdx.x;
    constexpr int blocks_per_iter = 2;
    const int kbx_init = tid/32;
    const int kqs = tid%32;
    const char* vx_row = vx + (long long)row0*num_blocks*210;
    float tmp[NC];
    #pragma unroll
    for (int c=0;c<NC;++c) tmp[c]=0.0f;
    for (int kbx=kbx_init; kbx<num_blocks; kbx+=blocks_per_iter) {
        const int kby = kbx*8;
        for (int c=0;c<NC;++c) {
            const char* vy_col = vy + (long long)c*act_stride_bytes + (long long)kby*36;
            tmp[c] += vec_dot_q6_K_q8_1_lane(vx_row, kbx, vy_col, kqs);
        }
    }
    __shared__ float sm[1][NC][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int c=0;c<NC;++c) sm[0][c][threadIdx.x]=tmp[c];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int c=0;c<NC;++c) tmp[c]+=sm[0][c][threadIdx.x];
    #pragma unroll
    for (int o=16;o>0;o>>=1)
        #pragma unroll
        for (int c=0;c<NC;++c) tmp[c]+=__shfl_down_sync(0xffffffff,tmp[c],o);
    if (threadIdx.x==0)
        for (int c=0;c<NC;++c) dst[(long long)c*rows+row0]=tmp[c];
}

// Column count as a template constant: a runtime `ncols` loop indexing
// tmp[] forced the accumulators into local memory (measured: 2 columns
// cost 1.8x one column instead of ~1.1x).
extern "C" __global__ void gemv_q6k_mmvq_ncols_f32(
    const char*  __restrict__ vx,
    const char*  __restrict__ vy,
    unsigned long long act_stride_bytes,
    float*       __restrict__ dst,
    int          rows,
    int          num_blocks,
    int ncols
) {
    if ((int)blockIdx.x >= rows) return;
    switch (ncols) {
    case 1: gemv_q6k_mmvq_ncols_f32_body<1>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 2: gemv_q6k_mmvq_ncols_f32_body<2>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 3: gemv_q6k_mmvq_ncols_f32_body<3>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 4: gemv_q6k_mmvq_ncols_f32_body<4>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 5: gemv_q6k_mmvq_ncols_f32_body<5>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 6: gemv_q6k_mmvq_ncols_f32_body<6>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 7: gemv_q6k_mmvq_ncols_f32_body<7>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    case 8: gemv_q6k_mmvq_ncols_f32_body<8>(vx, vy, act_stride_bytes, dst, rows, num_blocks); break;
    default: break;
    }
}

// ─── Decode MoE: all routed experts of a layer per launch ───────────────
// grid.y = expert slot index kx (0..n_used); slots[kx] < 0 = not on GPU
// (host-deferred) and is skipped. Same per-row dot products as
// gemv_q4k_mmvq_id_q8_1_f32 / gemv_q6k_mmvq_q8_1_f32; one launch replaces
// n_used of them, so a 512-row expert GEMV no longer leaves most SMs idle.

// inter[kx*rows + r] = silu(gate_r . x) * (up_r . x) for every selected expert.
extern "C" __global__ void moe_gate_up_silu_q4k_ids(
    const char* __restrict__ gate_pool, const char* __restrict__ up_pool,
    const char* __restrict__ vy, const int* __restrict__ slots,
    unsigned long long g_stride, unsigned long long u_stride,
    float* __restrict__ inter, int rows, int num_blocks
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = gate_pool + (unsigned long long)slot * g_stride + (long long)row0 * num_blocks * 144;
    const char* ur = up_pool   + (unsigned long long)slot * u_stride + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

// out[kx*rows + r] = down_r . inter_kx  (Q4_K experts; vy row kx at kx*vy_stride bytes).
extern "C" __global__ void moe_down_q4k_ids(
    const char* __restrict__ pool, const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long stride, float* __restrict__ out, int rows, int num_blocks, int vy_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* vr = pool + (unsigned long long)slot * stride + (long long)row0 * num_blocks * 144;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4)
        t += vec_dot_q4_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// Same for Q6_K experts (210-byte superblocks, vdr=1 lane split).
extern "C" __global__ void moe_down_q6k_ids(
    const char* __restrict__ pool, const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long stride, float* __restrict__ out, int rows, int num_blocks, int vy_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 32, kqs = tid % 32;
    const char* vr = pool + (unsigned long long)slot * stride + (long long)row0 * num_blocks * 210;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 2)
        t += vec_dot_q6_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// Verify-window form: grid.y = m * n_per_col (column, slot) pairs; pair kx
// reads column kx / n_per_col of the Q8_1 activations at vy_col_stride bytes.
// Each pair's dot products are moe_gate_up_silu_q4k_ids's, so every column is
// bit-identical to the single-token decode step.
extern "C" __global__ void moe_gate_up_silu_q4k_ids_cols(
    const char* __restrict__ gate_pool, const char* __restrict__ up_pool,
    const char* __restrict__ vy_all, const int* __restrict__ slots,
    unsigned long long g_stride, unsigned long long u_stride,
    float* __restrict__ inter, int rows, int num_blocks, int n_per_col, long long vy_col_stride
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    const int slot = slots[kx];
    if (slot < 0 || row0 >= rows) return;
    const char* vy = vy_all + (long long)(kx / n_per_col) * vy_col_stride;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = gate_pool + (unsigned long long)slot * g_stride + (long long)row0 * num_blocks * 144;
    const char* ur = up_pool   + (unsigned long long)slot * u_stride + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

// Verify-window weighted sum: blockIdx.y = column c, its pairs are
// [c*n_used, (c+1)*n_used). Same rule as moe_weighted_sum_add_f32.
extern "C" __global__ void moe_weighted_sum_add_cols_f32(
    float* __restrict__ hidden, const float* __restrict__ eout, const float* __restrict__ w,
    const int* __restrict__ slots, int n_used, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = 0; k < n_used; k++) {
        const int kx = c * n_used + k;
        if (slots[kx] < 0) continue;
        const float a = w[kx] * eout[(long long)kx * n + i];
        s += isfinite(a) ? a : 0.0f;
    }
    hidden[(long long)c * n + i] += s;
}

// ─── Verify-window doorbell (Strata core/verify.cpp) ─────────────────────
// Inside ONE captured graph, each MoE layer publishes its routing to mapped
// host memory and rings a sequence word; a host thread computes the misses
// and raises a flag the GPU spins on. No stream sync, no relaunch per layer.

// slots[i] = VRAM slot of expert ids[i] in this layer, or -1 (a miss).
extern "C" __global__ void vg_resolve_slots(const int* __restrict__ ids, const int* __restrict__ table,
                                            int table_off, int n_expert, int* __restrict__ slots, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    slots[i] = (e >= 0 && e < n_expert) ? table[table_off + e] : -1;
}

// Copy n_x floats of x and n_p (ids, w, slots) to the mapped region, then
// make them visible to the host before the ring kernel that follows.
extern "C" __global__ void vg_publish(const float* __restrict__ x, int n_x,
                                      const int* __restrict__ ids, const float* __restrict__ w,
                                      const int* __restrict__ slots, int n_p,
                                      float* hx, int* hids, float* hw, int* hslots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_x) hx[i] = x[i];
    if (i < n_p) { hids[i] = ids[i]; hw[i] = w[i]; hslots[i] = slots[i]; }
    __threadfence_system();
}

extern "C" __global__ void vg_ring(volatile unsigned int* seq, unsigned int v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { __threadfence_system(); *seq = v; __threadfence_system(); }
}

// Spin until the host raised `flag` to at least v.
extern "C" __global__ void vg_wait(const volatile unsigned int* flag, unsigned int v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*flag < v) { __nanosleep(2000); }
    }
    __threadfence_system();
}

// hidden[i] += acc[i], acc in mapped host memory (the host's expert sum).
extern "C" __global__ void vg_add_mapped(float* __restrict__ hidden, const volatile float* acc, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] += acc[i];
}

// hidden[i] += sum_kx w[kx] * eout[kx*n + i] over GPU-resident experts, with
// moe_scale_accum_f32's rule: a non-finite contribution is dropped.
extern "C" __global__ void moe_weighted_sum_add_f32(
    float* __restrict__ hidden, const float* __restrict__ eout, const float* __restrict__ w,
    const int* __restrict__ slots, int n_used, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int kx = 0; kx < n_used; kx++) {
        if (slots[kx] < 0) continue;
        const float a = w[kx] * eout[(long long)kx * n + i];
        s += isfinite(a) ? a : 0.0f;
    }
    hidden[i] += s;
}

// ─── Zero-copy decode MoE ───────────────────────────────────────────────
// Each selected expert's weights are read through a pointer: its VRAM pool
// slot when resident, else its slab in page-locked host RAM (mapped into the
// device address space), read over PCIe by the same kernels. No host sync is
// needed to route a token, so the whole decode step can run as one graph.
// ptrs = [gate x n_used | up x n_used | down x n_used]; miss[miss_off + k] =
// expert id e on a miss (the host promotes between tokens), -(e + 2) on a hit
// (the host refreshes its LRU/LFU bookkeeping);
// slots_out[k] = 0 so moe_weighted_sum_add_f32 counts every expert.
extern "C" __global__ void moe_resolve_ptrs(
    const int* __restrict__ ids, const int* __restrict__ table, int table_off, int n_used, int n_expert, int n_slots,
    unsigned long long gpool, unsigned long long upool, unsigned long long dpool,
    unsigned long long gps, unsigned long long ups, unsigned long long dps,
    unsigned long long ghost, unsigned long long uhost, unsigned long long dhost,
    unsigned long long ghs, unsigned long long uhs, unsigned long long dhs,
    unsigned long long* __restrict__ ptrs, int* __restrict__ slots_out,
    int* __restrict__ miss, int miss_off
) {
    const int k = threadIdx.x;
    if (k >= n_used) return;
    int e = ids[k];
    if (e < 0 || e >= n_expert) e = 0;
    const int s = table[table_off + e];
    const bool hit = s > 0 && s < n_slots;
    ptrs[k]              = hit ? gpool + (unsigned long long)s * gps : ghost + (unsigned long long)e * ghs;
    ptrs[n_used + k]     = hit ? upool + (unsigned long long)s * ups : uhost + (unsigned long long)e * uhs;
    ptrs[2 * n_used + k] = hit ? dpool + (unsigned long long)s * dps : dhost + (unsigned long long)e * dhs;
    miss[miss_off + k] = hit ? -(e + 2) : e;
    slots_out[k] = 0;
}

extern "C" __global__ void moe_gate_up_silu_q4k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy,
    float* __restrict__ inter, int rows, int num_blocks, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* gr = (const char*)ptrs[kx] + (long long)row0 * num_blocks * 144;
    const char* ur = (const char*)ptrs[n_used + kx] + (long long)row0 * num_blocks * 144;
    float tg = 0.0f, tu = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4) {
        const char* a = vy + (long long)(kbx * 8) * 36;
        tg += vec_dot_q4_K_q8_1_lane(gr, kbx, a, kqs);
        tu += vec_dot_q4_K_q8_1_lane(ur, kbx, a, kqs);
    }
    __shared__ float sg[32], su[32];
    if (threadIdx.y > 0) { sg[threadIdx.x] = tg; su[threadIdx.x] = tu; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    tg += sg[threadIdx.x]; tu += su[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tg += __shfl_down_sync(0xffffffff, tg, o);
        tu += __shfl_down_sync(0xffffffff, tu, o);
    }
    if (threadIdx.x == 0) inter[(long long)kx * rows + row0] = tg / (1.0f + __expf(-tg)) * tu;
}

extern "C" __global__ void moe_down_q4k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy_all,
    float* __restrict__ out, int rows, int num_blocks, int vy_stride, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 16, kqs = 2 * (tid % 16);
    const char* vr = (const char*)ptrs[2 * n_used + kx] + (long long)row0 * num_blocks * 144;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 4)
        t += vec_dot_q4_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

extern "C" __global__ void moe_down_q6k_ptrs(
    const unsigned long long* __restrict__ ptrs, const char* __restrict__ vy_all,
    float* __restrict__ out, int rows, int num_blocks, int vy_stride, int n_used
) {
    const int kx = blockIdx.y, row0 = blockIdx.x;
    if (row0 >= rows) return;
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int kbx_init = tid / 32, kqs = tid % 32;
    const char* vr = (const char*)ptrs[2 * n_used + kx] + (long long)row0 * num_blocks * 210;
    const char* vy = vy_all + (long long)kx * vy_stride;
    float t = 0.0f;
    for (int kbx = kbx_init; kbx < num_blocks; kbx += 2)
        t += vec_dot_q6_K_q8_1_lane(vr, kbx, vy + (long long)(kbx * 8) * 36, kqs);
    __shared__ float sm[32];
    if (threadIdx.y > 0) sm[threadIdx.x] = t;
    __syncthreads();
    if (threadIdx.y > 0) return;
    t += sm[threadIdx.x];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) out[(long long)kx * rows + row0] = t;
}

// ─── Mapped doorbell (Basalt's non-sync, non-D2H handshake) ─────────────
// The host expert pool needs the activation, the router's ids and the routing
// weights. The default path gets them with cuStreamSynchronize + three
// cuMemcpyDtoHAsync per routed layer (48 drains, ~144 copies per token);
// nsys bills cuStreamSynchronize at 33 % of the wall clock.
// Basalt instead copies them into PAGE-LOCKED HOST MEMORY the device address
// space already contains and rings one u32; the host spins on that word with a
// plain load. `base` is the device address of one mapped buffer, every region
// an offset into it.
extern "C" __global__ void moe_doorbell_publish(
    const float* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ w,
    const int* __restrict__ pred, unsigned long long base,
    int off_x, int off_ids, int off_w, int off_pred, int off_seq,
    int n_embd, int n_used, int n_pred, unsigned int ring
) {
    float*       hx   = (float*)       (base + (unsigned)off_x);
    int*         hids = (int*)         (base + (unsigned)off_ids);
    float*       hw   = (float*)       (base + (unsigned)off_w);
    int*         hpre = (int*)         (base + (unsigned)off_pred);
    volatile unsigned* hseq = (volatile unsigned*)(base + (unsigned)off_seq);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) hx[i] = x[i];
    for (int i = threadIdx.x; i < n_used; i += blockDim.x) { hids[i] = ids[i]; hw[i] = w[i]; }
    if (pred != nullptr && n_pred > 0)
        for (int i = threadIdx.x; i < n_pred; i += blockDim.x) hpre[i] = pred[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *hseq = ring;
    }
}

// The reverse direction: hidden[i] += acc_m[i], where the host pool wrote the
// weighted sum IN PLACE into the same mapped buffer after spinning on a `done`
// word. One thread of block 0 waits, the rest of the grid reads once it has.
extern "C" __global__ void moe_add_mapped_spin(
    float* __restrict__ hidden, unsigned long long base, int off_acc, int off_done,
    unsigned int ring, int n
) {
    const float* acc_m = (const float*)(base + (unsigned)off_acc);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        volatile unsigned* hdone = (volatile unsigned*)(base + (unsigned)off_done);
        while (*hdone < ring) __nanosleep(64);
    }
    __syncthreads();
    __threadfence_system();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] += acc_m[i];
}
"#;

/// Kepler/pre-Pascal simulation variant of [`GEMV_Q4K_MMVQ_KERNEL`]
/// (`cuda/kernels/kepler_gemv_q4k_mmvq.cu`): identical entry-point names,
/// but `__dp4a` is replaced by an exact integer simulation (`kepler_dp4a`)
/// and `constexpr` by `const`, since NVRTC 11 builds with C++03 and has no
/// dp4a intrinsic below Pascal (cc < 6.1). Loaded as the separate module
/// "kepler_gemv_q4k_mmvq" ONLY on pre-Pascal GPUs — modern GPUs keep the
/// untouched original source above at full native speed. The engine picks
/// the module via `mmvq_module_name()`.
pub const GEMV_Q4K_MMVQ_KEPLER_KERNEL: &str =
    include_str!("cuda/kernels/kepler_gemv_q4k_mmvq.cu");

/// Model quantization format — used to select which GEMV kernels to load.
/// Covers ALL formats from the compatibility list.
/// Formats with `has_dedicated_kernel() == true` get custom CUDA GEMV.
/// Others fall through to f32 dequant at load time.
// GGUF quantization format identifiers (Q4_K / Q5_0 / IQ2_XXS / FP8_E4M3 / etc.)
// are named EXACTLY as they appear in the GGUF file-format spec and on
// HuggingFace model cards. Renaming them to CamelCase would break every user's
// mental model + require translation at every log line and every quant table.
// Suppressing the lint at the enum level is the honest choice — this is a
// file-format identifier list, not application-domain code.
#[cfg(feature = "cuda")]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    // ── GGUF K-quants (dp4a kernels, 256-weight blocks) ──
    Q4_K,   // 144 bytes / 256 weights — gemv_q4k_f32
    Q5_K,   // 176 bytes / 256 weights — gemv_q4k_f32 (same layout family)
    Q6_K,   // 210 bytes / 256 weights — gemv_q6k_f32
    Q2_K,   // 84 bytes / 256 weights  — gemv_q4k_f32 (same layout family)
    Q3_K,   // 110 bytes / 256 weights — gemv_q4k_f32 (same layout family)
    // ── GGUF legacy quants (32-weight blocks) ──
    Q8_0,   // 34 bytes / 32 weights — gemv_q8_0_f32
    Q4_0,   // 18 bytes / 32 weights — gemv_q4k_f32 (same nibble layout)
    Q4_1,   // 20 bytes / 32 weights — gemv_q4k_f32 (similar layout)
    Q5_0,   // 22 bytes / 32 weights — gemv_q5_0_f32
    Q5_1,   // 24 bytes / 32 weights — gemv_q4k_f32 (similar layout)
    Q8_1,   // 36 bytes / 32 weights — gemv_q8_0_f32 (similar to Q8_0)
    Q8_K,   // No dedicated kernel — dequant to f32
    // ── IQ types (importance quantization) — no dedicated kernel, dequant to f32 ──
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    // ── Float types — dequant to f32 ──
    F32,
    F16,
    BF16,
    FP8_E4M3,
    // ── Integer types — dequant to f32 ──
    I8,
    I16,
    I32,
    // ── GGUF-specific variants — dequant to f32 ──
    Q4_0X86,
    Q4KM,
    Q5KM,
    // ── Non-GGUF formats (GPTQ/AWQ/EXL2/NF4) — dequant to f32 ──
    GPTQ4,
    AWQ4,
    NF4,
    EXL2,
}

impl QuantFormat {
    /// Returns true if this format has a dedicated CUDA GEMV kernel.
    /// Formats without a kernel fall through to f32 dequant at load time.
    pub fn has_dedicated_kernel(&self) -> bool {
        matches!(self,
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K |
            QuantFormat::Q2_K | QuantFormat::Q3_K |
            QuantFormat::Q8_0 | QuantFormat::Q4_0 | QuantFormat::Q4_1 |
            QuantFormat::Q5_0 | QuantFormat::Q5_1
        )
    }
}

/// Load all standard kernels — prefer pre-compiled PTX, fall back to NVRTC.
#[cfg(feature = "cuda")]
pub fn load_standard_kernels(ctx: &CudaContextWrapper) -> Result<(), String> {
    // Legacy entry: load all kernels (backward compat).
    let all_formats = std::collections::HashSet::from([
        QuantFormat::Q4_K, QuantFormat::Q5_K, QuantFormat::Q6_K,
        QuantFormat::Q2_K, QuantFormat::Q3_K, QuantFormat::Q8_0,
        QuantFormat::Q4_0, QuantFormat::Q4_1, QuantFormat::Q5_0,
        QuantFormat::Q5_1, QuantFormat::F32,
    ]);
    load_standard_kernels_for_formats(ctx, &all_formats)
}

/// Load only the kernels needed for the given model formats.
/// This avoids compiling unnecessary quant GEMV kernels via NVRTC.
#[cfg(feature = "cuda")]
pub fn load_standard_kernels_for_formats(
    ctx: &CudaContextWrapper,
    formats: &std::collections::HashSet<QuantFormat>,
) -> Result<(), String> {
    // Real load-time measurement: every NVRTC `load_ptx` below compiles CUDA-C → PTX
    // at runtime, so the count of compiles directly drives load latency + module VRAM.
    let kload_start = std::time::Instant::now();
    // Escape hatch: load the full legacy kernel set regardless of need. Useful for
    // A/B benchmarking the load-time savings and as a fallback if a format's dispatch
    // ever needs a kernel the need-based gating skipped. Mirrors INFERNIX_NO_FUSED_FFN.
    let load_all = infernix_core::env_on("INFERNIX_LOAD_ALL_KERNELS");
    // KV-dtype gate. The f32 and f16 KV paths are mutually exclusive: the model
    // populates exactly one of `k_cache` / `k_cache_f16`, and every dispatch site
    // is a hard `if kv_f16 {..} else {..}` branch whose f32 arm takes a
    // `CudaSlice<f32>` cache that is empty under f16. So the four f32 KV modules
    // (graph_attn, graph_cache, fused_rope_store, kv_cache) are unreachable when
    // the cache is f16 — and f16 is what the CLI selects by default. Compiling
    // them anyway cost ~124 ms of NVRTC on every load, which the MITM module
    // gating audit surfaced as "compiled but never launched".
    //
    // Read the same env var the engine reads (infernix-api sets it from
    // --cache-type-k/v) rather than threading a parameter through, so the two
    // decisions cannot drift apart.
    let kv_f16 = !load_all && std::env::var("INFERNIX_KV_F16").ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // ── Model-agnostic kernels (always loaded — only what the forward pass actually calls) ──
    // Each entry carries its inline source. `load_kernel` is the one place
    // that decides where the module comes from: it prefers the checked-in
    // `{name}.ptx` when that file still has the same kernel manifest as the
    // source, and NVRTC-compiles `source` otherwise. That check is what stops
    // a stale artifact from shadowing the source — the flash_attn.ptx that
    // declared a 9-param `flash_attn_decode_f32` against a 10-param launch
    // site produced silent all-zero attention (GPT-2). See
    // `load_ptx_file_checked`.
    let ptx_files = [
        ("rms_norm", RMS_NORM_KERNEL),
        ("rope", ROPE_KERNEL),
        ("elementwise", ELEMENTWISE_KERNEL),
        ("flash_attn", FLASH_ATTN_KERNEL),
    ];

    for (name, source) in &ptx_files {
        ctx.load_kernel(name, source)?;
    }

    // F32 GEMV + Argmax — always needed (embedding, lm_head, fallback)
    if !ctx.has_module("gemv_f32_base") {
        ctx.load_ptx("gemv_f32_base", GEMV_F32_BASE_KERNEL)?;
    }

    // Standalone "gemv_f16" module (gemv_f16.cu) — NOT loaded by default. No forward
    // path fetches it; the LM-head fallback loads the `gemv_f16` entry from the
    // `gemv_f16_v2` module below. Compiling it was a wasted NVRTC pass on every load.
    if load_all && !ctx.has_module("gemv_f16") {
        ctx.load_ptx("gemv_f16", GEMV_F16_KERNEL)?;
    }

    // F16 GEMV v2 — optimized: __half2 intrinsics, 8 rows/block.
    // Exports the `gemv_f16` entry point the LM head uses (gpu_lm_head loads it from here).
    //
    // These next two show up in the MITM module gating audit as "compiled but
    // never launched" (~71 ms combined), and they are deliberately NOT gated.
    // `gpu_lm_head` prefers the Q5_0 head and returns early, so on a normal
    // model neither fires — but the Q5_0 arm is `if res.is_ok() { return res; }`,
    // i.e. it FALLS THROUGH to these on a launch failure, and the second
    // engine constructor sets `lm_head_q50: None` outright. They are the
    // recovery path, not dead weight; gating them would convert a recoverable
    // launch error into a hard failure to produce logits at all. Unlike the
    // gemv_q4k/q5_0/q8_0 trio above, their non-use is a runtime property, not
    // a structural one.
    if !ctx.has_module("gemv_f16_v2") {
        ctx.load_ptx("gemv_f16_v2", GEMV_F16_V2_KERNEL)?;
    }

    // Persistent LM head — 48 blocks, input in smem, loops through all 151936 rows
    if !ctx.has_module("lm_head_persistent") {
        ctx.load_ptx("lm_head_persistent", LM_HEAD_PERSISTENT_KERNEL)?;
    }

    // KV cache kernel — f32 cache only (see kv_f16 gate above).
    if !kv_f16 && !ctx.has_module("kv_cache") { ctx.load_ptx("kv_cache", KV_CACHE_KERNEL)?; }

    // F16 embedding lookup — always needed (embedding table is f16)
    if !ctx.has_module("copy_embedding_f16") { ctx.load_ptx("copy_embedding_f16", COPY_EMBEDDING_F16_KERNEL)?; }

    // Batched Q/K/V bias add — loaded here rather than lazily on first use so
    // the NVRTC compile lands at model-load time instead of stalling the first
    // decode step (and printing the resolver line into the token stream).
    if !ctx.has_module("add_bias3") { ctx.load_ptx("add_bias3", ADD_BIAS3_KERNEL)?; }

    // Fused RoPE + cache store — f32 cache only; f16 uses fused_rope_store_f16.
    if !kv_f16 && !ctx.has_module("fused_rope_store") { ctx.load_ptx("fused_rope_store", FUSED_ROPE_STORE_KERNEL)?; }

    // Fused residual+RMSNorm — always needed (used in forward pass)
    if !ctx.has_module("fused_residual_norm") { ctx.load_ptx("fused_residual_norm", FUSED_RESIDUAL_RMSNORM_KERNEL)?; }
    // Fused SiLU+mul — always needed (used in FFN SwiGLU path)
    if !ctx.has_module("fused_silu_mul_mod") { ctx.load_ptx("fused_silu_mul_mod", FUSED_SILU_MUL_KERNEL)?; }

    // Graph-compatible kernels — read pos/kv_len from GPU pos_buf instead of CPU.
    // f32 cache only; the f16 cache loads graph_attn_f16 / graph_cache_f16.
    if !kv_f16 {
        if !ctx.has_module("graph_attn") { ctx.load_ptx("graph_attn", GRAPH_ATTN_DECODE_KERNEL)?; }
        if !ctx.has_module("graph_cache") { ctx.load_ptx("graph_cache", GRAPH_STORE_CACHE_KERNEL)?; }
    }

    // ── Format-dependent GEMV kernels ──
    // Only compile quant kernels if the model actually uses quantized formats
    let any_quant = formats.iter().any(|f| f.has_dedicated_kernel());
    if !any_quant {
        tracing::debug!("No quantized formats detected — skipping quant GEMV kernels");
        tracing::debug!("Kernel loading complete in {:.1} ms — {} modules: {:?}",
        kload_start.elapsed().as_secs_f64() * 1000.0, ctx.loaded_modules().len(), ctx.loaded_modules());
        return Ok(());
    }

    let need_k_quant = formats.contains(&QuantFormat::Q4_K)
        || formats.contains(&QuantFormat::Q5_K)
        || formats.contains(&QuantFormat::Q2_K)
        || formats.contains(&QuantFormat::Q3_K);

    // Unified GEMV kernel — handles ALL formats in one module.
    // Loaded when model has any quantized format that the unified kernel supports.
    // The fused gate+up path (gpu_fused_gate_up) PREFERS this module's
    // `gemv_fused_gate_up_unified_f32` entry and only falls back to the per-format
    // `gemv_fused_gate_up_q{4k,5_0}` modules when `gemv_unified` is absent. Since every
    // format the fused path supports (Q4_K, Q5_0) is also a unified format, the fallback
    // is unreachable whenever those formats are present — so we skip loading the
    // standalone fused gate+up modules (one NVRTC compile each) when unified is loaded.
    let has_unified_formats = formats.contains(&QuantFormat::Q4_K)
        || formats.contains(&QuantFormat::Q5_0)
        || formats.contains(&QuantFormat::Q8_0)
        || formats.contains(&QuantFormat::Q6_K);

    // Q4_K inline kernel — also handles Q5_K/Q2_K/Q3_K (same block layout family).
    //
    // Gated on `!has_unified_formats` for the same structural reason as the
    // standalone fused gate+up modules below. Its ONLY consumer is the legacy
    // fallback arm in `gpu_gemv`, which is reached solely when
    // `get_module("gemv_unified")` returns None. That arm matches
    // Q4_K|Q5_K|Q2_K|Q3_K, but Q5_K/Q2_K/Q3_K return earlier to `gpu_gemv_f32`
    // (they are dequantized at load), so Q4_K is the only format that can
    // actually arrive there — and Q4_K is itself a unified format, so its
    // presence guarantees `gemv_unified` is loaded and the fallback is dead.
    // Confirmed by the MITM module gating audit: compiled, never launched.
    if need_k_quant && (load_all || !has_unified_formats) && !ctx.has_module("gemv_q4k") {
        tracing::debug!("Loading Q4_K GEMV kernel (NVRTC)");
        // Disk-first: `gemv_q4k.ptx` is checked in, so this skips NVRTC when
        // the artifact's manifest still matches `GEMV_Q4K_KERNEL`.
        ctx.load_kernel("gemv_q4k", GEMV_Q4K_KERNEL)?;
        // Standalone fused gate+up variant — only as a fallback when unified is absent.
        if (load_all || !has_unified_formats) && !ctx.has_module("gemv_fused_gate_up_q4k") {
            ctx.load_ptx("gemv_fused_gate_up_q4k", GEMV_FUSED_GATE_UP_Q4K_KERNEL)?;
        }
    }

    if has_unified_formats && !ctx.has_module("gemv_unified") {
        tracing::debug!("Loading unified GEMV kernel (NVRTC) — handles Q4_K/Q5_0/Q8_0/Q6_K");
        ctx.load_ptx("gemv_unified", GEMV_UNIFIED_KERNEL)?;
    }

    // Per-format NVRTC kernels — only compile what the model needs.
    // The bare `gemv_q8_0` / `gemv_q5_0` modules are the same dead legacy
    // fallback as `gemv_q4k` above: reachable only when `gemv_unified` is
    // absent, but Q8_0 and Q5_0 are both unified formats, so having the format
    // is exactly what guarantees unified is loaded. Gate them together.
    if formats.contains(&QuantFormat::Q8_0) && (load_all || !has_unified_formats)
       && !ctx.has_module("gemv_q8_0") {
        tracing::debug!("Loading Q8_0 GEMV kernel (NVRTC)");
        ctx.load_ptx("gemv_q8_0", GEMV_Q8_0_KERNEL)?;
    }
    if formats.contains(&QuantFormat::Q5_0) {
        if (load_all || !has_unified_formats) && !ctx.has_module("gemv_q5_0") {
            tracing::debug!("Loading Q5_0 GEMV kernel (NVRTC)");
            ctx.load_ptx("gemv_q5_0", GEMV_Q5_0_KERNEL)?;
        }
        // Standalone fused gate+up variant — only as a fallback when unified is absent.
        if (load_all || !has_unified_formats) && !ctx.has_module("gemv_fused_gate_up_q5_0") {
            ctx.load_ptx("gemv_fused_gate_up_q5_0", GEMV_FUSED_GATE_UP_Q5_0_KERNEL)?;
        }
        // Fused QKV variant for Q5_0 (saves 2 launches/layer in attention).
        // Live: gpu_fused_qkv() fetches this when q/k/v are all Q5_0.
        if !ctx.has_module("gemv_fused_qkv_q5_0") {
            ctx.load_ptx("gemv_fused_qkv_q5_0", GEMV_FUSED_QKV_Q5_0_KERNEL)?;
        }
        // Fused QKV mixed variant — Q5_0 (Q,K) + Q8_0 (V) — NOT loaded by default.
        // Its only consumer, gpu_fused_qkv_mixed(), is currently unwired (the attention
        // dispatch only takes the fused path when q/k/v are all Q5_0, otherwise it issues
        // separate projections), so compiling it was a wasted NVRTC pass. Wire the
        // mixed-format fused QKV path into forward() (or set INFERNIX_LOAD_ALL_KERNELS).
        if load_all && !ctx.has_module("gemv_fused_qkv_mixed") {
            ctx.load_ptx("gemv_fused_qkv_mixed", GEMV_FUSED_QKV_MIXED_KERNEL)?;
        }
    }
    // Q6_K kernel NOT loaded — Q6_K tensors are re-quantized to Q5_0 at load time

    // Fallback gemv_quant module — loaded when model has formats that dispatch through it
    // (Q4_0, Q4_1, Q5_1, Q5_K, Q2_K, Q3_K use "gemv_quant" module as primary or fallback)
    let need_gemv_quant_fallback = formats.contains(&QuantFormat::Q4_0)
        || formats.contains(&QuantFormat::Q4_1)
        || formats.contains(&QuantFormat::Q5_1)
        || formats.contains(&QuantFormat::Q5_K)
        || formats.contains(&QuantFormat::Q2_K)
        || formats.contains(&QuantFormat::Q3_K);
    if need_gemv_quant_fallback && !ctx.has_module("gemv_quant")
    {
        tracing::debug!("Loading gemv_quant module (NVRTC, full)");
        // Disk-first — `gemv_quant.ptx` is 123 KB of NVRTC time saved per run.
        ctx.load_kernel("gemv_quant", GEMV_QUANT_KERNEL)?;
    }

    // Visible, single-line auto-detect summary — shows which kernels the format
    // detector loaded vs disabled. Suppress with INFERNIX_KERNEL_QUIET.
    let load_ms = kload_start.elapsed().as_secs_f64() * 1000.0;
    let loaded = ctx.loaded_modules();
    let n_loaded = loaded.len();
    tracing::debug!("Kernel loading complete in {:.1} ms — {} modules: {:?}",
        load_ms, n_loaded, loaded);
    if !infernix_core::env_on("INFERNIX_KERNEL_QUIET") {
        let mut fmt_str: Vec<String> = formats.iter().map(|f| format!("{:?}", f)).collect();
        fmt_str.sort();
        // Catalog of disable-able modules so the user sees the auto-detect choices.
        let disable_catalog: [(&str, bool); 12] = [
            ("graph_attn",               !kv_f16),
            ("graph_cache",              !kv_f16),
            ("fused_rope_store",         !kv_f16),
            ("kv_cache",                 !kv_f16),
            ("gemv_q4k",                 need_k_quant && (load_all || !has_unified_formats)),
            ("gemv_fused_gate_up_q4k",   load_all || !has_unified_formats),
            ("gemv_unified",             has_unified_formats),
            ("gemv_q8_0",                formats.contains(&QuantFormat::Q8_0) && (load_all || !has_unified_formats)),
            ("gemv_q5_0",                formats.contains(&QuantFormat::Q5_0) && (load_all || !has_unified_formats)),
            ("gemv_fused_gate_up_q5_0",  formats.contains(&QuantFormat::Q5_0) && (load_all || !has_unified_formats)),
            ("gemv_q6k",                 false), // never loaded — Q6_K dequant-to-Q5_0 at load
            ("gemv_quant",               need_gemv_quant_fallback),
        ];
        let disabled: Vec<&str> = disable_catalog.iter().filter(|(_, on)| !*on).map(|(n, _)| *n).collect();
        eprintln!("[kernel] auto-detect: formats=[{}]", fmt_str.join(", "));
        eprintln!("[kernel] auto-detect: loaded {} modules in {:.1} ms  ({})", n_loaded, load_ms, loaded.join(", "));
        if !disabled.is_empty() {
            // NOT always "format not present" — that wording sent an
            // investigation down the wrong path once. The fused gate+up
            // entries are skipped because `gemv_unified` supersedes them even
            // when their format IS in the model, and gemv_q6k is never loaded
            // at all (Q6_K is re-quantized to Q5_0 at load time). Say
            // "not loaded" and let the reasons live in the catalog above.
            eprintln!("[kernel] auto-detect: not loaded ({} modules, superseded or unused): {}",
                     disabled.len(), disabled.join(", "));
        }
    }
    Ok(())
}

static CUDA_INIT_ERROR: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Why the last `is_cuda_available` probe failed, if it did.
pub fn cuda_init_error() -> Option<String> {
    CUDA_INIT_ERROR.lock().unwrap().clone()
}

pub fn is_cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        tracing::debug!("Attempting CudaContext::new(0)...");
        match CudaContext::new(0) {
            Ok(_) => {
                tracing::debug!("CUDA context created successfully!");
                true
            }
            Err(e) => {
                eprintln!("CUDA INIT FAILED: {:?}", e);
                *CUDA_INIT_ERROR.lock().unwrap() = Some(format!("{e:?}"));
                false
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        tracing::debug!("CUDA feature not enabled");
        false
    }
}

pub fn gpu_info() -> String {
    #[cfg(feature = "cuda")]
    {
        match CudaContext::new(0) {
            Ok(_) => "CUDA device 0".to_string(),
            Err(_) => "No CUDA device".to_string(),
        }
    }
    #[cfg(not(feature = "cuda"))]
    { "CUDA not compiled".to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_available() {
        let available = is_cuda_available();
        let info = gpu_info();
        println!("CUDA: {}, info: {}", available, info);
    }

    #[test]
    fn manifest_ignores_comment_commas() {
        // Parameter lists carry `// [B, S, H, D]`-style comments whose commas
        // are not argument separators.
        let cu = r#"
            extern "C" __global__ void k(
                float* out,      // [B, S, H, D]
                const float* q,  // [B, 1, H, D]
                const int kv_len // rows to attend
            ) { }
        "#;
        assert_eq!(kernel_manifest(cu), "k:3");
    }

    #[test]
    fn manifest_is_dialect_independent() {
        // The same kernel described as CUDA-C and as compiled PTX must
        // fingerprint identically — that is what makes the two sides of the
        // staleness comparison comparable at all.
        let cu = "extern \"C\" __global__ void f(float* o, const float* q, const int n) {}";
        let ptx = ".visible .entry f(\n\
                   \t.param .u64 f_param_0,\n\
                   \t.param .u64 f_param_1,\n\
                   \t.param .u32 f_param_2\n\
                   )\n{\n}";
        assert_eq!(kernel_manifest(cu), "f:3");
        assert_eq!(kernel_manifest(cu), kernel_manifest(ptx));
    }

    #[test]
    fn manifest_sees_removed_and_added_entries() {
        let two = "extern \"C\" __global__ void a(float* x) {}\n\
                   extern \"C\" __global__ void b(float* x, int y) {}";
        let one = "extern \"C\" __global__ void a(float* x) {}";
        assert_ne!(kernel_manifest(two), kernel_manifest(one));
        // Parameter count changes count too: this is the exact shape of the
        // flash_attn_decode_f32 kv_stride addition.
        let before = "extern \"C\" __global__ void d(float* o, int a, float s) {}";
        let after = "extern \"C\" __global__ void d(float* o, int a, int kv_stride, float s) {}";
        assert_ne!(kernel_manifest(before), kernel_manifest(after));
    }

    /// The checked-in `.ptx` files are precompiled copies of the inline
    /// sources; a drift between them used to be invisible until it turned into
    /// numerically-wrong output. Regenerate with
    /// `cargo test -p infernix-tensor --features cuda --test ptx_regen -- --ignored`.
    #[cfg(feature = "cuda")]
    #[test]
    fn checked_in_ptx_matches_inline_sources() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/cuda/kernels");
        let modules = [
            ("rms_norm", RMS_NORM_KERNEL),
            ("rope", ROPE_KERNEL),
            ("elementwise", ELEMENTWISE_KERNEL),
            ("flash_attn", FLASH_ATTN_KERNEL),
        ];
        for (name, source) in modules {
            let path = format!("{dir}/{name}.ptx");
            let ptx = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {path}: {e}"));
            assert_eq!(
                kernel_manifest(&ptx),
                kernel_manifest(source),
                "{name}.ptx is stale — rerun `cargo test -p infernix-tensor \
                 --features cuda --test ptx_regen -- --ignored`"
            );
        }
    }

    /// Three-way agreement for the lazily-bound artifacts: the `.ptx` on disk,
    /// the `.cu` that is supposed to have produced it, and the manifest pinned
    /// in [`OPTIONAL_PTX_ARTIFACTS`]. The pin is what lets
    /// `ensure_optional_module` load an artifact without a sibling source
    /// handy, so if it drifts from either file the first `get_module` of that
    /// name would bind a kernel shape no launch site pushes. Editing a `.cu`
    /// without regenerating its artifact fails HERE, at `cargo test`, instead
    /// of at launch.
    #[cfg(feature = "cuda")]
    #[test]
    fn optional_artifact_manifests_match_sources() {
        for (name, file, want) in OPTIONAL_PTX_ARTIFACTS {
            let ptx_path = format!("{KERNEL_DIR}/{file}");
            let ptx = std::fs::read_to_string(&ptx_path)
                .unwrap_or_else(|e| panic!("read {ptx_path}: {e}"));
            assert_eq!(
                kernel_manifest(&ptx),
                *want,
                "{file} no longer matches the manifest pinned in \
                 OPTIONAL_PTX_ARTIFACTS — regenerate the artifact or update the table"
            );
            let cu_path = ptx_path.replace(".ptx", ".cu");
            let cu = std::fs::read_to_string(&cu_path)
                .unwrap_or_else(|e| panic!("read {cu_path}: {e}"));
            assert_eq!(
                kernel_manifest(&cu),
                *want,
                "{name}: {file} and {cu_path} have diverged from the pinned \
                 manifest — regenerate the artifact with \
                 `cargo test -p infernix-tensor --features cuda --test ptx_regen -- --ignored`"
            );
        }
    }

    /// The acceptance test for the whole artifact pipeline: every `.ptx` in
    /// the tree must load on a real device AND resolve every entry it
    /// declares. This is the check that would have caught the broken
    /// `flash_attn.ptx` (9-param entry against a 10-param launch site) and any
    /// artifact compiled for an arch the driver rejects — both failures are
    /// invisible to a plain `cargo test` and only ever showed up as wrong
    /// numbers. Skips (rather than fails) on a machine without a device.
    #[cfg(feature = "cuda")]
    #[test]
    fn every_ptx_artifact_loads_on_device() {
        if !is_cuda_available() {
            println!("skipped: no CUDA device visible");
            return;
        }
        let wrapper = match CudaContextWrapper::new(0) {
            Ok(w) => w,
            Err(e) => {
                println!("skipped: no usable CUDA context ({e})");
                return;
            }
        };
        let mut loaded = 0usize;
        let mut resolved = 0usize;
        let mut failures: Vec<String> = Vec::new();
        // Sorted so the report is deterministic (read_dir order is inode
        // order) and one bad artifact does not hide the rest.
        let mut files: Vec<_> = std::fs::read_dir(KERNEL_DIR)
            .unwrap_or_else(|e| panic!("read {KERNEL_DIR}: {e}"))
            .map(|e| e.expect("dir entry").path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("ptx"))
            .collect();
        files.sort();
        for path in &files {
            let file = path.display().to_string();
            let src = std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("read {file}: {e}"));
            // Checked by hand because the driver reports this only as a bare
            // CUDA_ERROR_INVALID_PTX: ptxas aborts on the first byte > 0x7f,
            // and a UTF-8 em dash in a provenance comment did exactly that to
            // four regenerated artifacts.
            if let Some(idx) = src.bytes().position(|b| b > 127) {
                failures.push(format!(
                    "{file}: non-ASCII byte 0x{:02x} at line {} — the driver's ptxas rejects UTF-8 in PTX",
                    src.as_bytes()[idx],
                    src[..idx].matches('\n').count() + 1
                ));
                continue;
            }
            let manifest = kernel_manifest(&src);
            assert!(
                !manifest.is_empty(),
                "{file}: manifest is empty — no .entry was parsed"
            );
            let module = match wrapper.ctx.load_module(cudarc::nvrtc::safe::Ptx::from_src(&src)) {
                Ok(m) => m,
                Err(e) => {
                    failures.push(format!("{file}: module load failed: {e}"));
                    continue;
                }
            };
            let mut bad = None;
            for spec in manifest.split_whitespace() {
                let fn_name = spec.split(':').next().unwrap_or(spec);
                if let Err(e) = module.load_function(fn_name) {
                    bad = Some(format!("entry `{fn_name}` does not resolve: {e}"));
                    break;
                }
                resolved += 1;
            }
            match bad {
                Some(e) => failures.push(format!("{file}: {e}")),
                None => loaded += 1,
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} artifacts unusable:\n  {}",
            failures.len(),
            files.len(),
            failures.join("\n  ")
        );
        assert!(loaded > 0, "no .ptx artifacts found under {KERNEL_DIR}");
        println!("loaded {loaded} artifacts, resolved {resolved} entries");
    }

    /// The lazy-binding path itself: the first `has_module` / `get_module` of
    /// an optional name reads the artifact, checks its manifest against the
    /// pin, and only then puts a module in the map. This is what turns the
    /// checked-in `.ptx` files with no always-load site (gemv_f32) into bound kernels instead of dead bytes, and it is the
    /// only test that exercises `ensure_optional_module`.
    #[cfg(feature = "cuda")]
    #[test]
    fn optional_modules_bind_on_first_request() {
        if !is_cuda_available() {
            println!("skipped: no CUDA device visible");
            return;
        }
        let wrapper = match CudaContextWrapper::new(0) {
            Ok(w) => w,
            Err(e) => {
                println!("skipped: no usable CUDA context ({e})");
                return;
            }
        };
        for (name, file, want) in OPTIONAL_PTX_ARTIFACTS {
            assert!(
                wrapper.has_module(name),
                "{name} did not bind on first has_module() — see the warn \
                 above for the artifact's reason"
            );
            let module = wrapper
                .get_module(name)
                .unwrap_or_else(|| panic!("{name}: get_module returned None"));
            for spec in want.split_whitespace() {
                let fn_name = spec.split(':').next().unwrap_or(spec);
                module.load_function(fn_name).unwrap_or_else(|e| {
                    panic!("{file}: entry `{fn_name}` does not resolve: {e}")
                });
            }
        }
        // An unknown name is not an artifact and must not panic or bind.
        assert!(!wrapper.has_module("no_such_kernel"));
        // Repeat queries are cache hits, not re-reads.
        assert!(wrapper.get_module(OPTIONAL_PTX_ARTIFACTS[0].0).is_some());
    }

    /// Legacy GPUs must never map to an arch the driver cannot JIT. The GT
    /// 710 regression (issue #2): Kepler fell into the `sm_80` default, so
    /// every inline-NVRTC module died with CUDA_ERROR_INVALID_PTX on the 470
    /// driver's ptxas.
    #[test]
    fn arch_from_cc_maps_every_generation() {
        assert_eq!(arch_from_cc(3, 5), "sm_35"); // Kepler (GT 710)
        assert_eq!(arch_from_cc(5, 0), "sm_50"); // Maxwell
        assert_eq!(arch_from_cc(6, 1), "sm_61"); // Pascal (GTX 10xx)
        assert_eq!(arch_from_cc(7, 0), "sm_70"); // Volta
        assert_eq!(arch_from_cc(7, 5), "sm_75"); // Turing
        assert_eq!(arch_from_cc(8, 9), "sm_89"); // Ada (RTX 4060)
        assert_eq!(arch_from_cc(9, 0), "sm_90"); // Hopper
        assert_eq!(arch_from_cc(12, 0), "sm_120"); // Blackwell
        // Unknown future cc keeps the widest baseline.
        assert_eq!(arch_from_cc(99, 9), "sm_80");
    }

    /// The live device must agree with the arch the wrapper computes, and the
    /// cc must be a known generation (not the fallback), so the NVRTC arch is
    /// driver-verifiable.
    #[cfg(feature = "cuda")]
    #[test]
    fn detected_arch_matches_device_cc() {
        if !is_cuda_available() {
            println!("skipped: no CUDA device visible");
            return;
        }
        let Some((major, minor)) = device_compute_capability(0) else {
            println!("skipped: driver cc query unavailable");
            return;
        };
        let wrapper = match CudaContextWrapper::new(0) {
            Ok(w) => w,
            Err(e) => {
                println!("skipped: no usable CUDA context ({e})");
                return;
            }
        };
        assert_eq!(wrapper.detected_arch(), arch_from_cc(major, minor));
        println!(
            "detected_arch() = {} (cc {}.{}, GPU {:?})",
            wrapper.detected_arch(),
            major,
            minor,
            wrapper.ctx.name()
        );
    }
}

/// Requantization kernels: IQ4_NL -> f32 -> Q2_K, both on the device.
/// See the header of the `.cu` for why this is a lossy conversion and not a
/// MAQ operation (paper section 7.1 vs 7.2).
pub const REQUANT_Q2K_KERNEL: &str = include_str!("cuda/kernels/requant_q2k.cu");
pub const REQUANT_IQ2XXS_KERNEL: &str = include_str!("cuda/kernels/requant_iq2xxs.cu");

impl CudaContextWrapper {
    /// Requantize `n_weights` IQ4_NL weights into **IQ2_XXS** (`n/256*66`
    /// bytes), the one 2-bit format the runtime has an AVX-512 row kernel for.
    ///
    /// `src` holds `n/32` 18-byte IQ4_NL blocks; the weights are dequantized,
    /// re-encoded on the E8 lattice and written back, all in VRAM.
    pub fn iq4nl_to_iq2_xxs(
        &self,
        src: &CudaSlice<u8>,
        dst: &mut CudaSlice<u8>,
        n_weights: usize,
    ) -> Result<(), String> {
        if n_weights % 256 != 0 {
            return Err(format!("iq4nl_to_iq2_xxs: need a multiple of 256 weights, got {n_weights}"));
        }
        let nb32 = n_weights / 32;
        let nb = n_weights / 256;
        if src.len() < nb32 * 18 || dst.len() < nb * 66 {
            return Err("iq4nl_to_iq2_xxs: buffer too small".into());
        }
        // `try_load_kernel` resolves one entry point per source, so the two live
        // in two modules: the IQ4_NL dequantizer is shared with the Q2_K path.
        let deq_mod = self.try_load_kernel("dequant_iq4_nl_f32",
            &[("requant_q2k", REQUANT_Q2K_KERNEL)])?;
        let deq = self.get_module(&deq_mod)
            .ok_or_else(|| format!("{deq_mod} vanished after load"))?
            .load_function("dequant_iq4_nl_f32")
            .map_err(|e| format!("dequant_iq4_nl_f32: {e}"))?;
        let mod_name = self.try_load_kernel("quantize_iq2_xxs_f32",
            &[("requant_iq2xxs", REQUANT_IQ2XXS_KERNEL)])?;
        let quant = self.get_module(&mod_name)
            .ok_or_else(|| format!("{mod_name} vanished after load"))?
            .load_function("quantize_iq2_xxs_f32")
            .map_err(|e| format!("quantize_iq2_xxs_f32: {e}"))?;
        use cudarc::driver::safe::PushKernelArg as _;
        let mut f32_buf = self.alloc_f32(n_weights)?;
        let threads = 256u32;
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb32 as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&deq)
                .arg(src).arg(&mut f32_buf).arg(&(nb32 as i32))
                .launch(cfg).map_err(|e| format!("dequant launch: {e}"))?;
        }
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&quant)
                .arg(&f32_buf).arg(dst).arg(&(nb as i32))
                .launch(cfg).map_err(|e| format!("quantize launch: {e}"))?;
        }
        self.stream.synchronize().map_err(|e| format!("iq2_xxs sync: {e}"))?;
        Ok(())
    }

    /// Requantize `n_weights` IQ4_NL weights into Q2_0 (`n/64*18` bytes).
    ///
    /// Q2_0 is the one 2-bit format whose block (64 values) divides the
    /// 640-wide expert rows of Qwen3.8-Flash-Next; Q2_K would need 256.
    pub fn iq4nl_to_q2_0(
        &self,
        src: &CudaSlice<u8>,
        dst: &mut CudaSlice<u8>,
        n_weights: usize,
    ) -> Result<(), String> {
        if n_weights % 64 != 0 {
            return Err(format!("iq4nl_to_q2_0: need a multiple of 64 weights, got {n_weights}"));
        }
        let nb32 = n_weights / 32;
        let nb64 = n_weights / 64;
        if src.len() < nb32 * 18 || dst.len() < nb64 * 18 {
            return Err("iq4nl_to_q2_0: buffer too small".into());
        }
        let mod_name = self.try_load_kernel("dequant_iq4_nl_f32",
            &[("requant_q2k", REQUANT_Q2K_KERNEL)])?;
        let module = self.get_module(&mod_name)
            .ok_or_else(|| format!("{mod_name} vanished after load"))?;
        let deq = module.load_function("dequant_iq4_nl_f32")
            .map_err(|e| format!("dequant_iq4_nl_f32: {e}"))?;
        let quant = module.load_function("quantize_q2_0_f32")
            .map_err(|e| format!("quantize_q2_0_f32: {e}"))?;
        use cudarc::driver::safe::PushKernelArg as _;
        let mut f32_buf = self.alloc_f32(n_weights)?;
        let threads = 256u32;
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb32 as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&deq)
                .arg(src).arg(&mut f32_buf).arg(&(nb32 as i32))
                .launch(cfg).map_err(|e| format!("dequant launch: {e}"))?;
        }
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb64 as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1), shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&quant)
                .arg(&f32_buf).arg(dst).arg(&(nb64 as i32))
                .launch(cfg).map_err(|e| format!("quantize_q2_0 launch: {e}"))?;
        }
        Ok(())
    }

    /// Requantize `n_weights` IQ4_NL weights (`src`, `n/32*18` bytes) into Q2_K
    /// (`dst`, `n/256*84` bytes). The intermediate f32 never leaves VRAM.
    pub fn iq4nl_to_q2_k(
        &self,
        src: &CudaSlice<u8>,
        dst: &mut CudaSlice<u8>,
        n_weights: usize,
    ) -> Result<(), String> {
        if n_weights % 256 != 0 {
            return Err(format!("iq4nl_to_q2_k: need a multiple of 256 weights, got {n_weights}"));
        }
        let nb32 = n_weights / 32;
        let nb256 = n_weights / 256;
        if src.len() < nb32 * 18 {
            return Err(format!("iq4nl_to_q2_k: src has {} bytes, need {}", src.len(), nb32 * 18));
        }
        if dst.len() < nb256 * 84 {
            return Err(format!("iq4nl_to_q2_k: dst has {} bytes, need {}", dst.len(), nb256 * 84));
        }
        let mod_name = self.try_load_kernel("dequant_iq4_nl_f32",
            &[("requant_q2k", REQUANT_Q2K_KERNEL)])?;
        let module = self.get_module(&mod_name)
            .ok_or_else(|| format!("{mod_name} vanished after load"))?;
        let deq = module.load_function("dequant_iq4_nl_f32")
            .map_err(|e| format!("dequant_iq4_nl_f32: {e}"))?;
        let quant = module.load_function("quantize_q2_k_f32")
            .map_err(|e| format!("quantize_q2_k_f32: {e}"))?;
        use cudarc::driver::safe::PushKernelArg as _;
        let mut f32_buf = self.alloc_f32(n_weights)?;
        // 256 threads: `for_num_elems` asks for 1024, which the Q2_K kernel's
        // `__launch_bounds__(256)` rejects with CUDA_ERROR_INVALID_VALUE.
        let threads = 256u32;
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb32 as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&deq)
                .arg(src).arg(&mut f32_buf).arg(&(nb32 as i32))
                .launch(cfg)
                .map_err(|e| format!("dequant_iq4_nl_f32 launch: {e}"))?;
        }
        let cfg = cudarc::driver::safe::LaunchConfig {
            grid_dim: ((nb256 as u32).div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream.launch_builder(&quant)
                .arg(&f32_buf).arg(dst).arg(&(nb256 as i32))
                .launch(cfg)
                .map_err(|e| format!("quantize_q2_k_f32 launch: {e}"))?;
        }
        Ok(())
    }
}
