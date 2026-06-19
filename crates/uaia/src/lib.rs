//! # UAIA — Unified AI Inference Architecture
//!
//! This crate is the **specification-in-code** for UAIA. It defines the
//! six-layer trait surface (L1 hardware → L6 serving) that any conformant
//! implementation must expose. The spec text lives in
//! `UAIA_SPECIFICATION.md` at the workspace root; this crate is the
//! mechanically-checked, type-checked version of that document.
//!
//! ## Why a separate crate
//!
//! Without a dedicated, zero-dep crate, every "standard" devolves into "what
//! the most popular implementation happens to do this week" (the CUDA
//! problem). By isolating the ABI into a crate with **zero heavy
//! dependencies**, third-party implementations can target UAIA without
//! inheriting our reference implementation's choice of CUDA backend, tokio
//! runtime, axum HTTP server, etc.
//!
//! ## Conformance
//!
//! An implementation MUST expose the published trait surface for the
//! conformance level it claims. Use `inx conformance --level CORE|STD|FULL|EXT`
//! against any implementation endpoint to verify. The bench harness in `inx`
//! is the canonical conformance reporter; its output is the formal report
//! schema (see `UAIA_SPECIFICATION.md` Appendix A).
//!
//! ## Versioning
//!
//! - **v0.x** — pre-stable. ABI may break between minor versions.
//! - **v1.0** — frozen for the major version lifetime. Additions only.
//!
//! Track the spec version with [`UAIA_SPEC_VERSION`].

#![warn(missing_docs)]
#![doc(html_root_url = "https://docs.rs/uaia/0.1.0")]

/// The UAIA specification version this crate's ABI implements.
///
/// Implementations should report this from
/// [`ModelRuntime::uaia_spec_version`] so users can verify they're talking
/// to a known-good ABI version.
pub const UAIA_SPEC_VERSION: &str = "0.1.0";

// ─── Common types shared across layers ──────────────────────────────────

/// Lightweight error type for the UAIA surface. Implementations can wrap a
/// richer error and unwrap it at the boundary.
#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for Error {}
impl From<String> for Error { fn from(s: String) -> Self { Error(s) } }
impl From<&str>   for Error { fn from(s: &str)   -> Self { Error(s.into()) } }

/// `Result` alias used throughout the surface.
pub type Result<T> = std::result::Result<T, Error>;

/// A device-side pointer. Implementations can store whatever they want
/// behind it (CUdeviceptr, MTLBuffer, VkDeviceMemory, raw u64 — the trait
/// surface treats it as opaque).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DevicePtr(pub u64);

/// Hardware backend identity. Used in conformance reports.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DeviceInfo {
    /// Human-readable device name, e.g. `"NVIDIA GeForce RTX 4060"`.
    pub name: String,
    /// Total device memory in bytes.
    pub vram_bytes: u64,
    /// Backend identifier — `"cuda"`, `"rocm"`, `"metal"`, `"vulkan"`, `"webgpu"`, `"cpu"`.
    pub backend: String,
    /// Compute capability or feature level (vendor-specific format).
    pub compute_cap: String,
}

/// Per-token latency statistics — the shape every UAIA bench reports.
/// Matches the bench output schema in `UAIA_SPECIFICATION.md` Appendix A.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LatencyStats {
    /// Mean per-token latency in ms.
    pub mean_ms: f64,
    /// Standard deviation.
    pub stddev_ms: f64,
    /// 50th percentile.
    pub p50_ms: f64,
    /// 95th percentile — the SLA-relevant tail.
    pub p95_ms: f64,
    /// 99th percentile.
    pub p99_ms: f64,
    /// Minimum observed.
    pub min_ms: f64,
    /// Maximum observed.
    pub max_ms: f64,
    /// Number of samples.
    pub n: usize,
}
impl LatencyStats {
    /// Throughput in tokens/sec, derived from `mean_ms`.
    pub fn tps(&self) -> f64 { if self.mean_ms > 0.0 { 1000.0 / self.mean_ms } else { 0.0 } }
}

/// Quantized weight formats. Names mirror llama.cpp's GGML formats so the
/// industry already understands them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[allow(non_camel_case_types, missing_docs)]
pub enum QuantFormat {
    F32, F16, BF16,
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
    Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
    FP8_E4M3, FP8_E5M2,
    AWQ_INT4, GPTQ_INT4,
}

/// Sampling knobs. Superset of llama.cpp + vLLM + OpenAI.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplingParams {
    /// `<= 0.0` → greedy argmax.
    pub temperature: f32,
    /// Top-k; `0` disables.
    pub top_k: i32,
    /// Top-p / nucleus.
    pub top_p: f32,
    /// Min-p (relative to top token logit).
    pub min_p: f32,
    /// Repetition penalty (`1.0` = off).
    pub repetition_penalty: f32,
    /// Presence penalty (OpenAI / vLLM).
    pub presence_penalty: f32,
    /// Frequency penalty (OpenAI / vLLM).
    pub frequency_penalty: f32,
    /// RNG seed — `None` is non-deterministic.
    pub seed: Option<u64>,
}

// ═══════════════════════════════════════════════════════════════════════
// L1 — Hardware Backend
// ═══════════════════════════════════════════════════════════════════════

/// L1 — vendor-side device manager. The contract every hardware backend
/// implements: own a device, allocate memory on it, copy bytes, launch
/// kernels, and synchronize.
///
/// **Required conformance:** all methods except `measured_dram_bw_gbs`.
pub trait HardwareBackend: Send + Sync {
    /// Report device identity for conformance reports.
    fn device_info(&self) -> DeviceInfo;

    /// Allocate `n_bytes` of device memory aligned to `align` bytes.
    fn alloc(&self, n_bytes: usize, align: usize) -> Result<DevicePtr>;

    /// Free a previous allocation. Double-free is implementation-defined.
    fn free(&self, ptr: DevicePtr);

    /// Host → device copy. `n` bytes from `src` into `dst`.
    fn copy_h2d(&self, src: &[u8], dst: DevicePtr, n: usize) -> Result<()>;

    /// Device → host copy.
    fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8], n: usize) -> Result<()>;

    /// Device → device copy on the same device.
    fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, n: usize) -> Result<()>;

    /// Wait for all submitted work to complete.
    fn sync(&self) -> Result<()>;

    /// Measured effective DRAM/HBM bandwidth in GB/s. Implementations
    /// SHOULD measure this with a real D2D copy on a buffer large enough
    /// to defeat the device's L2 cache (UAIA requires >= 1 GB for
    /// commodity GPUs). Defaulting to the vendor spec sheet is NOT
    /// conformant — the conformance report must mark unverified BW with
    /// the literal string `"unverified"`.
    fn measured_dram_bw_gbs(&self) -> f64;
}

// ═══════════════════════════════════════════════════════════════════════
// L2 — Memory + KV Cache
// ═══════════════════════════════════════════════════════════════════════

/// Opaque identifier for a KV-cache block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub u64);

/// L2 — KV cache manager. Sits on top of L1 memory; serves L3 attention.
///
/// PagedAttention-style block allocation is the canonical implementation,
/// but a simple contiguous KV is also a valid L2.
pub trait CacheBackend: Send + Sync {
    /// Reserve a fresh block for `layer` with capacity `n_tokens`.
    fn alloc_kv_block(&self, layer: u32, n_tokens: u32) -> Result<BlockId>;

    /// Look up a prefix hash; return the block list if cached.
    /// Implementations that don't support prefix dedup return `None`.
    fn dedup_prefix(&self, prompt_hash: u64) -> Option<Vec<BlockId>>;

    /// Evict `n_bytes` worth of LRU blocks. Returns bytes actually freed.
    fn evict_lru(&self, n_bytes: usize) -> Result<usize>;

    /// Total bytes currently reserved across all blocks.
    fn bytes_in_use(&self) -> usize;
}

// ═══════════════════════════════════════════════════════════════════════
// L3 — Compute Primitives
// ═══════════════════════════════════════════════════════════════════════

/// Opaque tensor view. The published ABI doesn't commit to a layout in
/// v0.x — implementations supply whatever is natural for them. v1.0 will
/// freeze a row-major f16/bf16 + quantized-block layout.
#[derive(Copy, Clone, Debug)]
pub struct TensorView {
    /// Device pointer to the first element.
    pub ptr: DevicePtr,
    /// Element count along the contracted (last) dimension.
    pub cols: usize,
    /// Number of rows.
    pub rows: usize,
    /// Format tag.
    pub fmt: QuantFormat,
}

/// L3 — the core compute kernels every model arch uses.
///
/// **Required for UAIA-CORE conformance:** `gemv_quant` (Q4_K minimum),
/// `flash_attn_decode`, `rope`, `rms_norm`, `embed_lookup`, `argmax`.
pub trait ComputeBackend: Send + Sync {
    /// Quantized GEMV: `out = W @ a` where `W` is quantized, `a` is f32.
    /// Implementations dispatch on `fmt`.
    fn gemv_quant(&self, w: TensorView, a: TensorView, out: TensorView, fmt: QuantFormat) -> Result<()>;

    /// Flash-style attention decoder, Q_len = 1. Reads K/V from a cache
    /// (typed at L2) and writes the attention output.
    fn flash_attn_decode(&self, q: TensorView, k: TensorView, v: TensorView, out: TensorView,
                          kv_len: u32, head_dim: u32, num_heads: u32, num_kv_heads: u32,
                          scale: f32) -> Result<()>;

    /// RoPE in place on q + k. Implementations may take `pos` from a
    /// device-side buffer; CPU vs GPU `pos` is an implementation detail.
    fn rope(&self, q: TensorView, k: TensorView, theta: f32, pos: u32) -> Result<()>;

    /// RMSNorm in place: `x = x * weight / rms(x)`.
    fn rms_norm(&self, x: TensorView, weight: TensorView, eps: f32) -> Result<()>;

    /// Fused SwiGLU: `gate = silu(gate) * up`.
    fn fused_silu_mul(&self, gate: TensorView, up: TensorView) -> Result<()>;

    /// Embedding lookup. Writes `table[id]` into `out`.
    fn embed_lookup(&self, table: TensorView, id: u32, out: TensorView) -> Result<()>;

    /// On-device argmax over a logit row. Returns the token id.
    fn argmax(&self, logits: TensorView) -> Result<u32>;

    /// Optional: full sampler. Default impl downloads to host and
    /// implements top-k/top-p/temperature in software.
    fn sample(&self, logits: TensorView, params: &SamplingParams) -> Result<u32>;
}

// ═══════════════════════════════════════════════════════════════════════
// L4 — Model Runtime
// ═══════════════════════════════════════════════════════════════════════

/// Architecture identifier. Implementations declare what they support.
pub type ArchId = &'static str;

/// Per-arch behavior flags. Lets one runtime serve many arches with the
/// same forward path, dispatching on these booleans.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArchVariant {
    /// MoE: renormalize selected expert weights (Mixtral/Qwen3-MoE) vs raw probs (OLMoE).
    pub moe_normalize_weights: bool,
    /// MoE: routing weight scale (DeepSeek-MoE).
    pub moe_expert_weights_scale: f32,
    /// MoE: routed top-k plus shared experts (Qwen2-MoE, DeepSeek-V2/V3).
    pub moe_has_shared_experts: bool,
    /// Q/K RMSNorm: per-head (Qwen3) vs full-vec (OLMoE).
    pub qk_norm_per_head: bool,
    /// Q/K norm applied AFTER RoPE (Llama4) vs BEFORE (Qwen3).
    pub qk_norm_post_rope: bool,
    /// Per-channel RoPE long/short factors (Phi3 longrope).
    pub rope_long_factors: bool,
    /// Input-embedding scale × sqrt(n_embd) (Gemma).
    pub embed_scale: f32,
    /// Attention-score softcap (Gemma2). 0 = off.
    pub attn_softcap: f32,
    /// Final logits softcap (Gemma2). 0 = off.
    pub final_logit_softcap: f32,
    /// Sliding-window attention size — 0 = global. Gemma2/3 ISWA when > 0.
    pub sliding_window: usize,
    /// Sandwich norms — extra RMSNorm after attn / FFN blocks (Gemma2/3).
    pub use_post_attn_norm: bool,
    /// Sandwich norms — extra RMSNorm after FFN block (Gemma2/3).
    pub use_post_ffn_norm: bool,
}

/// L4 — per-architecture forward pass.
pub trait ModelRuntime: Send {
    /// What spec version this runtime implements.
    fn uaia_spec_version(&self) -> &'static str { UAIA_SPEC_VERSION }

    /// Which architecture variant this runtime is built for.
    fn architecture(&self) -> ArchId;

    /// Per-arch variant flags.
    fn arch_variant(&self) -> &ArchVariant;

    /// Single-token decode forward pass. Returns the logits row.
    fn forward_decode(&mut self, token: u32, pos: u32) -> Result<TensorView>;

    /// Prefill — process a sequence of input tokens, advance KV cache.
    fn forward_prefill(&mut self, tokens: &[u32]) -> Result<TensorView>;

    /// Capture a CUDA-graph-style replay of the decode forward.
    /// Implementations without graph support return `Ok(())` and replay
    /// is a no-op (which falls back to per-launch forward).
    fn capture_decode_graph(&mut self) -> Result<()> { Ok(()) }

    /// Replay the captured decode graph. Default = call `forward_decode`.
    fn replay_decode_graph(&mut self, token: u32, pos: u32) -> Result<TensorView> {
        self.forward_decode(token, pos)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// L5 — Orchestration / Scheduler
// ═══════════════════════════════════════════════════════════════════════

/// Opaque request handle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// A pending request: prompt + sampling params.
#[derive(Clone, Debug)]
pub struct Request {
    /// Input token ids.
    pub prompt_tokens: Vec<u32>,
    /// Sampling configuration.
    pub sampling: SamplingParams,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
}

/// One scheduler step output.
#[derive(Debug, Default)]
pub struct SchedulerStep {
    /// Token id generated for each currently-running request this step.
    pub outputs: Vec<(RequestId, u32)>,
    /// Requests that hit EOS / max_tokens / cancel.
    pub finished: Vec<RequestId>,
}

/// Snapshot of scheduler state — for /metrics, conformance, debugging.
#[derive(Debug, Default, Clone)]
pub struct SchedulerStats {
    /// Currently running.
    pub running: usize,
    /// Waiting in queue.
    pub waiting: usize,
    /// Preempted to host memory.
    pub swapped: usize,
    /// Aggregate decoded tok/s across all active requests.
    pub aggregate_tps: f64,
}

/// L5 — request scheduler. Owns the batch policy.
pub trait Scheduler: Send {
    /// Submit a new request; returns its id.
    fn submit(&mut self, req: Request) -> Result<RequestId>;

    /// Run one decode step across the active batch.
    fn step(&mut self) -> Result<SchedulerStep>;

    /// Cancel an in-flight request.
    fn cancel(&mut self, id: RequestId) -> Result<()>;

    /// Snapshot for telemetry / conformance.
    fn stats(&self) -> SchedulerStats;
}

// ═══════════════════════════════════════════════════════════════════════
// L6 — Serving Frontend
// ═══════════════════════════════════════════════════════════════════════

/// Wire protocol the frontend speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireProtocol {
    /// OpenAI `/v1/chat/completions` and friends.
    OpenAI,
    /// Anthropic `/v1/messages`.
    Anthropic,
    /// Ollama `/api/chat`.
    Ollama,
    /// gRPC (TGI/SGLang style).
    Grpc,
}

/// L6 — adapter from a wire protocol to a `Scheduler`.
pub trait ServingFrontend: Send {
    /// Which protocol(s) this frontend speaks. May be more than one.
    fn protocols(&self) -> &[WireProtocol];

    /// Bind to the given socket address and serve until interrupted.
    /// Cancellation is implementation-defined (signals, drop, etc.).
    fn serve(&mut self, bind_addr: &str) -> Result<()>;
}

// ═══════════════════════════════════════════════════════════════════════
// Conformance levels
// ═══════════════════════════════════════════════════════════════════════

/// UAIA conformance level claimed by an implementation. Verified by
/// `inx conformance --against <endpoint>`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[allow(missing_docs)]
pub enum ConformanceLevel { Core, Std, Full, Ext }
impl std::fmt::Display for ConformanceLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConformanceLevel::Core => "UAIA-CORE",
            ConformanceLevel::Std  => "UAIA-STD",
            ConformanceLevel::Full => "UAIA-FULL",
            ConformanceLevel::Ext  => "UAIA-EXT",
        })
    }
}

/// One row in a conformance report — model + measured rates + ceiling.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BenchRow {
    /// Model identifier (file name or repo path).
    pub model: String,
    /// Architecture id this model exercised.
    pub arch: String,
    /// Prompt-processing token count.
    pub n_prompt: usize,
    /// Generation token count.
    pub n_gen: usize,
    /// Pure GPU forward + sync + argmax.
    pub decode_raw: LatencyStats,
    /// CUDA-graph (or equivalent) replay forward.
    pub graph_raw: LatencyStats,
    /// User-visible rate including tokenizer + flush.
    pub decode_real: LatencyStats,
    /// Achieved % of the memory-bound ceiling on the test device.
    pub pct_of_dram_ceiling: f64,
}

/// A complete conformance report — what `inx conformance` writes and what
/// goes in `conformance/<impl>-<date>.toml`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConformanceReport {
    /// Implementation identity.
    pub implementation_name: String,
    /// Version of the implementation.
    pub implementation_version: String,
    /// Which UAIA spec version was tested against.
    pub uaia_spec_version: String,
    /// Hardware tested on.
    pub device: DeviceInfo,
    /// Measured effective DRAM/HBM bandwidth in GB/s (or `f64::NAN` if unverified).
    pub measured_dram_bw_gbs: f64,
    /// Conformance level claimed.
    pub level: ConformanceLevel,
    /// Per-model bench rows.
    pub benches: Vec<BenchRow>,
}

impl ConformanceReport {
    /// Best-effort score across all benches: average % of ceiling. Higher
    /// is better. Useful for quick comparison; not the canonical metric.
    pub fn average_pct_of_ceiling(&self) -> f64 {
        if self.benches.is_empty() { return 0.0; }
        let sum: f64 = self.benches.iter().map(|b| b.pct_of_dram_ceiling).sum();
        sum / self.benches.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spec_version_is_published() {
        assert!(!UAIA_SPEC_VERSION.is_empty());
        assert_eq!(UAIA_SPEC_VERSION, "0.1.0");
    }
    #[test]
    fn conformance_level_display() {
        assert_eq!(format!("{}", ConformanceLevel::Core), "UAIA-CORE");
        assert_eq!(format!("{}", ConformanceLevel::Full), "UAIA-FULL");
    }
    #[test]
    fn average_pct_handles_empty() {
        let r = ConformanceReport {
            implementation_name: "inx".into(),
            implementation_version: "0.1.0".into(),
            uaia_spec_version: UAIA_SPEC_VERSION.into(),
            device: DeviceInfo { name: "test".into(), vram_bytes: 0,
                backend: "cuda".into(), compute_cap: "8.9".into() },
            measured_dram_bw_gbs: 232.0,
            level: ConformanceLevel::Core,
            benches: vec![],
        };
        assert_eq!(r.average_pct_of_ceiling(), 0.0);
    }
}
