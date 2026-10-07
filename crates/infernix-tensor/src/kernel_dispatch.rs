// ══════════════════════════════════════════════════════════════════════════════
// KERNEL DISPATCH — Format-aware kernel routing for mixed-precision models
// ══════════════════════════════════════════════════════════════════════════════
//
// Central registry that maps (quant_format, operation) → CUDA kernel.
// Models with mixed precision (e.g., Q4_K gate + Q5_0 down + f32 norm)
// automatically get the right kernel for each tensor.
//
// No cuBLAS — all custom CUDA kernels in pure Rust.
// No C/C++ dependencies — PTX/NVRTC compiled inline.
//
// Design principles:
//   1. Format auto-discovery: scan model tensors → load only needed kernels
//   2. Per-tensor dispatch: each tensor has its own format → correct kernel
//   3. Extensible: add new formats by adding entries to the registry
//   4. Zero overhead: kernel lookup is a HashMap hit at inference time

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cudarc::driver::safe::{CudaSlice, LaunchConfig, PushKernelArg};

use super::cuda::{CudaContextWrapper, QuantFormat};

// ══════════════════════════════════════════════════════════════════════════════
// OPERATION TYPES — what the engine needs to do
// ══════════════════════════════════════════════════════════════════════════════

/// All kernel operation types the engine supports.
/// Each operation can have format-specific variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelOp {
    /// Matrix-vector multiply (weight-only quantized → f32 output)
    Gemv,
    /// MoE slot-indirect N-column GEMV: weight slab selected from an expert
    /// pool via a device slot table, `ncols` activation columns per slab. This
    /// is what lets one cached expert serve several batched tokens with a
    /// single weight-DRAM pass (continuous batching).
    MoeGemvBatchN,
    /// Fused gate+up GEMV with inline SiLU*mul (SwiGLU FFN)
    GemvFusedGateUp,
    /// f32 matrix-vector multiply (dequantized weights)
    GemvF32,
    /// f16 matrix-vector multiply (for LM head)
    GemvF16,
    /// RMSNorm
    RmsNorm,
    /// Fused residual + RMSNorm
    FusedResidualNorm,
    /// Rotary position embedding
    Rope,
    /// Fused RoPE K + cache store
    FusedRopeStore,
    /// Flash attention decode (graph-compatible, reads pos from GPU)
    AttnDecode,
    /// KV cache store (graph-compatible, reads pos from GPU)
    CacheStore,
    /// Fused SiLU + element-wise multiply
    FusedSiluMul,
    /// Element-wise operations (add, mul, etc.)
    Elementwise,
    /// Argmax reduction
    Argmax,
    /// Embedding lookup (f16 table → f32)
    Embedding,
}

// ══════════════════════════════════════════════════════════════════════════════
// KERNEL ENTRY — metadata for a single kernel
// ══════════════════════════════════════════════════════════════════════════════

/// Metadata for a single CUDA kernel function.
#[derive(Debug, Clone)]
pub struct KernelEntry {
    /// Module name (used to look up loaded PTX/NVRTC module)
    pub module: &'static str,
    /// Function name within the module
    pub function: &'static str,
    /// Default block dimension
    pub block_dim: (u32, u32, u32),
    /// Default shared memory size (bytes)
    pub smem_bytes: u32,
}

impl KernelEntry {
    const fn new(module: &'static str, function: &'static str) -> Self {
        Self {
            module,
            function,
            block_dim: (256, 1, 1),
            smem_bytes: 0,
        }
    }

    // `with_smem` used to build entries with non-zero shared-memory. Every
    // current entry uses `new` (smem = 0) and the shared-mem sites open-code
    // their config (mmvq stages need dynamic smem = f(cols)). Removed as dead
    // code 2026-07-07; re-add when a REGISTRY entry actually needs static smem.
}

// ══════════════════════════════════════════════════════════════════════════════
// KERNEL KEY — (format, operation) pair
// ══════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KernelKey {
    format: QuantFormat,
    op: KernelOp,
}

// ══════════════════════════════════════════════════════════════════════════════
// KERNEL DISPATCH — the central registry
// ══════════════════════════════════════════════════════════════════════════════

/// Central kernel dispatch registry.
/// Maps (QuantFormat, KernelOp) → KernelEntry.
/// Provides format-aware kernel lookup for mixed-precision models.
pub struct KernelDispatch {
    entries: HashMap<KernelKey, KernelEntry>,
    ctx: Arc<CudaContextWrapper>,
}

impl KernelDispatch {
    /// Create a new KernelDispatch with the default kernel registry.
    /// Does NOT load kernels — call `load_for_formats()` after creation.
    pub fn new(ctx: Arc<CudaContextWrapper>) -> Self {
        Self {
            entries: Self::build_registry(),
            ctx,
        }
    }

    /// Build the complete kernel registry.
    /// This is the single source of truth for all kernel routing.
    fn build_registry() -> HashMap<KernelKey, KernelEntry> {
        let mut m = HashMap::new();

        // ── GEMV kernels (format-specific) ──
        // Q4_K family (Q4_K, Q5_K, Q2_K, Q3_K share the same kernel)
        for fmt in [QuantFormat::Q4_K, QuantFormat::Q5_K, QuantFormat::Q2_K, QuantFormat::Q3_K] {
            m.insert(KernelKey { format: fmt, op: KernelOp::Gemv },
                KernelEntry::new("gemv_q4k", "gemv_q4k_f32"));
        }

        // Q5_0 — dedicated kernel
        m.insert(KernelKey { format: QuantFormat::Q5_0, op: KernelOp::Gemv },
            KernelEntry::new("gemv_q5_0", "gemv_q5_0_f32"));

        // Q8_0 — dedicated kernel
        m.insert(KernelKey { format: QuantFormat::Q8_0, op: KernelOp::Gemv },
            KernelEntry::new("gemv_q8_0", "gemv_q8_0_f32"));

        // Q6_K — dedicated kernel (or re-quantized to Q5_0 at load time)
        m.insert(KernelKey { format: QuantFormat::Q6_K, op: KernelOp::Gemv },
            KernelEntry::new("gemv_q6k", "gemv_q6k_f32"));

        // Fallback formats — use gemv_quant module
        for fmt in [QuantFormat::Q4_0, QuantFormat::Q4_1, QuantFormat::Q5_1] {
            m.insert(KernelKey { format: fmt, op: KernelOp::Gemv },
                KernelEntry::new("gemv_quant", "gemv_q5_0_f32"));
        }

        // F32 — direct f32 GEMV
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::Gemv },
            KernelEntry::new("gemv_f32_base", "gemv_f32"));

        // F16 — f16 GEMV (for LM head)
        m.insert(KernelKey { format: QuantFormat::F16, op: KernelOp::Gemv },
            KernelEntry::new("gemv_f16", "gemv_f16"));

        // ── MoE batched (slot-indirect, N columns) ──
        // Continuous batching: an expert chosen by several tokens' routers is
        // read from the pool ONCE and reused across their columns. One entry per
        // quant format; the block-dim mirrors each format's single-column mmvq
        // geometry (K-quants run 2 warps, the 32-wide ones run 4).
        for (fmt, func, block_y) in [
            (QuantFormat::Q4_K, "gemv_q4k_mmvq_id_ncols_f32", 2u32),
            (QuantFormat::Q6_K, "gemv_q6k_mmvq_id_ncols_f32", 2u32),
            (QuantFormat::Q5_0, "gemv_q5_0_mmvq_id_ncols_f32", 4u32),
            (QuantFormat::Q8_0, "gemv_q8_0_mmvq_id_ncols_f32", 4u32),
        ] {
            m.insert(KernelKey { format: fmt, op: KernelOp::MoeGemvBatchN },
                KernelEntry { module: "gemv_q4k_mmvq", function: func,
                              block_dim: (32, block_y, 1), smem_bytes: 0 });
        }

        // ── Fused gate+up kernels (format-specific) ──
        m.insert(KernelKey { format: QuantFormat::Q4_K, op: KernelOp::GemvFusedGateUp },
            KernelEntry::new("gemv_fused_gate_up_q4k", "gemv_fused_gate_up_q4k"));
        m.insert(KernelKey { format: QuantFormat::Q5_0, op: KernelOp::GemvFusedGateUp },
            KernelEntry::new("gemv_fused_gate_up_q5_0", "gemv_fused_gate_up_q5_0"));

        // ── Model-agnostic kernels (always loaded) ──
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::RmsNorm },
            KernelEntry::new("rms_norm", "rms_norm_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::FusedResidualNorm },
            KernelEntry::new("fused_residual_norm", "fused_residual_rmsnorm_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::Rope },
            KernelEntry::new("rope", "rope_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::FusedRopeStore },
            KernelEntry::new("fused_rope_store", "fused_rope_store_k_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::AttnDecode },
            KernelEntry::new("graph_attn", "flash_attn_decode_pos_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::CacheStore },
            KernelEntry::new("graph_cache", "store_to_cache_pos_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::FusedSiluMul },
            KernelEntry::new("fused_silu_mul_mod", "fused_silu_mul_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::Elementwise },
            KernelEntry::new("elementwise", "add_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::Argmax },
            KernelEntry::new("gemv_f32_base", "argmax_f32"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::Embedding },
            KernelEntry::new("copy_embedding_f16", "copy_embedding_f16"));
        m.insert(KernelKey { format: QuantFormat::F32, op: KernelOp::GemvF32 },
            KernelEntry::new("gemv_f32_base", "gemv_f32"));

        m
    }

    // ══════════════════════════════════════════════════════════════════════════
    // KERNEL LOADING — load only the kernels the model needs
    // ══════════════════════════════════════════════════════════════════════════

    /// Load all kernels needed for the given model formats.
    /// Scans the registry and loads only the PTX/NVRTC modules that are
    /// actually referenced by the model's tensor formats.
    pub fn load_for_formats(&self, formats: &HashSet<QuantFormat>) -> Result<(), String> {
        let quiet = std::env::var("INFERNIX_KERNEL_QUIET").is_ok();

        // ── Always-load kernels (model-agnostic) ──
        // The inline source travels with each entry. `load_kernel` is the one
        // place that decides where a module comes from: the checked-in
        // `{name}.ptx` when its kernel manifest still matches the source,
        // NVRTC otherwise. Both loaders go through it, so the staleness rule
        // (the stale `flash_attn.ptx` that silently zeroed GPT-2 attention)
        // cannot be spelled differently in two places.
        let always_modules = [
            ("rms_norm", super::cuda::RMS_NORM_KERNEL),
            ("rope", super::cuda::ROPE_KERNEL),
            ("elementwise", super::cuda::ELEMENTWISE_KERNEL),
            ("flash_attn", super::cuda::FLASH_ATTN_KERNEL),
        ];

        for (name, source) in &always_modules {
            self.ctx.load_kernel(name, source)?;
        }

        // F32 GEMV + Argmax — always needed
        if !self.ctx.has_module("gemv_f32_base") {
            self.ctx.load_ptx("gemv_f32_base", super::cuda::GEMV_F32_BASE_KERNEL)?;
        }

        // F16 GEMV — for quantized LM head
        if !self.ctx.has_module("gemv_f16") {
            self.ctx.load_ptx("gemv_f16", super::cuda::GEMV_F16_KERNEL)?;
        }

        // Persistent LM head kernel
        if !self.ctx.has_module("lm_head_persistent") {
            self.ctx.load_ptx("lm_head_persistent", super::cuda::LM_HEAD_PERSISTENT_KERNEL)?;
        }

        // KV cache kernel
        if !self.ctx.has_module("kv_cache") { self.ctx.load_ptx("kv_cache", super::cuda::KV_CACHE_KERNEL)?; }

        // F16 embedding lookup
        if !self.ctx.has_module("copy_embedding_f16") { self.ctx.load_ptx("copy_embedding_f16", super::cuda::COPY_EMBEDDING_F16_KERNEL)?; }

        // Fused RoPE + cache store
        if !self.ctx.has_module("fused_rope_store") { self.ctx.load_ptx("fused_rope_store", super::cuda::FUSED_ROPE_STORE_KERNEL)?; }

        // Fused residual+RMSNorm
        if !self.ctx.has_module("fused_residual_norm") { self.ctx.load_ptx("fused_residual_norm", super::cuda::FUSED_RESIDUAL_RMSNORM_KERNEL)?; }

        // Fused SiLU+mul
        if !self.ctx.has_module("fused_silu_mul_mod") { self.ctx.load_ptx("fused_silu_mul_mod", super::cuda::FUSED_SILU_MUL_KERNEL)?; }

        // Graph-compatible kernels
        if !self.ctx.has_module("graph_attn") { self.ctx.load_ptx("graph_attn", super::cuda::GRAPH_ATTN_DECODE_KERNEL)?; }
        if !self.ctx.has_module("graph_cache") { self.ctx.load_ptx("graph_cache", super::cuda::GRAPH_STORE_CACHE_KERNEL)?; }

        // ── Format-dependent GEMV kernels ──
        // Track skipped modules for the end-of-load summary so the user can see
        // EXACTLY which kernels were disabled by format detection (vs. always-loaded).
        let mut skipped: Vec<&'static str> = Vec::new();

        let any_quant = formats.iter().any(|f| f.has_dedicated_kernel());
        if !any_quant {
            for m in ["gemv_q4k", "gemv_fused_gate_up_q4k", "gemv_unified",
                      "gemv_q8_0", "gemv_q5_0", "gemv_fused_gate_up_q5_0",
                      "gemv_q6k", "gemv_quant"] { skipped.push(m); }
            self.print_kernel_summary(formats, &skipped, quiet);
            return Ok(());
        }

        // Q4_K family (Q4_K, Q5_K, Q2_K, Q3_K share the same kernel)
        let need_k_quant = formats.contains(&QuantFormat::Q4_K)
            || formats.contains(&QuantFormat::Q5_K)
            || formats.contains(&QuantFormat::Q2_K)
            || formats.contains(&QuantFormat::Q3_K);

        if need_k_quant {
            if !self.ctx.has_module("gemv_q4k") {
                // Disk-first: `gemv_q4k.ptx` is checked in, so this skips
                // NVRTC while the artifact's manifest still matches.
                self.ctx.load_kernel("gemv_q4k", super::cuda::GEMV_Q4K_KERNEL)?;
            }
            if !self.ctx.has_module("gemv_fused_gate_up_q4k") {
                self.ctx.load_ptx("gemv_fused_gate_up_q4k", super::cuda::GEMV_FUSED_GATE_UP_Q4K_KERNEL)?;
            }
        } else {
            skipped.push("gemv_q4k");
            skipped.push("gemv_fused_gate_up_q4k");
        }

        // Unified GEMV kernel — handles ALL formats in one module
        let has_unified = formats.contains(&QuantFormat::Q4_K)
            || formats.contains(&QuantFormat::Q5_0)
            || formats.contains(&QuantFormat::Q8_0)
            || formats.contains(&QuantFormat::Q6_K);
        if has_unified {
            if !self.ctx.has_module("gemv_unified") {
                self.ctx.load_ptx("gemv_unified", super::cuda::GEMV_UNIFIED_KERNEL)?;
            }
        } else {
            skipped.push("gemv_unified");
        }

        // Q8_0
        if formats.contains(&QuantFormat::Q8_0) {
            if !self.ctx.has_module("gemv_q8_0") {
                self.ctx.load_ptx("gemv_q8_0", super::cuda::GEMV_Q8_0_KERNEL)?;
            }
        } else { skipped.push("gemv_q8_0"); }

        // Q5_0
        if formats.contains(&QuantFormat::Q5_0) {
            if !self.ctx.has_module("gemv_q5_0") {
                self.ctx.load_ptx("gemv_q5_0", super::cuda::GEMV_Q5_0_KERNEL)?;
            }
            if !self.ctx.has_module("gemv_fused_gate_up_q5_0") {
                self.ctx.load_ptx("gemv_fused_gate_up_q5_0", super::cuda::GEMV_FUSED_GATE_UP_Q5_0_KERNEL)?;
            }
        } else { skipped.push("gemv_q5_0"); skipped.push("gemv_fused_gate_up_q5_0"); }

        // Q6_K — dedicated kernel (or re-quantized to Q5_0 at load time)
        if formats.contains(&QuantFormat::Q6_K) {
            if !self.ctx.has_module("gemv_q6k") {
                self.ctx.load_ptx("gemv_q6k", super::cuda::GEMV_Q6K_KERNEL)?;
            }
        } else { skipped.push("gemv_q6k"); }

        // Fallback gemv_quant module
        let need_gemv_quant = formats.contains(&QuantFormat::Q4_0)
            || formats.contains(&QuantFormat::Q4_1)
            || formats.contains(&QuantFormat::Q5_1);
        if need_gemv_quant {
            if !self.ctx.has_module("gemv_quant") {
                // Disk-first — `gemv_quant.ptx` is 123 KB of NVRTC saved.
                self.ctx.load_kernel("gemv_quant", super::cuda::GEMV_QUANT_KERNEL)?;
            }
        } else { skipped.push("gemv_quant"); }

        self.print_kernel_summary(formats, &skipped, quiet);
        Ok(())
    }

    /// One-line load summary: shows loaded kernels and skipped/disabled kernels
    /// so it's obvious which ones the format detector turned off.
    fn print_kernel_summary(&self, formats: &HashSet<QuantFormat>, skipped: &[&'static str], quiet: bool) {
        if quiet { return; }
        let loaded: Vec<String> = self.ctx.loaded_modules().into_iter().collect();
        let mut fmt_str: Vec<String> = formats.iter().map(|f| format!("{:?}", f)).collect();
        fmt_str.sort();
        eprintln!("[kernel] formats detected: [{}]", fmt_str.join(", "));
        eprintln!("[kernel] loaded {} modules:  {:?}", loaded.len(), loaded);
        if !skipped.is_empty() {
            eprintln!("[kernel] disabled {} modules: {:?}  (format not present in this model)",
                     skipped.len(), skipped);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // KERNEL LOOKUP — find the right kernel for a (format, op) pair
    // ══════════════════════════════════════════════════════════════════════════

    /// **Registry lookup without a CUDA context.**
    ///
    /// Same (format, op) → kernel routing as [`Self::get`], backed by the same
    /// [`Self::build_registry`] table, for callers that already own a context
    /// and only need the routing decision. Keeps one registry authoritative
    /// instead of a second format→kernel list drifting beside it.
    pub fn lookup(format: QuantFormat, op: KernelOp) -> Option<&'static KernelEntry> {
        use std::sync::OnceLock;
        static REG: OnceLock<HashMap<KernelKey, KernelEntry>> = OnceLock::new();
        REG.get_or_init(Self::build_registry)
            .get(&KernelKey { format, op })
    }

    /// Look up a kernel entry for the given format and operation.
    /// Returns None if no kernel is registered for this combination.
    pub fn get(&self, format: QuantFormat, op: KernelOp) -> Option<&KernelEntry> {
        self.entries.get(&KernelKey { format, op })
    }

    /// Look up a kernel, falling back to F32 if the format has no dedicated kernel.
    /// This handles formats like Q4_0, Q4_1, Q5_1 that fall through to dequant+f32.
    pub fn get_or_fallback(&self, format: QuantFormat, op: KernelOp) -> Option<&KernelEntry> {
        self.get(format, op).or_else(|| self.get(QuantFormat::F32, op))
    }

    /// Check if the context has loaded the module needed for a kernel.
    pub fn is_loaded(&self, format: QuantFormat, op: KernelOp) -> bool {
        if let Some(entry) = self.get(format, op) {
            self.ctx.has_module(entry.module)
        } else {
            false
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // DISPATCH HELPERS — convenient launch methods
    // ══════════════════════════════════════════════════════════════════════════

    /// Launch a GEMV kernel for the given format.
    /// Handles grid/block dimension calculation based on matrix shape.
    pub fn launch_gemv(
        &self,
        format: QuantFormat,
        input: &CudaSlice<f32>,
        data: &CudaSlice<u8>,
        output: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        // Retained in the signature for future kernels whose grid/smem depend
        // on the block count (currently we derive it from `cols` inside each
        // dispatch — `num_blocks` is redundant). Prefix keeps the public API
        // unchanged while silencing the unused-var warning honestly.
        _num_blocks: usize,
    ) -> Result<(), String> {
        let entry = self.get(format, KernelOp::Gemv)
            .ok_or_else(|| format!("no GEMV kernel for {:?}", format))?;

        let module = self.ctx.get_module(entry.module)
            .ok_or_else(|| format!("{} not loaded", entry.module))?;
        let func = module.load_function(entry.function)
            .map_err(|e| format!("{}: {}", entry.function, e))?;

        // Grid dimension depends on kernel type
        let grid_x = match format {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q2_K | QuantFormat::Q3_K => {
                ((rows as u32 + 3) / 4).max(1)
            }
            _ => rows as u32,
        };

        // Blocks per row depends on block size
        let blocks_per_row = match format {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K |
            QuantFormat::Q2_K | QuantFormat::Q3_K => cols / 256,
            QuantFormat::Q8_0 | QuantFormat::Q4_0 | QuantFormat::Q4_1 |
            QuantFormat::Q5_0 | QuantFormat::Q5_1 => cols / 32,
            _ => 0,
        };

        // Shared memory depends on format
        let smem = match format {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q2_K | QuantFormat::Q3_K => {
                let aligned_cols = ((cols + 3) & !3) as u32;
                aligned_cols + blocks_per_row as u32 * 4 + 128
            }
            QuantFormat::Q6_K => ((cols + 255) & !255) as u32,
            _ => 0,
        };

        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: entry.block_dim,
            shared_mem_bytes: if smem > 0 { smem } else { entry.smem_bytes },
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(data)
                .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| format!("{}: {}", entry.function, e))
    }

    /// Launch a fused gate+up GEMV kernel.
    /// Requires both gate and up to be the same format.
    pub fn launch_fused_gate_up(
        &self,
        format: QuantFormat,
        input: &CudaSlice<f32>,
        gate_data: &CudaSlice<u8>,
        up_data: &CudaSlice<u8>,
        output: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        num_blocks: usize,
    ) -> Result<(), String> {
        let entry = self.get(format, KernelOp::GemvFusedGateUp)
            .ok_or_else(|| format!("no fused gate+up kernel for {:?}", format))?;

        let module = self.ctx.get_module(entry.module)
            .ok_or_else(|| format!("{} not loaded", entry.module))?;
        let func = module.load_function(entry.function)
            .map_err(|e| format!("{}: {}", entry.function, e))?;

        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: entry.block_dim,
            shared_mem_bytes: entry.smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(gate_data).arg(up_data)
                .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(num_blocks as i32))
                .launch(cfg)
        }.map(|_| ()).map_err(|e| format!("{}: {}", entry.function, e))
    }

    /// Get the CUDA context reference.
    pub fn ctx(&self) -> &CudaContextWrapper {
        &self.ctx
    }

    /// Get the raw stream handle for graph capture/replay.
    pub fn stream_handle(&self) -> super::cuda::cuda_graph_sys::CUstream {
        super::cuda::raw_stream_handle(&self.ctx.stream)
    }
}
