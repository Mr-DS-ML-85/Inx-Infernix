//! Infernix Engine — central orchestrator.
//!
//! Wires together: Backend, Scheduler, KV Cache, Sampler, DFlash, MoE Stackable.

use std::sync::Arc;
use tokio::sync::Mutex;

use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::TokenizerWrapper;

use crate::backend::{Backend, TokenStream};
use crate::backends::CpuBackend;
#[cfg(feature = "cuda")]
use crate::backends::TurboBackend;
use crate::block_allocator::BlockAllocator;
use crate::dflash::{DFlashEngine, DFlashConfig};
use crate::flags::{EngineFlags, FlagOverrides};
use crate::kv_cache::KvCacheManager;
use crate::mla::{MlaAttention, MlaConfig, MlaKvCache};
use crate::mtp::{MtpProposer, MtpWeights};
use crate::moe_stackable::MoeStackableCache;
use crate::scheduler::{Scheduler, SchedulerStats};

pub struct InfernixEngine {
    pub config: InfernixConfig,
    pub flags: EngineFlags,
    backend: Box<dyn Backend>,
    tokenizer: Option<TokenizerWrapper>,
    scheduler: Arc<Mutex<Scheduler>>,
    kv_cache: Option<KvCacheManager>,
    dflash: Option<DFlashEngine>,
    /// DeepSeek MTP (NextN) drafter — populated when the model carries
    /// `nextn.*` tensors AND --spec-type draft-mtp is requested.
    mtp: Option<MtpProposer>,
    moe_cache: Option<MoeStackableCache>,
    mla_attention: Option<MlaAttention>,
    mla_kv_cache: Option<MlaKvCache>,
    backend_name: String,
    start_time: std::time::Instant,

    /// Absolute path of the currently loaded GGUF (None before load_model).
    /// Drives `/v1/models` id + the served-model-name in serve mode.
    loaded_model_path: Option<String>,
    /// Loaded model's arch (e.g. "qwen2", "olmoe", "falcon-h1"). Reported on
    /// /v1/models so OpenAI clients can match it against tool/template hints.
    loaded_model_arch: Option<String>,
    /// Wall-clock seconds since epoch when the model finished loading. Replaces
    /// the hardcoded 0 in /v1/models' `created` field (OpenAI parity).
    loaded_model_created: i64,
    /// Chat template resolved at load time (from GGUF metadata or CLI override).
    /// `None` until `load_model` populates it; `render_messages` handles None by
    /// falling back to an arch-specific built-in. Exposed via
    /// `loaded_chat_template()` for the server request handler.
    loaded_chat_template: Option<infernix_model::chat_template::ChatTemplate>,
    /// CLI/config overrides captured by `apply_flag_overrides`, kept so
    /// `load_model` can re-apply them after `EngineFlags::auto_detect`
    /// overwrites `self.flags`. `serve` applies overrides BEFORE loading the
    /// model (main.rs), so without this the assignment at the auto-detect site
    /// silently discarded every flag the user passed on the command line.
    flag_overrides: Option<FlagOverrides>,
}

impl InfernixEngine {
    pub fn new(config: InfernixConfig) -> Self {
        let mode = match config.scheduler.mode.as_str() {
            "interactive" => SchedulerMode::Interactive,
            "throughput" => SchedulerMode::Throughput,
            _ => SchedulerMode::Balanced,
        };
        let scheduler = Scheduler::new(
            mode,
            config.scheduler.max_batch_size,
            config.scheduler.max_queue_size,
        );

        // Auto-detect CUDA and use TurboBackend if available
        #[cfg(feature = "cuda")]
        let (backend, backend_name): (Box<dyn Backend>, String) = if infernix_tensor::cuda::is_cuda_available() {
            tracing::info!("CUDA detected — using TurboBackend (GPU)");
            (Box::new(TurboBackend::new(config.clone())), "turbo".to_string())
        } else {
            tracing::info!("CUDA not available — using CpuBackend");
            (Box::new(CpuBackend::new(config.clone())), "cpu".to_string())
        };

        #[cfg(not(feature = "cuda"))]
        let (backend, backend_name): (Box<dyn Backend>, String) = {
            (Box::new(CpuBackend::new(config.clone())), "cpu".to_string())
        };

        Self {
            config,
            flags: EngineFlags::default(),
            backend,
            tokenizer: None,
            scheduler: Arc::new(Mutex::new(scheduler)),
            kv_cache: None,
            dflash: None,
            mtp: None,
            moe_cache: None,
            mla_attention: None,
            mla_kv_cache: None,
            backend_name,
            start_time: std::time::Instant::now(),
            loaded_model_path: None,
            loaded_model_arch: None,
            loaded_model_created: 0,
            loaded_chat_template: None,
            flag_overrides: None,
        }
    }

    /// Create engine with a specific backend.
    pub fn with_backend(config: InfernixConfig, backend: Box<dyn Backend>, name: String) -> Self {
        let mode = match config.scheduler.mode.as_str() {
            "interactive" => SchedulerMode::Interactive,
            "throughput" => SchedulerMode::Throughput,
            _ => SchedulerMode::Balanced,
        };
        let scheduler = Scheduler::new(
            mode,
            config.scheduler.max_batch_size,
            config.scheduler.max_queue_size,
        );

        Self {
            config,
            flags: EngineFlags::default(),
            backend,
            tokenizer: None,
            scheduler: Arc::new(Mutex::new(scheduler)),
            kv_cache: None,
            dflash: None,
            mtp: None,
            moe_cache: None,
            mla_attention: None,
            mla_kv_cache: None,
            backend_name: name,
            start_time: std::time::Instant::now(),
            loaded_model_path: None,
            loaded_model_arch: None,
            loaded_model_created: 0,
            loaded_chat_template: None,
            flag_overrides: None,
        }
    }

    /// Load a model via the backend.
    ///
    /// Auto-detects engine flags from model metadata, then initializes
    /// DFlash, MoE Stackable, and MLA based on those flags.
    pub async fn load_model(&mut self, model_path: &str, tokenizer_path: &str) -> Result<()> {
        tracing::info!("Loading model from: {model_path}");

        // Sneak a peek at GGUF metadata BEFORE tokenizer load so we have the
        // arch string to report in /v1/models even if tokenizer build fails.
        if let Ok(gguf) = infernix_model::GgufReader::open(model_path) {
            self.loaded_model_arch = Some(gguf.architecture().to_string());
        }
        self.loaded_model_path = Some(model_path.to_string());
        self.loaded_model_created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64).unwrap_or(0);

        // Tokenizer resolution order matches `infernix run`:
        //   1. explicit --tokenizer path (if non-empty AND exists),
        //   2. sibling tokenizer.json next to the GGUF,
        //   3. build from GGUF metadata (gpt2-family byte-level BPE).
        let tokenizer = if !tokenizer_path.is_empty() && std::path::Path::new(tokenizer_path).exists() {
            TokenizerWrapper::from_file(tokenizer_path)?
        } else {
            let sib = std::path::Path::new(model_path)
                .parent().unwrap_or(std::path::Path::new("."))
                .join("tokenizer.json");
            if sib.exists() {
                tracing::info!("Tokenizer: sibling {}", sib.display());
                TokenizerWrapper::from_file(sib.to_string_lossy().as_ref())?
            } else {
                let gguf = infernix_model::GgufReader::open(model_path)?;
                TokenizerWrapper::from_gguf(&gguf)?
            }
        };
        self.tokenizer = Some(tokenizer);

        // Create model spec
        let spec = ModelSpec {
            path: model_path.to_string(),
            tokenizer_path: tokenizer_path.to_string(),
            ..Default::default()
        };

        // Load via backend
        self.backend.load_model(&spec).await?;

        // Auto-detect engine flags from model metadata.
        // VRAM budget: use config value if set, otherwise assume 8GB for RTX 4060.
        let vram_mb = if self.config.memory.max_gpu_memory_mb > 0 {
            self.config.memory.max_gpu_memory_mb
        } else {
            8192
        };
        self.flags = EngineFlags::auto_detect(&spec, vram_mb);
        // Re-apply CLI overrides. `serve` calls `apply_flag_overrides` BEFORE
        // `load_model`, so the assignment above would otherwise discard every
        // flag the user passed on the command line. Auto-detect first (model +
        // hardware baseline), then explicit overrides win; `None` fields leave
        // the detected default alone.
        if let Some(ref ov) = self.flag_overrides {
            self.flags.apply_overrides(ov);
        }

        tracing::info!("Engine flags: {}", self.flags.summary());

        // Initialize KV cache
        let block_size = self.config.cache.block_size;
        let num_blocks = 256; // Default, configurable via scheduler.max_batch_size
        let num_layers = spec.num_layers;
        let num_heads = spec.num_kv_heads;
        let head_dim = spec.head_dim;

        let allocator = BlockAllocator::new(num_blocks, block_size, num_layers, num_heads, head_dim);
        let kv_cache = KvCacheManager::new(allocator);
        self.kv_cache = Some(kv_cache);

        // Initialize DFlash if enabled via flags or config
        if self.flags.dflash || self.config.experimental.dflash_enabled {
            let dflash_config = DFlashConfig::default();
            let mut dflash = DFlashEngine::new(dflash_config);
            dflash.load_draft_model(model_path, spec.vocab_size, spec.hidden_size)?;
            self.dflash = Some(dflash);
            tracing::info!("DFlash speculative decoding enabled");
        }

        // Initialize MTP (DeepSeek NextN) drafter when the model carries
        // nextn.* tensors AND the spec-type requests it (INFERNIX_SPEC_TYPE,
        // set by `serve --spec-type draft-mtp`). No-ops silently otherwise —
        // models without NextN weights simply don't get a drafter.
        if let Ok(gguf) = infernix_model::GgufReader::open(model_path) {
            let spec_type = std::env::var("INFERNIX_SPEC_TYPE").unwrap_or_default();
            let wants_mtp = spec_type.split(',').any(|s| s.trim() == "draft-mtp")
                || crate::mtp::mtp_shared();
            // The turbo/CUDA backend loads NextN weights into the model itself
            // (dims derived from the GGUF tensors, which handles converters
            // whose MTP head differs from the trunk). Only fall back to this
            // engine-level loader when the backend did not install one.
            if wants_mtp && self.mtp.is_none() {
                match load_mtp_weights(&gguf, &spec) {
                    Ok(weights) => {
                        let eps = gguf.get_f32("deepseek_v3.attention.layer_norm_rms_epsilon")
                            .or_else(|| gguf.get_f32("deepseek_v2.attention.layer_norm_rms_epsilon"))
                            .unwrap_or(1e-6);
                        let depth = std::env::var("INFERNIX_MTP_DEPTH")
                            .ok().and_then(|d| d.parse::<usize>().ok())
                            .unwrap_or(1).clamp(1, 4);
                        match MtpProposer::new(weights, eps, depth) {
                            Ok(proposer) => {
                                tracing::info!(
                                    "MTP (NextN) speculative decoding enabled: depth={depth} eps={eps}"
                                );
                                self.mtp = Some(proposer);
                            }
                            Err(e) => tracing::warn!("MTP weights rejected, drafting disabled: {e}"),
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            "--spec-type draft-mtp but no usable nextn.* tensors in this GGUF: {e}"
                        );
                    }
                }
            }
        }

        // Initialize MoE Stackable if flag is active and model is MoE
        if self.flags.moe_stackable && (spec.is_moe || spec.num_experts > 1) {
            let moe_cache = MoeStackableCache::new(
                spec.num_experts,
                spec.num_active_experts,
                1, // shared experts
                spec.num_layers,
                spec.num_kv_heads,
                spec.head_dim,
                self.flags.kv_quant_bits as usize,
            );
            self.moe_cache = Some(moe_cache);
            tracing::info!("MoE Stackable compression enabled for {} experts ({} active)",
                spec.num_experts, spec.num_active_experts);
        }

        // Initialize MLA if flag is active and model supports it
        if self.flags.mla && (spec.supports_mla || spec.architecture.to_lowercase().contains("deepseek")) {
            let d_c = if spec.d_c > 0 { spec.d_c } else { 512 };
            let d_rope = if spec.d_rope > 0 { spec.d_rope } else { 64 };
            let d_content = spec.head_dim.saturating_sub(d_rope);

            let mla_config = MlaConfig {
                d_model: spec.hidden_size,
                num_heads: spec.num_heads,
                num_kv_heads: spec.num_kv_heads,
                head_dim: spec.head_dim,
                d_c,
                d_rope,
                d_content,
                num_layers: spec.num_layers,
                use_absorption: true,
            };

            let mla_attention = MlaAttention::new(mla_config.clone());
            let mla_kv_cache = MlaKvCache::new(d_c, d_rope, spec.num_kv_heads, spec.num_layers);

            self.mla_attention = Some(mla_attention);
            self.mla_kv_cache = Some(mla_kv_cache);

            let compression = (2.0 * spec.head_dim as f64 * spec.num_kv_heads as f64)
                / (d_c as f64 + spec.num_kv_heads as f64 * d_rope as f64);
            tracing::info!(
                "MLA enabled: d_c={}, d_rope={}, d_content={}, {:.1}x KV compression",
                d_c, d_rope, d_content, compression
            );
        }

        tracing::info!("Model loaded via {} backend", self.backend_name);
        Ok(())
    }

    /// Apply CLI flag overrides after construction.
    ///
    /// The overrides are also STASHED, because `serve` applies them before
    /// `load_model` runs and `load_model` reassigns `self.flags` from
    /// `EngineFlags::auto_detect`. Re-applying after auto-detect is what makes
    /// `serve --dflash` etc. actually take effect: auto-detect supplies the
    /// model/hardware-derived baseline, then the explicit overrides win.
    pub fn apply_flag_overrides(&mut self, overrides: &FlagOverrides) {
        self.flag_overrides = Some(overrides.clone());
        self.flags.apply_overrides(overrides);
        tracing::info!("Flags after overrides: {}", self.flags.summary());
    }

    /// Get current engine flags (read-only).
    pub fn flags(&self) -> &EngineFlags {
        &self.flags
    }

    /// Generate tokens (non-streaming).
    pub async fn generate(&self, request: &RequestContext) -> Result<GenerationResult> {
        self.backend.generate(request).await
    }

    /// Drive one short generation so lazily-built resources exist before real
    /// traffic arrives.
    ///
    /// The expensive one is CUDA-graph capture, which happens inside the decode
    /// loop the first time `pos >= 2` and costs 50-120 s on a 35B. Without this,
    /// `serve` accepts connections immediately and hands that bill to the first
    /// paying request, which health checks and load tests read as a hang.
    ///
    /// `max_tokens = 4` is deliberate: it is the smallest value that reaches
    /// `pos >= 2` and therefore actually triggers capture. A 1-token warmup
    /// returns fast and leaves the cost exactly where it was.
    pub async fn warmup(&self) -> Result<()> {
        if !self.is_loaded() {
            return Err(infernix_core::InfernixError::BackendError(
                "warmup: no model loaded".into()));
        }
        let req = RequestContext {
            request_id: "warmup".into(),
            model_id: self.loaded_model_path.clone().unwrap_or_default(),
            prompt: "hi".into(),
            max_tokens: 4,
            temperature: 0.0,
            ..Default::default()
        };
        self.backend.generate(&req).await.map(|_| ())
    }

    /// Stream tokens.
    pub async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        self.backend.stream_tokens(request).await
    }

    /// Generate with continuous batching via the scheduler.
    ///
    /// This is the high-throughput path:
    /// 1. Submit request to scheduler
    /// 2. Scheduler batches with other requests
    /// 3. Execute batch via backend
    /// 4. Return stream of tokens
    pub async fn generate_batched(&mut self, request: RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);

        // Create sequence group for the scheduler
        let seq = SequenceGroup::new(request.clone());
        let group_id = seq.group_id.clone();

        // Submit to scheduler
        let mut scheduler = self.scheduler.lock().await;
        scheduler.submit(seq)
            .map_err(|e| InfernixError::SchedulerError(e))?;
        drop(scheduler);

        // Generate via backend using the scheduled request. On ANY outcome —
        // success, backend error, or client abort — the sequence must be marked
        // finished and one scheduler step must run: `Scheduler::step` is the
        // only place that frees a finished sequence's blocks, and a sequence
        // that never releases its blocks holds a running slot forever,
        // deadlocking future submissions once the pool drains (NEW-028).
        let result = match self.backend.generate(&request).await {
            Ok(r) => r,
            Err(e) => {
                let mut scheduler = self.scheduler.lock().await;
                for seq in scheduler.get_running_mut() {
                    if seq.group_id == group_id {
                        seq.is_finished = true;
                        break;
                    }
                }
                drop(scheduler);
                return Err(e);
            }
        };

        // Mark sequence as finished in scheduler
        let mut scheduler = self.scheduler.lock().await;
        for seq in scheduler.get_running_mut() {
            if seq.group_id == group_id {
                seq.is_finished = true;
                break;
            }
        }
        // One step to release the finished sequence's blocks immediately
        // instead of waiting for an unrelated step that may never come.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64()).unwrap_or(0.0);
        if let Some(ref mut kv) = self.kv_cache {
            scheduler.step(&mut kv.allocator, now);
        }
        drop(scheduler);

        // Stream tokens
        tokio::spawn(async move {
            for tok in result.tokens {
                if tx.send(Ok(tok)).await.is_err() {
                    break;
                }
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    /// Run one scheduler step — for use in a continuous batching loop.
    pub async fn scheduler_step(&mut self, now: f64) -> Result<SchedulerOutput> {
        let mut scheduler = self.scheduler.lock().await;
        match self.kv_cache {
            Some(ref mut kv) => Ok(scheduler.step(&mut kv.allocator, now)),
            None => Err(InfernixError::BackendError("No KV cache initialized".into())),
        }
    }

    /// Get scheduler statistics.
    pub async fn scheduler_stats(&self) -> SchedulerStats {
        let scheduler = self.scheduler.lock().await;
        scheduler.stats()
    }

    /// Get MoE Stackable statistics (if enabled).
    pub fn moe_stats(&self) -> Option<crate::moe_stackable::MoeStackableStats> {
        self.moe_cache.as_ref().map(|c| c.stats())
    }

    /// Get DFlash statistics (if enabled).
    pub fn dflash_stats(&self) -> Option<crate::dflash::DFlashStats> {
        self.dflash.as_ref().map(|d| d.stats.clone())
    }

    /// MTP drafter handle — None when the model has no NextN weights or
    /// --spec-type draft-mtp was not requested.
    pub fn mtp(&mut self) -> Option<&mut MtpProposer> {
        self.mtp.as_mut()
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn mtp_stats(&self) -> Option<crate::mtp::MtpStats> {
        self.mtp.as_ref().map(|m| m.stats.clone())
    }

    /// Aggregated speculative-decode counters (accepted, drafted, steps)
    /// from the active backend — surfaced in /health.
    pub fn spec_decode_stats(&self) -> Option<(u64, u64, u64)> {
        self.backend.spec_decode_stats()
    }

    /// Get MLA statistics (if enabled).
    pub fn mla_stats(&self) -> Option<crate::mla::MlaStats> {
        match (&self.mla_attention, &self.mla_kv_cache) {
            (Some(attn), Some(cache)) => Some(attn.stats(cache)),
            _ => None,
        }
    }

    /// Get the MLA attention module (if enabled).
    pub fn mla_attention(&self) -> Option<&MlaAttention> {
        self.mla_attention.as_ref()
    }

    /// Get the MLA KV cache (if enabled).
    pub fn mla_kv_cache(&self) -> Option<&MlaKvCache> {
        self.mla_kv_cache.as_ref()
    }

    /// Get mutable MLA KV cache (if enabled).
    pub fn mla_kv_cache_mut(&mut self) -> Option<&mut MlaKvCache> {
        self.mla_kv_cache.as_mut()
    }

    /// Get backend name.
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Is a model loaded?
    pub fn is_loaded(&self) -> bool {
        self.backend.is_loaded()
    }

    /// Engine uptime.
    pub fn uptime(&self) -> std::time::Duration {
        self.start_time.elapsed()
    }

    /// OpenAI `/v1/models` id — resolution order:
    ///   1. `INFERNIX_SERVED_MODEL_NAME` env var (CLI `--served-model-name`),
    ///   2. GGUF basename without `.gguf` (e.g. `Qwen2.5-0.5B-Instruct-Q4_K_M`),
    ///   3. `infernix-<arch>` (e.g. `infernix-qwen2`),
    ///   4. `local-model` (legacy fallback).
    /// Matches vLLM `--served-model-name` semantics.
    pub fn served_model_name(&self) -> String {
        if let Ok(name) = std::env::var("INFERNIX_SERVED_MODEL_NAME") {
            if !name.is_empty() { return name; }
        }
        if let Some(path) = &self.loaded_model_path {
            let stem = std::path::Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if !stem.is_empty() { return stem.to_string(); }
        }
        if let Some(arch) = &self.loaded_model_arch {
            return format!("infernix-{arch}");
        }
        "local-model".to_string()
    }

    /// Arch reported by the GGUF (`qwen2`, `olmoe`, `falcon-h1`, ...). None
    /// before a model is loaded.
    pub fn loaded_model_arch(&self) -> Option<&str> {
        self.loaded_model_arch.as_deref()
    }

    /// Unix-seconds timestamp when the model finished loading. 0 before load.
    pub fn loaded_model_created(&self) -> i64 {
        self.loaded_model_created
    }

    /// Absolute path of the loaded GGUF. None before load.
    pub fn loaded_model_path(&self) -> Option<&str> {
        self.loaded_model_path.as_deref()
    }

    /// Chat template resolved at load time (GGUF metadata or CLI override).
    /// `None` before load or when no template was configured — the server
    /// request handler passes this straight to `render_messages`, which
    /// falls back to an arch-specific built-in when `None`.
    pub fn loaded_chat_template(&self)
        -> Option<&infernix_model::chat_template::ChatTemplate>
    {
        self.loaded_chat_template.as_ref()
    }

    /// Set the chat template after load (called by the CLI-driver code path
    /// that owns `resolve_chat_template`). Kept as a plain setter — no side
    /// effects, no re-tokenization.
    pub fn set_loaded_chat_template(
        &mut self,
        tmpl: Option<infernix_model::chat_template::ChatTemplate>,
    ) {
        self.loaded_chat_template = tmpl;
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// MTP (NextN) weight loading from GGUF
// ══════════════════════════════════════════════════════════════════════════════

/// Load DeepSeek MTP module weights from a GGUF that carries `blk.{i}.nextn.*`
/// tensors (llama.cpp NEXTN convention). Returns an error naming the first
/// missing tensor so the caller can fall back to no-draft cleanly.
///
/// GGUF stores shapes [columns, rows] (llama.cpp convention) while our dense
/// matvecs take row-major [rows, cols] — every 2D tensor is read transposed.
/// For eh_proj, GGUF shape is [d_model, 2*d_model] = (2*d_model rows x d_model
/// cols) in our row-major convention, loaded as-is.
fn load_mtp_weights(
    gguf: &infernix_model::gguf::GgufReader,
    spec: &infernix_core::types::ModelSpec,
) -> Result<MtpWeights> {
    use infernix_core::InfernixError;

    let arch = gguf.architecture().to_string();
    let d = spec.hidden_size;
    if d == 0 {
        return Err(InfernixError::BackendError("MTP: model hidden_size=0".into()));
    }

    // Find the nextn block index — it sits at blk.{n_layer_trunk} (the first
    // index past the trunk). Scan for any nextn tensor to discover the index.
    let prefix = (0..spec.num_layers + 2)
        .find(|i| gguf.tensor_exists(&format!("blk.{i}.nextn.eh_proj.weight")))
        .ok_or_else(|| InfernixError::BackendError(
            "MTP: no blk.*.nextn.eh_proj.weight in GGUF".to_string(),
        ))?;
    let p = format!("blk.{prefix}.nextn");

    // 2D loader: GGUF shape [a, b] means b rows x a cols row-major GGUF-order,
    // but GGUF writes row-major of shape [b, a] (rows=b, cols=a) reversed:
    // llama.cpp names dimensions ne=[cols, rows]; memory layout is rows-major
    // over ne[1] x ne[0]. Our row-major matvec wants [rows, cols] contiguous —
    // which is exactly the GGUF memory order for shape [cols, rows] interpreted
    // as rows=ne[1], cols=ne[0]. So: read flat, then verify element count.
    let load2d = |name: &str, rows: usize, cols: usize| -> Result<Vec<f32>> {
        let info = gguf.tensors.get(name).ok_or_else(|| {
            InfernixError::BackendError(format!("MTP: missing tensor {name}"))
        })?;
        if info.n_elements != rows * cols {
            return Err(InfernixError::BackendError(format!(
                "MTP: {name} has {} elements, expected {rows}x{cols}={}",
                info.n_elements, rows * cols
            )));
        }
        gguf.load_tensor_f32(name)
    };
    let load1d = |name: &str, n: usize| -> Result<Vec<f32>> {
        let v = gguf.load_tensor_f32(name)?;
        if v.len() != n {
            return Err(InfernixError::BackendError(format!(
                "MTP: {name} has {} elements, expected {n}", v.len()
            )));
        }
        Ok(v)
    };

    // Head count for the MTP block: GGUF blk.{i}.attention.head_count for the
    // nextn block if present, else the model's kv-head count.
    let num_heads = gguf
        .get_usize(&format!("{arch}.attention.head_count_kv"))
        .or_else(|| gguf.get_usize(&format!("{arch}.attention.head_count")))
        .unwrap_or(spec.num_heads)
        .max(1);
    let d_ffn = gguf
        .get_usize(&format!("{arch}.feed_forward_length"))
        .unwrap_or(4 * d);

    let weights = MtpWeights {
        enorm: load1d(&format!("{p}.enorm.weight"), d)?,
        hnorm: load1d(&format!("{p}.hnorm.weight"), d)?,
        // GGUF: [n_embd, 2*n_embd] → 2*d rows, d cols row-major
        eh_proj: load2d(&format!("{p}.eh_proj.weight"), 2 * d, d)?,
        w_q: load2d(&format!("{p}.attn_q.weight"), d, d)?,
        w_k: load2d(&format!("{p}.attn_k.weight"), d, d)?,
        w_v: load2d(&format!("{p}.attn_v.weight"), d, d)?,
        w_o: load2d(&format!("{p}.attn_o.weight"), d, d)?,
        w_gate: load2d(&format!("{p}.ffn_gate.weight"), d_ffn, d)?,
        w_up: load2d(&format!("{p}.ffn_up.weight"), d_ffn, d)?,
        w_down: load2d(&format!("{p}.ffn_down.weight"), d, d_ffn)?,
        input_layernorm: load1d(&format!("{p}.attn_norm.weight"), d)?,
        post_attn_layernorm: load1d(&format!("{p}.ffn_norm.weight"), d)?,
        w_q_gate: load2d(&format!("{p}.attn_q.weight"), 2 * d, d)?,
        q_norm: Vec::new(),
        k_norm: Vec::new(),
        shexp_gate: Vec::new(),
        shared_head_norm: vec![1.0; d],
        head_dim: d / num_heads.max(1),
        rope_dim: d / num_heads.max(1),
        rope_freq_base: 10_000_000.0,
        d_model: d,
        num_heads,
        n_kv_dim: d,
        n_q_dim: d,
        d_ffn,
        routed: None,
    };
    Ok(weights)
}
