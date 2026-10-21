//! Infernix Engine — central orchestrator.
//!
//! Wires together the backend (for CUDA: `TurboBackend` over the same
//! `LlamaGpuModel` that `inx run`/`inx bench` drive), the tokenizer and the
//! engine flags.


use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::TokenizerWrapper;

use crate::backend::{Backend, TokenStream};
use crate::backends::CpuBackend;
#[cfg(feature = "cuda")]
use crate::backends::TurboBackend;
use crate::flags::{EngineFlags, FlagOverrides};

pub struct InfernixEngine {
    pub config: InfernixConfig,
    pub flags: EngineFlags,
    backend: Box<dyn Backend>,
    tokenizer: Option<TokenizerWrapper>,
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

        Self {
            config,
            flags: EngineFlags::default(),
            backend,
            tokenizer: None,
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
    /// Loads the tokenizer and hands the model to the backend — for CUDA the
    /// same `LlamaGpuModel` that `inx run` and `inx bench` drive, so serve
    /// decodes on the identical path. Engine flags are auto-detected for
    /// reporting.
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

    /// Aggregated speculative-decode counters (accepted, drafted, steps)
    /// from the active backend — surfaced in /health.
    pub fn spec_decode_stats(&self) -> Option<(u64, u64, u64)> {
        self.backend.spec_decode_stats()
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

