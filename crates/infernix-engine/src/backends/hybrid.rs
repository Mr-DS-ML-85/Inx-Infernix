//! Hybrid Backend — Horizontal Layer Offloading (llama.cpp paradigm).
//!
//! **CRITICAL**: This is NOT operation-level splitting (GEMM on GPU, RoPE on CPU).
//! That creates crippling PCIe bottlenecks.
//!
//! Instead: N layers run 100% on GPU, M layers run 100% on CPU.
//! Hidden state is copied ONCE at the layer boundary.
//!
//! This is how llama.cpp's `--n-gpu-layers` works.

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;
use infernix_model::GgufReader;

use crate::backend::{Backend, TokenStream};
use crate::llama::LlamaModel;

/// Hybrid CPU+GPU backend with horizontal layer offloading.
#[allow(dead_code)]
pub struct HybridBackend {
    model: Option<LlamaModel>,
    config: InfernixConfig,
    loaded: bool,
    /// Number of layers on GPU (rest on CPU)
    gpu_layers: usize,
}

impl HybridBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self {
            model: None,
            config,
            loaded: false,
            gpu_layers: 0,
        }
    }

    /// Set number of layers to offload to GPU.
    pub fn set_gpu_layers(&mut self, n: usize) {
        self.gpu_layers = n;
    }
}

#[async_trait]
impl Backend for HybridBackend {
    fn name(&self) -> &str {
        "hybrid"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        Ok(())
    }

    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()> {
        let gguf = GgufReader::open(&spec.path)?;
        let model = LlamaModel::from_gguf(&gguf)?;
        self.model = Some(model);
        self.loaded = true;
        tracing::info!("Hybrid backend: {} layers total, {} on GPU, {} on CPU",
            spec.num_layers, self.gpu_layers, spec.num_layers - self.gpu_layers);
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        self.model = None;
        self.loaded = false;
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn generate(&self, _request: &RequestContext) -> Result<GenerationResult> {
        // For now, use CPU backend (GPU layer offloading requires CUDA kernel integration)
        let _model = self.model.as_ref()
            .ok_or_else(|| InfernixError::BackendError("No model loaded".into()))?;
        Err(InfernixError::BackendError("Hybrid generate not yet implemented".into()))
    }

    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        let result = self.generate(request).await?;
        tokio::spawn(async move {
            for tok in result.tokens {
                if tx.send(Ok(tok)).await.is_err() { break; }
            }
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        (0, 0)
    }
}
