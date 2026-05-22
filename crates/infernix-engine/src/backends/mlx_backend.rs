//! MLX Backend — Apple Silicon Unified Memory Native.
//!
//! Uses Apple's MLX framework for zero-copy inference on Apple Silicon.
//! UMA (Unified Memory Architecture) eliminates CPU↔GPU copies.
//!
//! Integration: github.com/MisterEkole/mlx-rs

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;

use crate::backend::{Backend, TokenStream};

/// MLX backend for Apple Silicon.
pub struct MlxBackend {
    _config: InfernixConfig,
    loaded: bool,
}

impl MlxBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self {
            _config: config,
            loaded: false,
        }
    }
}

#[async_trait]
impl Backend for MlxBackend {
    fn name(&self) -> &str {
        "mlx"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        // TODO: Initialize MLX runtime
        // Requires mlx-rs crate and MLX C++ API
        Ok(())
    }

    async fn load_model(&mut self, _spec: &ModelSpec) -> Result<()> {
        // TODO: Load model into MLX arrays
        tracing::info!("MLX backend: model loading not yet implemented");
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        self.loaded = false;
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn generate(&self, _request: &RequestContext) -> Result<GenerationResult> {
        Err(InfernixError::BackendError("MLX backend not yet implemented".into()))
    }

    async fn stream_tokens(&self, _request: &RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let _ = tx.send(Err(InfernixError::BackendError("MLX not implemented".into()))).await;
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        (0, 0)
    }
}
