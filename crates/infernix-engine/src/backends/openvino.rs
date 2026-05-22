//! OpenVINO Backend — Intel CPU/GPU/NPU inference.
//!
//! Uses Intel's oneDNN and TBB for optimized inference on Intel hardware.
//! Supports Intel Core (P+E cores) and Intel Arc GPUs.
//!
//! Integration: github.com/intel/openvino-rs

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;

use crate::backend::{Backend, TokenStream};

/// OpenVINO backend for Intel hardware.
pub struct OpenVinoBackend {
    _config: InfernixConfig,
    loaded: bool,
}

impl OpenVinoBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self {
            _config: config,
            loaded: false,
        }
    }
}

#[async_trait]
impl Backend for OpenVinoBackend {
    fn name(&self) -> &str {
        "openvino"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        // TODO: Initialize OpenVINO runtime
        // Requires openvino-rs crate and OpenVINO SDK
        Ok(())
    }

    async fn load_model(&mut self, _spec: &ModelSpec) -> Result<()> {
        // TODO: Convert model to OpenVINO IR format and load
        tracing::info!("OpenVINO backend: model loading not yet implemented");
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
        Err(InfernixError::BackendError("OpenVINO backend not yet implemented".into()))
    }

    async fn stream_tokens(&self, _request: &RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let _ = tx.send(Err(InfernixError::BackendError("OpenVINO not implemented".into()))).await;
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        (0, 0)
    }
}
