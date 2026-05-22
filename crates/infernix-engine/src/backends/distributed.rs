//! Distributed Backend — Multi-node RPC Cluster.
//!
//! Uses tokio for async networking.
//! Supports Tensor Parallelism (TP) across network nodes.
//! Integrates DeltaKV cache compression for RPC payloads.

use async_trait::async_trait;
use infernix_core::*;
use infernix_core::error::Result;

use crate::backend::{Backend, TokenStream};

/// Distributed backend for multi-node inference.
pub struct DistributedBackend {
    _config: InfernixConfig,
    loaded: bool,
}

impl DistributedBackend {
    pub fn new(config: InfernixConfig) -> Self {
        Self {
            _config: config,
            loaded: false,
        }
    }
}

#[async_trait]
impl Backend for DistributedBackend {
    fn name(&self) -> &str {
        "distributed"
    }

    async fn initialize(&mut self, _plan: &ExecutionPlan) -> Result<()> {
        // TODO: Initialize RPC connections to peer nodes
        Ok(())
    }

    async fn load_model(&mut self, _spec: &ModelSpec) -> Result<()> {
        // TODO: Distribute model layers across nodes
        tracing::info!("Distributed backend: model loading not yet implemented");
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
        Err(InfernixError::BackendError("Distributed backend not yet implemented".into()))
    }

    async fn stream_tokens(&self, _request: &RequestContext) -> Result<TokenStream> {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let _ = tx.send(Err(InfernixError::BackendError("Distributed not implemented".into()))).await;
        });
        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }

    fn memory_usage_mb(&self) -> (usize, usize) {
        (0, 0)
    }
}
