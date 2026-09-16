//! Backend trait — all backends (CPU, NVIDIA, OpenVINO, Distributed) implement this.

use async_trait::async_trait;

use infernix_core::{ExecutionPlan, GenerationResult, ModelSpec, RequestContext, TokenOutput};
use infernix_core::error::Result;

/// Token stream item: either a token or an error.
pub type TokenStream = std::pin::Pin<Box<dyn futures::Stream<Item = Result<TokenOutput>> + Send>>;

#[async_trait]
pub trait Backend: Send + Sync {
    /// Backend name.
    fn name(&self) -> &str;

    /// Initialize with execution plan.
    async fn initialize(&mut self, plan: &ExecutionPlan) -> Result<()>;

    /// Load a model.
    async fn load_model(&mut self, spec: &ModelSpec) -> Result<()>;

    /// Unload the current model.
    async fn unload_model(&mut self) -> Result<()>;

    /// Is a model loaded?
    fn is_loaded(&self) -> bool;

    /// Generate tokens (non-streaming).
    async fn generate(&self, request: &RequestContext) -> Result<GenerationResult>;

    /// Stream tokens.
    async fn stream_tokens(&self, request: &RequestContext) -> Result<TokenStream>;

    /// Get memory usage in MB.
    fn memory_usage_mb(&self) -> (usize, usize) {
        (0, 0) // (gpu_mb, ram_mb)
    }

    /// Speculative-decode diagnostics: (accepted, drafted, steps) counters.
    /// None when the loaded model has no spec-decode drafter.
    fn spec_decode_stats(&self) -> Option<(u64, u64, u64)> {
        None
    }
}
