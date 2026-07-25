//! Error types for Infernix.

use thiserror::Error;

#[derive(Error, Debug)]
pub enum InfernixError {
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Model loading failed: {0}")]
    ModelLoadError(String),

    #[error("GGUF parse error: {0}")]
    GgufParseError(String),

    #[error("Tensor error: {0}")]
    TensorError(String),

    #[error("Quantization error: {0}")]
    QuantError(String),

    #[error("KV cache error: {0}")]
    KvCacheError(String),

    #[error("Scheduler error: {0}")]
    SchedulerError(String),

    #[error("Backend error: {0}")]
    BackendError(String),

    #[error("CUDA error: {0}")]
    CudaError(String),

    #[error("OpenVINO error: {0}")]
    OpenVinoError(String),

    #[error("Tokenizer error: {0}")]
    TokenizerError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Config error: {0}")]
    ConfigError(String),

    #[error("OOM: need {needed_mb} MB, only {available_mb} MB available")]
    OutOfMemory {
        needed_mb: usize,
        available_mb: usize,
    },

    #[error("Invalid quantization stack: weight={weight}, kv={kv}")]
    InvalidQuantStack { weight: String, kv: String },

    #[error("Request timeout after {0}ms")]
    Timeout(u64),

    /// The caller asked for something the server understands but cannot do.
    /// Distinct from the internal-fault variants above so the HTTP layer can
    /// answer 400 rather than 500.
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, InfernixError>;
