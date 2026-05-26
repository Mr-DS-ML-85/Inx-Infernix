# SDK Design — Pure Rust Library
## For Infernix Engine — Zero Overhead, Zero FFI, Maximum Performance

---

## PRINCIPLE: NO PYTHON, NO FFI, NO OVERHEAD

The SDK is a pure Rust library. Users depend on `infernix` as a Cargo crate.
No PyO3, no maturin, no Python bindings, no FFI boundary overhead.
The API server (infernix-api) provides HTTP endpoints for language-agnostic access.

```
┌─────────────────────────────────────────────────────────┐
│                  Rust Applications                       │
│                                                         │
│  use infernix::prelude::*;                              │
│  let engine = Infernix::builder()                       │
│      .model("qwen-3b.gguf")                            │
│      .backend(Backend::Cuda)                            │
│      .build().await?;                                   │
│  let result = engine.chat("Hello").await?;              │
│                                                         │
│  // HTTP API for non-Rust clients:                      │
│  // curl http://localhost:8000/v1/chat/completions      │
└─────────────────────────────────────────────────────────┘
```

---

## 1. CRATE STRUCTURE

```
infernix-rs/
├── crates/
│   ├── infernix-core/          # Types, config, errors (zero deps)
│   ├── infernix-tensor/        # CPU + CUDA tensor ops
│   ├── infernix-model/         # Model loading (GGUF, safetensors)
│   ├── infernix-engine/        # Central orchestrator
│   ├── infernix-distributed/   # RDMA transport, collectives, TP/PP
│   ├── infernix-api/           # HTTP server (OpenAI/Ollama/Anthropic)
│   └── infernix-sdk/           # NEW: Pure Rust SDK crate
├── Cargo.toml                  # Workspace root
```

The SDK crate (`infernix-sdk`) is the public-facing library.
It re-exports the engine with a clean, ergonomic API.

---

## 2. SDK CRATE: infernix-sdk

### 2.1 Cargo.toml

```toml
[package]
name = "infernix-sdk"
version = "0.1.0"
edition = "2021"
description = "Pure Rust SDK for Infernix AI Inference Engine"
license = "MIT"

[features]
default = ["cpu"]
cpu = []
cuda = ["infernix-engine/cuda"]
metal = ["infernix-engine/metal"]
openvino = ["infernix-engine/openvino"]
distributed = ["infernix-distributed"]

[dependencies]
infernix-core = { path = "../infernix-core" }
infernix-engine = { path = "../infernix-engine" }
infernix-model = { path = "../infernix-model" }
infernix-distributed = { path = "../infernix-distributed", optional = true }
tokio = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
```

### 2.2 Builder Pattern API

```rust
// crates/infernix-sdk/src/lib.rs

use infernix_core::{InfernixConfig, RequestContext, ChatMessage, Role};
use infernix_engine::InfernixEngine;
use std::path::Path;

/// Infernix SDK — the public API
pub struct Infernix {
    engine: InfernixEngine,
}

/// Builder for configuring and creating an Infernix instance
pub struct InfernixBuilder {
    model_path: Option<String>,
    backend: Backend,
    gpu_layers: usize,
    context_size: usize,
    kv_quant_bits: u8,
    flash_attention: bool,
    turboquant: bool,
    dflash: bool,
}

#[derive(Debug, Clone)]
pub enum Backend {
    Cpu,
    Cuda,
    Metal,
    OpenVino,
    Auto, // detect at runtime
}

impl Infernix {
    /// Start building an Infernix instance
    pub fn builder() -> InfernixBuilder {
        InfernixBuilder::default()
    }

    /// Quick constructor with defaults
    pub async fn load(model_path: &str) -> Result<Self> {
        Self::builder().model(model_path).build().await
    }

    /// Chat completion (single turn)
    pub async fn chat(&self, message: &str) -> Result<ChatResponse> {
        self.chat_with(vec![ChatMessage::user(message)]).await
    }

    /// Chat completion (multi-turn)
    pub async fn chat_with(&self, messages: Vec<ChatMessage>) -> Result<ChatResponse> {
        let ctx = RequestContext {
            messages,
            ..Default::default()
        };
        let result = self.engine.generate(ctx).await?;
        Ok(ChatResponse {
            content: result.content,
            tokens_generated: result.usage.completion_tokens,
            tokens_per_second: result.tokens_per_second,
            finish_reason: result.finish_reason,
        })
    }

    /// Streaming chat — yields tokens as they're generated
    pub fn chat_stream(&self, message: &str) -> impl Stream<Item = Result<String>> + '_ {
        let ctx = RequestContext {
            messages: vec![ChatMessage::user(message)],
            stream: true,
            ..Default::default()
        };
        async_stream::stream! {
            let mut rx = self.engine.stream_tokens(ctx).await?;
            while let Some(token) = rx.recv().await {
                yield Ok(token);
            }
        }
    }

    /// Generate embeddings
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let embeddings = self.engine.embed(&[text.to_string()]).await?;
        embeddings.into_iter().next()
            .ok_or_else(|| InfernixError::BackendError("No embedding returned".into()))
    }

    /// Generate embeddings for multiple texts (batched)
    pub async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let owned: Vec<String> = texts.iter().map(|s| s.to_string()).collect();
        self.engine.embed(&owned).await
    }

    /// List loaded models
    pub fn models(&self) -> Vec<ModelInfo> {
        self.engine.list_models()
    }

    /// Engine statistics
    pub fn stats(&self) -> EngineStats {
        self.engine.stats()
    }

    /// Unload model and free resources
    pub fn unload(&mut self) -> Result<()> {
        self.engine.unload_model()
    }
}

impl InfernixBuilder {
    pub fn model(mut self, path: &str) -> Self {
        self.model_path = Some(path.to_string());
        self
    }

    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    pub fn gpu_layers(mut self, n: usize) -> Self {
        self.gpu_layers = n;
        self
    }

    pub fn context_size(mut self, n: usize) -> Self {
        self.context_size = n;
        self
    }

    pub fn kv_quant_bits(mut self, bits: u8) -> Self {
        self.kv_quant_bits = bits;
        self
    }

    pub fn flash_attention(mut self, enabled: bool) -> Self {
        self.flash_attention = enabled;
        self
    }

    pub fn turboquant(mut self, enabled: bool) -> Self {
        self.turboquant = enabled;
        self
    }

    pub fn dflash(mut self, enabled: bool) -> Self {
        self.dflash = enabled;
        self
    }

    /// Build and load the model
    pub async fn build(self) -> Result<Infernix> {
        let model_path = self.model_path.ok_or_else(|| {
            InfernixError::ConfigError("model path required".into())
        })?;

        let config = InfernixConfig {
            gpu_layers: self.gpu_layers,
            context_size: self.context_size,
            kv_quant_bits: self.kv_quant_bits,
            flash_attention: self.flash_attention,
            turboquant: self.turboquant,
            dflash: self.dflash,
            backend: match self.backend {
                Backend::Cpu => "cpu".into(),
                Backend::Cuda => "cuda".into(),
                Backend::Metal => "metal".into(),
                Backend::OpenVino => "openvino".into(),
                Backend::Auto => "auto".into(),
            },
            ..Default::default()
        };

        let mut engine = InfernixEngine::new(config)?;
        engine.load_model(&model_path)?;

        Ok(Infernix { engine })
    }
}
```

### 2.3 Response Types

```rust
/// Chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    pub tokens_generated: usize,
    pub tokens_per_second: f64,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Error,
}

/// Model information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub path: String,
    pub format: String,       // "Q4_K_M", "FP16", etc.
    pub size_bytes: u64,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
}

/// Engine statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStats {
    pub tokens_per_second: f64,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub ram_used_mb: u64,
    pub kv_cache_blocks: usize,
    pub kv_cache_used: usize,
    pub total_tokens_generated: u64,
    pub uptime_secs: f64,
}
```

### 2.4 Convenience Macros

```rust
/// Create a system message
pub fn system(content: &str) -> ChatMessage {
    ChatMessage::new(Role::System, content)
}

/// Create a user message
pub fn user(content: &str) -> ChatMessage {
    ChatMessage::new(Role::User, content)
}

/// Create an assistant message
pub fn assistant(content: &str) -> ChatMessage {
    ChatMessage::new(Role::Assistant, content)
}

/// Chat macro for quick one-liners
/// infernix_chat!("model.gguf", "Hello!")
#[macro_export]
macro_rules! infernix_chat {
    ($model:expr, $msg:expr) => {{
        let engine = $crate::Infernix::load($model).await?;
        engine.chat($msg).await
    }};
}
```

---

## 3. HTTP API (for non-Rust clients)

For your friend's MacBook M3 or father's Intel i5 — they don't write Rust.
They use the HTTP API server (`infernix-api`):

```bash
# Start Infernix server
infernix serve --model qwen-3b.gguf --backend auto

# Then from ANY language:
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-3b","messages":[{"role":"user","content":"Hello"}]}'

# Or from Python (just use requests/httpx — no special SDK needed):
import httpx
r = httpx.post("http://gpu-server:8000/v1/chat/completions", json={
    "model": "qwen-3b",
    "messages": [{"role": "user", "content": "Hello"}]
})
print(r.json()["choices"][0]["message"]["content"])
```

OpenAI-compatible endpoints mean ANY OpenAI client library works automatically.

---

## 4. USAGE EXAMPLES

### 4.1 Simple Chat
```rust
use infernix_sdk::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::load("qwen-3b.gguf").await?;
    let response = engine.chat("What is Rust?").await?;
    println!("{} ({} tok/s)", response.content, response.tokens_per_second);
    Ok(())
}
```

### 4.2 Streaming
```rust
use infernix_sdk::prelude::*;
use futures::StreamExt;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::load("qwen-3b.gguf").await?;
    let mut stream = engine.chat_stream("Tell me a story");

    while let Some(token) = stream.next().await {
        print!("{}", token?);
    }
    println!();
    Ok(())
}
```

### 4.3 Multi-Turn Conversation
```rust
use infernix_sdk::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::builder()
        .model("qwen-3b.gguf")
        .backend(Backend::Cuda)
        .context_size(4096)
        .turboquant(true)
        .build().await?;

    let messages = vec![
        system("You are a helpful coding assistant."),
        user("Write a Rust function to reverse a string."),
    ];

    let response = engine.chat_with(messages).await?;
    println!("{}", response.content);
    println!("Speed: {:.1} tok/s", response.tokens_per_second);
    Ok(())
}
```

### 4.4 Embeddings
```rust
use infernix_sdk::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::load("all-minilm-l6-v2.gguf").await?;

    let embedding = engine.embed("Hello world").await?;
    println!("Dimensions: {}", embedding.len());
    println!("First 5: {:?}", &embedding[..5]);

    // Batch embeddings
    let texts = ["Hello", "World", "Rust"];
    let embeddings = engine.embed_batch(&texts).await?;

    // Cosine similarity
    let sim = cosine_similarity(&embeddings[0], &embeddings[1]);
    println!("Similarity: {:.4}", sim);

    Ok(())
}
```

### 4.5 Multi-GPU (Distributed)
```rust
use infernix_sdk::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::builder()
        .model("deepseek-v3.gguf")
        .backend(Backend::Cuda)
        .tensor_parallel(2)      // Split across 2 GPUs
        .pipeline_parallel(2)    // 2 pipeline stages
        .rdma(true)              // Use RDMA for inter-node
        .build().await?;

    let response = engine.chat("Hello from distributed Infernix!").await?;
    println!("{} ({:.1} tok/s)", response.content, response.tokens_per_second);
    Ok(())
}
```

### 4.6 DFlash Speculative Decoding (Unstable)
```rust
use infernix_sdk::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let engine = Infernix::builder()
        .model("qwen-3b.gguf")
        .backend(Backend::Cuda)
        .dflash(true)  // Enable DFlash (unstable)
        .build().await?;

    let stats = engine.stats();
    println!("DFlash acceptance rate: {:.1}%", stats.dflash_acceptance_rate * 100.0);
    println!("DFlash speedup: {:.2}x", stats.dflash_speedup);

    let response = engine.chat("Explain quantum computing").await?;
    println!("{} ({:.1} tok/s)", response.content, response.tokens_per_second);
    Ok(())
}
```

---

## 5. ERROR HANDLING

```rust
use infernix_sdk::prelude::*;

match Infernix::load("model.gguf").await {
    Ok(engine) => { /* ... */ }
    Err(InfernixError::ModelNotFound(path)) => {
        eprintln!("Model not found: {}", path);
        eprintln!("Run: infernix pull <model-id>");
    }
    Err(InfernixError::OutOfMemory { needed_mb, available_mb }) => {
        eprintln!("OOM: need {}MB, have {}MB", needed_mb, available_mb);
        eprintln!("Try: --gpu-layers 0 (CPU only) or smaller quantization");
    }
    Err(InfernixError::BackendError(msg)) => {
        eprintln!("Backend error: {}", msg);
    }
    Err(e) => {
        eprintln!("Error: {}", e);
    }
}
```

---

## 6. PUBLIC API SURFACE

The SDK exposes exactly these types and functions:

```rust
// Top-level
pub struct Infernix;
pub struct InfernixBuilder;
pub enum Backend { Cpu, Cuda, Metal, OpenVino, Auto }

// Responses
pub struct ChatResponse;
pub struct ModelInfo;
pub struct EngineStats;
pub enum FinishReason { Stop, Length, ToolCalls, Error }

// Messages
pub struct ChatMessage;
pub enum Role { System, User, Assistant, Tool }

// Convenience functions
pub fn system(content: &str) -> ChatMessage;
pub fn user(content: &str) -> ChatMessage;
pub fn assistant(content: &str) -> ChatMessage;

// Errors
pub enum InfernixError { ... }

// Prelude
pub mod prelude {
    pub use crate::{Infernix, InfernixBuilder, Backend, ChatMessage, Role,
                    ChatResponse, ModelInfo, EngineStats, InfernixError,
                    system, user, assistant};
}
```

---

## 7. REMOVED: All Python/PyO3 References

Per user requirement: NO Python, NO PyO3, NO FFI.
- Remove crates/infernix-py/ directory
- Remove PyO3 from all Cargo.toml files
- Remove maturin references
- The HTTP API server (infernix-api) serves non-Rust clients
- Rust clients use infernix-sdk directly
