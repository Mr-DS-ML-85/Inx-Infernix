// Unified Inference Engine Architecture (UIEA)
// Combines best innovations from llama.cpp, vLLM, and SGLang
//
// Design principles:
// - From llama.cpp: 18 backends, 42 quant types, graph execution, GGUF format
// - From vLLM: PagedAttention, V1 async, modular MoE, continuous batching
// - From SGLang: RadixAttention, DP Attention, grammar-guided generation

pub mod cache;
pub mod scheduler;
pub mod model;
pub mod attention;
pub mod moe;
pub mod backend;
pub mod memory;
pub mod sampling;
pub mod graph;

pub use cache::*;
pub use scheduler::*;
pub use model::*;
pub use attention::*;
pub use moe::*;
pub use backend::*;
pub use memory::*;
pub use sampling::*;
pub use graph::*;
