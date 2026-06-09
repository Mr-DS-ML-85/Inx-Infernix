//! PyO3 bindings — exposes Rust core as `infernix._rs` Python extension.
//!
//! Gated behind the `python` feature. Without it the crate compiles to an empty
//! cdylib, so the workspace builds with no Python toolchain present.
#![cfg(feature = "python")]

use pyo3::prelude::*;

use infernix_core::{InfernixConfig, RequestContext};
use infernix_engine::InfernixEngine;

/// Python wrapper for the Rust inference engine.
#[pyclass]
struct PyEngine {
    engine: Option<InfernixEngine>,
    loaded: bool,
}

#[pymethods]
impl PyEngine {
    #[new]
    fn new(config_json: Option<&str>) -> PyResult<Self> {
        let config = if let Some(json) = config_json {
            serde_json::from_str::<InfernixConfig>(json)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        } else {
            InfernixConfig::default()
        };

        Ok(Self {
            engine: Some(InfernixEngine::new(config)),
            loaded: false,
        })
    }

    /// Load a GGUF model.
    fn load_model(&mut self, model_path: &str, tokenizer_path: &str) -> PyResult<()> {
        let engine = self.engine.as_mut()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Engine not initialized"))?;
        tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
            .block_on(engine.load_model(model_path, tokenizer_path))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        self.loaded = true;
        Ok(())
    }

    /// Generate text (non-streaming). Returns JSON string.
    fn generate(&self, prompt: &str, max_tokens: usize, temperature: f32, top_p: f32) -> PyResult<String> {
        let engine = self.engine.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Engine not initialized"))?;

        if !self.loaded {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("No model loaded"));
        }

        let request = RequestContext {
            prompt: prompt.to_string(),
            max_tokens,
            temperature,
            top_p,
            ..Default::default()
        };

        let result = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
            .block_on(engine.generate(&request))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

        serde_json::to_string(&result)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Tokenize text. Returns list of token IDs.
    fn tokenize(&self, _text: &str) -> PyResult<Vec<u32>> {
        // Use the model's tokenizer if loaded
        Err(pyo3::exceptions::PyNotImplementedError::new_err("Use HF tokenizers in Python"))
    }

    /// Check if model is loaded.
    fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Get engine uptime in seconds.
    fn uptime(&self) -> f64 {
        self.engine.as_ref().map_or(0.0, |e| e.uptime().as_secs_f64())
    }
}

/// TurboQuant compressor — exposed to Python.
#[pyclass]
struct PyTurboQuant {
    compressor: infernix_engine::turboquant::TurboQuantCompressor,
}

#[pymethods]
impl PyTurboQuant {
    #[new]
    fn new(bits: usize) -> Self {
        Self {
            compressor: infernix_engine::turboquant::TurboQuantCompressor::new(bits),
        }
    }

    /// Compress f32 vector to packed bytes.
    fn compress(&self, data: Vec<f32>) -> Vec<u8> {
        self.compressor.compress(&data)
    }

    /// Decompress packed bytes to f32 vector.
    fn decompress(&self, packed: Vec<u8>, n: usize) -> Vec<f32> {
        self.compressor.decompress(&packed, n)
    }

    /// Get number of quantization levels.
    fn n_levels(&self) -> usize {
        self.compressor.n_levels
    }
}

/// Block allocator — exposed to Python for advanced usage.
#[pyclass]
struct PyBlockAllocator {
    allocator: infernix_engine::block_allocator::BlockAllocator,
}

#[pymethods]
impl PyBlockAllocator {
    #[new]
    fn new(num_blocks: usize, block_size: usize, num_layers: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            allocator: infernix_engine::block_allocator::BlockAllocator::new(
                num_blocks, block_size, num_layers, num_kv_heads, head_dim,
            ),
        }
    }

    fn allocate(&mut self, n: usize, now: f64) -> PyResult<Vec<usize>> {
        self.allocator.allocate(n, now)
            .map_err(|e| pyo3::exceptions::PyMemoryError::new_err(e))
    }

    fn free(&mut self, block_ids: Vec<usize>) {
        self.allocator.free(&block_ids);
    }

    fn free_blocks(&self) -> usize {
        self.allocator.free_blocks()
    }

    fn used_blocks(&self) -> usize {
        self.allocator.used_blocks()
    }
}

/// Module definition.
#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyTurboQuant>()?;
    m.add_class::<PyBlockAllocator>()?;
    Ok(())
}
