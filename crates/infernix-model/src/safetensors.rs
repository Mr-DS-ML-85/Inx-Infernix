//! SafeTensors format loader — the most common HuggingFace model format.
//!
//! Format specification:
//! - First 8 bytes: little-endian u64 = header size (N bytes)
//! - Next N bytes: JSON header describing tensors
//! - Remaining bytes: raw tensor data (tightly packed)
//!
//! JSON header format:
//! ```json
//! {
//!   "tensor_name": {
//!     "dtype": "F32" | "F16" | "BF16" | "I64" | "I32" | "I16" | "I8" | "U8",
//!     "shape": [dim1, dim2, ...],
//!     "data_offsets": [start, end]
//!   },
//!   "__metadata__": { "key": "value" }
//! }
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use infernix_core::error::{InfernixError, Result};

/// SafeTensors data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SafeDType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl SafeDType {
    /// Size in bytes per element.
    pub fn size_bytes(&self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E5M2 => 1,
        }
    }
}

/// Metadata for a single tensor in the SafeTensors file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],  // [start, end] relative to data start
}

impl TensorInfo {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size in bytes.
    pub fn size_bytes(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }
}

/// A loaded SafeTensors file with memory-mapped data.
pub struct SafeTensorsFile {
    /// Tensor name -> info
    tensors: HashMap<String, TensorInfo>,
    /// Model metadata (from __metadata__ key)
    metadata: HashMap<String, String>,
    /// Memory-mapped file data (header_size bytes skipped)
    mmap: Mmap,
    /// Offset where tensor data begins (8 + header_size)
    data_offset: usize,
    /// File path
    path: String,
}

impl SafeTensorsFile {
    /// Open and parse a SafeTensors file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| InfernixError::IoError(e))?;

        // Read header size (first 8 bytes, little-endian u64)
        let mut header_size_buf = [0u8; 8];
        let mut reader = &file;
        reader.read_exact(&mut header_size_buf)
            .map_err(|e| InfernixError::IoError(e))?;
        // NEW-058 fix: header_size is untrusted input. Cap it (512 MB is far
        // beyond any real header — largest legit ones are a few MB) so a
        // crafted 8-byte prefix cannot demand a multi-GB allocation.
        const MAX_HEADER_SIZE: usize = 512 * 1024 * 1024;
        let header_size = u64::from_le_bytes(header_size_buf) as usize;
        if header_size > MAX_HEADER_SIZE {
            return Err(InfernixError::ConfigError(format!(
                "SafeTensors header size {} exceeds sanity cap {} (corrupt or hostile file)",
                header_size, MAX_HEADER_SIZE
            )));
        }

        // Read JSON header
        let mut header_json = vec![0u8; header_size];
        reader.read_exact(&mut header_json)
            .map_err(|e| InfernixError::IoError(e))?;

        let header_str = std::str::from_utf8(&header_json)
            .map_err(|_| InfernixError::ConfigError("Invalid UTF-8 in SafeTensors header".into()))?;

        // Parse JSON header
        let raw: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| InfernixError::ConfigError(format!("Invalid SafeTensors JSON: {}", e)))?;

        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();

        for (key, value) in &raw {
            if key == "__metadata__" {
                // Parse metadata
                if let Some(meta_obj) = value.as_object() {
                    for (k, v) in meta_obj {
                        if let Some(s) = v.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
            } else {
                // Parse tensor info
                let info: TensorInfo = serde_json::from_value(value.clone())
                    .map_err(|e| InfernixError::ConfigError(
                        format!("Invalid tensor info for '{}': {}", key, e)
                    ))?;
                tensors.insert(key.clone(), info);
            }
        }

        // Memory-map the file
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| InfernixError::IoError(e))?;

        let data_offset = 8 + header_size;

        Ok(Self {
            tensors,
            metadata,
            mmap,
            data_offset,
            path: path.display().to_string(),
        })
    }

    /// Get a tensor's raw bytes by name.
    pub fn get_tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::ModelNotFound(
                format!("Tensor '{}' not found in {}", name, self.path)
            ))?;

        let start = self.data_offset + info.data_offsets[0];
        let end = self.data_offset + info.data_offsets[1];

        // NEW-059 fix: validate BOTH ends. The old code checked only `end`;
        // a crafted `start > end` or a `start` past EOF still sliced
        // `mmap[start..end]` — OOB panic. Also guard `data_offsets[0] <=
        // data_offsets[1]` before the additions can wrap.
        let (t0, t1) = (info.data_offsets[0], info.data_offsets[1]);
        if t0 > t1 || self.data_offset.checked_add(t1).map(|e| e > self.mmap.len()).unwrap_or(true) {
            return Err(InfernixError::ConfigError(
                format!("Tensor '{}' has invalid data offsets (corrupt file)", name)
            ));
        }
        if end > self.mmap.len() {
            return Err(InfernixError::ConfigError(
                format!("Tensor '{}' data extends beyond file end", name)
            ));
        }

        Ok(&self.mmap[start..end])
    }

    /// Get tensor info by name.
    pub fn get_tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// List all tensor names.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|s| s.as_str()).collect()
    }

    /// Get model metadata.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Get a specific metadata value.
    pub fn get_metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(|s| s.as_str())
    }

    /// Number of tensors.
    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// Total size of all tensor data in bytes.
    pub fn total_size_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.size_bytes()).sum()
    }

    /// Convert tensor bytes to f32 vector.
    pub fn get_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensors.get(name)
            .ok_or_else(|| InfernixError::ModelNotFound(
                format!("Tensor '{}' not found", name)
            ))?
            .clone();

        let bytes = self.get_tensor_bytes(name)?;
        let numel = info.numel();

        // NEW-060 fix: every reinterpret below used to assume the byte span
        // holds `numel` elements of the dtype. A shape/byte-span mismatch made
        // `from_raw_parts` read past the mmap slice (UB). Verify first.
        let need = numel.checked_mul(info.dtype.size_bytes())
            .ok_or_else(|| InfernixError::ConfigError("Tensor size overflow".into()))?;
        if bytes.len() < need {
            return Err(InfernixError::ConfigError(format!(
                "Tensor byte span {} < {} elements * {} B (corrupt header)",
                bytes.len(), numel, info.dtype.size_bytes()
            )));
        }
        // Alignment: transmuting a &[u8] that is not aligned to T is UB.
        if bytes.as_ptr().align_offset(std::mem::align_of::<f32>()) != 0
            && matches!(info.dtype, SafeDType::F32 | SafeDType::F64 | SafeDType::I32 | SafeDType::I16 | SafeDType::F16 | SafeDType::BF16) {
            return Err(InfernixError::ConfigError(
                "Tensor data is misaligned (corrupt file)".into()
            ));
        }

        match info.dtype {
            SafeDType::F32 => {
                let f32_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, numel)
                };
                Ok(f32_bytes.to_vec())
            }
            SafeDType::F16 => {
                let f16_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const half::f16, numel)
                };
                Ok(f16_bytes.iter().map(|h| h.to_f32()).collect())
            }
            SafeDType::BF16 => {
                let bf16_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const half::bf16, numel)
                };
                Ok(bf16_bytes.iter().map(|b| b.to_f32()).collect())
            }
            SafeDType::F64 => {
                let f64_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f64, numel)
                };
                Ok(f64_bytes.iter().map(|&d| d as f32).collect())
            }
            SafeDType::I32 => {
                let i32_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i32, numel)
                };
                Ok(i32_bytes.iter().map(|&i| i as f32).collect())
            }
            SafeDType::I16 => {
                let i16_bytes = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i16, numel)
                };
                Ok(i16_bytes.iter().map(|&i| i as f32).collect())
            }
            SafeDType::I8 => {
                Ok(bytes.iter().map(|&b| b as i8 as f32).collect())
            }
            SafeDType::U8 => {
                Ok(bytes.iter().map(|&b| b as f32).collect())
            }
            _ => Err(InfernixError::ConfigError(
                format!("Unsupported dtype {:?} for f32 conversion", info.dtype)
            )),
        }
    }

    /// Get tensor as raw u8 bytes (for passing to GPU).
    pub fn get_tensor_raw(&self, name: &str) -> Result<&[u8]> {
        self.get_tensor_bytes(name)
    }

    /// Get shape of a tensor.
    pub fn get_tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(|t| t.shape.clone())
    }

    /// Find tensors matching a prefix (e.g., "model.layers.0.").
    pub fn find_tensors(&self, prefix: &str) -> Vec<(&str, &TensorInfo)> {
        self.tensors.iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(name, info)| (name.as_str(), info))
            .collect()
    }

    /// Find tensors matching a pattern with wildcard (e.g., "model.layers.*.self_attn.q_proj.weight").
    pub fn find_tensors_pattern(&self, pattern: &str) -> Vec<(&str, &TensorInfo)> {
        let parts: Vec<&str> = pattern.split('*').collect();
        if parts.len() == 1 {
            // No wildcard, exact match
            return self.tensors.iter()
                .filter(|(name, _)| name.as_str() == pattern)
                .map(|(name, info)| (name.as_str(), info))
                .collect();
        }

        self.tensors.iter()
            .filter(|(name, _)| {
                let mut pos = 0;
                for (i, part) in parts.iter().enumerate() {
                    if i == 0 {
                        if !name.starts_with(part) { return false; }
                        pos = part.len();
                    } else if i == parts.len() - 1 {
                        if !name.ends_with(part) { return false; }
                    } else {
                        if let Some(idx) = name[pos..].find(part) {
                            pos += idx + part.len();
                        } else {
                            return false;
                        }
                    }
                }
                true
            })
            .map(|(name, info)| (name.as_str(), info))
            .collect()
    }

    /// Group tensors by layer (e.g., "model.layers.0", "model.layers.1", ...).
    pub fn group_by_layer(&self) -> HashMap<String, Vec<(&str, &TensorInfo)>> {
        let mut groups: HashMap<String, Vec<(&str, &TensorInfo)>> = HashMap::new();

        for (name, info) in &self.tensors {
            // Find "layers.N" pattern
            if let Some(layers_pos) = name.find("layers.") {
                let after_layers = &name[layers_pos + 7..];
                if let Some(dot_pos) = after_layers.find('.') {
                    let layer_id = &after_layers[..dot_pos];
                    let layer_key = format!("layers.{}", layer_id);
                    groups.entry(layer_key)
                        .or_default()
                        .push((name.as_str(), info));
                }
            }
        }

        groups
    }
}

/// Multi-file SafeTensors index (for models split across multiple files).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafeTensorsIndex {
    /// Tensor name -> file path
    pub weight_map: HashMap<String, String>,
    /// Metadata
    pub metadata: Option<HashMap<String, String>>,
}

/// Multi-file SafeTensors loader.
pub struct SafeTensorsLoader {
    /// Base directory
    base_dir: String,
    /// Weight map: tensor name -> file path
    weight_map: HashMap<String, String>,
    /// Opened files cache
    files: HashMap<String, SafeTensorsFile>,
    /// Metadata
    metadata: HashMap<String, String>,
}

impl SafeTensorsLoader {
    /// Open a model directory with SafeTensors files.
    /// Supports both single-file and multi-file (index.json) formats.
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let single_path = dir.join("model.safetensors");

        if index_path.exists() {
            // Multi-file format
            let index_data = std::fs::read_to_string(&index_path)
                .map_err(|e| InfernixError::IoError(e))?;
            let index: SafeTensorsIndex = serde_json::from_str(&index_data)
                .map_err(|e| InfernixError::ConfigError(format!("Invalid index.json: {}", e)))?;

            let metadata = index.metadata.unwrap_or_default();

            Ok(Self {
                base_dir: dir.display().to_string(),
                weight_map: index.weight_map,
                files: HashMap::new(),
                metadata,
            })
        } else if single_path.exists() {
            // Single-file format
            let st = SafeTensorsFile::open(&single_path)?;
            let metadata = st.metadata().clone();
            let tensor_names: Vec<String> = st.tensor_names().iter().map(|s| s.to_string()).collect();

            let mut weight_map = HashMap::new();
            for name in &tensor_names {
                weight_map.insert(name.clone(), "model.safetensors".to_string());
            }

            let mut files = HashMap::new();
            files.insert("model.safetensors".to_string(), st);

            Ok(Self {
                base_dir: dir.display().to_string(),
                weight_map,
                files,
                metadata,
            })
        } else {
            // Try to find any .safetensors files
            let entries: Vec<_> = std::fs::read_dir(dir)
                .map_err(|e| InfernixError::IoError(e))?
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().map_or(false, |ext| ext == "safetensors"))
                .collect();

            if entries.is_empty() {
                return Err(InfernixError::ModelNotFound(
                    format!("No SafeTensors files found in {}", dir.display())
                ));
            }

            // Open all files and build weight map
            let mut files = HashMap::new();
            let mut weight_map = HashMap::new();
            let mut metadata = HashMap::new();

            for entry in &entries {
                let file_name = entry.file_name().to_string_lossy().to_string();
                let st = SafeTensorsFile::open(&entry.path())?;

                for name in st.tensor_names() {
                    weight_map.insert(name.to_string(), file_name.clone());
                }

                for (k, v) in st.metadata() {
                    metadata.insert(k.clone(), v.clone());
                }

                files.insert(file_name, st);
            }

            Ok(Self {
                base_dir: dir.display().to_string(),
                weight_map,
                files,
                metadata,
            })
        }
    }

    /// Load a tensor as f32 vector.
    pub fn get_tensor_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let file_name = self.weight_map.get(name)
            .ok_or_else(|| InfernixError::ModelNotFound(
                format!("Tensor '{}' not in weight map", name)
            ))?
            .clone();

        // Load file if not cached
        if !self.files.contains_key(&file_name) {
            let path = Path::new(&self.base_dir).join(&file_name);
            let st = SafeTensorsFile::open(&path)?;
            self.files.insert(file_name.clone(), st);
        }

        let file = self.files.get(&file_name).unwrap();
        file.get_tensor_f32(name)
    }

    /// Load a tensor as raw bytes.
    pub fn get_tensor_raw(&mut self, name: &str) -> Result<Vec<u8>> {
        let file_name = self.weight_map.get(name)
            .ok_or_else(|| InfernixError::ModelNotFound(
                format!("Tensor '{}' not in weight map", name)
            ))?
            .clone();

        if !self.files.contains_key(&file_name) {
            let path = Path::new(&self.base_dir).join(&file_name);
            let st = SafeTensorsFile::open(&path)?;
            self.files.insert(file_name.clone(), st);
        }

        let file = self.files.get(&file_name).unwrap();
        Ok(file.get_tensor_bytes(name)?.to_vec())
    }

    /// Get tensor shape.
    pub fn get_tensor_shape(&mut self, name: &str) -> Option<Vec<usize>> {
        let file_name = self.weight_map.get(name)?;
        if !self.files.contains_key(file_name) {
            let path = Path::new(&self.base_dir).join(file_name);
            let st = SafeTensorsFile::open(&path).ok()?;
            self.files.insert(file_name.clone(), st);
        }
        self.files.get(file_name)?.get_tensor_shape(name)
    }

    /// List all tensor names.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.weight_map.keys().map(|s| s.as_str()).collect()
    }

    /// Get metadata.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Find tensors matching a prefix.
    pub fn find_tensors(&self, prefix: &str) -> Vec<&str> {
        self.weight_map.keys()
            .filter(|name| name.starts_with(prefix))
            .map(|s| s.as_str())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_dtype_sizes() {
        assert_eq!(SafeDType::F32.size_bytes(), 4);
        assert_eq!(SafeDType::F16.size_bytes(), 2);
        assert_eq!(SafeDType::BF16.size_bytes(), 2);
        assert_eq!(SafeDType::I8.size_bytes(), 1);
        assert_eq!(SafeDType::U8.size_bytes(), 1);
        assert_eq!(SafeDType::I64.size_bytes(), 8);
    }

    #[test]
    fn test_tensor_info_numel() {
        let info = TensorInfo {
            dtype: SafeDType::F32,
            shape: vec![2, 3, 4],
            data_offsets: [0, 96],
        };
        assert_eq!(info.numel(), 24);
        assert_eq!(info.size_bytes(), 96);
    }

    #[test]
    fn test_safe_tensors_index_parse() {
        let json = r#"{
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors"
            },
            "metadata": {"format": "pt"}
        }"#;

        let index: SafeTensorsIndex = serde_json::from_str(json).unwrap();
        assert_eq!(index.weight_map.len(), 2);
        assert_eq!(index.metadata.unwrap().get("format").unwrap(), "pt");
    }
}
