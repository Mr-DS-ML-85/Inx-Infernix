// Unified Backend Registry - From llama.cpp's 18 backends
//
// From llama.cpp: Backend abstraction (Registry -> Device -> Backend -> BufferType -> Buffer)
// From vLLM: FlashInfer, Triton, CUTLASS integration
// From SGLang: Pluggable attention backends

use std::collections::HashMap;

/// Device ID
pub type DeviceId = u32;

/// Backend ID
pub type BackendId = u32;

// ============================================================================
// DEVICE INFO (from llama.cpp ggml_backend_device)
// ============================================================================

/// Device type
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceType {
    Cpu,
    Cuda,
    Metal,
    Vulkan,
    Hip,
    Sycl,
    Opencl,
    Cann,
    Musa,
    Webgpu,
    Hexagon,
    Rdnn,
    Zdnn,
    Zendnn,
    Et,
    Virtgpu,
}

/// Device information
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub id: DeviceId,
    pub device_type: DeviceType,
    pub name: String,
    pub total_memory: usize,
    pub free_memory: usize,
    pub compute_capability: Option<(u32, u32)>, // (major, mino)
    pub max_threads: u32,
    pub supports_flash_attn: bool,
    pub supports_tensor_cores: bool,
}

impl DeviceInfo {
    pub fn is_gpu(&self) -> bool {
        matches!(self.device_type, 
            DeviceType::Cuda | DeviceType::Metal | DeviceType::Vulkan | 
            DeviceType::Hip | DeviceType::Sycl)
    }

    pub fn is_cpu(&self) -> bool {
        self.device_type == DeviceType::Cpu
    }
}

// ============================================================================
// BUFFER TYPE (from llama.cpp ggml_backend_buffer_type)
// ============================================================================

/// Memory buffer type
#[derive(Clone, Debug, PartialEq)]
pub enum BufferType {
    /// Regular CPU memory
    Cpu,
    /// CUDA device memory
    Cuda,
    /// CUDA pinned (page-locked) memory for fast H2D
    CudaPinned,
    /// Metal shared memory (zero-copy)
    MetalShared,
    /// Vulkan device memory
    Vulkan,
    /// HIP device memory
    Hip,
    /// SYCL device memory
    Sycl,
    /// Memory-mapped file (zero-copy)
    Mmap,
    /// Memory-locked (mlock)
    Mlock,
}

/// Buffer type information
pub struct BufferTypeInfo {
    pub buffer_type: BufferType,
    pub alignment: usize,
    pub max_size: usize,
    pub supports_host: bool,
    pub supports_device: bool,
}

impl BufferTypeInfo {
    pub fn new(buffer_type: BufferType) -> Self {
        let (alignment, max_size, supports_host, supports_device) = match &buffer_type {
            BufferType::Cpu => (64, usize::MAX, true, false),
            BufferType::Cuda => (256, usize::MAX, false, true),
            BufferType::CudaPinned => (64, usize::MAX, true, false),
            BufferType::MetalShared => (64, usize::MAX, true, true),
            BufferType::Vulkan => (256, usize::MAX, false, true),
            BufferType::Hip => (256, usize::MAX, false, true),
            BufferType::Sycl => (256, usize::MAX, false, true),
            BufferType::Mmap => (64, usize::MAX, true, false),
            BufferType::Mlock => (64, usize::MAX, true, false),
        };

        Self {
            buffer_type,
            alignment,
            max_size,
            supports_host,
            supports_device,
        }
    }
}

// ============================================================================
// BACKEND (from llama.cpp ggml_backend)
// ============================================================================

/// Backend trait - the core compute interface
pub trait Backend: Send + Sync {
    /// Get device info
    fn device_info(&self) -> &DeviceInfo;

    /// Allocate device memory
    fn alloc(&self, n_bytes: usize) -> Result<u64, BackendError>;

    /// Free device memory
    fn free(&self, ptr: u64);

    /// Host to device copy
    fn copy_h2d(&self, src: &[u8], dst: u64) -> Result<(), BackendError>;

    /// Device to host copy
    fn copy_d2h(&self, src: u64, dst: &mut [u8]) -> Result<(), BackendError>;

    /// Device to device copy
    fn copy_d2d(&self, src: u64, dst: u64, n: usize) -> Result<(), BackendError>;

    /// Synchronize device
    fn sync(&self) -> Result<(), BackendError>;

    /// Measure DRAM bandwidth
    fn measured_dram_bw_gbs(&self) -> f64;

    /// Backend name
    fn name(&self) -> &str;

    /// Whether this backend supports flash attention
    fn supports_flash_attn(&self) -> bool {
        false
    }

    /// Whether this backend supports tensor cores
    fn supports_tensor_cores(&self) -> bool {
        false
    }
}

/// Backend errors
#[derive(Debug, Clone)]
pub enum BackendError {
    OutOfMemory,
    InvalidDevice(String),
    KernelLaunchFailed(String),
    UnsupportedOperation(String),
    CopyFailed(String),
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory => write!(f, "Out of memory"),
            Self::InvalidDevice(msg) => write!(f, "Invalid device: {}", msg),
            Self::KernelLaunchFailed(msg) => write!(f, "Kernel launch failed: {}", msg),
            Self::UnsupportedOperation(msg) => write!(f, "Unsupported operation: {}", msg),
            Self::CopyFailed(msg) => write!(f, "Copy failed: {}", msg),
        }
    }
}

// ============================================================================
// BACKEND REGISTRY (from llama.cpp ggml_backend_reg)
// ============================================================================

/// Registry of all available backends
pub struct BackendRegistry {
    backends: HashMap<String, Box<dyn Backend>>,
    devices: Vec<DeviceInfo>,
    default_backend: String,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self {
            backends: HashMap::new(),
            devices: Vec::new(),
            default_backend: "cpu".to_string(),
        }
    }

    /// Register a backend
    pub fn register(&mut self, name: &str, backend: Box<dyn Backend>) {
        let info = backend.device_info().clone();
        self.devices.push(info);
        self.backends.insert(name.to_string(), backend);
    }

    /// Get a backend by name
    pub fn get(&self, name: &str) -> Option<&dyn Backend> {
        self.backends.get(name).map(|b| b.as_ref())
    }

    /// Set default backend
    pub fn set_default(&mut self, name: &str) {
        self.default_backend = name.to_string();
    }

    /// Get default backend
    pub fn default(&self) -> &dyn Backend {
        self.backends.get(&self.default_backend).unwrap().as_ref()
    }

    /// List all registered backends
    pub fn list(&self) -> Vec<&str> {
        self.backends.keys().map(|s| s.as_str()).collect()
    }

    /// List all devices
    pub fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    /// Find best backend for a device type
    pub fn find_best(&self, device_type: &DeviceType) -> Option<&str> {
        self.backends.iter()
            .find(|(_, b)| &b.device_info().device_type == device_type)
            .map(|(name, _)| name.as_str())
    }

    /// Auto-detect and register available backends
    pub fn auto_detect(&mut self) {
        // CPU is always available
        self.register("cpu", Box::new(CpuBackend::new()));
        
        // Try to detect CUDA
        #[cfg(feature = "cuda")]
        if let Some(backend) = CudaBackend::try_new() {
            self.register("cuda", Box::new(backend));
        }

        // Try to detect Metal
        #[cfg(feature = "metal")]
        if let Some(backend) = MetalBackend::try_new() {
            self.register("metal", Box::new(backend));
        }

        // Try to detect Vulkan
        #[cfg(feature = "vulkan")]
        if let Some(backend) = VulkanBackend::try_new() {
            self.register("vulkan", Box::new(backend));
        }
    }
}

// ============================================================================
// CPU BACKEND (from llama.cpp ggml-cpu)
// ============================================================================

/// CPU backend implementation
pub struct CpuBackend {
    device: DeviceInfo,
}

impl CpuBackend {
    pub fn new() -> Self {
        let device = DeviceInfo {
            id: 0,
            device_type: DeviceType::Cpu,
            name: "CPU".to_string(),
            total_memory: 0, // Will be detected
            free_memory: 0,
            compute_capability: None,
            max_threads: num_cpus::get() as u32,
            supports_flash_attn: false,
            supports_tensor_cores: false,
        };

        Self { device }
    }
}

impl Backend for CpuBackend {
    fn device_info(&self) -> &DeviceInfo {
        &self.device
    }

    fn alloc(&self, n_bytes: usize) -> Result<u64, BackendError> {
        // CPU allocation via Box
        let layout = std::alloc::Layout::from_size_align(n_bytes, 64)
            .map_err(|_| BackendError::OutOfMemory)?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            Err(BackendError::OutOfMemory)
        } else {
            Ok(ptr as u64)
        }
    }

    fn free(&self, ptr: u64) {
        // CPU deallocation
        // In real implementation: track layout for proper deallocation
    }

    fn copy_h2d(&self, src: &[u8], dst: u64) -> Result<(), BackendError> {
        // CPU: just memcpy
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, src.len()) };
        dst_slice.copy_from_slice(src);
        Ok(())
    }

    fn copy_d2h(&self, src: u64, dst: &mut [u8]) -> Result<(), BackendError> {
        // CPU: just memcpy
        let src_slice = unsafe { std::slice::from_raw_parts(src as *const u8, dst.len()) };
        dst.copy_from_slice(src_slice);
        Ok(())
    }

    fn copy_d2d(&self, src: u64, dst: u64, n: usize) -> Result<(), BackendError> {
        // CPU: just memcpy
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n);
        }
        Ok(())
    }

    fn sync(&self) -> Result<(), BackendError> {
        // CPU: no-op
        Ok(())
    }

    fn measured_dram_bw_gbs(&self) -> f64 {
        // Will be measured at runtime
        50.0 // placeholder
    }

    fn name(&self) -> &str {
        "cpu"
    }
}

// ============================================================================
// CUDA BACKEND (from llama.cpp ggml-cuda)
// ============================================================================

/// CUDA backend implementation (placeholder)
pub struct CudaBackend {
    device: DeviceInfo,
}

impl CudaBackend {
    #[cfg(feature = "cuda")]
    pub fn try_new() -> Option<Self> {
        // Try to detect CUDA
        // In real implementation: cudaGetDeviceCount, etc.
        None
    }

    #[cfg(not(feature = "cuda"))]
    pub fn try_new() -> Option<Self> {
        None
    }
}

impl Backend for CudaBackend {
    fn device_info(&self) -> &DeviceInfo {
        &self.device
    }

    fn alloc(&self, n_bytes: usize) -> Result<u64, BackendError> {
        // CUDA: cudaMalloc
        let _ = n_bytes;
        Err(BackendError::UnsupportedOperation("CUDA not compiled".to_string()))
    }

    fn free(&self, _ptr: u64) {
        // CUDA: cudaFree
    }

    fn copy_h2d(&self, _src: &[u8], _dst: u64) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("CUDA not compiled".to_string()))
    }

    fn copy_d2h(&self, _src: u64, _dst: &mut [u8]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("CUDA not compiled".to_string()))
    }

    fn copy_d2d(&self, _src: u64, _dst: u64, _n: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("CUDA not compiled".to_string()))
    }

    fn sync(&self) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("CUDA not compiled".to_string()))
    }

    fn measured_dram_bw_gbs(&self) -> f64 {
        200.0 // placeholder for RTX 4060
    }

    fn name(&self) -> &str {
        "cuda"
    }

    fn supports_flash_attn(&self) -> bool {
        true
    }

    fn supports_tensor_cores(&self) -> bool {
        true
    }
}

// ============================================================================
// METAL BACKEND (placeholder)
// ============================================================================

pub struct MetalBackend {
    device: DeviceInfo,
}

impl MetalBackend {
    #[cfg(feature = "metal")]
    pub fn try_new() -> Option<Self> {
        None
    }

    #[cfg(not(feature = "metal"))]
    pub fn try_new() -> Option<Self> {
        None
    }
}

impl Backend for MetalBackend {
    fn device_info(&self) -> &DeviceInfo {
        &self.device
    }

    fn alloc(&self, _n_bytes: usize) -> Result<u64, BackendError> {
        Err(BackendError::UnsupportedOperation("Metal not compiled".to_string()))
    }

    fn free(&self, _ptr: u64) {}
    fn copy_h2d(&self, _src: &[u8], _dst: u64) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Metal not compiled".to_string()))
    }
    fn copy_d2h(&self, _src: u64, _dst: &mut [u8]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Metal not compiled".to_string()))
    }
    fn copy_d2d(&self, _src: u64, _dst: u64, _n: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Metal not compiled".to_string()))
    }
    fn sync(&self) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Metal not compiled".to_string()))
    }
    fn measured_dram_bw_gbs(&self) -> f64 { 100.0 }
    fn name(&self) -> &str { "metal" }
}

// ============================================================================
// VULKAN BACKEND (placeholder)
// ============================================================================

pub struct VulkanBackend {
    device: DeviceInfo,
}

impl VulkanBackend {
    #[cfg(feature = "vulkan")]
    pub fn try_new() -> Option<Self> {
        None
    }

    #[cfg(not(feature = "vulkan"))]
    pub fn try_new() -> Option<Self> {
        None
    }
}

impl Backend for VulkanBackend {
    fn device_info(&self) -> &DeviceInfo {
        &self.device
    }

    fn alloc(&self, _n_bytes: usize) -> Result<u64, BackendError> {
        Err(BackendError::UnsupportedOperation("Vulkan not compiled".to_string()))
    }

    fn free(&self, _ptr: u64) {}
    fn copy_h2d(&self, _src: &[u8], _dst: u64) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Vulkan not compiled".to_string()))
    }
    fn copy_d2h(&self, _src: u64, _dst: &mut [u8]) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Vulkan not compiled".to_string()))
    }
    fn copy_d2d(&self, _src: u64, _dst: u64, _n: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Vulkan not compiled".to_string()))
    }
    fn sync(&self) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedOperation("Vulkan not compiled".to_string()))
    }
    fn measured_dram_bw_gbs(&self) -> f64 { 150.0 }
    fn name(&self) -> &str { "vulkan" }
}

// ============================================================================
// num_cpus helper
// ============================================================================

mod num_cpus {
    pub fn get() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_registry() {
        let mut registry = BackendRegistry::new();
        registry.register("cpu", Box::new(CpuBackend::new()));
        
        assert!(registry.get("cpu").is_some());
        assert!(registry.get("cuda").is_none());
        assert_eq!(registry.list(), vec!["cpu"]);
    }

    #[test]
    fn test_cpu_backend() {
        let backend = CpuBackend::new();
        let info = backend.device_info();
        
        assert_eq!(info.device_type, DeviceType::Cpu);
        assert!(!info.is_gpu());
        assert!(info.is_cpu());
    }

    #[test]
    fn test_buffer_type_info() {
        let cpu_info = BufferTypeInfo::new(BufferType::Cpu);
        assert_eq!(cpu_info.alignment, 64);
        assert!(cpu_info.supports_host);
        assert!(!cpu_info.supports_device);

        let cuda_info = BufferTypeInfo::new(BufferType::Cuda);
        assert_eq!(cuda_info.alignment, 256);
        assert!(!cuda_info.supports_host);
        assert!(cuda_info.supports_device);
    }
}
