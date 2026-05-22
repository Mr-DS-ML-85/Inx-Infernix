//! TOML configuration for Infernix.

use serde::{Deserialize, Serialize};

// Types are used via serde deserialization, not directly referenced in code.

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InfernixConfig {
    pub server: ServerConfig,
    pub backend: BackendConfig,
    pub scheduler: SchedulerConfig,
    pub memory: MemoryConfig,
    pub quantization: QuantizationConfig,
    pub cache: CacheConfig,
    pub cluster: ClusterConfig,
    pub nvidia: NvidiaConfig,
    pub openvino: OpenVinoConfig,
    pub security: SecurityConfig,
    pub observability: ObservabilityConfig,
    pub experimental: ExperimentalConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub stream: bool,
    pub workers: usize,
    pub log_level: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendConfig {
    pub default: String,
    pub auto_select: bool,
    pub hardware: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerConfig {
    pub mode: String,
    pub max_batch_size: usize,
    pub max_queue_size: usize,
    pub latency_target_ms: f64,
    pub prefill_decode_disagg: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    pub max_gpu_memory_mb: usize,
    pub max_ram_mb: usize,
    pub kv_cache_reserve_mb: usize,
    pub pin_memory: bool,
    pub prealloc_pool: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub weight: String,
    pub kv: String,
    pub group_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    pub strategy: String,
    pub block_size: usize,
    pub prefix_sharing: bool,
    pub eviction: String,
    pub cpu_offload: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    pub enabled: bool,
    pub topology: String,
    pub parallelism: String,
    pub rdma_backend: String,
    pub tensor_parallel: usize,
    pub pipeline_parallel: usize,
    pub expert_parallel: usize,
    pub data_parallel: usize,
    pub ib_hca: String,
    pub num_nodes: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub nvshmem_enabled: bool,
    pub deepep_enabled: bool,
    pub gpu_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvidiaConfig {
    pub flash_attention: bool,
    pub flash_infer: bool,
    pub trtllm_moe_kernel: bool,
    pub cudagraph_capture: bool,
    pub fp8_compute: bool,
    pub fp4_expert_weights: bool,
    pub pd_disagg: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenVinoConfig {
    pub device: String,
    pub cache_dir: String,
    pub dynamic_quant: bool,
    pub kv_precision: String,
    pub performance_hint: String,
    pub enable_prefix_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityConfig {
    pub bind_localhost: bool,
    pub rate_limit_rpm: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservabilityConfig {
    pub metrics_enabled: bool,
    pub tracing_enabled: bool,
    pub log_requests: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentalConfig {
    pub dflash_enabled: bool,
    pub dflash_mode: String,
    pub dflash_draft_model: String,
    pub dflash_draft_steps: usize,
    pub dflash_accept_thresh: f64,
    pub dflash_fallback: bool,
}

impl Default for InfernixConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig {
                host: "127.0.0.1".into(),
                port: 8000,
                stream: true,
                workers: 1,
                log_level: "info".into(),
            },
            backend: BackendConfig {
                default: "cpu".into(),
                auto_select: true,
                hardware: "cpu".into(),
            },
            scheduler: SchedulerConfig {
                mode: "balanced".into(),
                max_batch_size: 8,
                max_queue_size: 256,
                latency_target_ms: 200.0,
                prefill_decode_disagg: false,
            },
            memory: MemoryConfig {
                max_gpu_memory_mb: 0,
                max_ram_mb: 0,
                kv_cache_reserve_mb: 0,
                pin_memory: true,
                prealloc_pool: true,
            },
            quantization: QuantizationConfig {
                weight: "fp16".into(),
                kv: "none".into(),
                group_size: 128,
            },
            cache: CacheConfig {
                strategy: "paged".into(),
                block_size: 16,
                prefix_sharing: true,
                eviction: "lru".into(),
                cpu_offload: false,
            },
            cluster: ClusterConfig {
                enabled: false,
                topology: "single_gpu".into(),
                parallelism: "none".into(),
                rdma_backend: "none".into(),
                tensor_parallel: 1,
                pipeline_parallel: 1,
                expert_parallel: 1,
                data_parallel: 1,
                ib_hca: "mlx5".into(),
                num_nodes: 1,
                master_addr: "localhost".into(),
                master_port: 29500,
                nvshmem_enabled: false,
                deepep_enabled: false,
                gpu_ids: Vec::new(),
            },
            nvidia: NvidiaConfig {
                flash_attention: true,
                flash_infer: true,
                trtllm_moe_kernel: true,
                cudagraph_capture: true,
                fp8_compute: false,
                fp4_expert_weights: false,
                pd_disagg: false,
            },
            openvino: OpenVinoConfig {
                device: "CPU".into(),
                cache_dir: ".ov_cache".into(),
                dynamic_quant: true,
                kv_precision: "f16".into(),
                performance_hint: "THROUGHPUT".into(),
                enable_prefix_cache: true,
            },
            security: SecurityConfig {
                bind_localhost: true,
                rate_limit_rpm: 0,
            },
            observability: ObservabilityConfig {
                metrics_enabled: true,
                tracing_enabled: false,
                log_requests: true,
            },
            experimental: ExperimentalConfig {
                dflash_enabled: false,
                dflash_mode: "standard".into(),
                dflash_draft_model: String::new(),
                dflash_draft_steps: 5,
                dflash_accept_thresh: 0.9,
                dflash_fallback: true,
            },
        }
    }
}

impl InfernixConfig {
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: InfernixConfig = toml::from_str(&content)?;
        Ok(config)
    }

    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    pub fn write_default(path: &str) -> anyhow::Result<()> {
        let config = Self::default();
        config.save(path)
    }
}
