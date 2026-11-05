//! Core data types for Infernix — enums, structs, all shared types.

use serde::{Deserialize, Serialize};

// ── Enums ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceType {
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    OpenVino,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendType {
    Cpu,
    Nvidia,
    OpenVino,
    Distributed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightQuant {
    None,
    Fp16,
    Bf16,
    Fp8,
    Fp4,
    Int8,
    Int4,
    Awq,
    Gptq,
    Exl2,
    Nf4,
    Q4KM,
    Q5KM,
    Q8_0,
    Q4_0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCacheQuant {
    None,
    Int8,
    Fp8,
    Tq3,
    Tq4,
    Mla,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SchedulerMode {
    Interactive,
    Throughput,
    Balanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SequenceState {
    Waiting,
    Running,
    Swapped,
    Finished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    Pytorch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParallelismType {
    None,
    Tensor,
    Pipeline,
    Expert,
    Data,
    TensorPipeline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClusterTopology {
    SingleGpu,
    SameGpuMultiProc,
    MultiGpuSame,
    MultiGpuMixed,
    MultiNodeHomogeneous,
    MultiNodeMixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum DType {
    F32,
    F16,
    Bf16,
    F8E4M3,
    I32,
    I16,
    I8,
    U8,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q4_K_M,
    Q4_K_S,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    IQ1_M,
    TQ1_0,
    TQ2_0,
    MXFP4,
    NVFP4,
    Q1_0,
    Q2_0,
    Q4_0X86,
    Q4KM,
    Q5KM,
}

impl DType {
    /// Bytes per element, or `None` for a quantized type: those are packed in
    /// blocks (Q4_K is 144 bytes per 256 elements, Q8_0 34 per 32, ...), so a
    /// per-element size does not exist and must not be multiplied by a count.
    /// This used to return 1 for every quantized type, which understated a
    /// Q8_0 tensor by 6% and overstated a Q4_K tensor by 78%.
    pub fn size_bytes(&self) -> Option<usize> {
        match self {
            DType::F32 | DType::I32 => Some(4),
            DType::F16 | DType::Bf16 | DType::I16 => Some(2),
            DType::F8E4M3 | DType::I8 | DType::U8 => Some(1),
            _ => None,
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q8_0
                | DType::Q8_1
                | DType::Q2_K
                | DType::Q3_K
                | DType::Q4_K
                | DType::Q4_K_M
                | DType::Q4_K_S
                | DType::Q5_K
                | DType::Q6_K
                | DType::Q8_K
                | DType::IQ2_XXS
                | DType::IQ2_XS
                | DType::IQ3_XXS
                | DType::IQ1_S
                | DType::IQ4_NL
                | DType::IQ3_S
                | DType::IQ2_S
                | DType::IQ4_XS
                | DType::IQ1_M
                | DType::TQ1_0
                | DType::TQ2_0
                | DType::MXFP4
                | DType::NVFP4
                | DType::Q1_0
                | DType::Q2_0
                | DType::Q4_0X86
                | DType::Q4KM
                | DType::Q5KM
        )
    }
}

// ── GPU Info ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub gpu_id: usize,
    pub name: String,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub compute_cap: (u32, u32),
    pub is_nvidia: bool,
    pub nvlink_peer_ids: Vec<usize>,
    pub pcie_gen: u32,
    pub pcie_width: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemInfo {
    pub os_name: String,
    pub arch: String,
    pub cpu_count: usize,
    pub ram_total_mb: usize,
    pub ram_available_mb: usize,
    pub gpus: Vec<GpuInfo>,
    pub cuda_available: bool,
    pub cuda_version: String,
    pub rocm_available: bool,
    pub vulkan_available: bool,
    pub metal_available: bool,
    pub openvino_available: bool,
    pub rdma_available: bool,
    pub nvlink_detected: bool,
    pub ib_detected: bool,
}

impl Default for SystemInfo {
    fn default() -> Self {
        Self {
            os_name: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_count: std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1),
            ram_total_mb: 0,
            ram_available_mb: 0,
            gpus: Vec::new(),
            cuda_available: false,
            cuda_version: String::new(),
            rocm_available: false,
            vulkan_available: false,
            metal_available: false,
            openvino_available: false,
            rdma_available: false,
            nvlink_detected: false,
            ib_detected: false,
        }
    }
}

// ── Model Spec ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub name: String,
    pub path: String,
    pub model_format: ModelFormat,
    pub architecture: String,
    pub parameter_count: u64,
    pub context_length: usize,
    pub vocab_size: usize,
    pub weight_quant: WeightQuant,
    pub kv_cache_quant: KvCacheQuant,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub is_moe: bool,
    pub num_experts: usize,
    pub num_active_experts: usize,
    pub supports_mla: bool,
    pub d_c: usize,
    pub d_rope: usize,
    pub tokenizer_path: String,
    pub chat_template: String,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            name: String::new(),
            path: String::new(),
            model_format: ModelFormat::Gguf,
            architecture: String::new(),
            parameter_count: 0,
            context_length: 4096,
            vocab_size: 0,
            weight_quant: WeightQuant::Fp16,
            kv_cache_quant: KvCacheQuant::None,
            num_layers: 0,
            num_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            hidden_size: 0,
            intermediate_size: 0,
            is_moe: false,
            num_experts: 0,
            num_active_experts: 0,
            supports_mla: false,
            d_c: 0,
            d_rope: 0,
            tokenizer_path: String::new(),
            chat_template: String::new(),
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            eos_token_id: 2, // Default to common EOS token (</s>)
        }
    }
}

// ── Request / Response ───────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    /// OpenAI clients (opencode, openclaw, the official SDKs) send `content` as
    /// a plain string, but ALSO as `null` (assistant turns that only carry
    /// `tool_calls`) and as an array of typed parts (`[{"type":"text",...}]` for
    /// multimodal). A bare `content: String` field rejects the latter two and
    /// 400s the request mid-tool-loop. `de_content` accepts all three and
    /// flattens to a string so the chat template always has something to render.
    #[serde(default, deserialize_with = "de_content")]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Deserialize OpenAI `content`: string | null | array-of-parts -> String.
/// Null -> "". Array -> the concatenation of every part's `text` field (other
/// part kinds, e.g. image_url, are skipped — text models can't consume them).
fn de_content<'de, D>(d: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match serde_json::Value::deserialize(d)? {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                    out.push_str(t);
                }
            }
            Ok(out)
        }
        // Any other scalar (number/bool) — stringify so we never hard-fail.
        other => Ok(other.to_string()),
    }
}

/// A constrained-decoding request, carried as plain data.
///
/// This is deliberately a *spec*, not a compiled grammar: `infernix-core` has
/// no dependency on the engine, and compiling a grammar needs the tokenizer
/// vocabulary, which only the engine has. `infernix_engine::grammar` turns one
/// of these into a `Box<dyn GrammarBackend>` at request-admission time.
///
/// Maps from the OpenAI `response_format` field and the vLLM/SGLang
/// `guided_json` / `guided_regex` / `guided_grammar` extensions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum GrammarSpec {
    /// `response_format: {"type": "json_object"}` — any syntactically valid
    /// JSON value.
    JsonObject,
    /// `response_format: {"type": "json_schema", ...}` — payload is the
    /// serialized schema.
    JsonSchema(String),
    /// vLLM / SGLang `guided_regex`.
    Regex(String),
    /// llama.cpp-compatible GBNF source (`--grammar` / `guided_grammar`).
    Gbnf(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestContext {
    pub request_id: String,
    pub model_id: String,
    pub messages: Vec<ChatMessage>,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    /// Typical-p sampling threshold (1.0 = disabled).
    pub typical_p: f32,
    pub repetition_penalty: f32,
    /// OpenAI-style presence penalty. 0.0 = disabled.
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty. 0.0 = disabled.
    pub frequency_penalty: f32,
    /// Window (in recent tokens) that repetition / presence / frequency
    /// penalties apply to. `-1` = whole context, `0` = penalties off.
    pub repeat_last_n: i32,
    /// RNG seed. `None` = non-deterministic.
    pub seed: Option<u64>,
    /// When true, EOS-family tokens are not treated as a stop condition
    /// (llama.cpp `--ignore-eos`). Forces the generation to run to
    /// `max_tokens` unless a `stop` string matches.
    pub ignore_eos: bool,
    pub stop: Option<Vec<String>>,
    pub stream: bool,
    pub lora_adapter: Option<String>,
    /// Constrained decoding (SGLang §4 structured output). `None` = free
    /// generation, which is the zero-overhead path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<GrammarSpec>,
    /// Byte length of `prompt` without the chat template's generation tail
    /// (the conversation so far). Lets a hybrid-recurrent model keep a resume
    /// point the next turn of an agent loop is guaranteed to reproduce.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_stable_len: Option<usize>,
    /// Images (encoded files, prompt order), one per `<|image_pad|>` slot in
    /// the rendered prompt (`--mmproj`).
    #[serde(skip)]
    pub images: Vec<Vec<u8>>,
}

impl Default for RequestContext {
    fn default() -> Self {
        Self {
            request_id: uuid::Uuid::new_v4().to_string()[..12].to_string(),
            model_id: String::new(),
            messages: Vec::new(),
            prompt: String::new(),
            max_tokens: 2048,
            temperature: 0.7,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            typical_p: 1.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: None,
            ignore_eos: false,
            stop: None,
            stream: false,
            lora_adapter: None,
            grammar: None,
            prompt_stable_len: None,
            images: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenOutput {
    pub token_id: u32,
    pub text: String,
    pub finished: bool,
    pub finish_reason: Option<String>,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub request_id: String,
    pub model_id: String,
    pub tokens: Vec<TokenOutput>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub time_to_first_token_ms: f64,
    pub total_time_ms: f64,
    pub tokens_per_second: f64,
    pub backend_used: String,
    pub quant_used: String,
    pub finish_reason: String,
}

impl GenerationResult {
    pub fn text(&self) -> String {
        self.tokens.iter().map(|t| t.text.as_str()).collect()
    }
}

// ── Execution Plan ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub backend: BackendType,
    pub devices: Vec<DeviceType>,
    pub gpu_ids: Vec<usize>,
    pub weight_quant: WeightQuant,
    pub kv_cache_quant: KvCacheQuant,
    pub scheduler_mode: SchedulerMode,
    pub parallelism: ParallelismType,
    pub tensor_parallel_size: usize,
    pub pipeline_parallel_size: usize,
    pub expert_parallel_size: usize,
    pub max_batch_size: usize,
    pub block_size: usize,
    pub num_blocks: usize,
    pub enable_prefix_cache: bool,
    pub enable_turboquant: bool,
    pub turboquant_bits: usize,
    pub enable_mla: bool,
    pub enable_flash_attention: bool,
    pub enable_cudagraph: bool,
    pub lora_adapters: Vec<String>,
    pub speculative_enabled: bool,
    pub memory_budget_mb: usize,
}

impl Default for ExecutionPlan {
    fn default() -> Self {
        Self {
            backend: BackendType::Cpu,
            devices: vec![DeviceType::Cpu],
            gpu_ids: Vec::new(),
            weight_quant: WeightQuant::Fp16,
            kv_cache_quant: KvCacheQuant::None,
            scheduler_mode: SchedulerMode::Balanced,
            parallelism: ParallelismType::None,
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            expert_parallel_size: 1,
            max_batch_size: 8,
            block_size: 16,
            num_blocks: 0,
            enable_prefix_cache: true,
            enable_turboquant: false,
            turboquant_bits: 4,
            enable_mla: false,
            enable_flash_attention: true,
            enable_cudagraph: false,
            lora_adapters: Vec::new(),
            speculative_enabled: false,
            memory_budget_mb: 0,
        }
    }
}

// ── Sequence / Batch ─────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct SequenceGroup {
    pub group_id: String,
    pub request: RequestContext,
    pub state: SequenceState,
    pub block_table: Vec<usize>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub token_ids: Vec<u32>,
    pub generated_text: String,
    pub is_finished: bool,
    pub finish_reason: String,
    pub logprobs: Vec<f32>,
    pub arrival_time: std::time::Instant,
}

impl SequenceGroup {
    pub fn new(request: RequestContext) -> Self {
        Self {
            group_id: uuid::Uuid::new_v4().to_string()[..8].to_string(),
            request,
            state: SequenceState::Waiting,
            block_table: Vec::new(),
            prompt_tokens: 0,
            generated_tokens: 0,
            token_ids: Vec::new(),
            generated_text: String::new(),
            is_finished: false,
            finish_reason: String::new(),
            logprobs: Vec::new(),
            arrival_time: std::time::Instant::now(),
        }
    }

    pub fn blocks_needed(&self, block_size: usize) -> usize {
        let total_tokens = self.prompt_tokens + self.generated_tokens + 1;
        (total_tokens + block_size - 1) / block_size
    }
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerOutput {
    pub running: Vec<usize>,   // indices into the sequence list
    pub swapped_in: Vec<usize>,
    pub swapped_out: Vec<usize>,
    pub num_running: usize,
    pub num_waiting: usize,
    pub num_swapped: usize,
}

// ── Cluster ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterNode {
    pub node_id: String,
    pub host: String,
    pub port: u16,
    pub gpu_memory_mb: usize,
    pub ram_mb: usize,
    pub layers_available: usize,
    pub model_shards: Vec<String>,
    pub status: String,
    pub last_heartbeat: f64,
    pub gpus: Vec<GpuInfo>,
    pub rdma_capable: bool,
}

// ── Quant Stack Validation ───────────────────────────────────────────────

pub fn validate_quant_stack(weight: WeightQuant, kv: KvCacheQuant) -> Vec<String> {
    let mut warnings = Vec::new();
    let combo = (weight, kv);
    let known_good = [
        (WeightQuant::Fp16, KvCacheQuant::None),
        (WeightQuant::Fp16, KvCacheQuant::Int8),
        (WeightQuant::Fp16, KvCacheQuant::Tq4),
        (WeightQuant::Fp16, KvCacheQuant::Tq3),
        (WeightQuant::Bf16, KvCacheQuant::None),
        (WeightQuant::Bf16, KvCacheQuant::Int8),
        (WeightQuant::Fp8, KvCacheQuant::Fp8),
        (WeightQuant::Fp8, KvCacheQuant::None),
        (WeightQuant::Int4, KvCacheQuant::Tq4),
        (WeightQuant::Int4, KvCacheQuant::Tq3),
        (WeightQuant::Int4, KvCacheQuant::Int8),
        (WeightQuant::Int4, KvCacheQuant::Mla),
        (WeightQuant::Int8, KvCacheQuant::None),
        (WeightQuant::Int8, KvCacheQuant::Int8),
        (WeightQuant::Awq, KvCacheQuant::Int8),
        (WeightQuant::Awq, KvCacheQuant::Tq4),
        (WeightQuant::Gptq, KvCacheQuant::None),
        (WeightQuant::Fp4, KvCacheQuant::Tq4),
        (WeightQuant::Fp4, KvCacheQuant::Fp8),
        (WeightQuant::Exl2, KvCacheQuant::Tq4),
        (WeightQuant::Q4KM, KvCacheQuant::None),
        (WeightQuant::Q4KM, KvCacheQuant::Tq4),
        (WeightQuant::Q8_0, KvCacheQuant::None),
        (WeightQuant::Q8_0, KvCacheQuant::Int8),
        (WeightQuant::Q4_0, KvCacheQuant::None),
    ];
    if !known_good.contains(&combo) {
        warnings.push(format!(
            "Untested quantization stack: weight={:?} + kv={:?}. Proceeding with caution.",
            weight, kv
        ));
    }
    warnings
}

#[cfg(test)]
mod dtype_size_tests {
    use super::DType;

    #[test]
    fn quantized_types_have_no_per_element_size() {
        assert_eq!(DType::F32.size_bytes(), Some(4));
        assert_eq!(DType::Bf16.size_bytes(), Some(2));
        assert_eq!(DType::U8.size_bytes(), Some(1));
        for q in [DType::Q4_K, DType::Q8_0, DType::Q6_K, DType::IQ2_XXS, DType::MXFP4] {
            assert!(q.is_quantized());
            assert_eq!(q.size_bytes(), None, "{q:?}");
        }
    }
}
