//! Llama GPU forward pass — Custom quantized GEMV (no cuBLAS).
//!
//! Key insight from llama.cpp: cuBLAS dequantizes to f32 then multiplies.
//! Custom GEMV kernels multiply directly on quantized weights.
//! This is why Ollama gets 20 tok/s while cuBLAS gets 4 tok/s.
//!
//! All operations stay on GPU — no CPU roundtrips.

#[cfg(feature = "cuda")]
use cudarc::driver::safe::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg, set_graph_capture_mode};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use infernix_core::{ModelSpec, Result, InfernixError};
#[cfg(feature = "cuda")]
use infernix_model::GgufReader;

#[cfg(feature = "cuda")]
use infernix_tensor::cuda::{CudaContextWrapper, CudaGraph, load_standard_kernels_for_formats, QuantFormat};
#[cfg(feature = "cuda")]
use infernix_tensor::cuda::cuda_graph_sys;

/// Wrapper around a raw CUstream pointer that implements Send + Sync.
/// Used for the blocking graph capture stream created via cuStreamCreate.
#[cfg(feature = "cuda")]
struct GraphStreamHandle(*mut core::ffi::c_void);
#[cfg(feature = "cuda")]
unsafe impl Send for GraphStreamHandle {}
#[cfg(feature = "cuda")]
unsafe impl Sync for GraphStreamHandle {}
#[cfg(feature = "cuda")]
impl Drop for GraphStreamHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                infernix_tensor::cuda::cuda_graph_sys::stream_destroy(self.0);
            }
        }
    }
}

#[cfg(feature = "cuda")]
use crate::flags::EngineFlags;

/// GPU-resident Llama model with custom quantized GEMV kernels.
#[cfg(feature = "cuda")]
pub struct LlamaGpuModel {
    pub ctx: CudaContextWrapper,
    embed_tokens: CudaSlice<f32>,
    lm_head: CudaSlice<f32>,       // f32 weights (Q8_0 was slower due to per-block overhead)
    norm: CudaSlice<f32>,
    layers: Vec<GpuLayerWeights>,
    // Pre-allocated buffers for forward pass (no alloc in loop)
    hidden_buf: CudaSlice<f32>,       // hidden_dim
    scratch: CudaSlice<f32>,          // max(hidden_dim, intermediate_dim)
    pub logits_buf: CudaSlice<f32>,   // vocab_size (for LM head output)
    q_buf: CudaSlice<f32>,            // hidden_dim (Q projection output)
    k_buf: CudaSlice<f32>,            // num_kv_heads * head_dim (K projection output)
    v_buf: CudaSlice<f32>,            // num_kv_heads * head_dim (V projection output)
    gate_buf: CudaSlice<f32>,         // intermediate_dim (FFN gate projection)
    up_buf: CudaSlice<f32>,           // intermediate_dim (FFN up projection)
    pos_buf: CudaSlice<i32>,          // GPU-side pos for RoPE (updated before graph replay)
    // Fused QKV output buffer — holds [Q | K | V] concatenated, then split
    qkv_buf: CudaSlice<f32>,          // q_dim + 2*kv_dim
    // MoE buffers (pre-allocated, only used when model has MoE layers)
    router_logits_buf: CudaSlice<f32>, // num_experts (router output)
    moe_accum_buf: CudaSlice<f32>,    // hidden_dim (weighted sum of expert outputs)
    moe_zeros_buf: CudaSlice<f32>,    // hidden_dim (pre-zeroed, for accum reset without host roundtrip)
    argmax_out_buf: CudaSlice<i32>,   // 1 element — GPU argmax result, pre-allocated
    // CUDA graph for decode — eliminates launch overhead after first pass
    cuda_graph: Option<CudaGraph>,
    // Blocking stream for CUDA graph capture — the default stream (0) can't be captured.
    // Created via cuStreamCreate with CU_STREAM_DEFAULT (blocking).
    graph_stream: GraphStreamHandle,
    has_moe_layers: bool,              // true if any layer is MoE (disables CUDA graph capture)
    // GPU-side KV cache — one buffer per layer, layout: [max_seq_len, kv_dim]
    k_cache: Vec<CudaSlice<f32>>,
    v_cache: Vec<CudaSlice<f32>>,
    kv_dim: usize,                    // num_kv_heads * head_dim
    max_seq_len: usize,               // maximum sequence length for cache
    pub spec: ModelSpec,
    pub total_tokens: u64,
    pub total_time_ms: f64,
    pub flags: EngineFlags,
    pub debug: bool,
    // Parallel CUDA streams — available for concurrent Q/K/V projections when
    // fused QKV kernel is not applicable (e.g., quantized weights, MoE expert paths).
    // Currently unused because fused_qkv kernel supersedes separate parallel launches.
    #[allow(dead_code)]
    stream_q: Arc<CudaStream>,
    #[allow(dead_code)]
    stream_k: Arc<CudaStream>,
    #[allow(dead_code)]
    stream_v: Arc<CudaStream>,
    #[allow(dead_code)]
    stream_gate: Arc<CudaStream>,
    #[allow(dead_code)]
    stream_up: Arc<CudaStream>,
}

/// Convert f32 to IEEE 754 half-precision bytes (2 bytes, little-endian).
fn f32_to_f16_bits(f: f32) -> [u8; 2] {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    let h: u16 = if exp < 113 {
        // Subnormal or zero
        (sign | ((mant | 0x800000) >> (113 - exp)) >> 13) as u16
    } else if exp > 142 {
        // Overflow → infinity
        (sign | 0x7C00) as u16
    } else {
        (sign | ((exp - 113) as u32) << 10 | mant >> 13) as u16
    };
    h.to_le_bytes()
}

/// FFN weight quantization format — determines which CUDA GEMV kernel to use.
#[cfg(feature = "cuda")]
#[allow(non_camel_case_types)]
/// Convert IEEE 754 half-precision (f16) to f32 on CPU
fn f16_to_f32_cpu(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    let f32_bits: u32 = if exp == 0 {
        if mant == 0 { (sign as u32) << 31 }
        else {
            let mut m = mant; let mut e = 1i32;
            while (m & 0x400) == 0 { m <<= 1; e -= 1; }
            m &= 0x3FF;
            (sign as u32) << 31 | ((e + 127 - 15) as u32) << 23 | (m as u32) << 13
        }
    } else if exp == 31 {
        (sign as u32) << 31 | 0x7F800000 | (mant as u32) << 13
    } else {
        (sign as u32) << 31 | ((exp as u32 + 127 - 15) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(f32_bits)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FfnFormat {
    Q4_K,   // 144 bytes / 256 weights
    Q5_K,   // 176 bytes / 256 weights
    Q6_K,   // 210 bytes / 256 weights
    Q2_K,   // 84 bytes / 256 weights
    Q3_K,   // 110 bytes / 256 weights
    Q8_0,   // 34 bytes / 32 weights
    Q4_0,   // 18 bytes / 32 weights
    Q4_1,   // 20 bytes / 32 weights
    Q5_0,   // 22 bytes / 32 weights
    Q5_1,   // 24 bytes / 32 weights
    F32,    // Dequantized to f32 (fallback)
}

#[cfg(feature = "cuda")]
struct GpuLayerWeights {
    // Attention weights (Q4_K quantized — raw bytes on GPU)
    q_proj: CudaSlice<u8>,
    k_proj: CudaSlice<u8>,
    v_proj: CudaSlice<u8>,
    o_proj: CudaSlice<u8>,
    q_rows: usize, q_cols: usize, q_blocks: usize, q_fmt: FfnFormat,
    k_rows: usize, k_cols: usize, k_blocks: usize, k_fmt: FfnFormat,
    v_rows: usize, v_cols: usize, v_blocks: usize, v_fmt: FfnFormat,
    o_rows: usize, o_cols: usize, o_blocks: usize, o_fmt: FfnFormat,

    // FFN weights (quantized — raw bytes on GPU)
    gate_proj: CudaSlice<u8>,
    up_proj: CudaSlice<u8>,
    down_proj: CudaSlice<u8>,
    gate_rows: usize, gate_cols: usize, gate_blocks: usize, gate_fmt: FfnFormat,
    up_rows: usize, up_cols: usize, up_blocks: usize, up_fmt: FfnFormat,
    down_rows: usize, down_cols: usize, down_blocks: usize, down_fmt: FfnFormat,

    // Norms (f32, small)
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,

    // MoE (Mixture of Experts) — only set for MoE layers
    is_moe: bool,
    router_weights: CudaSlice<f32>,       // [hidden_dim, num_experts]
    expert_gate_proj: Vec<CudaSlice<f32>>, // num_experts x [intermediate, hidden]
    expert_up_proj: Vec<CudaSlice<f32>>,   // num_experts x [intermediate, hidden]
    expert_down_proj: Vec<CudaSlice<f32>>, // num_experts x [hidden, intermediate]
    moe_num_experts: usize,
    moe_num_active: usize,
    moe_intermediate_dim: usize,
}

#[cfg(feature = "cuda")]
impl LlamaGpuModel {
    pub fn from_gguf(gguf: &GgufReader, device_ordinal: usize) -> Result<Self> {
        let ctx = CudaContextWrapper::new(device_ordinal)
            .map_err(|e| InfernixError::BackendError(format!("CUDA init failed: {}", e)))?;
        // Scan GGUF tensor dtypes to load only needed kernels (avoids compiling unused formats)
        let mut needed_formats = std::collections::HashSet::new();
        let mut format_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (name, info) in &gguf.tensors {
            if name.contains("weight") {
                let fmt = match info.dtype {
                    infernix_core::DType::Q4_K | infernix_core::DType::Q4_K_M | infernix_core::DType::Q4_K_S => QuantFormat::Q4_K,
                    infernix_core::DType::Q5_K => QuantFormat::Q5_K,
                    infernix_core::DType::Q6_K => QuantFormat::Q6_K,
                    infernix_core::DType::Q2_K => QuantFormat::Q2_K,
                    infernix_core::DType::Q3_K => QuantFormat::Q3_K,
                    infernix_core::DType::Q8_0 => QuantFormat::Q8_0,
                    infernix_core::DType::Q8_1 => QuantFormat::Q8_1,
                    infernix_core::DType::Q8_K => QuantFormat::Q8_K,
                    infernix_core::DType::Q4_0 => QuantFormat::Q4_0,
                    infernix_core::DType::Q4_1 => QuantFormat::Q4_1,
                    infernix_core::DType::Q5_0 => QuantFormat::Q5_0,
                    infernix_core::DType::Q5_1 => QuantFormat::Q5_1,
                    infernix_core::DType::IQ2_XXS => QuantFormat::IQ2_XXS,
                    infernix_core::DType::IQ2_XS => QuantFormat::IQ2_XS,
                    infernix_core::DType::IQ3_XXS => QuantFormat::IQ3_XXS,
                    infernix_core::DType::IQ1_S => QuantFormat::IQ1_S,
                    infernix_core::DType::IQ4_NL => QuantFormat::IQ4_NL,
                    infernix_core::DType::IQ3_S => QuantFormat::IQ3_S,
                    infernix_core::DType::IQ2_S => QuantFormat::IQ2_S,
                    infernix_core::DType::IQ4_XS => QuantFormat::IQ4_XS,
                    infernix_core::DType::F32 => QuantFormat::F32,
                    infernix_core::DType::F16 => QuantFormat::F16,
                    infernix_core::DType::Bf16 => QuantFormat::BF16,
                    infernix_core::DType::F8E4M3 => QuantFormat::FP8_E4M3,
                    infernix_core::DType::I8 | infernix_core::DType::U8 => QuantFormat::I8,
                    infernix_core::DType::I16 => QuantFormat::I16,
                    infernix_core::DType::I32 => QuantFormat::I32,
                    infernix_core::DType::Q4_0X86 => QuantFormat::Q4_0X86,
                    infernix_core::DType::Q4KM => QuantFormat::Q4KM,
                    infernix_core::DType::Q5KM => QuantFormat::Q5KM,
                };
                needed_formats.insert(fmt);
                *format_counts.entry(format!("{:?}", fmt)).or_insert(0) += 1;
            }
        }
        eprintln!("  Format detection:");
        for (fmt, count) in &format_counts {
            eprintln!("    {}: {} tensors", fmt, count);
        }
        eprintln!("  Loading kernels for formats: {:?}", needed_formats.iter().map(|f| format!("{:?}", f)).collect::<Vec<_>>());
        load_standard_kernels_for_formats(&ctx, &needed_formats)
            .map_err(|e| InfernixError::BackendError(format!("Kernel load failed: {}", e)))?;

        let arch = gguf.architecture().to_string();
        let arch_prefix = &arch;

        // Read model dimensions from GGUF metadata
        let num_layers = gguf.get_usize(&format!("{arch_prefix}.block_count"))
            .or_else(|| gguf.get_usize("general.block_count"))
            .unwrap_or(32);
        let hidden_dim = gguf.get_usize(&format!("{arch_prefix}.embedding_length"))
            .or_else(|| gguf.get_usize("general.embedding_length"))
            .unwrap_or(896);
        let intermediate_dim = gguf.get_usize(&format!("{arch_prefix}.feed_forward_length"))
            .or_else(|| gguf.get_usize("general.feed_forward_length"))
            .unwrap_or(4864);
        let num_heads = gguf.get_usize(&format!("{arch_prefix}.attention.head_count"))
            .or_else(|| gguf.get_usize("general.attention.head_count"))
            .unwrap_or(14);
        let num_kv_heads = gguf.get_usize(&format!("{arch_prefix}.attention.head_count_kv"))
            .or_else(|| gguf.get_usize("general.attention.head_count_kv"))
            .unwrap_or(2);
        let head_dim = hidden_dim / num_heads;

        // Load embedding tensor
        let embed_tokens = {
            let data = gguf.load_tensor_f32("token_embd.weight")
                .or_else(|_| gguf.load_tensor_f32("model.embed_tokens.weight"))
                .map_err(|e| InfernixError::BackendError(format!("No embedding tensor: {}", e)))?;
            ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
        };

        // Detect MoE: check if expert tensors exist in GGUF
        let is_moe = gguf.tensor_exists(&format!("blk.0.ffn_gate_exps.weight"));
        let num_experts = if is_moe {
            gguf.get_usize(&format!("{arch_prefix}.expert_count"))
                .or_else(|| gguf.get_usize("general.expert_count"))
                .unwrap_or(64)
        } else { 0 };
        let num_active_experts = if is_moe {
            gguf.get_usize(&format!("{arch_prefix}.expert_used_count"))
                .or_else(|| gguf.get_usize("general.expert_used_count"))
                .or_else(|| gguf.get_usize(&format!("{arch_prefix}.experts_per_token")))
                .unwrap_or(2)
        } else { 0 };

        // For MoE models, read per-expert intermediate dim from the tensor shape
        // ffn_gate_exps.weight shape: [hidden_dim, intermediate_per_expert, num_experts]
        let moe_intermediate_dim = if is_moe {
            let exps_name = "blk.0.ffn_gate_exps.weight";
            gguf.tensors.get(exps_name)
                .map(|t| if t.shape.len() >= 2 { t.shape[1] } else { intermediate_dim })
                .unwrap_or(intermediate_dim)
        } else { intermediate_dim };

        // Max intermediate dim for buffer allocation (dense or MoE)
        let max_intermediate = intermediate_dim.max(moe_intermediate_dim);

        if is_moe {
            tracing::info!(
                "MoE model detected: {} experts, {} active per token, {} intermediate per expert",
                num_experts, num_active_experts, moe_intermediate_dim
            );
        }

        let spec = ModelSpec {
            architecture: arch.clone(),
            num_layers,
            hidden_size: hidden_dim,
            intermediate_size: intermediate_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size: gguf.vocab_size(),
            context_length: gguf.context_length(),
            is_moe,
            num_experts,
            num_active_experts,
            ..Default::default()
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let prefix = format!("blk.{}", i);

            let attn_norm = {
                let data = gguf.load_tensor_f32(&format!("{}.attn_norm.weight", prefix))?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };
            let ffn_norm = {
                let data = gguf.load_tensor_f32(&format!("{}.ffn_norm.weight", prefix))?;
                ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?
            };

            // Attention projections (format-aware quantized — raw bytes on GPU)
            let (q_data, q_rows, q_cols, q_blocks, q_fmt) = Self::load_weight_quantized(gguf, &format!("{}.attn_q.weight", prefix))?;
            let q_proj = ctx.host_to_device_u8(&q_data).map_err(|e| InfernixError::BackendError(e))?;

            let (k_data, k_rows, k_cols, k_blocks, k_fmt) = Self::load_weight_quantized(gguf, &format!("{}.attn_k.weight", prefix))?;
            let k_proj = ctx.host_to_device_u8(&k_data).map_err(|e| InfernixError::BackendError(e))?;

            let (v_data, v_rows, v_cols, v_blocks, v_fmt) = Self::load_weight_quantized(gguf, &format!("{}.attn_v.weight", prefix))?;
            let v_proj = ctx.host_to_device_u8(&v_data).map_err(|e| InfernixError::BackendError(e))?;

            let (o_data, o_rows, o_cols, o_blocks, o_fmt) = Self::load_weight_quantized(gguf, &format!("{}.attn_output.weight", prefix))?;
            let o_proj = ctx.host_to_device_u8(&o_data).map_err(|e| InfernixError::BackendError(e))?;

            // Check if this layer uses MoE FFN
            let layer_is_moe = is_moe && gguf.tensor_exists(&format!("{}.ffn_gate_exps.weight", prefix));

            if layer_is_moe {
                // ─── MoE FFN loading ───
                // Router weights: [hidden_dim, num_experts]
                let router_data = gguf.load_tensor_f32(&format!("{}.ffn_gate_inp.weight", prefix))
                    .map_err(|e| InfernixError::BackendError(format!("MoE router weight: {}", e)))?;
                let router_weights = ctx.host_to_device(&router_data)
                    .map_err(|e| InfernixError::BackendError(e))?;

                // Expert 3D tensors: [hidden, intermediate, num_experts] in GGUF
                // Each expert is a contiguous [hidden, intermediate] slice
                let gate_exps_f32 = gguf.load_tensor_f32(&format!("{}.ffn_gate_exps.weight", prefix))
                    .map_err(|e| InfernixError::BackendError(format!("MoE gate_exps: {}", e)))?;
                let up_exps_f32 = gguf.load_tensor_f32(&format!("{}.ffn_up_exps.weight", prefix))
                    .map_err(|e| InfernixError::BackendError(format!("MoE up_exps: {}", e)))?;
                let down_exps_f32 = gguf.load_tensor_f32(&format!("{}.ffn_down_exps.weight", prefix))
                    .map_err(|e| InfernixError::BackendError(format!("MoE down_exps: {}", e)))?;

                let expert_gate_size = hidden_dim * moe_intermediate_dim;
                let expert_down_size = moe_intermediate_dim * hidden_dim;

                let mut expert_gate_proj = Vec::with_capacity(num_experts);
                let mut expert_up_proj = Vec::with_capacity(num_experts);
                let mut expert_down_proj = Vec::with_capacity(num_experts);

                for e in 0..num_experts {
                    let g_start = e * expert_gate_size;
                    let g_end = g_start + expert_gate_size;
                    let g_slice = if g_end <= gate_exps_f32.len() {
                        &gate_exps_f32[g_start..g_end]
                    } else {
                        tracing::warn!("Expert {} gate slice out of bounds (len={})", e, gate_exps_f32.len());
                        &gate_exps_f32[0..expert_gate_size.min(gate_exps_f32.len())]
                    };
                    expert_gate_proj.push(
                        ctx.host_to_device(g_slice).map_err(|e| InfernixError::BackendError(e))?
                    );

                    let u_start = e * expert_gate_size;
                    let u_end = u_start + expert_gate_size;
                    let u_slice = if u_end <= up_exps_f32.len() {
                        &up_exps_f32[u_start..u_end]
                    } else {
                        tracing::warn!("Expert {} up slice out of bounds (len={})", e, up_exps_f32.len());
                        &up_exps_f32[0..expert_gate_size.min(up_exps_f32.len())]
                    };
                    expert_up_proj.push(
                        ctx.host_to_device(u_slice).map_err(|e| InfernixError::BackendError(e))?
                    );

                    let d_start = e * expert_down_size;
                    let d_end = d_start + expert_down_size;
                    let d_slice = if d_end <= down_exps_f32.len() {
                        &down_exps_f32[d_start..d_end]
                    } else {
                        tracing::warn!("Expert {} down slice out of bounds (len={})", e, down_exps_f32.len());
                        &down_exps_f32[0..expert_down_size.min(down_exps_f32.len())]
                    };
                    expert_down_proj.push(
                        ctx.host_to_device(d_slice).map_err(|e| InfernixError::BackendError(e))?
                    );
                }

                // Empty dense FFN slices (not used for MoE layers)
                let empty = ctx.alloc_f32(1).map_err(|e| InfernixError::BackendError(e))?;
                let empty_raw = ctx.host_to_device_u8(&[]).map_err(|e| InfernixError::BackendError(e))?;

                tracing::info!("Layer {} MoE: loaded {} experts", i, num_experts);

                // Empty Q4_K slices for MoE layers (they use expert_gate/up/down instead)
                let empty_u8 = ctx.host_to_device_u8(&[]).map_err(|e| InfernixError::BackendError(e))?;

                layers.push(GpuLayerWeights {
                    q_proj, k_proj, v_proj, o_proj,
                    q_rows, q_cols, q_blocks, q_fmt,
                    k_rows, k_cols, k_blocks, k_fmt,
                    v_rows, v_cols, v_blocks, v_fmt,
                    o_rows, o_cols, o_blocks, o_fmt,
                    gate_proj: empty_u8.clone(), up_proj: empty_u8.clone(), down_proj: empty_u8,
                    gate_rows: 0, gate_cols: 0, gate_blocks: 0, gate_fmt: FfnFormat::Q4_K,
                    up_rows: 0, up_cols: 0, up_blocks: 0, up_fmt: FfnFormat::Q4_K,
                    down_rows: 0, down_cols: 0, down_blocks: 0, down_fmt: FfnFormat::Q4_K,
                    attn_norm, ffn_norm,
                    is_moe: true,
                    router_weights,
                    expert_gate_proj,
                    expert_up_proj,
                    expert_down_proj,
                    moe_num_experts: num_experts,
                    moe_num_active: num_active_experts,
                    moe_intermediate_dim,
                });
            } else {
                // ─── Dense FFN loading (format-aware quantized) ───
                let (gate_data, gate_rows, gate_cols, gate_blocks, gate_fmt) = Self::load_weight_quantized(gguf, &format!("{}.ffn_gate.weight", prefix))?;
                let gate_proj = ctx.host_to_device_u8(&gate_data).map_err(|e| InfernixError::BackendError(e))?;

                let (up_data, up_rows, up_cols, up_blocks, up_fmt) = Self::load_weight_quantized(gguf, &format!("{}.ffn_up.weight", prefix))?;
                let up_proj = ctx.host_to_device_u8(&up_data).map_err(|e| InfernixError::BackendError(e))?;

                let (down_data, down_rows, down_cols, down_blocks, down_fmt) = Self::load_weight_quantized(gguf, &format!("{}.ffn_down.weight", prefix))?;
                let down_proj = ctx.host_to_device_u8(&down_data).map_err(|e| InfernixError::BackendError(e))?;

                // Empty MoE slices
                let empty = ctx.alloc_f32(1).map_err(|e| InfernixError::BackendError(e))?;

                layers.push(GpuLayerWeights {
                    q_proj, k_proj, v_proj, o_proj,
                    q_rows, q_cols, q_blocks, q_fmt,
                    k_rows, k_cols, k_blocks, k_fmt,
                    v_rows, v_cols, v_blocks, v_fmt,
                    o_rows, o_cols, o_blocks, o_fmt,
                    gate_proj, up_proj, down_proj,
                    gate_rows, gate_cols, gate_blocks, gate_fmt,
                    up_rows, up_cols, up_blocks, up_fmt,
                    down_rows, down_cols, down_blocks, down_fmt,
                    attn_norm, ffn_norm,
                    is_moe: false,
                    router_weights: empty.clone(),
                    expert_gate_proj: vec![],
                    expert_up_proj: vec![],
                    expert_down_proj: vec![],
                    moe_num_experts: 0,
                    moe_num_active: 0,
                    moe_intermediate_dim: 0,
                });
            }
        }

        // LM head — quantize to Q8_0 at load time (4x smaller: 544MB → 136MB)
        // This is the #1 bandwidth bottleneck — 70% of total weight data per token.
        let embed_len = embed_tokens.len();
        let (lm_head_data, lm_head_rows, lm_head_cols) = match gguf.load_tensor_f32("output.weight") {
            Ok(data) => {
                let shape = gguf.tensors.get("output.weight").map(|t| t.shape.clone()).unwrap_or_default();
                let (r, c) = if shape.len() >= 2 { (shape[1], shape[0]) } else { (1, data.len()) };
                (data, r, c)
            }
            Err(_) => {
                let data = gguf.load_tensor_f32("token_embd.weight")
                    .or_else(|_| gguf.load_tensor_f32("model.embed_tokens.weight"))
                    .unwrap_or_default();
                let shape = gguf.tensors.get("token_embd.weight")
                    .or_else(|| gguf.tensors.get("model.embed_tokens.weight"))
                    .map(|t| t.shape.clone()).unwrap_or_default();
                let (r, c) = if shape.len() >= 2 { (shape[1], shape[0]) } else { (1, data.len()) };
                (data, r, c)
            }
        };
        let lm_head = {
            eprintln!("  LM head: {}x{} f32 (Q8_0 slower for 151K rows — kept f32)", lm_head_rows, lm_head_cols);
            ctx.host_to_device(&lm_head_data).map_err(|e| InfernixError::BackendError(e))?
        };

        // Final norm
        let norm = {
            match gguf.load_tensor_f32("output_norm.weight") {
                Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
                Err(_) => match gguf.load_tensor_f32("model.norm.weight") {
                    Ok(data) => ctx.host_to_device(&data).map_err(|e| InfernixError::BackendError(e))?,
                    Err(_) => ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?,
                }
            }
        };

        // Pre-allocate buffers — no alloc in forward loop
        let vocab = gguf.vocab_size();
        let kv_dim = num_kv_heads * head_dim;
        let hidden_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let scratch = ctx.alloc_f32(hidden_dim.max(max_intermediate)).map_err(|e| InfernixError::BackendError(e))?;
        let logits_buf = ctx.alloc_f32(vocab).map_err(|e| InfernixError::BackendError(e))?;
        let q_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        let k_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let v_buf = ctx.alloc_f32(kv_dim).map_err(|e| InfernixError::BackendError(e))?;
        let gate_buf = ctx.alloc_f32(max_intermediate).map_err(|e| InfernixError::BackendError(e))?;
        let up_buf = ctx.alloc_f32(max_intermediate).map_err(|e| InfernixError::BackendError(e))?;
        let q_dim_alloc = num_heads * head_dim;
        let kv_dim_alloc = num_kv_heads * head_dim;
        let qkv_buf = ctx.alloc_f32(q_dim_alloc + 2 * kv_dim_alloc).map_err(|e| InfernixError::BackendError(e))?;
        let pos_buf = ctx.alloc_i32(1).map_err(|e| InfernixError::BackendError(e))?;
        // MoE buffers — allocated even for dense models (small cost, avoids branches)
        let router_logits_buf = ctx.alloc_f32(num_experts.max(1)).map_err(|e| InfernixError::BackendError(e))?;
        let moe_accum_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;
        // Pre-zeroed buffer for MoE accumulator reset — avoids host alloc + H2D every layer
        let moe_zeros_buf = ctx.alloc_f32(hidden_dim).map_err(|e| InfernixError::BackendError(e))?;

        // GPU-side KV cache — one [max_seq_len * kv_dim] buffer per layer per (K, V).
        // Layout matches flash_attn_decode_f32 expectations: [seq_pos, kv_dim] contiguous.
        let max_seq_len = gguf.context_length().max(4096);
        let cache_per_layer = max_seq_len * kv_dim;
        let mut k_cache = Vec::with_capacity(num_layers);
        let mut v_cache = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
            v_cache.push(ctx.alloc_f32(cache_per_layer).map_err(|e| InfernixError::BackendError(e))?);
        }

        // Parallel streams disabled — create_stream uses transmute which causes
        // segfault on drop (num_streams counter not incremented).
        // TODO: Use cudarc's proper new_stream() when available.
        let stream_q = ctx.stream.clone();
        let stream_k = ctx.stream.clone();
        let stream_v = ctx.stream.clone();
        let stream_gate = ctx.stream.clone();
        let stream_up = ctx.stream.clone();

        let argmax_out_buf = ctx.alloc_i32(1)
            .map_err(|e| InfernixError::BackendError(e))?;

        // Create a blocking stream for CUDA graph capture.
        // The default stream (0) and cudarc's non-blocking streams can't be captured.
        let mut raw_stream: *mut core::ffi::c_void = std::ptr::null_mut();
        unsafe {
            if let Err(e) = infernix_tensor::cuda::cuda_graph_sys::stream_create(&mut raw_stream) {
                eprintln!("WARNING: Could not create graph capture stream: {} (CUDA graphs disabled)", e);
            }
        }
        let graph_stream = GraphStreamHandle(raw_stream);

        Ok(Self { ctx, embed_tokens, lm_head, norm, layers, hidden_buf, scratch, logits_buf, q_buf, k_buf, v_buf, gate_buf, up_buf, qkv_buf, pos_buf, router_logits_buf, moe_accum_buf, moe_zeros_buf, argmax_out_buf, cuda_graph: None, graph_stream, has_moe_layers: is_moe, k_cache, v_cache, kv_dim, max_seq_len, spec, total_tokens: 0, total_time_ms: 0.0, flags: EngineFlags::default(), debug: false, stream_q, stream_k, stream_v, stream_gate, stream_up })
    }

    fn load_weight_2d(gguf: &GgufReader, name: &str) -> Result<(Vec<f32>, usize, usize)> {
        let data = gguf.load_tensor_f32(name)?;
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        let (rows, cols) = if shape.len() >= 2 { (shape[0], shape[1]) } else { (1, data.len()) };
        Ok((data, rows, cols))
    }

    fn load_weight_raw(gguf: &GgufReader, name: &str) -> Result<(Vec<u8>, usize, usize)> {
        let bytes = gguf.tensor_bytes(name)?;
        let shape = gguf.tensors.get(name).map(|t| t.shape.clone()).unwrap_or_default();
        // GGML convention: ne0 = innermost dim (input), ne1 = outer dim (output)
        // GEMV kernel: output[row] = sum(input[col] * weight[row * cols + col])
        // So rows = ne1 (output dim), cols = ne0 (input dim)
        let (rows, cols) = if shape.len() >= 2 { (shape[1], shape[0]) } else { (1, bytes.len()) };
        Ok((bytes.to_vec(), rows, cols))
    }

    /// Load Q4_K weight as raw bytes and compute block count.
    /// Q4_K: 256 weights per block, 144 bytes per block.
    fn load_weight_q4k(gguf: &GgufReader, name: &str) -> Result<(Vec<u8>, usize, usize, usize)> {
        let (bytes, rows, cols) = Self::load_weight_raw(gguf, name)?;
        let n_elements = rows * cols;
        let blocks = n_elements / 256;  // Q4_K block size = 256 weights
        Ok((bytes, rows, cols, blocks))
    }

    /// Load quantized weight with format auto-detection.
    /// For formats with non-compatible column dimensions, dequantize to f32 on CPU.
    fn load_weight_quantized(gguf: &GgufReader, name: &str) -> Result<(Vec<u8>, usize, usize, usize, FfnFormat)> {
        let fmt = Self::detect_ffn_format(gguf, name);
        let (bytes, rows, cols) = Self::load_weight_raw(gguf, name)?;
        let n_elements = rows * cols;
        let wpb = Self::weights_per_block(fmt);
        let blocks = if wpb > 0 { n_elements / wpb } else { 1 };

        // Check if cols is compatible with kernel requirements.
        // K-quant formats (Q4_K, Q5_K, Q6_K, Q2_K, Q3_K) use flat block layout
        // where row_data_base = row * num_blocks * block_bytes. This requires
        // cols to be a multiple of 256 (block_size) so each row starts at a block boundary.
        // Check compatibility with the dimension convention:
        // rows = output dim (shape[1]), cols = input dim (shape[0])
        // K-quant needs cols % 256 == 0; Q5_0/Q8_0 need cols % 32 == 0
        // Q6_K kernel has known issues — force dequant to f32 for now
        let compatible = match fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K |
            FfnFormat::Q2_K | FfnFormat::Q3_K => cols % 256 == 0,
            FfnFormat::Q6_K => false, // Q6_K/Q5_0 kernel slower than F32 float4 for 4864-row matrices
            FfnFormat::Q8_0 => cols % 32 == 0,
            FfnFormat::Q5_0 => cols % 32 == 0,
            FfnFormat::F32 => true,
            // BUG FIX: Q4_0/Q4_1/Q5_1 have no dedicated kernel — must dequantize to f32.
            // Without this, raw quantized bytes get passed to gemv_f32 as float*, producing garbage.
            FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 => false,
        };

        if !compatible {
            // Re-quantize to Q5_0 on CPU (one-time cost at load).
            // Q5_0 is 0.6875 B/w vs F32 at 4.0 B/w — saves 5.8x bandwidth at runtime.
            // Q5_0 kernel has register-only Q8 + float4 vectorized loads — fast for any dim.
            let f32_data = Self::dequantize_to_f32(&bytes, n_elements, fmt);
            let q50_data = Self::quantize_f32_to_q5_0(&f32_data);
            let q50_blocks = n_elements / 32;
            eprintln!("    {}x{} {:?}→Q5_0 re-quantized ({} bytes → {} bytes, {:.1}x smaller)",
                rows, cols, fmt, bytes.len(), q50_data.len(), bytes.len() as f32 / q50_data.len() as f32);
            Ok((q50_data, rows, cols, q50_blocks, FfnFormat::Q5_0))
        } else {
            Ok((bytes, rows, cols, blocks, fmt))
        }
    }

    /// Dequantize quantized weight data to f32 on CPU.
    fn dequantize_to_f32(data: &[u8], n_elements: usize, fmt: FfnFormat) -> Vec<f32> {
        match fmt {
            FfnFormat::Q8_0 => {
                let block_size = 32;
                let n_blocks = n_elements / block_size;
                let mut out = Vec::with_capacity(n_elements);
                for b in 0..n_blocks {
                    let off = b * 34;
                    let d = f16_to_f32_cpu(u16::from_le_bytes([data[off], data[off+1]]));
                    for i in 0..32 {
                        let q = data[off + 2 + i] as i8;
                        out.push(d * q as f32);
                    }
                }
                out
            },
            FfnFormat::Q5_0 => {
                let block_size = 32;
                let n_blocks = n_elements / block_size;
                let mut out = Vec::with_capacity(n_elements);
                for b in 0..n_blocks {
                    let off = b * 22;
                    let d = f16_to_f32_cpu(u16::from_le_bytes([data[off], data[off+1]]));
                    let qh = &data[off+2..off+6];
                    let qs = &data[off+6..off+22];
                    for i in 0..32 {
                        let q4 = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                        let hi = ((qh[i/8] >> (i%8)) & 1) as u32;
                        let q = (q4 as u32 | (hi << 4)) as f32 - 16.0;
                        out.push(d * q);
                    }
                }
                out
            },
            FfnFormat::Q6_K => {
                let block_size = 256;
                let n_blocks = n_elements / block_size;
                let mut out = Vec::with_capacity(n_elements);
                for b in 0..n_blocks {
                    let off = b * 210;
                    let ql = &data[off..off+128];     // low 4 bits
                    let qh = &data[off+128..off+192];  // high 2 bits
                    let scales = &data[off+192..off+204]; // 12 scales (i8)
                    let d = f16_to_f32_cpu(u16::from_le_bytes([data[off+204], data[off+205]]));
                    let dmin = f16_to_f32_cpu(u16::from_le_bytes([data[off+206], data[off+207]]));
                    for i in 0..256 {
                        let is = i / 32;  // scale index (0-7)
                        let ip = (i % 64) / 32;  // which half of ql
                        let ib = i % 32;  // position within half
                        let sc = scales[is] as f32;
                        let lo = ((ql[i/2] >> ((i%2)*4)) & 0x0F) as u32;
                        let hi = ((qh[i/4] >> ((i%4)*2)) & 0x03) as u32;
                        let q = (lo | (hi << 4)) as f32 - 32.0;
                        out.push(d * sc * q);
                    }
                }
                out
            },
            FfnFormat::Q4_K => {
                // Q4_K: 144 bytes/block, 256 weights/block
                // Layout: [d:u16, dmin:u16, scales:12bytes, qs:128bytes]
                // 12 scale bytes encode 8 scale + 8 min values via get_scale_min_k4
                // 8 groups of 32 weights each
                let block_size = 256;
                let n_blocks = n_elements / block_size;
                let mut out = Vec::with_capacity(n_elements);
                for b in 0..n_blocks {
                    let off = b * 144;
                    let d = f16_to_f32_cpu(u16::from_le_bytes([data[off], data[off+1]]));
                    let dmin = f16_to_f32_cpu(u16::from_le_bytes([data[off+2], data[off+3]]));
                    let scales = &data[off+4..off+16]; // 12 bytes
                    let qs = &data[off+16..off+144];   // 128 bytes = 256 4-bit weights
                    // Extract 8 scale + 8 min values using get_scale_min_k4 logic
                    let mut sc = [0u8; 8];
                    let mut mn = [0u8; 8];
                    for j in 0..8 {
                        if j < 4 {
                            sc[j] = scales[j] & 63;
                            mn[j] = scales[j + 4] & 63;
                        } else {
                            sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
                            mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                        }
                    }
                    for i in 0..256 {
                        let ig = i / 32;  // group index 0-7
                        let lo = (qs[i/2] >> ((i%2)*4)) & 0x0F;
                        out.push(d * sc[ig] as f32 * lo as f32 - dmin * mn[ig] as f32);
                    }
                }
                out
            },
            _ => {
                // For other formats, just return zeros (shouldn't reach here)
                vec![0.0f32; n_elements]
            }
        }
    }

    /// Quantize f32 weights to Q5_0 format (22 bytes per 32 weights = 0.6875 B/w).
    /// Q5_0 block layout: [f16 d, 4 bytes qh, 16 bytes qs] = 22 bytes.
    fn quantize_f32_to_q5_0(data: &[f32]) -> Vec<u8> {
        let n = data.len();
        let n_blocks = n / 32;
        let mut out = vec![0u8; n_blocks * 22];
        for b in 0..n_blocks {
            let base = b * 32;
            let off = b * 22;
            // Find absmax
            let mut amax = 0.0f32;
            for i in 0..32 {
                let v = data[base + i].abs();
                if v > amax { amax = v; }
            }
            let d = amax / 15.0f32; // Q5_0 range is [-15, 15] (5-bit centered at -16)
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            // Store d as f16
            let d_bytes = f32_to_f16_bits(d);
            out[off] = d_bytes[0];
            out[off + 1] = d_bytes[1];
            // Quantize 32 weights
            let mut qh = [0u8; 4];
            let mut qs = [0u8; 16];
            for i in 0..32 {
                let q = ((data[base + i] * id).round() as i32 + 16).clamp(0, 31) as u32;
                // q is 5-bit: bit[4] goes into qh, bits[3:0] go into qs
                let lo = (q & 0x0F) as u8;
                let hi = ((q >> 4) & 1) as u8;
                qs[i / 2] |= lo << ((i % 2) * 4);
                qh[i / 8] |= hi << (i % 8);
            }
            out[off + 2..off + 6].copy_from_slice(&qh);
            out[off + 6..off + 22].copy_from_slice(&qs);
        }
        out
    }

    /// Detect FFN quantization format from GGUF tensor dtype.
    /// IQ types and unsupported formats fall back to F32 (dequantized at load time).
    fn detect_ffn_format(gguf: &GgufReader, name: &str) -> FfnFormat {
        use infernix_core::DType;
        match gguf.tensors.get(name).map(|t| t.dtype) {
            Some(DType::Q4_K) | Some(DType::Q4_K_M) | Some(DType::Q4_K_S) => FfnFormat::Q4_K,
            Some(DType::Q5_K) => FfnFormat::Q5_K,
            Some(DType::Q6_K) => FfnFormat::Q6_K,
            Some(DType::Q2_K) => FfnFormat::Q2_K,
            Some(DType::Q3_K) => FfnFormat::Q3_K,
            Some(DType::Q8_0) => FfnFormat::Q8_0,
            Some(DType::Q4_0) => FfnFormat::Q4_0,
            Some(DType::Q4_1) => FfnFormat::Q4_1,
            Some(DType::Q5_0) => FfnFormat::Q5_0,
            Some(DType::Q5_1) => FfnFormat::Q5_1,
            // IQ types and other unsupported formats: dequantize to f32 at load time
            _ => FfnFormat::F32,
        }
    }

    /// Number of weights per block for each format.
    fn weights_per_block(fmt: FfnFormat) -> usize {
        match fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q6_K |
            FfnFormat::Q2_K | FfnFormat::Q3_K => 256,
            FfnFormat::Q8_0 | FfnFormat::Q4_0 | FfnFormat::Q4_1 |
            FfnFormat::Q5_0 | FfnFormat::Q5_1 => 32,
            FfnFormat::F32 => 1,
        }
    }

    /// Set engine flags (call before inference to control optimization behavior).
    pub fn set_flags(&mut self, flags: EngineFlags) {
        self.flags = flags;
    }

    /// Forward pass for all tokens — returns logits for the last token.
    pub fn forward_gpu(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let hidden = self.gpu_embedding(tokens[0], self.spec.hidden_size)?;
        self.forward(&hidden, tokens.len() - 1)?;
        // device_to_host calls clone_dtoh which syncs — this is the single sync point
        self.ctx.device_to_host(&self.logits_buf)
            .map_err(|e| InfernixError::BackendError(e))
    }

    /// Generate tokens — prefill + autoregressive decode.
    pub fn generate(&mut self, tokens: &[u32], max_new_tokens: usize) -> Result<Vec<u32>> {
        let start = std::time::Instant::now();
        let hidden_dim = self.spec.hidden_size;
        let mut all_tokens = tokens.to_vec();

        // Prefill: process all input tokens
        for (i, &tok) in tokens.iter().enumerate() {
            let hidden = self.gpu_embedding(tok, hidden_dim)?;
            self.forward(&hidden, i)?;
        }

        // First token from prefill logits
        let first = self.gpu_argmax()?;
        all_tokens.push(first);
        self.total_tokens += 1;
        if first == 2 { self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0; return Ok(all_tokens); }

        // Decode: embed + forward + argmax for each new token
        for pos in tokens.len()..tokens.len() + max_new_tokens {
            let hidden = self.gpu_embedding(*all_tokens.last().unwrap(), hidden_dim)?;
            self.forward(&hidden, pos)?;
            let next_token = self.gpu_argmax()?;
            all_tokens.push(next_token);
            self.total_tokens += 1;
            if next_token == 2 { break; } // EOS
        }

        self.total_time_ms += start.elapsed().as_secs_f64() * 1000.0;
        Ok(all_tokens)
    }

    /// Forward pass — zero allocation in hot path, fully async on GPU stream.
    /// All buffers are pre-allocated. RoPE reads pos from GPU memory.
    /// After each forward pass, K/V are stored in the GPU KV cache at position `pos`.
    /// Attention attends to all cached tokens 0..=pos (kv_len = pos + 1).
    pub fn forward(&mut self, input: &CudaSlice<f32>, pos: usize) -> Result<()> {
        // Upload pos to GPU memory (always needed, outside graph capture)
        let pos_host = [pos as i32];
        self.ctx.memcpy_htod_i32(&pos_host, &mut self.pos_buf)
            .map_err(|e| InfernixError::BackendError(e))?;

        // Copy input to hidden_buf
        self.ctx.stream.memcpy_dtod(input, &mut self.hidden_buf)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;

        // CUDA graph capture/replay for decode phase.
        // Default stream (0) can't be captured — must use a non-default stream.
        // Temporarily swap self.ctx.stream during capture, then swap back.
        if self.has_moe_layers {
            // MoE has D2H sync (router download) — can't be captured
            set_graph_capture_mode(true);
            self.run_forward_inner(pos)?;
            set_graph_capture_mode(false);
        } else if let Some(ref graph) = self.cuda_graph {
            // Replay captured graph — pos_buf already updated above
            let stream = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
            graph.replay(stream)
                .map_err(|e| InfernixError::BackendError(format!("graph replay: {}", e)))?;
        } else if pos >= 2 {
            // Swap to non-default stream for graph capture
            let capture_stream = self.ctx.new_blocking_stream()
                .map_err(|e| InfernixError::BackendError(format!("capture stream: {}", e)))?;
            let default_stream = std::mem::replace(&mut self.ctx.stream, capture_stream);
            let stream_handle = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);

            set_graph_capture_mode(true);
            let self_ptr = self as *mut Self;
            let graph = CudaGraph::capture(stream_handle, || {
                let slf = unsafe { &mut *self_ptr };
                let _ = slf.run_forward_inner_graph();
            }).map_err(|e| InfernixError::BackendError(format!("graph capture: {}", e)))?;
            set_graph_capture_mode(false);

            // Restore default stream — future replays happen on default stream
            self.ctx.stream = default_stream;
            let replay_stream = infernix_tensor::cuda::raw_stream_handle(&self.ctx.stream);
            // Replay the just-captured graph for this token on default stream
            graph.replay(replay_stream)
                .map_err(|e| InfernixError::BackendError(format!("graph replay: {}", e)))?;
            self.cuda_graph = Some(graph);
        } else {
            // pos=0,1: normal path (not enough state for stable graph capture)
            set_graph_capture_mode(true);
            self.run_forward_inner(pos)?;
            set_graph_capture_mode(false);
        }

        Ok(())
    }

    /// Synchronize the GPU stream — forces all queued kernels to complete.
    /// Used for benchmarking to separate kernel queuing time from GPU execution time.
    pub fn sync_gpu(&self) -> Result<()> {
        self.ctx.sync()
            .map_err(|e| InfernixError::BackendError(e))
    }

    /// Inner forward pass — fused kernel launches.
    ///
    /// Kernel fusion strategy (per layer, dense FFN):
    ///   Before: ~18 launches (3 QKV streams + syncs + norms + RoPE + cache + attn + FFN)
    ///   After:  ~10 launches
    ///
    /// Fusions applied:
    ///   1. Fused QKV GEMV — 1 launch replaces 3 separate Q/K/V projections + 3 stream syncs
    ///   2. Fused residual+RMSNorm — 1 launch replaces separate add + norm (2 → 1)
    ///   3. Persistent FFN SwiGLU — 1 launch replaces gate+up+silu+mul+down+residual (6 → 1)
    ///   4. Fused SiLU+mul single kernel — for MoE expert path (2 → 1 per expert)
    fn run_forward_inner(&mut self, pos: usize) -> Result<()> {
        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let q_ptr = &mut self.q_buf as *mut CudaSlice<f32>;
        let k_ptr = &mut self.k_buf as *mut CudaSlice<f32>;
        let v_ptr = &mut self.v_buf as *mut CudaSlice<f32>;
        let gate_ptr = &mut self.gate_buf as *mut CudaSlice<f32>;
        let router_logits_ptr = &mut self.router_logits_buf as *mut CudaSlice<f32>;
        let moe_accum_ptr = &mut self.moe_accum_buf as *mut CudaSlice<f32>;
        // Raw pointers to KV cache Vecs — avoids borrow conflict with &self.layers
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;

        let kv_dim = self.kv_dim;
        let cache_offset = pos * kv_dim;  // byte offset into cache for this position
        let kv_len = pos + 1;             // attend to all cached positions 0..=pos
        let hidden_dim = self.spec.hidden_size;
        let head_dim = self.spec.head_dim;
        let q_dim = self.spec.num_heads * head_dim;
        let kv_dim_proj = self.spec.num_kv_heads * head_dim;

        // Debug: timing via CUDA sync at key boundaries
        let debug = self.debug;
        let t_fwd_start = if debug { Some(std::time::Instant::now()) } else { None };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Breadcrumb: track entry to each layer
            if pos > 0 && layer_idx == 0 {
                eprintln!("  [BC] Layer {} pos={} kv_len={} cache_off={}", layer_idx, pos, kv_len, cache_offset);
            }
            unsafe {
                let hidden = &mut *hidden_ptr;
                let scratch = &mut *scratch_ptr;
                let q = &mut *q_ptr;
                let k = &mut *k_ptr;
                let v = &mut *v_ptr;
                let gate = &mut *gate_ptr;

                // ═══════════════════════════════════════════════════════════
                // ATTENTION BLOCK
                // ═══════════════════════════════════════════════════════════

                // [1] Pre-norm: scratch = RMSNorm(hidden)
                self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;

                // [2] QKV projections — format-aware quantized GEMV
                if debug && layer_idx == 0 {
                    eprintln!("  [DBG] L{} Q: {:?} {}x{} blocks={}", layer_idx, layer.q_fmt, layer.q_rows, layer.q_cols, layer.q_blocks);
                    eprintln!("  [DBG] L{} K: {:?} {}x{} blocks={}", layer_idx, layer.k_fmt, layer.k_rows, layer.k_cols, layer.k_blocks);
                    eprintln!("  [DBG] L{} V: {:?} {}x{} blocks={}", layer_idx, layer.v_fmt, layer.v_rows, layer.v_cols, layer.v_blocks);
                    eprintln!("  [DBG] L{} O: {:?} {}x{} blocks={}", layer_idx, layer.o_fmt, layer.o_rows, layer.o_cols, layer.o_blocks);
                    eprintln!("  [DBG] L{} gate: {:?} {}x{} blocks={}", layer_idx, layer.gate_fmt, layer.gate_rows, layer.gate_cols, layer.gate_blocks);
                    eprintln!("  [DBG] L{} up: {:?} {}x{} blocks={}", layer_idx, layer.up_fmt, layer.up_rows, layer.up_cols, layer.up_blocks);
                    eprintln!("  [DBG] L{} down: {:?} {}x{} blocks={}", layer_idx, layer.down_fmt, layer.down_rows, layer.down_cols, layer.down_blocks);
                }
                self.gpu_gemv_quantized_into(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                self.gpu_gemv_quantized_into(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                self.gpu_gemv_quantized_into(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;

                // [3-4] RoPE on Q and K (in-place)
                self.gpu_rope_inplace(q, &self.pos_buf, self.spec.num_heads, head_dim)?;
                self.gpu_rope_inplace(k, &self.pos_buf, self.spec.num_kv_heads, head_dim)?;

                // [5-6] Store K and V into per-layer GPU KV cache at position `pos`
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                self.gpu_store_to_cache(&mut k_cache[layer_idx], k, cache_offset, kv_dim)?;
                self.gpu_store_to_cache(&mut v_cache[layer_idx], v, cache_offset, kv_dim)?;

                // [7] Decode-optimized attention over full KV cache
                self.gpu_attention_decode_into(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, kv_len)?;

                // [8] O-projection: scratch → Q buffer (reuse)
                self.gpu_gemv_quantized_into(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;

                // DEBUG: sync after attention block for layer 0
                if debug && layer_idx == 0 {
                    self.ctx.sync().ok();
                    let t = t_fwd_start.unwrap().elapsed().as_secs_f64() * 1000.0;
                    eprintln!("  [DBG] L0 attention total: {:.3}ms", t);
                }

                // ═══════════════════════════════════════════════════════════
                // FFN BLOCK
                // ═══════════════════════════════════════════════════════════

                // [9] Fused residual add + FFN RMSNorm — 1 launch replaces 2.
                self.gpu_fused_residual_rmsnorm_into(hidden, q, &layer.ffn_norm, scratch)?;

                if layer.is_moe {
                    // ─── MoE FFN: router → top-k → per-expert FFN → weighted sum ───
                    let moe_accum = &mut *moe_accum_ptr;
                    let router_logits = &mut *router_logits_ptr;

                    // Router logits = scratch @ router_weights (GEMV: hidden → num_experts)
                    self.gpu_gemv_f32_into(scratch, &layer.router_weights, router_logits,
                                           layer.moe_num_experts, hidden_dim)?;

                    // Softmax on GPU, download to CPU for top-k selection
                    self.gpu_softmax_into(router_logits, layer.moe_num_experts)?;
                    let router_host = self.ctx.device_to_host(router_logits)
                        .map_err(|e| InfernixError::BackendError(format!("router download: {}", e)))?;

                    // CPU top-k selection (small: typically 64 values, <1us)
                    let k_active = layer.moe_num_active;
                    let mut indexed: Vec<(usize, f32)> = router_host.iter()
                        .enumerate()
                        .map(|(i, &w)| (i, w))
                        .collect();
                    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let num_select = k_active.min(indexed.len());
                    let active_experts: Vec<usize> = indexed[..num_select]
                        .iter().map(|(i, _)| *i).collect();
                    let active_weights: Vec<f32> = indexed[..num_select]
                        .iter().map(|(_, w)| *w).collect();

                    // Zero the accumulator — D2D copy from pre-zeroed buffer
                    {
                        let moe_zeros = &*(&self.moe_zeros_buf as *const CudaSlice<f32>);
                        self.ctx.stream.memcpy_dtod(moe_zeros, moe_accum)
                            .map_err(|e| InfernixError::BackendError(format!("zero accum: {}", e)))?;
                    }

                    let moe_inter = layer.moe_intermediate_dim;

                    for (sel_idx, &expert_id) in active_experts.iter().enumerate() {
                        // Gate projection
                        self.gpu_gemv_f32_into(scratch, &layer.expert_gate_proj[expert_id],
                                               gate, moe_inter, hidden_dim)?;
                        // Up projection → k_buf (reuse)
                        self.gpu_gemv_f32_into(scratch, &layer.expert_up_proj[expert_id],
                                               k, moe_inter, hidden_dim)?;

                        // Fused SiLU+mul — 1 launch instead of 2 (silu then mul)
                        {
                            let gate_out = gate as *mut CudaSlice<f32>;
                            let gate_in = gate as *const CudaSlice<f32>;
                            self.gpu_fused_silu_mul_single(&*gate_in, k, &mut *gate_out)?;
                        }

                        // Down projection
                        self.gpu_gemv_f32_into(gate, &layer.expert_down_proj[expert_id],
                                               scratch, hidden_dim, moe_inter)?;

                        // Accumulate weighted output
                        self.gpu_scaled_add_into(moe_accum, scratch, active_weights[sel_idx])?;
                    }

                    // Residual: hidden += moe_accum
                    let h_out_moe = hidden as *mut CudaSlice<f32>;
                    let h_in_moe = hidden as *const CudaSlice<f32>;
                    self.gpu_add_into_raw(&mut *h_out_moe, moe_accum, &*h_in_moe)?;
                } else {
                    // [10] Dense FFN SwiGLU — try fused gate+up (1 launch instead of 3)
                    let can_fuse = layer.gate_fmt == layer.up_fmt
                        && layer.gate_rows == layer.up_rows
                        && layer.gate_cols == layer.up_cols
                        && layer.gate_blocks == layer.up_blocks
                        && matches!(layer.gate_fmt, FfnFormat::Q5_0 | FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K);
                    if can_fuse {
                        self.gpu_gemv_fused_gate_up(
                            scratch, &layer.gate_proj, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt,
                            &layer.up_proj, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt,
                            gate,
                        )?;
                    } else {
                        self.gpu_gemv_quantized_into(scratch, &layer.gate_proj, gate, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt)?;
                        {
                            let up_ptr = &mut self.up_buf as *mut CudaSlice<f32>;
                            self.gpu_gemv_quantized_into(scratch, &layer.up_proj, &mut *up_ptr, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt)?;
                        }
                        // In-place SiLU+mul (gate = silu(gate) * up) — use raw pointers to avoid borrow conflict
                        {
                            let gate_ptr = gate as *mut CudaSlice<f32>;
                            let gate_const = gate as *const CudaSlice<f32>;
                            self.gpu_fused_silu_mul_raw(&*gate_const, &self.up_buf, &mut *gate_ptr)?;
                        }
                    }
                    self.gpu_gemv_quantized_into(gate, &layer.down_proj, scratch, layer.down_rows, layer.down_cols, layer.down_blocks, layer.down_fmt)?;
                    // Residual add: hidden += scratch
                    {
                        let h_ptr = hidden as *mut CudaSlice<f32>;
                        self.gpu_add_into_raw(&mut *h_ptr, scratch, &*h_ptr)?;
                    }
                }
            }
            // DEBUG: sync after each layer to measure per-layer time
            if debug && layer_idx == 0 {
                self.ctx.sync().ok();
                let t = t_fwd_start.unwrap().elapsed().as_secs_f64() * 1000.0;
                eprintln!("  [DBG] L0 total (attn+ffn): {:.3}ms", t);
            }
        }

        // Final norm + LM head projection
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            let logits = &mut *logits_ptr;
            self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            if self.debug {
                eprintln!("  [DBG] LM head: {}x{} f32 GEMV (grid={}, block=256)",
                    self.spec.vocab_size, self.spec.hidden_size, self.spec.vocab_size);
            }
            self.gpu_gemv_f32_into(scratch, &self.lm_head, logits, self.spec.vocab_size, self.spec.hidden_size)?;
        }

        if debug {
            self.ctx.sync().ok();
            let t = t_fwd_start.unwrap().elapsed().as_secs_f64() * 1000.0;
            eprintln!("  [DBG] Full forward (all 24 layers + LM head): {:.3}ms", t);
        }

        Ok(())
    }

    /// Graph-compatible forward pass — reads pos/kv_len from pos_buf device memory.
    /// Identical to run_forward_inner but uses graph-compatible kernel variants
    /// for store_to_cache and attention_decode so the graph can be replayed with
    /// different pos values without re-capture.
    fn run_forward_inner_graph(&mut self) -> Result<()> {
        let hidden_ptr = &mut self.hidden_buf as *mut CudaSlice<f32>;
        let scratch_ptr = &mut self.scratch as *mut CudaSlice<f32>;
        let logits_ptr = &mut self.logits_buf as *mut CudaSlice<f32>;
        let q_ptr = &mut self.q_buf as *mut CudaSlice<f32>;
        let k_ptr = &mut self.k_buf as *mut CudaSlice<f32>;
        let v_ptr = &mut self.v_buf as *mut CudaSlice<f32>;
        let gate_ptr = &mut self.gate_buf as *mut CudaSlice<f32>;
        let k_cache_ptr = &mut self.k_cache as *mut Vec<CudaSlice<f32>>;
        let v_cache_ptr = &mut self.v_cache as *mut Vec<CudaSlice<f32>>;
        let kv_dim = self.kv_dim;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            unsafe {
                let hidden = &mut *hidden_ptr;
                let scratch = &mut *scratch_ptr;
                let q = &mut *q_ptr;
                let k = &mut *k_ptr;
                let v = &mut *v_ptr;
                let gate = &mut *gate_ptr;

                // [1] Pre-norm
                self.gpu_rms_norm_into(hidden, &layer.attn_norm, scratch)?;

                // [2] QKV projections
                self.gpu_gemv_quantized_into(scratch, &layer.q_proj, q, layer.q_rows, layer.q_cols, layer.q_blocks, layer.q_fmt)?;
                self.gpu_gemv_quantized_into(scratch, &layer.k_proj, k, layer.k_rows, layer.k_cols, layer.k_blocks, layer.k_fmt)?;
                self.gpu_gemv_quantized_into(scratch, &layer.v_proj, v, layer.v_rows, layer.v_cols, layer.v_blocks, layer.v_fmt)?;

                // [3] RoPE on Q (in-place, graph-compatible)
                self.gpu_rope_inplace(q, &self.pos_buf, self.spec.num_heads, self.spec.head_dim)?;

                // [4-5] Fused RoPE(K) + store K to cache — 1 launch instead of 2
                let k_cache = &mut *k_cache_ptr;
                let v_cache = &mut *v_cache_ptr;
                self.gpu_rope_and_store_cache_graph(&mut k_cache[layer_idx], k, &self.pos_buf, self.spec.num_kv_heads, kv_dim)?;

                // [6] Store V to cache (no RoPE on V)
                self.gpu_store_to_cache_graph(&mut v_cache[layer_idx], v, &self.pos_buf, kv_dim)?;

                // [7] Attention decode — GRAPH-COMPATIBLE (reads kv_len from pos_buf)
                self.gpu_attention_decode_graph(q, &k_cache[layer_idx], &v_cache[layer_idx], scratch, &self.pos_buf)?;

                // [8] O-projection
                self.gpu_gemv_quantized_into(scratch, &layer.o_proj, q, layer.o_rows, layer.o_cols, layer.o_blocks, layer.o_fmt)?;

                // [9] Fused residual + FFN norm
                self.gpu_fused_residual_rmsnorm_into(hidden, q, &layer.ffn_norm, scratch)?;

                // Dense FFN — try fused gate+up (1 launch instead of 3)
                let can_fuse = layer.gate_fmt == layer.up_fmt
                    && layer.gate_rows == layer.up_rows
                    && layer.gate_cols == layer.up_cols
                    && layer.gate_blocks == layer.up_blocks
                    && matches!(layer.gate_fmt, FfnFormat::Q5_0 | FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K);
                if can_fuse {
                    self.gpu_gemv_fused_gate_up(
                        scratch, &layer.gate_proj, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt,
                        &layer.up_proj, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt,
                        gate,
                    )?;
                } else {
                    self.gpu_gemv_quantized_into(scratch, &layer.gate_proj, gate, layer.gate_rows, layer.gate_cols, layer.gate_blocks, layer.gate_fmt)?;
                    {
                        let up_ptr = &mut self.up_buf as *mut CudaSlice<f32>;
                        self.gpu_gemv_quantized_into(scratch, &layer.up_proj, &mut *up_ptr, layer.up_rows, layer.up_cols, layer.up_blocks, layer.up_fmt)?;
                    }
                    {
                        let gate_ptr2 = gate as *mut CudaSlice<f32>;
                        let gate_const = gate as *const CudaSlice<f32>;
                        self.gpu_fused_silu_mul_raw(&*gate_const, &self.up_buf, &mut *gate_ptr2)?;
                    }
                }
                self.gpu_gemv_quantized_into(gate, &layer.down_proj, scratch, layer.down_rows, layer.down_cols, layer.down_blocks, layer.down_fmt)?;
                {
                    let h_ptr = hidden as *mut CudaSlice<f32>;
                    self.gpu_add_into_raw(&mut *h_ptr, scratch, &*h_ptr)?;
                }
            }
        }

        // Final norm + LM head
        unsafe {
            let hidden = &mut *hidden_ptr;
            let scratch = &mut *scratch_ptr;
            let logits = &mut *logits_ptr;
            self.gpu_rms_norm_into(hidden, &self.norm, scratch)?;
            self.gpu_gemv_f32_into(scratch, &self.lm_head, logits, self.spec.vocab_size, self.spec.hidden_size)?;
        }
        Ok(())
    }

    // DISABLED: Graph-compatible fused forward pass — uses fused kernels + graph-compatible
    // ═══════════════════════════════════════════════════════════
    // GPU Operations — CUDA kernel launches (no CPU roundtrips!)
    // ═══════════════════════════════════════════════════════════

    /// GPU-side embedding lookup — copies one row from embedding table to hidden_buf.
    /// No CPU download! Uses cudaMemcpyAsync (D2D copy, ~3.5 KB, <1µs).
    pub fn gpu_embedding(&self, token: u32, hidden_size: usize) -> Result<CudaSlice<f32>> {
        // Allocate a small output buffer for the embedding
        let mut out = self.ctx.alloc_f32(hidden_size)
            .map_err(|e| InfernixError::BackendError(e))?;
        // Use the embedding kernel to copy the row on GPU
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("copy_embedding")
            .map_err(|e| InfernixError::BackendError(format!("copy_embedding: {}", e)))?;
        let cfg = LaunchConfig {
            grid_dim: ((hidden_size as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut out)
                .arg(&self.embed_tokens)
                .arg(&(token as i32))
                .arg(&(hidden_size as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("copy_embedding launch: {}", e)))?;
        Ok(out)
    }

    /// GPU-side argmax — finds the index of the max value in the logits buffer.
    /// Uses a single-block kernel with warp + shared memory reduction.
    /// Downloads only 1 i32 instead of 151K f32 values.
    pub fn gpu_argmax(&mut self) -> Result<u32> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_quant"))
            .ok_or_else(|| InfernixError::BackendError("gemv_f32_base/gemv_quant module not loaded".into()))?;
        let func = module.load_function("argmax_f32")
            .map_err(|e| InfernixError::BackendError(format!("argmax_f32 function: {}", e)))?;

        let vocab = self.spec.vocab_size;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&self.logits_buf)
                .arg(&mut self.argmax_out_buf)
                .arg(&(vocab as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("argmax launch: {}", e)))?;

        let result = self.ctx.stream.clone_dtoh(&self.argmax_out_buf)
            .map_err(|e| InfernixError::BackendError(format!("argmax dtoh: {}", e)))?;
        Ok(result[0] as u32)
    }

    /// RMSNorm on GPU — launches rms_norm_f32 kernel.
    fn gpu_rms_norm(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let len = input.len();
        let hidden = self.spec.hidden_size;
        let n = len / hidden;
        let eps = 1e-5f32;

        let mut output = self.ctx.alloc_f32(len)
            .map_err(|e| InfernixError::BackendError(e))?;

        let module = self.ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm module not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32 function: {}", e)))?;

        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(input)
                .arg(weight)
                .arg(&(n as i32))
                .arg(&(hidden as i32))
                .arg(&eps)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("rms_norm launch: {}", e)))?;

        Ok(output)
    }

    /// f32 GEMV on GPU — for Q/K/V/O projection matrices.
    fn gpu_gemv_f32(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, rows: usize, cols: usize) -> Result<CudaSlice<f32>> {
        let mut output = self.ctx.alloc_f32(rows)
            .map_err(|e| InfernixError::BackendError(e))?;

        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_f32"))
            .ok_or_else(|| InfernixError::BackendError("gemv_f32 module not loaded".into()))?;
        let func = module.load_function("gemv_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32 function: {}", e)))?;

        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(input)
                .arg(weight)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_f32 launch: {}", e)))?;

        Ok(output)
    }

    /// Quantized GEMV on GPU — direct Q4_K multiplication (no dequantization!).
    /// Uses multi-row kernel: 4 rows per block, shared Q8 quantization.
    fn gpu_gemv_quantized(&self, input: &CudaSlice<f32>, data: &CudaSlice<u8>, rows: usize, cols: usize, num_blocks: usize) -> Result<CudaSlice<f32>> {
        let mut output = self.ctx.alloc_f32(rows)
            .map_err(|e| InfernixError::BackendError(e))?;

        let module = self.ctx.get_module("gemv_q4k")
            .ok_or_else(|| InfernixError::BackendError("gemv_q4k module not loaded".into()))?;
        let func = module.load_function("gemv_q4k_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_f32 function: {}", e)))?;

        // Multi-row kernel: 4 rows per block, shared memory for Q8 + block_din + warp_sums
        // NOTE: group_sums was removed from kernel — saves num_blocks*32 bytes smem
        let rows_per_block = 4u32;
        let grid_x = ((rows as u32 + rows_per_block - 1) / rows_per_block).max(1);
        let aligned_cols = ((cols + 3) & !3) as u32;
        let smem_bytes = aligned_cols + num_blocks as u32 * 4 + 128;  // Q8 + block_din + warp_sums

        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(input)
                .arg(data)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(num_blocks as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_q4k launch: {}", e)))?;

        Ok(output)
    }

    /// Format-aware quantized GEMV — dispatches to the correct kernel for each GGUF format.
    /// Supports Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1.
    fn gpu_gemv_quantized_format(
        &self, input: &CudaSlice<f32>, data: &CudaSlice<u8>, output: &mut CudaSlice<f32>,
        rows: usize, cols: usize, num_blocks: usize, fmt: FfnFormat,
    ) -> Result<()> {
        let (module_name, func_name) = match fmt {
            FfnFormat::Q4_K => ("gemv_quant", "gemv_q4k_f32"),
            FfnFormat::Q5_K => ("gemv_quant", "gemv_q5k_f32"),
            FfnFormat::Q6_K => ("gemv_quant", "gemv_q6k_f32"),
            FfnFormat::Q2_K => ("gemv_quant", "gemv_q2k_f32"),
            FfnFormat::Q3_K => ("gemv_quant", "gemv_q3k_f32"),
            FfnFormat::Q8_0 => ("gemv_quant", "gemv_q8_0_f32"),
            FfnFormat::Q4_0 => ("gemv_quant", "gemv_q4_0_f32"),
            FfnFormat::Q4_1 => ("gemv_quant", "gemv_q4_1_f32"),
            FfnFormat::Q5_0 => ("gemv_quant", "gemv_q5_0_f32"),
            FfnFormat::Q5_1 => ("gemv_quant", "gemv_q5_1_f32"),
            FfnFormat::F32 => return Err(InfernixError::BackendError(
                "F32 FFN format not supported in quantized GEMV path".into())),
        };

        let module = self.ctx.get_module(module_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{} module not loaded", module_name)))?;
        let func = module.load_function(func_name)
            .map_err(|e| InfernixError::BackendError(format!("{} function: {}", func_name, e)))?;

        // For Q4_K: use multiple blocks per row (chunks) for full GPU utilization.
        // Each CUDA block has 8 warps; each warp needs one Q4_K block to process.
        // If the row has fewer than 8 Q4_K blocks, chunk to keep all warps busy.
        let chunks_per_row: u32 = if fmt == FfnFormat::Q4_K {
            let num_warps = 8u32; // 256 threads / 32 per warp
            let min_chunks = (num_warps + num_blocks as u32 - 1) / num_blocks as u32;
            // Also target ~96 blocks total for SM utilization across rows
            let target_blocks = 96u32;
            let sm_chunks = ((target_blocks + rows as u32 - 1) / rows as u32).max(1);
            min_chunks.max(sm_chunks)
        } else {
            1
        };

        // Zero output for atomicAdd (Q4_K multi-block path)
        if chunks_per_row > 1 {
            // Reset output to zero before atomic accumulation
            let zeros = vec![0.0f32; rows];
            let zero_buf = self.ctx.host_to_device(&zeros)
                .map_err(|e| InfernixError::BackendError(format!("{}", e)))?;
            self.ctx.stream.memcpy_dtod(&zero_buf, output)
                .map_err(|e| InfernixError::BackendError(format!("zero init: {}", e)))?;
        }

        // Q6_K kernel uses shared memory for pre-quantized Q8 input (cols bytes)
        let smem_bytes = match fmt {
            FfnFormat::Q6_K => ((cols + 255) & !255) as u32, // padded to 256 for shared memory
            _ => 0,
        };

        let cfg = LaunchConfig {
            grid_dim: (rows as u32 * chunks_per_row, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output)
                .arg(input)
                .arg(data)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(num_blocks as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("{} launch: {}", func_name, e)))?;
        Ok(())
    }

    /// Fused gate+up GEMV with inline SiLU*mul — single kernel replaces 3 launches.
    /// Computes: output[row] = SiLU(input · gate_weights[row]) * (input · up_weights[row])
    /// Q8 input quantization is done ONCE and shared across both gate and up dp4a.
    fn gpu_gemv_fused_gate_up(
        &self, input: &CudaSlice<f32>,
        gate_data: &CudaSlice<u8>, gate_rows: usize, gate_cols: usize, gate_blocks: usize, gate_fmt: FfnFormat,
        up_data: &CudaSlice<u8>, up_rows: usize, up_cols: usize, up_blocks: usize, up_fmt: FfnFormat,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        // Both must be the same format and have the same dimensions
        if gate_fmt != up_fmt || gate_rows != up_rows || gate_cols != up_cols || gate_blocks != up_blocks {
            return Err(InfernixError::BackendError(
                format!("Fused gate+up requires matching formats and dims: gate {:?} {}x{} up {:?} {}x{}",
                    gate_fmt, gate_rows, gate_cols, up_fmt, up_rows, up_cols)));
        }

        let (module_name, func_name) = match gate_fmt {
            FfnFormat::Q5_0 => ("gemv_fused_gate_up_q5_0", "gemv_fused_gate_up_q5_0"),
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => {
                ("gemv_fused_gate_up_q4k", "gemv_fused_gate_up_q4k")
            },
            _ => return Err(InfernixError::BackendError(
                format!("Fused gate+up not supported for {:?}", gate_fmt))),
        };

        let module = self.ctx.get_module(module_name)
            .ok_or_else(|| InfernixError::BackendError(format!("{} module not loaded", module_name)))?;
        let func = module.load_function(func_name)
            .map_err(|e| InfernixError::BackendError(format!("{}: {}", func_name, e)))?;

        let blocks_per_row = match gate_fmt {
            FfnFormat::Q5_0 => gate_cols / 32,
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => gate_cols / 256,
            _ => unreachable!(),
        };

        let rows = gate_rows;
        let cols = gate_cols;

        // Q4_K needs chunking like the regular Q4_K kernel
        let chunks_per_row: u32 = match gate_fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => {
                let num_warps = 8u32;
                let min_chunks = (num_warps + blocks_per_row as u32 - 1) / blocks_per_row as u32;
                let target_blocks = 96u32;
                let sm_chunks = ((target_blocks + rows as u32 - 1) / rows as u32).max(1);
                min_chunks.max(sm_chunks)
            },
            _ => 1,
        };

        // Zero output for atomicAdd (multi-block path)
        if chunks_per_row > 1 {
            let zeros = vec![0.0f32; rows];
            let zero_buf = self.ctx.host_to_device(&zeros)
                .map_err(|e| InfernixError::BackendError(format!("{}", e)))?;
            self.ctx.stream.memcpy_dtod(&zero_buf, output)
                .map_err(|e| InfernixError::BackendError(format!("zero init: {}", e)))?;
        }

        let cfg = LaunchConfig {
            grid_dim: (rows as u32 * chunks_per_row, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output)
                .arg(input)
                .arg(gate_data)
                .arg(up_data)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(blocks_per_row as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("{} launch: {}", func_name, e)))?;
        Ok(())
    }

    /// Quantized GEMV with fused residual add.
    fn gpu_gemv_quantized_with_residual(
        &self, input: &CudaSlice<f32>, data: &CudaSlice<u8>,
        residual: &CudaSlice<f32>, rows: usize, cols: usize, num_blocks: usize
    ) -> Result<CudaSlice<f32>> {
        let gemv_out = self.gpu_gemv_quantized(input, data, rows, cols, num_blocks)?;
        self.gpu_add(residual, &gemv_out)
    }

    /// RoPE on GPU — launches rope_f32 kernel, returns new buffer with RoPE applied.
    fn gpu_rope(&self, data: &CudaSlice<f32>, num_heads: usize, head_dim: usize, pos: usize) -> Result<CudaSlice<f32>> {
        let half_dim = head_dim / 2;
        let seq_len = 1;
        let batch = 1;
        let _total = batch * seq_len * num_heads * half_dim;
        let data_len = data.len();

        let module = self.ctx.get_module("rope")
            .ok_or_else(|| InfernixError::BackendError("rope module not loaded".into()))?;
        let func = module.load_function("rope_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_f32 function: {}", e)))?;

        let freq_base = self.spec.rope_theta;
        let cfg = LaunchConfig {
            grid_dim: ((data_len as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        // Clone data to apply RoPE in-place on the copy
        let mut output = self.ctx.alloc_f32(data_len)
            .map_err(|e| InfernixError::BackendError(e))?;
        self.ctx.stream.memcpy_dtod(data, &mut output)
            .map_err(|e| InfernixError::BackendError(format!("memcpy_dtod: {}", e)))?;

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(&(batch as i32))
                .arg(&(seq_len as i32))
                .arg(&(num_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&freq_base)
                .arg(&(pos as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("rope launch: {}", e)))?;

        Ok(output)
    }

    /// Attention on GPU — launches flash_attn_f32 kernel.
    fn gpu_attention(
        &self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
        num_heads: usize, num_kv_heads: usize, head_dim: usize
    ) -> Result<CudaSlice<f32>> {
        let seq_len = 1;
        let batch = 1;
        let out_len = batch * seq_len * num_heads * head_dim;
        let mut output = self.ctx.alloc_f32(out_len)
            .map_err(|e| InfernixError::BackendError(e))?;

        let module = self.ctx.get_module("flash_attn")
            .ok_or_else(|| InfernixError::BackendError("flash_attn module not loaded".into()))?;
        let func = module.load_function("flash_attn_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_f32 function: {}", e)))?;

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Shared memory: ((2*BR + BC) * head_dim + BR*BC + 2*BR) * sizeof(float)
        // BR=BC=32, head_dim=64: ~28 KB, head_dim=128: ~53 KB (exceeds 48KB default)
        // For head_dim > 64, reduce tile to 16 to stay under 48 KB.
        let (br, bc) = if head_dim > 64 { (16u32, 16u32) } else { (32u32, 32u32) };
        let smem_bytes = ((2 * br + bc) * head_dim as u32 + br * bc + 2 * br) * 4;
        let cfg = LaunchConfig {
            grid_dim: (
                ((seq_len as u32 + br - 1) / br) as u32,
                (batch * num_heads) as u32,
                1
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(&(seq_len as i32))
                .arg(&(num_heads as i32))
                .arg(&(num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .arg(&(br as i32))
                .arg(&(bc as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("flash_attn launch: {}", e)))?;

        Ok(output)
    }

    /// Element-wise add on GPU: output = a + b.
    fn gpu_add(&self, a: &CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let n = a.len();
        let mut output = self.ctx.alloc_f32(n)
            .map_err(|e| InfernixError::BackendError(e))?;

        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32 function: {}", e)))?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut output)
                .arg(a)
                .arg(b)
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("add_f32 launch: {}", e)))?;

        Ok(output)
    }

    /// In-place add: a += b.
    fn gpu_add_inplace(&self, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<()> {
        let n = a.len();

        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32 function: {}", e)))?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        // SAFETY: same buffer as input and output is valid — CUDA kernel reads before write
        let a_out = a as *mut CudaSlice<f32>;
        let a_in = a as *const CudaSlice<f32>;
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *a_out)
                .arg(&*a_in)
                .arg(b)
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("add_f32 launch: {}", e)))?;

        Ok(())
    }

    /// Fused SiLU + mul on GPU: output = silu(gate) * up.
    fn gpu_fused_silu_mul(&self, gate: &CudaSlice<f32>, up: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        let n = gate.len();

        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;

        // Step 1: SiLU(gate)
        let silu_func = module.load_function("silu_f32")
            .map_err(|e| InfernixError::BackendError(format!("silu_f32 function: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut silu_out = self.ctx.alloc_f32(n)
            .map_err(|e| InfernixError::BackendError(e))?;
        unsafe {
            self.ctx.stream.launch_builder(&silu_func)
                .arg(&mut silu_out)
                .arg(gate)
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("silu_f32 launch: {}", e)))?;

        // Step 2: result = silu_out * up
        let mul_func = module.load_function("mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("mul_f32 function: {}", e)))?;
        let mut result = self.ctx.alloc_f32(n)
            .map_err(|e| InfernixError::BackendError(e))?;
        unsafe {
            self.ctx.stream.launch_builder(&mul_func)
                .arg(&mut result)
                .arg(&silu_out)
                .arg(up)
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("mul_f32 launch: {}", e)))?;

        Ok(result)
    }

    // ═══════════════════════════════════════════════════════════
    // Zero-allocation variants that write into pre-allocated buffers
    // ═══════════════════════════════════════════════════════════

    /// RMSNorm into pre-allocated output buffer.
    fn gpu_rms_norm_into(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let len = input.len();
        let hidden = self.spec.hidden_size;
        let n = len / hidden;
        let eps = 1e-5f32;

        let module = self.ctx.get_module("rms_norm")
            .ok_or_else(|| InfernixError::BackendError("rms_norm module not loaded".into()))?;
        let func = module.load_function("rms_norm_f32")
            .map_err(|e| InfernixError::BackendError(format!("rms_norm_f32 function: {}", e)))?;

        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(n as i32)).arg(&(hidden as i32)).arg(&eps)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("rms_norm launch: {}", e)))?;
        Ok(())
    }

    /// f32 GEMV into pre-allocated output buffer.
    fn gpu_gemv_f32_into(&self, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>, rows: usize, cols: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_f32"))
            .ok_or_else(|| InfernixError::BackendError("gemv_f32 module not loaded".into()))?;
        let func = module.load_function("gemv_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32 function: {}", e)))?;

        // 1 block per row — each block computes one output element
        let grid_x = rows as u32;
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(rows as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_f32 launch: {}", e)))?;
        Ok(())
    }

    /// f32 GEMV into pre-allocated output buffer, launched on a specific CUDA stream.
    #[allow(dead_code)]
    fn gpu_gemv_f32_into_on_stream(&self, stream: &CudaStream, input: &CudaSlice<f32>, weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>, rows: usize, cols: usize) -> Result<()> {
        let module = self.ctx.get_module("gemv_f32_base")
            .or_else(|| self.ctx.get_module("gemv_f32"))
            .ok_or_else(|| InfernixError::BackendError("gemv_f32 module not loaded".into()))?;
        let func = module.load_function("gemv_f32")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32 function: {}", e)))?;

        let grid_x = rows as u32;
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&func)
                .arg(output).arg(input).arg(weight)
                .arg(&(rows as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_f32 launch (stream): {}", e)))?;
        Ok(())
    }

    /// Quantized GEMV into pre-allocated output buffer.
    /// Uses multi-row kernel: 4 rows per block, shared Q8 quantization.
    fn gpu_gemv_quantized_into(&self, input: &CudaSlice<f32>, data: &CudaSlice<u8>, output: &mut CudaSlice<f32>, rows: usize, cols: usize, num_blocks: usize, fmt: FfnFormat) -> Result<()> {
        match fmt {
            FfnFormat::Q4_K | FfnFormat::Q5_K | FfnFormat::Q2_K | FfnFormat::Q3_K => {
                // Use inline PTX kernel
                // IMPORTANT: kernel uses num_blocks as blocks_per_row, not total blocks!
                // row_off = row * num_blocks * block_bytes
                let module = self.ctx.get_module("gemv_q4k")
                    .ok_or_else(|| InfernixError::BackendError("gemv_q4k module not loaded".into()))?;
                let func = module.load_function("gemv_q4k_f32")
                    .map_err(|e| InfernixError::BackendError(format!("gemv_q4k_f32 function: {}", e)))?;
                let blocks_per_row = cols / 256;  // MUST be blocks per row for the kernel
                let rows_per_block = 4u32;
                let grid_x = ((rows as u32 + rows_per_block - 1) / rows_per_block).max(1);
                let aligned_cols = ((cols + 3) & !3) as u32;
                let smem_bytes = aligned_cols + blocks_per_row as u32 * 4 + 128;
                let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_bytes };
                unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(output).arg(input).arg(data)
                        .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                        .launch(cfg)
                }.map_err(|e| InfernixError::BackendError(format!("gemv_q4k launch: {}", e)))?;
            },
            FfnFormat::Q5_0 | FfnFormat::Q8_0 | FfnFormat::Q6_K => {
                // Try standalone module first, fall back to combined gemv_quant
                let (standalone, fallback, func_name) = match fmt {
                    FfnFormat::Q5_0 => ("gemv_q5_0", "gemv_quant", "gemv_q5_0_f32"),
                    FfnFormat::Q8_0 => ("gemv_q8_0", "gemv_quant", "gemv_q8_0_f32"),
                    FfnFormat::Q6_K => ("gemv_q6k", "gemv_quant", "gemv_q6k_f32"),
                    _ => unreachable!(),
                };
                let module = self.ctx.get_module(standalone)
                    .or_else(|| self.ctx.get_module(fallback))
                    .ok_or_else(|| InfernixError::BackendError(format!("no GEMV module for {:?}", fmt)))?;
                let func = module.load_function(func_name)
                    .map_err(|e| InfernixError::BackendError(format!("{} function: {}", func_name, e)))?;
                let blocks_per_row = match fmt {
                    FfnFormat::Q5_0 | FfnFormat::Q8_0 => cols / 32,
                    FfnFormat::Q6_K => cols / 256,
                    _ => unreachable!(),
                };

                let smem = match fmt {
                    FfnFormat::Q5_0 => {
                        // New kernel: Q8 in smem + per-block d_in
                        let aligned_cols = ((cols as u32) + 3) & !3;
                        aligned_cols + (blocks_per_row as u32) * 4
                    },
                    FfnFormat::Q6_K => ((cols as u32) + 512),
                    FfnFormat::Q8_0 => {
                        let aligned_cols = ((cols as u32) + 3) & !3;
                        aligned_cols + (blocks_per_row as u32) * 4
                    },
                    _ => 128u32,
                };
                let cfg = LaunchConfig {
                    grid_dim: (rows as u32, 1, 1), // 1 block per row
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem,
                };
                unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(output).arg(input).arg(data)
                        .arg(&(rows as i32)).arg(&(cols as i32)).arg(&(blocks_per_row as i32))
                        .launch(cfg)
                }.map_err(|e| InfernixError::BackendError(format!("{} launch: {}", func_name, e)))?;
            },
            FfnFormat::Q4_0 | FfnFormat::Q4_1 | FfnFormat::Q5_1 | FfnFormat::F32 => {
                // Fallback: try gemv_f32_base first, then gemv_quant
                let module = self.ctx.get_module("gemv_f32_base")
                    .or_else(|| self.ctx.get_module("gemv_quant"))
                    .ok_or_else(|| InfernixError::BackendError("no f32 GEMV module loaded".into()))?;
                let func = module.load_function("gemv_f32")
                    .map_err(|e| InfernixError::BackendError(format!("gemv_f32 function: {}", e)))?;
                let cfg = LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0, // static shared mem in kernel
                };
                unsafe {
                    self.ctx.stream.launch_builder(&func)
                        .arg(output).arg(input).arg(data)
                        .arg(&(rows as i32)).arg(&(cols as i32))
                        .launch(cfg)
                }.map_err(|e| InfernixError::BackendError(format!("gemv_f32 launch: {}", e)))?;
            },
        }
        Ok(())
    }

    /// RoPE in-place on a buffer.
    fn gpu_rope_inplace(&self, data: &mut CudaSlice<f32>, pos_buf: &CudaSlice<i32>, num_heads: usize, head_dim: usize) -> Result<()> {
        let total = num_heads * (head_dim / 2);

        let module = self.ctx.get_module("rope")
            .ok_or_else(|| InfernixError::BackendError("rope module not loaded".into()))?;
        let func = module.load_function("rope_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_f32 function: {}", e)))?;

        let freq_base = self.spec.rope_theta;
        let cfg = LaunchConfig { grid_dim: ((total as u32 + 255) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(data)
                .arg(pos_buf)
                .arg(&(num_heads as i32)).arg(&(head_dim as i32))
                .arg(&freq_base)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("rope launch: {}", e)))?;
        Ok(())
    }

    /// Store a K or V vector into the per-layer KV cache at a given offset.
    /// Uses the `store_to_cache_f32` kernel (D2D copy with offset, ~3 KB, <1µs).
    /// cache layout: [max_seq_len * kv_dim], offset = pos * kv_dim, n = kv_dim.
    fn gpu_store_to_cache(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, offset: usize, n: usize) -> Result<()> {
        let module = self.ctx.get_module("kv_cache")
            .ok_or_else(|| InfernixError::BackendError("kv_cache module not loaded".into()))?;
        let func = module.load_function("store_to_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache_f32: {}", e)))?;

        let cfg = LaunchConfig {
            grid_dim: ((n as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache)
                .arg(src)
                .arg(&(offset as i32))
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("store_to_cache launch: {}", e)))?;
        Ok(())
    }

    /// Decode-optimized attention for single-token (autoregressive) decode.
    /// Uses flash_attn_decode_f32: one block per (batch, head), online softmax over full KV.
    /// Much simpler and faster than the tiled prefill kernel for Q_len=1.
    fn gpu_attention_decode_into(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>, output: &mut CudaSlice<f32>, kv_len: usize) -> Result<()> {
        let module = self.ctx.get_module("flash_attn")
            .ok_or_else(|| InfernixError::BackendError("flash_attn module not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_f32 function: {}", e)))?;

        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Grid: one block per (batch, head) = num_heads for batch=1
        // Shared mem: head_dim floats (Q) + 32 floats (reduction workspace)
        let smem_bytes = (head_dim as u32 + 32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(&(kv_len as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("flash_attn_decode launch: {}", e)))?;
        Ok(())
    }

    // ─── Graph-compatible kernel variants ────────────────────────────────
    // These read dynamic params (pos/kv_len) from device memory instead of
    // scalar args, so they can be captured in CUDA graphs.

    /// Graph-compatible cache store — reads offset from pos_buf on GPU.
    fn gpu_store_to_cache_graph(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, pos_buf: &CudaSlice<i32>, kv_dim: usize) -> Result<()> {
        let module = self.ctx.get_module("graph_kv_cache")
            .ok_or_else(|| InfernixError::BackendError("graph_kv_cache module not loaded".into()))?;
        let func = module.load_function("store_to_cache_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("store_to_cache_pos_f32: {}", e)))?;
        let cfg = LaunchConfig {
            grid_dim: ((kv_dim as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos_buf).arg(&(kv_dim as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("store_to_cache_pos launch: {}", e)))?;
        Ok(())
    }

    /// Graph-compatible decode attention — reads kv_len from pos_buf on GPU.
    fn gpu_attention_decode_graph(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>, output: &mut CudaSlice<f32>, pos_buf: &CudaSlice<i32>) -> Result<()> {
        let module = self.ctx.get_module("graph_attn")
            .ok_or_else(|| InfernixError::BackendError("graph_attn module not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_pos_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_pos_f32: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let smem_bytes = (head_dim as u32 + 32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k).arg(v)
                .arg(pos_buf)
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_pos launch: {}", e)))?;
        Ok(())
    }

    /// Fused RoPE + KV cache store — applies RoPE to K in-place, then stores to cache.
    /// Graph-compatible: reads pos from pos_buf. Saves 1 launch per layer vs separate RoPE + store.
    fn gpu_rope_and_store_cache_graph(&self, cache: &mut CudaSlice<f32>, src: &CudaSlice<f32>, pos_buf: &CudaSlice<i32>, num_kv_heads: usize, kv_dim: usize) -> Result<()> {
        let module = self.ctx.get_module("fused_rope_store")
            .ok_or_else(|| InfernixError::BackendError("fused_rope_store module not loaded".into()))?;
        let func = module.load_function("rope_and_store_cache_f32")
            .map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache_f32: {}", e)))?;
        let head_dim = self.spec.head_dim;
        let freq_base = self.spec.rope_theta;
        let total = num_kv_heads * (head_dim / 2);
        let cfg = LaunchConfig {
            grid_dim: ((total as u32 + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(cache).arg(src).arg(pos_buf)
                .arg(&(num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&(kv_dim as i32))
                .arg(&freq_base)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("rope_and_store_cache launch: {}", e)))?;
        Ok(())
    }

    /// Paged attention decode — uses block table indirection for paged KV cache.
    /// KV cache layout: [num_blocks * block_size * kv_dim], block_table: [max_blocks]
    fn gpu_attention_decode_paged(&self, q: &CudaSlice<f32>, k_pool: &CudaSlice<f32>, v_pool: &CudaSlice<f32>, block_table: &CudaSlice<i32>, output: &mut CudaSlice<f32>, kv_len: usize, block_size: usize, max_blocks: usize) -> Result<()> {
        let module = self.ctx.get_module("flash_attn")
            .ok_or_else(|| InfernixError::BackendError("flash_attn module not loaded".into()))?;
        let func = module.load_function("flash_attn_decode_paged_f32")
            .map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_paged_f32: {}", e)))?;

        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let smem_bytes = (head_dim as u32 + 32) * 4;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_pool).arg(v_pool)
                .arg(block_table)
                .arg(&(kv_len as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .arg(&(block_size as i32))
                .arg(&(max_blocks as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("flash_attn_decode_paged launch: {}", e)))?;
        Ok(())
    }

    /// TurboQuant fused WHT + quantize — compresses f32 KV vector to packed indices.
    /// Each block processes one KV vector: rotates via WHT, quantizes to nearest centroid.
    fn gpu_turboquant_rotate_quantize(&self, out_indices: &mut CudaSlice<u8>, in_data: &CudaSlice<f32>, codebook: &CudaSlice<f32>, d: usize, n_levels: usize, bits: usize, num_vectors: usize) -> Result<()> {
        let module = self.ctx.get_module("turboquant")
            .ok_or_else(|| InfernixError::BackendError("turboquant module not loaded".into()))?;
        let func = module.load_function("turboquant_rotate_quantize")
            .map_err(|e| InfernixError::BackendError(format!("turboquant_rotate_quantize: {}", e)))?;

        // Shared memory: d floats for WHT + n_levels floats for codebook
        let smem_bytes = ((d + n_levels) * std::mem::size_of::<f32>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (num_vectors as u32, 1, 1),
            block_dim: (d.min(256) as u32, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(out_indices).arg(in_data).arg(codebook)
                .arg(&(d as i32))
                .arg(&(n_levels as i32))
                .arg(&(bits as i32))
                .arg(&(num_vectors as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("turboquant_rotate_quantize launch: {}", e)))?;
        Ok(())
    }

    /// TurboQuant fused dequant + attention — reads packed indices, computes attention.
    fn gpu_turboquant_fused_attn(&self, output: &mut CudaSlice<f32>, q: &CudaSlice<f32>, k_idx: &CudaSlice<u8>, v_idx: &CudaSlice<u8>, codebook: &CudaSlice<f32>, kv_len: usize, n_levels: usize, bits: usize) -> Result<()> {
        let module = self.ctx.get_module("turboquant")
            .ok_or_else(|| InfernixError::BackendError("turboquant module not loaded".into()))?;
        let func = module.load_function("turboquant_fused_attn_decode")
            .map_err(|e| InfernixError::BackendError(format!("turboquant_fused_attn_decode: {}", e)))?;

        let head_dim = self.spec.head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Shared memory: head_dim (Q) + n_levels (codebook) + 32 (reduction)
        let smem_bytes = ((head_dim + n_levels + 32) * std::mem::size_of::<f32>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (self.spec.num_heads as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(q).arg(k_idx).arg(v_idx).arg(codebook)
                .arg(&(kv_len as i32))
                .arg(&(self.spec.num_heads as i32))
                .arg(&(self.spec.num_kv_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&scale)
                .arg(&(n_levels as i32))
                .arg(&(bits as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("turboquant_fused_attn launch: {}", e)))?;
        Ok(())
    }

    /// Add into pre-allocated output buffer: output = a + b.
    fn gpu_add_into(&self, a: &CudaSlice<f32>, b: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let n = a.len();
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32 function: {}", e)))?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(a).arg(b).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("add_f32 launch: {}", e)))?;
        Ok(())
    }

    /// Add with separate output/input pointers — allows same-buffer aliasing (output = a + b).
    /// Used when output and a point to the same CudaSlice (e.g., residual += scratch).
    fn gpu_add_into_raw(&self, output: &mut CudaSlice<f32>, a: &CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<()> {
        let n = output.len().min(a.len()).min(b.len());
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("add_f32")
            .map_err(|e| InfernixError::BackendError(format!("add_f32 function: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(a).arg(b).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("add_f32 launch: {}", e)))?;
        Ok(())
    }

    /// Fused SiLU + mul into pre-allocated output buffer: output = silu(gate) * up.
    fn gpu_fused_silu_mul_into(&self, gate: &CudaSlice<f32>, up: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let n = gate.len();
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;

        // Save raw pointers before .arg() consumes the reference
        let out_ptr = output as *mut CudaSlice<f32>;
        let out_in = output as *const CudaSlice<f32>;

        // SiLU(gate) -> output
        let silu_func = module.load_function("silu_f32")
            .map_err(|e| InfernixError::BackendError(format!("silu_f32 function: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&silu_func)
                .arg(&mut *out_ptr).arg(gate).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("silu_f32 launch: {}", e)))?;

        // output = output * up
        let mul_func = module.load_function("mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("mul_f32 function: {}", e)))?;
        unsafe {
            self.ctx.stream.launch_builder(&mul_func)
                .arg(&mut *out_ptr).arg(&*out_in).arg(up).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("mul_f32 launch: {}", e)))?;
        Ok(())
    }

    /// Fused SiLU + mul with raw pointer aliasing — allows gate and output to be the same buffer.
    fn gpu_fused_silu_mul_raw(&self, gate: &CudaSlice<f32>, up: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let n = gate.len();
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;

        // Save raw pointers before .arg() consumes the reference
        let out_ptr = output as *mut CudaSlice<f32>;
        let out_in = output as *const CudaSlice<f32>;

        // SiLU(gate) -> output
        let silu_func = module.load_function("silu_f32")
            .map_err(|e| InfernixError::BackendError(format!("silu_f32 function: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&silu_func)
                .arg(&mut *out_ptr).arg(gate).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("silu_f32 launch: {}", e)))?;

        // output = output * up (same buffer for read and write)
        let mul_func = module.load_function("mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("mul_f32 function: {}", e)))?;
        unsafe {
            self.ctx.stream.launch_builder(&mul_func)
                .arg(&mut *out_ptr).arg(&*out_in).arg(up).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("mul_f32 launch: {}", e)))?;
        Ok(())
    }

    /// GPU softmax: out = softmax(inp) where inp has `n` elements (treated as 1 row).
    /// Uses the existing softmax_f32 kernel (N=1, C=n).
    fn gpu_softmax_into(&self, out: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let module = self.ctx.get_module("softmax")
            .ok_or_else(|| InfernixError::BackendError("softmax module not loaded".into()))?;
        let func = module.load_function("softmax_f32")
            .map_err(|e| InfernixError::BackendError(format!("softmax_f32: {}", e)))?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),  // N=1 (single row)
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            // softmax_f32(out, inp, N, C) — in-place: use same buffer for in/out
            let out_ptr = out as *mut CudaSlice<f32>;
            let out_ref = out as *const CudaSlice<f32>;
            self.ctx.stream.launch_builder(&func)
                .arg(&mut *out_ptr)
                .arg(&*out_ref)
                .arg(&(1i32))
                .arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("softmax launch: {}", e)))?;
        Ok(())
    }

    /// Scaled accumulate on GPU: output += scale * src.
    /// Used by MoE FFN to accumulate weighted expert outputs.
    fn gpu_scaled_add_into(&self, output: &mut CudaSlice<f32>, src: &CudaSlice<f32>, scale: f32) -> Result<()> {
        let n = src.len();
        let module = self.ctx.get_module("elementwise")
            .ok_or_else(|| InfernixError::BackendError("elementwise module not loaded".into()))?;
        let func = module.load_function("scaled_add_f32")
            .map_err(|e| InfernixError::BackendError(format!("scaled_add_f32: {}", e)))?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(src).arg(&scale).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("scaled_add_f32 launch: {}", e)))?;
        Ok(())
    }

    // ═══════════════════════════════════════════════════════════
    // Fused Kernel Operations — reduce launch count via fusion
    // ═══════════════════════════════════════════════════════════

    /// Fused QKV GEMV — single kernel computes Q, K, V projections and writes
    /// to three separate output buffers. Reads input once instead of 3 times.
    fn gpu_gemv_f32_fused_qkv_into(
        &self, input: &CudaSlice<f32>, qkv_weight: &CudaSlice<f32>,
        q_out: &mut CudaSlice<f32>, k_out: &mut CudaSlice<f32>, v_out: &mut CudaSlice<f32>,
        q_dim: usize, kv_dim: usize, cols: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("fused_qkv_gemv")
            .ok_or_else(|| InfernixError::BackendError("fused_qkv_gemv module not loaded".into()))?;
        let func = module.load_function("gemv_f32_fused_qkv")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32_fused_qkv: {}", e)))?;

        let total = q_dim + 2 * kv_dim;
        let rows_per_block = 4u32;
        let grid_x = ((total as u32 + rows_per_block - 1) / rows_per_block).max(1);
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(q_out).arg(k_out).arg(v_out)
                .arg(input).arg(qkv_weight)
                .arg(&(q_dim as i32)).arg(&(kv_dim as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_f32_fused_qkv launch: {}", e)))?;
        Ok(())
    }

    /// Fused Gate+Up GEMV — single kernel computes gate and up projections
    /// and writes to two separate output buffers. Reads input once instead of 2 times.
    fn gpu_gemv_f32_fused_gate_up_into(
        &self, input: &CudaSlice<f32>, gate_up_weight: &CudaSlice<f32>,
        gate_out: &mut CudaSlice<f32>, up_out: &mut CudaSlice<f32>,
        intermediate_dim: usize, cols: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("fused_gate_up_gemv")
            .ok_or_else(|| InfernixError::BackendError("fused_gate_up_gemv module not loaded".into()))?;
        let func = module.load_function("gemv_f32_fused_gate_up")
            .map_err(|e| InfernixError::BackendError(format!("gemv_f32_fused_gate_up: {}", e)))?;

        let total = 2 * intermediate_dim;
        let rows_per_block = 4u32;
        let grid_x = ((total as u32 + rows_per_block - 1) / rows_per_block).max(1);
        let cfg = LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(gate_out).arg(up_out)
                .arg(input).arg(gate_up_weight)
                .arg(&(intermediate_dim as i32)).arg(&(cols as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("gemv_f32_fused_gate_up launch: {}", e)))?;
        Ok(())
    }

    /// Fused Residual Add + RMSNorm — single kernel does hidden += residual
    /// then RMSNorm(hidden) → output. Replaces 2 kernel launches with 1.
    fn gpu_fused_residual_rmsnorm_into(
        &self, hidden: &mut CudaSlice<f32>, residual: &CudaSlice<f32>,
        norm_weight: &CudaSlice<f32>, output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let hidden_dim = self.spec.hidden_size;
        let eps = 1e-5f32;

        let module = self.ctx.get_module("fused_residual_norm")
            .ok_or_else(|| InfernixError::BackendError("fused_residual_norm module not loaded".into()))?;
        let func = module.load_function("fused_residual_rmsnorm")
            .map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm: {}", e)))?;

        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(hidden).arg(residual).arg(norm_weight)
                .arg(&(hidden_dim as i32)).arg(&eps)
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("fused_residual_rmsnorm launch: {}", e)))?;
        Ok(())
    }

    /// Fused SiLU + Mul — single kernel: output = silu(gate) * up.
    /// Uses the fused_silu_mul_f32 kernel from fused_silu_mul_mod module.
    fn gpu_fused_silu_mul_single(&self, gate: &CudaSlice<f32>, up: &CudaSlice<f32>, output: &mut CudaSlice<f32>) -> Result<()> {
        let n = gate.len();
        let module = self.ctx.get_module("fused_silu_mul_mod")
            .ok_or_else(|| InfernixError::BackendError("fused_silu_mul_mod module not loaded".into()))?;
        let func = module.load_function("fused_silu_mul_f32")
            .map_err(|e| InfernixError::BackendError(format!("fused_silu_mul_f32: {}", e)))?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output).arg(gate).arg(up).arg(&(n as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("fused_silu_mul_f32 launch: {}", e)))?;
        Ok(())
    }

    /// Persistent FFN SwiGLU — single kernel for the entire FFN block.
    /// Combines gate_proj + up_proj + SiLU(gate)*up + down_proj + residual add.
    /// Replaces 6 kernel launches with 1 for dense FFN layers.
    ///
    /// Shared memory: intermediate_dim floats (for SwiGLU intermediate results).
    fn gpu_persistent_ffn_swiglu_into(
        &self,
        output: &mut CudaSlice<f32>,
        input: &CudaSlice<f32>,
        gate_w: &CudaSlice<f32>,
        up_w: &CudaSlice<f32>,
        down_w: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        intermediate_dim: usize,
    ) -> Result<()> {
        let module = self.ctx.get_module("persistent_ffn")
            .ok_or_else(|| InfernixError::BackendError("persistent_ffn module not loaded".into()))?;
        let func = module.load_function("persistent_ffn_swiglu")
            .map_err(|e| InfernixError::BackendError(format!("persistent_ffn_swiglu: {}", e)))?;

        let hidden_dim = self.spec.hidden_size;

        // Shared memory: only s_gate[intermediate_dim] is used by the kernel.
        // This reduces smem from (2*intermediate+hidden)*4 to intermediate*4 bytes,
        // improving occupancy from ~33% to ~83% on RTX 4060.
        let smem_bytes = (intermediate_dim * std::mem::size_of::<f32>()) as u32;

        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),  // seq_len = 1 for autoregressive decode
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem_bytes,
        };

        unsafe {
            self.ctx.stream.launch_builder(&func)
                .arg(output)
                .arg(input)
                .arg(gate_w)
                .arg(up_w)
                .arg(down_w)
                .arg(residual)
                .arg(&(1i32))  // seq_len = 1
                .arg(&(hidden_dim as i32))
                .arg(&(intermediate_dim as i32))
                .launch(cfg)
        }.map_err(|e| InfernixError::BackendError(format!("persistent_ffn_swiglu launch: {}", e)))?;
        Ok(())
    }

}
