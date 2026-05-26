# Custom Kernel Dispatch System — Pure Rust, No cuBLAS
## Multiply Directly in Quantized Space (llama.cpp Pattern)

---

## THE KEY INSIGHT FROM LLAMA.CPP

llama.cpp does NOT dequantize weights before multiplying. Instead:

```
TRADITIONAL (slow, what most engines do):
  Load Q4_K weights → dequantize to FP32 → cuBLAS GEMM → result
  Cost: 4 bytes/weight read + dequant compute + FP32 multiply

LLAMA.CPP WAY (fast, what we do):
  Load Q4_K weights → DP4A integer dot product → result
  Cost: 0.5 bytes/weight read + INT8 multiply (hardware instruction)
  8x less memory traffic, no cuBLAS needed
```

### The vec_dot Pattern (from llama.cpp)

```cuda
// llama.cpp's vec_dot_mxfp4_q8_1 — multiply WITHOUT dequantizing
static __device__ float vec_dot_mxfp4_q8_1(
    const void * vbq,          // MXFP4 weights (still packed!)
    const block_q8_1 * bq8_1,  // Q8 activations (quantized on-the-fly)
    const int kbx, const int iqs)
{
    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;
    const int * q8 = (const int *) bq8_1->qs + iqs;

    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < VDR; ++l) {
        // 1. Load 4 FP4 values (1 byte total!)
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);

        // 2. Convert FP4 → INT8 via lookup table (NOT full dequant)
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);

        // 3. DP4A: 4× int8 dot product in ONE hardware instruction
        sumi = dp4a(v.x, q8[l + 0], sumi);
        sumi = dp4a(v.y, q8[l + 4], sumi);
    }

    // 4. Apply scale at the END (only 1 float multiply per block)
    const float d = e8m0_to_fp32(bq4->e) * 0.5f * low2float(bq8_1->ds);
    return d * sumi;
}
```

### Why This Is Faster

```
TRADITIONAL (dequant + cuBLAS):
  Memory: Read 4.5 bytes/weight (Q4_K_M block) → dequant → write FP32 → read FP32 → multiply
  Compute: FP32 FMA (32 FLOPS/cycle on CUDA core)
  For Qwen 0.5B: 782 MB/token read → dequant → 3.1 GB FP32 → multiply

DP4A INLINE (llama.cpp way):
  Memory: Read 0.56 bytes/weight (Q4_K_M block stays packed)
  Compute: INT8 dp4a (64 OPS/cycle — 2x faster than FP32)
  For Qwen 0.5B: 98 MB/token read → dp4a → done
  8x less memory, 2x more compute throughput
```

---

## KERNEL DISPATCH SYSTEM DESIGN

### Architecture: Format-Aware Kernel Registry

```
┌─────────────────────────────────────────────────────────────────┐
│                    KERNEL DISPATCH SYSTEM                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Model Loading                                                  │
│  ├── Parse GGUF tensor metadata                                 │
│  ├── Detect format per tensor (Q4_K, Q5_0, Q8_0, FP16, ...)    │
│  ├── Build KernelPlan: which kernels needed for this model      │
│  └── Load ONLY the required .ptx modules (lazy loading)         │
│                                                                 │
│  Kernel Registry                                                │
│  ├── gemv_q4k     — Q4_K × Q8 → INT32 via dp4a                │
│  ├── gemv_q5_0    — Q5_0 × Q8 → INT32 via dp4a                │
│  ├── gemv_q6k     — Q6_K × Q8 → INT32 via dp4a                │
│  ├── gemv_q8_0    — Q8_0 × Q8 → INT32 via dp4a                │
│  ├── gemv_fp16    — FP16 × FP16 → FP32 via FFMA               │
│  ├── gemv_fp32    — FP32 × FP32 → FP32 via FFMA               │
│  ├── gemv_mxfp4   — MXFP4 × Q8 → INT32 via dp4a + lookup     │
│  ├── gemv_nvfp4   — NVFP4 × Q8 → INT32 via dp4a + lookup     │
│  ├── gemv_awq4    — AWQ 4-bit × Q8 → INT32 via dp4a           │
│  ├── gemv_gptq4   — GPTQ 4-bit × Q8 → INT32 via dp4a          │
│  ├── gemv_exl2    — EXL2 mixed × Q8 → INT32 (per-layer bits)  │
│  ├── rms_norm     — RMSNorm fused kernel                       │
│  ├── rope         — Rotary position embedding                  │
│  ├── flash_attn   — Flash attention (online softmax)            │
│  ├── silu_mul     — Fused SwiGLU gate                          │
│  ├── softmax      — Warp-shuffle softmax                       │
│  └── argmax       — GPU argmax for sampling                    │
│                                                                 │
│  Mixed Precision Handler                                        │
│  ├── Scan all tensor formats in model                           │
│  ├── For each layer: determine weight format → select kernel    │
│  ├── If layer has mixed formats: launch multiple kernels        │
│  └── Example: Layer 0-12 in Q4_K, Layer 13-23 in Q5_K          │
│                                                                 │
│  Execution Plan                                                 │
│  ├── Build execution graph per forward pass                     │
│  ├── Each node: kernel_name + args + stream_id                  │
│  ├── Concurrent streams for independent ops (Q/K/V)            │
│  └── CUDA Graphs capture for replay                            │
└─────────────────────────────────────────────────────────────────┘
```

### Rust Implementation

```rust
// crates/infernix-tensor/src/kernel_dispatch.rs

use std::collections::HashMap;
use cudarc::driver::{CudaModule, CudaFunction, CudaStream, LaunchAsync};

/// Quantization format detected from model metadata
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    // GGUF K-quants
    Q2_K,
    Q3_K_S, Q3_K_M, Q3_K_L,
    Q4_0, Q4_1,
    Q4_K_S, Q4_K_M,
    Q5_0, Q5_1,
    Q5_K_S, Q5_K_M,
    Q6_K,
    Q8_0, Q8_1,
    // IQ formats
    IQ1_S, IQ1_M,
    IQ2_XS, IQ3_XS, IQ4_XS,
    // AWQ
    AWQ_4Bit, AWQ_Groupwise,
    // GPTQ
    GPTQ_4Bit, GPTQ_8Bit,
    // EXL2 (mixed precision — bits vary per layer)
    EXL2 { bits: u8 },
    // FP formats
    FP32,
    FP16,
    BF16,
    FP8_E4M3,
    FP8_E5M2,
    NF4,
    FP4,
    // Blackwell
    MXFP4,
    NVFP4,
    // Research
    AQLM { codebook_bits: u8 },
    HIGGS,
    SpQR,
    BitNet,
}

impl QuantFormat {
    /// Does this format use DP4A integer dot product?
    pub fn uses_dp4a(&self) -> bool {
        matches!(self,
            Q4_0 | Q4_1 | Q4_K_S | Q4_K_M | Q5_0 | Q5_1 | Q5_K_S | Q5_K_M |
            Q6_K | Q8_0 | Q8_1 | Q2_K | Q3_K_S | Q3_K_M | Q3_K_L |
            IQ2_XS | IQ3_XS | IQ4_XS |
            AWQ_4Bit | GPTQ_4Bit |
            EXL2 { .. } | MXFP4 | NVFP4 | NF4 | FP4
        )
    }

    /// Does this format use floating-point multiply?
    pub fn uses_fp(&self) -> bool {
        matches!(self, FP32 | FP16 | BF16 | FP8_E4M3 | FP8_E5M2)
    }

    /// Block size in bytes for this format
    pub fn block_bytes(&self) -> usize {
        match self {
            Q4_0 => 18,    // 2 f16 + 16 nibbles
            Q4_1 => 20,    // 2 f16 + 2 f16 + 16 nibbles
            Q4_K_M => 144, // 2 f16 + 12 scales + 128 nibbles
            Q5_0 => 22,    // 2 f16 + 4 bits + 16 bytes
            Q6_K => 210,   // 2 f16 + 3 scales + 192 values
            Q8_0 => 34,    // 2 f16 + 32 int8
            FP16 => 2,     // 2 bytes per element
            FP32 => 4,     // 4 bytes per element
            _ => 4,        // default
        }
    }

    /// Which GEMV kernel handles this format?
    pub fn gemv_kernel_name(&self) -> &'static str {
        match self {
            Q4_0 | Q4_1 => "gemv_q4_0",
            Q4_K_S | Q4_K_M => "gemv_q4k",
            Q5_0 | Q5_1 => "gemv_q5_0",
            Q5_K_S | Q5_K_M => "gemv_q5k",
            Q6_K => "gemv_q6k",
            Q8_0 | Q8_1 => "gemv_q8_0",
            Q2_K => "gemv_q2k",
            Q3_K_S | Q3_K_M | Q3_K_L => "gemv_q3k",
            AWQ_4Bit => "gemv_awq4",
            GPTQ_4Bit => "gemv_gptq4",
            EXL2 { .. } => "gemv_exl2",
            MXFP4 | NVFP4 => "gemv_nvfp4",
            NF4 | FP4 => "gemv_fp4",
            FP16 | BF16 => "gemv_fp16",
            FP32 => "gemv_fp32",
            FP8_E4M3 | FP8_E5M2 => "gemv_fp8",
            _ => "gemv_q4k", // fallback
        }
    }
}

/// The kernel dispatch system — loads and launches custom kernels
pub struct KernelDispatcher {
    /// Loaded CUDA modules (lazy — only loaded when needed)
    modules: HashMap<String, CudaModule>,
    /// CUDA streams for concurrent execution
    streams: Vec<CudaStream>,
    /// Execution plan for current forward pass
    plan: Option<ExecutionPlan>,
    /// Device reference
    device: Arc<CudaDevice>,
}

/// Per-tensor execution plan entry
#[derive(Debug, Clone)]
struct KernelOp {
    /// Kernel to launch
    kernel_name: String,
    /// Input tensor(s)
    inputs: Vec<TensorId>,
    /// Output tensor
    output: TensorId,
    /// Weight format (determines which kernel variant)
    weight_format: QuantFormat,
    /// CUDA stream to run on
    stream_id: usize,
    /// Grid dimensions
    grid: (u32, u32, u32),
    /// Block dimensions
    block: (u32, u32, u32),
}

/// Execution plan for one forward pass
#[derive(Debug)]
struct ExecutionPlan {
    /// Ordered list of kernel operations
    ops: Vec<KernelOp>,
    /// Layer assignments (which ops belong to which layer)
    layer_boundaries: Vec<usize>,
}

impl KernelDispatcher {
    pub fn new(device: Arc<CudaDevice>) -> Result<Self> {
        let streams = vec![
            device.default_stream(),
            device.fork_default_stream()?,  // Stream 1
            device.fork_default_stream()?,  // Stream 2
        ];

        Ok(Self {
            modules: HashMap::new(),
            streams,
            plan: None,
            device,
        })
    }

    /// Build execution plan from model metadata
    /// This is called ONCE at model load time
    pub fn build_plan(&mut self, model: &LoadedModel) -> Result<()> {
        let mut ops = Vec::new();
        let mut layer_boundaries = Vec::new();

        for layer_idx in 0..model.num_layers() {
            let layer_start = ops.len();

            // Detect formats for this layer's tensors
            let q_format = model.tensor_format(layer_idx, "q_proj");
            let k_format = model.tensor_format(layer_idx, "k_proj");
            let v_format = model.tensor_format(layer_idx, "v_proj");
            let o_format = model.tensor_format(layer_idx, "o_proj");
            let gate_format = model.tensor_format(layer_idx, "gate_proj");
            let up_format = model.tensor_format(layer_idx, "up_proj");
            let down_format = model.tensor_format(layer_idx, "down_proj");

            // Load only the kernels this layer needs
            let formats = [q_format, k_format, v_format, o_format,
                          gate_format, up_format, down_format];
            for fmt in formats.iter().collect::<HashSet<_>>() {
                self.ensure_kernel_loaded(fmt.gemv_kernel_name())?;
            }

            // QKV projections — concurrent on 3 streams (same format usually)
            ops.push(KernelOp {
                kernel_name: q_format.gemv_kernel_name().to_string(),
                weight_format: q_format,
                stream_id: 0,
                ..default_op("q_proj")
            });
            ops.push(KernelOp {
                kernel_name: k_format.gemv_kernel_name().to_string(),
                weight_format: k_format,
                stream_id: 1,
                ..default_op("k_proj")
            });
            ops.push(KernelOp {
                kernel_name: v_format.gemv_kernel_name().to_string(),
                weight_format: v_format,
                stream_id: 2,
                ..default_op("v_proj")
            });

            // RoPE + cache write (after QKV, depends on all 3)
            ops.push(KernelOp {
                kernel_name: "rope".to_string(),
                ..default_op("rope")
            });

            // Flash attention
            ops.push(KernelOp {
                kernel_name: "flash_attn_decode".to_string(),
                ..default_op("attention")
            });

            // Output projection
            ops.push(KernelOp {
                kernel_name: o_format.gemv_kernel_name().to_string(),
                weight_format: o_format,
                ..default_op("o_proj")
            });

            // Fused residual + RMSNorm
            ops.push(KernelOp {
                kernel_name: "fused_residual_rmsnorm".to_string(),
                ..default_op("residual_norm")
            });

            // FFN: fused gate+up (SAME format usually, but can differ!)
            if gate_format == up_format {
                // Same format → single fused kernel
                ops.push(KernelOp {
                    kernel_name: format!("fused_gate_up_{}", gate_format.gemv_kernel_name()),
                    weight_format: gate_format,
                    ..default_op("fused_gate_up")
                });
            } else {
                // Mixed format → TWO separate kernels + SiLU*mul fusion
                ops.push(KernelOp {
                    kernel_name: gate_format.gemv_kernel_name().to_string(),
                    weight_format: gate_format,
                    stream_id: 0,
                    ..default_op("gate_proj")
                });
                ops.push(KernelOp {
                    kernel_name: up_format.gemv_kernel_name().to_string(),
                    weight_format: up_format,
                    stream_id: 1,
                    ..default_op("up_proj")
                });
                ops.push(KernelOp {
                    kernel_name: "fused_silu_mul".to_string(),
                    ..default_op("silu_mul")
                });
            }

            // Down projection
            ops.push(KernelOp {
                kernel_name: down_format.gemv_kernel_name().to_string(),
                weight_format: down_format,
                ..default_op("down_proj")
            });

            // Fused residual + RMSNorm
            ops.push(KernelOp {
                kernel_name: "fused_residual_rmsnorm".to_string(),
                ..default_op("residual_norm_2")
            });

            layer_boundaries.push(ops.len());
        }

        // LM head (may be different format from hidden layers!)
        let lm_head_format = model.tensor_format(0, "lm_head");
        self.ensure_kernel_loaded(lm_head_format.gemv_kernel_name())?;
        ops.push(KernelOp {
            kernel_name: lm_head_format.gemv_kernel_name().to_string(),
            weight_format: lm_head_format,
            ..default_op("lm_head")
        });

        self.plan = Some(ExecutionPlan { ops, layer_boundaries });
        Ok(())
    }

    /// Execute one forward pass using the plan
    pub fn execute_forward(&self, ctx: &mut ForwardContext) -> Result<()> {
        let plan = self.plan.as_ref().expect("Plan not built");

        for op in &plan.ops {
            let module = self.modules.get(&op.kernel_name)
                .ok_or_else(|| InfernixError::BackendError(
                    format!("Kernel '{}' not loaded", op.kernel_name)))?;
            let func = module.load_function(&op.kernel_name)?;

            // Launch on the assigned stream
            let stream = &self.streams[op.stream_id];

            // Set kernel arguments based on operation type
            match op.kernel_name.as_str() {
                name if name.starts_with("gemv_") => {
                    self.launch_gemv(&func, op, ctx, stream)?;
                }
                "flash_attn_decode" => {
                    self.launch_flash_attn(&func, ctx, stream)?;
                }
                "rope" => {
                    self.launch_rope(&func, ctx, stream)?;
                }
                "fused_residual_rmsnorm" => {
                    self.launch_residual_norm(&func, ctx, stream)?;
                }
                "fused_silu_mul" => {
                    self.launch_silu_mul(&func, ctx, stream)?;
                }
                _ => {}
            }
        }

        // Synchronize all streams
        for stream in &self.streams {
            stream.synchronize()?;
        }

        Ok(())
    }

    /// Launch a GEMV kernel for the given weight format
    fn launch_gemv(
        &self,
        func: &CudaFunction,
        op: &KernelOp,
        ctx: &mut ForwardContext,
        stream: &CudaStream,
    ) -> Result<()> {
        let weight = ctx.get_weight(&op.kernel_name);
        let activation = ctx.get_activation();
        let output = ctx.get_output();

        // Pre-quantize activation to Q8_1 (shared by all DP4A kernels)
        if op.weight_format.uses_dp4a() {
            self.quantize_activation_q8(activation, ctx)?;
        }

        // Grid: one thread block per output row (GEMV M=1)
        let rows = weight.rows();
        let grid = ((rows + 255) / 256, 1, 1);
        let block = (256, 1, 1);

        unsafe {
            stream.launch(
                func.configure(grid, block),
                (&weight.data, &ctx.activation_q8, &output.data, rows as i32, weight.cols as i32),
            )?;
        }

        Ok(())
    }

    /// Lazy-load a CUDA module (PTX) only when needed
    fn ensure_kernel_loaded(&mut self, name: &str) -> Result<()> {
        if self.modules.contains_key(name) {
            return Ok(());
        }

        // Try pre-compiled PTX first, then compile from .cu
        let ptx_path = format!("kernels/{}.ptx", name);
        let module = if std::path::Path::new(&ptx_path).exists() {
            self.device.load_ptx(CudaPtx::from_file(&ptx_path))?
        } else {
            // NVRTC compile from source
            let cu_path = format!("kernels/{}.cu", name);
            let ptx = compile_cuda_to_ptx(&cu_path)?;
            self.device.load_ptx(CudaPtx::from_string(&ptx))?
        };

        self.modules.insert(name.to_string(), module);
        tracing::info!("Loaded kernel: {}", name);
        Ok(())
    }
}
```

### Mixed Precision Example

```
Model: DeepSeek-V3 (mixed quantization)
  Layers 0-3:   Q4_K_M  → gemv_q4k kernel
  Layers 4-7:   Q5_K_M  → gemv_q5k kernel
  Layers 8-11:  Q6_K    → gemv_q6k kernel
  Layers 12-23: Q4_K_M  → gemv_q4k kernel
  LM head:      Q8_0    → gemv_q8_0 kernel

Kernel dispatcher:
  1. Scans GGUF metadata at load time
  2. Finds: needs gemv_q4k, gemv_q5k, gemv_q6k, gemv_q8_0
  3. Loads only those 4 PTX modules (not all 20+)
  4. Builds per-layer execution plan
  5. Each layer launches the correct kernel for its format

Mixed precision within a SINGLE layer (e.g., gate=Q4_K, up=Q5_K):
  1. Detect: gate_proj.format = Q4_K, up_proj.format = Q5_K
  2. Cannot fuse → launch TWO separate GEMV kernels
  3. gate on stream 0 (gemv_q4k), up on stream 1 (gemv_q5k)
  4. Synchronize → fused_silu_mul on stream 0
```

### Kernel Loading Strategy

```rust
/// Model load → kernel plan → lazy load
fn load_model_with_kernels(path: &str) -> Result<(Model, KernelDispatcher)> {
    // 1. Parse GGUF metadata (no weight loading yet)
    let meta = GgufMetadata::parse(path)?;

    // 2. Scan all tensor formats
    let mut needed_kernels = HashSet::new();
    for tensor in meta.tensors() {
        let format = QuantFormat::from_gguf(tensor.dtype());
        needed_kernels.insert(format.gemv_kernel_name());
    }

    // 3. Also need utility kernels
    needed_kernels.insert("rope");
    needed_kernels.insert("flash_attn_decode");
    needed_kernels.insert("fused_residual_rmsnorm");
    needed_kernels.insert("softmax");
    needed_kernels.insert("argmax");

    // 4. Load ONLY the needed kernels
    let mut dispatcher = KernelDispatcher::new(device)?;
    for kernel_name in &needed_kernels {
        dispatcher.ensure_kernel_loaded(kernel_name)?;
    }

    // 5. Build execution plan
    dispatcher.build_plan(&model)?;

    // 6. Now load actual weights
    let model = GgufLoader::load(path, device)?;

    Ok((model, dispatcher))
}
```

---

## ALL CUSTOM KERNELS — NO CUBLAS

Every kernel is written from scratch in CUDA C (compiled to PTX), called from Rust via cudarc.

### Kernel Inventory

```
GEMV KERNELS (weight × activation, inline dequant):
├── gemv_q4k     — Q4_K × Q8_1 → INT32 via dp4a (2pack strategy)
├── gemv_q5_0    — Q5_0 × Q8_1 → INT32 via dp4a
├── gemv_q5k     — Q5_K × Q8_1 → INT32 via dp4a
├── gemv_q6k     — Q6_K × Q8_1 → INT32 via dp4a
├── gemv_q8_0    — Q8_0 × Q8_1 → INT32 via dp4a
├── gemv_q4_0    — Q4_0 × Q8_1 → INT32 via dp4a
├── gemv_q2k     — Q2_K × Q8_1 → INT32 via dp4a
├── gemv_q3k     — Q3_K × Q8_1 → INT32 via dp4a
├── gemv_awq4    — AWQ 4-bit × Q8_1 → INT32
├── gemv_gptq4   — GPTQ 4-bit × Q8_1 → INT32
├── gemv_exl2    — EXL2 mixed × Q8_1 → INT32 (per-layer bits)
├── gemv_nvfp4   — NVFP4/MXFP4 × Q8_1 → INT32 via dp4a + lookup
├── gemv_fp4     — NF4/FP4 × Q8_1 → INT32 via dp4a + lookup
├── gemv_fp8     — FP8 × FP8 → FP32 via FFMA
├── gemv_fp16    — FP16 × FP16 → FP32 via FFMA (no tensor cores)
├── gemv_fp32    — FP32 × FP32 → FP32 via FFMA
└── gemv_iq*     — IQ formats × Q8_1 → INT32

FUSED KERNELS:
├── fused_gate_up_q4k   — Q4_K gate + Q4_K up + SiLU*mul in one kernel
├── fused_gate_up_q5k   — same for Q5_K
├── fused_gate_up_q6k   — same for Q6_K
├── fused_residual_norm — residual add + RMSNorm
├── fused_rope_cache    — RoPE rotation + KV cache write
└── fused_qkv_proj      — Q + K + V projection in one kernel (if same format)

ATTENTION:
├── flash_attn_decode   — decode-optimized (Q_len=1), online softmax
├── flash_attn_prefill  — prefill attention with tiling
└── attn_softmax        — warp-shuffle softmax

UTILITY:
├── rms_norm            — RMSNorm
├── rope                — Rotary position embedding
├── silu_mul            — SwiGLU gate activation
├── softmax             — Full softmax
├── argmax              — GPU argmax for sampling
├── quantize_q8         — FP32/FP16 → Q8_1 for activation quantization
├── dequant_q4k         — Q4_K → FP32 (for debugging/MITM)
└── topk                — Top-K sampling

SAMARITAN KERNELS (format-specific dequant, only for debugging):
├── dequant_q4k_f32     — Q4_K block → FP32 array
├── dequant_q5_0_f32    — Q5_0 block → FP32 array
├── dequant_q6k_f32     — Q6_K block → FP32 array
└── dequant_q8_0_f32    — Q8_0 block → FP32 array
```

### Why NO cuBLAS

```
cuBLAS problems for M=1 decode:
1. 128×128 tile size → 99.2% compute waste at M=1
2. Complex scheduling overhead
3. Warp synchronization stalls
4. TMA setup cost dominates
5. Black box — can't fuse with our kernels

Our custom GEMV advantages:
1. Per-element granularity → 0% waste
2. Simple execution → minimal overhead
3. Independent threads → no warp sync
4. Inline dequant → 8x less memory traffic
5. Fusable → can chain with RoPE, cache write, SiLU
6. dp4a: 64 INT8 OPS/cycle vs 32 FP32 FLOPS/cycle
```

---

## PERFORMANCE IMPACT

```
Current (with cuBLAS/f32 dequant):
  Weight read: 782 MB/token (dequantized to f32)
  Compute: FP32 FMA
  Time: 22.8 ms → 44 tok/s

With custom DP4A kernels (inline quant):
  Weight read: 98 MB/token (stays packed)
  Compute: INT8 dp4a (2x throughput)
  Expected time: ~4 ms → 250 tok/s

With quantized LM head:
  LM head: 519 MB (f32) → 65 MB (Q4_K)
  Savings: 454 MB/token → ~2.1 ms saved
  Expected: ~300 tok/s

With concurrent Q/K/V streams:
  3 projections on 3 streams
  Expected: ~400 tok/s

With DFlash speculative decoding:
  6x acceleration on top
  Expected: 720+ tok/s
```
