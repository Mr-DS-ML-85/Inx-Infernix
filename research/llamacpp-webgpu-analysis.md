# llama.cpp WebGPU Backend (LlamaWeb) — Complete Analysis
## Source: arXiv:2605.20706v1 (May 2026) — "Llamas on the Web"
## Authors: Reese Levine et al. (UC Santa Cruz + Microsoft Research)

---

## EXECUTIVE SUMMARY

LlamaWeb is a WebGPU backend for llama.cpp that enables LLM inference in browsers.
Key achievements:
  - 29-33% LESS memory than WebLLM/Transformers.js
  - 45-69% FASTER decode throughput across 4 GPUs from different vendors
  - 177,691 compatible models (vs 400 for WebLLM, 41,632 for Transformers.js)
  - 23 weight formats supported (vs 6 for WebLLM, 7 for Transformers.js)
  - Tested on 16 devices from 8 vendors (NVIDIA, AMD, Intel, Apple, Qualcomm, Samsung, ARM, Imagination)

Code: 8,470 lines C++ + 44 kernel template files (11,338 lines WGSL)
Supports: 72 core ML operators, 23 data formats

---

## ARCHITECTURE

### Two Main Files
```
ggml-webgpu.cpp  — Implements llama.cpp's backend interface
shader-lib.cpp   — Handles preprocessing and compilation of kernels into WebGPU pipelines
```

### Build Paths
```
Native: C++ + Dawn (Chrome's WebGPU implementation)
Browser: Emscripten → WebAssembly + WebGPU (cross-browser)
```

### Pre-wgsl: Custom WGSL Preprocessor
Header-only C++ library for WGSL preprocessing.
Handles: template specialization, format selection, feature detection.
Integrated into llama.cpp, also usable standalone.

---

## KEY OPTIMIZATION 1: MEMORY-EFFICIENT BROWSER INFERENCE

### Static Memory Planning (ALL memory allocated at startup)
```
Problems with dynamic allocation:
  - Memory grows over execution → slowdowns
  - Browser hard-caps on memory per-tab → crashes
  - Safari especially strict (<500 MB on iOS)

Solutions:
  1. Static Parameter Buffer Arena
     - Single buffer with rotating slots for kernel parameters
     - No dynamic GPU buffer creation
     - No buffer pool synchronization logic
     - Parameters guaranteed not overwritten until kernel finishes

  2. Pre-allocated Intermediate Buffers
     - FlashDecoding intermediate results calculated upfront
     - Top-K sampling workspace pre-allocated
     - Fixed-size KV-cache allocated before inference

  3. Optimized Model Loading
     - Weights stored in OPFS (Origin Private File System)
     - NEVER materialized in WebAssembly heap
     - Only 4 × 1 MB transfer buffers for streaming
     - Asynchronous loading via llama.cpp's async interface
```

### Memory Comparison
```
Framework        Peak Memory vs LlamaWeb
LlamaWeb         Baseline
WebLLM           +49% (with memory leaks on some configs)
Transformers.js  +41% (Safari: leaked to 10 GB before crash!)
```

### Infernix Implication
Static memory planning is critical for WebGPU. All buffers pre-allocated.
No dynamic allocation in hot path. Arena pattern for kernel parameters.

---

## KEY OPTIMIZATION 2: PERFORMANCE-PORTABLE KERNEL LIBRARY

### Two-Layer Design
```
Layer 1: Kernel Library
  - Preprocessing: construct kernel variant from context
  - Decisions: format selection, reduction strategy, tiling, vectorization
  - Code generation: WGSL from templates
  - Pipeline compilation + caching (keyed on specialization info)
  - Metadata return: informs scheduling decisions

Layer 2: Runtime Execution Logic
  - Lightweight context construction (shapes, strides, dtypes, device info)
  - Execution scheduling and grouping into compute passes
  - Command buffer submission
  - CPU-GPU synchronization coordination
```

### Kernel Specialization (per device)
```
Features detected:
  - Subgroup operations (analogous to CUDA warps)
  - Subgroup matrix instructions (analogous to tensor cores)
  - Supported data types (f32, f16, i32, u32)
  - Buffer alignment requirements
  - Workgroup size limits

Specialization decisions:
  - Workgroup-level vs subgroup-level reductions
  - Tile sizes for matmul (empirically tuned per GPU)
  - Vectorization strategy
  - In-place operation handling (WebGPU doesn't allow buffer aliasing)
```

### Empirical Tuning Study
```
Exhaustive sweep: thousands of configurations
GPUs: 4 vendors (NVIDIA, AMD, Intel, Apple)
Matrix shapes: from representative LLM workloads
Result: performance-portable defaults
  - 41% kernel-level speedup over hand-picked values
  - Maximizes average performance across GPUs
  - Minimizes worst-case slowdowns
```

### Infernix Implication
Template-based kernel generation with device-specific tuning.
Compile-time format selection, runtime device feature detection.
Pipeline caching for compiled kernels.

---

## KEY OPTIMIZATION 3: QUANTIZATION-AWARE KERNEL DESIGN

### The Core Challenge
```
llama.cpp supports 23 quantization formats:
  - Legacy: q4_0, q4_1, q5_0, q5_1, q8_0
  - K-quants: q2_k, q3_k_s/m/l, q4_k_s/m, q5_k_s/m, q6_k
  - I-quants: iq1_s/m, iq2_xs, iq3_xs, iq4_xs
  - Hardware-native: bf16, nvfp4, mxfp4
  - New: q1_0 (Bonsai 1-bit model)

Each format has different:
  - Block sizes (32, 256, 128)
  - Scaling factors (per-block, per-super-block)
  - Bit-packing strategies
  - Offset schemes (symmetric vs asymmetric)
```

### Solution: Templated Dequantization Routines
```
ALL formats represented as flat u32 buffers in WGSL.
Dequantization routine chosen at COMPILE TIME by kernel library.

Matrix Multiplication (compute-bound):
  Strategy: shared-memory tiling
  1. Threads collaboratively load quantized blocks
  2. Dequantize into shared memory
  3. Reuse decoded values across multiple output elements

Matrix-Vector Multiplication (memory-bound):
  Strategy: dequantize directly into REGISTERS
  - Shared memory tiling was BAD for GEMV (tested, rejected)
  - Register dequant: better access patterns to quantized memory
  - Same kernel supports ALL quantization families
  - Just swap dequant routine, keep kernel structure

KV-Cache Dequantization:
  Reuse same dequant routines from matmul
  q4_0 and q8_0 KV-cache supported
  Dequantized during attention score computation
```

### Extensibility Example
```
When q1_0 was introduced (Bonsai model):
  - Added new dequantization routine
  - NO changes to matrix operation implementations
  - Templated design made it trivial to add
```

### Key Insight for Infernix
```
DON'T write format-specific kernels for every op.
DO write ONE kernel with pluggable dequant routines.
Format selection at compile time (not runtime).
Same dequant logic reused across: matmul, GEMV, attention, KV-cache.
```

---

## KEY OPTIMIZATION 4: MATRIX MULTIPLICATION KERNELS

### Three Variants

#### 1. reg_tile (Matrix-Matrix, Prefill)
```
Hierarchical tiling:
  Level 1: Tile into shared memory (workgroup cooperative)
  Level 2: Tile into registers (per-thread)
Used during prefill when processing multiple tokens.
```

#### 2. sg_mat (Matrix-Matrix, Prefill, Advanced)
```
Also tiles into shared memory, but then uses:
  Subgroup matrix feature (WebGPU's tensor core equivalent)
  Cooperative matrix multiply on specialized hardware
  NOT yet available in stable browser releases
  CAN be used natively through Dawn (Chrome's WebGPU impl)
```

#### 3. Matrix-Vector (Decode — THE BOTTLENECK)
```
Specialized for decode (batch=1):
  - Tile vector in registers
  - Cooperative reduction across each row
  - If subgroups available: subgroup reduction
  - Otherwise: generic shared memory reduction
  - Tunable: workgroup sizes, shared-memory tile sizes, per-thread tiles

Performance-portable defaults from empirical study:
  - Exhaustive sweep across 4 GPUs
  - 41% speedup over hand-picked values
```

### Kernel Timing Breakdown (Llama 3.2 1B, q4_k_m, Apple M3)
```
                          Prefill    Decode
Matrix multiplication     92.6%      0.0%
Matrix-vector multiply    0.5%       89.9%
Attention                 4.4%       5.3%
Normalization/elementwise 2.2%       3.0%
Other                     0.3%       1.8%

At KV@2048:
Matrix multiplication     83.4%      0.0%
Matrix-vector multiply    0.3%       80.7%
Attention                 14.1%      15.0%
```

---

## KEY OPTIMIZATION 5: FLASH ATTENTION IN WebGPU

### Three Variants

#### 1. FlashDecoding (Decode — Q_len=1)
```
Maps one query row to one workgroup.
Keeps row max, exp sum, output accumulator LOCAL to that row.
Iterates over cached K/V tiles.
Online softmax: single-pass (no materializing full attention matrix).
```

#### 2. Tile Path (Prefill — multiple query rows)
```
Processes multiple query rows per workgroup.
Stages Q/K/V tiles in workgroup memory for reuse.
```

#### 3. Subgroup-Matrix Variant (Native only)
```
Uses experimental subgroup matrix feature.
For environments that support it (Dawn native, not browser yet).
```

### Quantized KV-Cache in Attention
```
q4_0 and q8_0 KV-cache formats supported.
Dequantization happens WHILE loading K/V blocks from global to shared memory.
Same dequant routines from matmul are reused.
```

---

## KEY OPTIMIZATION 6: EXECUTION SCHEDULING

### Command Grouping
```
Efficient grouping of kernel submissions to GPU.
Avoid unnecessary CPU-GPU synchronization.
Granularity of queue submission affects performance and stability.
Performance varies across different WebGPU implementations.
```

### Pipeline Caching
```
Compiled pipelines cached using key encoding specialization info.
One-time compilation cost: ~1-5 seconds during first forward pass.
After that: execution uses cached pipelines.
```

---

## PERFORMANCE RESULTS

### Cross-Framework Comparison (Decode, f16 Llama 3.2 1B)
```
                   LlamaWeb  WebLLM  Transformers.js
NVIDIA RTX 5080:   Baseline  -35%    -41%
Apple M4 Pro:      Baseline  -25%    -30%
AMD RX 7900 XT:    Baseline  -40%    -45%
Intel Arc B580:    Baseline  -30%    -35%

Geometric mean decode: 54% faster than WebLLM, 69% faster than Transformers.js
```

### WebGPU vs Native Backends
```
                        Prefill Gap    Decode Gap
CUDA (NVIDIA RTX 5080): 10x faster    2.5x faster than WebGPU
Metal (Apple M4):       2x faster     1.5x faster than WebGPU
HIP (AMD RX 7900):      varies        always faster than WebGPU
SYCL (Intel Arc B580):  WebGPU wins!  WebGPU +10% on f16!

Key finding: WebGPU BEATS Vulkan on some configs!
  Apple GPU: WebGPU 59% faster prefill, 45% faster decode vs Vulkan+MoltenVK
  AMD GPU: Vulkan 38% faster decode, but WebGPU 3x faster prefill!
```

### Safety Check Overhead (Browser vs Native WebGPU)
```
Safety checks = bounds checking, division-by-zero prevention
  Prefill slowdown: 14% (q4_k_m), 23% (f16)
  Decode slowdown: 5% (q4_k_m), 1% (f16)
  Max slowdown: 42% during prefill on NVIDIA RTX 5080
```

### Quantization Performance (Decode, q4_k_m vs f16)
```
High cluster (RTX 5080 etc):
  f16 → q8_0: +20% decode speed
  q8_0 → q4_k_m: +8% decode speed
  q4_k_m → q2_k: -17% decode speed (dequant overhead exceeds savings!)

Mid cluster (Apple M2 etc):
  f16 → q8_0: +53% decode speed
  q8_0 → q4_k_m: +8% decode speed
  q4_k_m → q2_k: -17% decode speed

CONCLUSION: Quantization is mainly for MEMORY reduction, not performance.
  q4_k_m is the sweet spot: good memory savings, minimal dequant overhead.
  Going below q4_k hurts performance despite less memory traffic.
```

### Device Clusters (k-means on throughput vectors)
```
High:   NVIDIA RTX 5080, RTX 5070, AMD RX 7900 XT, Intel Arc B580
        → 100+ tok/s decode, 3000+ tok/s prefill

Mid:    Apple M2/M4, Galaxy S24, Qualcomm Snapdragon X Elite
        → 30-80 tok/s decode

Low:    iPhones, Android (Adreno, Mali, PowerVR)
        → 4-17 tok/s decode, only small models fit (<500 MB)
```

---

## GENERAL-PURPOSE KERNELS SUPPORTED

```
Unary:     floor, ceil, abs, exp, log, sqrt, neg, etc.
Binary:    add, mul, div, sub, max, min, etc.
LLM-specific:
  - GLU (Gated Linear Units)
  - RoPE (Rotary Position Embedding)
  - RMSNorm / LayerNorm
  - Softmax
  - Top-K / ArgMax (sampling)
  - Prefix scans
  - Convolutions (for SSM models)
```

---

## LESSONS FOR INFERNIX WebGPU BACKEND

### 1. Static Memory Planning
```
Allocate ALL memory at startup.
Arena pattern for kernel parameters.
Pre-calculate intermediate buffer sizes.
No dynamic allocation during inference.
```

### 2. Template-Based Kernel Generation
```
One kernel template per operation type.
Format-specific dequant routines selected at compile time.
Device-specific tuning parameters.
Pipeline caching after first compilation.
```

### 3. Register Dequant for GEMV (NOT shared memory)
```
GEMV is memory-bound, not compute-bound.
Shared memory tiling is BAD for GEMV.
Dequantize directly into registers.
Same kernel supports ALL quantization families.
```

### 4. Shared Memory Dequant for GEMM (Prefill)
```
GEMM is compute-bound.
Shared memory tiling works well.
Dequantize into shared memory, reuse across output elements.
```

### 5. Performance-Portable Defaults
```
Empirically tune across target devices.
Balance average performance vs worst-case.
41% speedup from data-driven tuning vs hand-picked values.
```

### 6. Browser-Specific Concerns
```
Chrome (Dawn): best performance, most stable
Firefox (wgpu): much slower (1 tok/s vs 52 tok/s on M3!)
Safari (WebKit): strict memory limits, good for iOS
Safety checks: 5-42% overhead, minimal for decode
```

### 7. KV-Cache Quantization
```
q4_0 and q8_0 KV-cache supported.
Dequant during attention (reuse matmul routines).
Main benefit: MEMORY reduction (2x for q8, 4x for q4).
Performance impact: minimal.
```

---

## IMPLEMENTATION PRIORITY FOR INFERNIX WebGPU

```
TIER 1:
  - Static memory planning (arena pattern)
  - Template-based kernel generation
  - Matrix-vector kernel (register dequant)
  - Matrix-matrix kernel (shared memory dequant)
  - FlashAttention decode variant

TIER 2:
  - Device-specific tuning parameters
  - Pipeline caching
  - Subgroup operations (when available)
  - Subgroup matrix (tensor core equivalent)
  - Quantized KV-cache

TIER 3:
  - FlashAttention prefill variant
  - FlashDecoding optimization
  - SSM support (convolutions, prefix scans)
  - Multi-GPU (WebGPU device enumeration)
  - Browser-specific optimizations
```

---

## COMPARISON TABLE

```
Feature              LlamaWeb    WebLLM     Transformers.js
Available Models     177,691     400        41,632
Memory Usage         Baseline    +49%       +41%
Decode Performance   Baseline    -35%       -41%
Weight Formats       23          6          7
Kernel Library       Templated   TVM        ONNX
Dequant Strategy     Register    Shared Mem ONNX kernels
KV-Cache Quant       q4/q8       No         No
Prefill Performance  -21-51%     Baseline   Better
Backend              Custom WGSL TVM codegen ONNX Runtime
```
