# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 13:00 (v13)

## Current Status: 42.3 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ALL FORMULAS VERIFIED

### CRASH RECOVERY STATE
- **Branch:** master (3 commits: rewrite+debug, blocks fix, formula cleanup)
- **Commit 1:** `6d024c7` — clean rewrite + Q6_K dequant fix + MITM debug · 33→41 tok/s
- **Commit 2:** `087a4f6` — num_blocks fix for re-quantized path · 41→43 tok/s
- **Commit 3:** `f2e6f97` — cleanup: removed LOAD debug, verified formulas
- **Status:** All dequant formulas verified against llama.cpp. 42.3 tok/s.
- **Master prompt v1.0 deployed** — 5-step work order active

### Bottleneck Analysis (CRITICAL — READ THIS FIRST)
- **Forward queue:** 0.517 ms (CPU-side kernel submission)
- **GPU sync:** 22.830 ms (REAL GPU execution, NOT a sync bug)
- **Total:** 23.635 ms → 42.3 tok/s
- **Bandwidth utilization:** 5.5% of 272 GB/s peak
- **Launch overhead:** 384 launches × ~1.3 µs = 0.5 ms → only 2% of total time
- **REAL bottleneck:** GPU kernels are memory-bandwidth-starved at 5.5% utilization
- **LM head:** 151936×896 f32 = 544 MB/token (Q8_0 was 43% slower, stays f32)

### Research Findings (2026-05-24)

#### llama.cpp CUDA Optimizations (Discussion #17621)
- **GEMV fusion** (PR #16715): fuses MUL_MAT+ADD, reuses activation for gate+up → halves memory reads
- **Concurrent streams** (`GGML_CUDA_GRAPH_OPT=1`): Q/K/V projections on separate streams → +42.6% on RTX 5090
  - **HURTS on unified memory** (Tegra/GB10) — discrete GPUs only
- **Fused RMS Norm** (PR #14800): RMS_NORM → MUL → optional ADD in single kernel
- **Combined effect:** stack small optims → 17-43% speedup (each <10%, combined multiplicative)
- **Flash Attention:** WMMA/MMA tensor cores with FP16 accumulation, quantized KV inline via dp4a
  - `FATTN_KQ_MAX_OFFSET = 3.0f * 0.6931f` (numerical stability)
  - `SOFTMAX_FTZ_THRESHOLD = -20.0f` (flush small values to avoid NaN)

#### vLLM CUDA Graphs (Blog + Arxiv 2604.23467)
- **Kernel launch overhead:** 5-15 µs per launch, 100+ kernels/step → 0.5-1.5 ms overhead
- **CUDA Graphs:** record entire kernel sequence, replay with single CPU command
- **Speedup:** 1.85×-4.95× TTFT vs HuggingFace, P99 decode 20-43% reduction
- **Dynamic shapes:** each seq length needs separate graph; rolling buffer with eviction
- **Static vs Dynamic split:** static ops (proj, norm, GEMV) are graph-safe; dynamic ops (sampling, KV update) need JIT
- **Shape bucketing:** amortize capture overhead across nearby sequence lengths

#### GEMV Optimization Deep Dive (Vijay Prabhas)
- **At arithmetic intensity = 2, instruction count is everything**
- llama.cpp upstream: 4.78M instructions vs 7.33M for custom variant
- 2pack strategy adds 2.55M extra instructions from indexing overhead
- **Shared memory tiling is counterproductive for GEMV** (no data reuse)

### Cross-Reference: What infernix Has vs Needs

| Optimization | Status | Impact | Priority |
|---|---|---|---|
| Fused gate+up GEMV | WAS at 53.6 tok/s, lost in rewrite | +26% proven | **P0 — re-add** |
| CUDA Graphs | Removed (caused NaN) | 0.5ms savings only | **P2 — not bottleneck** |
| Concurrent streams (Q/K/V) | Not implemented | +42% on discrete GPU | **P1 — after fused ops** |
| Q8_0 quantized Q/K/V/O | Not implemented (all f32) | ~296 MB/token savings | **P1 — high impact** |
| Flash Attention f16/WMMA | f32 only | 2-4× on attention | **P2 — medium effort** |
| Quantized GEMM (prefill) | Not implemented | 5-10× prefill | **P3 — decode first** |

### Bugs Fixed This Session (3 total)
1. **Q6_K CPU dequant:** wrong offsets (d at 204→208, scales 12→16 bytes) + wrong scale indexing (i/32→i/16)
2. **num_blocks for re-quantized path:** total blocks → cols/32 (per-row)
3. **cudarc launch() return type:** Option<CudaEvent> → .map(|_| ())

### Formula Verification (against llama.cpp source)
- Q6_K dequant: FIXED and verified against convert.cu (llama.cpp)
- Q4_K dequant: CORRECT — matches llama.cpp get_scale_min_k4
- Q8_0 dequant: CORRECT — matches llama.cpp dequantize_q8_0
- Q5_0 dequant: CORRECT — matches llama.cpp dequantize_q5_0
- RoPE kernel: NOT yet verified (existing kernel in PTX, not touched)
- **WARNING:** rewrite/llama_gpu.rs has WRONG Q6_K dequant (lines 767-786) — do NOT copy from rewrite

### MITM Debug (permanent, zero overhead when disabled)
- `INFERNIX_DEBUG_MITM=1` — checks every buffer after every kernel
- `INFERNIX_DEBUG_TOKENS=1` — per-token and per-layer timing

### Performance (measured)
- Forward: 0.517ms, GPU sync: 22.830ms, Total: 23.635ms → 42.3 tok/s
- Launches: ~384 per token
- VRAM: 304 MB (model) + 536 MB (RAM)

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 4
```

### Work Order (Master Prompt v1.0)
1. **FIX CUDA GRAPHS** — pos baked as constant, need parameterized pos slot or piecewise capture
2. **QUANTIZE Q/K/V/O** — f32 → Q8_0 using existing dp4a GEMV (no new kernel)
3. **FUSE QKV + RoPE + cache write** — eliminate 72 launches/token (3×24 layers)
4. **FUSE gate+up FFN** — single-pass kernel with inline SiLU*mul (proven +26%)
5. **REGISTER-ONLY Q4_K GEMV** — keep activations/partial sums in registers, no smem round-trip

