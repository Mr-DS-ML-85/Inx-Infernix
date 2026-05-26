# infernix-rs Local Memory — RECOVERY POINT 2026-05-26 (v19)

## Current Status: 56.3 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — F16 LM HEAD

### CRASH RECOVERY STATE
- **Branch:** master
- **Status:** All MITM verified, all formulas verified, 56.3 tok/s

### Progress This Session
| Step | Change | Perf |
|------|--------|------|
| Baseline | Fused ops from previous sessions | 55.4 |
| **F16 LM head** | **544MB→272MB, gemv_f16 kernel** | **56.3** |
| CUDA Graphs | warmup added but segfault on capture — deferred | N/A |

### F16 LM Head Implementation
- LM head: 151936x896 f16 = 259MB (was 544MB f32)
- New kernel: `gemv_f16.cu` — reads ushort, manual f16→f32, float2 input loads
- cudarc `f16` feature enabled for `CudaSlice<half::f16>`
- `host_to_device_f16()` added to CudaContext
- 33% GPU sync reduction (22.8ms → 17.1ms)

### CUDA Graphs Status (DEFERRED)
- Root cause found: CUDA 900 = forbidden op during capture (PTX JIT, sync memcpy)
- Warmup phase implemented (JIT-compiles all PTX before capture)
- Segfault on actual capture: forward_decode uses raw pointers that conflict with capture closure
- Impact: only 0.5ms savings — NOT the bottleneck
- Decision: defer until after quantized Q/K/V and concurrent streams

### Bottleneck Analysis (current)
- LM head: 272 MB f16 = 1ms at 272 GB/s
- Per-layer: gate+up (2.86 MB Q5_0) + down (2.86 MB Q5_0) = 5.72 MB
- 24 layers × 5.72 MB = 137 MB/token
- Total weight reads: ~272 + 137 = ~409 MB/token
- GPU sync: 17.1ms → bandwidth utilization: 409/17.1ms/272GB/s = 8.8%

### Remaining Optimizations (by impact)
1. **Concurrent streams Q/K/V** — +42% on discrete GPU (research confirmed)
2. **Fused QKV kernel Q5_0** — save 48 launches + share Q8 quantization
3. **Quantized Q/K/V projections** — f32→Q8_0 saves bandwidth
4. **CUDA Graphs** — only 0.5ms, needs deeper raw pointer refactor

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```

### Key Files Modified
- `crates/infernix-tensor/src/cuda/kernels/gemv_f16.cu` — NEW: f16 GEMV kernel
- `crates/infernix-tensor/src/cuda.rs` — GEMV_F16_KERNEL const, host_to_device_f16
- `crates/infernix-tensor/Cargo.toml` — cudarc f16 feature
- `crates/infernix-engine/src/llama_cuda.rs` — lm_head: CudaSlice<half::f16>, gpu_lm_head uses gemv_f16
