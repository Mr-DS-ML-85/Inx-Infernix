# infernix-rs Local Memory — SAVE POINT 2026-05-23 (v7)

## Current Status: 33 tok/s (Qwen 0.5B Q4_K_M, RTX 4060)

### Bugs Fixed This Session
1. **Module name mismatch**: `gemv_f32` → `gemv_f32_base` (LM head/argmax crash)
2. **Q5_0 compile error**: Added `typedef unsigned int uint32_t` to gemv_q5_0.cu
3. **Q4_0/Q4_1/Q5_1 garbage output**: Fallback path passed quantized bytes to f32 GEMV kernel
4. **O_reg[16] overflow**: Changed to O_reg[64] in all 4 flash_attn kernels (safe for head_dim≤512)
5. **Format-aware kernel loading**: Only compiles/loads kernels the model actually needs
6. **Module fallback**: All `get_module()` calls have fallback chains (e.g., gemv_f32_base → gemv_f32)
7. **Shared memory conflict**: Q6_K kernel in gemv_quant.cu used `float smem[]` conflicting with Q8_0's `char smem[]` — fixed to `char smem_q6k[]`
8. **IQ type handling**: IQ2_XXS/IQ2_XS etc now fall through to F32 dequant correctly in format detection

### Key Findings This Session
1. **Q8_0 LM head is SLOWER than f32**: 151936 rows × 896 cols → 42ms vs 29ms (f32). Per-block overhead (quantize input + dp4a) dominates when cols is small (896). f32 with float4 vectorized loads is faster.
2. **Q6_K/Q2_K re-quantization to Q8_0 is counterproductive**: Q2_K is 0.33 B/w, Q6_K is 0.82 B/w, Q8_0 is 1.06 B/w — re-quantizing makes weights BIGGER.
3. **Mixed quant model**: Qwen 0.5B Q4_K_M uses Q8_0 (Q/K/O/gate/up), Q2_K (v_proj/down in some layers), Q6_K (down in others), and IQ2_XXS (U14 dtype — falls to f32).
4. **CUDA graph capture**: `per_thread_stream` (0x2) + THREAD_LOCAL capture mode works but captures pos=0 state. Need variable-aware graphs or piecewise capture.
5. **Weight data per token**: ~450MB (all layers + LM head), theoretical minimum = 1.6ms at 272 GB/s

### Performance Optimizations Applied
- `set_graph_capture_mode(true)` during forward: skips bind_to_thread + event sync per launch
- Q5_0 kernel: float4 vectorized input, register-only Q8, dp4a, __ldg weights, #pragma unroll
- Forward pass: 0.54ms (async kernel queuing)
- Format-aware kernel loading with debug logging
- MFKL (Model Format-based Kernel Loading) with format count display

### Benchmark (Qwen 0.5B Q4_K_M, seq-len 32)
- Forward: 0.559ms (async queuing)
- Argmax: 29.843ms (GPU execution + D2H sync)
- Total: 30.448ms = 33 tok/s
- Bandwidth: ~450MB / 30ms = 15 GB/s = 5.5% of 272 GB/s peak

### Weight Distribution (Qwen 0.5B Q4_K_M)
- Attention Q/K/O: Q8_0 (896×896, 896×128)
- Attention V: Q2_K (some layers), Q8_0 (other layers)
- FFN gate/up: Q8_0 (896×4864)
- FFN down: Q6_K/Q2_K (4864×896) — falls back to f32 dequant (cols=896 not %256)
- LM head: f32 (151936×896 = 544MB) — tied embeddings, loaded from token_embd.weight

### CUDA Graph Status (STILL BROKEN)
- Default stream (0) can't be captured (error 900)
- Per-thread stream (0x2) CAN be captured with THREAD_LOCAL mode
- Problem: captures pos=0 state, replays with wrong pos
- Need: piecewise graph capture or graph-update API
- vLLM approach: ALL operations on a non-default blocking stream, piecewise CUDA graph capture

### Remaining Performance Gaps vs 600 tok/s target
1. **No CUDA graphs**: 384 kernel launches × ~15µs overhead = 5.8ms (19% of total)
2. **No kernel fusion**: Each layer does 16 separate launches
3. **LM head f32**: 544MB of scalar loads (Q8_0 slower for this dim)
4. **Bandwidth utilization**: Only 5.5% (need 48%+ for 600 tok/s)
5. **FFN down weights**: f32 dequant wastes 4x memory vs quantized path

### Build & Test
```bash
cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```
