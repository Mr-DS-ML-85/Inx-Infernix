# infernix-rs Local Memory — RECOVERY POINT 2026-05-23 17:45 (v10)

## Current Status: 41.1 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ZERO CORRUPTION

### CRASH RECOVERY STATE
- **Branch:** master (rewrite integrated + Q6_K fix, builds clean, MITM verified)
- **What we did:** Fixed Q6_K CPU-side dequant bug that was corrupting down_proj weights at load time
- **Status:** All 24 layers verified clean via MITM debug, 41.1 tok/s

### Bug Fixed This Session
**Root cause: Q6_K CPU-side dequant had wrong byte offsets and scale indexing**
- Old code: `ql=off..off+128, qh=off+128..off+192, scales=off+192..off+204, d=off+204`
- Correct: `ql=off..off+128, qh=off+128..off+192, scales=off+192..off+208, d=off+208`
- Also: scale indexing was `i/32` (groups of 32), should be `i/16` (groups of 16)
- This corrupted ALL Q6_K→Q5_0 re-quantized weights (all 24 down_proj layers)
- NaN appeared from layer 0 down_proj, propagated through all subsequent layers

### MITM Debug Infrastructure Added
- `INFERNIX_DEBUG_MITM=1` — syncs GPU after every kernel, checks every buffer for NaN/inf/zeros
- `INFERNIX_DEBUG_TOKENS=1` — logs per-token timing and layer timings
- Uses raw pointer to ctx to avoid borrow conflicts
- Called via `mitm_check!` macro after every kernel launch in forward()
- Only active when env vars are set — zero overhead in normal runs

### Performance Breakdown (per token, 24.3ms total)
- Embed: 0.005ms
- Forward queue: 0.681ms (kernel launches)
- GPU sync: 23.202ms (kernel execution)
- Argmax: 0.182ms
- Total: 24.328ms → 41.1 tok/s

### Files Modified This Session
- `crates/infernix-engine/src/llama_cuda.rs` — added MITM debug, fixed Q6_K dequant
- `crates/infernix-model/src/gguf.rs` — added get_f32()

### Build & Test
```bash
cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 4
```

### Remaining Bottlenecks
1. GPU sync 23ms = kernel execution for 24 layers (~0.96ms/layer)
2. Forward queue 0.68ms = 384 launches @ ~1.8µs each
3. Argmax 0.18ms = acceptable

### Next Optimizations
1. Fuse QKV proj + RoPE + cache write (72 launches eliminated)
2. Fuse gate+up FFN (single kernel)
3. Register-only Q4_K GEMV
