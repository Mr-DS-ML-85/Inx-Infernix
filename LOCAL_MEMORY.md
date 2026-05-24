# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 13:15 (v14)

## Current Status: 54.5 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ZERO CORRUPTION, FUSED GATE+UP

### CRASH RECOVERY STATE
- **Branch:** master (3 prior commits + 1 new: fused gate+up)
- **Commit 1:** `6d024c7` — clean rewrite + Q6_K dequant fix + MITM debug · 33→41 tok/s
- **Commit 2:** `087a4f6` — num_blocks fix for re-quantized path · 41→43 tok/s
- **Commit 3:** `f2e6f97` — cleanup: removed LOAD debug, verified formulas
- **Status:** Fused gate+up GEMV working, 54.5 tok/s, all MITM checks pass

### This Session Progress
- **42.8 → 54.5 tok/s (+27%)** by wiring `gemv_fused_gate_up_q5_0` kernel into forward pass
- Replaces: gate GEMV (1 launch) + up GEMV (1 launch) + silu_mul (1 launch) = 3 launches per layer
- With: fused gate+up+silu_mul = 1 launch per layer
- Total: 24 layers × 2 launches saved = 48 launches eliminated per token
- Fallback path preserved for non-Q5_0 format combos

### Bottleneck Analysis
- Per-layer time: ~0.019ms (was ~0.022ms before fusion)
- Total forward: ~0.456ms × 24 layers + overhead ≈ 18.3ms/tok
- Launch count: ~336 per token (was ~384)

### Files Modified This Session
- `crates/infernix-engine/src/llama_cuda.rs` — added `gpu_fused_gate_up()`, wired into forward pass
- `LOCAL_MEMORY.md` — crash recovery

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 2
```

### Next Optimizations (from local_memory_2.md work order)
1. **Quantize Q/K/V/O f32 → Q8_0** — ~296 MB/token savings, existing dp4a Q8_0 GEMV reused
2. **FUSE QKV + RoPE + cache write** — eliminate 72 launches/token (3×24 layers)
3. **REGISTER-ONLY Q4_K GEMV** — eliminate shared memory round-trip
4. **CUDA Graphs** — 0.5ms savings only, not bottleneck
5. **Concurrent streams (Q/K/V)** — +42% on discrete GPU, after fused ops
