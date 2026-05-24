# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 14:00 (v17)

## Current Status: 55.4 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ZERO CORRUPTION

### CRASH RECOVERY STATE
- **Branch:** master (6 commits)
- **Latest:** `b1f425b` — bottleneck analysis docs
- **Status:** All MITM verified clean, all formulas verified, 55.4 tok/s (+68%)

### Progress This Session
| Step | Change | Before | After | Delta |
|------|--------|--------|-------|-------|
| Rewrite | Clean rewrite + Q6_K fix + MITM | 33.0 | 42.8 | +30% |
| Fused gate+up | 3 launches → 1 per layer | 42.8 | 54.5 | +27% |
| Fused rope+store | RoPE K + cache store fused | 54.5 | 55.4 | +2% |
| Format-aware | 23 → 14 modules loaded | — | — | — |
| **Total** | | **33.0** | **55.4** | **+68%** |

### Per-Token Breakdown (18.5ms GPU, 0.5ms launch)
- fwd_queue: 0.502ms (312 launches × ~1.6µs)
- gpu_sync: 18.504ms (kernel execution)
- argmax: 0.15ms
- Per-layer: ~0.77ms (13 launches)
- LM head: ~2ms (519 MB f32, 24% of total)

### GEMV Kernel Analysis (Q5_0)
- Already register-only for Q8 quantization (my_q8[8] in registers)
- Shared memory: only 128 bytes for warp reduction (not a bottleneck)
- Block pattern: 8 warps, each iterates num_blocks/8 times
- Per-iteration: 8 float4 loads + 1 __ldg + amax + 8 dp4a ops
- Weight reads dominate: gate+up 2.93 MB, down 2.87 MB per layer

### Key Finding: LM Head is 24% of Total Time
- 151936×896 f32 = 519 MB
- At 50% BW: 4.0 ms per token
- Q8_0 was 43% slower (rejected earlier)
- Could try Q5_0 for LM head — per-block overhead might be less for 151936 rows

### Next Optimizations (by impact)
1. **Concurrent streams Q/K/V** — research shows +42% on discrete GPU
2. **Fused QKV kernel Q5_0** — save 2 input quantizations per layer (~10%)
3. **LM head Q5_0** — test if Q5_0 is faster than f32 for 151936 rows
4. **Fuse V store into V GEMV** — save 24 launches
5. **Register-only GEMV** — already done in Q5_0 kernel

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 2
```
