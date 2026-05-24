# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 14:15 (v18)

## Current Status: 55.4 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ZERO CORRUPTION

### CRASH RECOVERY STATE
- **Branch:** master (8 commits)
- **Latest:** `ae89f50` — reduced per-layer logging
- **Status:** All MITM verified, all formulas verified, 55.4 tok/s (+68%)

### Progress This Session
| Step | Change | Perf |
|------|--------|------|
| Baseline | Rewrite + Q6_K fix + MITM | 33 → 42.8 |
| Fused gate+up | 3 launches → 1 per layer | 42.8 → 54.5 |
| Fused rope+store | RoPE K + cache fused | 54.5 → 55.4 |
| Format-aware | 23 → 14 modules | ~same |
| Logging fix | pos<=1 → pos==0 | ~same |
| **Total** | | **33 → 55.4 (+68%)** |

### Bottleneck Analysis
- LM head: 519 MB f32 = 24% of total (Q8_0 was 43% slower)
- gate+up: 2.86 MB/layer (4864×896 Q5_0, fused)
- down: 2.86 MB/layer (896×4864 Q5_0, re-quantized from Q6_K)
- Total weight reads: 782 MB/token
- Bandwidth utilization: ~3.3% of 272 GB/s peak

### Remaining Optimizations (by impact)
1. **Concurrent streams Q/K/V** — research +42% on discrete GPU
2. **Fused QKV kernel Q5_0** — save 48 launches + share Q8 quantization
3. **LM head Q5_0** — test with clean code (old test was buggy)
4. **Register-only GEMV** — already done (my_q8 in registers)
5. **CUDA Graphs** — only 0.5ms savings

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 2
```
