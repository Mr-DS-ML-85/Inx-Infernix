# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 14:00 (v17)

## Current Status: 55.4 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — +68% from baseline

### CRASH RECOVERY STATE
- **Branch:** master (5 commits)
- **Latest:** `047e293` — fused RoPE K + cache store
- **Status:** All MITM verified, zero corruption

### Progress
| Step | Change | Before | After | Delta |
|------|--------|--------|-------|-------|
| Rewrite | Clean rewrite + Q6_K fix + MITM | 33.0 | 42.8 | +30% |
| Fused gate+up | gemv_fused_gate_up_q5_0 | 42.8 | 54.5 | +27% |
| Fused rope+store | rope_and_store_cache_f32 | 54.5 | 55.4 | +2% |
| **Total** | | **33.0** | **55.4** | **+68%** |

### Bottleneck Breakdown (per token)
- **LM head:** 519 MB f32, 24% of total time. Q8_0 was 43% slower. Stays f32.
- **FFN GEMVs:** 6.9 MB/layer × 24 = 166 MB (gate+up fused, down separate)
- **QKV proj:** 0.69 MB/layer × 24 = 16.6 MB (separate launches)
- **fwd_queue:** 0.49ms (312 launches × ~1.6µs CPU submission)
- **gpu_sync:** 16.7ms (actual kernel execution)
- **argmax:** 0.15ms

### Next Optimization Opportunities (diminishing returns)
1. **Fused Q5_0 QKV kernel** — 3 GEMVs → 1, saves 48 launches (~77µs). Need new .cu file.
2. **Register-only GEMV** — eliminate smem round-trip in Q5_0 kernel
3. **CUDA Graphs** — only 0.5ms savings (not bottleneck)
4. **Fused residual+norm+RoPE** — 3 launches → 1 per layer
5. **Quantize LM head** — Q8_0 was 43% slower, need different approach (Q4_K with 256-row tiling?)

### Per-Layer Flow (13 launches × 24 = 312)
1. attn_norm (RMSNorm)
2. Q proj GEMV (Q5_0, 896×896)
3. K proj GEMV (Q5_0, 128×896)
4. V proj GEMV (Q8_0, 128×896)
5. RoPE Q (in-place)
6. RoPE K + store K (fused)
7. Store V
8. Attention decode
9. O proj GEMV (Q5_0, 896×896)
10. FFN residual+norm (fused)
11. Gate+Up fused GEMV (Q5_0, 4864×896)
12. Down proj GEMV (Q5_0, 896×4864)
13. Add residual

### Weight Formats
| Weight | Format | Rows×Cols | Weight MB |
|--------|--------|-----------|-----------|
| Q proj | Q5_0 | 896×896 | 0.53 |
| K proj | Q5_0 | 128×896 | 0.08 |
| V proj | Q8_0 | 128×896 | 0.08 |
| O proj | Q5_0 | 896×896 | 0.53 |
| gate | Q5_0 | 4864×896 | 2.86 |
| up | Q5_0 | 4864×896 | 2.86 |
| down | Q6_K→Q5_0 | 896×4864 | 2.86 |
| LM head | F32 | 151936×896 | 519.3 |

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```
