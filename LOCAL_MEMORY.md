# infernix-rs Local Memory — RECOVERY POINT 2026-05-24 13:30 (v15)

## Current Status: 55.4 tok/s (Qwen 0.5B Q4_K_M, RTX 4060) — ZERO CORRUPTION

### CRASH RECOVERY STATE
- **Branch:** master (5 commits)
- **Latest:** `047e293` — fused RoPE K + cache store · 54.5→55.4 tok/s
- **Status:** All MITM verified clean

### Progress
| Step | Change | Before | After | Delta |
|------|--------|--------|-------|-------|
| Rewrite | Clean rewrite + Q6_K fix | 33.0 | 42.8 | +30% |
| Fused gate+up | gemv_fused_gate_up_q5_0 | 42.8 | 54.5 | +27% |
| Fused rope+store | rope_and_store_cache_f32 | 54.5 | 55.4 | +2% |
| **Total** | | **33.0** | **55.4** | **+68%** |

### Bottleneck Analysis
- fwd_queue: 0.502ms (launch overhead, ~312 launches)
- gpu_sync: 18.5ms (kernel execution, 97% of time)
- argmax: 0.165ms
- Total: ~19.2ms → 55.4 tok/s
- **Real bottleneck is kernel execution, not launch overhead**

### Per-Layer Flow (13 launches × 24 layers = ~312)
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

### Weight Formats (measured)
| Weight | Format | Rows×Cols | Blocks/Row |
|--------|--------|-----------|------------|
| Q proj | Q5_0 | 896×896 | 28 |
| K proj | Q5_0 | 128×896 | 28 |
| V proj | Q8_0 | 128×896 | 28 |
| O proj | Q5_0 | 896×896 | 28 |
| gate | Q5_0 | 4864×896 | 28 |
| up | Q5_0 | 4864×896 | 28 |
| down | Q6_K→Q5_0 | 896×4864 | 152 |
| LM head | F32 | 151936×896 | — |

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
```
