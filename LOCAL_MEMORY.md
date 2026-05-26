# infernix-rs Local Memory — RECOVERY POINT 2026-05-26 (v20)

## Current Status: 77 tok/s (13.0ms/tok) — Qwen 0.5B Q4_K_M, RTX 4060

### CRASH RECOVERY STATE
- **Branch:** master
- **Status:** Fused QKV kernel working, all MITM verified, 77 tok/s
- **CUDA Graphs:** Working (capture at pos=2, replay for subsequent tokens)

### Fixes Applied This Session
| Step | Change | Perf |
|------|--------|------|
| Baseline | Previous session end | 55.4 tok/s |
| Q5_0 shared memory | Load input to SMEM per-block (eliminate 32x read amp) | ~77 tok/s |
| Multi-row f16 LM head | 4 rows/block + shmem input | included above |
| Fused QKV kernel | gemv_fused_qkv_q5_0 — 1 launch for Q/K/V (saves 48 launches) | included |

### Bottleneck Analysis
- **GPU sync: 12.7ms** (actual kernel execution, NOT a sync bug)
- **Weight reads: ~497 MB/token** (223MB layers + 272MB LM head)
- **Bandwidth utilization: ~15% of 272 GB/s** (42 GB/s effective)
- **Theoretical max: 547 tok/s** (497MB / 272 GB/s = 1.83ms)
- **777 tok/s target is PHYSICALLY IMPOSSIBLE** (needs 385 GB/s > 272 GB/s peak)

### Key Files Modified
- `crates/infernix-tensor/src/cuda/kernels/gemv_q5_0.cu` — shared memory input
- `crates/infernix-tensor/src/cuda/kernels/gemv_fused_qkv_q5_0.cu` — NEW fused QKV
- `crates/infernix-tensor/src/cuda.rs` — GEMV_FUSED_QKV_Q5_0_KERNEL const + load
- `crates/infernix-engine/src/llama_cuda.rs` — gpu_fused_qkv() + wiring in forward_decode + graph

### Research Findings (llama.cpp MMVQ)
- ncols_dst=1-8, rows_per_block=1-4, VDR=2-4 (thread coarsening)
- Fused Q+K+V (ncols_dst=3): saves input reads, 48 launches
- Fused gate+up (SwiGLU): saves 24 launches
- Activation quantization to Q8_1 done in-register
- RTX 4060: 32MB L2 cache, CC 8.9
- Key files: mmvq.cu, vecdotq.cuh, common.cuh

### Next Optimizations (by impact)
1. **Increase rows_per_block in Q5_0 GEMV** — current: 1 row/block, try 4 (like llama.cpp)
2. **Quantize LM head to Q5_0** — 272MB f16 → ~136MB Q5_0 (50% savings, was 43% slower before but that test was buggy)
3. **f16 KV cache** — halve 805MB → 402MB (need new attn kernel)
4. **Profile with ncu** — find where 12ms is actually spent
5. **Concurrent CUDA streams** — overlap independent ops

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 4
```

### CUDA Graph Notes
- Bug1: ctx.default_stream() = stream0 forbidden for capture → use ctx.new_stream()
- Bug2: cudarc event_tracking=true + new_stream() makes device_ptr() call stream.wait() on uncaptured events → ctx.disable_event_tracking()
- Capture at pos=2, replay for subsequent tokens. Saves ~0.5ms CPU launch overhead.

### Fused QKV Kernel Details
- Takes 3 separate Q5_0 weight buffers (q_data, k_data, v_data)
- Loads input into shared memory ONCE (3584 bytes for cols=896)
- Grid: (q_rows + 2*kv_rows, 1, 1) = (1152, 1, 1) for Qwen 0.5B
- Block: (256, 1, 1) = 8 warps
- Each block determines which projection (Q/K/V) based on blockIdx.x
- Writes to 3 separate output buffers
- Falls back to separate GEMVs if formats differ
