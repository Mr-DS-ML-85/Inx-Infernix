# infernix-rs Local Memory — RECOVERY POINT 2026-06-04 (CORRECTNESS)

## CRITICAL: The engine NEVER produced correct output. "120 tok/s" was a broken
## pipeline (MITM only checked NaN, never correctness vs a reference).

### Session 2026-06-04 — fixed CORRECTNESS (CPU path now fully works)

**CPU forward (`llama.rs`) now generates correct text:**
`"The capital of France is"` -> `" Paris. It is the largest city in"` (Paris rank 0).
Use it as the ORACLE: `INFERNIX_CPU_ORACLE=1` (+ `INFERNIX_CPU_TRACE=1`) on `infernix run -t raw`.

**Bugs fixed (each was real, verified vs CPU oracle / unit tests):**
1. `chat_template.rs` + `main.rs`: ChatML template (was generic "system: ..."); use
   GGUF `eos_token_id` (151645) not tokenizer `</s>` (was wrong 128247).
2. Qwen2 QKV bias was never loaded/applied (GPU `llama_cuda.rs` + CPU `llama.rs`).
3. `cpu.rs from_q5_0`: wrong element order (was 2j/2j+1; canonical = j / j+16).
4. `cpu.rs from_q6_k`: was sequential nibble; canonical group-based layout.
5. `ops.rs sdpa`: added causal mask (was bidirectional).
6. **`ops.rs sdpa` Q/K/V layout: was [batch][head][seq][dim], data is
   [batch][seq][head][dim]. THE big CPU bug (only hurt multi-token prefill).**
7. GPU `gemv_unified.cu dot_q50`: wrong qh-bit (l*8 vs l*4) + wrong activation
   pairing. Rewrote to scalar j/j+16 (matches CPU). q_proj 2.05 -> 4.48 (CPU 4.61).
8. GPU `dot_q80`: signed weight bytes not masked before packing -> sign-extension
   corrupted dp4a. Added `& 0xFF`.
9. GPU `dot_q6k`: completely wrong block offsets (d@0 instead of @208) -> NaN.
   Rewrote to canonical Q6_K. Use native Q6_K (load_quant Q6_K compat = cols%256==0),
   no lossy Q5_0 requant.
10. GPU Q6_K used a GLOBAL activation scale -> massive-activation outlier crushed
    normals. Switched to per-256-block cooperative Q8 (dot_q6k takes my_q8).

**GPU STATUS: layers 0-1 match CPU exactly (q/k/v/o/gate/up/down). Diverges at
layer 2+ (the "massive activation" forms in dims [62,490], reaching ~1500 on CPU
but only ~77 on GPU). Likely remaining: Q8 activation-quant precision OR a subtle
bug in the deep-layer GEMV. NEXT: per-ELEMENT GPU-vs-CPU compare at layer 2 q_proj
(GPU 3.54 vs CPU 5.17) — find where the 30% gap comes from.**

**dp4a NOTE:** dot_q50/dot_q6k are currently SCALAR (correct but slow). Re-optimize
to dp4a AFTER full correctness, matching llama.cpp vecdotq.cuh exactly.

---

# infernix-rs Local Memory — RECOVERY POINT 2026-05-27 (Eid break)

## Current Status: 128.3 tok/s (Qwen 0.5B Q4_K_M, RTX 4060)

### What Was Done This Session

#### 1. Investigated Fused QKV Not Working
- **Root cause found:** V projection is Q8_0, Q/K are Q5_0. The fused QKV condition requires ALL three to be Q5_0 → fails for Q4_K_M models.
- GGUF Q4_K_M stores: Q=Q5_0, K=Q5_0, V=Q8_0 (confirmed via debug print)
- The fused path is NEVER taken for Q4_K_M — falls back to 3 separate GEMV launches via unified kernel.

#### 2. Tried Forcing Q8_0→Q5_0 Re-quantization (FAILED)
- Changed `load_quant` to force Q8_0 re-quantize to Q5_0
- **Result: REGRESSION 136.5→105.3 tok/s** — Q8_0 is actually FASTER than Q5_0 (simpler dequant: just multiply by scale, no bit manipulation)
- **Reverted immediately.** Q8_0 stays as Q8_0.

#### 3. Wrote Mixed-Format Fused QKV Kernel (FAILED)
- Created `gemv_fused_qkv_mixed.cu` — handles Q5_0 (Q,K) + Q8_0 (V)
- Added `gpu_fused_qkv_mixed()` Rust function and dispatch in both forward paths
- **Result: REGRESSION to 120.1 tok/s** — the fused kernel uses 1 row per block (1152 blocks total), while the unified kernel already does 8 rows per block (112 blocks for Q, 16 for K/V). The fused kernel is 10x LESS efficient in grid utilization.
- **Reverted dispatch, kept kernel file** (might be useful later with multi-row version)

#### 4. Discovered Unified Kernel Already Does Multi-Row
- `gemv_unified.cu` Path A (Q5_0/Q8_0): 8 rows per block, 256 threads, 1 warp per row
- Grid: `(rows+7)/8` blocks. For Q projection (896 rows): 112 blocks.
- **This is already the right approach.** The fused QKV kernel was a dead end.

#### 5. Found the Real Bottleneck: Redundant Q8 Quantization
- Each of 8 warps in a block independently quantizes the SAME input to Q8
- The input is identical for all rows → Q8 quantization is done 8x redundantly
- Q8 quantization is ~60% of total compute per GEMV block
- **Fix: Pre-quantize once in shared memory, share across all warps**

#### 6. Implemented Pre-Quantization Optimization (IN PROGRESS)
- Modified `gemv_unified.cu` Path A:
  1. All 256 threads load input to shared memory
  2. All warps cooperate to pre-quantize: each warp handles blocks warp_id, warp_id+8, etc.
  3. Per-block amax via warp reduction, quantize to Q8, store to shared memory
  4. __syncthreads()
  5. All warps read pre-quantized Q8 and d_in from shared memory
  6. Do dot product with weights
- **Shared memory layout:** `s_input[cols]` (float) + `s_q8[cols]` (int8) + `s_din[num_blocks]` (float)
- **NOT YET BUILT OR TESTED** — need to update Rust dispatch for new smem size

### What Needs To Be Done Next

#### IMMEDIATE: Finish Pre-Quantization
1. **Update smem size in Rust dispatch** (`llama_cuda.rs` line ~730):
   ```rust
   // OLD: (cols as u32) * 4
   // NEW: (cols as u32) * 4 + ((cols as u32 + 3) & !3) + (blocks_per_row as u32) * 4
   // = cols*5 + blocks*4 (for cols=896, blocks=28: 4592 bytes)
   ```
2. **Build and test** — expect improvement since Q8 quantization was 60% of compute
3. **Verify MITM correctness** — the pre-quantized Q8 must produce identical results

#### AFTER PRE-QUANT: Next Optimizations
- **Fuse gate+up with down** — currently separate launches, could share intermediate buffer
- **CUDA Graphs** — REMOVED/BROKEN, don't bother
- **cuBLAS** — REMOVED per user request
- **Multi-row Q4_K GEMV** — unified kernel does 1 row/block for Q4_K, could do 4

### Architecture Understanding

#### Per-Layer Kernel Launches (forward_decode path)
1. RMSNorm (1 launch)
2. Q GEMV via unified (1 launch, 112 blocks, 8 rows/block)
3. K GEMV via unified (1 launch, 16 blocks)
4. V GEMV via unified (1 launch, 16 blocks) — Q8_0 format
5. RoPE Q (1 launch)
6. Fused RoPE K + store K (1 launch)
7. Store V to cache (1 launch)
8. Flash attention decode (1 launch)
9. O projection GEMV (1 launch)
10. Fused residual + RMSNorm (1 launch)
11. Fused gate+up GEMV (1 launch, 224 blocks)
12. Down GEMV (1 launch, 112 blocks)
13. Add residual (1 launch)
= 13 launches × 24 layers = 312 launches

#### Timing Breakdown
- CPU-side launch: ~0.015ms/layer × 24 = 0.36ms
- GPU sync (real execution): 7.07ms
- Embed: 0.38ms, Argmax: 0.17ms
- Total: ~7.6ms → 128 tok/s

#### Weight Data Per Token (24 layers)
- Q: 896×896 Q5_0 = 551KB
- K: 128×896 Q5_0 = 79KB
- V: 128×896 Q8_0 = 121KB
- O: 896×896 Q5_0 = 551KB
- gate+up: 1792×896 Q5_0 = 1103KB
- down: 896×4864 Q5_0 = 2987KB
- LM head: 151936×896 Q5_0 = 93.6MB
- Total: ~220MB/token
- Theoretical min at 272 GB/s: 0.81ms
- Actual: 7.07ms → 11.5% bandwidth utilization

### Files Modified This Session
- `crates/infernix-engine/src/llama_cuda.rs` — added `gpu_fused_qkv_mixed()` function, debug prints (removed), dispatch changes (reverted to baseline)
- `crates/infernix-tensor/src/cuda.rs` — added `GEMV_FUSED_QKV_MIXED_KERNEL` constant + loading
- `crates/infernix-tensor/src/cuda/kernels/gemv_fused_qkv_mixed.cu` — NEW file, mixed Q5_0+Q8_0 fused QKV kernel
- `crates/infernix-tensor/src/cuda/kernels/gemv_unified.cu` — **MODIFIED Path A** with pre-quantization optimization (NOT YET TESTED)

### Build & Test
```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo build --release --features cuda
./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 32
INFERNIX_DEBUG_MITM=1 ./target/release/infernix bench ~/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --seq-len 2
```

### Key Lessons Learned
1. **Q8_0 is faster than Q5_0** — simpler dequant (just multiply by scale). Never re-quantize Q8_0→Q5_0.
2. **Fused kernels must match grid efficiency** — fused QKV with 1 row/block is 10x worse than unified with 8 rows/block.
3. **The unified kernel already does multi-row** — don't duplicate work with separate fused kernels.
4. **Q8 quantization is the hot spot** — 60% of GEMV compute for small hidden_dim (896).
5. **Pre-quantize once, share across warps** — the key optimization for multi-row GEMV.
