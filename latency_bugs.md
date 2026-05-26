
    ═══════════════════════════════════════════════════════════════
      LATENCY BUG REPORT — infernix-rs vs theoretical limits
    ═══════════════════════════════════════════════════════════════

    MODEL: Qwen2.5-0.5B Q4_K_M (371 MB, 24 layers, hidden=896)
    HARDWARE: RTX 4060, 272 GB/s bandwidth, 24 SMs
    CURRENT: 55 tok/s (17.4 ms/tok)
    THEORETICAL BANDWIDTH LIMIT: ~550 tok/s (1.81 ms/tok)
    UTILIZATION: 10.5% of peak bandwidth

    ─── LATENCY BREAKDOWN ───
      CPU kernel launch:  0.6 ms  (312 launches × ~2µs)
      GPU execution:     17.2 ms  (THE BOTTLENECK)
      Argmax:             0.18 ms
      ─────────────────────────
      Total:             17.4 ms  = 55 tok/s

    ─── BUG #1 (CRITICAL): Q4_K GEMV gridDim mismatch ───
      File: crates/infernix-engine/src/llama_cuda.rs:666
      Code: let grid_x = ((rows as u32 + 3) / 4).max(1);

      Kernel gemv_q4k_f32 expects: chunks_per_row = gridDim.x / rows
      When grid_x < rows → chunks_per_row = 0 → DIVISION BY ZERO
      Example: rows=128 (K proj), grid_x=(128+3)/4=32, chunks=32/128=0 → UB

      This may cause incorrect results for K/V projections using Q4_K format.

    ─── BUG #2 (CRITICAL): Q5_0 GEMV — 32× redundant input loads ───
      File: crates/infernix-tensor/src/cuda/kernels/gemv_quant.cu:429-440

      Every thread in every block loads ALL 32 input elements independently:
        float inp[32];  // 8 × float4 loads per thread
      With 256 threads per block, the same 32 floats are loaded 256×.
      For 896-row Q proj: 896 blocks × 256 threads × 32 floats = 7.3M float reads
      Actual data: 896 floats = 3.5 KB. Read amplification: 2097×

      FIX: Load input once into shared memory, have all threads read from smem.

    ─── BUG #3 (CRITICAL): 1 row per block → massive block count ───
      File: llama_cuda.rs:698
      Code: let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), ... }

      Q5_0 GEMV launches 1 block per output row.
      FFN gate+up: 4864 blocks, each with 256 threads = 1.25M threads
      Down proj:   896 blocks × 256 threads
      Q proj:      896 blocks × 256 threads

      Per block, each warp processes only 28/8=3.5 Q5_0 blocks = 112 weights.
      GPU has 24 SMs, can run ~96 blocks concurrently.
      4864 blocks / 96 = 50 waves. Each wave does ~112 ops/warp.

      The GPU spends more time scheduling blocks than computing.

    ─── BUG #4 (HIGH): LM head = 272 MB f16 read every token ───
      LM head: 151936 × 896 × 2 bytes = 272 MB (55% of all weight reads!)
      Launched as gemv_f16 with grid=(151936, 1, 1) → 151,936 blocks
      At 272 GB/s: 1.0 ms minimum. With poor utilization: ~5-8 ms actual.

      FIX: Quantize LM head to Q8_0 (68 MB) or Q5_0 (42 MB).

    ─── BUG #5 (HIGH): No concurrent streams for Q/K/V ───
      All projections launch sequentially on one stream.
      llama.cpp gets +42% speedup with concurrent streams on discrete GPUs.
      Q/K/V can be independent → 3 streams → near 3× throughput on small GEMVs.

    ─── BUG #6 (MODERATE): f32 KV cache = 805 MB ───
      KV cache allocated as f32 (4 bytes/element).
      f16 would halve to 402 MB → less VRAM, faster attention reads.
      At seq_len=64, attention reads: 24 layers × 2 heads × 64 × 64 × 4 = 0.75 MB
      But at seq_len=2048: 24 × 2 × 2048 × 64 × 4 = 24 MB per token.

    ─── BUG #7 (MODERATE): Kernel count per token ───
      13 kernels/layer × 24 layers + lm_head + argmax = 314 kernel launches
      Even with CUDA Graphs (which ARE working), each kernel is tiny.

      The GEMV kernel per-row work:
        Q5_0 896×896: 28 blocks/row, 8 warps → 3.5 blocks/warp = 112 weights
        Q4_K 896×4864: 19 blocks/row → 2.4 blocks/warp = 76 weights (dp4a)

      Compare to llama.cpp: each warp processes 256-512 weights (much more work).

    ═══════════════════════════════════════════════════════════════
      PRIORITY FIX LIST (ordered by impact)
    ═══════════════════════════════════════════════════════════════

      P0: Load input to shared memory in Q5_0 GEMV (eliminate 32× read amp)
      P0: Fix Q4_K grid dimension bug (correctness issue)
      P1: Process 4+ rows per GEMV block (reduce block count 4-8×)
      P1: Quantize LM head to Q8_0 or Q5_0 (save 200+ MB/token reads)
      P2: Concurrent streams for Q/K/V projections
      P2: f16 KV cache
      P3: Fused all-QKV kernel (one launch for Q+K+V+O projections)
      P3: Persistent kernel (single kernel for entire layer)