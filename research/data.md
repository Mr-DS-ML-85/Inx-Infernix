Research Report: Infernix Core Technologies

  1. TurboQuant (ICLR 2026, Google Research)

  What it does: KV cache compression using PolarQuant (stage 1) + QJL (stage 2). Achieves 4.5x compression with near-zero accuracy loss.

  Algorithm:
  1. Hadamard rotation — applies Walsh-Hadamard transform to make each coordinate approximately Gaussian
  2. Lloyd-Max quantization — optimal scalar quantization for Gaussian distributions (3-bit or 4-bit codebook)
  3. Quantized Johnson-Lindenstrauss (QJL) — compresses the quantization constants themselves, eliminating the 1-2 bit overhead per block

  Current status in infernix: turboquant.rs (109 lines) — REAL but incomplete. Has working Lloyd-Max codebook + bit-packing. Missing: Hadamard rotation (assumes input is already Gaussian), no per-head adaptive scaling, no QJL
   stage.

  Key gap: The real TurboQuant paper's key insight is that QJL eliminates the memory overhead of storing quantization constants. The current implementation skips this entirely.

  ---
  2. DFlash (arXiv:2602.06036, z-lab)

  What it does: Uses a lightweight block diffusion model as a draft model for speculative decoding. Generates K draft tokens in a single forward pass (parallel, not autoregressive), then verifies against the target model.

  Algorithm:
  1. Block diffusion draft — starts from noise, runs T reverse diffusion steps with cross-attention to context
  2. Tree verification — builds a combinatorial tree of draft paths, verifies all in parallel
  3. Accept/reject — standard speculative decoding guarantee (lossless acceleration)

  Current status in infernix: dflash.rs (539 lines) — PARTIALLY REAL. Noise schedule and verification logic are real. But load_draft_model() ignores the file path and generates pseudo-random weights ((i * 0.001).sin() *
  0.02). Cross-attention is simplified mean-pooling. The draft model is never actually conditioned on token IDs.

  Key gap: Need real draft model weight loading from a trained DFlash checkpoint (e.g., z-lab/Qwen3.5-4B-DFlash).

  ---
  3. OLLM (oLLM Python library → Rust port)

  What it does: Runs models larger than VRAM by offloading KV cache and layer weights to NVMe SSD. Layer-by-layer inference: load weights from SSD → compute → save KV to SSD → evict.

  Architecture:
  - Layer streaming — load one layer's weights at a time from safetensors
  - SSD KV cache — serialize K/V tensors to disk, load back on demand
  - Chunked attention — process K in blocks using online softmax (log-sum-exp merging)
  - Chunked MLP — SiLU(gate) * up processed in chunks to bound peak memory

  Current status in infernix: ollm.rs (661 lines) — REAL but CPU-only. Full forward pass with RMSNorm, QKV projection, RoPE, chunked attention, chunked MLP, LM head. SsdKvCache stores in-memory with explicit
  save_to_disk()/load_from_disk() methods.

  Key gaps:
  - No GPU acceleration (all naive nested loops)
  - No automatic SSD eviction — get_kv() reads from memory, not disk
  - No memory-mapped safetensors — loads full tensors into CPU RAM
  - Not wired into main InfernixEngine — standalone only

  ---
  4. MoE Stackable

  What it does: Sparse expert KV cache for MoE models. Only caches KV for active experts (e.g., 8 out of 256), achieving ~97% sparsity. Stacks with TurboQuant for additional compression.

  Algorithm:
  1. Expert routing tracking — records which experts are activated per token per layer
  2. Sparse KV caching — only stores KV for active_experts, not all 256
  3. TurboQuant integration — compresses each expert's KV with Lloyd-Max quantization
  4. Shared expert handling — stores shared expert KV uncompressed (always active)

  Current status in infernix: moe_stackable.rs (385 lines) — REAL and functional. Test simulates DeepSeek-V3 (256 experts, 8 active), verifies ~97% sparsity. TurboQuant compression is real.

  Key gap: No MLA integration. The stackable cache doesn't support low-rank compressed KV (MLA format).

  ---
  5. MLA (Multi-head Latent Attention, DeepSeek-V2/V3)

  What it does: Compresses KV cache into a low-rank latent vector. Instead of caching full K and V (2 × d_h × H × N), caches a single compressed vector c_KV (d_c × N). Decompresses on-the-fly for attention.

  Algorithm (from ACL 2025 paper):
  1. Down-projection: c_KV = W_DKV @ x (compress d_model → d_c, e.g., 512→128)
  2. Up-projection: K = W_UK @ c_KV, V = W_UV @ c_KV (decompress for attention)
  3. RoPE split: K = [K_content; RoPE(K_rope)] — separate content and position dimensions
  4. Matrix absorption (decode): absorb W_UK into W_Q → compute Q' = W_Q @ W_UK, then attention is MQA-style (single KV head)
  5. MHA2MLA retrofit: for existing Llama/Qwen models — joint SVD on pre-trained K/V weights + partial-RoPE (remove RoPE from low-contribution dimensions). Fine-tune with 0.3-0.6% of data.

  Current status in infernix: TYPE STUBS ONLY. Only enum variants (KvCacheQuant::Mla) and struct fields (supports_mla, d_c, d_rope) exist in types.rs. No actual low-rank projection, no absorbed attention, no MLA forward pass.

  Key implementation needs:
  - MlaAttention struct with W_DKV (down-projection), W_UK, W_UV (up-projection), W_QR, W_KR (RoPE projections)
  - Absorbed attention kernel (MQA-style with pre-computed W_Q @ W_UK)
  - MLA-aware KV cache (stores c_KV, not full K/V)
  - MHA2MLA converter (SVD decomposition of existing K/V weights)

  ---
  Summary Table


 
---

## RULES (same as always)

1. SEARCH ONLINE before implementing any math
2. cargo check after every file edit
3. No unwrap() in production paths
4. Label all numbers: REAL / ESTIMATED / SYNTHETIC
5. If OLLM VRAM same before/after → it's a placeholder → fix it
6. If tok/s doesn't improve → find the bottleneck before adding features

---

## EXPECTED RESULTS TABLE

Fill this in as you go:

```
| Test                              | tok/s  | VRAM   | Status |
|-----------------------------------|--------|--------|--------|
| 0.5B baseline (current)           | 108.9  | 1117MB | ✅ Real |
| 0.5B after Q4_K kernel fix        | ???    | ???    | TBD    |
| OLMoE no techniques               | ???    | ???    | TBD    |
| OLMoE TurboQuant only             | ???    | ???    | TBD    |
| OLMoE MoE Stackable only          | ???    | ???    | TBD    |
| OLMoE DFlash only                 | ???    | ???    | TBD    |
| OLMoE OLLM only                   | ???    | ???    | TBD    |
| OLMoE ALL combined                | ???    | ???    | TBD    |
```


❯


