# Infernix Implementation Plan

## Phase 0: Bug Fixes (Immediate)
1. ChatML template wrapping in `run` command
2. Repetition penalty 1.1
3. im_end stop token detection

## Phase 1: Q4_K GEMV Kernel Rewrite
- Shared memory for scales/mins
- Warp-level dot product (32 threads/row, 8 weights/thread)
- Coalesced memory access
- Prefetch next block
- Target: >200 GB/s

## Phase 2: Default Flags System
- Auto-detect MoE vs dense from GGUF arch
- CLI flags: --no-turboquant, --no-dflash, --no-ollm, --no-moe-stackable, --no-mla

## Phase 3: Quant Format Tests
- Roundtrip tests for all formats
- Tests for all 14 CpuStorage dequant functions

## Phase 4: Technique Implementations (from research)

### TurboQuant (109 lines, functional but incomplete)
- Has: Lloyd-Max codebook + bit-packing
- Missing: Hadamard rotation, QJL stage, per-head scaling
- Stack math: 4.6x quantization

### DFlash (539 lines, partially real)
- Has: Noise schedule, verification, tree verifier
- Missing: Real draft model loading (uses random weights)
- Stack math: 6x speed via speculative decoding

### OLLM (661 lines, CPU-only)
- Has: Full forward pass, chunked attention, SSD KV cache
- Missing: GPU kernels, auto-eviction, memory-mapped safetensors
- Stack math: Runs models larger than VRAM

### MoE Stackable (385 lines, functional)
- Has: Sparse routing, TurboQuant integration
- Missing: MLA integration
- Stack math: 32x sparsity (8/256 experts)

### MLA (type stubs only)
- Has: Enum variants, struct fields (d_c, d_rope)
- Missing: Everything — W_DKV, W_UK, W_UV, absorbed attention, MLA KV cache
- Stack math: 12.5x KV compression

## Stacking Math
- MoE: MLA(12.5x) × MoE(32x) × TurboQuant(4.6x) ≈ 1,840x compression
- Dense: MHA2MLA(92% reduction) × TurboQuant(4.6x) × DFlash(6x speed)

## Files Modified
- crates/infernix-api/src/main.rs
- crates/infernix-tensor/src/cuda/kernels/gemv_q4k.cu
- crates/infernix-tensor/src/quant.rs
- crates/infernix-tensor/src/cpu.rs
- crates/infernix-core/src/types.rs
- crates/infernix-engine/src/mla.rs (new)


  Research Report: Infernix Core Technologies

  1. TurboQuant (ICLR 2026, Google Research)

  What it does: KV cache compression using PolarQuant (stage 1) + QJL (stage 2). Achieves 4.5x compression with near-zero accuracy loss.

  Algorithm:
  1. Hadamard rotation — applies Walsh-Hadamard transform to make each coordinate approximately Gaussian
  2. Lloyd-Max quantization — optimal scalar quantization for Gaussian distributions (3-bit or 4-bit codebook)
  3. Quantized Johnson-Lindenstrauss (QJL) — compresses the quantization constants themselves, eliminating the 1-2 bit overhead per block

  Current status in infernix: turboquant.rs (109 lines) — REAL but incomplete. Has working Lloyd-Max codebook + bit-packing. Missing: Hadamard rotation (assumes input is already Gaussian), no per-head adaptive scaling, no
QJL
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

  Current status in infernix: TYPE STUBS ONLY. Only enum variants (KvCacheQuant::Mla) and struct fields (supports_mla, d_c, d_rope) exist in types.rs. No actual low-rank projection, no absorbed attention, no MLA forward
pass.

  Key implementation needs:
  - MlaAttention struct with W_DKV (down-projection), W_UK, W_UV (up-projection), W_QR, W_KR (RoPE projections)
  - Absorbed attention kernel (MQA-style with pre-computed W_Q @ W_UK)
  - MLA-aware KV cache (stores c_KV, not full K/V)
  - MHA2MLA converter (SVD decomposition of existing K/V weights)

  ---
  Summary Table

  ┌───────────────┬────────────┬────────────┬───────────────────────────────┬────────────────────────────┐
  │  Technology   │   Lines    │   Status   │          Real Logic           │        Key Missing         │
  ├───────────────┼────────────┼────────────┼───────────────────────────────┼────────────────────────────┤
  │ TurboQuant    │ 109        │ Functional │ Lloyd-Max + bit-pack          │ Hadamard rotation, QJL     │
  ├───────────────┼────────────┼────────────┼───────────────────────────────┼────────────────────────────┤
  │ DFlash        │ 539        │ Partial    │ Noise schedule + verification │ Real draft model weights   │
  ├───────────────┼────────────┼────────────┼───────────────────────────────┼────────────────────────────┤
  │ OLLM          │ 661        │ CPU-only   │ Full forward pass, SSD KV     │ GPU kernels, auto-eviction │
  ├───────────────┼────────────┼────────────┼───────────────────────────────┼────────────────────────────┤
  │ MoE Stackable │ 385        │ Functional │ Sparse routing + TurboQuant   │ MLA integration            │
  ├───────────────┼────────────┼────────────┼───────────────────────────────┼────────────────────────────┤
  │ MLA           │ ~10 fields │ Stub       │ None                          │ Everything                 │
  └───────────────┴────────────┴────────────┴───────────────────────────────┴────────────────────────────┘

  Stacking Math (from docs)

  For MoE models (DeepSeek-V3: 256 experts, 8 active):
  MLA:            12.5x KV compression (d_c=128 vs d_model=512)
  MoE Stackable:  32x sparsity (8/256 active experts)
  TurboQuant:     4.6x quantization (3-4 bit)
  Combined:       12.5 × 32 × 4.6 ≈ 1,840x KV cache compression

  For dense models (Llama/Qwen):
  MHA2MLA retrofit:  92% KV reduction (0.5% quality loss with 0.3-0.6% data fine-tune)
  TurboQuant:        4.6x on remaining KV
  DFlash:            6x speed (speculative decoding)

  Want me to start implementing any of these? The highest-impact items would be:
  1. MLA implementation — biggest gap, enables the 12.5x compression multiplier
  2. OLLM GPU acceleration — currently CPU-only, would unlock real SSD offload
  3. DFlash real model loading — need trained draft model checkpoints
  
  
  GPU:  RTX 4060 (Ada, sm_89, 8GB VRAM)
CPU:  AMD Ryzen 7 7700 (8 cores)
OS:   Pop OS 24
Current: 108.9 tok/s (Qwen2.5-0.5B Q4_K_M)
Target:  300+ tok/s
```

---

## TASK 1: FIX Q4_K GEMV KERNEL (Priority #1)

Current bottleneck: 0.75 GB/s vs 272 GB/s max bandwidth.

**MANDATORY: Search before implementing.**
**MANDATORY: Is Tool calling work.**
```bash
# Search these BEFORE touching any code:
# 1. llama.cpp Q4_K CUDA kernel bit layout
# URL: github.com/ggerganov/llama.cpp/blob/master/ggml/src/ggml-cuda/dequantize.cuh
# 2. "Q4_K_M CUDA warp reduction shared memory benchmark"
# 3. Verify Q4_K block structure: 256 weights, 8 scales, 8 mins
```

Rewrite `crates/infernix-tensor/src/cuda/kernels/gemv_q4k.cu`:

```
Optimizations (in order):
1. Shared memory for scales/mins
   → load once per block, not per weight
2. Warp-level dot product
   → 32 threads per output row
   → each thread handles 8 weights
3. Coalesced memory access
   → consecutive threads read consecutive bytes
4. Prefetch next block while computing current
   → hide memory latency

Target: >200 GB/s bandwidth = 300+ tok/s
```

After rewriting: `cargo build --release --features cuda`
Then bench immediately:
```bash
./target/release/infernix bench \
  ~/.infernix/models/qwen2.5-0.5b/\
  Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  --seq-len 64
```

---

## TASK 2: OLMoE-1B-7B COMBINED TEST

Download and test OLMoE (MoE model):

```bash
# Download
./target/release/infernix pull \
  allenai/OLMoE-1B-7B-0924-Instruct-GGUF \
  --quant Q4_K_M
```

### Test matrix (run each separately, measure VRAM + tok/s):

```bash
# Baseline — NO techniques
./target/release/infernix bench <model> \
  --no-turboquant --no-moe-stackable \
  --no-dflash --no-ollm

# TurboQuant only
./target/release/infernix bench <model> \
  --turboquant --no-moe-stackable \
  --no-dflash --no-ollm

# MoE Stackable only
./target/release/infernix bench <model> \
  --no-turboquant --moe-stackable \
  --no-dflash --no-ollm

# DFlash only
./target/release/infernix bench <model> \
  --no-turboquant --no-moe-stackable \
  --dflash --no-ollm

# OLLM only
./target/release/infernix bench <model> \
  --no-turboquant --no-moe-stackable \
  --no-dflash --ollm

# ALL FOUR combined (default for MoE)
./target/release/infernix bench <model> \
  --turboquant --moe-stackable \
  --dflash --ollm
```

**For each test, record:**
```
VRAM used: X MB
tok/s: Y
```

**Goal: prove OLLM.rs works vs placeholder**
If VRAM with OLLM < VRAM without OLLM → it works.
If same VRAM → placeholder, fix it.

---

## TASK 3: DEFAULT FLAGS SYSTEM

Implement smart defaults based on model type:

```rust
// In inference config:
struct InferenceConfig {
    turboquant: bool,      // default: true (all models)
    dflash: bool,          // default: true (AR models only)
    ollm_ssd: bool,        // default: true (if model > VRAM)
    moe_stackable: bool,   // default: true (MoE models only)
    mla: bool,             // default: true (MoE models only)
}

// Auto-detect model type from architecture field in GGUF
// If arch has "moe" or num_experts > 1:
//   → enable: turboquant + moe_stackable + mla + dflash + ollm
// Else (dense):
//   → enable: turboquant + dflash + ollm
//   → disable: moe_stackable + mla

// CLI flags to override:
// --no-turboquant
// --no-dflash
// --no-ollm
// --no-moe-stackable
// --no-mla
```

---

## TASK 4: BENCH ALL COMPATIBLE MODELS FROM MATRIX

Test each model type from technique_model_support_matrix_fixed.html.
For each: download smallest variant, bench, delete.

```bash
# Dense LLM
infernix pull Qwen/Qwen2.5-1.5B-Instruct
infernix bench qwen2.5-1.5b --turboquant --dflash
infernix remove qwen2.5-1.5b

# MoE LLM
infernix pull allenai/OLMoE-1B-7B-0924
infernix bench olmoe-1b-7b --turboquant --moe-stackable --dflash
infernix remove olmoe-1b-7b

# Embedding model
infernix pull sentence-transformers/all-MiniLM-L6-v2
infernix bench all-minilm-l6-v2 --turboquant
infernix remove all-minilm-l6-v2

# Vision LM
infernix pull Qwen/Qwen2-VL-2B-Instruct
infernix bench qwen2-vl-2b --turboquant --dflash
infernix remove qwen2-vl-2b
```

Record for each:
```
Model: X
Type: Dense/MoE/Embedding/Vision
tok/s: Y
VRAM: Z MB
Techniques active: [list]
Status: Working/Placeholder/Error
```

---

## TASK 5: TEST ALL QUANT FORMATS FROM COMPATIBILITY LIST

For each format in compatbility_list.md, verify it actually dequantizes correctly:

```rust
// Unit test pattern for each format:
#[test]
fn test_format_X() {
    // 1. Create synthetic quantized data
    // 2. Dequantize
    // 3. Compare against reference value
    // 4. Assert within 1% error tolerance
}
```

Priority order to test:
```
FP16, BF16 → trivial, should pass
FP8 E4M3   → verify subnormal formula (had bug before)
INT8/INT4   → verify scale calculation
Q4_K_M     → verify super-block structure
Q2_K       → verify grouping
AWQ 4-bit  → verify index layout (was transposed before)
GPTQ 4-bit → verify packing order
NF4        → verify level lookup table
```

Run: `cargo test --workspace 2>&1 | grep -E "FAILED|ok"`

---

## TASK 6: COMMIT AFTER EACH WORKING TASK

After each task completes with real measured results:

```bash
git add -A
git commit -m "feat: [description]

Real measured results:
- tok/s: X
- VRAM: Y MB
- Techniques: [list]"
```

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


Two bugs in infernix run command:

Bug 1: No chat template
Fix: wrap input before tokenizing:
let input = format!(
  "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
  raw_input
);

Bug 2: No repetition penalty + no stop token
Fix:
- Stop generation when token == "<|im_end|>" id
- Add repetition penalty = 1.1

File: crates/infernix-api/src/main.rs
cargo check → test "hi" → should get coherent response


