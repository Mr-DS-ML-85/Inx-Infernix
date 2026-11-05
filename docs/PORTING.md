[← README](../README.md)

# llama.cpp / vLLM port progress and CUDA kernels

## 🔧 llama.cpp + vLLM Port Progress

Each row is a port from upstream into this repo:

### llama.cpp

| llama.cpp source | Rust port location | Status |
|---|---|---|
| `ggml/src/ggml-cuda/mmvq.cu` (Q4_K) | `tensor/src/cuda.rs` `GEMV_Q4K_MMVQ_KERNEL` | ✅ ported, default |
| `ggml/src/ggml-cuda/mmvq.cu` (Q5_0) | `tensor/src/cuda.rs` `gemv_q5_0_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (Q6_K) | `tensor/src/cuda.rs` `gemv_q6k_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (Q8_0) | `tensor/src/cuda.rs` `gemv_q8_0_mmvq_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (`mul_mat_id`, MoE) | `tensor/src/cuda.rs` `gemv_q4k_mmvq_id_q8_1_f32` | ✅ |
| `ggml/src/ggml-cuda/mmvq.cu` (`has_fusion`, gate+up SwiGLU) | `gemv_q4k_mmvq_gate_up_silu_mul_f32` | ✅ |
| `ggml/src/ggml-cuda/quantize.cu` (Q8_1 activation) | `tensor/src/cuda.rs` `QUANTIZE_Q8_1_KERNEL` | ✅ |
| `ggml/src/ggml-cuda/ssm-conv.cu` + `ssm-scan.cu` (Mamba2) | `tensor/src/cuda.rs` `MAMBA_KERNEL` | ✅ |
| `ggml/src/ggml-quants.c` `dequantize_row_*` (all 25 weight types) | `tensor/src/ggml_quant.rs` (CPU) + `gq_deq32` (CUDA) | ✅ checked vs gguf-py |
| `ggml/src/ggml-cuda/vecdotq.cuh` `get_int_b2` (unaligned int read) | `tensor/src/cuda.rs` inline `get_int_b2` | ✅ |
| `src/llama-vocab.cpp` `llm_tokenizer_spm` + session | `model/src/tokenizer.rs` `SpmTokenizer` | ✅ ported |
| `src/llama-vocab.cpp` pre-tokenizer name → regex table (all families) | `model/src/tokenizer.rs` `pretokenizer_regexes` | ✅ |
| `src/models/falcon-h1.cpp` | wired in `forward()` | ✅ |
| `src/models/mamba-base.cpp` (mamba2 build) | wired in `forward()` | ✅ |
| `src/models/qwen3.cpp` per-head Q/K norm | `arch_variant.qk_norm_per_head` + `gpu_rms_norm_per_head` | ✅ wired |
| `src/models/gemma2.cpp` (sandwich norm + softcap + ISWA) | `arch_variant` flags, wired in `forward()` | ✅ |
| `src/models/phi3.cpp` longrope | `arch_variant.rope_long_factors` set, **wiring pending** | 🟡 |
| `src/models/qwen35moe.cpp` (gated DeltaNet + MoE) | `engine/src/llama_cuda.rs` qwen35 path (Ornith) | ✅ |
| `ggml/src/ggml-cuda/gated-delta-net-mma.cu` (chunked DeltaNet, algorithm) | `cuda.rs` `gdn_chunk_tf32_qwen35` (16-token chunks, 3xTF32) | ✅ |
| `src/models/deepseek2.cpp` (MLA) | clean Phase-9 reject | ⏳ |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (2-stage cp.async, ldmatrix) | `cuda.rs` `prefill_fa2_f16_*` / `prefill_fa2_q_*` (prefill) | ✅ prefill; decode 🟡 |
| `common/sampling.cpp` (top-k/p, min-p, repeat, typical) | `api/src/main.rs` `SamplingArgs` | ✅ basics |
| `common/grammar.cpp` (GBNF) + `json-schema-to-grammar` | `engine/src/gbnf.rs`, `engine/src/json_schema.rs` | ✅ |
| `tools/mtmd` (Qwen3-VL projector, M-RoPE image positions) | `engine/src/vision.rs` | ✅ qwen3vl_merger |
| `common/arg.cpp` (llama.cpp CLI flags) | clap structs, every flag audited by `scripts/flag_audit.py` | 🟡 |

### vLLM

| vLLM source | Rust port location | Status |
|---|---|---|
| `vllm/core/block/block_table.py` (PagedAttention) | `engine/src/block_allocator.rs` (CPU side) | 🟡 partial |
| `vllm/v1/core/scheduler.py` (continuous batching) | `engine/src/scheduler.rs` | 🟡 |
| `vllm/model_executor/layers/mamba/mamba_mixer2.py` | `cuda.rs` `MAMBA_KERNEL` (semantic match) | ✅ |
| `vllm/spec_decode/ngram_proposer.py` | `engine/src/ngram_spec.rs` `context_lookup` (+ MTP fusion) | ✅ |
| `vllm/v1/sample/sampler.py` | `api/src/main.rs` sampling chain | 🟡 |
| `vllm/entrypoints/openai/serving_chat.py` (OAI) | `api/src/server.rs` | 🟡 |

## 🛠️ Custom CUDA Kernels (NVRTC, no cuBLAS)

All kernels are Rust string constants compiled at runtime via NVRTC:

| Kernel | Purpose | BW % of peak |
|---|---|---|
| `gemv_q4k_mmvq_q8_1_f32` | Q4_K decode GEMV | ~70% peak (port of llama.cpp mmvq) |
| `gemv_q4k_mmvq_gate_up_silu_mul_f32` | Fused gate+up + SwiGLU | ~70% peak |
| `gemv_q4k_mmvq_id_q8_1_f32` | MoE expert-indirect Q4_K | ~70% peak |
| `gemv_q5_0_mmvq_q8_1_f32` / `gemv_q5_0_lmhead` | Q5_0 GEMV / LM head | ~70-88% peak |
| `gemv_q6k_mmvq_q8_1_f32` | Q6_K decode | ~70% peak |
| `gemv_q8_0_mmvq_q8_1_f32` | Q8_0 decode | ~70% peak |
| `quantize_q8_1_f32_blocks` | Q8_1 activation pre-quant (1 launch/FFN) | ~95% peak |
| `gemv_bigrows_256_*` | Many-rows-per-warp persistent GEMV | ~30% peak (fallback) |
| `lm_head_persistent` | LM head specialized | 70-88% peak |
| `flash_attn_decode_pos_f32` | Flash-attn decode (graph-compatible) | — |
| `prefill_fa2_f16_d{128,256}` / `prefill_fa2_q_d{128,256}` | Prefill attention: one block per head, cp.async K/V pipeline, `ldmatrix.trans` V; int4 / k8v4 / int8 dequantized in-kernel | — |
| `gdn_chunk_tf32_qwen35` | DeltaNet prefill, 16-token chunks on 3xTF32 MMA | — |
| `moe_gate_up_silu_q4k_ids` / `moe_down_q{4,6}k_ids` | All routed experts of a layer per launch | — |
| `moe_resolve_ptrs` + `*_ptrs` | Zero-copy experts (VRAM slot or mapped host slab per expert) | — |
| `flash_attn_decode_q4kv` / `_k8v4` | int4 KIVI / k8v4 decode, warp per position | k8v4 ≈ DRAM-bound |
| `attn_split_combine_{q,f16}` | Merge split-K decode slices (undoes V rotation) | — |
| `gemv_dq8_f32_<fmt>` / `gemv_dq8_id_f32_<fmt>` | dp4a GEMV for every other GGML type (dense / MoE) | — |
| `rope_f32` / `fused_rope_store_k_f32` | RoPE + KV-store fused | — |
| `rms_norm_f32` / `fused_residual_rmsnorm_f32` | Norms (per-vec + per-head) | — |
| `fused_silu_mul_f32` | SwiGLU fallback | — |
| `ssm_conv_step_f32` / `ssm_scan_step_f32` / `mamba2_gate_f32` | Mamba2 single-step | — |
| `moe_topk_softmax_f32` / `moe_scale_accum_f32` | MoE routing (with norm_w + scale) | — |
| `copy_embedding_f16` | Token embed lookup | — |
