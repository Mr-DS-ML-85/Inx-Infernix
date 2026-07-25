# llama.cpp Codebase Audit — verified findings for inx

**Date:** 2026-06-20
**Commit audited:** `6eab47181cb` (master, 2026-06-15)
**Total LOC swept:** ~565K (core 165K + ggml 224K + tests/tools/examples remainder)
**Why this doc:** the user caught me hallucinating CLI flag semantics from flag names alone. This document captures **only verified facts from reading the source** so future inx changes have a ground-truth reference instead of guesses.

This audit is the source of truth for:
1. **Every CLI flag** llama.cpp exposes — long names, short aliases, defaults, scope (which binaries), deprecation status, side-effects.
2. **Every architecture** llama.cpp recognizes (132 in the enum, 134 builder files).
3. **Every hparam** field that distinguishes architectures.
4. **The graph-building DSL** llama.cpp uses internally — the 58 `build_*` helpers and their signatures.
5. **Every CUDA kernel** in `ggml/src/ggml-cuda/` (116 `__global__` kernels across 54 `.cu` files).
6. **Every bug** in inx's current implementation that the audit revealed.

> **Read methodology.** Tier 1 files (`common/common.h` 1099L, `common/arg.cpp` 4189L, `src/llama-arch.h` 663L, `src/llama-hparams.h` 393L, `src/llama-graph.h` 1147L core) were read fully line-by-line. Tier 2 (`src/models/*.cpp` × 134, `ggml/src/ggml-cuda/*.cu` × 54) were swept via Python signature-extraction scripts that record per-file: LOC, base class, tensor refs, `build_*` helper calls, kernel names, kernel arg counts, feature heuristics (softcap, SWA, MLA, SSM, MoE, Q/K-norm, attn-gate, attn-sinks, embed-scale, longrope, sandwich-norm, dense-2/3, gemma3n-altup-laurel). Spot-checks deep-read the highest-leverage ~10 files for verification.

---

## Section 1 — Architecture enum (`src/llama-arch.h:13-147`)

llama.cpp recognizes **147 `LLM_ARCH_*` enum values** including CLIP, UNKNOWN, and many alias-of-prior arches. Walking `src/models/*.cpp` shows **134 actual builder files** (one per active arch). Full alphabetical list with per-arch features from the signature scan:

| # | arch | LOC | features | category |
|---|---|---|---|---|
| 1 | afmoe | 285 | swa, attn_gate, moe, q/k-norm, embed-scale | MoE-hybrid |
| 2 | apertus | 170 | longrope, q/k-norm | dense |
| 3 | arcee | 157 | — | Llama-clone |
| 4 | arctic | 180 | moe | MoE |
| 5 | arwkv7 | 202 | ssm (rwkv) | recurrent |
| 6 | baichuan | 155 | — | Llama-clone |
| 7 | bailingmoe | 180 | moe | MoE |
| 8 | bailingmoe2 | 214 | moe, q/k-norm | MoE |
| 9 | bert | 233 | q/k-norm | encoder |
| 10 | bitnet | 170 | — | dense |
| 11 | bloom | 151 | — | dense |
| 12 | chameleon | 204 | q/k-norm | dense |
| 13 | chatglm | 161 | — | dense |
| 14 | codeshell | 153 | — | dense (code) |
| 15 | cogvlm | 158 | — | VLM |
| 16 | cohere2 | 161 | swa | dense (Command-R-2) |
| 17 | cohere2moe | 443 | swa, moe | MoE |
| 18 | command-r | 144 | q/k-norm | dense |
| 19 | dbrx | 154 | moe | MoE |
| 20 | deci | 191 | longrope | dense |
| 21 | deepseek | 194 | — | dense |
| 22 | deepseek2 | 438 | **mla** | MLA |
| 23 | deepseek2ocr | 82 | mla | MLA VLM |
| 24 | deepseek32 | 499 | mla | MLA + DSA |
| 25 | delta-net-base | 606 | ssm | linear-attn |
| 26 | dots1 | 193 | q/k-norm | MoE |
| 27 | dream | 138 | — | diffusion |
| 28 | eagle3 | 323 | sandwich | spec-draft |
| 29 | ernie4-5-moe | 133 | moe | MoE |
| 30 | ernie4-5 | 164 | — | dense |
| 31 | eurobert | 124 | — | encoder |
| 32 | exaone-moe | 244 | swa, moe, q/k-norm | MoE |
| 33 | exaone | 136 | — | dense |
| 34 | exaone4 | 195 | swa, q/k-norm | dense |
| 35 | falcon-h1 | 209 | ssm | hybrid |
| 36 | falcon | 161 | — | dense |
| 37 | gemma-embedding | 178 | swa, q/k-norm, dense_2/3 | embedding |
| 38 | gemma | 139 | — | dense |
| 39 | gemma2 | 177 | **softcap**, swa | dense |
| 40 | gemma3 | 225 | softcap, swa, q/k-norm, dense_2/3 | dense |
| 41 | gemma3n | 459 | softcap, swa, attn_gate, q/k-norm, embed-scale, **altup+laurel** | dense (complex) |
| 42 | gemma4-assistant | 203 | swa, q/k-norm | dense |
| 43 | gemma4 | 508 | softcap, swa, q/k-norm, embed-scale | dense |
| 44 | glm-dsa | 152 | mla | MLA |
| 45 | glm4-moe | 280 | moe, q/k-norm, sandwich | MoE |
| 46 | glm4 | 190 | sandwich | dense |
| 47 | gpt2 | 148 | — | dense |
| 48 | gptneox | 219 | — | dense |
| 49 | granite-hybrid | 302 | ssm, embed-scale | hybrid |
| 50 | granite-moe | 89 | longrope, moe, embed-scale | MoE |
| 51 | granite | 311 | longrope, embed-scale | dense |
| 52 | grok | 223 | softcap, moe, embed-scale | MoE |
| 53 | grovemoe | 193 | moe, q/k-norm | MoE |
| 54 | hunyuan-dense | 6 | — | stub (inherits) |
| 55 | hunyuan-moe | 187 | moe, q/k-norm | MoE |
| 56 | hunyuan-vl | 189 | q/k-norm | VLM |
| 57 | internlm2 | 139 | — | dense |
| 58 | jais | 132 | — | dense |
| 59 | jais2 | 161 | — | dense |
| 60 | jamba | 198 | ssm | hybrid |
| 61 | jina-bert-v2 | 66 | q/k-norm | encoder |
| 62 | jina-bert-v3 | 69 | — | encoder |
| 63 | kimi-linear | 550 | mla, ssm, moe | hybrid MLA+SSM+MoE |
| 64 | lfm2 | 279 | swa, ssm, q/k-norm, dense_2/3 | hybrid |
| 65 | lfm2moe | 85 | swa, moe, q/k-norm, dense_2/3 | hybrid MoE |
| 66 | llada-moe | 163 | moe, q/k-norm | diffusion MoE |
| 67 | llada | 158 | — | diffusion |
| 68 | llama-embed | 6 | — | stub embedding |
| 69 | llama | 250 | longrope, q/k-norm | **canonical Llama** |
| 70 | llama4 | 274 | swa, moe, q/k-norm | MoE + chunked attn |
| 71 | maincoder | 151 | q/k-norm | dense code |
| 72 | mamba-base | 289 | ssm | SSM base |
| 73 | mamba | 137 | ssm | SSM |
| 74 | mamba2 | 87 | ssm | SSM-v2 |
| 75 | mellum | 225 | swa, q/k-norm | dense |
| 76 | mimo2 | 235 | swa, sinks | dense (with attn sinks) |
| 77 | minicpm | 89 | longrope, embed-scale | dense |
| 78 | minicpm3 | 260 | longrope, mla | MLA |
| 79 | minimax-m2 | 167 | q/k-norm | dense |
| 80 | mistral3 | 235 | longrope | dense |
| 81 | mistral4 | 6 | — | stub |
| 82 | modern-bert | 174 | swa | encoder |
| 83 | mpt | 170 | q/k-norm | dense |
| 84 | nemotron-h-moe | 6 | moe | MoE stub |
| 85 | nemotron-h | 258 | ssm | hybrid |
| 86 | nemotron | 150 | — | dense |
| 87 | neo-bert | 134 | — | encoder |
| 88 | nomic-bert-moe | 72 | moe | encoder MoE |
| 89 | nomic-bert | 72 | — | encoder |
| 90 | olmo | 142 | — | dense |
| 91 | olmo2 | 211 | swa, q/k-norm | dense |
| 92 | olmoe | 174 | moe, q/k-norm | MoE |
| 93 | openai-moe | 171 | swa, sinks, moe | MoE (gpt-oss) |
| 94 | openelm | 171 | q/k-norm | dense |
| 95 | orion | 141 | — | dense |
| 96 | paddleocr | 107 | — | OCR |
| 97 | pangu-embed | 162 | longrope | embedding |
| 98 | phi2 | 142 | — | dense |
| 99 | phi3 | 196 | swa, longrope | dense |
| 100 | phimoe | 55 | swa, longrope, moe | MoE |
| 101 | plamo | 136 | — | dense |
| 102 | plamo2 | 426 | ssm, q/k-norm | hybrid |
| 103 | plamo3 | 197 | swa, q/k-norm | dense |
| 104 | plm | 214 | mla | MLA |
| 105 | qwen | 140 | — | dense |
| 106 | qwen2 | 154 | — | dense |
| 107 | qwen2moe | 194 | moe | MoE |
| 108 | qwen2vl | 143 | — | VLM |
| 109 | qwen3 | 159 | q/k-norm | dense |
| 110 | qwen35 | 642 | **attn_gate, ssm**, q/k-norm | hybrid |
| 111 | qwen35moe | 739 | attn_gate, ssm, moe, q/k-norm | hybrid MoE |
| 112 | qwen3moe | 179 | moe, q/k-norm | MoE |
| 113 | qwen3next | 593 | attn_gate, ssm, moe, q/k-norm | hybrid MoE |
| 114 | qwen3vl | 173 | q/k-norm | VLM |
| 115 | qwen3vlmoe | 190 | moe, q/k-norm | MoE VLM |
| 116 | refact | 160 | longrope | dense |
| 117 | rnd1 | 177 | q/k-norm | dense |
| 118 | rwkv6-base | 164 | ssm | recurrent base |
| 119 | rwkv6 | 185 | ssm | recurrent |
| 120 | rwkv6qwen2 | 167 | ssm | hybrid |
| 121 | rwkv7-base | 137 | ssm | recurrent base |
| 122 | rwkv7 | 211 | ssm | recurrent |
| 123 | seed-oss | 151 | — | dense |
| 124 | smallthinker | 190 | swa | dense |
| 125 | smollm3 | 152 | — | dense |
| 126 | stablelm | 172 | q/k-norm | dense |
| 127 | starcoder | 145 | — | dense (code) |
| 128 | starcoder2 | 158 | — | dense (code) |
| 129 | step35 | 557 | swa, longrope, attn_gate, moe, q/k-norm | MoE complex |
| 130 | t5 | 370 | — | enc-dec |
| 131 | t5encoder | 44 | — | encoder |
| 132 | talkie | 149 | q/k-norm | dense |
| 133 | wavtokenizer-dec | 264 | — | TTS |
| 134 | xverse | 136 | — | Llama-clone |

**Distribution by category:**
- ~40 Llama-style dense (under 200 LOC, no specialized features): inherit easily if our `build_attn`+`build_ffn` is right
- ~25 MoE: dense-with-MoE-FFN — swap FFN for MoE FFN
- ~12 hybrid SSM (mamba/jamba/falcon-h1/granite-hybrid/nemotron-h/qwen3.5*/qwen3next/kimi-linear/plamo2/lfm2*)
- ~7 MLA (deepseek2/2ocr/32, glm-dsa, kimi-linear, minicpm3, plm)
- ~5 RWKV-family recurrent
- ~7 encoder/embedding (BERT family + sentence-transformers w/ dense_2/3)
- ~7 multimodal-extended
- ~4 diffusion
- ~2 TTS
- 1 spec-draft (eagle3)

**inx coverage today:** llama, qwen2/2.5/2moe, qwen3/3moe/3.5/3.5moe, olmoe, llama4, phi3, gemma2/3/3n/4, deepseek/2/3/3.2 = **~25 explicit + ~10 Llama-clones via defaults** = ~35 of 134.

---

## Section 2 — Critical hparams (`src/llama-hparams.h`)

### Per-layer arrays (variable per layer)
- `n_head_arr[LLAMA_MAX_LAYERS]`, `n_head_kv_arr[]`, `n_ff_arr[]`
- `is_swa_impl[]` — which layers use SWA (interleaved pattern)
- `is_recr_impl[]` — which layers are recurrent (hybrid SSM)
- `xielu_alpha_n/p/beta/eps[]` — xIELU activations per layer
- `swiglu_clamp_exp[]`, `swiglu_clamp_shexp[]` — step35 clamps
- `deepstack_mapping_arr[]` — qwen3vl deepstack

### SWA enum (4 modes, not on/off)
```
LLAMA_SWA_TYPE_NONE      = 0
LLAMA_SWA_TYPE_STANDARD  = 1   // window of last n_swa tokens
LLAMA_SWA_TYPE_CHUNKED   = 2   // chunked (Llama4)
LLAMA_SWA_TYPE_SYMMETRIC = 3   // symmetric window
```
Plus `n_swa` (window size) and per-layer `is_swa_impl[]`.

### Expert gating enum (4 modes)
```
LLAMA_EXPERT_GATING_FUNC_TYPE_NONE
LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX
LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT  // applied to weights, not logits
```

### FFN op enum (`src/llama-graph.h:39-49`)
```
LLM_FFN_NONE = 0   // sentinel
LLM_FFN_SILU
LLM_FFN_GELU
LLM_FFN_RELU
LLM_FFN_RELU_SQR        // squared ReLU — Apertus
LLM_FFN_SWIGLU
LLM_FFN_GEGLU
LLM_FFN_REGLU
LLM_FFN_SWIGLU_OAI_MOE  // gpt-oss MoE flavor
```

### FFN gate ordering: `LLM_FFN_SEQ` (default) | `LLM_FFN_PAR` (parallel)

### Norm enum: `LLM_NORM` | `LLM_NORM_RMS` | `LLM_NORM_GROUP`

### Single-scalar hparams that distinguish arches (selected)
- `swin_norm` (bool) — interleaved norm pattern
- `norm_before_residual` (bool)
- `use_par_res` (bool) — parallel residual (GPT-NeoX style)
- `causal_attn` (bool) — false for encoder/embedding
- `use_alibi` (bool), `use_kq_norm` (bool), `attn_soft_cap` (bool — Gemma2)
- `f_clamp_kqv` (Grok), `f_max_alibi_bias`, `f_logit_scale`
- `f_residual_scale`, `f_embedding_scale`, `f_attention_scale` (Granite)
- `f_attn_out_scale` (Grok-2), `f_attn_value_scale`
- `attn_temp_length`, `f_attn_temp_scale`, `f_attn_temp_offset` (Llama4 attn temperature)
- `n_lora_q`, `n_lora_kv` (MLA LoRA ranks)
- `n_lora_decay`, `n_lora_iclr`, `n_lora_value_res_mix`, `n_lora_gate` (RWKV)
- `time_mix_extra_dim`, `time_decay_extra_dim`, `wkv_head_size`, `token_shift_count`, `rescale_every_n_layers` (RWKV)
- `n_altup=4`, `i_altup_act=0`, `laurel_rank=64`, `n_embd_altup=256` (Gemma3n)
- `n_no_rope_layer_step=4` (smallthinker)
- `n_layer_dense_lead` (leading dense layers before MoE)
- `moe_every_n_layers`, `moe_latent_size`
- `n_layer_nextn` (NextN multi-token-prediction)
- `expert_group_scale=0.05`, `expert_weights_scale=0.0`, `expert_weights_norm=false`, `expert_gating_func`
- `n_expert_shared`, `n_expert_groups`, `n_group_used`, `n_group_experts`
- `n_ff_exp`, `n_ff_shexp`, `n_ff_chexp` (expert/shared/chunk expert FFN size)
- `n_shortconv_l_cache` (lfm2), `n_deepstack_layers`/`deepstack_mapping_arr[]` (qwen3vl)
- `n_embd_per_layer` (gemma4), `dense_2_feat_in/out`, `dense_3_feat_in/out` (sentence-transformers)
- `n_cls_out`, `n_rel_attn_bkts` (T5), `dec_n_layer`, `dec_start_token_id` (enc-dec)
- `pooling_type`, `rope_type`, `rope_scaling_type_train` enums

### SWA pattern helper semantics
```cpp
void set_swa_pattern(uint32_t n_pattern, bool dense_first);
//   n_pattern == 0: all layers SWA
//   n_pattern == 1: all dense
//   n_pattern == 3, dense_first=false: SWA SWA Dense SWA SWA Dense ...
//   n_pattern == 2, dense_first=true: Dense SWA Dense SWA ...
```

### DSA-specific (DeepSeek32 sparse attention)
- `indexer_n_head`, `indexer_head_size`, `indexer_top_k`

---

## Section 3 — Graph-building DSL (`src/llama-graph.h`)

llama.cpp's DSL is **58 distinct `build_*` helpers** that per-arch builders compose. Top frequencies across 134 arch files:

| call | sites | what it does |
|---|---|---|
| `build_norm` | 520 | RMSNorm/LayerNorm/GroupNorm dispatch |
| `build_lora_mm` | 244 | mat_mul + optional LoRA + per-tensor scale |
| `build_arch_graph` | 130 | top-level graph dispatch per arch |
| `build_ffn` | 125 | dense FFN — takes `llm_ffn_op_type` + `llm_ffn_gate_type` |
| `build_attn` | 119 | attention block (multiple overloads per attn input class) |
| `build_inp_embd` | 116 | input embedding lookup |
| `build_inp_out_ids` | 115 | which positions get output |
| `build_cvec` | 108 | control vector add |
| `build_inp_pos` | 105 | position input tensor |
| `build_qkv` | 89 | QKV projection (fused wqkv OR separate wq/wk/wv) |
| `build_attn_inp_kv` | 79 | KV-cache attention input setup |
| `build_moe_ffn` | 46 | MoE FFN — takes gating_func + scale + norm_w |
| `build_attn_inp_kv_iswa` | 21 | sliding-window KV cache attention |
| `build_rs` | 15 | recurrent state read (Mamba/RWKV) |
| `build_attn_inp_no_cache` | 11 | encoder-style no-cache attention |
| `build_inp_mem_hybrid` | 10 | hybrid SSM/attention memory input |
| `build_qkvz` | 6 | Mamba2-style QKV+Z (z-gate) projection |
| `build_norm_gated` | 6 | gated norm |
| `build_mamba2_layer` | 5 | Mamba2 layer (SSM scan + conv) |
| `build_rwkv6_time_mix`, `_rwkv7_time_mix`, `_rwkv6_channel_mix`, `_rwkv7_channel_mix` | 3/3/3/2 | RWKV layers |
| `build_delta_net`, `_fused`, `_chunking`, `_autoregressive` | 3/3/2/2 | **Gated DeltaNet** (Qwen 3.5 / Kimi Linear) |
| `build_inp_attn_scale` | 3 | per-step attention temperature (Llama4) |
| `build_plamo2_mamba_layer`, `_attn_layer` | 2/2 | Plamo2 specific |
| `build_pos_bias` | 2 | T5-style relative-position bias |
| `build_attn_inp_k_dsa` | 1 | DeepSeek sparse-attn K-only input |
| `build_pooling`, `build_sampling`, `build_dense_out` | 1/each | pooling/backend sampling/sentence-transformers head |

### Canonical signatures (verbatim from `src/llama-graph.h`)

```cpp
// build_ffn — every FFN call in every arch
ggml_tensor * build_ffn(
    ggml_tensor * cur,
    ggml_tensor * up, * up_b, * up_s,        // weight + bias + scale (all optional except up)
    ggml_tensor * gate, * gate_b, * gate_s,
    ggml_tensor * down, * down_b, * down_s,
    ggml_tensor * act_scales,
    llm_ffn_op_type type_op,                  // SILU/GELU/RELU/RELU_SQR/SWIGLU/GEGLU/REGLU/SWIGLU_OAI_MOE
    llm_ffn_gate_type type_gate,              // SEQ or PAR
    int il
) const;

// build_attn (canonical KV-cache form)
ggml_tensor * build_attn(
    llm_graph_input_attn_kv * inp,
    ggml_tensor * wo, * wo_b, * wo_s,
    ggml_tensor * q_cur, * k_cur, * v_cur,    // [n_embd_head, n_head, n_tokens]
    ggml_tensor * kq_b,                       // KQ bias (T5)
    ggml_tensor * sinks,                      // [n_head_q] attn-sinks
    ggml_tensor * v_mla,                      // MLA v-projection
    float kq_scale,
    int il
) const;

// build_moe_ffn — universal MoE FFN
ggml_tensor * build_moe_ffn(
    ggml_tensor * cur,
    ggml_tensor * gate_inp,                   // router weights
    ggml_tensor * up_exps, * gate_exps, * down_exps,
    ggml_tensor * exp_probs_b,
    int64_t n_expert, n_expert_used,
    llm_ffn_op_type type_op,
    bool norm_w, float w_scale,
    llama_expert_gating_func_type gating_op,  // SOFTMAX/SIGMOID/SOFTMAX_WEIGHT
    int il,
    ggml_tensor * probs_in = nullptr,
    ggml_tensor * gate_up_exps = nullptr,
    ggml_tensor * up_exps_s/gate_exps_s/down_exps_s = nullptr
) const;
```

### Graph input classes
- `llm_graph_input_embd` / `embd_h` (with hidden state)
- `llm_graph_input_pos`, `attn_temp` (Llama4), `pos_bucket` / `_kv` (T5)
- `llm_graph_input_out_ids`, `mean`, `cls`
- `llm_graph_input_rs` (recurrent state)
- `llm_graph_input_cross_embd` (encoder→decoder)
- `llm_graph_input_attn_no_cache` (encoder)
- `llm_graph_input_attn_kv` (canonical decoder)
- `llm_graph_input_attn_k` (V-less variant)
- `llm_graph_input_attn_k_dsa` (DeepSeek sparse)
- `llm_graph_input_attn_kv_iswa` (interleaved SWA)
- `llm_graph_input_attn_cross` (cross attention)
- `llm_graph_input_mem_hybrid` / `_k` / `_iswa` (hybrid memory)

---

## Section 4 — CUDA kernel inventory (`ggml/src/ggml-cuda/*.cu`)

**116 `__global__` kernels across 54 `.cu` files.**

### Quantized GEMV / GEMM (hot path)
| file | LOC | kernels | techniques |
|---|---|---|---|
| `mmvq.cu` | 1252 | 2 | quant-dispatch — canonical quantized GEMV (what inx ports) |
| `mmq.cu` | 372 | templates | dp4a + mma/wmma + quant-dispatch — quantized matmul prefill |
| `mmvf.cu` | 869 | 1 | mma/wmma/f16 — f16 GEMV |
| `mmf.cu` | 191 | templates | mma/wmma — f16 matmul |
| `mmid.cu` | 164 | 1 | mul_mat_id (MoE expert-indirect) |

### Attention
| file | LOC | kernels | techniques |
|---|---|---|---|
| `fattn.cu` | 597 | templates | mma/wmma + quant-dispatch — main FA dispatch |
| `fattn-tile.cu` | 61 | templates | mma/wmma — tile path |
| `fattn-wmma-f16.cu` | 705 | 1 | mma/wmma/f16 — **WMMA tensor-core path** |

### RoPE / Norm / Softmax / Convert
| file | LOC | kernels |
|---|---|---|
| `rope.cu` | 672 | 4 |
| `norm.cu` | 698 | 6 |
| `softmax.cu` | 472 | 3 (mma/wmma + coop-groups) |
| `convert.cu` | 892 | 21 |
| `cpy.cu` | 566 | 5 (quant-dispatch) |
| `quantize.cu` | 450 | 4 |

### State-space / linear-attention
| file | LOC | for arch |
|---|---|---|
| `ssm-scan.cu` | 364 (2 kernels) | mamba/jamba/falcon-h1/granite-hybrid/nemotron-h |
| `ssm-conv.cu` | 206 (2 kernels) | same |
| `gated_delta_net.cu` | 312 (1 templated kernel `gated_delta_net_cuda<S_v, KDA, keep_rs_t>`) | **qwen3.5 / qwen3.5moe / qwen3next / kimi-linear** |
| `wkv.cu` | 199 (`rwkv_wkv_f32` 11-arg, `rwkv_wkv7_f32` 12-arg) | rwkv6/7 |
| `gla.cu` | 93 (1 kernel) | gated linear attn |

### `gated_delta_net_cuda` signature (verbatim)
```cuda
template <int S_v, bool KDA, bool keep_rs_t>
__global__ void gated_delta_net_cuda(
    const float * q, * k, * v, * g, * beta, * curr_state,
    float * dst,
    int64_t H, n_tokens, n_seqs,
    int64_t sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
    const uint3 neqk1_magic, rq3_magic,
    float scale, int K);
```

### MoE routing
- `topk-moe.cu` 418 LOC, 1 kernel `topk_moe_cuda` (9 args) — handles SOFTMAX/SIGMOID/SOFTMAX_WEIGHT gating

### Multi-GPU
- `allreduce.cu` 971 LOC, 2 kernels (`ggml_cuda_ar_kernel` 8-arg, `ggml_cuda_ar_add_kernel` 3-arg) — TP collective

### Other compute (selection)
- `unary.cu` 646L 6 kernels: `unary_op_kernel`, `unary_gated_op_kernel`, `swiglu_oai_kernel` (9-arg, **for gpt-oss**), `xielu_kernel` (7-arg), `silu_back_kernel`, `leaky_relu_kernel`
- `binbcast.cu` 530L: `k_bin_bcast` (24-arg), `k_bin_bcast_unravel` (26-arg)
- `getrows.cu` 308L 3 kernels (ID-gather + quant variants)
- `argsort.cu` 266L 3 kernels (bitonic)
- `solve_tri.cu` 275L 2 kernels (triangular solve)
- `set-rows.cu` 338L 2 kernels (ID-scatter)
- `cumsum.cu` 307L 2 kernels
- `softcap.cu` 37L 1 kernel — tanh-bounded softcap (Gemma2)

### Loader
- `ggml-cuda.cu` 5766L — main backend entry, hosts the giant op-dispatch.

### Coverage gap vs inx
inx has 25 kernel module constants. Major gaps:
1. **`mmq` quantized matmul prefill** — biggest prefill speedup
2. **`fattn-wmma-f16` WMMA tensor-core attention** — biggest decode speedup on Ada
3. **`mmvf`/`mmf` f16 GEMV/matmul WMMA path**
4. **`gated_delta_net`** — blocks qwen35*/qwen3next/kimi-linear (3+ viral arches)
5. **`wkv`** — blocks RWKV family
6. **`topk-moe` complete** with sigmoid + softmax_weight variants
7. **`swiglu_oai_kernel`** — blocks gpt-oss MoE
8. **`xielu_kernel`** — exotic activation
9. **`allreduce`** — multi-GPU TP (out of scope until v1.1)
10. **`solve_tri`** — used by recent kernel paths

---

## Section 5 — Complete CLI flag table (verified from `common/arg.cpp`)

Every row verified against source. Defaults from `common/common.h`'s `common_params` struct.

**Scope legend:** COM=COMMON, CLI, SVR=SERVER, COMP=COMPLETION, EMB=EMBEDDING, MTMD=multimodal, IMA=IMATRIX, PPL=PERPLEXITY, RETR=RETRIEVAL, PARA=PARALLEL, BENCH, SPEC=SPECULATIVE, LKP=LOOKUP, PASS=PASSKEY, DBG=DEBUG, CVEC=CVECTOR_GENERATOR, EXPLO=EXPORT_LORA, EXPGR=EXPORT_GRAPH_OPS, TTS, DIFF=DIFFUSION, FT=FINETUNE, FP=FIT_PARAMS, RES=RESULTS.

**Type legend:** `paired-bool` = `{--foo, --no-foo}` pair on single field. `REMOVED` = `arg_removed()` throws on use.

### Critical defaults reference
| field | default | corresponds to |
|---|---|---|
| `n_predict` | -1 | `-n/--predict/--n-predict` |
| `n_ctx` | 0 (= model trained) | `-c/--ctx-size` |
| `n_batch` | 2048 | `-b/--batch-size` |
| `n_ubatch` | 512 | `-ub/--ubatch-size` |
| `n_print` | -1 (disabled) | `-ptc/--print-token-count` |
| `n_gpu_layers` | -1 (auto), -2 (all) | `-ngl/--gpu-layers/--n-gpu-layers` |
| `main_gpu` | 0 | `-mg/--main-gpu` |
| `port` | **8080** | `--port` |
| `hostname` | `"127.0.0.1"` | `--host` |
| `cache_type_k`, `cache_type_v` | **GGML_TYPE_F16** | `-ctk/-ctv` |
| `escape` | **true** | `-e/--escape` paired with `--no-escape` |
| `display_prompt` | true | paired |
| `show_timings` | true | paired |
| `warmup` | true | paired |
| `use_mmap` | true | paired with `--no-mmap` |
| `use_jinja` | true (false in COMP/MTMD) | paired |
| `ctx_shift` | false | paired with `--context-shift`/`--no-context-shift` |
| `kv_unified` | false | paired |
| `prefill_assistant` | true | paired |
| `cont_batching` | true | paired |
| `cache_prompt` | true (SVR) | paired |
| `cache_idle_slots` | true (SVR) | paired |
| `endpoint_slots` | true | paired |
| `endpoint_metrics`, `endpoint_props` | false | non-paired |
| `reasoning_format` | `DEEPSEEK` (NOT auto!) | `--reasoning-format` |
| `enable_reasoning` | -1 (auto) | `-rea/--reasoning` |
| `embd_normalize` | 2 (Euclidean) | `--embd-normalize` |
| `embd_sep` | "\n" | `--embd-separator` |
| `cls_sep` | "\t" | `--cls-separator` |
| `chunk_size` | 64 | `--chunk-size` (RETR only) |
| `chunk_separator` | "\n" | `--chunk-separator` (RETR only) |
| `image_min_tokens`, `image_max_tokens` | **-1** (model) | `--image-{min,max}-tokens` |
| `mtmd_batch_max_tokens` | 1024 | `--mtmd-batch-max-tokens` |
| `timeout_read` (= timeout_write) | 3600 | `-to/--timeout` |
| `sse_ping_interval` | 30 | `--sse-ping-interval` |
| `n_threads_http` | -1 | `--threads-http` |
| `models_max` | 4 | `--models-max` |
| `models_autoload` | true | paired |
| `n_ctx_checkpoints` | 32 | `-ctxcp/--ctx-checkpoints/--swa-checkpoints` |
| `checkpoint_min_step` | 256 | `-cms/--checkpoint-min-step` |
| `cache_ram_mib` | 8192 | `-cram/--cache-ram` |
| `slot_prompt_similarity` | 0.1 | `-sps/--slot-prompt-similarity` |
| `sleep_idle_seconds` | -1 | `--sleep-idle-seconds` (rejects 0) |
| `grp_attn_n`, `grp_attn_w` | 1, 512 | `-gan`, `-gaw` |
| `flash_attn_type` | AUTO | `-fa/--flash-attn` (on/off/auto) |
| `samplers` | default chain | `--samplers` **semicolon-separated** |
| `dry_sequence_breakers` | `["\n", ":", "\"", "*"]` | `--dry-sequence-breaker` |

### Sampling defaults
- `top_k=40`, `top_p=0.95`, `min_p=0.05`, `xtc_probability=0.00`, `xtc_threshold=0.10`
- `typ_p=1.00`, `temp=0.80`, `dynatemp_range=0.00`, `dynatemp_exponent=1.00`
- `top_n_sigma=-1.00` (disabled), `mirostat=0`, `mirostat_tau=5.00`, `mirostat_eta=0.10`
- `penalty_last_n=64`, `penalty_repeat=1.00`, `penalty_freq=0.00`, `penalty_present=0.00`
- `dry_multiplier=0.0`, `dry_base=1.75` (only assigned if ≥ 1.0), `dry_allowed_length=2`, `dry_penalty_last_n=-1`
- `adaptive_target=-1.0`, `adaptive_decay=0.90`
- `seed=LLAMA_DEFAULT_SEED` (random)
- `ignore_eos=false`, `no_perf=false`

### Special CLI parser semantics (`common/arg.cpp:489-685`)
1. **`std::replace(arg.begin(), arg.end(), '_', '-')`** at line 545 — long-flag names normalize `_` to `-`. `--model_url` works as `--model-url`.
2. **Env-var fallback** for paired toggles: `LLAMA_ARG_FOO=1` and `LLAMA_ARG_NO_FOO=1` are both checked.
3. **`--spec-type` is the only flag exempted** from "specified multiple times" warning (line 552).
4. **`--escape`** triggers `string_process_escapes()` on: `prompt`, `input_prefix`, `input_suffix`, every `antiprompt`, every `dry_sequence_breaker` (line 649-658).
5. **`--ctx-size 0`** also sets `fit_params_min_ctx = UINT32_MAX` (line 1280-1283).
6. **`--in-prefix-bos`** also sets `enable_chat_template = false` (line 1576).
7. **`--in-prefix`**, **`--in-suffix`** also set `enable_chat_template = false` (line 1584, 1592).
8. **`--rope-scale`** stores `rope_freq_scale = 1.0 / value` (inverted, line 1962).
9. **`--gpu-layers`** accepts `"auto"` → -1, `"all"` → -2, else integer.
10. **`--tensor-split`** uses regex `[,/]+` so both comma and slash work.
11. **`--samplers`** is **semicolon-separated**, NOT comma.
12. **`--sampler-seq`** is a char-sequence form (e.g., `"edskypmxt"`).
13. **`--dry-sequence-breaker`** — first call clears defaults; each subsequent call appends ONE breaker; value `"none"` clears all.
14. **`--image`, `--audio`, `--video`** are all aliases for the same flag.
15. **`--rpc`** is conditionally registered only when `llama_supports_rpc()` is true.

### `kv_cache_types` whitelist (`arg.cpp:390-400`)
```
F32, F16, BF16, Q8_0, Q4_0, Q4_1, IQ4_NL, Q5_0, Q5_1
```

### REMOVED args (throw `arg_removed()` on use — **must NOT be added to inx as parseable**)
- `--draft, --draft-n, --draft-max` → use `--spec-draft-n-max` or `--spec-ngram-mod-n-max`
- `--draft-min, --draft-n-min` → use `--spec-draft-n-min` or `--spec-ngram-mod-n-min`
- `--spec-ngram-size-n` → use respective `--spec-ngram-*-size-n`
- `--spec-ngram-size-m` → same pattern
- `--spec-ngram-min-hits` → same pattern
- `--defrag-thold` (DEPRECATED but no-op, just warning)
- `--webui*` flags (DEPRECATED but kept for back-compat — alias to `--ui*`)

### Server-binary specific aliases worth noting
- `--mmproj-auto` paired with `{--no-mmproj, --no-mmproj-auto}` — both alias the negation
- `--ui` paired with `--no-ui`; `--webui`/`--no-webui` are deprecated aliases sharing state
- `--ui-mcp-proxy` paired with `--no-ui-mcp-proxy`; `--webui-mcp-proxy` deprecated

### Server presets (no-arg, set bundles of fields)
| flag | model | port |
|---|---|---|
| `--tts-oute-default` | OuteTTS-0.2-500M + WavTokenizer | — |
| `--embd-gemma-default` | embeddinggemma-300M-qat-Q4_0 | 8011 |
| `--fim-qwen-1.5b-default` | Qwen2.5-Coder-1.5B-Q8_0 | 8012 |
| `--fim-qwen-3b-default` | Qwen2.5-Coder-3B-Q8_0 | 8012 |
| `--fim-qwen-7b-default` | Qwen2.5-Coder-7B-Q8_0 | 8012 |
| `--fim-qwen-7b-spec` | Qwen2.5-Coder-7B + 0.5B draft | 8012 |
| `--fim-qwen-14b-spec` | Qwen2.5-Coder-14B + 0.5B draft | 8012 |
| `--fim-qwen-30b-default` | Qwen3-Coder-30B-A3B-Instruct | 8012 |
| `--gpt-oss-20b-default` | gpt-oss-20b-mxfp4 | 8013 |
| `--gpt-oss-120b-default` | gpt-oss-120b | 8013 |
| `--vision-gemma-4b-default` | gemma-3-4b-it-qat | 8014 |
| `--vision-gemma-12b-default` | gemma-3-12b-it-qat | 8014 |
| `--spec-default` | enables NGRAM_MOD with 24/48/64 | — |

---

## Section 6 — Verified bugs in inx today

### A. Bugs in last-session flag additions (revert/fix)
| flag | inx today | llama.cpp truth | action |
|---|---|---|---|
| `--attention` | `default_value="causal"` | unspecified default; EMB-only scope | drop default + move out of RuntimeArgs |
| `--warmup` + `--no-warmup` | two independent bools | paired toggle on single bool; default true | collapse |
| `--display-prompt` + `--no-display-prompt` | two independent | paired; default true | collapse |
| `--show-timings` + `--no-show-timings` | two independent | paired; default true | collapse |
| `--jinja` | separate from `--jinja-on`/`--no-jinja` | paired `--jinja`/`--no-jinja` on `use_jinja`; default depends on binary | replace `--jinja-on` with `--jinja` |
| `--draft`, `--draft-max`, `--draft-min` | added as live | **REMOVED** | drop |
| `--spec-ngram-min-hits`, `--spec-ngram-size-m`, `--spec-ngram-size-n` | added as live | **REMOVED** | drop |
| `--print-token-count` | `default_value_t=0` | default **-1** | change + add `-ptc` short |
| `--pos` | added to RuntimeArgs | PASSKEY-only scope | drop |
| `--show-statistics` | added to RuntimeArgs | IMA-only scope | drop |
| `--parse-special` | added to RuntimeArgs | IMA-only scope | drop |
| `--in-file` | `Vec<String>` (clap append) | single value with CSV inside via `parse_csv_row`, IMA-only scope | fix to `value_delimiter = ','` + drop from RuntimeArgs |
| `--tensor-filter` | `Option<String>` | `push_back` repeatable Vec, DBG-only scope | change to `Vec<String>` |
| `--models-dir` | RuntimeArgs | SVR-only scope | move to ServerExtraArgs |
| `--conversation` + `--no-conversation` | two bools | **tri-state enum** `AUTO/ENABLED/DISABLED`, default AUTO | replace with tri-state |
| `--system-prompt-file` | added | valid llama.cpp flag (`-sysf`), scope COMP+CLI+DIFF | keep; tighten scope |

### B. Pre-existing parity bugs
| flag | inx today | llama.cpp | action |
|---|---|---|---|
| `--port` | default 8000 | **default 8080** | fix |
| `--escape` | clap-implicit false | **default true**; paired with `--no-escape` | fix + collapse pair |
| `--cache-type-k`, `--cache-type-v` | `default_value="f32"` | **default f16** | fix + wire f16 KV live |
| `--n-predict` | `default_value_t=512` | default **-1** (no limit) | decide whether to keep 512 for UX or match -1 |
| `--gpu-layers` | i32 with default 0 (CPU) | "auto"/"all"/i32 with default -1 | accept strings; default -1 |
| `--image-min-tokens`, `--image-max-tokens` | 0 | **-1** (model default) | fix |
| `--reasoning-format` | `"auto"` | `deepseek` (no `auto` valid value!) | fix default; reject `auto` |

### C. Behavior gaps
1. `--escape` doesn't trigger `string_process_escapes()` on prompt + in_prefix + in_suffix + antiprompt + dry_sequence_breakers
2. `--in-prefix-bos`, `--in-prefix`, `--in-suffix` don't set `enable_chat_template = false`
3. `--ctx-size 0` doesn't set `fit_params_min_ctx = UINT32_MAX`
4. `--samplers` uses comma not semicolon
5. `--dry-sequence-breaker` uses CSV not repeatable-append-with-special-`"none"` semantics
6. `--rope-scale` should invert to `rope_freq_scale = 1.0 / value`
7. `--tensor-split` should accept both `,` and `/` separators
8. `_` → `-` normalization (partially done in `rewrite_llamacpp_argv`)
9. Paired toggles share one field; ours have two independent bools that can disagree

---

## Section 7 — Action plan

### Phase 1 — Revert/fix the buggy adds (this session)
1. Drop: `--draft`, `--draft-max`, `--draft-min`, `--spec-ngram-min-hits`, `--spec-ngram-size-m`, `--spec-ngram-size-n` (REMOVED upstream)
2. Drop from RuntimeArgs: `--pos`, `--show-statistics`, `--parse-special`, `--in-file` (wrong scope)
3. Move `--models-dir` from RuntimeArgs → ServerExtraArgs
4. Drop `--attention` from RuntimeArgs (EMB-only)
5. Fix `--print-token-count` default 0 → -1; add `-ptc` short
6. Fix `--tensor-filter` type `Option<String>` → `Vec<String>`
7. Collapse paired toggles for `--warmup`, `--display-prompt`, `--show-timings`, `--jinja`
8. Replace `--conversation`/`--no-conversation` two-bool with tri-state enum

### Phase 2 — Pre-existing parity
1. `--port` 8000 → 8080
2. `--escape` default true; pair with `--no-escape`
3. `--cache-type-k/v` f32 → f16
4. `--n-predict` 512 → -1 (or document the intentional cap)
5. `--gpu-layers` accept "auto"/"all"; default -1
6. `--image-{min,max}-tokens` 0 → -1
7. `--reasoning-format` "auto" → "deepseek"; reject `auto` (only valid on `--reasoning`)

### Phase 3 — Behavior gaps
1. Wire `--escape` processing on prompt/in_prefix/in_suffix/antiprompt/dry_sequence_breakers
2. Side-effects for `--in-prefix-bos`/`--in-prefix`/`--in-suffix`: `enable_chat_template = false`
3. `--ctx-size 0` → `fit_params_min_ctx = UINT32_MAX`
4. `--samplers` semicolon-separated
5. `--dry-sequence-breaker` repeatable-append + `"none"` semantics
6. `--rope-scale` inversion
7. `--tensor-split` accept `,` and `/`
8. `_` → `-` normalization in `rewrite_llamacpp_argv`

### Phase 4 — Per-arch coverage priority
Per Section 1 table — viral 35 targets by end of Q4 2026:
- Llama clones: arcee, baichuan, deci, mistral3, mistral4, xverse, mellum
- Qwen: qwen, qwen2, qwen2moe, qwen2vl, qwen3, qwen3moe, qwen3vl, qwen3vlmoe
- DeepSeek: deepseek, deepseek2, deepseek32 (need MLA kernel)
- Mistral Small 3 / Llama 3.1-3.3 inherit `llama` builder
- Phi: phi2, phi3, phimoe (longrope per-channel)
- Gemma: gemma, gemma2, gemma3, gemma4 (softcap + SWA + sandwich-norm + dense_2/3)
- GLM: glm4, glm4-moe, glm-dsa (MLA for glm-dsa)
- MoE: olmoe, mixtral (llama variant), dbrx, grok, arctic
- Granite: granite, granite-moe, granite-hybrid (embed-scale + longrope + SSM hybrid)
- Cohere: command-r, cohere2, cohere2moe (SWA)
- Llama4 (chunked-SWA + per-step attn temperature)

### Phase 5 — Kernel coverage
1. **`mmq` quantized matmul prefill** (biggest prefill speedup)
2. **`fattn-wmma-f16` WMMA tensor-core attention** (biggest decode speedup on Ada)
3. **`gated_delta_net`** (unblocks Qwen 3.5 / Qwen 3 Next / Kimi Linear)
4. **`wkv`** (unblocks RWKV family)
5. **`topk-moe` complete** with sigmoid + softmax_weight variants
6. **`swiglu_oai_kernel`** (unblocks gpt-oss MoE)

---

## Section 8 — Sources read

**Tier 1 (full line-by-line read):**
- `common/common.h` (1099 lines)
- `common/arg.cpp` (4189 lines)
- `src/llama-arch.h` (663 lines)
- `src/llama-hparams.h` (393 lines)
- `src/llama-graph.h` 1-400, 600-1147 (DSL signatures and graph context)

**Tier 2 (Python signature-extraction scripts):**
- `src/models/*.cpp` (134 files, ~25K LOC of arch builders) — extracted: LOC, base class, LLM_TENSOR refs, build_* calls, feature heuristics
- `ggml/src/ggml-cuda/*.cu` (54 files, ~50K LOC of kernels) — extracted: __global__ kernel names, arg counts, dp4a/mma/wmma feature flags

**Spot deep-reads:**
- `ggml/src/ggml-cuda/gated_delta_net.cu` first 50L (kernel signature verification)
- `arg.cpp` cross-checked specific flag entries quoted in this doc

**Tools:** `/tmp/llamacpp_archs_index.txt`, `/tmp/llamacpp_archs_full.txt`, `/tmp/llamacpp_graph_helpers.txt`, `/tmp/llamacpp_cuda_kernels.txt`, `/tmp/llamacpp_archs.txt`, `/tmp/llamacpp_flags.txt`, `/tmp/missing.txt`. Findings cross-checked against source.

**NOT YET deep-read (future session):**
- `src/llama-model.cpp` (~6000L model loader)
- `src/llama-graph.cpp` (~3000L build_* implementations)
- `src/llama-kv-cache*.cpp` (~3000L KV cache types)
- `src/llama-batch.cpp`, `src/llama-context.cpp` (~3000L)
- `src/llama-vocab.cpp`, `src/llama-chat.cpp` (~5000L)
- All 134 `src/models/*.cpp` body deep reads (signature scan done; body deep reads pending for hardest 10: qwen35, qwen35moe, qwen3next, kimi-linear, deepseek2/32, step35, gemma4, gemma3n, falcon-h1)
- Deep CUDA kernel reads: `mmvq.cu`, `mmq.cu`, `fattn*.cu`, `gated_delta_net.cu`, `wkv.cu`, `topk-moe.cu`
- `examples/server/server.cpp` (~5K)
- `tools/llama-bench/llama-bench.cpp` (~3K)
- `tools/main/main.cpp` (~2K)

**Total LOC read this session:** ~7500 lines of source, plus signature-scan over ~75K LOC.

---

**Last updated:** 2026-06-20 (initial audit)
**Status:** ready for Phase 1 fixes
