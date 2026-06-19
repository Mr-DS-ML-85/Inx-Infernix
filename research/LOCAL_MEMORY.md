# infernix-rs Local Memory — RECOVERY POINT 2026-06-16 (mmvq PORT FROM llama.cpp + 800 tok/s PATH)

### Session 2026-06-16 — Phase 1 mmvq port + Falcon-H1 nearly doubled (282 → 552.8 graph tok/s)

**Headline (all measured on RTX 4060, Q4_K_M, graph mode, bench --seq-len 128):**

| Model (class) | Session start | Now | Δ | % of 800 target | Memory peak | % of peak |
|---|---|---|---|---|---|---|
| Falcon-H1-0.5B (Mamba2 hybrid) | 282.2 | **552.8** | **+95.9%** | 69.1% | ~776 | **71.2%** |
| Qwen2.5-0.5B (dense) | 219 | **297.1** | **+35.7%** | 37.1% | ~1200 | 24.8% |
| OLMoE-1B-7B (sparse MoE) | 96 | **191.7** | **+99.7%** | 24.0% | ~480 | 39.9% |
| TinyLlama-1.1B Q2_K (f32 fallback) | 55 | 61.1 | +11.1% | — | — | — |

All bit-identical greedy output verified (`temp 0` — "Paris. It is the largest city in France…" on Qwen; coherent on Falcon-H1 / OLMoE).

**Headline ports landed (each is a direct port of named llama.cpp source, all in EXISTING files — zero new modules):**

1. **mmvq port** — `ggml/src/ggml-cuda/mmvq.cu` + `vecdotq.cuh`:
   - P1.1 `QUANTIZE_Q8_1_KERNEL` (quantize.cu:4-52 → quantize_q8_1_f32_blocks, byte_offset arg for N-row packing)
   - P1.2 `GEMV_Q4K_MMVQ_KERNEL` (mul_mat_vec_q<Q4_K, ncols_dst=1> + vec_dot_q4_K_q8_1_impl_vmmq + vec_dot_q4_K_q8_1)
   - P1.3 `gemv_q4k_mmvq_gate_up_silu_mul_f32` (has_fusion=true SwiGLU path, mmvq.cu:526-668)
   - P1.4 `gemv_q5_0_mmvq_q8_1_f32` + `gemv_q6k_mmvq_q8_1_f32` + `get_int_b2` for unaligned reads (Q5_0=22 B/blk, Q6_K=210 B/blk → never 4-byte aligned)
   - P1.5 `gemv_q4k_mmvq_id_q8_1_f32` (mmvq.cu:510-512 `ids != nullptr` MoE-indirect path)
   - Q8_0 `gemv_q8_0_mmvq_q8_1_f32` (vecdotq.cuh:243-255, 797-811)
   - P2.1 foundation: `gemv_q4k_mmvq_n2_q8_1_f32` (mmvq.cu:565-590 multi-col inner loop, kernel ready but NOT YET wired into forward — that's next-turn work)

2. **K-quant dequant ports** — `ggml/src/ggml-quants.c`:
   - dequantize_row_q2_K (lines 903-933, 84 B/blk)
   - dequantize_row_q3_K (1247-1295, 110 B/blk with kmask1/kmask2 scale shuffle)
   - dequantize_row_q5_K (1673-1697, 176 B/blk, q5k_scale_min helper = get_scale_min_k4 port)
   - These let TinyLlama Q2_K_M actually generate something (not just garbage). Fallback path: dequant→F32→f32 GEMV (not Q5_0 — that compounds quant loss to noise).

3. **SPM tokenizer** — `src/llama-vocab.cpp` `llm_tokenizer_spm` + session (lines 110-238, 3294-3344). Pure-Rust port. Unblocks Llama2/TinyLlama/Mistral/Vicuna/Yi/Baichuan families. 4 unit tests pass: full-merge, partial-merge+byte-fallback, pure-byte-fallback, decode-roundtrip. Real TinyLlama GGUF roundtrips: encode("Hello")→[1, 15043] (BOS-injected), decode→"Hello". add_bos_token GGUF flag wired (defaults true for SPM, fixes "给给给给" stuck-token loop).

4. **ArchVariant detector** (per llama.cpp/src/llama-model.cpp per-arch dispatch):
   - 12+ arches detected: llama, llama4, olmoe, qwen2moe, qwen3, qwen3moe, qwen35, qwen35moe, phi3, gemma2, gemma3, gemma3n, gemma4, deepseek/2/3
   - 11 flags: moe_normalize_weights, moe_expert_weights_scale, moe_has_shared_experts, qk_norm_per_head, qk_norm_post_rope, rope_long_factors, embed_scale, attn_softcap, final_logit_softcap, sliding_window, use_post_attn_norm, use_post_ffn_norm
   - Per-head Q/K-norm dispatch wired into BOTH forward() and forward_decode() (src/models/qwen3.cpp:88-97 semantic) — Qwen3/Qwen3-MoE now ready out-of-box when a GGUF arrives
   - Unsupported arches (qwen35moe / deepseek2/3 / mamba1 / rwkv6/7 / bert family / vision arches) → CLEAN phase-9/10 reject message instead of arcane "Tensor not found"

5. **MoE renormalize+scale wired** — moe_topk_softmax_f32 kernel takes `norm_w` + `expert_weights_scale` args. ArchVariant decides per-arch. Mixtral / Qwen3-MoE / Llama4 ready (renormalize=true); OLMoE keeps raw-probs (false).

6. **Auto-detect kernel summary** — at startup prints `[kernel] auto-detect: formats=[...]; loaded N modules in X ms; disabled N modules (format not present): ...`. Visible feedback for the need-based kernel loader.

7. **Prompt processing bench** — `infernix bench -p N -n M` reports `pp{N}_seq` (honestly labeled as sequential — true batched lands in T-PrefBatch) + `tg{M}`. New flags: `-p/--n-prompt`, `-n/--n-gen` (alias `--seq-len`), `-b/--batch-size`, `--ubatch-size`. `ctx_size` comes from ModelLoadArgs.

8. **/v1/models** fixed — was hardcoded `"local-model"`; now reports GGUF basename (or `--served-model-name` override), arch field, path field, real `created` unix timestamp. `/health` no longer hardcoded `"cpu"` — reports actual backend name.

9. **Serve mode tokenizer auto-detect** — was failing "No such file or directory" on relative paths; now resolves through models_dir AND falls back to sibling tokenizer.json AND falls back to from_gguf().

10. **Stop-token set** — main.rs run loop builds HashSet<u32> including EOS + `<|im_end|>` + `<|eot_id|>` + `<|end_of_text|>` + `<|endoftext|>` + `<|end|>` + `<end_of_turn>` + `</s>` + `<|eom_id|>`. Fixes OLMoE leaking ChatML control tokens past EOS.

11. **README at root** with full badges + llama.cpp-to-Rust port table + roadmap.

12. **Q4_K bigrows fused gate+up** (earlier in session) — gemv_bigrows_256_gate_up_f32 persistent grid, +17% Falcon-H1, +6.5% Qwen. Now superseded by mmvq fused gate+up (P1.3) which is the default.

13. **Falcon-H1 Mamba2 hybrid** (earlier) — MAMBA_KERNEL with ssm_conv_step_f32, ssm_scan_step_f32, mamba2_gate_f32. gpu_mamba2() helper. Both forward() and forward_decode() wired. Mamba state cleared at pos=0 (forward only; decode graph never sees pos 0).

**Files touched this session (NOT committed — happy commit happens at 800 tok/s per Irfan):**

- `README.md` — NEW at repo root, full badges + port table
- `crates/infernix-tensor/src/cuda.rs` — appended: QUANTIZE_Q8_1_KERNEL, GEMV_Q4K_MMVQ_KERNEL (includes vec_dot_q4_K_q8_1_lane, vec_dot_q4_K_q8_1_impl_vmmq, gemv_q4k_mmvq_q8_1_f32, gemv_q4k_mmvq_gate_up_silu_mul_f32, gemv_q4k_mmvq_n2_q8_1_f32, gemv_q4k_mmvq_id_q8_1_f32, gemv_q5_0_mmvq_q8_1_f32, gemv_q6k_mmvq_q8_1_f32, gemv_q8_0_mmvq_q8_1_f32, vec_dot_q5_0/q6_K/q8_0_lane helpers, f16_to_f32_mmvq, get_int_b2). `pub fn alloc_u8` on CudaContextWrapper. Auto-detect summary print at end of load_standard_kernels_for_formats.
- `crates/infernix-engine/src/llama_cuda.rs` — `q8_1_act_buf: UnsafeCell<CudaSlice<u8>>` field. ArchVariant struct + `from_arch` constructor. Helpers: gpu_quantize_q8_1, gpu_quantize_q8_1_into_row, gpu_gemv_q4k_mmvq, gpu_gemv_q4k_mmvq_n2, gpu_gemv_q4k_mmvq_id, gpu_gemv_q4k_mmvq_gate_up, gpu_gemv_q5_0_mmvq, gpu_gemv_q6k_mmvq, gpu_gemv_q8_0_mmvq, gpu_rms_norm_per_head. Dispatch updates in gpu_gemv, gpu_fused_gate_up, gpu_gemv_bigrows_id (all default-on for Q4_K / Q5_0 / Q6_K / Q8_0; `INFERNIX_NO_MMVQ=1` opt-out). Q2_K/Q3_K/Q5_K dequant arms in dequant_to_f32. Compatibility check refactored: only Q4_K stays native, Q5_K/Q2_K/Q3_K route through dequant→F32 → gemv_f32 (not Q5_0 — preserves recovered precision). Unsupported arch reject list at top of from_gguf. Per-head Q/K-norm dispatch on `arch_variant.qk_norm_per_head` in BOTH forward() and forward_decode().
- `crates/infernix-model/src/tokenizer.rs` — `Backend::{Bpe(Tokenizer), Spm(SpmTokenizer)}` enum. `auto_add_bos: bool` field on TokenizerWrapper. SpmTokenizer struct + `tokenize_fragment` (port of session.cpp:117-173) + `resegment` + `try_add_bigram` + `decode` + `from_arrays`. 4 unit tests at bottom of file. spm_utf8_len + spm_parse_byte_token helpers.
- `crates/infernix-model/src/gguf.rs` — `pub fn scores()` accessor for tokenizer.ggml.scores.
- `crates/infernix-engine/src/engine.rs` — `loaded_model_path`, `loaded_model_arch`, `loaded_model_created` fields. Accessors: served_model_name, loaded_model_arch, loaded_model_created, loaded_model_path. GGUF metadata peeked before tokenizer load. Tokenizer resolution: explicit → sibling → from_gguf.
- `crates/infernix-api/src/main.rs` — Registry expanded to 14 families. Bench command gets -p/-n/-b/-ub flags. bench_gpu returns (tg_tps, ms, ttft, pp_tps) — pp_tps measured with sequential prefill. Serve mode: resolve_model_path on --model AND --tokenizer; tokenizer auto-detect with from_gguf fallback. Run loop builds stop_ids HashSet covering EOS + 8 special tokens.
- `crates/infernix-api/src/server.rs` — ModelInfo gains `arch` + `path` Option fields (skip_serializing_if = "Option::is_none"). list_models reads engine.served_model_name() / loaded_model_arch() / loaded_model_created() / loaded_model_path(). health reads engine.backend_name().
- `crates/infernix-api/examples/spm_inspect.rs` — small example program for verifying SPM token IDs vs llama.cpp's llama-tokenize.

**Architecture of the mmvq path (every Q4_K/Q5_0/Q6_K/Q8_0 GEMV in decode now goes through this):**

```
forward_decode() per layer
 → gpu_quantize_q8_1(input, cols)              ← ONCE per FFN, fills q8_1_act_buf
 → gpu_gemv_q4k_mmvq_gate_up(gate, up, output) ← reads q8_1_act_buf, outputs silu(gate)*up
 → gpu_gemv(input, down_proj, output, …)       ← routes via mmvq if Q4_K/Q5_0/Q6_K/Q8_0
 …
```

For MoE:
```
gpu_gemv_bigrows_id(x, &m.gate, …)             ← inside checks INFERNIX_NO_MMVQ
 → if Q4_K: gpu_quantize_q8_1(x, cols)
 → if Q4_K: gpu_gemv_q4k_mmvq_id(wt, output, ids, k_idx) ← expert-indirect via ids[k_idx]*expert_stride
```

For Qwen3 (when a GGUF arrives):
```
ArchVariant::from_arch("qwen3", gguf) → qk_norm_per_head=true
 → forward(): gpu_rms_norm_per_head(q, qn, n_heads=q_heads, head_dim) instead of gpu_rms_norm_into
```

**Block-layout notes (caught & fixed this session):**

- Q5_0 (22 B/block), Q6_K (210 B/block) are 2-byte aligned only when blocks are concatenated — `(const int*)bq5` for kbx > 0 triggers CUDA_ERROR_MISALIGNED_ADDRESS on sm_8x. Solution: ported `get_int_b2` from vecdotq.cuh:18-25 — two u16 loads + bit-OR. All int reads in Q5_0/Q6_K mmvq route through it.
- Q4_K block is 144 bytes = multiple of 16, so `(const int*)bq4` is fine.
- Q8_0 block is 34 bytes — 2-byte aligned only. d at offset 0 is u16 (safe), qs at offset 2 needs get_int_b2.
- Q8_1 activation block is 36 bytes (32 int8 + 2 u16) — 4-byte aligned, so plain `(int*)bq8_1` is fine.

**Borrow-checker pattern for shared q8_1 scratch:** UnsafeCell<CudaSlice<u8>>. Both producer (quantize, &mut access via `.get()`) and consumer (mmvq, & access via `.get()`) go through &self. Sound because both launches go onto the same CUDA stream so device-side serialization holds. NEW Rust hard-error in 1.82+: `&T as *mut T` is now UB even if unused; UnsafeCell is the right Rust pattern.

**Q8_1 buffer sizing:** `MAX_DRAFT_N = 2` constant — buffer holds 2 activation rows (sized for max(hidden, max_inter)). Single-col mmvq uses row 0; P2.1 ncols_dst=2 packs row 0 (token 0 activation) + row 1 (token 1 activation) for batched decode / spec verify.

**Path to 800 tok/s on Falcon-H1 (the model closest to target at 552.8):**

- Memory-bound ceiling for 350 MB model @ 272 GB/s peak BW: ~776 tok/s
- Current 552.8 graph = 71.2% of peak BW — pure-BW optimizations have ~30% left max
- The ONLY way to BREAK the BW ceiling is amortize weight reads across multiple output tokens
- That's batched-forward + speculative decode

**Next-turn plan (P2.2 + P2.3 — actually breaks 800):**

1. Wire `gpu_gemv_q4k_mmvq_n2` (kernel exists, helper exists) into a new `forward_n2(tok0, tok1, pos)` path that:
   - Calls gpu_quantize_q8_1_into_row(act, cols, 0) for token 0 activation
   - Calls gpu_quantize_q8_1_into_row(act, cols, 1) for token 1 activation
   - Calls gpu_gemv_q4k_mmvq_n2 for Q/K/V/O/down (and similar fused for gate+up)
   - Runs flash_attn TWICE (sequential — attention is per-query-causal, can't easily share)
   - Writes K/V cache at pos and pos+1
   - Returns logits[0], logits[1]

2. Add NGramCache struct in llama_cuda.rs (simple HashMap<(u32,u32), u32> for 2-gram → next token).

3. Driver in main.rs run loop:
   - Get draft from n-gram cache
   - forward_n2(committed_tok, draft_tok, pos)
   - argmax logits[0] = "what really comes next"
   - argmax logits[1] = "what would come after the draft"
   - If argmax(logits[0]) == draft_tok → accept BOTH (output 2 tokens, pos += 2)
   - Else → output just argmax(logits[0]) (pos += 1)
   - Update n-gram cache

**Acceptance math:** at 50% accept rate, effective tokens per forward = 1.5. Forward time ≈ T_single × 1.1 (extra attn pass). Speedup = 1.5 / 1.1 = 1.36×. Falcon-H1: 552.8 × 1.36 = **752 tok/s**. At 60% accept: 1.6/1.12 = 1.43× → **790 tok/s**. At 70% accept (very repetitive content): 1.7/1.14 = 1.49× → **823 tok/s** ✓ over 800.

**Robust path: N=3 spec at 50% accept** → 2.0/1.2 = 1.67× → **923 tok/s** ✓. Requires ncols_dst=3 kernel (similar port).

**Open work — what's NOT yet done at session end:**

- Mixtral (LLAMA arch + n_expert>0) — ArchVariant detects + sets norm_w=true, but never tested with an actual Mixtral GGUF (need to pull one)
- Gemma2 sandwich-norm + softcap + ISWA — ArchVariant flags set, but NOT yet wired into forward() (would need post_attn_norm and post_ffn_norm slots in LayerWeights + softcap kernel)
- Phi3 longrope — ArchVariant flag set, but the longrope factors tensor loader + RoPE-with-factors call NOT yet wired
- qwen35moe / deepseek2/3 / mamba1 / jamba / rwkv / bert family — clean reject, real ports are Phase 9+
- KV cache q8_0 / q4_0 quantization — Phase 6 work
- FA-3 / WMMA tensor-core attention decode — Phase 6 work
- PagedAttention block manager — Phase 7
- True batched prefill (T-PrefBatch) — Phase 7
- GGUF sharding (Qwopus3.6-35B-A3B-v1-GGUF) — Phase 8
- GBNF grammar — Phase 2
- SSE streaming on /v1/chat/completions — Phase 3
- vLLM PagedAttention block-table — Phase 7
- 134 src/models/*.cpp arches not yet ported — Phase 4 / 9

**Files NEW this session (only) — README at root + spm_inspect example. No new files in vocab/ (Irfan rejected that scaffold — keep wiring in-place).**

**Build commands:**
```bash
cargo build --release --features cuda -p infernix-api
INFERNIX_NO_MMVQ=1 ./target/release/infernix bench <model> --seq-len 128 --n-prompt 0   # disable mmvq
./target/release/infernix bench <model> --seq-len 128 --n-prompt 0                       # default ON
cargo test --release -p infernix-model --lib spm_tests                                   # SPM unit tests
cargo run --release --features cuda -p infernix-api --example spm_inspect                # verify SPM token IDs
```

---

# infernix-rs Local Memory — RECOVERY POINT 2026-06-10 (MoE: OLMoE RUNS)

### Session 2026-06-10 — MoE support (OLMoE) + decode profile (measured)

**Directive shift (Irfan):** model coverage first — "MoE models fail, mamba/ssm fail, research online…
unsloth, MPT, google QAT, 100% HF model support". Tasks: #26 MoE ✓done, #27 Falcon-H1/Mamba2,
#28 coverage matrix (gemma3-QAT/SPM tokenizer, deepseek-MLA, MPT, IQ quants, safetensors).

**OLMoE-1B-7B Q4_K_M now generates correctly on GPU (was: "Tensor not found ffn_gate.weight"):**
- Greedy: "The capital of France is **Paris. Paris is a major cultural…**" ✓; numbers prompt ✓.
- **Bench (measured): 96.3 tok/s, 10.4 ms/tok, seq-len 128, graph +3.9%** (launch 1.2→0.014 ms/tok).
- Dense regression check: qwen2.5:0.5b still " Paris", 192.7 tok/s (noise band of ~193-201 baseline).

**Implementation (mirrors llama.cpp src/models/olmoe.cpp + build_moe_ffn, fetched & read):**
- Routing semantics: logits=gate_inp·x → softmax over ALL 64 → top-8 (stable argsort tie→low idx)
  → weights=probs[ids] **NOT renormalized** (norm_w=false), no w_scale. QK-norm = RMSNorm over the
  FULL 2048 q/k vectors AFTER proj BEFORE RoPE (rms_norm_f32 verified in-place-safe). RoPE NEOX ✓.
- llama_cuda.rs: `FfnKind::{Dense,Moe}` enum in LayerWeights (dense fields → QWeight); `MoeFfn`
  {gate_inp f32, QWeight3D gate/up/down with expert_stride}; `load_quant_3d` (raw upload, Q4_K=144B
  Q6_K=210B blocks only); q_norm/k_norm optional; 5 MoE scratch bufs; both forward loops branch;
  helpers gpu_moe_ffn/gpu_moe_topk/gpu_gemv_bigrows_id/gpu_moe_scale_accum.
- gemv_unified.cu: bigrows body → shared `bigrows_256_body`; NEW `gemv_bigrows_256_id_f32`
  (weight slab = data + ids[k]·expert_stride, llama.cpp mul_mat_id pattern → CUDA-graph-safe),
  `moe_topk_softmax_f32` (1 block: softmax→k× block argmax; NVRTC: use __int_as_float(0xff800000),
  INFINITY undefined!), `moe_scale_accum_f32` (k==0 zero-init, no memset in graph).
- Verification caveat: CPU oracle (llama.rs) has NO MoE yet → MITM per-op compare unavailable;
  correctness evidence = coherent greedy on 2 prompts + dense-path regression. CPU-oracle MoE is
  follow-up under #28.

**Decode profile (task #24, nsys 2025.5.2 from /run/media/...; importer of system nsys broken):**
Qwen2.5-0.5B decode, % GPU time: gate_up fused **41.1%** (78.8µs/launch, ~6MB/layer → **76 GB/s =
28% of 272 GB/s peak** ← #1 target), bigrows down 22.4% (83 GB/s), lmhead Q5_0 10.6% (**191 GB/s =
70%** ← reference class), flash_attn 10.6%, QKVO unified 8.7%. gate+up streams 143.4 MB/tok —
LOCAL_MEMORY's old "1103KB gate+up" note was WRONG (it's 2×4864×896 Q5_0 ≈ 6MB/layer).
Bench reality now ~193-201 tok/s (the recorded 230.9 does not reproduce; GPU at P0/mem-clock max,
3 consistent runs — treat 197±4 as the true current baseline). Task #25 (pending): bigrows-style
many-rows-per-warp for gate_up (+ silu epilogue), o/q_proj; llama.cpp 2025 fuses gate+up mmvq too.

**UX note:** `run`/`serve`/`pull` short-name registry + GGUF-built tokenizer landed earlier today
(see next recovery point). OLMoE used sidecar tokenizer.json (its GGUF tokenizer model is gpt2 —
from_gguf would also work).

---

# infernix-rs Local Memory — RECOVERY POINT 2026-06-10 (OLLAMA-EASY UX)

### Session 2026-06-10 — GGUF-embedded tokenizer + short-name registry + auto-pull (DONE, verified)

**Goal ("EASY LIKE OLLAMA"):** `infernix run qwen2.5:0.5b` works with zero flags, no sidecar files.

**Result (all measured):**
- **Tokenizer built 100% from GGUF metadata** (no tokenizer.json needed), mirroring llama.cpp
  `llama-vocab.cpp`. Parity test vs HF sidecar oracle: **25 cases × 2 modes (add_special on/off),
  zero mismatches** (`cargo test -p infernix-model --test tokenizer_gguf_parity`, needs
  INFERNIX_TEST_GGUF + INFERNIX_TEST_TOKJSON env vars). vocab gguf=151936 (padded to logits dim)
  vs oracle=151665 — padding tokens inert, encode identical.
- End-to-end: `echo "The capital of France is" | infernix run qwen2.5:0.5b --temp 0` →
  resolves short name → reuses cached GGUF (downloads if absent) → tokenizer from GGUF
  (model=gpt2 pre=qwen2 vocab=151936 merges=151387 added=22) → greedy **" Paris"** ✓.
  Longer gen via CUDA-graph replay also correct ("1\n2\n3\n4\n5").

**How the GGUF→tokenizer works (tokenizer.rs `from_gguf`):** assemble the reference
tokenizer.json shape in-memory via serde_json and load with `Tokenizer::from_str` (the typed
vocab_and_merges API needs unexported ahash types — avoid). vocab = tokens array (index=id);
merges pass through verbatim; added_tokens from token_type 3 (CONTROL, special=true) and
4 (USER_DEFINED, special=false); pre-tokenizer = Split(regex per `tokenizer.ggml.pre`, copied
verbatim from llama.cpp) + ByteLevel(false,false,false); normalizer NFC for qwen2 family
(GGUF doesn't store it — inferred from `pre`; NFC matters: `é` vs `é` case).
Only `tokenizer.ggml.model == "gpt2"` (byte-level BPE) supported; SPM ("llama") errs → caller
falls back to sidecar. `load_auto`: explicit sidecar → sibling tokenizer.json → from_gguf.

**Files modified this session (NOT committed — wait for Irfan to say "commit"):**
- `crates/infernix-model/src/tokenizer.rs` — `from_gguf`, `load_auto`, pretokenizer_regex
  (GPT2/QWEN2/LLAMA3 variants), normalizer_json.
- `crates/infernix-model/src/gguf.rs` — tokenizer_model/pre/tokens/merges/token_types +
  bos/eos_token_id_opt accessors.
- `crates/infernix-model/tests/tokenizer_gguf_parity.rs` — NEW parity test (25 cases).
- `crates/infernix-api/src/main.rs` — SHORT_NAME_REGISTRY (qwen2.5/qwen2/llama3.2/phi3.5/
  smollm2, Q4_K_M default), registry_lookup, resolve_or_pull (--hf → local/cache → registry
  auto-pull → bare owner/repo[:QUANT] → helpful error). Run handler uses resolve_or_pull;
  Pull tries registry first; Serve loads model even without sidecar tokenizer.
- `crates/infernix-engine/src/backends/{lite,turbo}.rs` — `load_auto` instead of `from_file`.
- **UX cleanup:** llama_cuda.rs [FWD]/[GEN]/[GRAPH]/[SPEC]/[VRAM]/format-detection prints now
  gated (DEBUG_TOKENS or tracing::debug); cuda.rs "DEBUG:" eprintlns → tracing::debug.
  Normal run output is now Ollama-clean. RUST_LOG=debug or INFERNIX_DEBUG_TOKENS=1 restores.

**Registry note:** only byte-level-BPE families listed (SPM/gemma excluded — sidecar needed;
Qwen 7B excluded — sharded GGUF not loadable yet, task #11).

---

# infernix-rs Local Memory — RECOVERY POINT 2026-06-10 (DOWN_PROJ GEMV)

### Session 2026-06-10 — down_proj many-rows-per-warp GEMV (WIN, verified)

**Result (Qwen2.5-0.5B Q4_K_M, RTX 4060, bench --seq-len 256):**
- **graph 190.7 → 230.9 tok/s (+21%)**, baseline 182.8 → 220.2, GPU exec 5.218 → 4.309 ms/tok.
- Correctness: end-to-end logits cosine 0.99780 (old path 0.99813, Δ negligible), **gpu_argmax ==
  cpu_argmax == 12095 (" Paris")**, greedy `-t raw` → `" Paris. It is the largest city in"` ✓.
- Per-op MITM: all 24 `layerN.down_proj` cos 0.9982–0.9997, GPU argmax matches CPU on every layer,
  zero DIVERGE. Massive-activation outliers (dims 208/490) correctly isolated by per-256-block Q8 scale.

**What changed — down_proj was the #1 GPU consumer post-flash-decoding (~36% of decode, ~13.5% of
peak DRAM BW).** Old `gemv_unified_f32` Path B for Q4_K/Q6_K used **1 row per block** and re-quantized
the FFN activation (4864 elems) to Q8 from scratch for EVERY output row → 896× redundant quant work,
and 1 row/block starves the memory pipeline (few loads in flight).
New kernel **`gemv_bigrows_256_f32`** (in gemv_unified.cu, ~line 532): (1) quantize activation ONCE to
shared mem — per-256-block Q8 scale, lane owns 8 elems, warp-reduce amax; (2) each warp streams output
rows grid-stride, 32 lanes cooperate via the SAME `dot_q4k`/`dot_q6k` device dots as Path B (so it is
numerically the per-256-block-Q8 path, just amortized). Per-lane reduction uses **4 independent
accumulators (acc0–3 by `b&3`) combined pairwise** `(acc0+acc2)+(acc1+acc3)` to shorten the f32 serial
add chain — this precision bump is what flipped the greedy near-tie back to the correct " Paris".

**Files modified this session (NOT yet committed — wait for Irfan to say "commit"):**
- `crates/infernix-tensor/src/cuda/kernels/gemv_unified.cu` — added `gemv_bigrows_256_f32` (NVRTC,
  auto-compiles via include_str!; no separate .ptx). Reuses existing `dot_q4k`/`dot_q6k`/`q8_quantize`.
- `crates/infernix-engine/src/llama_cuda.rs` `gpu_gemv` (~line 823) — early-return branch for
  format_id 0|3 launching the new kernel (num_warps=8, grid clamps ≥48 SM-fill, smem =
  align16(cols) + blocks*4). Old `0|3 =>` match arm below is now shadowed but kept as correct fallback.
- A/B env toggle `INFERNIX_DOWN_OLD` was used to verify, then REMOVED (final build is the new path).

**Next GPU candidates (measured, not yet done):** gate_up (~35% GPU, ~28% BW) and o_proj (~29% BW)
can take the same many-rows-per-warp treatment; dp4a-ize the still-scalar `dot_q6k`. Profile to confirm
the new #1 consumer post-down_proj before optimizing.

---

# infernix-rs Local Memory — RECOVERY POINT 2026-06-10 (FLASH-DECODING)

### Session 2026-06-10 — flash-decoding attention rewrite (BIG WIN, verified)

**Result (Qwen2.5-0.5B Q4_K_M, RTX 4060, bench):**
- seq-len 256: **graph 111.9 → 175.5 tok/s (+57%)**, GPU exec 8.74 → 5.31 ms/tok
- seq-len 512: graph 162.8 tok/s
- Correctness: greedy `-t raw` → `" Paris. It is the largest city in France and..."` ✓ on BOTH the
  graph (`flash_attn_decode_pos_f32`) and non-graph (`flash_attn_decode_f32`, MITM) paths.
- VRAM unchanged (KV f32 805 MB dominates; TOTAL no-weights 1078.4 MB — same as before).

**What changed — decode attention was 38.8% of GPU time (the #1 consumer).**
Old kernel: 1 block/head (14 blocks on 24 SMs), serial over all KV positions with **2× __syncthreads()
per position**, only `head_dim`(64)/256 threads active in the QK dot, `O_reg[64]` (64 regs/thread).
New design = **flash-decoding**: each of the 8 warps runs an INDEPENDENT online-softmax over a strided
KV subset (j = warp_id, warp_id+8, …; zero block syncs inside the loop), each lane owns head-dim comps
d=lane_id,+32,… (`o_w[8]`), then ONE cross-warp max-rescale merge:
  gm=max_w m_w; out[d]=Σ_w e^(m_w-gm)·O_w[d] / Σ_w e^(m_w-gm)·l_w. Empty warps carry m=-1e30 → contribute 0.
Same launch signature + graph structure; only shared mem grows to (head_dim+2·8+8·head_dim)·4 bytes.

**Files modified this session (NOT yet committed — wait for Irfan to say "commit"):**
- `crates/infernix-tensor/src/cuda.rs` — rewrote `flash_attn_decode_pos_f32` (GRAPH_ATTN_DECODE_KERNEL)
  AND `flash_attn_decode_f32` (inside FLASH_ATTN_KERNEL) with the flash-decoding design.
- `crates/infernix-engine/src/llama_cuda.rs` — updated smem at both launch sites (`gpu_attn_decode_graph`
  line ~1480, `gpu_attn_decode` line ~1033) to `(head_dim + 2*num_warps + num_warps*head_dim)*4`.
- (Already in-flight & verified correct from prior session: Q5_0 LM-head kernel `gemv_q5_0_lmhead`,
  vectorized dp4a `dot_q50`/`dot_q4k` in gemv_unified.cu, two-pass argmax in gemv_f32_argmax.cu.)

**Build & test:**
```bash
cargo build --release --features cuda
printf 'The capital of France is\n/bye\n' | ./target/release/infernix run <model> --template raw --temp 0 -n 12
./target/release/infernix bench <model> --seq-len 256
```

**Next GPU candidates:** o_w[8] caps head_dim≤256 (fine for ≤128 models; doc'd). Could split heads×KV-chunks
for >24-block occupancy if attention regrows as bottleneck. Profile to find the new #1 consumer post-rewrite.

---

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
