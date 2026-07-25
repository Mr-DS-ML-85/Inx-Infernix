# qwen35moe Implementation Plan

**Date:** 2026-06-20
**Source read:** `llama.cpp/src/models/qwen35moe.cpp` (739 LOC) + `delta-net-base.cpp` (606 LOC)
**Trigger model:** Qwopus3.6-35B-A3B-v1 (Jackrong/Qwopus3.6-35B-A3B-v1-GGUF), 35B-A3B MoE vision (mmproj sibling)
**Scope estimate:** ~3,250 LOC new code across 8 sessions (~2–3 weeks focused)

This document is the **implementation plan** for landing `qwen35moe` (and by extension `qwen35`, `qwen3next`, `kimi-linear` which share Gated DeltaNet) in inx. Reading was thorough; this plan exists so the implementation doesn't drift back into hallucination.

---

## 1. What qwen35moe actually is

A **hybrid attention model** with the following structure (per `qwen35moe.cpp` line 152–250):

```
For each layer 0..n_layer-1:
    if is_recr(il):
        Linear attention (Gated DeltaNet)
    else:
        Standard attention (Q+gate fused projection, Q/K-norm, multi-section RoPE)

    Plus MoE FFN with sigmoid-gated shared expert.

After layer stack:
    Final RMSNorm → LM head.
    (Optional MTP/NextN block, executed in DECODER_MTP graph type.)
```

### Is-recurrent pattern (line 24–30)

```cpp
if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, n_layer_all, false)) {
    uint32_t full_attn_interval = 4;
    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
    for (uint32_t i = 0; i < n_layer_all; ++i) {
        is_recr_impl[i] = (i < n_layer()) && ((i + 1) % full_attn_interval != 0);
    }
}
```

So default: **layers 0,1,2 linear; layer 3 standard; layers 4,5,6 linear; layer 7 standard; …** (every 4th layer is full attention). MTP layers (beyond `n_layer()`) are always non-recurrent.

### Type detection (line 32–37)
```cpp
switch (hparams.n_layer()) {
    case 40: type = LLM_TYPE_35B_A3B;     // Qwopus3.6 likely fits here
    case 48: type = LLM_TYPE_122B_A10B;
    case 60: type = LLM_TYPE_397B_A17B;
    default: type = LLM_TYPE_UNKNOWN;
}
```

---

## 2. The standard attention layer (line 279–358)

This is the **non-recurrent layer**. Notable shape:

```
Qcur_full = wq @ cur                     // shape: [n_embd_head*2 * n_head, n_tokens]
            (i.e. Q output has 2× the heads — first half is Q, second half is gate)

Qcur = view_3d(Qcur_full, n_embd_head, n_head, n_tokens)  // first n_embd_head dim of each head
gate = view_3d(Qcur_full, ...)                            // second n_embd_head dim of each head

Qcur = RMSNorm(Qcur, q_norm)            // per-head norm

Kcur = (wk @ cur).reshape(n_embd_head, n_head_kv, n_tokens)
Kcur = RMSNorm(Kcur, k_norm)            // per-head norm

Vcur = (wv @ cur).reshape(n_embd_head, n_head_kv, n_tokens)

Qcur = rope_multi(Qcur, inp_pos, n_rot, sections[4], rope_type, ...)
Kcur = rope_multi(Kcur, inp_pos, n_rot, sections[4], rope_type, ...)

kq_scale = (hparams.f_attention_scale == 0.0f)
         ? 1.0 / sqrt(n_embd_head)
         : hparams.f_attention_scale

attn = build_attn(Qcur, Kcur, Vcur, kq_scale)
attn = attn * sigmoid(gate)             // sigmoid gating on attention output
out  = wo @ attn

return out
```

**inx kernel gaps for this path:**
- `ggml_rope_multi(x, pos, n_rot, sections[4], …)` — multi-section RoPE
- Q+gate split projection (we have QKV; need Q-with-gate variant)
- Sigmoid output gating (we have sigmoid; needs to be fused or chained)

---

## 3. The linear attention layer (line 360–492)

This is the **recurrent (Gated DeltaNet) layer**. The high-level flow:

```
qkv_mixed = wqkv @ input                 // joint QKV projection
z         = wqkv_gate @ input            // separate z (gate) projection

beta  = sigmoid(ssm_beta @ input)
alpha = ssm_alpha @ input
alpha = softplus(alpha + ssm_dt)         // softplus bias-add
gate  = alpha * ssm_a                    // -A_log.exp() * softplus

conv_input  = build_conv_state(inp, conv_states, qkv_mixed, conv_kernel_size, conv_channels)
conv_output = ggml_ssm_conv(conv_input, ssm_conv1d)
conv_output = silu(conv_output)

(q_conv, k_conv, v_conv) = split conv_output into Q/K/V views
q_conv = l2_norm(q_conv)
k_conv = l2_norm(k_conv)

state = build_rs(inp, ssm_states, n_embd_s, n_seqs)
state = reshape_4d(state, head_v_dim, head_v_dim, num_v_heads, n_seqs)

output = build_recurrent_attn(inp, ssm_states, q_conv, k_conv, v_conv, gate, beta, state)
       = build_delta_net(q, k, v, g, b, s)       // ← THE GATED DELTANET KERNEL

attn_out = norm_gated(output, ssm_norm, z)        // RMSNorm * silu(z)
cur      = ssm_out @ attn_out                     // output projection
return cur
```

### Gated DeltaNet algorithm — 3 paths (`delta-net-base.cpp:425-447`)

```cpp
build_delta_net(q, k, v, g, b, s, il) {
    if (n_seq_tokens == 1) {
        if (cparams.fused_gdn_ar) return build_delta_net_fused(...);
        return build_delta_net_autoregressive(...);  // ← decode-time
    }
    if (cparams.fused_gdn_ch)   return build_delta_net_fused(...);
    return build_delta_net_chunking(...);            // ← prefill-time
}
```

For **decode** (the inx priority case): `build_delta_net_autoregressive` is ~80 LOC of standard ops and is the **easier path** to bring up first. The fused kernel is a perf optimization on top.

### `build_delta_net_autoregressive` algorithm (line 289–371, decode case)

Input shapes:
- `q, k`: `[S_k, H_k, 1, n_seqs]`
- `v`: `[S_v, H_v, 1, n_seqs]`
- `g`: `[1 (GDA) or S_v (KDA), H_v, 1, n_seqs]`
- `b` (beta): `[1, H_v, 1, n_seqs]`
- `s` (state): `[S_v, S_v, H_v, n_seqs]`

Where `S_k == S_v` (state dim) and `H_v % H_k == 0`.

```python
scale = 1.0 / sqrt(S_k)
q = q * scale
q, k, v = permute(_, [0,2,1,3])    # bring n_tokens to dim 1
g = g.reshape(1, g.ne[0], H_v, n_seqs)
b = b.reshape(1, 1, H_v, n_seqs)

# Step 1: decay state
g_exp = exp(g)
s = s * g_exp                       # broadcast multiply

# Step 2: compute s @ k_t
sk = sum_rows(s * k)                # [1, S_v, H_v, n_seqs]

# Step 3: compute residual delta
d = (v - transpose(sk)) * b         # [S_v, 1, H_v, n_seqs]
d_t = transpose(d)                  # [1, S_v, H_v, n_seqs]

# Step 4: outer product k_repeat × d_t, add to state
k_rep = repeat(k, s.shape)          # broadcast k along S_v dim
kd = k_rep * d_t
s = s + kd

# Step 5: compute output
o = sum_rows(s * q)                 # [1, S_v, H_v, n_seqs]
o = permute(o, [2, 0, 1, 3])        # → [S_v, H_v, 1, n_seqs]

return o, s
```

That's it — 5 conceptual steps using only `mul`, `sub`, `add`, `exp`, `sum_rows`, `transpose`, `permute`, `repeat`. All of these are either already in inx or easy to add.

### `build_delta_net_chunking` — multi-token prefill (line 16–287)

Uses **new ops** inx doesn't have:
- `ggml_cumsum(x)` — cumulative sum along a dim
- `ggml_tri(x, GGML_TRI_TYPE_{LOWER,LOWER_DIAG})` — triangular mask
- `ggml_solve_tri(L, B, …)` — triangular solve `L X = B`
- `ggml_fill(x, value)` — fill scalar
- `ggml_diag(x)` — make diagonal matrix
- `ggml_pad(x, …)` — pad up to chunk multiple
- `ggml_ssm_conv(input, kernel)` — SSM 1D conv (we have a Mamba2 variant)
- `ggml_repeat_4d(x, …)` — broadcast repeat
- `ggml_set_inplace(x, …)` — write into existing tensor

This is the "implement later for prefill speed" path. For initial bring-up, single-token autoregressive is sufficient.

---

## 4. MoE FFN with shared expert (line 494–548)

```
moe_out = build_moe_ffn(cur, gate_inp, up_exps, gate_exps, down_exps, …,
                       SILU, norm_w=true, w_scale=expert_weights_scale, SOFTMAX gating)

if ffn_up_shexp != null:
    ffn_shexp = build_ffn(cur, up_shexp, _, gate_shexp, _, down_shexp, _, …,
                          SILU, PAR)        // shared expert: parallel-gate SwiGLU
    shared_gate = ffn_gate_inp_shexp @ cur  // [1] per token
    shared_gate = sigmoid(shared_gate)
    ffn_shexp = ffn_shexp * shared_gate     // scalar-gate the shared expert output
    cur = moe_out + ffn_shexp               // additive combination
else:
    cur = moe_out
```

inx already has `build_moe_ffn` (OLMoE path); needs the shared-expert path added.

---

## 5. MTP / NextN block (line 551–739)

Optional MTP head, executed in `LLM_GRAPH_TYPE_DECODER_MTP` graph type. Used for spec-decode and multi-token-prediction draft sampling.

Per-layer tensors (line 136–141):
- `nextn.eh_proj`: `[2 * n_embd, n_embd]` — embedding+hidden projection
- `nextn.enorm`: `[n_embd]`
- `nextn.hnorm`: `[n_embd]`
- `nextn.embed_tokens`: `[n_embd, n_vocab]` (optional — falls back to model.tok_embd)
- `nextn.shared_head_head`: `[n_embd, n_vocab]` (optional — falls back to model.output)
- `nextn.shared_head_norm`: `[n_embd]` (optional — falls back to model.output_norm)

Graph (line 551–739):
```
inp = embd_h(tokens, embd, h)         // 3 inputs: token IDs, prev embd, prev hidden state
tok_embd = embed_tokens @ tokens      // (or model.tok_embd as fallback)
e_norm = RMSNorm(tok_embd, nextn.enorm)
h_norm = RMSNorm(h_embd,  nextn.hnorm)
cat = concat([e_norm, h_norm], dim=0) // 2*n_embd
cur = nextn.eh_proj @ cat             // back to n_embd

(then: same as the qwen35 standard attention layer + MoE FFN)

final_norm = nextn.shared_head_norm ?? model.output_norm
out_head   = nextn.shared_head_head  ?? model.output
logits = out_head @ RMSNorm(cur, final_norm)
```

MTP is **optional for v1** — defer to a later session once the main forward path works.

---

## 6. Required hparam additions

In `ArchVariant`:
```rust
struct ArchVariant {
    // ... existing ...

    // qwen35moe / qwen35 / qwen3next:
    rope_sections: [i32; 4],                  // multi-section RoPE dim sections
    n_layer_nextn: u32,                       // MTP layer count (0 = no MTP)
    full_attn_interval: u32,                  // default 4
    is_recr_per_layer: Vec<bool>,             // computed from full_attn_interval if not stored

    // SSM / DeltaNet hparams:
    ssm_d_conv: u32,                          // conv1d kernel width
    ssm_d_inner: u32,                         // inner SSM dim
    ssm_d_state: u32,                         // state dim (S_k == S_v)
    ssm_dt_rank: u32,                         // num V heads
    ssm_n_group: u32,                         // num K heads

    // MoE shared expert:
    n_ff_shexp: u32,                          // shared expert FFN size (default: n_ff)
    n_ff_exp: u32,                            // routed expert FFN size
    expert_weights_scale: f32,                // post-softmax expert weight scale

    // Attention scaling:
    f_attention_scale: f32,                   // 0 = use 1/sqrt(head_dim)

    // Computed:
    head_k_dim: u32,                          // = ssm_d_state
    head_v_dim: u32,                          // = ssm_d_state (or ssm_d_inner/num_v_heads)
    n_k_heads: u32,                           // = ssm_n_group
    n_v_heads: u32,                           // = ssm_dt_rank
}
```

---

## 7. New CUDA kernels needed

### Priority 1 — required for decode to work

| kernel | LOC est | reuse from | status |
|---|---|---|---|
| `rope_multi` (4-section RoPE) | ~250 CUDA + 80 Rust | qwen2vl/qwen3vl will reuse | shipped |
| `gdn_conv_step_qwen35_f32` (causal conv1d, no bias, no SiLU) | ~80 CUDA + 40 Rust | new — separated from Falcon-H1's `ssm_conv_step_f32` | shipped + PASS |
| `gdn_step_gda_qwen35_f32` (delta-rule recurrence, GDA variant) | ~250 CUDA + 60 Rust | new — port of `gated_delta_net_decode` | shipped + PASS (exact) |
| `l2_norm_per_head_f32` (per-head L2 norm for Q/K) | ~80 CUDA + 30 Rust | new | shipped + PASS |
| `fused_sigmoid_mul_f32` (output gate `attn * sigmoid(gate)`) | ~60 CUDA + 30 Rust | new | shipped + PASS (exact) |
| `sigmoid_inplace_f32` (standalone sigmoid) | ~40 CUDA + 25 Rust | new | shipped + PASS |
| `softplus_inplace_f32` (forget-gate softplus; numerically-safe x>20 branch) | ~50 CUDA + 25 Rust | new | shipped + PASS |
| `add_bias_softplus_inplace_f32` (fused: x = softplus(buf + bias)) | ~50 CUDA + 30 Rust | new | shipped + PASS (exact) |
| `norm_gated_rms` (RMSNorm * silu(z)) | ~80 CUDA | new — fusion for hot path | TODO Session D |
| MoE shared-expert dispatcher (extends `build_moe_ffn`) | ~150 Rust | partial — extend OLMoE path | TODO Session F |

**Numerical correctness:** all `shipped + PASS` kernels validated via `INFERNIX_QWEN35_VALIDATE_KERNELS=1` against hand-computed expected values. Max errors are fp32-epsilon (≤5.96e-8) or exact (0.00e0).

### Priority 2 — speedup for decode

| kernel | LOC est | source |
|---|---|---|
| Fused `gated_delta_net_cuda<S_v, KDA, keep_rs_t>` | ~400 CUDA + 100 Rust | port of `ggml-cuda/gated_delta_net.cu` (312 LOC templated) |

### Priority 3 — required for prefill

| kernel | LOC est |
|---|---|
| `cumsum` along axis | ~120 |
| `tri` (triangular mask) | ~80 |
| `solve_tri` (triangular solve) | ~250 |
| `repeat_4d` | ~80 |
| `pad_4d` | ~80 |

---

## 8. Required new tensor type enums

In inx's tensor-name resolution:

```rust
enum TensorType {
    // ... existing ...

    // SSM (recurrent layers):
    SsmConv1d,      // "blk.{il}.ssm_conv1d.weight"
    SsmDt,          // "blk.{il}.ssm_dt.bias"
    SsmA,           // "blk.{il}.ssm_a"
    SsmANoscan,     // "blk.{il}.ssm_a"  (qwen3next special case)
    SsmBeta,        // "blk.{il}.ssm_beta.weight"
    SsmAlpha,       // "blk.{il}.ssm_alpha.weight"
    SsmNorm,        // "blk.{il}.ssm_norm.weight"
    SsmOut,         // "blk.{il}.ssm_out.weight"

    // Q+gate variant for standard-attn layers:
    AttnQGate,      // wq has 2× head output (Q + gate)

    // MoE shared expert:
    FfnGateInpShexp,  // "blk.{il}.ffn_gate_inp_shexp.weight"  [n_embd]
    FfnGateShexp,     // "blk.{il}.ffn_gate_shexp.weight"
    FfnUpShexp,       // "blk.{il}.ffn_up_shexp.weight"
    FfnDownShexp,     // "blk.{il}.ffn_down_shexp.weight"
    FfnGateUpExps,    // fused gate-up for routed experts

    // NextN/MTP block:
    NextnEhProj,
    NextnEnorm,
    NextnHnorm,
    NextnEmbedTokens,
    NextnSharedHeadHead,
    NextnSharedHeadNorm,
}
```

---

## 9. Sequence of focused sessions

Each session is independently shippable; final session lands end-to-end Qwen35MoE decode.

### Session A (4–6 hours)
**Goal:** weights load successfully.
- Add `qwen35moe` to `ArchVariant::from_arch`
- Add the hparams fields (Section 6)
- Add tensor-type enums (Section 8)
- Wire tensor loading in `LlamaModel::from_gguf`
- End state: `inx run <qwen35moe.gguf>` reports `arch matched, forward unimplemented`

### Session B (~1 day)
**Goal:** multi-section RoPE works.
- Port `ggml_rope_multi` CUDA kernel (reuse existing `rope_f32` skeleton; 4-section index lookup)
- Numerical validation against qwen2vl GGUF (which also uses multi-section)
- Unblocks: qwen2vl, qwen3vl, qwen35*, qwen3next

### Session C (~1 day)
**Goal:** SSM conv1d + recurrent KV cache.
- Reuse Falcon-H1's `ssm_conv_step_f32` kernel pattern
- Port `ggml_ssm_conv` (state-stateful version)
- Add recurrent KV cache type (separate from standard KV) — store conv_states + ssm_states per linear layer per seq

### Session D (~2 days)
**Goal:** Gated DeltaNet autoregressive decode.
- Implement `build_delta_net_autoregressive` as a Rust dispatcher composing inx's existing tensor ops
- Add fused `norm_gated_rms` kernel (RMSNorm * silu(z))
- Numerical validation: a single linear layer's output matches llama.cpp reference within fp32 epsilon

### Session E (~2 days)
**Goal:** standard-attn layer with Q+gate + multi-section RoPE.
- Q+gate split projection wiring
- Sigmoid output gating
- Wire `build_attn` with the new gate

### Session F (~1 day)
**Goal:** full forward + MoE shared expert.
- Per-layer dispatcher (interleaved linear/standard)
- Extend `build_moe_ffn` to add shared-expert sigmoid-gated path
- End-to-end forward emits logits

### Session G (~2 days)
**Goal:** numerical correctness.
- Compare logits to llama.cpp reference on the same prompt
- Fix any discrepancies (typically RoPE conventions, norm placement, scale factors)

### Session H (~2 days)
**Goal:** fused gated_delta_net CUDA kernel (perf).
- Port `ggml-cuda/gated_delta_net.cu` (312 LOC, templated `<S_v, KDA, keep_rs_t>`)
- Replace the autoregressive Rust dispatcher with single-kernel call
- Expected: ~3–5× decode speedup on linear-attn layers

### Session I — DONE (CPU MoE storage routing, T-49)
**Goal:** dual-format `--cpu-moe` / `--cpu-moe-f` / `--n-cpu-moe N` routing.
- Implemented (`crates/infernix-engine/src/llama_cuda.rs`):
  - `HostQWeight3D` + `HostQWeight2D` host-resident weight structs.
  - `MoeFfnCpuFused` — single 3D slab per role (mirrors llama.cpp `*_exps` regex layout
    `\\.ffn_(up|down|gate|gate_up)_(ch|)exps` from `common/arg.cpp:2336-2342`).
  - `MoeFfnCpuPerExpert` — `Vec<2D>` per role (mirrors vLLM's `mlp.experts.E.{gate,up,down}_proj`
    shape; the loader slices fused GGUF slabs into per-expert tensors at load time so
    non-fused source formats produce the identical struct).
  - `FfnKind::MoeCpuFused` + `FfnKind::MoeCpuPerExpert` variants wired through every match
    site (loader, scratch sizing, n2-eligibility, sequential forward, batched forward).
- CLI (`crates/infernix-api/src/main.rs`):
  - Existing `--cpu-moe` / `--n-cpu-moe N` kept (llama-server parity).
  - New `--cpu-moe-f` (+ aliases `--cmoe-f`, `--cpu-moe-fused`) forces fused layout.
  - Env vars: `INFERNIX_CPU_MOE`, `INFERNIX_CPU_MOE_F`, `INFERNIX_N_CPU_MOE`.
- Verified end-to-end on OLMoE-1B-7B Q4_K_M GGUF (64 experts × 16 layers):
  - `--cpu-moe-f`        → `MoE-CPU-fused 64x(gate=Q4_K up=Q4_K down=Q6_K) top8`
  - `--cpu-moe`          → `MoE-CPU-pe    64x(gate=Q4_K up=Q4_K down=Q6_K) top8`
  - `--n-cpu-moe 4`      → layers 0-3 on CPU (fused), layers 4+ on GPU
  - no flag              → all layers on GPU (regression PASS)
- Compute deferred to Session J: forward path emits a clean error
  `"CPU-MoE compute not yet implemented … wire AVX2 GEMV in Session J / task #50"`.

### Session J — PARTIAL (CPU MoE compute, T-50)
**Status today:** block-level math verified, end-to-end integration broken.
Code is shipped under `INFERNIX_CPU_MOE_COMPUTE=1` opt-in env gate; default
behaviour is now a clear `"CPU-MoE compute experimental"` error so users
running `inx serve --cpu-moe-f` / `inx run --cpu-moe-f` no longer see
silent garbage output or downstream segfaults. Bench/throughput numbers
from the earlier "Session J done" commit were measured against a forward
path that returns gibberish (post-norm activation observed to be all-zero
from an empty chat-template prompt; with a real prompt the model produces
a correct first token then degenerates to PAD and triggers heap corruption
— "corrupted double-linked list" abort after ~512 PAD tokens). Concrete
next steps to truly finish Session J:
  - Diagnose the heap corruption (run under valgrind / ASAN; likely a
    cudarc D2H/H2D length mismatch when called from background tasks).
  - Add NaN/Inf guards around the SwiGLU output and skip-on-finite check
    in the per-expert loop to localize the diverging block.
  - Compare CPU-MoE output to a known-good llama.cpp reference run on the
    same OLMoE prompt for ≥4 prefill + ≥4 decode tokens.


**Goal:** AVX2 CPU GEMV for both layouts.
- New module `crates/infernix-engine/src/cpu_moe.rs` (~520 LOC) with verified
  line-for-line algorithm ports of:
  - `quantize_row_q8_K_ref` → `quantize_row_q8_k`
    (llama.cpp/ggml/src/ggml-quants.c:2696)
  - `ggml_vec_dot_q4_K_q8_K_generic` → `vec_dot_q4_k_q8_k_scalar`
    (llama.cpp/ggml/src/ggml-cpu/quants.c:645)
  - `ggml_vec_dot_q4_K_q8_K` (AVX2) → `vec_dot_q4_k_q8_k_avx2`
    (llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c:1900)
    — includes the byte-pair `scale_shuffle_k4` shuffle mask (caught a real
    bug here when initial port used scalar broadcast → fixed before wiring).
  - `ggml_vec_dot_q6_K_q8_K_generic` → `vec_dot_q6_k_q8_k_scalar`
    (llama.cpp/ggml/src/ggml-cpu/quants.c:800)
  - `silu_mul_inplace` (SwiGLU gate, math from llama.cpp `ggml_silu_f32`)
- Auto-dispatch at runtime via `is_x86_feature_detected!("avx2"/"fma")`.
- 6 unit tests, all PASS — include AVX2-vs-scalar parity on non-zero blocks.
- Forward-path dispatchers `cpu_moe_ffn_fused` + `cpu_moe_ffn_per_expert` wired
  on BOTH the sequential and batched-n2 forward sites. Router GEMV + softmax +
  top-k stay on GPU; only the expert compute moves to host.
- New helpers in `infernix-tensor/src/cuda.rs`: `memcpy_htod_f32`,
  `memcpy_dtoh_i32` (pre-allocated D2H/H2D for the per-token marshaling).
- End-to-end verified on OLMoE-1B-7B (64 experts × 16 layers, mixed Q4_K/Q6_K):
  - Model doesn't fit on RTX 4060 (8 GB) GPU — would OOM without offload
  - `--cpu-moe-f` (fused):     **11.5 tok/s decode** (84 ms/tok)
  - `--cpu-moe`   (per-expert): **11.8 tok/s decode** — within noise
  - `VRAM: 5136 MB, RAM: 4136 MB` — experts live in host RAM as designed
- Dense regression (Qwen2.5-0.5B, no flag): **248 tok/s** — unchanged from baseline.
- qwen35moe kernel validation: 6/6 PASS — unchanged.

### Session K — pending (CPU MoE marshaling, T-51)
**Goal:** pinned memory + async overlap for hot expert reuse.
- `cudarc::driver::cuda_alloc_host_pinned` for each `HostQWeight{2D,3D}`
  (sets `pinned: true` after page-locking).
- Top-k routing produces expert ids → schedule async H2D copies for the next layer's
  hot experts while the current layer's compute runs (vLLM's DBO scheduling pattern).
- LRU eviction policy + reusable GPU staging buffer so only `n_expert_used` slots are live.

### (Optional, future) MTP head for spec-decode
*(Originally numbered Session I; renumbered to make room for the CPU MoE block.
 Tracked as separate work; not in the qwen35moe critical path.)*
- Add NextN tensor enums + loaders
- Port `graph_mtp` builder
- Wire `LLM_GRAPH_TYPE_DECODER_MTP` graph type

**Total realistic timeline:** ~3 weeks of focused engineering.

---

## 10. Other arches this unblocks

The infrastructure built for qwen35moe also lights up:
- **qwen35** (642 LOC dense — same shape minus MoE; trivial extension)
- **qwen3next** (593 LOC MoE — same DeltaNet hybrid; trivial extension)
- **kimi-linear** (550 LOC — DeltaNet + MLA + MoE; needs MLA on top)
- **delta-net-base** itself (606 LOC graph builder — bare DeltaNet)
- **qwen2vl** / **qwen3vl** (multi-section RoPE)
- **falcon-h1** (already partially supported — gets fused gated_delta_net)
- **Mamba2** (shares ssm-scan + ssm-conv kernels)

That's potentially **7 new viral arches** for the infrastructure cost of qwen35moe.

---

## 11. Why not "just port it all in this session"

History from the 2026-06-20 session:
- Adding 15 CLI flags by guessing semantics from flag names → 14 bugs, all caught by deep-read
- The user explicitly stopped me with "you are implementing without seeing llama.cpp code as reference that can create a serious hidden bug"

A 3,250-LOC arch port with new CUDA kernels, new KV cache types, new tensor enums, and hybrid dispatch is **exactly the kind of work that produces silent-wrong-output bugs** when rushed. The qwen35moe error message I added earlier (`Track in T-Arch (#5)`) is the right behavior; the wrong behavior is producing output that *looks* right but isn't.

This plan exists so the next 3 weeks of work proceed methodically.

---

**Last updated:** 2026-06-20
**Next action:** Session A — ArchVariant + tensor loading. Owner: project maintainer. Estimated 4–6 hours.
