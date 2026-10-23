// Element-wise CUDA kernels.
//
// This file mirrors the inline `ELEMENTWISE_KERNEL` source in
// `src/cuda.rs` (the ABI every launch site pushes against). The checked-in
// `elementwise.ptx` is regenerated from that inline source by
//   cargo test -p infernix-tensor --features cuda --test ptx_regen -- --ignored
// and `recompile_ptx.sh` compiles this .cu. Both paths MUST produce the same
// kernel manifest (`add_f32:4 add_into_split_f32:4 scale_inplace_f32:3
// softcap_inplace_f32:3 store_to_cache_f32:4`) — a drifted .ptx is rejected by
// `load_ptx_file_checked` and forces the NVRTC fallback, which produces PTX
// too new for old drivers (CUDA_ERROR_UNSUPPORTED_PTX_VERSION on driver 470).
//
// NOTE: the f32 `copy_embedding` and `copy_embedding_f16` kernels deliberately
// do NOT live here. `copy_embedding_f16` is loaded as its own module from
// `COPY_EMBEDDING_F16_KERNEL` (cuda.rs) so it stays available even when this
// module is stale; the f32 variant is dead code (no launch site).

extern "C" __global__ void add_f32(float* __restrict__ output, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    output[idx] = a[idx] + b[idx];
}

// Store a vector into KV cache at a given offset.
// cache: [max_seq_len * kv_dim], src: [kv_dim], offset = pos * kv_dim, n = kv_dim
extern "C" __global__ void store_to_cache_f32(float* __restrict__ cache, const float* __restrict__ src, int offset, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    cache[offset + idx] = src[idx];
}

// Gemma-family input embedding scale: embed_buf[i] *= scale.
// Gemma2/3 multiply the token embedding by sqrt(n_embd) before the first
// transformer layer (llama.cpp src/models/gemma2.cpp embed_scale).
extern "C" __global__ void scale_inplace_f32(
    float* __restrict__ buf, float scale, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    buf[idx] *= scale;
}

// Logit / attention softcap (Gemma2): out = tanh(x / cap) * cap.
// Bounded gradient version of clipping; preserves order so argmax/top-k are
// equivalent to the unsoftcapped logits, but bounds the dynamic range. We
// apply it to final logits when arch_variant.final_logit_softcap > 0.
extern "C" __global__ void softcap_inplace_f32(
    float* __restrict__ buf, float cap, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = buf[idx];
    float inv = 1.0f / cap;
    buf[idx] = tanhf(x * inv) * cap;
}

// Batched n=2 residual add for the speculative-decode batched FFN path.
// Adds src[0..n) into a0 and src[n..2n) into a1 in ONE launch, replacing
// two sequential add_f32 calls + their double launch overhead.
//   a0 : [n] f32 - token 0 running hidden state (read+write).
//   a1 : [n] f32 - token 1 running hidden state (read+write).
//   src: [2n] f32 - concatenated FFN-down outputs [t0 | t1].
extern "C" __global__ void add_into_split_f32(
    float* __restrict__ a0,
    float* __restrict__ a1,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a0[idx] += src[idx];
    a1[idx] += src[idx + n];
}
