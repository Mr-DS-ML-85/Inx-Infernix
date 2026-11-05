[← README](../README.md)

# Roadmap history (phases) and design rules

### Phase 1 — mmvq port (✅ COMPLETE)
- [x] P1.1 Q8_1 activation pre-quant kernel
- [x] P1.2 Q4_K mmvq (nwarps=2)
- [x] P1.3 Fused gate+up SwiGLU
- [x] P1.4 Q5_0 + Q6_K mmvq
- [x] P1.5 Q4_K MoE mmvq (mul_mat_id)
- [x] Q8_0 mmvq

### Phase 2 — Throughput unlock (🟡 IN PROGRESS)
- [x] **P2.1 Batched mmvq (ncols 1..8)** — Q4_K / Q6_K / Q5_0 / Q8_0 kernels, `gemv_dq8` per column for every other format
- [x] **P2.2 Batched forward path** — N-column forward for prefill and speculative verify
- [x] **P2.3 N-gram speculative decode** — context lookup (`ngram-simple`) fused with MTP, exact under sampling
- [x] **Batched CPU GEMM** — Q4_K / Q6_K / Q8_0 multi-row kernels (prefill, verify, `--pof`)
- [x] **P2.4 Batched prefill** — tensor-core GEMM + FA2 attention; every GGUF format (`bench` pp fixed)
- [x] Native CPU kernels for Q2_K / Q3_K / Q5_K / Q4_0 / Q4_1 / Q5_0 / Q5_1 (x86 AVX2, ARM NEON)
- [x] **VRAM hot-expert cache** (`INX_GPUEXPERT=1`) — top-k routed experts in VRAM, LRU slots; Ornith-1.5-35B decode **33.5 → 60.3 tok/s** (1.8×, arch-agnostic)

### Phase 3 — KV + attention (IN PROGRESS)
- [x] KV cache int8 / k8v4 / int4 (`--kv-type`, `-ctk/-ctv`), rotated int4
- [x] PagedAttention block table (`--paged-kv`), radix prefix cache (`--radix-cache`)
- [x] OpusEdge KV eviction with int4 ghost tier (`--kv-cache opusedge`)
- [x] Tensor-core prefill attention for f16 / int8 / k8v4 / int4 caches
- [ ] FA-3 / WMMA tensor-core attention decode

### Phase 4 — Arch coverage (ONGOING)
- [x] Gemma2 (GEGLU + sandwich norm + softcap + ISWA) — validated on gemma-2-2b-it
- [ ] Wire Phi3 longrope
- [ ] Mixtral MoE end-to-end test
- [ ] Llama4 use_kq_norm post-RoPE
- [ ] DeepSeek-V2/V3 MLA (Phase 9)
- [ ] Mamba1 / RWKV6/7 / Jamba (Phase 9)

### Phase 5 — Beyond 800 tok/s
- [ ] EAGLE-3 speculative (see Next)
- [x] MTP (NextN drafter, `--spec-type draft-mtp` / `--mtp-shared`) — correct; gated off where it does not pay
- [x] Continuous batching + chunked prefill (`serve --parallel N`, generic layer stack)
- [ ] Multi-GPU tensor parallel
- [x] Distributed pipeline parallel (`inx worker`, `--peers` / `--discover`) — quantized CPU stages, reconnect
- [x] MoE expert parallelism over the network (`--expert-peers`) with the GPU expert cache
- [x] Partial offload `--pof N|auto` for dense models (Qwen3.8-27B on 8 GB), MTP + lookup on the split
- [x] CPU backend for run / serve / bench; NEON kernels for AArch64 (sdot + baseline tiers)
- [x] Distributed `serve` / `bench` / REPL on the ring, speed-weighted split, hybrid prefix snapshots, link timeouts
- [x] Release binaries: Linux x64 (CUDA / CPU), Linux arm64 / armv7, Android arm64 / armv7
- [x] Expert parallelism re-validated in the REPL and `serve` (Ornith-35B + a worker holding 1/5 of the experts)
- [ ] GPU-streamed prefill for `--pof` host layers (time to first token)
- [x] i8mm (`smmla`) prefill kernels on ARM (Q4_K / Q6_K / Q8_0, bit-identical to sdot)
- [ ] Measured i8mm numbers from phones / Pi / homelab
- [ ] GPU pipeline stages, RDMA verbs transport

## 🤝 Design Rules

1. **Pure Rust.** No `cc =`, no `cmake`, no `bindgen`, no `pyo3` in the live build. `pyo3` is a feature-gated optional dep.
2. **No cuBLAS/cuDNN/NCCL/TensorRT.** Every kernel is hand-written CUDA-C compiled via NVRTC at runtime.
3. **All-in-one file when wiring matters.** Tokenizer dispatch lives in one file because cross-file wiring was the historic bug surface.
4. **Bit-identical correctness gates every kernel ship.** Greedy decode must match the reference path before a new kernel is enabled by default.
5. **Measured numbers only.** No ™ TFLOPS™ marketing — `infernix bench` is the source of truth.
