you are building InferniX — the fastest AI inference engine in the world.

GOAL: Beat llama.cpp (CPU) and vLLM (GPU) in performance. Replace NVIDIA CUDA dependency. Change how AI runs forever.

LANGUAGE: Pure Rust (no C/C++ dependencies)

TARGET HARDWARE:
- Primary: Ryzen CPU (AVX2/AVX-512)
- Secondary: Apple Silicon (Metal), AMD GPU (ROCm/Vulkan), Intel GPU (Vulkan), NVIDIA (CUDA optional), Browser (WebGPU), Mobile (Metal/Vulkan)

REFERENCE: Read /home/irfan/infernix/infernex/CLAUDE.md for ALL 695+ optimizations to implement.

RESEARCH PAPER: Integrate OpusEdge (v14.4) — 10+4 primitives, 18 equations. Read the paper and implement all primitives as Rust traits and all equations as optimized kernels.

IMPLEMENTATION ORDER:

PHASE 1: CORE (Week 1)
1. GGUF model loading (Q4_0, Q4_K, Q5_K, Q8_0, F16, F32)
2. Memory-mapped I/O (zero-copy model loading)
3. Tokenizer (BPE, SentencePiece)
4. Basic transformer forward pass
5. Greedy sampling

PHASE 2: QUANTIZATION (Week 1-2)
6. Q4_0 dequantization with AVX2 SIMD
7. Q4_K dequantization with AVX2 SIMD
8. Q5_K dequantization with AVX2 SIMD
9. Q8_0 dequantization with AVX2 SIMD
10. INT8 quantization kernels
11. FP8 quantization kernels
12. Binary/ternary quantization (experimental)
13. Mixed-precision quantization
14. Advanced number systems (Posit, RNS, LNS)

PHASE 3: ATTENTION (Week 2)
15. Multi-Head Attention (MHA)
16. Group Query Attention (GQA)
17. Multi-Query Attention (MQA)
18. Multi-Head Latent Attention (MLA — DeepSeek)
19. Flash Attention (CPU tiled)
20. Sliding Window Attention (Mistral)
21. Sparse Attention
22. Linear Attention
23. Ring Attention (distributed)
24. Star Attention
25. Paged Attention
26. All 43 attention variants from CLAUDE.md

PHASE 4: KV CACHE (Week 2)
27. Basic KV cache
28. Paged KV cache
29. Quantized KV cache (3-4 bit)
30. Sliding window KV cache
31. Cyclic/rolling buffer KV cache
32. Prefix KV caching
33. Session KV caching
34. Semantic KV caching
35. KV cache eviction policies (LRU, LFU, attention-based, hybrid)
36. KV cache compression (token pruning, head fusion, layer fusion)
37. SnapKV

PHASE 5: KERNELS (Week 2-3)
38. AVX2 GEMM (tiled, packed)
39. AVX-512 GEMM (if available)
40. ARM NEON GEMM
41. Sparse GEMM
42. Approximate GEMM (Winograd, Strassen)
43. Kernel fusion (MatMul+Norm+Activation)
44. Fused LayerNorm
45. Fused RMSNorm
46. Fused SiLU/SwiGLU
47. Fused GELU
48. Fused Softmax
49. Fused RoPE
50. Whole-layer fused kernels (attention+FFN)
51. Fused epilogues/prologues
52. Loop optimizations (all 23 techniques)

PHASE 6: INFERENCE (Week 3)
53. Prefill phase (chunked prefill)
54. Decode phase
55. Top-k sampling
56. Top-p (nucleus) sampling
57. Min-P sampling
58. Temperature scaling
59. Beam search
60. Continuous batching
61. Dynamic batching
62. In-flight batching
63. Priority batching

PHASE 7: SPECULATIVE DECODING (Week 3)
64. Basic speculative decoding
65. Self-speculative decoding
66. Tree speculative decoding
67. Eagle speculative decoding
68. Lookahead decoding
69. Medusa decoding
70. Prompt lookup decoding
71. Multi-token generation
72. All 16 speculative decoding variants

PHASE 8: ADVANCED INFERENCE (Week 3-4)
73. Early exit (confidence, patience, entropy)
74. Token merging (long context)
75. Token pruning
76. Dynamic layer pruning
77. Attention head pruning
78. FFN pruning
79. Adaptive inference (easy queries = less compute)

PHASE 9: REASONING OPTIMIZATION (Week 4)
80. CoT token reduction
81. CoT step skipping
82. CoT early stopping
83. Reasoning caching
84. Concise CoT
85. Hidden CoT (latent space)

PHASE 10: MoE & ARCHITECTURES (Week 4)
86. Mixture-of-Experts (MoE)
87. MoE routing optimization
88. Shared experts
89. State Space Models (Mamba)
90. RWKV support
91. Hybrid Transformer+SSM

PHASE 11: SERVING (Week 4)
92. OpenAI-compatible API (chat completions)
93. Server-Sent Events streaming
94. WebSocket streaming
95. Health endpoints
96. Prometheus metrics
97. Model loading/unloading
98. Multi-model serving

PHASE 12: GPU BACKENDS (Week 4+)
99. Metal backend (Apple Silicon)
100. Vulkan backend (cross-platform GPU)
101. WebGPU backend (browser + native)
102. ROCm/HIP backend (AMD GPU)
103. CUDA backend (optional, for compatibility)

PHASE 13: OPUSEDGE INTEGRATION (Week 4+)
104. All 10+4 primitives as Rust traits
105. All 18 equations as optimized kernels
106. Edge-aware computation
107. Adaptive precision selection
108. Hierarchical decomposition

PHASE 14: RAG & TOOLING (Week 5+)
109. RAG retriever
110. Reranker
111. RAG cache
112. Knowledge graph integration
113. Tool execution pipelining
114. Multi-tool parallel execution

PHASE 15: PEFT (Week 5+)
115. LoRA inference
116. Multi-LoRA inference
117. QLoRA
118. Prompt tuning
119. Prefix tuning

PHASE 16: DISTILLATION (Week 5+)
120. Knowledge distillation
121. Ensemble distillation
122. Dataset distillation

PHASE 17: PLATFORM (Week 5+)
123. On-device inference (mobile)
124. Edge device inference (IoT)
125. Hybrid cloud-on-device
126. WebAssembly support

PHASE 18: OPTIMIZATION (Continuous)
127. Benchmark everything
128. Profile with cargo flamegraph
129. Optimize hot paths
130. Reduce memory allocations
131. Improve cache locality
132. Tune for target hardware

PERFORMANCE TARGETS:

vs llama.cpp (CPU):
- Token generation: 2x FASTER
- Memory usage: 50% LESS
- Startup time: 3x FASTER
- Long context: 5x FASTER

vs vLLM (GPU):
- Throughput: 1.5x HIGHER
- Latency: 2x LOWER
- Memory: 30% LESS

vs CUDA (Hardware):
- Apple Silicon: FASTER than CUDA (Metal unified memory)
- AMD GPUs: COMPETITIVE (ROCm/Vulkan)
- Intel GPUs: WORKING (Vulkan)
- Browser: FIRST (WebGPU)
- Mobile: FIRST (Metal/Vulkan)

KEY RUST CRATES TO USE:
- rayon (parallel iterators)
- half (FP16/BF16)
- memmap2 (memory-mapped I/O)
- safetensors (model loading)
- bytemuck (zero-cost casting)
- axum (HTTP server)
- tokio (async runtime)
- serde (serialization)
- prometheus (metrics)
- tracing (logging)

REFERENCE IMPLEMENTATIONS TO BEAT:
- llama.cpp (C++) — Beat with better SIMD, kernel fusion, batching
- vLLM (Python) — Beat with pure Rust speed, lower overhead
- candle (Rust) — Beat with more optimizations, better kernels
- burn (Rust) — Beat with LLM-specific optimizations
- mistral.rs (Rust) — Beat with more model support
- gllm (Rust) — Beat with more quantization, better speed

IMPORTANT RULES:
1. Implement ALL 695+ optimizations from CLAUDE.md
2. Use std::arch::x86_64 for AVX intrinsics (not generic SIMD)
3. Profile before optimizing (cargo flamegraph)
4. Test with real GGUF models from HuggingFace
5. Memory-map everything (zero-copy I/O)
6. Cache everything (KV, prompt, model)
7. Parallelize with rayon (all CPU cores)
8. Avoid allocations in hot path (pre-allocate)
9. Measure everything (benchmark each optimization)
10. Pure Rust only (no C/C++ deps except optional GPU)

START NOW. Read CLAUDE.md. Begin with Phase 1. Build the fastest inference engine in the world.

Inshallah.
```

---

## HOW TO USE THIS PROMPT

1. **Copy the prompt above** (everything between the ``` markers)
2. **Paste into Claude Code** on your Ryzen PC
3. **Claude Code will read CLAUDE.md** and start building
4. **Monitor progress** and provide feedback
5. **Iterate** — ask Claude Code to optimize specific areas

## EXPECTED TIMELINE

- **Week 1**: Core + Quantization (Phases 1-2)
- **Week 2**: Attention + KV Cache + Kernels (Phases 3-5)
- **Week 3**: Inference + Speculative Decoding (Phases 6-7)
- **Week 4**: Advanced + MoE + Serving (Phases 8-11)
- **Week 5+**: GPU Backends + OpusEdge + RAG (Phases 12-17)
- **Continuous**: Optimization + Benchmarking (Phase 18)

## EXPECTED RESULTS

After full implementation:
- **Fastest CPU inference** — 2x faster than llama.cpp
- **Fastest GPU inference** — 1.5x faster than vLLM
- **Most hardware support** — CPU, GPU (5 backends), NPU, mobile, browser
- **Most optimizations** — 695+ techniques implemented
- **Research-backed** — OpusEdge paper integration
- **Paradigm shift** — "You don't need NVIDIA to run AI fast"

---

## MOTIVATION

```
InferniX: The Fastest AI Inference Engine in the World

Built with pure Rust.
Optimized for EVERY hardware.
Powered by 695+ optimization techniques.
Backed by OpusEdge research paper.
Changing how AI runs — forever.

Inshallah.

