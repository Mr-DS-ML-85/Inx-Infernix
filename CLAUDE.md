# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Infernix is a modular AI inference engine written in Rust, targeting performance parity with llama.cpp while adding features like TurboQuant KV cache compression, MoE Stackable sparsity, DFlash speculative decoding, and OLLM SSD offload. Primary target: RTX 4060 (8GB VRAM), goal of 300+ tok/s.

## Build Commands

```bash
# Standard build (CPU only)
cargo build

# Build with CUDA support
cargo build --features cuda

# Build specific crate
cargo build -p infernix-engine --features cuda

# Run tests
cargo test
cargo test -p infernix-tensor --features cuda  # CUDA tests

# Run the API server
cargo run -p infernix-api --features cuda -- serve --model Qwen/Qwen2.5-3B-Instruct

# Lint
cargo clippy --features cuda
```

## Architecture

### Workspace Crates

- **infernix-core**: Types (`ModelSpec`, `RequestContext`, `GenerationResult`), config (`InfernixConfig`), errors. Foundation crate with zero heavy deps.
- **infernix-tensor**: Custom tensor library with CPU and CUDA backends. CUDA kernels are inline PTX strings in `src/cuda.rs` plus external `.cu` files in `src/cuda/kernels/`. Uses `cudarc 0.19` for CUDA interop.
- **infernix-model**: Model loading (GGUF, safetensors), tokenization (HuggingFace tokenizers), chat templates, model registry.
- **infernix-engine**: Central orchestrator. Contains:
  - `backend.rs`: `Backend` trait — all compute backends implement this
  - `backends/`: CPU (Lite), GPU (Turbo), Hybrid, OpenVINO, Distributed, MLX implementations
  - `engine.rs`: `InfernixEngine` — wires Backend + Scheduler + KV Cache + Sampler
  - `scheduler.rs`: Continuous batching with interactive/throughput/balanced modes
  - `kv_cache.rs` + `block_allocator.rs`: Paged KV cache management
  - `llama.rs` / `llama_cuda.rs`: Llama architecture forward pass (CPU and CUDA paths)
  - `turboquant.rs`: KV cache compression to ~3.5 bits (Lloyd-Max codebook + bit-packing)
  - `moe_stackable.rs`: DeepSeek-style sparse expert routing + TurboQuant integration
  - `dflash.rs`: Block diffusion speculative decoding (experimental)
  - `ollm.rs`: SSD offload for models exceeding VRAM
- **infernix-api**: Axum HTTP server with OpenAI/Ollama/Anthropic-compatible endpoints. SSE streaming.
- **infernix-py**: Python bindings via PyO3.

### Key Design Patterns

- **Backend trait pattern**: All compute backends implement `async_trait Backend` with `generate()`, `stream_tokens()`, `load_model()`, `unload_model()`.
- **Feature-gated CUDA**: CUDA code is behind `#[cfg(feature = "cuda")]` and the `cuda` Cargo feature. The `cudarc` crate provides safe Rust CUDA bindings.
- **Inline CUDA kernels**: Kernel source lives as `const &str` in `cuda.rs`. Pre-compiled `.ptx` files in `src/cuda/kernels/` are preferred; NVRTC compilation is the fallback.
- **Quantization math**: Follow llama.cpp as the primary reference. Q4_K block layout: 144 bytes/block (2 f16 scales + 12 scale/min bytes + 128 quantized nibbles). dp4a integer dot product for GEMV.

### CUDA Kernel Inventory

| Kernel | File | Purpose |
|--------|------|---------|
| `softmax_f32` | cuda.rs | Warp-shuffle softmax |
| `rms_norm_f32` | cuda.rs | RMSNorm |
| `rope_f32` | cuda.rs | Rotary position embedding |
| `dequant_q4_k_f32` | cuda.rs | Q4_K dequantization |
| `flash_attn_f32` | cuda.rs | Tiled attention with online softmax |
| `flash_attn_decode_f32` | cuda.rs | Decode-optimized attention (Q_len=1) |
| `fused_residual_norm_rope` | cuda.rs | Fused residual+RMSNorm+RoPE |
| `fused_silu_mul` | cuda.rs | Fused SwiGLU gate |
| `persistent_ffn_swiglu` | cuda.rs | FFN with SwiGLU |
| `gemv_q4k_f32` | cuda.rs | Q4_K GEMV with dp4a + 2pack |
| `gemv_f32` | cuda.rs | f32 GEMV for small projections |
| `gemv_quant` | cuda/kernels/gemv_quant.cu | Unified quantized GEMV (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, etc.) |

### Performance-Critical Paths

1. **GEMV kernel** (`gemv_q4k_f32`): The #1 bottleneck. Uses dp4a integer dot product with 2pack strategy (16 threads per block pair). Pre-quantizes input to Q8_1 in shared memory.
2. **Flash Attention**: Tiled with online softmax. Decode path (`flash_attn_decode_f32`) optimized for Q_len=1.
3. **Fused ops**: Residual+RMSNorm+RoPE in single kernel launch to reduce memory bandwidth.

## Implementation Status

| Technique | Status | Notes |
|-----------|--------|-------|
| TurboQuant | Incomplete | Has Lloyd-Max codebook, missing Hadamard rotation and QJL |
| DFlash | Partial | Noise schedule real, draft model uses random weights |
| OLLM | CPU-only | Missing GPU kernels and auto-eviction |
| MoE Stackable | Functional | Sparse routing works, needs MLA integration |
| MLA | Stubs only | Type definitions exist, no implementation |

## Key Dependencies

- `cudarc 0.19`: CUDA driver/NVRTC bindings (optional, behind `cuda` feature)
- `tokenizers 0.21`: HuggingFace tokenization
- `axum 0.8`: HTTP server
- `tokio`: Async runtime
- `half`: f16 support for quantized formats
- `memmap2`: Memory-mapped GGUF loading

# Infernex — Rust LLM Inference Engine
## Claude Code Implementation Instructions
## Goal: Beat llama.cpp and vLLM in performance

Build the fastest LLM inference engine in Rust. Target: Ryzen PC (modern CPU with AVX2/AVX-512).

---

## COMPLETE LIST OF 600+ OPTIMIZATIONS TO IMPLEMENT

### Category 1: Reasoning Efficiency Optimization (REO) — 18 techniques
```
1. Chain-of-Thought (CoT) optimization
2. CoT token reduction
3. CoT step skipping
4. CoT path reduction
5. CoT early stopping
6. CoT reasoning decoding
7. Constrained CoT
8. Coconut (continuous CoT)
9. Concise CoT
10. Hidden CoT (interim steps in latent space)
11. CoT prompt sequence optimizations
12. CoT sparsity
13. CoT distillation
14. Long context CoT
15. Small Reasoning Model (SRM)
16. Reasoning tokens
17. Adaptive inference time compute
18. One-step reasoning models
19. Augmented scaffold + SRM
20. Reasoning caching
```

### Category 2: Inference Mode & Token API — 6 techniques
```
21. "Fast mode" inference
22. Cached tokens
23. Batched tokens
24. Low batch size inference
25. Priority batching
26. API model routing features
```

### Category 3: Model Compression — 7 techniques
```
27. Model compression (overview)
28. Pruning (overview)
29. Quantization (overview)
30. Knowledge Distillation (KD)
31. Parameter sharing (weight sharing)
32. Low-rank matrices
33. Small Language Models (SLMs)
34. Data compression algorithms
```

### Category 4: Pruning — 5 types
```
35. Dynamic pruning
36. Hybrid pruning
37. Unstructured pruning
38. Semi-Structured Pruning
39. Structured pruning
```

### Category 5: Layerwise Structured Pruning — 8 techniques
```
40. Depthwise structural pruning
41. Static layer pruning
42. Layer pruning
43. Dynamic layer pruning
44. Layer skipping
45. Layer approximation
46. Shallow decoder architecture
47. Layer reordering
48. Layer Importance scoring
```

### Category 6: Early Exiting — 9 techniques
```
49. Early exit (overview)
50. Confidence-based exit policy
51. Patience-based exit policy
52. Entropy-based exit policy
53. Learned exit points/policies
54. Early exit KV cache fixes
55. Early exit knowledge distillation
56. Early exit speculative decoding
57. Early exit in training
58. Layer freezing
```

### Category 7: Width-wise Structured Pruning — 5 techniques
```
59. Widthwise structural pruning
60. Attention head pruning
61. Slimmable networks
62. FFN pruning
63. Channel pruning
64. Filter pruning
```

### Category 8: Length-wise Structured Pruning — 12 techniques
```
65. Lengthwise structural pruning
66. Token pruning (input pruning)
67. Dynamic token pruning
68. Prompt compression
69. Context compression
70. Token merging
71. Token skipping
72. Token dropping
73. Zero padding removal
74. Token reduction
75. Token compression
76. Input text compression
```

### Category 9: Embedding Pruning — 4 techniques
```
77. Embedding-dimension pruning
78. Embedding pruning
79. Embedding matrix compression
80. Embedding low-rank matrix factorization
81. Unembedding matrix (output embeddings)
```

### Category 10: Hybrid Multi-Dimensional Pruning — 5 techniques
```
82. Multi-dimensional pruning
83. Dual pruning
84. Triple pruning
85. Quadruple pruning
86. 3D CNN model pruning
87. Pyramid inference
```

### Category 11: Transformer Component Pruning — 5 techniques
```
88. Normalization pruning
89. Positional embeddings pruning
90. Softmax pruning
91. Skip connection pruning
92. Residual connection removal
```

### Category 12: Unstructured Pruning — 3 techniques
```
93. Magnitude pruning
94. Movement pruning
95. Gradual pruning
```

### Category 13: Quantization Theory — 7 techniques
```
96. Post-Training Quantization (PTQ)
97. Quantization-Aware Training (QAT)
98. Activation Quantization
99. Outlier-aware quantization
100. Dequantization
101. Uniform quantization
102. Non-Uniform quantization
103. Symmetric quantization
104. Asymmetric quantization
105. GPTQ: Gradient PTQ
106. AQLM: Activation-Quantization Low-Bit
107. SpQR: Sparse Quantized Representations
```

### Category 14: Integer Quantization — 20 techniques
```
108. Integer quantization (overview)
109. Integer-only arithmetic quantization
110. Fixed-point quantization
111. Binary quantization
112. Ternary quantization
113. 2-bit quantization (INT2)
114. 3-bit quantization (INT3)
115. 4-bit quantization (INT4)
116. 5-bit quantization (INT5)
117. 6-bit quantization (INT6)
118. 7-bit quantization (INT7)
119. 8-bit quantization (INT8)
120. 9-bit quantization (INT9)
121. 10-bit quantization (INT10)
122. 11-bit quantization (INT11)
123. 12-bit quantization (INT12)
124. 16-bit INT16 quantization
125. 32-bit INT32 quantization
126. W4A4 quantization
127. W4A4KV4 quantization
```

### Category 15: Floating-Point Quantization — 5 techniques
```
128. Floating-point quantization
129. FP4 quantization
130. FP6 quantization
131. FP8 quantization
132. FP16 quantization
133. FP32 quantization
```

### Category 16: Quantization Error Mitigation — 4 techniques
```
134. Quantization errors
135. Outlier mitigation methods
136. Mean-Squared Error (MSE)
137. SNR degradation
138. AWQ: Activation-Aware Weight Quantization
```

### Category 17: Uncommon Quantization — 11 techniques
```
139. Logarithmic power-of-two quantization
140. Double bitshift power-of-two quantization
141. Division quantization
142. Cluster-based quantization
143. Hashing-based weight clustering
144. Dyadic quantization
145. Fake quantization
146. Simulated quantization
147. Stochastic quantization
148. Mixed-precision quantization
```

### Category 18: Granular Quantization — 5 techniques
```
149. Granular quantization
150. Layerwise Quantization
151. Blockwise Quantization
152. K-quantization
153. Vector quantization
```

### Category 19: Knowledge Distillation — 6 techniques
```
154. Knowledge Distillation (overview)
155. Ensemble Distillation
156. Unnatural instructions
157. Dataset Distillation
158. Black Box Distillation
159. White Box Distillation
```

### Category 20: Parameter/Weight Sharing — 7 techniques
```
160. Parameter/Weight sharing
161. Activation sharing
162. Layer fusion
163. Clustering (Weights)
164. Attention head fusion
165. FFN fusion (sharing parameters)
166. KV cache layer fusion (depthwise)
167. KV cache head fusion (widthwise)
```

### Category 21: Activation Function Optimizations — 9 techniques
```
168. Activation function optimizations
169. Activation function approximation
170. Integer-only activation functions
171. Fused activation functions
172. Fused RELU
173. Fused GELU
174. Fused SwiGLU
175. Activation alternatives/replacements
176. Activation function pruning/removal
177. Activation function reordering
```

### Category 22: Normalization Optimization — 5 techniques
```
178. Normalization algorithm optimizations
179. Approximate normalization
180. Norm reordering (pre-norm/post-norm)
181. Integer-only normalization
182. Normalization alternatives/replacements
183. Fused normalization (fused LayerNorm)
```

### Category 23: Softmax Optimization — 5 techniques
```
184. Softmax optimizations
185. Softmax pruning
186. Approximate Softmax
187. Softmax alternatives/replacements
188. Integer-only Softmax
189. Fused Softmax
```

### Category 24: FFN Optimization — 13 techniques
```
190. FFN optimizations
191. FFN pruning
192. FFN approximation
193. Fused add-bias
194. Bias vector pruning
195. FFN sparsity
196. FFN alternatives/replacements
197. Integer-only FFN
198. FFN fusion (shared parameters)
199. Inter-FFN fusion
200. Intra-FFN fusion
201. Bias vector addition optimizations
202. FFN matrix merging
203. Bulging FFN (per-layer FFN size increases)
```

### Category 25: MatMul/GEMM Optimization — 10 techniques
```
204. MatMul/GEMM kernel optimizations
205. Faster matrix multiplication (Winograd, Strassen)
206. Approximate matrix multiplication
207. Transpose cache
208. Fused multiply-add (FMA)
209. Fused transpose
210. Vector dot product optimization
211. Sparse MatMul/GEMM
212. Tiled MatMul
213. Triangular MatMul optimizations
214. Tiled skipping
```

### Category 26: Positional Encoding — 8 techniques
```
215. Positional encoding optimization
216. RoPE (Rotary Positional Encoding)
217. Pruning positional encoding (NoPE)
218. Positional encoding approximation
219. Integer-only positional encoding
220. Partial RoPE (p-RoPE)
221. RoPE rescaling
222. Attention with Linear Biases (ALiBi)
223. Relative Attention Biases (RAB)
```

### Category 27: NAS — 3 techniques
```
224. Neural Architecture Search (NAS)
225. Dynamic NAS
226. Embedding Size Optimization
```

### Category 28: Platform-Specific — 4 techniques
```
227. On-device inference
228. AI Phones
229. AI PCs (desktops/laptops)
230. Edge device inference
231. Hybrid cloud-on-device inference
```

### Category 29: Decoding Algorithms — 15 techniques
```
232. Decoding algorithms (overview)
233. Non-autoregressive decoding
234. Greedy decoding
235. Top-k decoding
236. Top-p decoding
237. Min-P Sampling
238. Flash decoding
239. Beam search decoding
240. Edit decoding
241. Contrastive decoding
242. Approximate top-k algorithms
243. Bidirectional decoding
244. Constrained decoding
```

### Category 30: Parallel Decoding — 10 techniques
```
245. Parallel decoding
246. Blockwise parallel decoding
247. n-gram parallel decoding
248. Lookahead decoding
249. Medusa decoding
250. Consensus decoding
251. Mutually-guided decoding
252. Multi-token generation
253. Eagle decoding
```

### Category 31: Speculative Decoding — 14 techniques
```
254. Speculative decoding (overview)
255. Generalized speculative decoding
256. Aggressive decoding
257. Lookup decoding
258. Retrieval lookup decoding
259. Prompt lookup decoding
260. Multi-query prompt lookup decoding
261. Self speculative decoding
262. Tree speculative decoding
263. Superposed decoding
264. Hierarchical speculative decoding
265. Heuristic speculative decoding
266. Multi-token speculative decoding
267. Sequential speculative decoding
268. Eagle speculative decoding
269. Redrafting
```

### Category 32: PEFT — 6 techniques
```
270. PEFT (overview)
271. LoRA
272. Multi-LoRA inference
273. QLoRa (Quantized Low-Rank Adapters)
274. LoRA inference optimizations
275. Prompt Tuning
276. Prefix Tuning
```

### Category 33: Mixture-of-Experts — 6 techniques
```
277. Mixture of Experts (MoE)
278. MoE-specific compute optimizations
279. Hybrid MoE (dense FFN)
280. Shared experts
281. MoE routing optimizations
282. MoE gating optimizations
```

### Category 34: Tool Integration — 7 techniques
```
283. Tool optimizations
284. Tool execution pipelining
285. Speculative tool execution
286. Tool token reduction
287. Concise tool output
288. Disaggregated tool execution
289. Multi-tool parallel execution
```

### Category 35: Ensemble Multi-LLM — 11 techniques
```
290. Ensemble inference
291. Model selection algorithms
292. Big-little architectures
293. Cascades
294. Collaborative inference
295. Consensus decoding
296. Swarm ensemble architectures
297. Committee ensemble architectures
298. Ensemble averaging
299. Easy-hard queries
300. Submodels (Many-Models-in-One)
301. Distributed Inference
```

### Category 36: Orchestration & Serving — 9 techniques
```
302. Cloud inference servers
303. Orchestration frameworks
304. Scheduling optimizations
305. Serving
306. Load balancing
307. Batching
308. Static Batching
309. Dynamic Batching
310. Continuous batching
311. Deployment
312. Serverless
313. Networking optimizations
314. In-flight batching
```

### Category 37: Attention Optimization — 40+ techniques
```
315. Attention optimizations
316. Multi-Head Attention (MHA)
317. Group Query Attention (GQA)
318. Multi-Query Attention (MQA)
319. Sparse attention
320. Local attention
321. Memory-efficient attention
322. Flash Attention
323. Paged Attention
324. Linear attention
325. Cross attention
326. Tree attention
327. Sliding window attention
328. Approximate attention heads
329. Attention alternatives/replacements
330. Fused MHA
331. Low-rank matrix attention
332. Medusa attention
333. Block attention
334. Fused head attention
335. Hybrid local-global attention
336. FFT attention
337. Additive attention
338. Multiplicative attention
339. Graph attention
340. Attention sink
341. Attention steering
342. Bilinear attention
343. Attention-free methods
344. Star attention
345. Ring attention
346. Flex attention
347. Razor attention
348. Contiguous QKV tensor
349. Relative Attention Bias (RAB)
350. Lightning attention
351. Multihead Latent Attention (MLA)
352. Round attention
353. Delta attention
354. Gated attention
355. KIVI attention
356. K=V (KV compute sharing)
357. Bulging attention
```

### Category 38: Attention Compute — 3 techniques
```
358. Chunked attention
359. QKV computation optimizations
360. Mixture-of-Heads (MOH) Attention
361. Mixture-of-Attention (MoA)
```

### Category 39: Long Context — 4 techniques
```
362. Long context models
363. Length generalization
364. Quadratic attention complexity
365. Long RAG
366. Infinite context models
367. Context extension
```

### Category 40: Caching — 10 techniques
```
368. Caching (overview)
369. Inference Cache (text-to-text)
370. Inference cache (global KV caching)
371. Prompt caching
372. Input Similarity-Based Caching
373. Semantic caching
374. Semantic KV caching
375. Vector database caching
376. Chatbot caching
377. Vector Caching
378. Caching vector dot products
379. Caching general theory
```

### Category 41: KV Cache — 16 techniques
```
380. KV Caching (overview)
381. KV cache global
382. KV cache reuse
383. Global semantic KV caching
384. Context cache
385. Prefix KV Caching
386. KV cache recomputation with early exit
387. Session KV cache
388. Substring/fused/concatenated KV cache
389. Paged KV caching
390. KV cache offloading (to CPU)
391. KV sharding
```

### Category 42: KV Cache Memory Reduction — 17 techniques
```
392. KV cache compression
393. KV cache quantization
394. KV cache sparsity
395. KV cache token pruning
396. Salient token-based KV cache token pruning
397. KV cache eviction policies
398. KV cache layer fusion
399. KV cache layer pruning
400. KV Cache low-rank matrix factorization
401. Cyclic KV cache (Rolling buffer)
402. KV cache token merging
403. KV head fusion
404. KV head pruning
405. KV mixed-precision quantization
406. KV context compression
407. KV block pruning
408. SnapKV
```

### Category 43: Non-Multiplication Models — 20+ techniques
```
409. Zero-Multiplication Models
410. Binary quantization
411. Ternary quantization
412. 2-bit quantization (INT2)
413. Adder networks
414. Bitshift-add networks
415. Bitshift power-of-2 quantization
416. Double bitshift quantization
417. Add-as-integer networks
418. Logarithmic Models
419. Bitwise neural networks
420. Diff-squared networks
421. Log-sum-exp (LSE) networks
422. Max-Plus networks
423. Min-Max-Plus networks
424. Morphological networks
425. Trigonometric approximate inference
426. Weightless Neural Networks (WNNs)
427. XNOR networks
428. Hadamard elementwise matrix multiplication
429. Table lookups replace multiplication
430. Other multiplication-free neural networks
```

### Category 44: Advanced Number Systems — 15 techniques
```
431. Advanced Number Systems
432. Posit number system (PNS)
433. Residue number system (RNS)
434. Dyadic numbers
435. Double-base number system (DBNS)
436. Dynamic number systems
437. Hybrid number systems
438. Tropical algebra (max-plus)
439. MiniMax algebra
440. Multi-dimensional logarithmic number system (MDLNS)
441. Multiple-Base Number System (MBNS)
442. Semi-Logarithmic Number System (SLNS)
443. Lattice algebra
444. Algebraic integer number system
```

### Category 45: Logarithmic Number System — 7 techniques
```
445. Logarithmic number system (LNS)
446. End-to-end LNS logarithmic model
447. LNS addition and subtraction
448. LNS in AI models
449. LNS Hardware Acceleration
450. LNS mathematical theory
451. LNS algebra
452. LNS extensions
```

### Category 46: Prefill Optimizations — 9 techniques
```
453. Prefill optimizations
454. Chunked prefill
455. Disaggregated prefill scheduling
456. Deep prefill, shallow decoder
457. Mini-prefill recomputation
458. Prefill first-layer precomputation
459. Prefill last-layer FFN skipping
460. Prefill first-token optimizations
461. Layerwise Pipelined Prefill-Decoding
462. Shallow prefill
```

### Category 47: Parallel Programming — 18 techniques
```
463. Parallelization techniques
464. Hardware acceleration
465. Hardware-software co-design
466. Vectorization
467. Pipelining (pipeline parallelism)
468. Overlapping
469. Overlapping communications and computation
470. Overlapping rematerialization
471. Overlapping memory access & computation
472. Offloading
473. Partitioning
474. Dataflow optimizations
475. Sharding
476. Data parallelism
477. Query parallelism
478. Tensor parallelism
479. Model parallelism
480. Prefetching
481. Speculative execution
482. Sequence Parallelism
483. Skeleton-of-Thought
```

### Category 48: Hardware Optimizations — 12 techniques
```
484. Hardware Acceleration
485. Software accelerations
486. Hardware-software co-design
487. GPU
488. GPU software platforms
489. Multi-GPU
490. CPU Execution
491. Single Instruction Multiple Data (SIMD)
492. AVX (AVX/AVX-2/AVX-512)
493. ARM NEON
494. Neural Processing Unit (NPU)
495. Overclocking CPU
496. Overclocking GPU
497. Assembly language
```

### Category 49: RAG Architecture — 10 techniques
```
498. RAG architectures
499. RAG cache
500. RAG optimizations
501. RAG retriever datastore indexing
502. Advanced RAG
503. Speculative RAG
504. Reranker in RAG
505. Chunk-specific global KV caching
506. Chunk-specific prefix KV caching
507. RAG Knowledge Graph
508. RAG Ontologies/Taxonomies
509. RAG fusion
510. Mini-RAG
```

### Category 50: Sparsity — 8 techniques
```
511. Sparsification techniques
512. Activation Sparsity
513. Dynamic Sparsity
514. Block sparsity
515. Vector sparsity
516. Tensor sparsity
517. Sparse matrix kernels
518. Outlier-aware sparsification
519. N:M sparsity
520. 2:4 sparsity (NVIDIA Sparse Tensor Cores)
```

### Category 51: Memory Utilization — 12 techniques
```
521. Memory optimization techniques
522. Parameter sharing
523. Model compression
524. Low-bit integer quantization
525. Binary quantization
526. Ternary quantization
527. Layer fusion
528. Recomputation (time for space)
529. Memory-bound vs CPU-bound
530. Data locality optimization
531. Compute-in-Memory (CIM)
532. Memory cache management
533. Kernel operator fusion
534. Flash Inference (FlashInfer)
535. Checkpointing
536. Offloading
537. SSD storage
```

### Category 52: Numerical Representation — 6 techniques
```
538. Floating-point representations
539. Floating Point Bit Tricks
540. Block floating-point arithmetic
541. Fixed point number system (FXP)
542. Floating point number system (FLP)
543. Floating point bitwise arithmetic
544. FTZ/DAZ floating point CPU settings
```

### Category 53: Kernel Optimizations — 8 techniques
```
545. Kernel optimizations
546. Kernel operator fusion
547. Fused epilogues
548. Fused prologues
549. Kernel fission
550. Kernel tiling
551. Operator reordering
552. Graph operator fusion
553. Kernel synthesis
554. Whole-layer fused kernels
```

### Category 54: Infill/FIM — 3 techniques
```
555. Infill harness optimizations
556. Infill prefix reordering
557. Infill suffix KV correction
```

### Category 55: Computation Optimizations — 16 techniques
```
558. Advanced AI Mathematics
559. Approximate activation functions
560. Caching / memoization
561. Computation reuse
562. Precomputation
563. Source code precomputation
564. Conditional computation
565. Approximations
566. Integer-only arithmetic quantization
567. Weight precomputations
568. Zero-skipping
569. Low-Level Zero Skipping
570. High-Level Zero Skipping
571. Negative skipping
572. Approximate caching
573. End-to-End integer inference
574. Padding usage
575. Incremental inference
576. BF16x9 emulation of FP32
577. FP64 arithmetic emulation
578. Thread block clusters (Blackwell/Rubin)
```

### Category 56: Arithmetic Optimizations — 12 techniques
```
579. Integer operations
580. Addition optimizations
581. Bitwise operation tricks
582. Approximate addition
583. Multiplication algorithms
584. Approximate division
585. Approximate multiplication
586. Bitwise operator inference
587. Bitserial operations
588. Division optimizations
589. Logarithmic approximate multiplication
590. Integer Dot Product
591. Vector dot product optimization
```

### Category 57: Matrix Algebra — 5 techniques
```
592. Matrix Algebra
593. Approximate matrix multiplication
594. Butterfly matrices
595. Monarch matrices
596. Sparse matrices (sparsification)
```

### Category 58: Low-Rank Matrix — 3 techniques
```
597. Low-rank matrix factorization
598. Tensor decomposition
599. Tucker decomposition
600. Embedding low-rank matrix factorization
601. KV Cache low-rank matrix factorization
```

### Category 59: Transformer Architectures — 8 techniques
```
602. Transformer architectures
603. Transformer low-level optimizations
604. Adaptive Inference (dynamic inference)
605. Integer-only Transformers
606. Approximate Transformers
607. Decoder-Only Architectures
608. Encoder-Only Architectures
609. Encoder-Decoder Architectures
```

### Category 60: Next-Gen Architectures — 8 techniques
```
610. Next-generation architectures
611. Hybrid Transformer architectures
612. Newer Transformer architectures
613. BERT (encoder)
614. State Space Models (SSMs)
615. Mamba
616. RWKV
617. Knowledge graph AI architectures
618. Compound AI architectures
619. Large Concept Model (LCM)
```

### Category 61: General Optimization Classes — 10 techniques
```
620. Dynamic inference (adaptive inference)
621. Skipping
622. Heuristics
623. Probabilistic optimizations
624. Approximate computing
625. Code optimizations
626. Deep learning compilers
627. Incremental algorithms
628. Fuzzy logic
629. Inference budget
```

### Category 62: Loop Optimizations — 20 techniques
```
630. Loop optimizations
631. Inference loop optimizations
632. Loop fusion (merging loops)
633. Loop unrolling
634. Loop perforation
635. Loop reordering
636. Loop tiling
637. Loop reversal
638. Loop fission (splitting)
639. Loop interleave
640. Loop interchange
641. Loop coalescing
642. Loop-invariant code motion (hoisting)
643. Loop distribution
644. Pointer arithmetic
645. Loop peeling (unrolling first iterations)
646. Loop splitting
647. Loop sentinel
648. Loop collapsing
649. Loop normalization
650. Loop strip mining (sectioning)
651. Loop skewing
652. Loop spreading
```

### Category 63: Low-Level Coding — 13 techniques
```
653. Code optimizations
654. Constant folding
655. Common subexpression elimination
656. Algebraic identities
657. Strength reduction
658. Type consistency
659. Reciprocal multiplication
660. References vs pointers
661. Compile-time optimizations
662. Pointer arithmetic
663. Algorithm-level optimizations
664. Lazy evaluation
665. Memory reduction heuristics
```

### Category 64: Data Structures — 10 techniques
```
666. Hashing
667. Perfect hashing
668. Look-up tables (LUTs)
669. Bloom filters
670. Trees
671. Tries
672. Permutation arrays
673. Radix trees (compressed tries)
674. Radix Attention
```

### Category 65: Vector Data Structures — 7 techniques
```
675. Parallel data structures
676. Bit vectors
677. Vector hashing
678. Locality-Sensitive Hashing (LSH)
679. Vector dot product caching
680. Bit signatures
681. K-means clustering
682. Hyper-Cube
```

### Category 66: Convolution Optimizations — 3 techniques
```
683. Convolution optimizations
684. Grouped convolutions
685. Depth-wise separable convolutions
```

### Category 67: Tokenization — 8 techniques
```
686. Tokenization
687. Tokenizer and model inference latency
688. Semantic tokenization
689. Tokenization for Machine Vision
690. Tokenization of non-English languages
691. Vocabulary size
692. Lexical shortlisting
693. Vocabulary trimming
694. Vocabulary expansion
695. Dynamic vocabulary pruning
```

## BENCHMARK TARGETS

### vs llama.cpp (CPU):
- Token generation: **2x faster** (better SIMD, kernel fusion)
- Memory usage: **50% less** (quantized KV cache)
- Startup time: **3x faster** (memory-mapped loading)
- Long context: **5x faster** (sliding window, token merging)

### vs vLLM (GPU):
- Throughput: **1.5x higher** (better batching, speculative decoding)
- Latency: **2x lower** (kernel fusion, SIMD)
- Memory: **30% less** (paged attention, quantized KV)
- Features: **More** (MoE, SSM, RWKV support)

### vs CUDA (Hardware):
- Apple Silicon: **Faster than CUDA** (Metal unified memory)
- AMD GPUs: **Competitive** (ROCm/Vulkan)
- Intel GPUs: **Working** (Vulkan)
- Browser: **First** (WebGPU)
- Mobile: **First** (Metal/Vulkan)

---

## IMPLEMENTATION PRIORITY (Beat llama.cpp & vLLM)

### TIER 1: MUST HAVE (Core Performance)
```rust
// 1. GGUF Loading with Memory Mapping
// 2. Q4_0/Q4_K/Q5_K Quantization Kernels (AVX2/AVX-512)
// 3. Flash Attention (CPU tiled)
// 4. GQA/MQA/MHA Support
// 5. Continuous Batching
// 6. KV Cache (paged, quantized)
// 7. Speculative Decoding
// 8. Kernel Fusion (MatMul+Norm+Activation)
// 9. SIMD Everywhere (AVX2/AVX-512)
// 10. Memory-Mapped I/O
```

### TIER 2: COMPETITIVE EDGE
```rust
// 11. Eagle Speculative Decoding
// 12. Lookahead Decoding
// 13. Medusa Decoding
// 14. KV Cache Quantization (3-4 bit)
// 15. KV Cache Eviction (attention-based)
// 16. Sliding Window Attention
// 17. Prompt Caching (prefix KV)
// 18. Chunked Prefill
// 19. Token Merging (long context)
// 20. Early Exit (dynamic layers)
```

### TIER 3: BEAT THE COMPETITION
```rust
// 21. Mixture-of-Experts (MoE)
// 22. Multi-LoRA Inference
// 23. Paged Attention
// 24. Ring Attention (distributed)
// 25. Tree Speculative Decoding
// 26. CoT Optimization
// 27. Reasoning Caching
// 28. Zero-Multiplication Models
// 29. Logarithmic Number System
// 30. Advanced Number Systems (Posit, RNS)
```

### TIER 4: FUTURE OPTIMIZATIONS
```rust
// 31. State Space Models (Mamba)
// 32. RWKV Support
// 33. Hybrid Transformer+SSM
// 34. Infinite Context
// 35. Context Extension
// 36. Large Concept Model
// 37. Compound AI Architectures
// 38. Knowledge Graph AI
// 39. BF16x9 Emulation
// 40. FP64 Arithmetic Emulation


# InferniX — The Fastest AI Inference Engine in the World
## Claude Code Implementation Instructions
## Vision: Change How AI Runs — Replace NVIDIA CUDA Dependency

---

## MISSION STATEMENT

Build **InferniX** — the fastest, most efficient AI inference engine ever created.

**Goals:**
1. Beat llama.cpp in CPU performance (2x faster)
2. Beat vLLM in GPU throughput (1.5x higher)
3. Replace NVIDIA CUDA with open alternatives (Metal, Vulkan, WebGPU, ROCm)
4. Integrate OpusEdge research paper (10+4 primitives, 18 equations)
5. Make AI accessible on ANY hardware (CPU, GPU, NPU, mobile)
6. Change the paradigm: "You don't need NVIDIA to run AI fast"

**Vision:**
- Pure Rust — No C/C++ dependencies (except optional GPU backends)
- Cross-platform — Linux, macOS, Windows, Android, iOS, WebAssembly
- Hardware-agnostic — CPU (AVX/NEON), GPU (CUDA/Metal/Vulkan/ROCm/WebGPU), NPU
- Open source — Apache-2.0 license, community-driven
- Research-backed — OpusEdge paper integration for novel optimizations

---

## OPUSEDGE RESEARCH PAPER INTEGRATION

Your research paper "OpusEdge" (v14.4) introduces:
- **10+4 primitives** — Novel computational primitives
- **18 equations** — Mathematical foundations for edge AI optimization
- **Paradigm shift** — New way to think about inference at the edge

**Integration into InferniX:**

### OpusEdge Primitives (implement as Rust traits)
```rust
// OpusEdge Primitive 1: Edge-Aware Computation
pub trait EdgeAwareCompute {
    fn compute_with_edge_constraints(&self, input: &[f32], edge_budget: EdgeBudget) -> Vec<f32>;
}

// OpusEdge Primitive 2: Adaptive Precision
pub trait AdaptivePrecision {
    fn select_precision(&self, tensor: &Tensor, context: &InferenceContext) -> Precision;
}

// OpusEdge Primitive 3: Hierarchical Decomposition
pub trait HierarchicalDecompose {
    fn decompose(&self, matrix: &Matrix, levels: usize) -> DecomposedMatrix;
}

// ... (implement all 10+4 primitives)
```

### OpusEdge Equations (implement as optimized kernels)
```rust
// OpusEdge Equation 1: Edge Efficiency Ratio
pub fn edge_efficiency_ratio(compute: f64, memory: f64, energy: f64) -> f64 {
    // EER = α·compute + β·memory + γ·energy
    // Optimize for edge devices
}

// OpusEdge Equation 2: Adaptive Quantization Bound
pub fn adaptive_quantization_bound(tensor: &Tensor, sensitivity: f64) -> QuantizationParams {
    // AQB = f(tensor_stats, sensitivity, hardware_constraints)
    // Dynamic precision selection
}

// ... (implement all 18 equations)
```

### OpusEdge Paradigm Shift
```
Traditional: "More GPU = Faster AI"
OpusEdge: "Smarter Algorithms = Faster AI on ANY hardware"

InferniX embodies this:
- 4-bit quantization that's BETTER than FP16
- Speculative decoding that's 3x faster than autoregressive
- Kernel fusion that eliminates 80% of memory bandwidth
- Adaptive inference that uses minimal compute for easy queries
```

---

## COMPLETE 695+ OPTIMIZATIONS LIST

### Category 1: Reasoning Efficiency (20 techniques)
```
1. CoT optimization
2. CoT token reduction
3. CoT step skipping
4. CoT path reduction
5. CoT early stopping
6. CoT reasoning decoding
7. Constrained CoT
8. Coconut (continuous CoT)
9. Concise CoT
10. Hidden CoT (latent space)
11. CoT prompt sequence optimizations
12. CoT sparsity
13. CoT distillation
14. Long context CoT
15. Small Reasoning Model (SRM)
16. Reasoning tokens
17. Adaptive inference time compute
18. One-step reasoning models
19. Augmented scaffold + SRM
20. Reasoning caching
```

### Category 2: Inference Mode & API (6 techniques)
```
21. Fast mode inference
22. Cached tokens
23. Batched tokens
24. Low batch size inference
25. Priority batching
26. API model routing
```

### Category 3: Model Compression (7 techniques)
```
27. Model compression
28. Pruning
29. Quantization
30. Knowledge Distillation
31. Parameter sharing
32. Low-rank matrices
33. Small Language Models
34. Data compression
```

### Category 4: Pruning Types (5 techniques)
```
35. Dynamic pruning
36. Hybrid pruning
37. Unstructured pruning
38. Semi-Structured pruning
39. Structured pruning
```

### Category 5: Layerwise Pruning (9 techniques)
```
40. Depthwise structural pruning
41. Static layer pruning
42. Layer pruning
43. Dynamic layer pruning
44. Layer skipping
45. Layer approximation
46. Shallow decoder architecture
47. Layer reordering
48. Layer Importance scoring
```

### Category 6: Early Exiting (10 techniques)
```
49. Early exit
50. Confidence-based exit
51. Patience-based exit
52. Entropy-based exit
53. Learned exit points
54. Early exit KV cache fixes
55. Early exit knowledge distillation
56. Early exit speculative decoding
57. Early exit in training
58. Layer freezing
```

### Category 7: Width Pruning (6 techniques)
```
59. Widthwise structural pruning
60. Attention head pruning
61. Slimmable networks
62. FFN pruning
63. Channel pruning
64. Filter pruning
```

### Category 8: Length Pruning (12 techniques)
```
65. Lengthwise structural pruning
66. Token pruning
67. Dynamic token pruning
68. Prompt compression
69. Context compression
70. Token merging
71. Token skipping
72. Token dropping
73. Zero padding removal
74. Token reduction
75. Token compression
76. Input text compression
```

### Category 9: Embedding Pruning (5 techniques)
```
77. Embedding-dimension pruning
78. Embedding pruning
79. Embedding matrix compression
80. Embedding low-rank factorization
81. Unembedding matrix
```

### Category 10: Hybrid Pruning (6 techniques)
```
82. Multi-dimensional pruning
83. Dual pruning
84. Triple pruning
85. Quadruple pruning
86. 3D CNN model pruning
87. Pyramid inference
```

### Category 11: Component Pruning (5 techniques)
```
88. Normalization pruning
89. Positional embeddings pruning
90. Softmax pruning
91. Skip connection pruning
92. Residual connection removal
```

### Category 12: Unstructured Pruning (3 techniques)
```
93. Magnitude pruning
94. Movement pruning
95. Gradual pruning
```

### Category 13: Quantization Theory (12 techniques)
```
96. Post-Training Quantization (PTQ)
97. Quantization-Aware Training (QAT)
98. Activation Quantization
99. Outlier-aware quantization
100. Dequantization
101. Uniform quantization
102. Non-Uniform quantization
103. Symmetric quantization
104. Asymmetric quantization
105. GPTQ
106. AQLM
107. SpQR
```

### Category 14: Integer Quantization (20 techniques)
```
108-127: INT2 through INT32, W4A4, W4A4KV4
```

### Category 15: FP Quantization (6 techniques)
```
128-133: FP4, FP6, FP8, FP16, FP32
```

### Category 16: Quantization Mitigation (5 techniques)
```
134-138: Errors, outlier mitigation, MSE, SNR, AWQ
```

### Category 17: Uncommon Quantization (11 techniques)
```
139-148: Logarithmic, bitshift, division, cluster, hashing, dyadic, fake, simulated, stochastic, mixed-precision
```

### Category 18: Granular Quantization (5 techniques)
```
149-153: Layerwise, blockwise, K-quantization, vector quantization
```

### Category 19: Knowledge Distillation (6 techniques)
```
154-159: Ensemble, unnatural instructions, dataset, black box, white box
```

### Category 20: Weight Sharing (8 techniques)
```
160-167: Activation sharing, layer fusion, clustering, attention head fusion, FFN fusion, KV cache layer/head fusion
```

### Category 21: Activation Optimizations (10 techniques)
```
168-177: Approximation, integer-only, fused RELU/GELU/SwiGLU, alternatives, pruning, reordering
```

### Category 22: Normalization (6 techniques)
```
178-183: Approximate, norm reordering, integer-only, alternatives, fused LayerNorm
```

### Category 23: Softmax (6 techniques)
```
184-189: Pruning, approximate, alternatives, integer-only, fused
```

### Category 24: FFN Optimization (14 techniques)
```
190-203: Pruning, approximation, fused add-bias, bias pruning, sparsity, alternatives, integer-only, fusion, inter/intra-FFN fusion, matrix merging, bulging FFN
```

### Category 25: MatMul/GEMM (11 techniques)
```
204-214: Faster multiplication (Winograd, Strassen), approximate, transpose cache, FMA, fused transpose, vector dot product, sparse, tiled, triangular, tiled skipping
```

### Category 26: Positional Encoding (9 techniques)
```
215-223: RoPE, NoPE, approximation, integer-only, partial RoPE, RoPE rescaling, ALiBi, RAB
```

### Category 27: NAS (3 techniques)
```
224-226: Neural Architecture Search, dynamic NAS, embedding size optimization
```

### Category 28: Platform-Specific (5 techniques)
```
227-231: On-device, AI phones, AI PCs, edge, hybrid cloud-on-device
```

### Category 29: Decoding Algorithms (13 techniques)
```
232-244: Non-autoregressive, greedy, top-k, top-p, min-p, flash, beam search, edit, contrastive, approximate top-k, bidirectional, constrained
```

### Category 30: Parallel Decoding (9 techniques)
```
245-253: Blockwise, n-gram, lookahead, Medusa, consensus, mutually-guided, multi-token, Eagle
```

### Category 31: Speculative Decoding (16 techniques)
```
254-269: Generalized, aggressive, lookup, retrieval lookup, prompt lookup, multi-query prompt lookup, self speculative, tree, superposed, hierarchical, heuristic, multi-token, sequential, Eagle, redrafting
```

### Category 32: PEFT (7 techniques)
```
270-276: LoRA, multi-LoRA, QLoRA, LoRA inference optimizations, prompt tuning, prefix tuning
```

### Category 33: Mixture-of-Experts (6 techniques)
```
277-282: MoE, MoE compute, hybrid MoE, shared experts, routing, gating
```

### Category 34: Tool Integration (7 techniques)
```
283-289: Tool optimizations, execution pipelining, speculative tool execution, token reduction, concise output, disaggregated execution, multi-tool parallel
```

### Category 35: Ensemble Multi-LLM (12 techniques)
```
290-301: Ensemble inference, model selection, big-little, cascades, collaborative, consensus, swarm, committee, averaging, easy-hard, submodels, distributed
```

### Category 36: Orchestration & Serving (13 techniques)
```
302-314: Cloud servers, orchestration, scheduling, serving, load balancing, static/dynamic/continuous batching, deployment, serverless, networking, in-flight batching
```

### Category 37: Attention Optimization (43 techniques)
```
315-357: MHA, GQA, MQA, sparse, local, memory-efficient, flash, paged, linear, cross, tree, sliding window, approximate, alternatives, fused, low-rank, Medusa, block, fused head, hybrid local-global, FFT, additive, multiplicative, graph, sink, steering, bilinear, attention-free, star, ring, flex, razor, contiguous QKV, RAB, lightning, MLA, round, delta, gated, KIVI, K=V, bulging
```

### Category 38: Attention Compute (4 techniques)
```
358-361: Chunked, QKV optimizations, MOH, MoA
```

### Category 39: Long Context (6 techniques)
```
362-367: Long context, length generalization, quadratic complexity, long RAG, infinite context, context extension
```

### Category 40: Caching (12 techniques)
```
368-379: Inference cache, global KV, prompt caching, input similarity, semantic, semantic KV, vector DB, chatbot, vector, dot product, general theory
```

### Category 41: KV Cache (12 techniques)
```
380-391: Global, reuse, global semantic, context cache, prefix, recomputation, session, substring/fused/concatenated, paged, offloading, sharding
```

### Category 42: KV Cache Memory Reduction (17 techniques)
```
392-408: Compression, quantization, sparsity, token pruning, salient token, eviction, layer fusion, layer pruning, low-rank, cyclic, token merging, head fusion/pruning, mixed-precision, context compression, block pruning, SnapKV
```

### Category 43: Non-Multiplication Models (22 techniques)
```
409-430: Zero-multiplication, binary, ternary, INT2, adder, bitshift-add, bitshift power-of-2, double bitshift, add-as-integer, logarithmic, bitwise, diff-squared, LSE, max-plus, min-max-plus, morphological, trigonometric, WNNs, XNOR, Hadamard, table lookups
```

### Category 44: Advanced Number Systems (14 techniques)
```
431-444: Posit, RNS, dyadic, DBNS, dynamic, hybrid, tropical, miniMax, MDLNS, MBNS, SLNS, lattice, algebraic integer
```

### Category 45: Logarithmic Number System (8 techniques)
```
445-452: LNS, end-to-end LNS, LNS addition/subtraction, LNS in AI, LNS hardware, LNS theory, LNS algebra, LNS extensions
```

### Category 46: Prefill Optimizations (10 techniques)
```
453-462: Chunked prefill, disaggregated scheduling, deep prefill/shallow decoder, mini-prefill recomputation, first-layer precomputation, last-layer FFN skipping, first-token optimizations, layerwise pipelined, shallow prefill
```

### Category 47: Parallel Programming (21 techniques)
```
463-483: Hardware acceleration, HW-SW co-design, vectorization, pipelining, overlapping (4 types), offloading, partitioning, dataflow, sharding, data/query/tensor/model parallelism, prefetching, speculative execution, sequence parallelism, Skeleton-of-Thought
```

### Category 48: Hardware Optimizations (14 techniques)
```
484-497: Hardware acceleration, software accelerations, HW-SW co-design, GPU, GPU platforms, multi-GPU, CPU, SIMD, AVX/AVX2/AVX-512, ARM NEON, NPU, overclocking CPU/GPU, assembly language
```

### Category 49: RAG Architecture (13 techniques)
```
498-510: RAG architectures, cache, optimizations, retriever indexing, advanced RAG, speculative RAG, reranker, chunk-specific KV caching, knowledge graph, ontologies, fusion, mini-RAG
```

### Category 50: Sparsity (10 techniques)
```
511-520: Sparsification, activation, dynamic, block, vector, tensor, sparse matrix kernels, outlier-aware, N:M, 2:4 sparsity
```

### Category 51: Memory Utilization (17 techniques)
```
521-537: Parameter sharing, model compression, low-bit quantization, binary/ternary, layer fusion, recomputation, memory-bound vs CPU-bound, data locality, CIM/PIM, memory cache management, kernel fusion, FlashInfer, checkpointing, offloading, SSD storage
```

### Category 52: Numerical Representation (7 techniques)
```
538-544: FP representations, bit tricks, block FP, FXP, FLP, FP bitwise, FTZ/DAZ
```

### Category 53: Kernel Optimizations (10 techniques)
```
545-554: Kernel optimizations, operator fusion, fused epilogues/prologues, kernel fission, tiling, operator reordering, graph operator fusion, synthesis, whole-layer fused kernels
```

### Category 54: Infill/FIM (3 techniques)
```
555-557: Infill harness, prefix reordering, suffix KV correction
```

### Category 55: Computation Optimizations (21 techniques)
```
558-578: Advanced math, approximate activations, caching/memoization, computation reuse, precomputation, source code precomputation, conditional computation, approximations, integer-only arithmetic, weight precomputations, zero-skipping (low/high level), negative skipping, approximate caching, end-to-end integer inference, padding usage, incremental inference, BF16x9 emulation, FP64 emulation, thread block clusters
```

### Category 56: Arithmetic Optimizations (13 techniques)
```
579-591: Integer operations, addition, bitwise tricks, approximate addition, multiplication, approximate division, approximate multiplication, bitwise inference, bitserial, division, logarithmic approximate multiplication, integer dot product, vector dot product
```

### Category 57: Matrix Algebra (5 techniques)
```
592-596: Matrix algebra, approximate multiplication, butterfly matrices, monarch matrices, sparse matrices
```

### Category 58: Low-Rank Matrix (5 techniques)
```
597-601: Low-rank factorization, tensor decomposition, Tucker decomposition, embedding low-rank, KV cache low-rank
```

### Category 59: Transformer Architectures (8 techniques)
```
602-609: Transformer architectures, low-level optimizations, adaptive inference, integer-only, approximate, decoder-only, encoder-only, encoder-decoder
```

### Category 60: Next-Gen Architectures (10 techniques)
```
610-619: Next-gen architectures, hybrid transformers, newer architectures, BERT, SSMs, Mamba, RWKV, knowledge graph AI, compound AI, Large Concept Model
```

### Category 61: General Optimization Classes (11 techniques)
```
620-630: Dynamic inference, skipping, heuristics, probabilistic, approximate computing, code optimizations, deep learning compilers, incremental algorithms, fuzzy logic, inference budget
```

### Category 62: Loop Optimizations (23 techniques)
```
631-652: Loop optimizations, inference loops, fusion, unrolling, perforation, reordering, tiling, reversal, fission, interleave, interchange, coalescing, hoisting, distribution, pointer arithmetic, peeling, splitting, sentinel, collapsing, normalization, strip mining, skewing, spreading
```

### Category 63: Low-Level Coding (13 techniques)
```
653-665: Code optimizations, constant folding, common subexpression elimination, algebraic identities, strength reduction, type consistency, reciprocal multiplication, references vs pointers, compile-time, pointer arithmetic, algorithm-level, lazy evaluation, memory reduction
```

### Category 64: Data Structures (9 techniques)
```
666-674: Hashing, perfect hashing, LUTs, bloom filters, trees, tries, permutation arrays, radix trees, Radix Attention
```

### Category 65: Vector Data Structures (8 techniques)
```
675-682: Parallel data structures, bit vectors, vector hashing, LSH, dot product caching, bit signatures, K-means, hyper-cube
```

### Category 66: Convolution (3 techniques)
```
683-685: Convolution optimizations, grouped, depth-wise separable
```

### Category 67: Tokenization (10 techniques)
```
686-695: Tokenization, tokenizer latency, semantic, vision, non-English, vocabulary size, lexical shortlisting, vocabulary trimming, expansion, dynamic pruning
```

---

## CUDA ALTERNATIVE — "You Don't Need NVIDIA"

### Metal (Apple Silicon)
```rust
#[cfg(feature = "metal")]
pub mod metal_backend {
    use metal_rs::*;

    pub struct MetalDevice {
        device: Device,
        command_queue: CommandQueue,
        pipeline_cache: HashMap<String, ComputePipelineState>,
    }

    impl MetalDevice {
        pub fn matmul(&self, a: &Buffer, b: &Buffer, c: &Buffer, m: usize, n: usize, k: usize) {
            // Metal compute shader for matrix multiplication
            // Optimized for Apple Silicon unified memory
        }

        pub fn attention(&self, q: &Buffer, k: &Buffer, v: &Buffer, output: &Buffer) {
            // Metal flash attention kernel
        }
    }
}
```

### Vulkan (Cross-platform GPU)
```rust
#[cfg(feature = "vulkan")]
pub mod vulkan_backend {
    use vulkano::*;

    pub struct VulkanDevice {
        device: Arc<Device>,
        queue: Arc<Queue>,
        command_buffer_allocator: StandardCommandBufferAllocator,
    }

    impl VulkanDevice {
        pub fn matmul(&self, a: &Buffer, b: &Buffer, c: &Buffer) {
            // Vulkan compute shader
            // Works on NVIDIA, AMD, Intel, Apple (MoltenVK)
        }
    }
}
```

### WebGPU (Browser + Cross-platform)
```rust
#[cfg(feature = "webgpu")]
pub mod webgpu_backend {
    use wgpu::*;

    pub struct WebGPUDevice {
        device: Device,
        queue: Queue,
    }

    impl WebGPUDevice {
        pub fn matmul(&self, a: &Buffer, b: &Buffer, c: &Buffer) {
            // WGSL compute shader
            // Runs in browser AND native
        }
    }
}
```

### ROCm/HIP (AMD GPUs)
```rust
#[cfg(feature = "rocm")]
pub mod rocm_backend {
    // ROCm support for AMD GPUs
    // Alternative to CUDA for AMD hardware
}
```

### CPU (AVX2/AVX-512/NEON)
```rust
pub mod cpu_backend {
    #[cfg(target_arch = "x86_64")]
    pub mod x86 {
        use std::arch::x86_64::*;

        pub fn matmul_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
            // AVX2 optimized GEMM
            // 8x float32 per register
        }

        pub fn matmul_avx512(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
            // AVX-512 optimized GEMM
            // 16x float32 per register
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub mod arm {
        use std::arch::aarch64::*;

        pub fn matmul_neon(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
            // ARM NEON optimized GEMM
            // 4x float32 per register
        }
    }
}

## NOTES FOR OPENCLAUDE CODE

1. **Implement ALL 695+ optimizations** — Each one adds performance
2. **Start with GGUF loading** — Everything depends on this
3. **Use `std::arch::x86_64`** for AVX intrinsics
4. **Profile before optimizing** — Use `cargo flamegraph`
5. **Test with real models** — Use GGUF models from HuggingFace
6. **Memory is critical** — Use memory-mapped I/O
7. **Cache everything** — KV cache, prompt cache, model cache
8. **Parallelize with rayon** — Use all CPU cores
9. **Avoid allocations in hot path** — Pre-allocate buffers
10. **Measure, don't guess** — Benchmark every optimization
11. **Integrate OpusEdge** — Your research paper primitives & equations
12. **Support ALL hardware** — CPU, GPU (CUDA/Metal/Vulkan/ROCm/WebGPU), NPU
13. **Pure Rust** — No C/C++ dependencies (except optional GPU backends)
14. **Target: Beat llama.cpp and vLLM** — This is the goal
15. **Make it open source** — Apache-2.0, community-driven
16. **Change the paradigm** — "You don't need NVIDIA to run AI fast"

