    Done. Three research documents created:


    research/rdma-distributed-inference.md    (24.8 KB) — RDMA/InfiniBand/Soft-RDMA research
    research/sdk-design.md                    (16.9 KB) — Python SDK + Rust library design
    research/master-implementation-plan.md    (6.7 KB)  — Full implementation roadmap




    RESEARCH SUMMARY

    RDMA & DISTRIBUTED SYSTEMS

    TRANSPORT OPTIONS:
    ├── InfiniBand (hardware) — 1μs latency, 400 Gbps, libibverbs API
    ├── RoCE v2 (hardware)    — 2μs latency, 25-400 Gbps, same verbs API
    └── Soft-RoCE (software)  — 50μs latency, any Ethernet NIC, same API!

    KEY INSIGHT: Same libibverbs code for all three. Feature flag rdma works
    on ANY Linux machine via Soft-RoCE. Production upgrades to hardware transparently.

    GPUDirect RDMA: GPU memory → NIC → wire → NIC → GPU memory (zero CPU copies)
    RTX 4060 supports it. Register CUDA buffer with ibv_reg_mr(), get LKEY/RKEY.

    COLLECTIVE OPS (needed for TP/PP/EP):
    ├── Ring AllReduce — bandwidth-optimal for large tensors (activations)
    ├── Tree AllReduce — latency-optimal for small messages
    ├── AllToAll — MoE expert parallelism dispatch
    └── P2P send/recv — pipeline parallelism stage transfer

    RUST CRATES:
    ├── async-rdma (datenlord) — high-level async RDMA, recommended
    ├── rdma-sys — low-level FFI to libibverbs/librdmacm
    └── rdma-io — safe RAII wrappers


    MULTI-GPU ARCHITECTURE

    Tensor Parallelism: Split heads/FFN across GPUs, AllReduce per layer
    Pipeline Parallelism: Split layers across GPUs, P2P activations
    Disaggregated: Separate prefill GPUs → RDMA KV transfer → decode GPUs
    Expert Parallelism: AllToAll for MoE routing

    GPU TOPOLOGY: NVML API detects NVLink vs PCIe at runtime
    AUTO-SELECT: NVLink → P2P access, PCIe → staged copies, inter-node → RDMA


    SDK DESIGN

    PYTHON (PyO3 + maturin):
    ├── PyInfernixEngine class — load_model, chat, embed, stream
    ├── Type-safe: PyChatMessage, PyGenerationConfig, PyChatCompletion
    ├── Async streaming via pyo3-async-runtimes
    └── Also: HTTP client mode for remote Infernix server

    RUST LIBRARY:
    ├── InfernixEngine — public API with generate, stream_tokens, embed
    ├── infernix-core — all types exported (ChatMessage, RequestContext, etc.)
    └── Cargo docs with examples

    YOUR FRIEND'S MacBook M3 → MLX backend (metal-rs)
    YOUR FATHER'S Intel i5 → OpenVINO backend (INT8 CPU inference)


    CUDA KERNEL OPTIMIZATIONS (from llama.cpp + vLLM)

    llama.cpp (RTX 4090: 198→271 t/s, +37%):
    ├── GEMV fusion: σ(W_gate·x) ⊙ W_up·x in single kernel
    ├── Concurrent streams: Q/K/V on 3 CUDA streams simultaneously
    ├── Fused RMSNorm: RMS_NORM → MUL → ADD in one kernel
    └── TopK-MoE: softmax + top-k + sparse matmul fused

    vLLM:
    ├── CUDA Graphs: 5 modes (PIECEWISE, FULL, FULL_AND_PIECEWISE, etc.)
    ├── Paged Attention: dynamic KV cache allocation
    ├── Fused MoE kernel: expert routing + matmul fused
    └── torch.compile: graph-level optimization


    IMPLEMENTATION PRIORITY (7 phases)

    Phase 1 (NOW): Fix build + quantized Q/K/V/O + LM head → 110 tok/s
    Phase 2 (Week 2): Concurrent streams + kernel fusion → 155 tok/s
    Phase 3 (Week 3-4): RDMA transport + collectives + TP/PP
    Phase 4 (Week 3-4): Multi-GPU topology + P2P
    Phase 5 (Week 4-5): Python SDK + Rust library
    Phase 6 (Week 5-6): MLX + OpenVINO backends
    Phase 7 (Week 6+): OLLM + multimodal + DFlash stable → 720+ tok/s