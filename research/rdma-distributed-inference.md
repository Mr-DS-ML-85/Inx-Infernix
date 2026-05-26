# RDMA & Distributed Inference — Research & Implementation Guide
## For Infernix Engine — The World's Fastest AI Inference Engine

---

## 1. RDMA FUNDAMENTALS

### 1.1 What is RDMA?
Remote Direct Memory Access — zero-copy, kernel-bypass data transfer between nodes.
- **Kernel bypass**: One-time setup via libibverbs, then all I/O from userspace via doorbells
- **Zero-copy**: Data goes directly from registered memory → NIC → remote NIC → remote memory
- **Sub-5μs latency**, 100-400 Gbps bandwidth
- **No CPU involvement** on the remote side for RDMA_WRITE/READ operations

### 1.2 Two Transports
| Transport | Full Name | Hardware | Latency | Bandwidth |
|-----------|-----------|----------|---------|-----------|
| InfiniBand | Native IB Verbs | Mellanox ConnectX-6/7, BlueField | ~1μs | 200-400 Gbps |
| RoCE v2 | RDMA over Converged Ethernet | Any RDMA-capable NIC | ~2μs | 25-400 Gbps |
| Soft-RoCE (RXE) | Software RoCE | Any Ethernet NIC | ~50μs | Limited by CPU |

### 1.3 libibverbs API Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│                    RDMA Connection Lifecycle                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. DEVICE DISCOVERY                                        │
│     ibv_get_device_list() → list of RDMA devices            │
│     ibv_get_device_name() → "mlx5_0"                        │
│     ibv_open_device() → device context (ibv_context)        │
│                                                             │
│  2. RESOURCE ALLOCATION                                     │
│     ibv_alloc_pd() → Protection Domain (isolation boundary) │
│     ibv_create_cq() → Completion Queue (send CQ + recv CQ)  │
│     ibv_create_qp() → Queue Pair (the "connection endpoint")│
│                                                             │
│  3. MEMORY REGISTRATION                                     │
│     ibv_reg_mr() → pin pages, get LKEY/RKEY for NIC DMA     │
│     Flags: LOCAL_WRITE, REMOTE_WRITE, REMOTE_READ           │
│     For GPU: GPUDirect RDMA registers CUDA device memory     │
│                                                             │
│  4. QP STATE MACHINE                                        │
│     RESET → INIT → RTR (Ready-to-Receive) → RTS (Ready-to-Send) │
│     Each transition requires specific attributes:           │
│     INIT: set port, access flags                            │
│     RTR: set remote QPN, path MTU, retry count              │
│     RTS: set timeout, retry count, PSN                      │
│                                                             │
│  5. DATA TRANSFER                                           │
│     ibv_post_send() → SEND, RDMA_WRITE, RDMA_READ           │
│     ibv_post_recv() → pre-post receive buffers              │
│     ibv_poll_cq() → check for completions                   │
│                                                             │
│  6. CLEANUP                                                 │
│     ibv_destroy_qp() → ibv_destroy_cq() → ibv_dereg_mr()   │
│     ibv_dealloc_pd() → ibv_close_device()                   │
└─────────────────────────────────────────────────────────────┘
```

### 1.4 Transfer Modes

```
SEND/RECV (two-sided):
  - Sender: ibv_post_send(SEND) → data sent to receiver's pre-posted buffer
  - Receiver: ibv_post_recv() must be posted BEFORE send arrives
  - Use case: control messages, small metadata

RDMA_WRITE (one-sided):
  - Writer specifies remote memory address (rkey + offset)
  - Remote CPU does NOT participate — zero interrupt
  - Use case: large tensor transfers, KV cache push

RDMA_READ (one-sided):
  - Reader pulls data from remote memory
  - Remote CPU does NOT participate
  - Use case: on-demand weight fetching, KV cache pull

Atomic operations:
  - Compare-and-Swap (CAS), Fetch-and-Add (FAA)
  - Use case: distributed counters, lock-free synchronization
```

---

## 2. RoCE v2 (Soft-RDMA)

### 2.1 What is RoCE v2?
RDMA over Converged Ethernet v2 — wraps RDMA verbs in UDP/IP packets over Ethernet.

```
┌────────────────────────────────────────┐
│           RoCE v2 Packet               │
├────────────────────────────────────────┤
│ Ethernet Header (14 bytes)             │
│ IP Header (20 bytes)                   │
│ UDP Header (8 bytes)                   │
│ BTH - Base Transport Header (12 bytes) │
│ Payload (RDMA data)                    │
│ ICRC (4 bytes)                         │
└────────────────────────────────────────┘

UDP Destination Port: 4791 (RoCE v2 standard)
```

### 2.2 Lossless vs Lossy
- **Lossless RoCE**: Requires DCB (Data Center Bridging) + PFC (Priority Flow Control)
  - PFC pauses traffic at L2 to prevent packet drops
  - ECN (Explicit Congestion Notification) marks congested packets
  - Required for RDMA — packet drops cause retransmit storms
- **Lossy RoCE**: Newer approach, handles drops gracefully
  - Go-Back-N retransmission
  - Lower setup complexity but higher tail latency

### 2.3 Soft-RoCE (RXE) — Software RDMA
- Linux kernel module `rdma_rxe` — software implementation of RoCE v2
- Works on ANY Ethernet NIC (no RDMA hardware required)
- Same libibverbs API — transparent to applications
- ~50μs latency (vs ~2μs hardware RoCE)
- Perfect for development/testing, acceptable for throughput-bound inference

```bash
# Setup Soft-RoCE on any Linux machine
sudo modprobe rdma_rxe
sudo rdma link add rxe0 type rxe netdev eth0
# Now ibv_devices shows rxe0 as an RDMA device
```

### 2.4 Implication for Infernix
- **Development**: Use Soft-RoCE (RXE) on any Linux machine — no special hardware
- **Production**: Use hardware RoCE v2 on ConnectX NICs
- **Code is identical** — same libibverbs API for both
- **Feature flag**: `rdma = ["rdma-sys"]` in Cargo.toml, optional dependency

---

## 3. GPUDirect RDMA

### 3.1 What is GPUDirect RDMA?
NVIDIA technology enabling NIC to directly read/write GPU memory, bypassing CPU.

```
Traditional path (3 copies):
  GPU memory → CPU buffer → NIC → wire → NIC → CPU buffer → GPU memory

GPUDirect RDMA path (1 copy):
  GPU memory → NIC → wire → NIC → GPU memory
```

### 3.2 Requirements
- NVIDIA GPU (Kepler or newer) — RTX 4060 ✓
- CUDA 5.0+
- RDMA-capable NIC (ConnectX-5+)
- nvidia-peermem kernel module loaded
- GPU and NIC in same NUMA node (or NVLink-connected)

### 3.3 Implementation Pattern
```c
// Register GPU memory for RDMA
#include <cuda.h>
#include <infiniband/verbs.h>

// Allocate GPU memory
cudaMalloc(&gpu_buf, size);

// Register as RDMA memory region
struct ibv_mr *mr = ibv_reg_mr(pd, gpu_buf, size,
    IBV_ACCESS_LOCAL_WRITE |
    IBV_ACCESS_REMOTE_WRITE |
    IBV_ACCESS_REMOTE_READ);

// mr->lkey for local operations
// mr->rkey sent to remote for RDMA_WRITE/READ

// Remote can now RDMA_WRITE directly into GPU memory
// No CPU copy needed!
```

### 3.4 Rust Implementation with cudarc + rdma-sys
```rust
use cudarc::driver::{CudaDevice, CudaSlice};
use rdma_sys::*;

// Register CUDA device memory as RDMA MR
fn register_gpu_mr(
    pd: *mut ibv_pd,
    cuda_buf: &CudaSlice<f32>,
    size: usize,
) -> Result<*mut ibv_mr> {
    let ptr = cuda_buf.as_mut_ptr() as *mut std::ffi::c_void;
    let mr = unsafe {
        ibv_reg_mr(pd, ptr, size,
            IBV_ACCESS_LOCAL_WRITE |
            IBV_ACCESS_REMOTE_WRITE |
            IBV_ACCESS_REMOTE_READ)
    };
    if mr.is_null() {
        return Err(InfernixError::RdmaError("ibv_reg_mr failed".into()));
    }
    Ok(mr)
}
```

---

## 4. COLLECTIVE OPERATIONS OVER RDMA

### 4.1 Ring AllReduce (Bandwidth-Optimal)
Used by tensor parallelism for AllReduce of activations after each layer.

```
N=4 GPUs, each has chunk of data [A, B, C, D]

Phase 1: Share-Reduce (N-1 steps)
  Step 1: GPU0→GPU1 sends A, GPU1→GPU2 sends B, GPU2→GPU3 sends C, GPU3→GPU0 sends D
  Step 2: GPU0→GPU1 sends D, GPU1→GPU2 sends A, GPU2→GPU3 sends B, GPU3→GPU0 sends C
  Step 3: GPU0→GPU1 sends C, GPU1→GPU2 sends D, GPU2→GPU3 sends A, GPU3→GPU0 sends B
  After 3 steps: each GPU has one fully-reduced chunk

Phase 2: Share-Only (N-1 steps)
  Same pattern but no reduction, just data dissemination
  After 3 steps: all GPUs have all reduced chunks

Total data transferred per GPU: 2 * (N-1)/N * data_size
Bandwidth-optimal: O(2 * (N-1)/N * data_size) per GPU
```

### 4.2 Recursive Halving-Doubling (Latency-Optimal)
Better for small messages, reduces latency from O(N) to O(log N).

```
N=4 GPUs
Step 1: GPU0↔GPU1 exchange with distance 2, GPU2↔GPU3 exchange with distance 2
Step 2: GPU0↔GPU2 exchange with distance 1, GPU1↔GPU3 exchange with distance 1
Each step doubles the amount of data exchanged but halves the number of participants
log2(N) steps total
```

### 4.3 AllToAll (MoE Expert Parallelism)
Used by MoE models for expert routing — each GPU sends data to specific expert GPUs.

```
GPU0 has tokens for experts [0,1,2,3]
GPU1 has tokens for experts [0,1,2,3]
...

AllToAll: each GPU sends token batches to the GPU hosting that expert
GPU0 → GPU0 (expert 0 tokens), GPU0 → GPU1 (expert 1 tokens), etc.
```

### 4.4 Implementation: Ring AllReduce over RDMA WRITE
```rust
/// Ring AllReduce over RDMA for tensor parallelism
pub struct RingAllReduce {
    /// Number of GPUs in the ring
    n: usize,
    /// This GPU's rank in the ring
    rank: usize,
    /// RDMA queue pairs to neighbors
    send_qp: *mut ibv_qp,  // send to rank+1
    recv_qp: *mut ibv_qp,  // recv from rank-1
    /// Memory regions for each chunk
    chunks_mr: Vec<*mut ibv_mr>,
}

impl RingAllReduce {
    /// Execute ring all-reduce on GPU buffer
    /// Data is split into N chunks, reduced in N-1 steps, then disseminated
    pub unsafe fn all_reduce(
        &self,
        buf: *mut f32,
        count: usize,
        stream: &cudaStream_t,
    ) -> Result<()> {
        let chunk_size = count / self.n;
        let chunk_bytes = chunk_size * std::mem::size_of::<f32>();

        // Phase 1: Reduce-Scatter (N-1 steps)
        for step in 0..self.n - 1 {
            let send_chunk = (self.rank - step + self.n) % self.n;
            let recv_chunk = (self.rank - step - 1 + self.n) % self.n;

            // RDMA_WRITE send_chunk to next GPU
            self.rdma_write_chunk(send_chunk, chunk_bytes)?;
            // RDMA_WRITE recv_chunk from previous GPU (already arrived in our buffer)
            // Local addition: buf[recv_chunk] += received_data
            self.local_add_chunk(recv_chunk, chunk_size, stream)?;
        }

        // Phase 2: AllGather (N-1 steps)
        for step in 0..self.n - 1 {
            let send_chunk = (self.rank - step + 1 + self.n) % self.n;
            let recv_chunk = (self.rank - step + self.n) % self.n;

            self.rdma_write_chunk(send_chunk, chunk_bytes)?;
        }

        Ok(())
    }
}
```

---

## 5. MULTI-GPU INFERENCE ARCHITECTURES

### 5.1 Tensor Parallelism (TP)
Split each layer across GPUs. All GPUs process the same tokens simultaneously.

```
Layer: Y = X @ W

Column Parallel (first half):
  GPU0: Y0 = X @ W[:, 0:d/2]
  GPU1: Y1 = X @ W[:, d/2:d]
  Y = concat(Y0, Y1)

Row Parallel (second half):
  GPU0: Y0 = X0 @ W[0:d/2, :]
  GPU1: Y1 = X1 @ W[d/2:d, :]
  Y = AllReduce(Y0 + Y1)  ← RDMA AllReduce here!

Attention:
  GPU0: heads 0..h/2
  GPU1: heads h/2..h
  AllReduce after output projection

FFN (SwiGLU):
  GPU0: gate_up[:, 0:d_ff/2]  ← column parallel
  GPU1: gate_up[:, d_ff/2:d_ff]
  SiLU + element-wise multiply (no communication!)
  GPU0: down[0:d_ff/2, :]     ← row parallel
  GPU1: down[d_ff/2:d_ff, :]
  AllReduce after down projection  ← RDMA AllReduce here!
```

### 5.2 Pipeline Parallelism (PP)
Split layers across GPUs. Each GPU processes a subset of layers.

```
GPU0: Layers 0-11
GPU1: Layers 12-23
GPU2: Layers 24-35
GPU3: Layers 36-47

Flow: input → GPU0 → GPU1 → GPU2 → GPU3 → output

Communication: P2P send/recv of activations between stages
- RDMA_WRITE from GPU0 to GPU1 after layer 11
- RDMA_WRITE from GPU1 to GPU2 after layer 23
- etc.

Micro-batching (1F1B schedule):
  Split batch into M micro-batches
  Pipeline: F0 F1 F2 F3 B0 F4 B1 F5 B2 B3
  Reduces bubble time from O(N) to O(N/M)
```

### 5.3 Disaggregated Prefill-Decode
Separate GPU pools for prefill (compute-bound) and decode (memory-bound).

```
┌─────────────────┐     RDMA KV Transfer     ┌─────────────────┐
│  Prefill GPUs   │  ─────────────────────→   │  Decode GPUs    │
│  (high compute) │     KV cache push         │  (high bandwidth)│
│  A100/H100      │                           │  RTX 4090       │
│  pp=64, tp=1    │                           │  pp=1, tp=1     │
└─────────────────┘                           └─────────────────┘

Benefits:
- Prefill can use cheaper compute-optimized GPUs
- Decode can use cheaper bandwidth-optimized GPUs
- Independent scaling of prefill and decode capacity
- No prefill stalling decode (the #1 latency issue in vLLM)
```

### 5.4 Expert Parallelism (EP) for MoE
Each GPU hosts a subset of experts. AllToAll dispatches tokens to expert GPUs.

```
DeepSeek-V3: 256 experts, 8 active per token

GPU0: experts 0-63
GPU1: experts 64-127
GPU2: experts 128-191
GPU3: experts 192-255

For each token:
1. Router determines top-8 experts (on any GPU)
2. AllToAll: send token to GPU hosting that expert
3. Expert processes token
4. AllToAll: send result back to original GPU
5. Weighted sum of expert outputs
```

---

## 6. NCCL INTERNALS (for Rust reimplementation)

### 6.1 How NCCL Works
NCCL (NVIDIA Collective Communications Library) is the standard for GPU-to-GPU communication.

```
NCCL Architecture:
┌─────────────────────────────────────────┐
│              NCCL Library               │
├─────────────────────────────────────────┤
│  Channels (1 per SM typically)          │
│  ├── Ring (bandwidth-optimal)           │
│  ├── Tree (latency-optimal)             │
│  └── CollNet (hierarchical)             │
├─────────────────────────────────────────┤
│  Transport Layer                        │
│  ├── P2P (intra-node, NVLink/PCIe)     │
│  ├── SHM (shared memory)               │
│  ├── NET (inter-node, IB/RoCE/TCP)     │
│  └── CollNet (hierarchical collectives) │
├─────────────────────────────────────────┤
│  Proxy (async copy engine)              │
│  ├── Send proxy                         │
│  └── Recv proxy                         │
└─────────────────────────────────────────┘

Algorithm Selection:
- Small messages (<256KB): Tree (log N latency)
- Large messages (>1MB): Ring (bandwidth-optimal)
- Very large: CollNet (hierarchical ring+tree)
```

### 6.2 NCCL Protocol Stack
```
User calls ncclAllReduce(sendbuf, recvbuf, count, type, op, comm, stream)
  → NCCL selects algorithm (ring/tree/CollNet) based on message size and topology
  → Breaks data into chunks (typically 128KB-1MB)
  → Each chunk goes through: Prepare → Reduce → Copy → Proxy
  → Proxy thread handles actual RDMA/P2P transfers
  → Completion signaled via CUDA event on stream
```

### 6.3 Rust NCCL Bindings Approach
```rust
// Option A: FFI to libnccl (fastest path to production)
// nccl-sys crate or manual bindings

#[repr(C)]
pub struct ncclComm {
    _opaque: [u8; 0],
}

extern "C" {
    fn ncclCommInitRank(
        comm: *mut *mut ncclComm,
        nranks: libc::c_int,
        id: ncclUniqueId,
        rank: libc::c_int,
    ) -> ncclResult_t;

    fn ncclAllReduce(
        sendbuff: *const libc::c_void,
        recvbuff: *mut libc::c_void,
        count: usize,
        datatype: ncclDataType_t,
        op: ncclRedOp_t,
        comm: *mut ncclComm,
        stream: cudaStream_t,
    ) -> ncclResult_t;
}

// Option B: Pure Rust collectives over RDMA (long-term)
// Implement Ring AllReduce, Tree AllReduce directly
// Use async-rdma for transport
// More work but no NVIDIA dependency
```

---

## 7. RUST RDMA CRATES

### 7.1 async-rdma (by datenlord) — RECOMMENDED
```toml
[dependencies]
async-rdma = "0.4"
```

```rust
use async_rdma::{Agent, ConnectionType, MemoryRegion};

// Server
let agent = Agent::server("0.0.0.0:7777").await?;
let remote_mr = agent.receive_mr().await?;
agent.send("hello".as_bytes()).await?;

// Client
let agent = Agent::client("server:7777").await?;
let local_mr = agent.alloc_local_mr(1024)?;
agent.send_mr(&local_mr).await?;
agent.write(&remote_mr, &local_mr).await?; // RDMA WRITE
```

### 7.2 rdma-sys (low-level FFI)
```toml
[dependencies]
rdma-sys = "0.3"
```

```rust
use rdma_sys::*;

unsafe {
    let ctx = ibv_open_device(device);
    let pd = ibv_alloc_pd(ctx);
    let cq = ibv_create_cq(ctx, 128, std::ptr::null_mut(), std::ptr::null_mut(), 0);

    let mut qp_init_attr = ibv_qp_init_attr {
        send_cq: cq,
        recv_cq: cq,
        cap: ibv_qp_cap {
            max_send_wr: 128,
            max_recv_wr: 128,
            max_send_sge: 1,
            max_recv_sge: 1,
            max_inline_data: 0,
        },
        qp_type: ibv_qp_type::IBV_QPT_RC, // Reliable Connected
        sq_sig_all: 0,
        ..std::mem::zeroed()
    };
    let qp = ibv_create_qp(pd, &mut qp_init_attr);

    // Register memory
    let mr = ibv_reg_mr(pd, buf_ptr, buf_size,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
}
```

### 7.3 rdma-io (safe RAII wrappers)
```toml
[dependencies]
rdma-io = "0.2"
```
- Safe Rust API with RAII wrappers
- Arc-based ownership for correct destruction order
- Good for production code that wants safety guarantees

---

## 8. INFERNIX DISTRIBUTED ARCHITECTURE

### 8.1 Transport Abstraction
```rust
/// Transport trait for distributed communication
#[async_trait]
pub trait Transport: Send + Sync {
    /// Send data to a specific rank
    async fn send(&self, rank: usize, data: &[u8]) -> Result<()>;

    /// Receive data from a specific rank
    async fn recv(&self, rank: usize, buf: &mut [u8]) -> Result<usize>;

    /// RDMA write to remote memory (one-sided, zero-copy)
    async fn rdma_write(&self, rank: usize, remote_addr: u64, rkey: u32, data: &[u8]) -> Result<()>;

    /// RDMA read from remote memory (one-sided, zero-copy)
    async fn rdma_read(&self, rank: usize, remote_addr: u64, rkey: u32, buf: &mut [u8]) -> Result<()>;

    /// AllReduce across all ranks
    async fn all_reduce(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<()>;

    /// AllToAll for MoE expert parallelism
    async fn all_to_all(&self, send: &[Vec<f32>], recv: &mut [Vec<f32>]) -> Result<()>;

    /// Barrier synchronization
    async fn barrier(&self) -> Result<()>;
}

/// RDMA transport implementation
pub struct RdmaTransport {
    /// Connection to each peer
    peers: Vec<RdmaPeer>,
    /// Local rank
    rank: usize,
    /// Total world size
    world_size: usize,
    /// Registered memory regions
    mr_pool: MrPool,
    /// Collective operation engine
    collectives: CollectiveEngine,
}

/// Soft-RoCE transport (no special hardware needed)
pub type SoftRdmaTransport = RdmaTransport; // Same code, different device

/// TCP fallback for machines without RDMA
pub struct TcpTransport {
    connections: Vec<TcpStream>,
    rank: usize,
    world_size: usize,
}
```

### 8.2 Multi-GPU Backend
```rust
/// Multi-GPU backend supporting TP + PP + EP
pub struct MultiGpuBackend {
    /// Local GPUs
    gpus: Vec<CudaDevice>,
    /// Tensor parallel size
    tp_size: usize,
    /// Pipeline parallel size
    pp_size: usize,
    /// Expert parallel size (for MoE)
    ep_size: usize,
    /// This node's rank
    node_rank: usize,
    /// Transport for inter-node communication
    transport: Box<dyn Transport>,
    /// NVLink topology (intra-node)
    nvlink_topology: GpuTopology,
}

/// GPU topology detection
pub struct GpuTopology {
    /// NVLink connections between GPUs
    nvlink_matrix: Vec<Vec<bool>>,
    /// PCIe connections
    pcie_matrix: Vec<Vec<bool>>,
    /// Bandwidth between each pair
    bw_matrix: Vec<Vec<f64>>,
}

impl GpuTopology {
    /// Detect topology at runtime using NVML
    pub fn detect() -> Result<Self> {
        // nvmlDeviceGetTopologyNearestGpus()
        // nvmlDeviceGetP2PStatus()
        // Classify: NVLink > PCIe > Sys
    }
}
```

### 8.3 Distributed Tensor Parallel Forward Pass
```rust
impl MultiGpuBackend {
    /// Tensor-parallel forward pass for one transformer layer
    pub async fn tp_forward_layer(
        &self,
        layer_idx: usize,
        hidden: &CudaSlice<f32>,  // [batch, seq, hidden_dim]
    ) -> Result<CudaSlice<f32>> {
        let local_heads = self.num_heads / self.tp_size;
        let local_ff = self.ff_dim / self.tp_size;

        // 1. QKV projection (column parallel — no communication)
        let q = self.column_parallel_matmul(hidden, &self.layers[layer_idx].qkv_weight)?;
        // Split into Q, K, V
        let (q, k, v) = self.split_qkv(q, local_heads);

        // 2. Attention (heads already split — no communication)
        let attn_out = self.flash_attention(q, k, v)?;

        // 3. Output projection (row parallel — needs AllReduce)
        let out = self.row_parallel_matmul(attn_out, &self.layers[layer_idx].o_weight)?;
        self.transport.all_reduce_inplace(&mut out).await?;  // ← RDMA AllReduce

        // 4. Residual + RMSNorm (local)
        let hidden = self.fused_residual_norm(hidden, out, &self.layers[layer_idx].attn_norm);

        // 5. FFN gate+up (column parallel — no communication)
        let gate_up = self.column_parallel_matmul(hidden, &self.layers[layer_idx].gate_up_weight)?;
        let gate = gate_up.slice(0..local_ff);
        let up = gate_up.slice(local_ff..2*local_ff);
        let ffn_out = self.fused_silu_mul(gate, up);

        // 6. FFN down (row parallel — needs AllReduce)
        let down = self.row_parallel_matmul(ffn_out, &self.layers[layer_idx].down_weight)?;
        self.transport.all_reduce_inplace(&mut down).await?;  // ← RDMA AllReduce

        // 7. Residual + RMSNorm
        let hidden = self.fused_residual_norm(hidden, down, &self.layers[layer_idx].ffn_norm);

        Ok(hidden)
    }
}
```

---

## 9. FEATURE FLAG DESIGN

```toml
# Cargo.toml features
[features]
default = ["cpu"]
cpu = []
cuda = ["dep:cudarc", "dep:nccl-sys"]
metal = ["dep:metal-rs"]
vulkan = ["dep:vulkan-rs"]
openvino = ["dep:openvino-rs"]
rdma = ["dep:rdma-sys", "dep:async-rdma"]
soft-rdma = ["rdma"]  # Soft-RoCE, works on any Ethernet
distributed = ["rdma", "cuda"]
multi-gpu = ["cuda"]
dflash-unstable = []  # DFlash speculative decoding (experimental)
```

---

## 10. HARDWARE COMPATIBILITY MATRIX

| Hardware | Backend | RDMA | Transport | Notes |
|----------|---------|------|-----------|-------|
| RTX 4060 (single) | Turbo/CUDA | N/A | N/A | Primary target |
| RTX 4060 × 2 (PCIe) | Multi-GPU | N/A | PCIe P2P | Same motherboard |
| RTX 4090 × 2 (NVLink) | Multi-GPU | N/A | NVLink Bridge | NVLink bridge required |
| A100/H100 cluster | Distributed | IB/RoCE | InfiniBand | Datacenter |
| MacBook M3 | MLX | N/A | N/A | Apple Silicon |
| Intel i5 8th gen | OpenVINO | N/A | N/A | Intel CPU/GPU/NPU |
| Generic Linux | CPU (Lite) | Soft-RoCE | RXE | Any Ethernet |
| Cloud (AWS/GCP) | Distributed | RoCE v2 | ENA/EFA | Elastic Fabric Adapter |
