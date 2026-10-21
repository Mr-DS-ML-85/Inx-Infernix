//! Distributed inference: pipeline (layer) parallelism across machines.
//!
//! Taken from the systems that already work on consumer hardware:
//! - **exo**: peer discovery by LAN broadcast (no coordinator to configure)
//!   and ring memory-weighted partitioning — each node runs a contiguous block
//!   of layers proportional to the memory it offers, so a phone takes a few
//!   layers and a workstation most of them.
//! - **llama.cpp RPC**: a plain TCP server per device (`inx worker`), started
//!   once, that the head drives; but a stage holds its layers and its KV cache,
//!   so one token costs one round trip per stage instead of one per op.
//! - **RDMA**: the `Link` trait is the transport seam. Workers report RDMA
//!   devices (InfiniBand / RoCE / soft-RoCE `rxe`); activations use TCP until a
//!   verbs transport lands. Per token only `hidden` floats cross each link
//!   (8 KB at 2048-dim), so pipeline parallelism is latency-, not
//!   bandwidth-bound — which is where RDMA's microsecond hops pay.
//!
//! Stages run the portable CPU forward (`LlamaModel`), so any OS Rust targets
//! (Linux, macOS, Windows, Android) can join a ring.

pub mod experts;
pub mod expert_peers;
pub mod head;
pub mod node;
pub mod proto;
pub mod worker;
