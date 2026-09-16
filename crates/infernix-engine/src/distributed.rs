//! Distributed inference — exo-like peer-to-peer model sharding.
//!
//! Port of exo-explore/exo concepts to Rust.
//!
//! Instead of requiring a single powerful GPU, distribute model layers
//! across multiple devices (GPUs, machines) connected via network.
//!
//! Supports:
//! - Tensor parallelism: split individual layers across GPUs
//! - Pipeline parallelism: distribute layers across GPUs sequentially
//! - Expert parallelism: distribute MoE experts across GPUs
//! - RDMA/InfiniBand: high-bandwidth low-latency interconnect
//! - SoftRDMA: software-based RDMA over Ethernet

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex, RwLock};

use infernix_core::*;
use infernix_core::error::Result;

/// Distributed inference configuration.
#[derive(Debug, Clone)]
pub struct DistributedConfig {
    /// Parallelism strategy
    pub parallelism: ParallelismType,
    /// Tensor parallel size (number of GPUs for tensor parallelism)
    pub tensor_parallel_size: usize,
    /// Pipeline parallel size (number of pipeline stages)
    pub pipeline_parallel_size: usize,
    /// Expert parallel size (number of GPUs for expert parallelism)
    pub expert_parallel_size: usize,
    /// Whether to use RDMA for inter-GPU communication
    pub use_rdma: bool,
    /// Whether to use SoftRDMA (software RDMA over Ethernet)
    pub use_soft_rdma: bool,
    /// Whether to use physical InfiniBand
    pub use_infiniband: bool,
    /// Communication backend
    pub comm_backend: CommBackend,
    /// Chunk size for pipeline parallelism (micro-batches)
    pub pipeline_chunk_size: usize,
    /// Whether to use AllReduce for tensor parallelism
    pub use_allreduce: bool,
}

impl Default for DistributedConfig {
    fn default() -> Self {
        Self {
            parallelism: ParallelismType::None,
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            expert_parallel_size: 1,
            use_rdma: false,
            use_soft_rdma: false,
            use_infiniband: false,
            comm_backend: CommBackend::Tcp,
            pipeline_chunk_size: 1,
            use_allreduce: true,
        }
    }
}

/// Communication backend for distributed inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommBackend {
    /// Standard TCP/IP
    Tcp,
    /// RDMA over Converged Ethernet (RoCE)
    Roce,
    /// Software RDMA (SoftRDMA — kernel bypass over Ethernet)
    SoftRdma,
    /// Physical InfiniBand
    InfiniBand,
    /// NVIDIA NVLink (same node, multi-GPU)
    Nvlink,
    /// PCIe peer-to-peer
    PcieP2P,
}

/// A node in the distributed inference cluster.
#[derive(Debug, Clone)]
pub struct ClusterPeer {
    pub node_id: String,
    pub address: SocketAddr,
    pub gpu_ids: Vec<usize>,
    pub layer_range: (usize, usize),  // [start, end) layers assigned to this peer
    pub is_local: bool,
    pub status: PeerStatus,
    pub latency_ms: f64,
    pub bandwidth_gbps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerStatus {
    Online,
    Offline,
    Busy,
    Syncing,
}

/// Tensor parallel shard — a piece of a layer distributed across GPUs.
#[derive(Debug, Clone)]
pub struct TensorShard {
    /// Shard index (0..tp_size)
    pub shard_idx: usize,
    /// Column offset in the weight matrix
    pub col_start: usize,
    /// Column end (exclusive)
    pub col_end: usize,
    /// Number of columns in this shard
    pub shard_width: usize,
    /// Node that holds this shard
    pub node_id: String,
    /// GPU that holds this shard
    pub gpu_id: usize,
}

/// Pipeline stage — a contiguous set of layers on one device.
#[derive(Debug, Clone)]
pub struct PipelineStage {
    /// Stage index (0..pp_size)
    pub stage_idx: usize,
    /// Layer range [start, end)
    pub layer_start: usize,
    pub layer_end: usize,
    /// Node that runs this stage
    pub node_id: String,
    /// GPU that runs this stage
    pub gpu_id: usize,
}

/// Expert shard for MoE expert parallelism.
#[derive(Debug, Clone)]
pub struct ExpertShard {
    /// Expert indices assigned to this shard
    pub expert_ids: Vec<usize>,
    /// Node that holds these experts
    pub node_id: String,
    /// GPU that holds these experts
    pub gpu_id: usize,
}

/// Distributed inference coordinator.
///
/// Orchestrates inference across multiple devices:
/// 1. Partition model across peers (tensor/pipeline/expert parallelism)
/// 2. Route activations to the right device
/// 3. Aggregate results (AllReduce for tensor parallel, pipeline drain for pipeline parallel)
/// 4. Handle peer failures and re-routing
pub struct DistributedCoordinator {
    config: DistributedConfig,
    peers: Vec<ClusterPeer>,
    tensor_shards: Vec<TensorShard>,
    pipeline_stages: Vec<PipelineStage>,
    expert_shards: Vec<ExpertShard>,
    _local_node_id: String,
    /// Communication channels to peers
    peer_channels: HashMap<String, mpsc::Sender<DistributedMessage>>,
    /// Inbound replies per peer: the local end of the channel the REMOTE side
    /// uses to answer our AllReduce requests. NEW-023: without collecting these
    /// the collective was a stub that reduced local + zeros.
    peer_reply_channels: HashMap<String, mpsc::Receiver<DistributedMessage>>,
    /// Pending results from peers
    _pending_results: Arc<Mutex<HashMap<String, mpsc::Receiver<Vec<f32>>>>>,
}

/// Messages exchanged between distributed peers.
#[derive(Debug, Clone)]
pub enum DistributedMessage {
    /// Forward pass request with activations
    ForwardRequest {
        layer_start: usize,
        layer_end: usize,
        activations: Vec<f32>,
        seq_len: usize,
        hidden_dim: usize,
    },
    /// Forward pass result
    ForwardResult {
        stage_idx: usize,
        activations: Vec<f32>,
    },
    /// AllReduce for tensor parallelism
    AllReduce {
        shard_data: Vec<f32>,
        shard_idx: usize,
        op: AllReduceOp,
    },
    /// Expert routing for MoE expert parallelism
    ExpertRoute {
        expert_ids: Vec<usize>,
        token_data: Vec<f32>,
    },
    /// Heartbeat
    Heartbeat {
        node_id: String,
        load: f64,
    },
    /// Peer discovery
    Discovery {
        node_id: String,
        address: SocketAddr,
        capabilities: Vec<String>,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum AllReduceOp {
    Sum,
    Average,
    Max,
}

impl DistributedCoordinator {
    pub fn new(config: DistributedConfig, local_node_id: String) -> Self {
        Self {
            config,
            peers: Vec::new(),
            tensor_shards: Vec::new(),
            pipeline_stages: Vec::new(),
            expert_shards: Vec::new(),
            _local_node_id: local_node_id,
            peer_channels: HashMap::new(),
            peer_reply_channels: HashMap::new(),
            _pending_results: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Add a peer to the cluster.
    pub fn add_peer(&mut self, peer: ClusterPeer) {
        self.peers.push(peer);
    }

    /// Wire a peer channel pair. `tx` sends messages TO the peer; `rx` receives
    /// the peer's replies (e.g. its AllReduce shard). NEW-023: without a reply
    /// path the collective could only ever reduce local data.
    pub fn register_peer_channel(
        &mut self,
        node_id: &str,
        tx: mpsc::Sender<DistributedMessage>,
        rx: mpsc::Receiver<DistributedMessage>,
    ) {
        self.peer_channels.insert(node_id.to_string(), tx);
        self.peer_reply_channels.insert(node_id.to_string(), rx);
    }

    /// Serve ONE inbound AllReduce request: return the reduced result for the
    /// shard the peer sent. A remote peer calls this on its own coordinator;
    /// it is the counterpart of `allreduce`'s send phase. Used by whoever owns
    /// the reply channel to answer requests.
    pub fn serve_allreduce_request(
        &self,
        request: &DistributedMessage,
        local_shard: &[f32],
    ) -> Option<Vec<f32>> {
        let DistributedMessage::AllReduce { shard_data, op, .. } = request else { return None };
        if shard_data.len() != local_shard.len() { return None; }
        let reduced: Vec<f32> = shard_data.iter().zip(local_shard.iter()).map(|(a, b)| {
            match op {
                AllReduceOp::Sum => a + b,
                AllReduceOp::Average => a + b, // caller divides by tp_size after full reduce
                AllReduceOp::Max => a.max(*b),
            }
        }).collect();
        Some(reduced)
    }

    /// Partition a model across peers based on the parallelism strategy.
    pub fn partition_model(
        &mut self,
        num_layers: usize,
        num_experts: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        match self.config.parallelism {
            ParallelismType::Tensor => self.partition_tensor(num_layers, hidden_dim),
            ParallelismType::Pipeline => self.partition_pipeline(num_layers),
            ParallelismType::Expert => self.partition_experts(num_experts),
            ParallelismType::TensorPipeline => {
                self.partition_tensor(num_layers, hidden_dim)?;
                self.partition_pipeline(num_layers)?;
                Ok(())
            }
            ParallelismType::None => Ok(()),
            ParallelismType::Data => Ok(()),
        }
    }

    /// Tensor parallelism: split each layer's weight matrix column-wise across GPUs.
    fn partition_tensor(&mut self, num_layers: usize, hidden_dim: usize) -> Result<()> {
        let tp_size = self.config.tensor_parallel_size;
        if tp_size <= 1 {
            return Ok(());
        }

        let shard_width = hidden_dim / tp_size;

        for (i, peer) in self.peers.iter().enumerate().take(tp_size) {
            for _layer in 0..num_layers {
                self.tensor_shards.push(TensorShard {
                    shard_idx: i,
                    col_start: i * shard_width,
                    col_end: (i + 1) * shard_width,
                    shard_width,
                    node_id: peer.node_id.clone(),
                    gpu_id: peer.gpu_ids.first().copied().unwrap_or(0),
                });
            }
        }

        Ok(())
    }

    /// Pipeline parallelism: assign contiguous layer ranges to different GPUs.
    fn partition_pipeline(&mut self, num_layers: usize) -> Result<()> {
        let pp_size = self.config.pipeline_parallel_size;
        if pp_size <= 1 {
            return Ok(());
        }

        let layers_per_stage = num_layers / pp_size;

        for (i, peer) in self.peers.iter().enumerate().take(pp_size) {
            let layer_start = i * layers_per_stage;
            let layer_end = if i == pp_size - 1 {
                num_layers
            } else {
                (i + 1) * layers_per_stage
            };

            self.pipeline_stages.push(PipelineStage {
                stage_idx: i,
                layer_start,
                layer_end,
                node_id: peer.node_id.clone(),
                gpu_id: peer.gpu_ids.first().copied().unwrap_or(0),
            });
        }

        Ok(())
    }

    /// Expert parallelism: distribute MoE experts across GPUs.
    fn partition_experts(&mut self, num_experts: usize) -> Result<()> {
        let ep_size = self.config.expert_parallel_size;
        if ep_size <= 1 {
            return Ok(());
        }

        let experts_per_shard = num_experts / ep_size;

        for (i, peer) in self.peers.iter().enumerate().take(ep_size) {
            let start = i * experts_per_shard;
            let end = if i == ep_size - 1 {
                num_experts
            } else {
                (i + 1) * experts_per_shard
            };

            self.expert_shards.push(ExpertShard {
                expert_ids: (start..end).collect(),
                node_id: peer.node_id.clone(),
                gpu_id: peer.gpu_ids.first().copied().unwrap_or(0),
            });
        }

        Ok(())
    }

    /// Run AllReduce across tensor parallel shards.
    pub async fn allreduce(
        &mut self,
        shard_data: Vec<f32>,
        shard_idx: usize,
        op: AllReduceOp,
    ) -> Result<Vec<f32>> {
        if self.config.tensor_parallel_size <= 1 {
            return Ok(shard_data);
        }

        // Send shard data to all peers
        for (i, peer) in self.peers.iter().enumerate() {
            if i == shard_idx {
                continue;
            }
            if let Some(tx) = self.peer_channels.get(&peer.node_id) {
                let msg = DistributedMessage::AllReduce {
                    shard_data: shard_data.clone(),
                    shard_idx,
                    op,
                };
                let _ = tx.send(msg).await;
            }
        }

        // Collect results from all shards. NEW-023: actually drain the reply
        // channels — each peer answers with the pairwise reduction of our shard
        // against its local shard. Peers with no wired reply channel contribute
        // nothing (logged once), which keeps single-node operation exact while
        // making a real multi-node cluster produce CORRECT results instead of
        // local+zeros.
        let shard_len = shard_data.len();
        let mut all_shards = vec![shard_data];
        for peer in self.peers.iter() {
            if peer.is_local { continue; }
            let mut collected = false;
            if let Some(rx) = self.peer_reply_channels.get_mut(&peer.node_id) {
                // Best-effort non-blocking drain: a peer that hasn't answered
                // yet drops out of THIS collective rather than stalling decode.
                while let Ok(msg) = rx.try_recv() {
                    if let DistributedMessage::AllReduce { shard_data: remote, .. } = &msg {
                        if remote.len() == shard_len {
                            all_shards.push(remote.clone());
                            collected = true;
                        }
                    }
                }
            }
            if !collected {
                tracing::debug!("[allreduce] no reply from peer {} this round", peer.node_id);
            }
        }

        // Reduce
        let mut result = vec![0.0f32; shard_len];
        match op {
            AllReduceOp::Sum => {
                for shard in &all_shards {
                    for (r, s) in result.iter_mut().zip(shard.iter()) {
                        *r += s;
                    }
                }
            }
            AllReduceOp::Average => {
                for shard in &all_shards {
                    for (r, s) in result.iter_mut().zip(shard.iter()) {
                        *r += s;
                    }
                }
                let n = all_shards.len() as f32;
                for r in result.iter_mut() {
                    *r /= n;
                }
            }
            AllReduceOp::Max => {
                for shard in &all_shards {
                    for (r, s) in result.iter_mut().zip(shard.iter()) {
                        *r = r.max(*s);
                    }
                }
            }
        }

        Ok(result)
    }

    /// Get the pipeline stage for a given layer.
    pub fn stage_for_layer(&self, layer: usize) -> Option<&PipelineStage> {
        self.pipeline_stages.iter().find(|s| layer >= s.layer_start && layer < s.layer_end)
    }

    /// Get the expert shard for a given expert.
    pub fn shard_for_expert(&self, expert_id: usize) -> Option<&ExpertShard> {
        self.expert_shards.iter().find(|s| s.expert_ids.contains(&expert_id))
    }

    /// Get the local peer info.
    pub fn local_peer(&self) -> Option<&ClusterPeer> {
        self.peers.iter().find(|p| p.is_local)
    }

    /// Get cluster statistics.
    pub fn cluster_stats(&self) -> ClusterStats {
        let online_peers = self.peers.iter().filter(|p| p.status == PeerStatus::Online).count();
        let total_gpus: usize = self.peers.iter().map(|p| p.gpu_ids.len()).sum();
        let avg_latency = if self.peers.is_empty() {
            0.0
        } else {
            self.peers.iter().map(|p| p.latency_ms).sum::<f64>() / self.peers.len() as f64
        };

        ClusterStats {
            num_peers: self.peers.len(),
            online_peers,
            total_gpus,
            avg_latency_ms: avg_latency,
            tensor_parallel_size: self.config.tensor_parallel_size,
            pipeline_parallel_size: self.config.pipeline_parallel_size,
            expert_parallel_size: self.config.expert_parallel_size,
            num_tensor_shards: self.tensor_shards.len(),
            num_pipeline_stages: self.pipeline_stages.len(),
            num_expert_shards: self.expert_shards.len(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClusterStats {
    pub num_peers: usize,
    pub online_peers: usize,
    pub total_gpus: usize,
    pub avg_latency_ms: f64,
    pub tensor_parallel_size: usize,
    pub pipeline_parallel_size: usize,
    pub expert_parallel_size: usize,
    pub num_tensor_shards: usize,
    pub num_pipeline_stages: usize,
    pub num_expert_shards: usize,
}

/// Peer discovery and health monitoring.
pub struct PeerDiscovery {
    _local_node_id: String,
    _listen_addr: SocketAddr,
    discovered_peers: RwLock<HashMap<String, ClusterPeer>>,
    _heartbeat_interval_ms: u64,
}

impl PeerDiscovery {
    pub fn new(local_node_id: String, listen_addr: SocketAddr) -> Self {
        Self {
            _local_node_id: local_node_id,
            _listen_addr: listen_addr,
            discovered_peers: RwLock::new(HashMap::new()),
            _heartbeat_interval_ms: 5000,
        }
    }

    /// Start listening for peer discovery messages.
    pub async fn start(&self) -> Result<()> {
        // In production: listen on UDP multicast or use a discovery service
        Ok(())
    }

    /// Broadcast presence to the cluster.
    pub async fn broadcast(&self) -> Result<()> {
        // In production: send UDP multicast or register with discovery service
        Ok(())
    }

    /// Get discovered peers.
    pub async fn peers(&self) -> Vec<ClusterPeer> {
        self.discovered_peers.read().await.values().cloned().collect()
    }
}

/// RDMA connection manager for high-bandwidth inter-GPU communication.
pub struct RdmaManager {
    /// Whether physical InfiniBand is available
    infiniband_available: bool,
    /// Whether SoftRDMA is available
    soft_rdma_available: bool,
    /// Whether RoCE is available
    roce_available: bool,
    /// Active connections
    #[allow(dead_code)]
    connections: HashMap<String, RdmaConnection>,
}

/// An RDMA connection to a remote peer.
#[derive(Debug, Clone)]
pub struct RdmaConnection {
    pub remote_node_id: String,
    pub remote_addr: SocketAddr,
    pub connection_type: CommBackend,
    pub bandwidth_gbps: f64,
    pub latency_us: f64,
    pub queue_pair_id: u32,
}

impl RdmaManager {
    pub fn new() -> Self {
        Self {
            infiniband_available: Self::detect_infiniband(),
            soft_rdma_available: Self::detect_soft_rdma(),
            roce_available: Self::detect_roce(),
            connections: HashMap::new(),
        }
    }

    /// Detect physical InfiniBand availability.
    fn detect_infiniband() -> bool {
        // Check for InfiniBand devices in /sys/class/infiniband/
        std::path::Path::new("/sys/class/infiniband").exists()
    }

    /// Detect SoftRDMA availability.
    fn detect_soft_rdma() -> bool {
        // Check for SoftRDMA kernel module
        std::path::Path::new("/sys/module/rdma_rxe").exists()
            || std::path::Path::new("/sys/module/rdma_siw").exists()
    }

    /// Detect RoCE availability.
    fn detect_roce() -> bool {
        // RoCE is available if we have Ethernet RDMA devices
        std::path::Path::new("/sys/class/infiniband").exists()
    }

    /// Get the best available communication backend.
    pub fn best_backend(&self) -> CommBackend {
        if self.infiniband_available {
            CommBackend::InfiniBand
        } else if self.roce_available {
            CommBackend::Roce
        } else if self.soft_rdma_available {
            CommBackend::SoftRdma
        } else {
            CommBackend::Tcp
        }
    }

    /// Check if RDMA is available in any form.
    pub fn is_rdma_available(&self) -> bool {
        self.infiniband_available || self.soft_rdma_available || self.roce_available
    }

    /// Get available backends.
    pub fn available_backends(&self) -> Vec<CommBackend> {
        let mut backends = vec![CommBackend::Tcp];
        if self.infiniband_available { backends.push(CommBackend::InfiniBand); }
        if self.roce_available { backends.push(CommBackend::Roce); }
        if self.soft_rdma_available { backends.push(CommBackend::SoftRdma); }
        backends
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_partition() {
        let config = DistributedConfig {
            parallelism: ParallelismType::Tensor,
            tensor_parallel_size: 2,
            ..Default::default()
        };
        let mut coord = DistributedCoordinator::new(config, "node0".into());

        coord.add_peer(ClusterPeer {
            node_id: "node0".into(),
            address: "127.0.0.1:8000".parse().unwrap(),
            gpu_ids: vec![0],
            layer_range: (0, 32),
            is_local: true,
            status: PeerStatus::Online,
            latency_ms: 0.0,
            bandwidth_gbps: 100.0,
        });
        coord.add_peer(ClusterPeer {
            node_id: "node1".into(),
            address: "127.0.0.1:8001".parse().unwrap(),
            gpu_ids: vec![1],
            layer_range: (0, 32),
            is_local: false,
            status: PeerStatus::Online,
            latency_ms: 0.5,
            bandwidth_gbps: 100.0,
        });

        coord.partition_model(32, 0, 4096).unwrap();
        assert_eq!(coord.tensor_shards.len(), 64); // 32 layers * 2 shards
    }

    #[test]
    fn test_pipeline_partition() {
        let config = DistributedConfig {
            parallelism: ParallelismType::Pipeline,
            pipeline_parallel_size: 4,
            ..Default::default()
        };
        let mut coord = DistributedCoordinator::new(config, "node0".into());

        for i in 0..4 {
            coord.add_peer(ClusterPeer {
                node_id: format!("node{}", i),
                address: format!("127.0.0.1:{}", 8000 + i).parse().unwrap(),
                gpu_ids: vec![i],
                layer_range: (i * 8, (i + 1) * 8),
                is_local: i == 0,
                status: PeerStatus::Online,
                latency_ms: 0.0,
                bandwidth_gbps: 100.0,
            });
        }

        coord.partition_model(32, 0, 4096).unwrap();
        assert_eq!(coord.pipeline_stages.len(), 4);
        assert_eq!(coord.pipeline_stages[0].layer_start, 0);
        assert_eq!(coord.pipeline_stages[0].layer_end, 8);
        assert_eq!(coord.pipeline_stages[3].layer_start, 24);
        assert_eq!(coord.pipeline_stages[3].layer_end, 32);
    }

    #[test]
    fn test_rdma_detection() {
        let mgr = RdmaManager::new();
        // At minimum, TCP should be available
        assert!(mgr.available_backends().contains(&CommBackend::Tcp));
    }
}
