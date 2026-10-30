# RDMA links and a global GPU federation: research notes

Research from 30 October 2026. The question: can inx connect PCs, laptops and
phones over wired and wireless RDMA, and federate GPUs worldwide (in the spirit of
Matrix homeservers) so people can pool hardware to run private AI? This document
records what is physically possible, what would actually make the ring faster, and
what "private" can honestly mean. Nothing here is implemented yet.

## 1. What RDMA needs

RDMA lets one machine read or write another machine's memory without the remote
CPU and without kernel copies. It needs an RDMA transport on **both** ends.

| Transport | Hardware | Where it works | Notes |
|---|---|---|---|
| InfiniBand | IB NICs and switches | datacenter | ~2 µs app-to-app |
| RoCE v2 | RDMA-capable Ethernet NIC (Mellanox/NVIDIA ConnectX, Broadcom, Intel E810) | Linux and Windows PCs and servers | ~5 µs vs ~50 µs for TCP inside a cluster (NADDOD). Wants a lossless or ECN-tuned network. |
| iWARP | iWARP NICs (Chelsio, Intel) | Linux | RDMA over TCP, so it tolerates loss |
| Soft-RoCE (`rdma_rxe`) | any NIC, done in the kernel | Linux with the module | Same verbs API, but the CPU still does the work. Mainly useful for testing. |
| RDMA over Thunderbolt 5 | Thunderbolt 5 Macs | macOS 26.2+ only | Used by Exo and MLX. Jeff Geerling ran 4 Mac Studios as one 1.5 TB pool (Dec 2025). |
| Wireless RDMA | none | research only | "W-RDMA" (WoWMoM 2022) is a feasibility study. No Wi-Fi chip implements it. |

**Consequences for our devices:**

- **Phones: no RDMA at all.** No RNIC, and Android kernels ship neither `rdma_rxe`
  nor a way for Termux to load kernel modules. Phones stay on TCP over Wi-Fi or
  USB tethering.
- **Laptops: none in practice.** USB4/Thunderbolt networking on Linux
  (`thunderbolt-net`) is plain IP, not RDMA. Only Macs on macOS 26.2+ get
  Thunderbolt RDMA.
- **PCs and the homelab: possible** with RoCE NICs (used 25G ConnectX-4 Lx cards are
  cheap) and a direct cable or a decent switch.

## 2. Would RDMA make the inx ring faster?

The ring is pipeline-parallel. For each decoded token, each hop sends **one
hidden-state row**, then waits for the next stage:

| Model | hidden | bytes per hop per token (f32) |
|---|---|---|
| Qwen3.5-0.8B | 1024 | 4 KB |
| 27B dense | 5120 | 20 KB |

Bandwidth is irrelevant here; **latency per hop** is what matters.

| Link | one-way latency (typical) | 4-hop cost per token |
|---|---|---|
| RoCE / RDMA, wired | ~5 µs | 0.02 ms |
| TCP, wired LAN | ~50 µs | 0.2 ms |
| TCP, Wi-Fi | 1-10 ms, with jitter | 4-40 ms |
| TCP, internet (same country) | 10-40 ms | 40-160 ms |
| TCP, internet (worldwide) | 50-150 ms | 200-600 ms |

A token takes 30-100 ms of compute on our machines. On a wired LAN, TCP already
costs well under 1 % of that, so **RDMA would not change pipeline speed**. RDMA pays
off only with **tensor parallelism**, which synchronises (all-reduce) twice per
layer: 64 layers × 2 × 50 µs ≈ 6.4 ms per token on TCP, against ≈ 0.6 ms on RDMA.
That would be a second distribution mode, PC-to-PC only.

The real costs are **Wi-Fi and internet latency**. The fix for those is fewer round
trips, not a faster transport:

1. **Speculative decoding across the ring.** Draft k tokens on the head (MTP,
   n-gram or context lookup, all of which already exist), then send all k through
   the ring in one pass and verify. One trip yields up to k+1 tokens. This is the
   single biggest win for Wi-Fi and WAN rings.
2. **Latency-aware placement.** Put consecutive layers on nodes that are close
   together. We already split by speed; adding RTT to the probe is the next step.
3. **Batching many users per pass**, so one trip serves many requests (what Petals
   relies on).
4. **f16 activations on the wire.** This halves the bytes. It matters for prefill
   over Wi-Fi, not for decode.

## 3. Worldwide federation: what exists and how fast it is

| System | Model | Speed | Notes |
|---|---|---|---|
| Petals (BigScience / Hugging Face, NeurIPS 2023) | Volunteers serve layer ranges; clients route through a chain | "up to 6 tok/s" Llama 2 70B, 4 tok/s Falcon 180B (single batch) | DHT discovery, fault-tolerant re-routing. Revisited on HN in 2026; latency is still the limit. |
| Exo | Home cluster, auto-discovery | Thunderbolt RDMA on Macs | LAN, not worldwide |
| llama.cpp RPC | Layers split over TCP to `rpc-server` nodes | Slows down as nodes are added (Geerling, Qwen3 235B) | LAN |

Worldwide pipelines work, but they top out at a few tokens per second because
every token pays the sum of the round trips.

## 4. "Private" AI on other people's GPUs: the honest answer

**Running layers of your model on a stranger's machine is not private.** That node
sees the hidden states of your prompt and of every generated token. The ICML 2026
paper *From Prompts to Responses: Dual-Sided Data Leakage and Defense in Split
LLMs* (the PIDI attack) reconstructs both the user's prompt and the model's
responses from those intermediate values. Older inversion attacks already recovered
prompts, and Fisher-information analyses (arXiv 2504.10016) quantify the leak.

What can be private:

| Setting | Private? | How |
|---|---|---|
| Your own devices (PC + laptop + phones) | yes | the current inx ring, plus encryption (see below) |
| Friends or a team who trust each other | as private as that trust | federation between trusted homeservers |
| Strangers' GPUs | **no** for content | only useful for public or non-sensitive work |
| Strangers' GPUs with confidential computing (H100 / Blackwell CC mode, AMD SEV-SNP, Intel TDX) | yes, if remote attestation is verified | hardware TEEs. Not available on consumer GPUs or phones. |
| Cryptographic (MPC, homomorphic encryption) | yes | orders of magnitude too slow for interactive LLMs today |

Keeping the embedding and the last layers plus LM head on your own device makes
reconstruction harder, but it does not prevent it.

**Integrity is a separate problem.** A malicious node can return wrong activations.
Defenses are redundant execution (two nodes run the same stage, compare results),
random spot checks against a trusted node, and reputation.

## 5. A Matrix-style design that fits inx

Matrix works because each person or organisation runs a **homeserver** that owns
its users, and homeservers federate using signed identities and DNS-based
discovery. The same shape fits inx:

- **Homeserver = an `inx` head** that owns your devices (your PC, laptop and phones,
  as today's ring).
- **Identity:** each node gets an ed25519 key. Nodes are addressed as
  `node@your.domain`, discovered through `/.well-known/inx` or a DNS SRV record,
  as Matrix does. This replaces the current shared-token handshake.
- **Trust lists:** a head only borrows stages from homeservers you list (friends or
  team), never from anonymous peers by default. Lending is opt-in per model and per
  time window.
- **Transport:** QUIC (UDP, built-in TLS 1.3, connection migration when a phone
  switches from Wi-Fi to cellular) with NAT hole punching and a relay fallback.
  This is the minimum for links across the internet.
- **Scheduling:** speed **and** RTT probes, layers placed to keep the chain short,
  with speculative multi-token passes over slow links.
- **Accounting (optional):** count tokens served per homeserver so contribution is
  visible.

### Current gap that blocks any internet use

The inx distributed protocol (`crates/infernix-engine/src/dist/proto.rs`)
authenticates with a shared token over **plain TCP**. Activations travel
unencrypted, and the token protects a LAN only. **Do not expose `inx worker` ports
to the internet** until links are encrypted and nodes have key-based identities.

## 6. Recommended order

1. **Speculative multi-token passes through the ring.** Benefits Wi-Fi rings
   (phones) immediately.
2. **Encrypted, key-identified links** (Noise or QUIC/TLS with ed25519 node keys).
   Required before anything leaves the LAN.
3. **RTT-aware layer placement.**
4. **Federation between trusted homeservers** (Matrix-style discovery and trust
   lists).
5. **Optional RDMA transport** (`ibverbs`, RoCE v2) for Linux PCs with RNICs, together
   with a tensor-parallel mode. This is the only case where RDMA helps.
6. **Not planned:** wireless RDMA (no hardware exists), and any "private" claim for
   untrusted nodes without TEE attestation.

## Sources

- Jeff Geerling, *1.5 TB of VRAM on Mac Studio: RDMA over Thunderbolt 5* (2025-12-18); HN thread 46248644 (macOS 26.2 RDMA)
- RoCE Initiative, *Soft-RoCE* white paper
- NADDOD, *Analysis and Application of RoCE Technology* (TCP ~50 µs vs RoCE ~5 µs vs IB ~2 µs)
- Tong et al., *WIP: When RDMA Meets Wireless*, IEEE WoWMoM 2022
- Borzunov et al., *Distributed Inference and Fine-tuning of LLMs over the Internet* (NeurIPS 2023); petals.dev
- ICML 2026 poster 63376, *From Prompts to Responses: Dual-Sided Data Leakage and Defense in Split LLMs*
- arXiv 2504.10016, *Quantifying Privacy Leakage in Split Inference via Fisher-Approximated Shannon Information Analysis*
- Kalia, *There and back again: my journey through RDMA and fast RPCs* (ACM SIGOPS, 2021)
