[← README](../README.md)

# Distributed inference

## 🌐 Distributed inference (any OS: Linux, macOS, Windows, Android)

Two ways to pool machines, both driven by `inx worker` nodes that keep their own copy of
the GGUF and a shared `--dist-token` (or `INX_DIST_TOKEN`):

```bash
# every other device
inx worker --dist-token SECRET            # 0.0.0.0:50052, announces itself on the LAN
```

**1. MoE across machines — expert parallelism (`--expert-peers`).** For models like
Ornith-35B, or a MoE larger than the head's RAM: the CUDA head keeps the trunk
(attention, DeltaNet, router, shared experts) and its VRAM hot-expert cache with every
usual flag; each worker holds a memory-weighted share of every MoE layer's routed experts,
still quantized. A miss on a remote expert sends the 8 KB activation and gets the 8 KB
weighted result back, while the head computes its own misses (Expert Deferral, implied).

```bash
inx serve Ornith-1.5-35B-Q4_K_M.gguf --gpu-expert --kv-type int4 -c 131072 \
    --expert-peers 192.168.1.20:50052,192.168.1.21:50052 --dist-token SECRET
```

Measured on one machine (head + a local worker holding experts 128..255 of every layer,
9.75 GB): 13.8 tok/s against 13.3 single-node with the same flags, and the same reasoning
for the first ~70 greedy tokens before a summation-order difference flips a near-tie. Over
a real network each MoE layer adds one round trip per token for layers whose misses land
remotely, so wired Ethernet matters. Prefill still reads every expert through the head's
memory map.

**2. Dense and hybrid models — pipeline parallelism (`--peers` / `--discover`).**
exo-style ring: one hidden row per token crosses each hop. `run` (one-shot or chat REPL),
`serve` (the OpenAI API, streaming and tool calls) and `bench` all drive it:

```bash
inx run   model.gguf --peers 192.168.1.20:50052,192.168.1.21:50052 --dist-token SECRET
inx serve model.gguf --discover 3 --dist-token SECRET --port 8080   # find workers by UDP broadcast
inx bench model.gguf --peers 192.168.1.20:50052 --dist-token SECRET -p 128 -n 64
```

- **LAN only for now.** Workers authenticate with the shared token over plain TCP;
  activations are not encrypted, so never expose a worker port to the internet. RDMA,
  Wi-Fi/WAN latency, Matrix-style federation and what "private" can mean on other
  people's hardware: [docs/FEDERATION_RDMA.md](FEDERATION_RDMA.md).
- **Layers by speed, capped by memory.** Every node measures its quantized-GEMV
  throughput at start (~0.1 s, past the CPU cache) and the ring hands out layers in
  proportion to it, each node capped at what its memory holds (`--dist-mem-gb` to set
  the offer). A phone gets a few layers instead of an equal share. `INX_DIST_SPLIT=memory`
  restores the plain memory split.
- **Prefix reuse across turns and requests**, hybrid models included: the head and every
  worker snapshot their DeltaNet state at the conversation boundary (protocol v2), so a
  follow-up turn prefills only the new message (2-node ring, Qwen3.5-0.8B: 139 of 180
  prompt tokens reused; a repeated 728-token tool prompt 3.0 s → 0.66 s).
- **No silent stalls.** The head's links time out (`--dist-timeout-s`, default 180) and
  a lost worker is reconnected with backoff and the history replayed.
- Stages keep their weights in GGUF block form. Measured: 2-node ring on one host,
  Qwen3.5-0.8B Q4_0: pp128 307 tok/s, tg 43.6 tok/s.

**Design notes.** From exo: coordinator-free LAN discovery and memory-weighted
partitioning (`--dist-mem-gb`; MemAvailable on Linux/Android, `sysctl` on macOS, CIM on
Windows). From llama.cpp RPC: a plain TCP worker per device — but stateful (its layers or
experts stay resident), so a token is one round trip per stage/layer, not per op; plus an
authenticated handshake and a model-fingerprint check, which upstream RPC lacks. RDMA: the
transport is a trait (`dist::proto::Link`) and workers report InfiniBand / RoCE / soft-RoCE
devices; activations use TCP with Nagle off until a verbs transport lands.

**Not yet**: GPU pipeline stages (workers run on the CPU), an RDMA transport, and
throughput numbers from real phones / homelab boxes over Wi-Fi.
