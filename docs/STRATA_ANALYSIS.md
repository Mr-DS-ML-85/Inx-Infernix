# Strata: how it runs a 125B MoE on 12 GB, and what inx takes from it

Source: `research/inference-engines/Strata` (engine 0.1.41; C++/CUDA, parts of
ggml). Read: `src/prefill/prefill.cpp`, `include/strata/core/verify.hpp`,
`src/core/verify.cpp`, `include/strata/kernels/cpu/pool.hpp`, `docs/DETAILS.md`,
`docs/HOW_IT_WORKS.md`. Model: Qwen3.8-Flash-Next, 125B + 51B n-gram table,
6B active, 512 experts/layer, top-10, 48 layers. Measured by Strata on an RTX
5070 12 GB + 64 GB DDR5: 53-94 tok/s decode, 1,620-2,650 tok/s prompt (32K).

## 1. Prompt reading (prefill)

| Mechanism (prefill.cpp) | Detail | inx 2026-10-13 |
|---|---|---|
| Stream only NON-resident experts | `stream_all`: every non-resident expert of every layer, in (layer, id) order; resident ones read from the cache slot in place | window streams all 256, resident or not |
| One continuous ring across layers | entry k -> slot k % ring; a copy is issued once slot k-ring's `used` event is recorded, so copies run ahead through the next layers' attention | per-layer double buffer |
| Ring sized in BYTES, borrowed from the cache | 384 slots of a 1.38 MB Q2_0 blob (506 MiB) pinned; 96 when much is unpinned; 1024 for fused kernels; chunk picked so the ring stays full | fixed 2 x n_expert slots |
| Issuer thread + Stager threads | issuer issues copies so the launching thread never blocks; stagers host-copy unpinned blobs into pinned staging; sleep (not spin) on Linux | one prefetch thread, per-expert submit |
| Batched expert compute as copies land | experts in id order, batches of <= ring/3 streamed experts; wait only on the batch's last `copied` event; release slots right after | whole layer waits for its copies |
| Chunk >= 1024 streams, smaller chunks stage after routing | `stream_all_min()` = 1024 | streaming for m > 8 |
| CPU share (chunks < 1024 tokens, on by default) | candidates: non-resident, routed to <= MAXT tokens, pinned/stable blob; take `share * n_nonresident` lightest; share = g/(c+g) from CUDA-event GPU ms per streamed expert and CPU ms per expert (EMA a=0.25, clamp 0.05-0.9); a gate alternates shared / unshared layers and keeps sharing only while it is cheaper per expert | written (pairs, wall-clock), not built |

## 2. Decode and speculative verify (verify.hpp)

- One VERIFY WINDOW: T tokens (last accepted + drafts) through all 48 layers
  in ONE captured CUDA graph; dense weights read once for all T.
- Routed experts: VRAM-resident ones on the GPU; the UNION of the T tokens'
  misses on the CPU pool, in parallel (cost 1.75x one token's misses at T=2,
  2.4x at T=3, 3.05x at T=4). No speculative PCIe promotion.
- GDN (recurrent) state is NOT touched by the window; `commit(n_keep)` replays
  the accepted tokens from stored inputs. No snapshot copies.
- Bit-exact: each row's arithmetic is the single-token kernel's.
- MTP drafts up to 3 (2.4-3.2 accepted/pass); prompt lookup drafts up to 5
  where measured to pay.
- The SAME window serves batched requests ("batch window"): S slots, one token
  each, own GDN/KV state per slot.

inx: `--mtp-shared` has the GPU-hits/CPU-misses split, but the verify is not
one graph, snapshots GDN state, and the drafter chained the pre-norm hidden
(fixed in the working tree: chain the post-shared-head-norm `t_h_nextn`, as in
llama.cpp graph_mtp).

## 3. CPU expert pool (pool.hpp)

Flat batch per layer (a layer is a barrier), one fetch_add claim per worker,
epoch-tagged 64-bit claims so a late-waking worker cannot run a job from the
next batch; workers pinned to physical cores (P-cores on hybrid CPUs); the
layer's activation quantized ONCE and shared by all jobs.

## 4. Port order for inx (Ornith-1.5-35B, RTX 4060 8 GB, 30 GB RAM)

1. Prefill ring: stream non-resident experts only, continuous ring across
   layers, byte budget borrowed from the pool, batched compute per landed copy.
2. CPU share with Strata's g/(c+g) and the shared/unshared gate.
3. Verify window: GPU hits + CPU-miss union, no PCIe promotion; GDN commit by
   replay; MTP depth 3 with the chaining fix.
4. Batch window = verify window over slots (serve `--parallel`).
