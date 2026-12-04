//! Routed-MoE prefill over offloaded experts — Strata's design
//! (`research/inference-engines/Strata/src/prefill/prefill.cpp`, see
//! docs/STRATA_ANALYSIS.md), shared by every MoE model whose experts live in
//! host RAM behind the VRAM expert cache (`--gpu-expert`): the qwen35 chunker
//! and the generic chunker both call [`LlamaGpuModel::moe_prefill_routed`].
//!
//! * A RING of pool slots (a byte budget borrowed from the expert cache) holds
//!   streamed experts. Only NON-resident experts stream; resident ones are
//!   read from their cache slot in place, and the decode-hot cache survives
//!   a long prompt.
//! * Chunks of `stream_min` tokens or more stream every non-resident expert of
//!   every layer in (layer, expert) order, one continuous ring: entry k lands
//!   in slot k % n and is issued once entry k-n has been consumed, so the copy
//!   thread runs ahead through the next layers' attention. Smaller chunks
//!   route first and stage only the GPU's routed experts.
//! * A layer's experts compute in id-ordered batches of at most n/3 streamed
//!   experts: each batch waits only for its own last copy and gives its slots
//!   back as soon as it is queued.
//! * CPU share (staged chunks only): the non-resident experts few tokens
//!   route to are computed on the host from RAM while the GPU runs the rest.
//!   share = g / (c + g) from measured GPU ms per streamed expert and CPU ms
//!   per expert (EMA 0.25, 0.05..0.9); a gate alternates shared and unshared
//!   layers and keeps sharing only while it is the cheaper arm per expert.

#![cfg(feature = "cuda")]

use super::*;

/// One streamed expert: its id and the host slabs it comes from.
#[derive(Clone, Copy)]
struct RingEntry {
    e: usize,
    g: *const HostQWeight3D,
    u: *const HostQWeight3D,
    d: *const HostQWeight3D,
}

/// Per-chunk ring state.
pub(crate) struct MoeRing {
    pub base: usize,
    pub n: usize,
    entries: Vec<RingEntry>,
    seqs: Vec<u64>,
    /// [k0, k1) entry range per layer (stream-all mode).
    layer_range: std::collections::HashMap<usize, (usize, usize)>,
    issued: usize,
    consumed: usize,
    pub stream_all: bool,
    pub share_on: bool,
    /// Verify window (Strata `Verifier`): every non-resident routed expert
    /// runs on the host, none is copied; resident ones run on the GPU.
    pub cpu_all_misses: bool,
    // host scratch for the CPU share
    norm_h: Vec<f32>,
    w_h: Vec<f32>,
    ids_h: Vec<i32>,
    ids_cpu: Vec<i32>,
    acc_h: Vec<f32>,
    acc_dev: Option<CudaSlice<f32>>,
    pub gs: MoeGroupScratch,
    /// Device grouping tables (expert -> slot, expert -> batch, batch tiles).
    dev_tabs: Option<(CudaSlice<i32>, CudaSlice<i32>, CudaSlice<i32>)>,
}

/// Measured state of the CPU share, kept across chunks and prompts.
pub(crate) struct ShareState {
    c_ms: f64,
    g_ms: f64,
    now: f64,
    eligible: u64,
    wall: [(f64, u64); 2],   // (sum ms per non-resident expert, layers) for [unshared, shared]
    gate: bool,
}

impl Default for ShareState {
    fn default() -> Self { Self { c_ms: 0.0, g_ms: 0.0, now: 0.3, eligible: 0, wall: [(0.0, 0); 2], gate: true } }
}

/// Chunk size from which every non-resident expert streams (Strata: 1024).
pub(crate) fn stream_all_min() -> usize {
    std::env::var("INFERNIX_PREFILL_STREAM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024)
}

/// Ring budget in bytes (`--prefill-ring-mb`, default 512 MiB — Strata's
/// 384 Q2_0 slots).
fn ring_bytes() -> usize {
    std::env::var("INFERNIX_PREFILL_RING_MB").ok().and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(512) << 20
}

impl MoeRing {
    /// State for a speculative verify window: no ring slots, and the CPU/GPU
    /// split ENABLED.
    ///
    /// It used to force `cpu_all_misses: true` — Strata's verify, GPU hits plus
    /// the CPU's union of misses. That is right for a model whose experts are
    /// resident (Ornith: the GPU reads the slab once and the extra draft rows
    /// amortise, so a 4-row verify costs 1.06x a plain step) and wrong for a
    /// host-offloaded one, where each draft row is a different token at a
    /// different position and so a DIFFERENT expert set: the CPU GEMV runs a
    /// full expert chain per row, 4 rows = 4x the host work, while the GPU sits
    /// at 25% utilisation. Measured on qwen4exp that made a 4-row verify cost
    /// 2.65x a plain step and speculation a 0.55x loss. With the split on, the
    /// idle GPU takes its share and the host stops being the wall.
    pub(crate) fn verify_window() -> Self {
        MoeRing {
            base: 0, n: 1, entries: Vec::new(), seqs: Vec::new(),
            layer_range: std::collections::HashMap::new(), issued: 0, consumed: 0,
            stream_all: false, share_on: true, cpu_all_misses: false,
            norm_h: Vec::new(), w_h: Vec::new(), ids_h: Vec::new(), ids_cpu: Vec::new(),
            acc_h: Vec::new(), acc_dev: None, gs: MoeGroupScratch::default(), dev_tabs: None,
        }
    }
}

impl GpuExpertCache {
    /// Reserve a ring for a prefill chunk: `MoeRing::n` slots at the top of
    /// the pool (byte budget, at most half the pool, at least 8). None when
    /// the pool cannot spare it or there is no copy thread.
    pub(crate) fn ring_begin(&mut self, stream_all: bool, share_on: bool) -> Option<MoeRing> {
        let bundle = self.g_stride + self.u_stride + self.d_stride;
        let want = (ring_bytes() / bundle.max(1)).clamp(8, (self.n_slots / 2).max(8));
        let base = self.window_begin_n(want)?;
        Some(MoeRing {
            base, n: self.n_slots - base, entries: Vec::new(), seqs: Vec::new(),
            layer_range: std::collections::HashMap::new(), issued: 0, consumed: 0,
            stream_all, share_on, cpu_all_misses: false,
            norm_h: Vec::new(), w_h: Vec::new(), ids_h: Vec::new(), ids_cpu: Vec::new(),
            acc_h: Vec::new(), acc_dev: None, gs: MoeGroupScratch::default(), dev_tabs: None,
        })
    }

    pub(crate) fn ring_end(&mut self, _ring: MoeRing) { self.window_end(); }

    fn is_resident(&self, g: &HostQWeight3D, e: usize) -> Option<i32> {
        self.resident.get(&(g.data.as_ptr() as usize, e as u32)).copied()
    }

    /// Queue every non-resident expert of `layers` (stream-all mode).
    pub(crate) fn ring_plan_all(&mut self, ring: &mut MoeRing,
                                layers: &[(usize, ExpertSlabs<'_>, usize)]) {
        for &(il, sl, n_expert) in layers {
            let k0 = ring.entries.len();
            for e in 0..n_expert {
                if self.is_resident(sl.gate, e).is_some() { continue; }
                ring.entries.push(RingEntry { e, g: sl.gate, u: sl.up, d: sl.down });
            }
            ring.layer_range.insert(il, (k0, ring.entries.len()));
        }
    }

    /// Issue copies until `limit` entries are in flight or done.
    fn ring_issue_until(&mut self, ctx: &CudaContextWrapper, ring: &mut MoeRing, limit: usize) -> Result<()> {
        let limit = limit.min(ring.entries.len());
        let be = |e: cudarc::driver::DriverError| InfernixError::BackendError(format!("prefill ring: {e}"));
        let (gbase, ubase, dbase) = {
            use cudarc::driver::DevicePtr;
            let st = &ctx.stream;
            (self.gate.buf.device_ptr(st).0, self.up.buf.device_ptr(st).0, self.down.buf.device_ptr(st).0)
        };
        if ring.issued >= limit { return Ok(()); }
        // One event for every copy issued now: it covers everything queued on
        // the compute stream so far, including the batch that last read
        // these slots.
        let after = std::sync::Arc::new(ctx.stream.record_event(None).map_err(be)?);
        while ring.issued < limit {
            let en = ring.entries[ring.issued];
            let (g, u, d) = unsafe { (&*en.g, &*en.u, &*en.d) };
            let (gl, ul, dl) = (g.expert_stride as usize, u.expert_stride as usize, d.expert_stride as usize);
            if gl > self.g_stride || ul > self.u_stride || dl > self.d_stride {
                return Err(InfernixError::BackendError("prefill ring: expert stride exceeds pool pitch".into()));
            }
            let slot = (ring.base + ring.issued % ring.n) as u64;
            let parts = [
                (g.data[en.e * gl..].as_ptr() as usize, gl, gbase + slot * self.g_stride as u64),
                (u.data[en.e * ul..].as_ptr() as usize, ul, ubase + slot * self.u_stride as u64),
                (d.data[en.e * dl..].as_ptr() as usize, dl, dbase + slot * self.d_stride as u64),
            ];
            let after = after.clone();
            let pinned = g.pinned && u.pinned && d.pinned;
            let seq = self.prefetcher.as_mut()
                .ok_or_else(|| InfernixError::BackendError("prefill ring: no copy thread".into()))?
                .submit_ex(after, parts, pinned)?;
            ring.seqs.push(seq);
            ring.issued += 1;
            self.promote_bytes += (gl + ul + dl) as u64;
        }
        Ok(())
    }

    fn ring_wait(&self, ctx: &CudaContextWrapper, ring: &MoeRing, k: usize) -> Result<()> {
        match self.prefetcher.as_ref() {
            Some(pf) => pf.wait_one(ring.seqs[k], &ctx.stream),
            None => Ok(()),
        }
    }
}

impl LlamaGpuModel {
    /// One routed-MoE layer of a prefill chunk over offloaded experts.
    ///
    /// `norm`: the layer's FFN input, `m` x `n_embd` (column-major by token);
    /// the routed experts' weighted sum is ADDED into `hidden`. The router is
    /// `gate_inp` (f32, `n_expert` x `n_embd`), gated by the arch variant.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn moe_prefill_routed(
        &self,
        cache: &mut GpuExpertCache,
        ring: &mut MoeRing,
        share: &mut ShareState,
        il: usize,
        gate_inp: &CudaSlice<f32>,
        sl: ExpertSlabs<'_>,
        n_expert: usize,
        n_used: usize,
        m: usize,
        n_embd: usize,
        mo: &mut PrefillMoe,
        xq: &mut CudaSlice<u8>,
        norm: &CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let be = |e: String| InfernixError::BackendError(e);
        let t_layer = std::time::Instant::now();
        // ── router + top-k on device, ids to the host ──
        let gi = &*(gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>);
        self.prefill_gemm(gi, n_expert, n_embd, FfnFormat::F32, norm, &mut mo.logits, m, n_expert, false, "router")?;
        self.gpu_moe_topk_batch(&*(&mo.logits as *const CudaSlice<f32>), &mut mo.ids, &mut mo.w, n_expert, n_used, m)?;
        let p = m * n_used;
        if ring.stream_all && !ring.cpu_all_misses && n_expert <= 1024
            && std::env::var("INFERNIX_HOST_GROUPING").is_err() {
            return self.moe_prefill_stream_dev(cache, ring, il, sl, n_expert, n_used, m, n_embd,
                                               mo, xq, norm, hidden);
        }
        ring.ids_h.resize(p, 0);
        self.ctx.memcpy_dtoh_i32_view(&mo.ids.slice(0..p), &mut ring.ids_h[..p]).map_err(be)?;
        let mut cnt = vec![0usize; n_expert];
        for &x in &ring.ids_h[..p] {
            if x < 0 || x as usize >= n_expert { return Err(be(format!("prefill moe: expert id {x} out of range"))); }
            cnt[x as usize] += 1;
        }

        // ── which experts the CPU takes (staged chunks only) ──
        let mut on_cpu = vec![false; n_expert];
        let mut n_cpu = 0usize;
        let mut nonres_routed = 0usize;
        for e in 0..n_expert {
            if cnt[e] > 0 && cache.is_resident(sl.gate, e).is_none() { nonres_routed += 1; }
        }
        let cpu_eligible = ring.share_on && !ring.stream_all && nonres_routed > 0;
        let mut armed = false;
        if ring.cpu_all_misses {
            for e in 0..n_expert {
                if cnt[e] > 0 && cache.is_resident(sl.gate, e).is_none() { on_cpu[e] = true; n_cpu += 1; }
            }
        } else if cpu_eligible {
            // Gate: the first 6 eligible layers alternate arms; then the
            // cheaper arm, probing the other every 29th layer.
            let i = share.eligible;
            share.eligible += 1;
            armed = if i < 6 { i % 2 == 1 } else { (i % 29 == 0) != share.gate };
            if let Some(f) = prefill_cpu_share().flatten() { armed = true; share.now = f as f64; }
            if armed {
                let mut cand: Vec<(usize, usize)> = (0..n_expert)
                    .filter(|&e| cnt[e] > 0 && cnt[e] <= 64 && cache.is_resident(sl.gate, e).is_none())
                    .map(|e| (cnt[e], e)).collect();
                cand.sort();
                let take = ((share.now * nonres_routed as f64).round() as usize).min(cand.len());
                for &(_, e) in cand.iter().take(take) { on_cpu[e] = true; n_cpu += 1; }
            }
        }

        // ── staged chunk: queue this layer's GPU non-resident routed experts ──
        let (k0, k1) = if ring.stream_all {
            *ring.layer_range.get(&il).ok_or_else(|| be(format!("prefill ring: layer {il} not planned")))?
        } else {
            let k0 = ring.entries.len();
            for e in 0..n_expert {
                if cnt[e] == 0 || on_cpu[e] || cache.is_resident(sl.gate, e).is_some() { continue; }
                ring.entries.push(RingEntry { e, g: sl.gate, u: sl.up, d: sl.down });
            }
            (k0, ring.entries.len())
        };
        let lim = ring.consumed + ring.n;
        cache.ring_issue_until(&self.ctx, ring, lim)?;

        // ── CPU inputs, before the GPU work is queued ──
        if n_cpu > 0 {
            ring.norm_h.resize(m * n_embd, 0.0);
            ring.w_h.resize(p, 0.0);
            self.ctx.memcpy_dtoh_f32_view(&norm.slice(0..m * n_embd), &mut ring.norm_h[..m * n_embd]).map_err(be)?;
            self.ctx.memcpy_dtoh_f32_view(&mo.w.slice(0..p), &mut ring.w_h[..p]).map_err(be)?;
            let wg: Vec<f32> = (0..p).map(|j| if on_cpu[ring.ids_h[j] as usize] { 0.0 } else { ring.w_h[j] }).collect();
            self.ctx.memcpy_htod_f32_view(&wg, &mut mo.w.slice_mut(0..p)).map_err(be)?;
            ring.ids_cpu.clear();
            ring.ids_cpu.extend(ring.ids_h[..p].iter().map(|&x| if on_cpu[x as usize] { x } else { -1 }));
        }

        // ── group (token, slot) pairs by expert ──
        let mut start = vec![0usize; n_expert + 1];
        for e in 0..n_expert { start[e + 1] = start[e] + cnt[e]; }
        let mut fill = start.clone();
        let mut pair_tok = vec![0i32; p];
        let mut tok_pairs = vec![0i32; p];
        for (j, &x) in ring.ids_h[..p].iter().enumerate() {
            let q = fill[x as usize]; fill[x as usize] += 1;
            pair_tok[q] = (j / n_used) as i32;
            tok_pairs[j] = q as i32;
        }
        let up_i = |dst: &mut CudaSlice<i32>, src: &[i32]| -> Result<()> {
            self.ctx.stream.memcpy_htod(src, &mut dst.slice_mut(0..src.len()))
                .map_err(|e| InfernixError::BackendError(format!("prefill moe h2d: {e}")))
        };
        up_i(&mut mo.pair_tok, &pair_tok)?;
        up_i(&mut mo.tok_pairs, &tok_pairs)?;
        cache.flush_table(&self.ctx)?;
        self.prefill_quantize(norm, xq, m, n_embd)?;

        // Raw view of the pool buffers: the ring issue below needs `cache` mutably
        // between batches; the pool allocations themselves never move.
        let cache_r = &*(cache as *const GpuExpertCache);
        let gv = WtView { buf: &cache_r.gate.buf, rows: sl.gate.rows, cols: sl.gate.cols, blocks: sl.gate.blocks,
                          fmt: sl.gate.fmt, expert_stride: cache.g_stride as u64 };
        let uv = WtView { buf: &cache_r.up.buf, rows: sl.up.rows, cols: sl.up.cols, blocks: sl.up.blocks,
                          fmt: sl.up.fmt, expert_stride: cache.u_stride as u64 };
        let dv = WtView { buf: &cache_r.down.buf, rows: sl.down.rows, cols: sl.down.cols, blocks: sl.down.blocks,
                          fmt: sl.down.fmt, expert_stride: cache.d_stride as u64 };
        let ff = sl.gate.rows;
        let ev0 = self.ctx.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| be(format!("{e}")))?;

        // ── batches: experts in id order, at most n/3 streamed per batch ──
        let per = (ring.n / 3).max(1);
        let mut k = k0;
        let mut e = 0usize;
        let mut n_gpu_streamed = 0usize;
        while e < n_expert {
            let (mut ts, mut tp, mut tn) = (Vec::new(), Vec::new(), Vec::new());
            let kb = k;
            let mut last_k: Option<usize> = None;
            while e < n_expert {
                let streamed = k < k1 && ring.entries[k].e == e;
                if streamed && k - kb == per { break; }
                let slot: Option<i32> = if streamed {
                    let s = (ring.base + k % ring.n) as i32;
                    if cnt[e] > 0 && !on_cpu[e] { last_k = Some(k); n_gpu_streamed += 1; }
                    k += 1;
                    Some(s)
                } else if cnt[e] > 0 && !on_cpu[e] {
                    Some(cache.is_resident(sl.gate, e).ok_or_else(||
                        be(format!("prefill moe: layer {il} expert {e} neither resident nor streamed")))?)
                } else { None };
                if let Some(s) = slot {
                    if cnt[e] > 0 && !on_cpu[e] {
                        let mut q = start[e];
                        while q < start[e + 1] {
                            let c = (start[e + 1] - q).min(64);
                            ts.push(s); tp.push(q as i32); tn.push(c as i32);
                            q += c;
                        }
                    }
                }
                e += 1;
            }
            if !ts.is_empty() {
                up_i(&mut mo.tile_slot, &ts)?; up_i(&mut mo.tile_p0, &tp)?; up_i(&mut mo.tile_np, &tn)?;
                if let Some(lk) = last_k { cache.ring_wait(&self.ctx, ring, lk)?; }
                let nt = ts.len();
                let mo_r = &*(mo as *const PrefillMoe);
                self.prefill_gemm_q8_grouped(&gv, &*xq, Some(&mo_r.pair_tok), mo_r, nt, &mut mo.g, "moe_gate")?;
                self.prefill_gemm_q8_grouped(&uv, &*xq, Some(&mo_r.pair_tok), mo_r, nt, &mut mo.u, "moe_up")?;
                self.gpu_silu_mul_n(&mut mo.g, &*(&mo.u as *const CudaSlice<f32>), p * ff)?;
                self.prefill_quantize(&*(&mo.g as *const CudaSlice<f32>), &mut mo.gq, p, ff)?;
                self.prefill_gemm_q8_grouped(&dv, &*(&mo.gq as *const CudaSlice<u8>), None, mo_r, nt, &mut mo.d, "moe_down")?;
            }
            // This batch's ring slots are free once its kernels are queued.
            if k > kb {
                ring.consumed = k;
                let lim = ring.consumed + ring.n;
                cache.ring_issue_until(&self.ctx, ring, lim)?;
            }
        }
        ring.consumed = ring.consumed.max(k1);

        // ── combine (the CPU's pairs carry weight 0 here) ──
        let module = self.ctx.get_module("prefill").ok_or_else(|| be("prefill module not loaded".into()))?;
        let f = module.load_function("moe_combine_pairs_f32").map_err(|e| be(format!("moe_combine_pairs_f32: {e}")))?;
        let tot = (m * n_embd) as u32;
        self.ctx.stream.launch_builder(&f)
            .arg(&mut *hidden).arg(&mo.d).arg(&mo.w).arg(&mo.tok_pairs)
            .arg(&(n_used as i32)).arg(&(n_embd as i32)).arg(&(m as i32))
            .launch(LaunchConfig { grid_dim: (tot.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| be(format!("moe_combine_pairs: {e}")))?;
        let ev1 = self.ctx.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(|e| be(format!("{e}")))?;

        // ── the CPU's share, while the GPU runs ──
        if n_cpu > 0 {
            let t0 = std::time::Instant::now();
            ring.acc_h.resize(m * n_embd, 0.0);
            let acc_h = &mut *(&mut ring.acc_h[..m * n_embd] as *mut [f32]);
            let gs = &mut *(&mut ring.gs as *mut MoeGroupScratch);
            self.cpu_moe_grouped(sl, n_expert, n_used, m, &ring.norm_h[..m * n_embd], &ring.ids_cpu[..p],
                                 &ring.w_h[..p], acc_h, gs)?;
            let c_ms = t0.elapsed().as_secs_f64() * 1e3;
            if ring.acc_dev.as_ref().map_or(true, |a| a.len() < m * n_embd) {
                ring.acc_dev = Some(self.ctx.alloc_f32(m * n_embd).map_err(be)?);
            }
            let acc = ring.acc_dev.as_mut().unwrap();
            self.ctx.memcpy_htod_f32_view(&ring.acc_h[..m * n_embd], &mut acc.slice_mut(0..m * n_embd)).map_err(be)?;
            self.gpu_add_into_vv(&mut hidden.slice_mut(0..m * n_embd), &acc.slice(0..m * n_embd), m * n_embd)?;
            self.ctx.sync().map_err(be)?;
            if let (false, Ok(g_ms)) = (ring.cpu_all_misses, ev0.elapsed_ms(&ev1)) {
                if n_gpu_streamed > 0 {
                    let (c, g) = (c_ms / n_cpu as f64, g_ms as f64 / n_gpu_streamed as f64);
                    share.c_ms = if share.c_ms > 0.0 { share.c_ms + 0.25 * (c - share.c_ms) } else { c };
                    share.g_ms = if share.g_ms > 0.0 { share.g_ms + 0.25 * (g - share.g_ms) } else { g };
                    share.now = (share.g_ms / (share.c_ms + share.g_ms)).clamp(0.05, 0.9);
                }
            }
        }
        if cpu_eligible {
            if n_cpu == 0 { self.ctx.sync().map_err(be)?; }
            let w = t_layer.elapsed().as_secs_f64() * 1e3 / nonres_routed as f64;
            let arm = armed as usize;
            share.wall[arm].0 += w;
            share.wall[arm].1 += 1;
            if share.wall[0].1 > 0 && share.wall[1].1 > 0 {
                share.gate = share.wall[1].0 / (share.wall[1].1 as f64) < share.wall[0].0 / (share.wall[0].1 as f64);
            }
            if std::env::var("INFERNIX_DBG_CPU_SHARE").is_ok() {
                eprintln!("[cpu-share] layer {il}: {} non-resident, cpu {n_cpu}, share {:.2}, {:.3} ms/expert -> {}",
                          nonres_routed, share.now, w, if share.gate { "share" } else { "do not share" });
            }
        }
        Ok(())
    }

    /// Routed-MoE layer of a prefill chunk with every expert on the host
    /// (`--cpu-moe` / `--n-cpu-moe` without the GPU expert cache): router and
    /// top-k on the GPU, then grouped host GEMMs for the whole chunk (each
    /// expert's weights read once per chunk), added into `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn moe_prefill_host(
        &self,
        gate_inp: &CudaSlice<f32>,
        sl: ExpertSlabs<'_>,
        n_expert: usize,
        n_used: usize,
        m: usize,
        n_embd: usize,
        mo: &mut PrefillMoe,
        norm: &CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let be = |e: String| InfernixError::BackendError(e);
        let gi = &*(gate_inp as *const CudaSlice<f32> as *const CudaSlice<u8>);
        self.prefill_gemm(gi, n_expert, n_embd, FfnFormat::F32, norm, &mut mo.logits, m, n_expert, false, "router")?;
        self.gpu_moe_topk_batch(&*(&mo.logits as *const CudaSlice<f32>), &mut mo.ids, &mut mo.w, n_expert, n_used, m)?;
        let p = m * n_used;
        let mut x = vec![0f32; m * n_embd];
        let mut ids = vec![0i32; p];
        let mut w = vec![0f32; p];
        self.ctx.memcpy_dtoh_f32_view(&norm.slice(0..m * n_embd), &mut x).map_err(be)?;
        self.ctx.memcpy_dtoh_i32_view(&mo.ids.slice(0..p), &mut ids).map_err(be)?;
        self.ctx.memcpy_dtoh_f32_view(&mo.w.slice(0..p), &mut w).map_err(be)?;
        let mut acc = vec![0f32; m * n_embd];
        let mut gs = MoeGroupScratch::default();
        self.cpu_moe_grouped(sl, n_expert, n_used, m, &x, &ids, &w, &mut acc, &mut gs)?;
        self.ctx.memcpy_htod_f32_view(&acc, &mut scratch.slice_mut(0..m * n_embd)).map_err(be)?;
        self.gpu_add_into_vv(&mut hidden.slice_mut(0..m * n_embd), &scratch.slice(0..m * n_embd), m * n_embd)?;
        Ok(())
    }

    /// Stream-all chunk with the grouping on the device (Strata's fused
    /// path): every expert's slot is known before routing — resident ones
    /// from the cache, the rest from the ring plan — so the expert -> slot and
    /// expert -> batch tables are built on the host up front, the pairs are
    /// grouped by `moe_group_dev`, and the batches launch with device tile
    /// ranges. No readback of the routing, no host stall per layer.
    #[allow(clippy::too_many_arguments)]
    unsafe fn moe_prefill_stream_dev(
        &self,
        cache: &mut GpuExpertCache,
        ring: &mut MoeRing,
        il: usize,
        sl: ExpertSlabs<'_>,
        n_expert: usize,
        n_used: usize,
        m: usize,
        n_embd: usize,
        mo: &mut PrefillMoe,
        xq: &mut CudaSlice<u8>,
        norm: &CudaSlice<f32>,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let be = |e: String| InfernixError::BackendError(e);
        let p = m * n_used;
        let (k0, k1) = *ring.layer_range.get(&il).ok_or_else(|| be(format!("prefill ring: layer {il} not planned")))?;
        // expert -> slot / batch, batches of at most n/3 streamed experts
        let per = (ring.n / 3).max(1);
        let mut e2slot = vec![-1i32; n_expert];
        let mut e_batch = vec![0i32; n_expert];
        let mut batch_last_k: Vec<Option<usize>> = vec![None];
        let mut batch_k_end: Vec<usize> = vec![k0];
        let mut batch_experts: Vec<usize> = vec![0];
        let (mut k, mut in_batch) = (k0, 0usize);
        for e in 0..n_expert {
            let streamed = k < k1 && ring.entries[k].e == e;
            if streamed && in_batch == per {
                batch_last_k.push(None); batch_k_end.push(k); batch_experts.push(0);
                in_batch = 0;
            }
            let b = batch_last_k.len() - 1;
            e_batch[e] = b as i32;
            batch_experts[b] += 1;
            if streamed {
                e2slot[e] = (ring.base + k % ring.n) as i32;
                batch_last_k[b] = Some(k);
                k += 1;
                in_batch += 1;
                batch_k_end[b] = k;
            } else if let Some(s) = cache.is_resident(sl.gate, e) {
                e2slot[e] = s;
            }
        }
        let nb = batch_last_k.len();
        // Keep the ring full: this layer's first copies (and the next layers'
        // as far as the ring allows) are queued before any of its batches.
        let lim = ring.consumed + ring.n;
        cache.ring_issue_until(&self.ctx, ring, lim)?;
        if ring.dev_tabs.as_ref().map_or(true, |t| t.0.len() < n_expert || t.2.len() < nb + 1) {
            ring.dev_tabs = Some((self.ctx.alloc_i32(n_expert.max(1024)).map_err(be)?,
                                  self.ctx.alloc_i32(n_expert.max(1024)).map_err(be)?,
                                  self.ctx.alloc_i32((nb + 1).max(1025)).map_err(be)?));
        }
        let (d_slot, d_batch, d_bt) = ring.dev_tabs.as_mut().unwrap();
        let up = |dst: &mut CudaSlice<i32>, src: &[i32]| self.ctx.stream.memcpy_htod(src, &mut dst.slice_mut(0..src.len()))
            .map_err(|e| be(format!("prefill moe tables: {e}")));
        up(d_slot, &e2slot)?;
        up(d_batch, &e_batch)?;
        let pm = self.ctx.get_module("prefill").ok_or_else(|| be("prefill module not loaded".into()))?;
        let fg = pm.load_function("moe_group_dev").map_err(|e| be(format!("moe_group_dev: {e}")))?;
        self.ctx.stream.launch_builder(&fg)
            .arg(&mo.ids).arg(&(p as i32)).arg(&(n_used as i32)).arg(&(n_expert as i32))
            .arg(&*d_slot).arg(&*d_batch).arg(&(nb as i32))
            .arg(&mut mo.pair_tok).arg(&mut mo.tok_pairs)
            .arg(&mut mo.tile_slot).arg(&mut mo.tile_p0).arg(&mut mo.tile_np).arg(&mut *d_bt)
            .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| be(format!("moe_group_dev: {e}")))?;
        cache.flush_table(&self.ctx)?;
        self.prefill_quantize(norm, xq, m, n_embd)?;
        let cache_r = &*(cache as *const GpuExpertCache);
        let gv = WtView { buf: &cache_r.gate.buf, rows: sl.gate.rows, cols: sl.gate.cols, blocks: sl.gate.blocks,
                          fmt: sl.gate.fmt, expert_stride: cache.g_stride as u64 };
        let uv = WtView { buf: &cache_r.up.buf, rows: sl.up.rows, cols: sl.up.cols, blocks: sl.up.blocks,
                          fmt: sl.up.fmt, expert_stride: cache.u_stride as u64 };
        let dv = WtView { buf: &cache_r.down.buf, rows: sl.down.rows, cols: sl.down.cols, blocks: sl.down.blocks,
                          fmt: sl.down.fmt, expert_stride: cache.d_stride as u64 };
        let ff = sl.gate.rows;
        let bt_base = { use cudarc::driver::DevicePtr; d_bt.device_ptr(&self.ctx.stream).0 as u64 };
        let mo_r = &*(mo as *const PrefillMoe);
        for b in 0..nb {
            if let Some(lk) = batch_last_k[b] { cache.ring_wait(&self.ctx, ring, lk)?; }
            // upper bound on this batch's tiles: every pair could fall in it
            let ub = p / 64 + batch_experts[b] + 1;
            let range = bt_base + (b as u64) * 4;
            self.prefill_gemm_q8_grouped_r(&gv, &*xq, Some(&mo_r.pair_tok), mo_r, ub, range, &mut mo.g, "moe_gate")?;
            self.prefill_gemm_q8_grouped_r(&uv, &*xq, Some(&mo_r.pair_tok), mo_r, ub, range, &mut mo.u, "moe_up")?;
            self.gpu_silu_mul_n(&mut mo.g, &*(&mo.u as *const CudaSlice<f32>), p * ff)?;
            self.prefill_quantize(&*(&mo.g as *const CudaSlice<f32>), &mut mo.gq, p, ff)?;
            self.prefill_gemm_q8_grouped_r(&dv, &*(&mo.gq as *const CudaSlice<u8>), None, mo_r, ub, range, &mut mo.d, "moe_down")?;
            if batch_k_end[b] > ring.consumed {
                ring.consumed = batch_k_end[b];
                let lim = ring.consumed + ring.n;
                cache.ring_issue_until(&self.ctx, ring, lim)?;
            }
        }
        ring.consumed = ring.consumed.max(k1);
        let f = pm.load_function("moe_combine_pairs_f32").map_err(|e| be(format!("moe_combine_pairs_f32: {e}")))?;
        let tot = (m * n_embd) as u32;
        self.ctx.stream.launch_builder(&f)
            .arg(&mut *hidden).arg(&mo.d).arg(&mo.w).arg(&mo.tok_pairs)
            .arg(&(n_used as i32)).arg(&(n_embd as i32)).arg(&(m as i32))
            .launch(LaunchConfig { grid_dim: (tot.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            .map_err(|e| be(format!("moe_combine_pairs: {e}")))?;
        Ok(())
    }
}
