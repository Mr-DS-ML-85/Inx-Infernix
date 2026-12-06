//! Qwen3.8-Flash-Next prompt-expert scheduling, copied from Strata.
//!
//! Three mechanisms, lifted from the Strata tree as pulled on 2026-11 (commit
//! `c77572806`) and re-expressed as pure Rust so the host can decide them before
//! any CUDA launch:
//!
//! 1. [`pick`] — `include/strata/prefill/fused_tile_rule.hpp` `fused_tile::pick`.
//!    The fused prompt kernels do their experts in tiles of either **128 routed
//!    rows** (`ww = 2`, 128 weight rows x 128 routed rows) or **64** (`ww = 4`,
//!    256 x 64). The output bits are identical either way, so the choice is pure
//!    speed, and their file is a table of measurements telling you which one.
//!    Their header states the rule is "a pure function of the card class and the
//!    launch's routed rows, so the rule can be tested without a GPU" — this is
//!    that function, with their constants.
//! 2. [`group_routes`] — the expert grouping the kernels consume: the launch's
//!    `(token, slot, expert)` pairs bucketed by expert, then cut into tiles of
//!    [`Pick::rows`] rows with per-expert bounds. This is what `RoutedPairKernel`
//!    / `RoutedDownKernel` read (`ts`, `tiles`, `off` in `moe_p1a.hpp`).
//! 3. [`swiglu_scaled`] — `swiglu_scaled_kernel` in `src/prefill/moe_helpers.cu`:
//!    each expert's gate/up dequant scales are applied **as the SwiGLU reads**,
//!    which deletes their separate `scale_gu_rows` pass. Their comment: "the
//!    products scale_gu_rows stored, without the pass that stored them".

/// The card class `fused_tile::pick` switches on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Card {
    /// compute capability 12.0 (`s120_series.hpp`).
    pub s120: bool,
    /// GB10 / DGX Spark.
    pub s121: bool,
    pub sms: i32,
    /// The sm_86 rule class: compute capability 8.0, 8.6 or 8.9.
    pub s86: bool,
}

impl Card {
    /// `s86_class(major, minor, off)`.
    pub fn from_cc(major: i32, minor: i32, sms: i32) -> Self {
        Card {
            s120: major == 12 && minor == 0,
            s121: major == 12 && minor == 1,
            sms,
            s86: major == 8 && (minor == 0 || minor == 6 || minor == 9),
        }
    }
}

/// Why the rule picked what it picked (their `Why`, same names, so a log line
/// can be read against their header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Band,
    S121,
    S120Large,
    S120Mid,
    S120Small,
    Staged,
    S86Wide,
    S86Kq,
    S120Kq,
}

/// `ww` is their work width: 2 = 128 routed rows, 4 = 64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pick {
    pub ww: i32,
    pub why: Why,
}

impl Pick {
    /// Routed rows a tile holds. Their kernels take `ww * 64`.
    pub fn rows(&self) -> usize {
        (self.ww as usize) * 64
    }
}

/// sm_120, 80+ SMs: a prompt of 8,192 tokens routes 8,191 positions = 81,910
/// rows = 159.98 an expert.
pub const S120_LARGE_AVG: f64 = 159.9;
/// sm_120, 100-149 SMs (PRO 5000).
pub const S120_MID_AVG: f64 = 112.0;
/// sm_120, 40-79 SMs (RTX 5070): 6,143 positions = 119.98 an expert.
pub const S120_SMALL_AVG: f64 = 119.9;
/// sm_86 class, 80-99 SMs, Flash-Next's K-quant pairs: the smallest launch they
/// measured is 300 tokens x top 10 over 512 experts = 5.86 an expert.
pub const KQ_MIN_AVG: f64 = 5.8;
/// Turing rule (`t75_pick`).
pub const T75_MIN_AVG: f64 = 56.0;

/// Strata's `fused_tile::pick`: which work item to launch a fused prompt-expert
/// kernel with.
///
/// * `n` — routed rows in this launch (tokens * top_k; a prompt of N tokens
///   routes N-1 positions on their prompt path).
/// * `staged` — the launch's gate/up kernel is a weight-staging instance.
/// * `wide` — the pair is a Q6_K or Q8_0 gate/up (Qwen3.6's K-quant pairs).
/// * `kq` — 0, or 1 = a Q5_1 down, 2 = a Q8_0 down (Flash-Next's K-quant pairs).
pub fn pick(c: Card, n: i64, n_expert: i32, staged: bool, wide: bool, kq: i32) -> Pick {
    let avg = n as f64 / if n_expert > 1 { n_expert as f64 } else { 1.0 };
    // GB10 (sm_121, 48 SMs): 128 rows from 65,536 routed rows a launch (~11K
    // tokens); 4K keeps 64. Measured +3.7% / +3.4% at 16K, +4.3% at 32K.
    if c.s121 {
        return Pick { ww: if n >= 65536 { 2 } else { 4 }, why: Why::S121 };
    }
    // Staged launches on an sm_86 or sm_120 card under 80 SMs: 128 rows at every
    // size (RTX A4000 one-layer: 12.37 vs 13.18 ms at 2K, 67.33 vs 81.65 at 20K
    // for IQ3_S/IQ4_NL).
    if staged && (c.s86 || c.s120) && c.sms > 0 && c.sms < 80 {
        return Pick { ww: 2, why: Why::Staged };
    }
    // sm_120 with 80 SMs and up (5080 / 5090, PRO 5000 / 6000): 128 rows from
    // 159.9 an expert, or above the 112 band on a 100-149 SM card.
    if c.s120
        && c.sms >= 80
        && (avg >= S120_LARGE_AVG || (c.sms >= 100 && c.sms < 150 && avg > S120_MID_AVG))
    {
        return Pick {
            ww: 2,
            why: if avg >= S120_LARGE_AVG { Why::S120Large } else { Why::S120Mid },
        };
    }
    // sm_120 with 40-79 SMs (RTX 5070; nothing below 48 SMs measured): one
    // threshold, the 56-112 band dropped here.
    if c.s120 && c.sms >= 40 && c.sms < 80 {
        return Pick {
            ww: if avg >= S120_SMALL_AVG { 2 } else { 4 },
            why: Why::S120Small,
        };
    }
    // Everything else: 128 rows when an expert has about one such tile.
    if wide && c.s86 && c.sms >= 40 && avg > 112.0 {
        return Pick { ww: 2, why: Why::S86Wide };
    }
    if kq != 0 && c.s86 && c.sms >= 80 && c.sms < 100 && avg >= KQ_MIN_AVG {
        return Pick { ww: 2, why: Why::S86Kq };
    }
    if kq == 2 && c.s120 && c.sms >= 100 && c.sms < 150 && avg >= KQ_MIN_AVG {
        return Pick { ww: 2, why: Why::S120Kq };
    }
    Pick {
        ww: if avg > 56.0 && avg <= 112.0 { 2 } else { 4 },
        why: Why::Band,
    }
}

/// Turing's `t75_pick`: an i-quant gate/up takes 128 rows from above 56 an
/// expert with no upper end; a Q2_0 gate/up keeps the band.
pub fn t75_pick(n: i64, n_expert: i32, q2_gate: bool) -> i32 {
    if q2_gate {
        return pick(Card::default(), n, n_expert, false, false, 0).ww;
    }
    let avg = n as f64 / if n_expert > 1 { n_expert as f64 } else { 1.0 };
    if avg > T75_MIN_AVG { 2 } else { 4 }
}

/// One routed row: which prompt token it came from and which of the token's
/// `top_k` slots it is (the pair kernel's `src`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub token: u32,
    pub slot: u8,
    pub expert: u32,
}

/// The expert-grouped launch tables (`ts`, `tiles`, `off` in `moe_p1a.hpp`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Groups {
    /// Rows reordered so every expert's rows are contiguous.
    pub rows: Vec<Row>,
    /// `bounds[e]..bounds[e+1]` is expert `e`'s slice of [`Groups::rows`].
    pub bounds: Vec<u32>,
    /// `(first_row, n_rows)` per tile, `n_rows <= tile_rows`.
    pub tiles: Vec<(u32, u32)>,
    pub tile_rows: usize,
}

/// Bucket a launch's routed rows by expert and cut them into tiles.
///
/// Their kernels walk the tiles of the whole launch in one grid (the tile index
/// is the block's Y), so the tables are built once per layer for the whole
/// prompt chunk rather than once per expert.
pub fn group_routes(routes: &[Row], n_experts: usize, tile_rows: usize) -> Groups {
    assert!(tile_rows > 0, "tile must hold rows");
    let mut bounds = vec![0u32; n_experts + 1];
    for r in routes {
        assert!((r.expert as usize) < n_experts, "expert id out of range");
        bounds[r.expert as usize + 1] += 1;
    }
    for e in 0..n_experts {
        bounds[e + 1] += bounds[e];
    }
    let mut rows = vec![Row { token: 0, slot: 0, expert: 0 }; routes.len()];
    let mut fill = bounds.clone();
    for r in routes {
        let at = &mut fill[r.expert as usize];
        rows[*at as usize] = *r;
        *at += 1;
    }
    let mut tiles = Vec::new();
    for e in 0..n_experts {
        let (a, b) = (bounds[e] as usize, bounds[e + 1] as usize);
        let mut at = a;
        while at < b {
            // The last tile of an expert may be short; their group kernels read
            // it up to `work_bound` and the tail slots are zeroed once per group
            // (`copy16_group_kernel`), so no padding rows appear here.
            let n = (b - at).min(tile_rows);
            tiles.push((at as u32, n as u32));
            at += n;
        }
    }
    Groups { rows, bounds, tiles, tile_rows }
}

impl Groups {
    /// Tiles the launch runs — the grid's Y extent in their kernels.
    pub fn n_tiles(&self) -> usize {
        self.tiles.len()
    }
    /// Weight reads of a launch: one per tile, which is what grouping buys over
    /// one read per routed row.
    pub fn weight_reads(&self) -> usize {
        self.tiles.len()
    }
    /// Expert `e`'s rows.
    pub fn expert_rows(&self, e: usize) -> &[Row] {
        &self.rows[self.bounds[e] as usize..self.bounds[e + 1] as usize]
    }
}

/// SwiGLU with the expert's dequant scales applied on the way in, Strata's
/// `swiglu_scaled_kernel`.
///
/// `gu` holds `rows * 2 * n_ff` gate-then-up values for `rows` consecutive routed
/// rows starting at routed row `row0`; `tails[4 * e]` / `[4 * e + 1]` are expert
/// `e`'s gate and up scales. The point is that the scaling pass disappears: the
/// multiply happens once, where the value is read.
pub fn swiglu_scaled(
    gu: &[f32],
    out: &mut [f32],
    rows: usize,
    n_ff: usize,
    bounds: &[u32],
    tails: &[f32],
    row0: usize,
) {
    let n = bounds.len().saturating_sub(1);
    assert!(out.len() >= rows * n_ff, "output holds rows x n_ff");
    assert!(gu.len() >= rows * 2 * n_ff, "input holds rows x 2 x n_ff");
    let mut q = 0usize;
    for r in 0..rows {
        let ra = row0 + r;
        // Their scan: the segments are tiny (a launch is a few hundred experts),
        // and a branch per row beats the binary search once n is small.
        while q + 1 < n && ra >= bounds[q + 1] as usize {
            q += 1;
        }
        let sg = tails.get(4 * q).copied().unwrap_or(1.0);
        let su = tails.get(4 * q + 1).copied().unwrap_or(1.0);
        let row = &gu[r * 2 * n_ff..(r + 1) * 2 * n_ff];
        let dst = &mut out[r * n_ff..(r + 1) * n_ff];
        for k in 0..n_ff {
            let g = row[k] * sg;
            let u = row[n_ff + k] * su;
            dst[k] = g / (1.0 + (-g).exp()) * u;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLASH: i32 = 512; // experts
    const TOP: i64 = 10;

    fn flash_routes(tokens: i64) -> i64 {
        tokens.max(1) * TOP
    }

    /// Their own published picks, read off `fused_tile_rule.hpp`:
    /// * e.g. "sm_120 with 40 to 79 SMs ... 128 rows from 119.9 rows an expert";
    /// * "sm_120 with 80 SMs and up ... 128 rows from 159.9";
    /// * else "128 rows when an expert has about one such tile (56 to 112)".
    #[test]
    fn picks_match_stratas_rule() {
        let rtx5070 = Card::from_cc(12, 0, 48);
        let pro5000 = Card::from_cc(12, 0, 110);
        let gb10 = Card::from_cc(12, 1, 48);
        let a4000 = Card::from_cc(8, 6, 48);
        let a6000 = Card::from_cc(8, 6, 84);
        let plain = Card::from_cc(7, 5, 72); // Turing: not in any class

        // Inside the 56..112 band the plain classes take 128 rows. The 5070 does
        // not: their header says its own line "dropped" the band, and that the
        // band "returned 128 where IQ4_XS loses 3.3% (80 rows)".
        let n84 = 84 * FLASH as i64;
        for c in [pro5000, a4000, a6000, plain] {
            assert_eq!(pick(c, n84, FLASH, false, false, 0).ww, 2, "{c:?} at 84 rows an expert");
        }
        assert_eq!(pick(rtx5070, n84, FLASH, false, false, 0).ww, 4, "5070 drops the band");

        // Below 56: the plain band goes back to 64; the 5070's own threshold is
        // 119.9 (it dropped the band) so 40 rows is 64 there too.
        let n40 = 40 * FLASH as i64;
        assert_eq!(pick(plain, n40, FLASH, false, false, 0).ww, 4);
        assert_eq!(pick(rtx5070, n40, FLASH, false, false, 0).ww, 4);
        assert_eq!(pick(rtx5070, n40, FLASH, false, false, 0).why, Why::S120Small);

        // 5070: 128 from 119.9 rows an expert, 64 just under.
        let n119 = (S120_SMALL_AVG * FLASH as f64).ceil() as i64; // first count at 119.9
        assert_eq!(pick(rtx5070, n119, FLASH, false, false, 0).ww, 2);
        assert_eq!(pick(rtx5070, n119 - 1, FLASH, false, false, 0).ww, 4);

        // Above 112 the plain band drops to 64 — but the 5070 does not, and the
        // PRO 5000 keeps 128 through its 100-149 SM line.
        let n200 = 200 * FLASH as i64;
        assert_eq!(pick(plain, n200, FLASH, false, false, 0).ww, 4);
        assert_eq!(pick(plain, n200, FLASH, false, false, 0).why, Why::Band);
        assert_eq!(pick(rtx5070, n200, FLASH, false, false, 0).ww, 2);
        assert_eq!(pick(pro5000, n200, FLASH, false, false, 0).why, Why::S120Large);
        // 120 rows: the PRO 5000's mid line (112 < avg), not the 159.9 line.
        let n120 = 120 * FLASH as i64;
        assert_eq!(pick(pro5000, n120, FLASH, false, false, 0).why, Why::S120Mid);

        // GB10: 128 only from 65,536 routed rows a launch.
        assert_eq!(pick(gb10, 65535, FLASH, false, false, 0).ww, 4);
        assert_eq!(pick(gb10, 65536, FLASH, false, false, 0).ww, 2);
        assert_eq!(pick(gb10, 65536, FLASH, false, false, 0).why, Why::S121);

        // Staged on a sub-80-SM card: 128 at every size (their A4000 rows).
        assert_eq!(pick(a4000, 10, FLASH, true, false, 0).why, Why::Staged);
        assert_eq!(pick(a4000, 10, FLASH, false, false, 0).ww, 4);

        // A6000 wide pair above 112 rows an expert; K-quant pairs on 80-99 SMs.
        assert_eq!(pick(a6000, n200, FLASH, false, true, 0).why, Why::S86Wide);
        // 300 tokens x top 10 over 512 experts = 3,000 rows = 5.86 an expert: their
        // smallest measured launch, which is where `kKqMinAvg` comes from.
        assert_eq!(pick(a6000, 300 * TOP, FLASH, false, false, 2).why, Why::S86Kq);
        assert_eq!(pick(pro5000, 300 * TOP, FLASH, false, false, 2).why, Why::S120Kq);
        // Below their smallest measured launch (2,500 rows = 4.9 an expert) the
        // K-quant line does not fire and the band decides.
        assert_eq!(pick(a6000, 2500, FLASH, false, false, 2).why, Why::Band);

        // Turing: no upper end, and Q2_0 keeps the band.
        assert_eq!(t75_pick(n200, FLASH, false), 2);
        assert_eq!(t75_pick(n40, FLASH, false), 4);
        assert_eq!(t75_pick(n200, FLASH, true), 4);
    }

    /// A routed row's tile width is what decides the number of weight reads, so
    /// grouping must never read a weight row twice within a tile.
    #[test]
    fn grouping_reads_each_expert_once_per_tile() {
        // A 100-token prompt: 1,000 routed rows over 512 experts, real-ish skew.
        let tokens = 100u32;
        let mut routes = Vec::new();
        for t in 0..tokens {
            for s in 0..10u8 {
                // 512 experts, top 10: a skewed hash, like a real router.
                let hash = (t as u32).wrapping_mul(2654435761)
                    .wrapping_add((s as u32).wrapping_mul(40503));
                let e = (hash >> 3) % 512;
                routes.push(Row { token: t, slot: s, expert: e });
            }
        }
        let tile_rows = pick(Card::from_cc(8, 6, 84), routes.len() as i64, 512, false, false, 0).rows();
        let g = group_routes(&routes, 512, tile_rows);
        assert_eq!(g.rows.len(), routes.len());
        let mut seen = vec![0u32; 512];
        for r in &g.rows {
            seen[r.expert as usize] += 1;
        }
        for e in 0..512 {
            assert_eq!(seen[e], g.bounds[e + 1] - g.bounds[e]);
            assert_eq!(g.expert_rows(e).len() as u32, seen[e]);
            for r in g.expert_rows(e) {
                assert_eq!(r.expert as usize, e, "expert {e} bucket holds a foreign row");
            }
        }
        let total: u32 = g.tiles.iter().map(|t| t.1).sum();
        assert_eq!(total as usize, routes.len(), "tiles cover every routed row once");
        for t in &g.tiles {
            assert!(t.1 as usize <= tile_rows);
        }
        // The whole point: distinct experts' rows are never re-read per token.
        assert!(g.weight_reads() < routes.len());
    }

    /// Strata's `swiglu_scaled_kernel` must equal "scale the rows, then SwiGLU",
    /// which is what our prefill does today in two passes.
    #[test]
    fn fused_scale_swiglu_matches_two_pass() {
        let (rows, n_ff) = (6usize, 4usize);
        // Expert 2 owns routed rows 3..6 of the layer.
        let bounds = vec![0u32, 3, 3, 6];
        // 4 values an expert: gate, up, down, spare.
        let tails = vec![1.0f32, 1.0, 1.0, 0.0, 0.5, 2.0, 1.0, 0.0, 1.25, 0.75, 1.0, 0.0];
        let gu: Vec<f32> = (0..rows * 2 * n_ff)
            .map(|i| ((i as f32) * 0.37).sin() * 3.0)
            .collect();
        let mut got = vec![0f32; rows * n_ff];
        swiglu_scaled(&gu, &mut got, rows, n_ff, &bounds, &tails, 0);
        // Two-pass reference.
        let mut scaled = gu.clone();
        for r in 0..rows {
            let q = if r < 3 { 0 } else { 2 }; // routed rows 3..6 belong to expert 2
            for k in 0..n_ff {
                scaled[r * 2 * n_ff + k] *= tails[4 * q];
                scaled[r * 2 * n_ff + n_ff + k] *= tails[4 * q + 1];
            }
        }
        for r in 0..rows {
            for k in 0..n_ff {
                let g = scaled[r * 2 * n_ff + k];
                let want = g / (1.0 + (-g).exp()) * scaled[r * 2 * n_ff + n_ff + k];
                assert!((got[r * n_ff + k] - want).abs() < 1e-5, "row {r} k {k}");
            }
        }
    }
}
