//! OpusEdge — telemetry-guided KV cache reduction and compute allocation
//! (Mahir, "OpusEdge: Telemetry-Guided Dynamic Compute Allocation for Dense,
//! Mixture-of-Experts, and Hybrid SSM–Attention Architectures", 2026).
//!
//! Architecture-agnostic by construction: every model contributes whichever
//! per-token signals it has, and the policy layer combines what is present.
//!
//! * native Δ — SSM / DeltaNet selectivity (`softplus(dt_raw + dt_bias)`),
//!   harvested from any recurrent layer at zero extra FLOPs;
//! * Δ_proxy — dimension-normalised RMS drift of the residual stream between
//!   consecutive tokens, depth-weighted (DenseEvic, Eq. denseevic): any model;
//! * IR — router importance (max−min of the expert softmax, Eq. ir_maxmin):
//!   any MoE layer.
//!
//! Signals are accumulated on the device per logical position (kernels read the
//! position from the device, so they are CUDA-graph safe) and pulled to the
//! host only when the cache has to shrink. KV eviction itself is token-granular
//! through the paged KV block table (block size 1): an evicted position's table
//! entry becomes −1, the attention kernels skip it, and its pool slot is freed —
//! so the reduction is real memory, not just a mask.
//!
//! This module holds the policy layer (SelKV, DenseEvic, GAKV, MoE
//! router-gated importance, SMSA, Delta-AR, plus random / recency baselines),
//! CAL integrity tiers, EB-AR entropy buffering and the Reasoning Snapshot
//! audit log. The engine owns the device buffers and calls in.

use std::io::Write;

/// Retention policy for the KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Pick from the signals the model has: hybrid → SelKV (or GAKV with a
    /// router), dense MoE → router-gated importance, dense → DenseEvic.
    Auto,
    /// Native Δ (falls back to Δ_proxy when the model has no recurrent layer).
    SelKv,
    /// Depth-weighted Δ_proxy.
    DenseEvic,
    /// ω1·Δ + ω2·Σσ(router), Eq. gakv_score.
    Gakv,
    /// mean_ℓ max(G_ℓ) · Δ, Eq. moe_importance.
    MoeImportance,
    /// Sinks + adaptive sliding window (Eq. smsa_width).
    Smsa,
    /// Heavy hitters: accumulated softmax attention each position received
    /// (summed over heads and layers), optionally decayed per step (H2O; with
    /// `--opusedge-decay` < 1 an EMA, i.e. attention momentum).
    Heavy,
    /// Baselines for evaluation.
    Random,
    Recency,
}

impl Policy {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Policy::Auto,
            "selkv" => Policy::SelKv,
            "denseevic" | "dense-evic" => Policy::DenseEvic,
            "gakv" | "semantic" => Policy::Gakv,
            "moe" | "router" | "router-ir" | "moe-importance" => Policy::MoeImportance,
            "smsa" | "window" => Policy::Smsa,
            "heavy" | "h2o" | "attn" | "attention" => Policy::Heavy,
            "random" => Policy::Random,
            "recency" | "streaming" => Policy::Recency,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Policy::Auto => "auto", Policy::SelKv => "SelKV", Policy::DenseEvic => "DenseEvic",
            Policy::Gakv => "GAKV", Policy::MoeImportance => "Router-IR", Policy::Smsa => "SMSA",
            Policy::Heavy => "heavy", Policy::Random => "random", Policy::Recency => "recency",
        }
    }
}

/// CAL integrity tier: task sensitivity `S_k` (Eq. cal). Higher keeps more.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tier { Code, Reasoning, Chat, Summarize, Fixed(f32) }

impl Tier {
    pub fn s_k(self) -> f32 {
        match self {
            Tier::Code => 0.85, Tier::Reasoning => 0.70, Tier::Chat => 0.50,
            Tier::Summarize => 0.30, Tier::Fixed(v) => v,
        }
    }
    /// Classify a prompt into an integrity tier (keyword + structure cues).
    pub fn classify(prompt: &str) -> Tier {
        let p = prompt.to_ascii_lowercase();
        let has = |ws: &[&str]| ws.iter().any(|w| p.contains(w));
        if p.contains("```") || has(&["fn ", "def ", "class ", "#include", "function ", "compile",
                                      "stack trace", "refactor", "unit test", "rust", "python", "c++"]) {
            Tier::Code
        } else if has(&["prove", "derive", "step by step", "calculate", "solve", "equation",
                        "theorem", "how many", "logic", "puzzle", "why does"]) {
            Tier::Reasoning
        } else if has(&["summar", "tl;dr", "tldr", "overview of", "key points"]) {
            Tier::Summarize
        } else {
            Tier::Chat
        }
    }
    pub fn parse(s: &str) -> Option<Option<Tier>> {
        let s = s.trim().to_ascii_lowercase();
        Some(match s.as_str() {
            "" | "auto" => None,
            "off" | "none" => Some(Tier::Fixed(0.0)),
            "code" => Some(Tier::Code),
            "reasoning" | "math" => Some(Tier::Reasoning),
            "chat" => Some(Tier::Chat),
            "summarize" | "summary" => Some(Tier::Summarize),
            v => Some(Tier::Fixed(v.parse::<f32>().ok()?.clamp(0.0, 4.0))),
        })
    }
}

/// `--kv-cache opusedge` configuration (parsed from the engine env channel the
/// CLI flags set).
#[derive(Clone, Debug)]
pub struct OeConfig {
    /// Resident KV tokens (physical pool) before CAL scaling.
    pub budget: usize,
    /// Protected boundary: initial tokens (attention sinks / system prompt).
    pub sink: usize,
    /// Protected boundary: rolling window of recent tokens.
    pub recent: usize,
    pub policy: Policy,
    /// Fixed CAL tier, or `None` to classify the prompt.
    pub tier: Option<Tier>,
    /// Tokens evicted per eviction event (chunked SelKV): amortises the
    /// signal readback and table upload.
    pub chunk: usize,
    /// Delta-AR: attend to the top-K tokens by Δ (plus sinks + recent);
    /// 0 = off. Routing only — tokens stay resident.
    pub delta_ar_k: usize,
    /// EB-AR (Eq. ebar): scale the eviction budget with the output entropy.
    pub ebar: bool,
    /// Reasoning Snapshot JSONL path.
    pub snapshot: Option<String>,
    /// Per-token decay of the attention-mass score (Heavy policy); 1.0 = H2O
    /// cumulative sum, < 1 = exponential moving average.
    pub decay: f32,
    /// How the budget is spread over depth (layer-asymmetric eviction).
    pub layers: LayerProfile,
    /// Ghost tier: int4 capacity per layer as a multiple of that layer's
    /// budget (0 = off: victims are freed, not demoted).
    pub ghost: f32,
    /// MTP lookahead oracle weight: the drafter's attention mass (one
    /// position ahead) added to every layer's heavy-hitter score (0 = off).
    pub oracle: f32,
}

/// Per-layer budget profile. Weights average 1 over depth, so every profile
/// spends the same total KV as `Flat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerProfile {
    /// Same budget in every layer.
    Flat,
    /// More budget in lower layers, less in upper ones (1.5 → 0.5): lower
    /// layers attend broadly, upper ones concentrate (PyramidKV).
    Pyramid,
    /// The reverse (0.5 → 1.5): lower layers are local, upper layers keep
    /// long-range context.
    Inverse,
    /// Bottom third: aggressive recency window (0.3 of the budget); the upper
    /// two thirds share the rest under the configured policy.
    Split,
}

impl LayerProfile {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "" | "flat" | "uniform" => LayerProfile::Flat,
            "pyramid" | "pyramidkv" => LayerProfile::Pyramid,
            "inverse" | "inverted" => LayerProfile::Inverse,
            "split" | "local-global" => LayerProfile::Split,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            LayerProfile::Flat => "flat", LayerProfile::Pyramid => "pyramid",
            LayerProfile::Inverse => "inverse", LayerProfile::Split => "split",
        }
    }
    /// Budget weight of layer `li` out of `n` (by depth).
    pub fn weight(self, li: usize, n: usize) -> f32 {
        let x = if n > 1 { li as f32 / (n - 1) as f32 } else { 0.5 };
        match self {
            LayerProfile::Flat => 1.0,
            LayerProfile::Pyramid => 1.5 - x,
            LayerProfile::Inverse => 0.5 + x,
            LayerProfile::Split => {
                let n1 = n.div_ceil(3);
                if li < n1 { 0.3 } else if n > n1 { (n as f32 - 0.3 * n1 as f32) / (n - n1) as f32 } else { 1.0 }
            }
        }
    }
    /// Policy forced on layer `li` (Split: recency in the bottom third).
    pub fn policy_override(self, li: usize, n: usize) -> Option<Policy> {
        (self == LayerProfile::Split && li < n.div_ceil(3)).then_some(Policy::Recency)
    }
}

/// Tokens per ghost group: keys are quantized per channel across a group.
pub const GHOST_GROUP: usize = 32;

impl OeConfig {
    /// `None` unless `--kv-cache opusedge` was given.
    pub fn from_env(max_seq_len: usize) -> Option<Self> {
        let on = std::env::var("INX_KV_CACHE").map(|v| v.eq_ignore_ascii_case("opusedge")).unwrap_or(false);
        if !on { return None; }
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
        // Paper's conservative operating point: 87.5 % eviction.
        let budget = num("INX_OE_BUDGET").unwrap_or((max_seq_len / 8).max(256)).min(max_seq_len);
        // Reference SelKV anchors only token 0 (BOS) and protects nothing else.
        let sink = num("INX_OE_SINK").unwrap_or(1);
        let policy = std::env::var("INX_OE_POLICY").ok()
            .map(|v| Policy::parse(&v).unwrap_or_else(|| {
                eprintln!("[opusedge] unknown policy '{v}' — using auto");
                Policy::Auto
            }))
            .unwrap_or(Policy::Auto);
        // Heavy hitters split the budget between heavy and recent tokens (H2O):
        // a token needs some decode steps before its attention mass means much.
        let recent = num("INX_OE_RECENT")
            .unwrap_or(if policy == Policy::Heavy { budget / 2 } else { 0 });
        let decay = std::env::var("INX_OE_DECAY").ok()
            .and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(1.0).clamp(0.0, 1.0);
        let layers = std::env::var("INX_OE_LAYERS").ok()
            .map(|v| LayerProfile::parse(&v).unwrap_or_else(|| {
                eprintln!("[opusedge] unknown layer profile '{v}' — using flat");
                LayerProfile::Flat
            }))
            .unwrap_or(LayerProfile::Flat);
        let oracle = std::env::var("INX_OE_ORACLE").ok()
            .and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(0.0).max(0.0);
        let ghost = std::env::var("INX_OE_GHOST").ok()
            .and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(0.0).max(0.0);
        let tier = std::env::var("INX_OE_CAL").ok().and_then(|v| Tier::parse(&v)).flatten();
        let prim = std::env::var("INX_OE_PRIMITIVES").unwrap_or_default().to_ascii_lowercase();
        let delta_ar_k = if prim.split(',').any(|p| p.trim().starts_with("delta-ar")) {
            num("INX_OE_DELTA_AR_K").unwrap_or(budget / 2)
        } else { 0 };
        Some(OeConfig {
            budget: budget.max(sink + recent + 8),
            sink, recent, policy, tier,
            // Ghost groups quantize keys across 32 tokens: evict whole groups.
            chunk: if ghost > 0.0 { (budget / 16).clamp(GHOST_GROUP, 512) } else { (budget / 16).clamp(8, 512) },
            delta_ar_k,
            ebar: prim.split(',').any(|p| p.trim() == "eb-ar" || p.trim() == "ebar"),
            snapshot: std::env::var("INX_OE_SNAPSHOT").ok().filter(|s| !s.is_empty()),
            decay, layers, ghost, oracle,
        })
    }

    /// Physical pool size in tokens: the budget at the most sensitive CAL tier
    /// plus one eviction chunk of headroom.
    pub fn pool_tokens(&self, max_seq_len: usize) -> usize {
        let top = (self.budget as f32 * (1.0 + Tier::Code.s_k())) as usize;
        (top + self.chunk).min(max_seq_len)
    }

    /// Hot (full-precision) pool of layer `li` of `n`: the weighted budget at
    /// the most sensitive CAL tier plus one chunk of headroom.
    pub fn layer_pool_tokens(&self, li: usize, n: usize, max_seq_len: usize) -> usize {
        let w = self.layers.weight(li, n);
        let top = (self.budget as f32 * w * (1.0 + Tier::Code.s_k())).ceil() as usize;
        (top + 2 * self.chunk).max(self.sink + self.recent + 2 * self.chunk + 8).min(max_seq_len)
    }

    /// Ghost-tier groups for layer `li` of `n` (0 when the tier is off).
    pub fn layer_ghost_groups(&self, li: usize, n: usize) -> usize {
        if self.ghost <= 0.0 { return 0; }
        let toks = self.budget as f32 * self.layers.weight(li, n) * self.ghost;
        (toks.ceil() as usize).div_ceil(GHOST_GROUP).max(1)
    }
}

/// Host copies of the device signal accumulators, one value per position.
#[derive(Default)]
pub struct Signals {
    pub native: Vec<f32>,
    pub proxy: Vec<f32>,
    pub ir: Vec<f32>,
    /// Decayed attention mass per position (Heavy policy only).
    pub attn: Vec<f32>,
}

/// What the model provides; set once at load.
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    pub native_delta: bool,
    pub router: bool,
}

/// Normalisations shared by the policies.
fn max_norm(v: &[f32]) -> impl Fn(f32) -> f32 {
    let m = v.iter().copied().filter(|x| x.is_finite()).fold(0.0f32, f32::max);
    move |x| if m > 1e-12 { x / m } else { 0.0 }
}
fn minmax_norm(v: &[f32]) -> impl Fn(f32) -> f32 {
    let (mn, mx) = v.iter().copied().filter(|x| x.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    move |x| if mx - mn > 1e-12 { (x - mn) / (mx - mn) } else { x }
}

/// Host-side OpusEdge state for the resident sequence.
pub struct OpusEdge {
    pub cfg: OeConfig,
    pub caps: Capabilities,
    tier: Tier,
    /// EB-AR entropy buffer ε and the current compute fraction.
    entropy_buf: f32,
    compute: f32,
    rng: u64,
    snapshot: Option<std::io::BufWriter<std::fs::File>>,
    pub evicted_total: usize,
    pub events: usize,
    /// Attention layers sharing the counters (per-layer eviction sums them).
    pub n_attn: usize,
}

impl OpusEdge {
    pub fn new(cfg: OeConfig, caps: Capabilities) -> Self {
        let snapshot = cfg.snapshot.as_ref().and_then(|p| std::fs::File::create(p)
            .map_err(|e| eprintln!("[opusedge] snapshot {p}: {e}")).ok())
            .map(std::io::BufWriter::new);
        let tier = cfg.tier.unwrap_or(Tier::Chat);
        OpusEdge { cfg, caps, tier, entropy_buf: 0.0, compute: 1.0, rng: 0x9E37_79B9_7F4A_7C15,
                   snapshot, evicted_total: 0, events: 0, n_attn: 1 }
    }

    /// The policy actually used, after resolving `Auto` from the capabilities.
    pub fn effective_policy(&self) -> Policy {
        match self.cfg.policy {
            Policy::Auto => match (self.caps.native_delta, self.caps.router) {
                (true, true) => Policy::Gakv,
                (true, false) => Policy::SelKv,
                (false, true) => Policy::MoeImportance,
                (false, false) => Policy::DenseEvic,
            },
            p => p,
        }
    }

    /// CAL: classify the prompt unless a tier was fixed on the command line.
    pub fn set_prompt(&mut self, prompt: &str) {
        if self.cfg.tier.is_none() { self.tier = Tier::classify(prompt); }
    }
    pub fn tier(&self) -> Tier { self.tier }

    /// EB-AR (Eq. ebar): C = λ·H(P) + β·B. Called with the output entropy of
    /// each step; the buffer then scales the effective budget.
    pub fn wants_entropy(&self) -> bool { self.cfg.ebar }

    /// The reference EB-AR input for one step: −p·ln p of the chosen token
    /// (bounded by 1/e), not the full-distribution entropy.
    pub fn token_entropy_term(logits: &[f32], id: usize) -> f32 {
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = logits.iter().map(|&x| ((x as f64) - mx).exp()).sum();
        let p = logits.get(id).map_or(0.0, |&x| ((x as f64) - mx).exp() / z);
        if p > 1e-10 { (-p * p.ln()) as f32 } else { 0.0 }
    }

    pub fn observe_entropy(&mut self, h: f32) {
        // Reference EBAR: C_t = base·(1 − η·H); ε ← m·ε + (1 − m)·C_t;
        // compute = clamp(C_t + ε, c_min, base). η = 0.3, m = 0.85, c_min = 0.1.
        const ETA: f32 = 0.3;
        const M: f32 = 0.85;
        let c = 1.0 - ETA * h;
        self.entropy_buf = M * self.entropy_buf + (1.0 - M) * c;
        self.compute = (c + self.entropy_buf).clamp(0.1, 1.0);
    }

    /// Resident tokens to keep: budget scaled by CAL (τ_eff = τ·(1+S_k)) and,
    /// with EB-AR, by the entropy buffer (confident → shrink, uncertain → grow).
    pub fn effective_budget(&self) -> usize {
        let mut b = self.cfg.budget as f32 * (1.0 + self.tier.s_k()) / (1.0 + Tier::Chat.s_k());
        if self.cfg.ebar {
            // Keep budget in proportion to the EB-AR compute fraction, never
            // below half (the reference's c_min is a compute floor, not a KV one).
            b *= self.compute.max(0.5);
        }
        (b as usize).max(self.cfg.sink + self.cfg.recent + 8)
    }

    /// Choose `n` logical positions to evict from `resident` (ascending) for a
    /// sequence whose newest position is `pos`. Sinks and the recent window are
    /// never chosen (DenseEvic protected boundary).
    pub fn select_victims(&mut self, resident: &[usize], pos: usize, n: usize, sig: &Signals) -> Vec<usize> {
        let (policy, recent) = (self.effective_policy(), self.cfg.recent);
        let v = self.select_victims_with(resident, pos, n, sig, policy, recent);
        self.note_event();
        v
    }

    /// Count one eviction event (all layers of one chunk boundary).
    pub fn note_event(&mut self) { self.events += 1; }

    /// `select_victims` with an explicit policy and recent window (per-layer
    /// eviction: each layer has its own budget, window and possibly policy).
    pub fn select_victims_with(&mut self, resident: &[usize], pos: usize, n: usize, sig: &Signals,
                               policy: Policy, recent: usize) -> Vec<usize> {
        let sink = self.cfg.sink;
        let cand: Vec<usize> = resident.iter().copied()
            .filter(|&p| p >= sink && p + recent < pos)
            .collect();
        if cand.is_empty() || n == 0 { return Vec::new(); }
        let n = n.min(cand.len());
        let policy = if policy == Policy::Auto { self.effective_policy() } else { policy };
        let mut victims: Vec<usize> = match policy {
            Policy::Recency | Policy::Smsa => cand[..n].to_vec(), // oldest first
            Policy::Random => {
                let mut c = cand.clone();
                for i in 0..n {
                    self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17;
                    let j = i + (self.rng as usize) % (c.len() - i);
                    c.swap(i, j);
                }
                c.truncate(n);
                c
            }
            _ => {
                let score = self.scorer(policy, sig);
                let mut sc: Vec<(f32, usize)> = cand.iter().map(|&p| (score(p), p)).collect();
                // Lowest retention score first; ties → older first.
                sc.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1)));
                let margin = if sc.len() > n { sc[n].0 - sc[n - 1].0 } else { 0.0 };
                self.log_snapshot(pos, policy, margin, n);
                sc.into_iter().take(n).map(|x| x.1).collect()
            }
        };
        victims.sort_unstable();
        self.evicted_total += victims.len();
        victims
    }

    /// SMSA window (Eq. smsa_width): w = clamp(w_base / (Δ_mean·|A|), w_min, w_max).
    /// With no native Δ the window is the effective budget.
    pub fn smsa_window(&self, sig: &Signals, upto: usize) -> usize {
        let budget = self.effective_budget();
        if !self.caps.native_delta || upto == 0 { return budget; }
        let n = upto.min(sig.native.len());
        let mean = sig.native[..n].iter().sum::<f32>() / n.max(1) as f32;
        let w = (budget as f32 * 0.5) / mean.max(1e-3);
        (w as usize).clamp(self.cfg.recent.max(64), budget)
    }

    /// Delta-AR routing set: positions (beyond sinks + recent) whose Δ is in
    /// the top `k` of the resident history. Returns the positions to MASK.
    pub fn delta_ar_mask(&self, resident: &[usize], pos: usize, sig: &Signals) -> Vec<usize> {
        let k = self.cfg.delta_ar_k;
        if k == 0 { return Vec::new(); }
        let (sink, recent) = (self.cfg.sink, self.cfg.recent);
        let cand: Vec<usize> = resident.iter().copied().filter(|&p| p >= sink && p + recent < pos).collect();
        if cand.len() <= k { return Vec::new(); }
        let score = self.scorer(if self.caps.native_delta { Policy::SelKv } else { Policy::DenseEvic }, sig);
        let mut sc: Vec<(f32, usize)> = cand.iter().map(|&p| (score(p), p)).collect();
        sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut masked: Vec<usize> = sc[k..].iter().map(|x| x.1).collect();
        masked.sort_unstable();
        masked
    }

    /// Retention score per position, following the reference implementation:
    /// SelKV keeps the highest Δ (native when the model has recurrent layers,
    /// else Δ_proxy); the MoE runner combines 0.5·Δ/max(Δ) + 0.5·(1 − IR_entropy);
    /// GAKV is 0.8·minmax(Δ) + 0.2·minmax(router entropy).
    fn scorer<'a>(&self, policy: Policy, sig: &'a Signals) -> Box<dyn Fn(usize) -> f32 + 'a> {
        let at = |v: &[f32], p: usize| v.get(p).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
        let has_nat = self.caps.native_delta;
        let has_ir = self.caps.router;
        let delta: &'a [f32] = if has_nat && policy != Policy::DenseEvic { &sig.native } else { &sig.proxy };
        match policy {
            Policy::SelKv | Policy::DenseEvic => Box::new(move |p| at(delta, p)),
            Policy::MoeImportance => {
                let dn = max_norm(delta);
                Box::new(move |p| 0.5 * dn(at(delta, p))
                    + if has_ir { 0.5 * (1.0 - at(&sig.ir, p)) } else { 0.0 })
            }
            Policy::Gakv => {
                let dn = minmax_norm(delta);
                let rn = minmax_norm(&sig.ir);
                Box::new(move |p| 0.8 * dn(at(delta, p))
                    + if has_ir { 0.2 * rn(at(&sig.ir, p)) } else { 0.0 })
            }
            Policy::Heavy => Box::new(move |p| at(&sig.attn, p)),
            _ => Box::new(|_| 0.0),
        }
    }

    /// Reference SelKV keep set over a whole sequence of `n` tokens: the top
    /// `round(n·(1−ratio))` by retention score, token 0 always kept (BOS
    /// anchor). With `random`, a seeded random subset (seed 42) with token 0
    /// kept — the reference's baseline. Returns ascending positions.
    pub fn keep_set(&self, sig: &Signals, n: usize, ratio: f32, random: bool) -> Vec<usize> {
        let n_keep = ((n as f32 * (1.0 - ratio)).round() as usize).clamp(1, n);
        let mut keep: Vec<usize> = if random {
            let mut idx: Vec<usize> = (0..n).collect();
            let mut st: u64 = 42;
            for i in (1..n).rev() {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                idx.swap(i, (st as usize) % (i + 1));
            }
            idx.truncate(n_keep);
            idx
        } else {
            let score = self.scorer(self.effective_policy(), sig);
            let mut sc: Vec<(f32, usize)> = (0..n).map(|p| (score(p), p)).collect();
            sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            sc.into_iter().take(n_keep).map(|x| x.1).collect()
        };
        if !keep.contains(&0) { keep.push(0); }
        keep.sort_unstable();
        keep
    }

    fn log_snapshot(&mut self, pos: usize, policy: Policy, confidence: f32, n: usize) {
        if let Some(w) = self.snapshot.as_mut() {
            let action = if confidence < 0.9 { "Bypass" } else { "Reduce" };
            let _ = writeln!(w, "{{\"step\": {pos}, \"primitive\": \"{}\", \"confidence\": {confidence:.4}, \
                                 \"action\": \"{action}\", \"evicted\": {n}, \"tier_s_k\": {:.2}}}",
                             policy.name(), self.tier.s_k());
            let _ = w.flush();
        }
    }

    pub fn report(&self, resident: usize, logical: usize) -> String {
        format!("[opusedge] policy {} | tier S_k {:.2} | KV resident {resident}/{logical} tokens \
                 ({:.1}% reduction) | {} evicted/layer in {} events",
                self.effective_policy().name(), self.tier.s_k(),
                if logical > 0 { 100.0 * (1.0 - resident as f64 / logical as f64) } else { 0.0 },
                self.evicted_total / self.n_attn.max(1), self.events)
    }
}

/// Model shape for the analytical primitives.
#[derive(Clone, Copy, Debug)]
pub struct Shape { pub n_heads: usize, pub head_dim: usize, pub hidden: usize, pub state_dim: usize }

/// All-primitives audit over one sequence's live signals (mirrors the
/// reference `exercise_all`, but fed real telemetry: Δ from the forward pass,
/// router entropy from the router, output entropy from the logits). Primitives
/// that need data this engine does not collect are reported as such instead of
/// being run on synthetic inputs.
pub fn audit(oe: &OpusEdge, sig: &Signals, n: usize, shape: Shape, out_entropy: &[f32]) -> Vec<String> {
    let mut o = Vec::new();
    if n < 2 { return o; }
    let policy = oe.effective_policy();
    let delta: &[f32] = if oe.caps.native_delta && policy != Policy::DenseEvic { &sig.native[..n] } else { &sig.proxy[..n] };
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    o.push(format!("signal       Δ ({}) mean {:.4}, max {:.4}; router IR {}",
        if oe.caps.native_delta && policy != Policy::DenseEvic { "native" } else { "proxy" },
        mean(delta), delta.iter().cloned().fold(0.0, f32::max),
        if oe.caps.router { format!("mean {:.3}", mean(&sig.ir[..n])) } else { "n/a".into() }));
    // SelKV + quality ratio (reference: Σ Δ kept / Σ Δ of a random set of the same size).
    for r in [0.5f32, 0.875] {
        let k = oe.keep_set(sig, n, r, false);
        o.push(format!("SelKV        r={r:<5} kept {}/{n}  KV −{:.1}%", k.len(), 100.0 * (1.0 - k.len() as f32 / n as f32)));
    }
    {
        let k = oe.keep_set(sig, n, 0.5, false);
        let rn = oe.keep_set(sig, n, 0.5, true);
        let s = |idx: &[usize]| idx.iter().map(|&i| delta[i]).sum::<f32>();
        o.push(format!("SelKV        quality ratio (ΣΔ kept vs random, r=0.5) {:.3}", s(&k) / s(&rn).max(1e-12)));
    }
    for w in [64usize, 128, 256] {
        let e = w.min(n);
        o.push(format!("SMSA         w={w:<4} attention speedup {:.2}x  KV −{:.1}%", n as f32 / e as f32, 100.0 * (1.0 - e as f32 / n as f32)));
    }
    let k = 32.min(n);
    o.push(format!("Delta-AR     k={k} attention FLOPs −{:.1}%", 100.0 * (1.0 - k as f32 / n as f32)));
    // EB-DAR reservoir: E_t = Σ masked-out Δ + (1−β)·E_{t−1}, with the top-k causal mask.
    {
        let beta = 0.85f32;
        let (mut e, mut sum) = (0.0f32, 0.0f32);
        let mut top: Vec<f32> = Vec::new();
        let mut tot = 0.0f32;
        for t in 0..n {
            tot += delta[t];
            top.push(delta[t]);
            top.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            top.truncate(k);
            let attended: f32 = top.iter().sum();
            e = (tot - attended).max(0.0) + (1.0 - beta) * e;
            sum += e;
        }
        o.push(format!("EB-DAR       β=0.85 reservoir mean {:.4}", sum / n as f32));
    }
    // HeadDeactivate: tier budgets scaled to the model's head count.
    {
        let h = shape.n_heads.max(1);
        let (kl, km, kh) = if h == 32 { (4, 16, 24) } else {
            let kl = (h / 8).max(1); let km = (h / 2).max(kl + 1); let kh = ((h * 3) / 4).max(km + 1).min(h - 1);
            (kl, km, kh)
        };
        let act = |d: f32| if d < 0.05 { kl } else if d < 0.15 { km } else if d < 0.30 { kh } else { h };
        let m = delta.iter().map(|&d| act(d) as f32).sum::<f32>() / n as f32;
        o.push(format!("HeadDeact    mean {:.1}/{h} heads active  attention FLOPs −{:.1}%", m, 100.0 * (1.0 - m / h as f32)));
    }
    // StateCompress keep ratio γ(Δ).
    {
        let g = |d: f32| if d < 0.05 { 0.25 } else if d >= 0.30 { 1.0 } else { 0.25 + 0.75 * (d - 0.05) / 0.25 };
        let m = delta.iter().map(|&d| g(d)).sum::<f32>() / n as f32;
        o.push(format!("StateCompress mean keep {:.1}% of state channels  (−{:.1}%)", 100.0 * m, 100.0 * (1.0 - m)));
    }
    // ΔRank tier histogram.
    {
        let mut hist = [0usize; 4];
        for &d in delta { hist[if d < 0.05 { 0 } else if d < 0.20 { 1 } else if d < 0.50 { 2 } else { 3 }] += 1; }
        o.push(format!("ΔRank        rank 16/32/64/128 tokens: {}/{}/{}/{}", hist[0], hist[1], hist[2], hist[3]));
    }
    // GAKV thresholds (α = β = 0.5, θ = 0.3) and R-GAKV with the CAL modulator.
    if oe.caps.router {
        let dmax = delta.iter().cloned().fold(1e-10, f32::max);
        let imax = sig.ir[..n].iter().cloned().fold(1e-10, f32::max);
        let kept = |th: f32| (0..n).filter(|&i| !(delta[i] / dmax < th && sig.ir[i] / imax < th)).count();
        o.push(format!("GAKV         kept {}/{n}; R-GAKV (cal 0.15) kept {}/{n}", kept(0.3), kept(0.3 * 1.15)));
    } else {
        o.push("GAKV         n/a (no router in this model)".into());
    }
    // EB-AR on the real output entropies.
    if !out_entropy.is_empty() {
        let (mut eps, mut saved) = (0.0f32, 0.0f32);
        for &h in out_entropy {
            let c = 1.0 - 0.3 * h;
            eps = 0.85 * eps + 0.15 * c;
            saved += 1.0 - (c + eps).clamp(0.1, 1.0);
        }
        o.push(format!("EB-AR        compute −{:.1}% (mean −p·ln p {:.3})",
            100.0 * saved / out_entropy.len() as f32, mean(out_entropy)));
    }
    if oe.caps.native_delta {
        let pd = ((shape.state_dim as f32) * 0.25).max(1.0);
        o.push(format!("MPSR/SACT    projection {:.0}/{} state dims (compression {:.2})", pd, shape.state_dim, pd / shape.state_dim.max(1) as f32));
    }
    let tier = oe.tier();
    o.push(format!("CAL          tier S_k {:.2} → τ_eff = 0.5·(1+S_k) = {:.3}", tier.s_k(), 0.5 * (1.0 + tier.s_k())));
    // Composite (reference defaults: r=0.25, w=256, k=64, head_keep 0.75).
    {
        let attn = 1.0 - (64.min(n) as f32 / n as f32);
        let kv = 1.0 - 0.75 * (256.min(n) as f32 / n as f32);
        o.push(format!("Composite    FLOPs −{:.1}%  KV −{:.1}%  (SelKV+SMSA+Delta-AR+HeadDeact)",
            100.0 * (1.0 - (1.0 - attn) * 0.75), 100.0 * kv));
    }
    o.push("Pareto       96 configurations (6 ratios × 4 windows × 4 ranks); pick with `inx perplexity`".into());
    o.push("NDPA / IPSS / SSR  not measured: need attention scores / per-head activations / weight SVD".into());
    o
}

/// Telemetry kernels. Each launch handles `n_cols` tokens (1 in decode, the
/// chunk width in batched prefill); position of column c is `pos[c]` when
/// `per_col`, else `pos[0] + c`. All read positions from the device, so they
/// are safe inside a captured CUDA graph.
pub const OPUSEDGE_KERNEL: &str = r#"
__device__ __forceinline__ float oe_h2f(unsigned short h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

// Batched table update: pairs = [idx0, val0, idx1, val1, ...].
extern "C" __global__ void oe_scatter_i32(int* __restrict__ t, const int* __restrict__ pairs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[pairs[2 * i]] = pairs[2 * i + 1];
}

// MTP lookahead oracle: softmax attention mass of the drafter's query (one
// position ahead of the trunk) over its own f32 KV, added to mass[j] and
// summed over heads. One block per head; scores staged in `sc`.
extern "C" __global__ void oe_attn_mass_f32(
    const float* __restrict__ q, const float* __restrict__ k, const int* __restrict__ pos,
    int num_heads, int num_kv_heads, int head_dim, float scale,
    float* __restrict__ mass, float* __restrict__ sc, int max_len
) {
    __shared__ float qs[512];
    __shared__ float red[32];
    const int h = blockIdx.x, tid = threadIdx.x;
    const int kvh = h / (num_heads / num_kv_heads), kv_dim = num_kv_heads * head_dim;
    const int n = min(pos[0] + 1, max_len);
    for (int d = tid; d < head_dim; d += blockDim.x) qs[d] = q[h * head_dim + d];
    __syncthreads();
    float* s = sc + (size_t)h * max_len;
    float m = -1e30f;
    for (int j = tid; j < n; j += blockDim.x) {
        const float* kr = k + (size_t)j * kv_dim + kvh * head_dim;
        float a = 0.0f;
        for (int d = 0; d < head_dim; ++d) a += qs[d] * kr[d];
        a *= scale; s[j] = a; m = fmaxf(m, a);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int j = tid; j < n; j += blockDim.x) z += expf(s[j] - m);
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffff, z, o);
    if ((tid & 31) == 0) red[tid >> 5] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) z += red[w];
    const float inv = z > 0.0f ? 1.0f / z : 0.0f;
    for (int j = tid; j < n; j += blockDim.x) atomicAdd(&mass[j], expf(s[j] - m) * inv);
}

// Ghost demotion of up to 32 tokens of one layer into ghost group `grp`.
//   K: per-channel asymmetric int4 across the group's tokens (KIVI keys):
//      ks[(grp*kv_dim + c)*2] = {scale, min}; kq[(grp*32 + t)*kv_dim/2 + c/2].
//   V: per-token asymmetric int4 over 32-channel groups:
//      vs[((grp*32 + t)*(kv_dim/32) + c/32)*2] = {scale, min}.
// blockIdx.y = 0: K (one thread per channel pair), 1: V (one thread per
// (token, 32-channel group)). Unused rows of a partial group are zero-filled.
extern "C" __global__ void oe_ghost_demote(
    const unsigned short* __restrict__ k, const unsigned short* __restrict__ v,
    unsigned char* __restrict__ kq, float* __restrict__ ks,
    unsigned char* __restrict__ vq, float* __restrict__ vs,
    const int* __restrict__ src, int n_tok, int grp, int kv_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t g0 = (size_t)grp * 32;
    if (blockIdx.y == 0) {
        const int c = 2 * i;
        if (c >= kv_dim) return;
        float lo0 = 1e30f, hi0 = -1e30f, lo1 = 1e30f, hi1 = -1e30f;
        for (int t = 0; t < n_tok; ++t) {
            const size_t r = (size_t)src[t] * kv_dim;
            const float a = oe_h2f(k[r + c]), b = oe_h2f(k[r + c + 1]);
            lo0 = fminf(lo0, a); hi0 = fmaxf(hi0, a); lo1 = fminf(lo1, b); hi1 = fmaxf(hi1, b);
        }
        const float s0 = fmaxf((hi0 - lo0) / 15.0f, 1e-8f), s1 = fmaxf((hi1 - lo1) / 15.0f, 1e-8f);
        float* sc = ks + ((size_t)grp * kv_dim + c) * 2;
        sc[0] = s0; sc[1] = lo0; sc[2] = s1; sc[3] = lo1;
        for (int t = 0; t < 32; ++t) {
            unsigned char byte = 0;
            if (t < n_tok) {
                const size_t r = (size_t)src[t] * kv_dim;
                const int q0 = min(15, max(0, __float2int_rn((oe_h2f(k[r + c]) - lo0) / s0)));
                const int q1 = min(15, max(0, __float2int_rn((oe_h2f(k[r + c + 1]) - lo1) / s1)));
                byte = (unsigned char)(q0 | (q1 << 4));
            }
            kq[(g0 + t) * (kv_dim / 2) + c / 2] = byte;
        }
    } else {
        const int ng = kv_dim / 32;
        const int t = i / ng, cg = i % ng;
        if (t >= 32) return;
        float* sc = vs + ((g0 + t) * ng + cg) * 2;
        unsigned char* dq = vq + (g0 + t) * (kv_dim / 2) + cg * 16;
        if (t >= n_tok) { sc[0] = 0.0f; sc[1] = 0.0f; for (int b = 0; b < 16; ++b) dq[b] = 0; return; }
        const unsigned short* row = v + (size_t)src[t] * kv_dim + cg * 32;
        float lo = 1e30f, hi = -1e30f;
        for (int d = 0; d < 32; ++d) { const float x = oe_h2f(row[d]); lo = fminf(lo, x); hi = fmaxf(hi, x); }
        const float s = fmaxf((hi - lo) / 15.0f, 1e-8f);
        sc[0] = s; sc[1] = lo;
        for (int b = 0; b < 16; ++b) {
            const int q0 = min(15, max(0, __float2int_rn((oe_h2f(row[2 * b]) - lo) / s)));
            const int q1 = min(15, max(0, __float2int_rn((oe_h2f(row[2 * b + 1]) - lo) / s)));
            dq[b] = (unsigned char)(q0 | (q1 << 4));
        }
    }
}

// mode 0: pos[0] + c (decode), 1: pos[c] (per-column buffer), 2+: (mode-2) + c (base).
__device__ __forceinline__ int oe_pos(const int* pos, int mode, int c) {
    return mode == 0 ? pos[0] + c : mode == 1 ? pos[c] : (mode - 2) + c;
}
__device__ __forceinline__ float oe_block_sum(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Δ_proxy (Eq. proxy): acc[pos] += w * ||h_t - h_{t-1}|| / sqrt(d).
// Column c compares with column c-1 (or h_prev for c = 0). grid = n_cols.
extern "C" __global__ void oe_drift(const float* __restrict__ h, const float* __restrict__ h_prev,
                                    float* __restrict__ acc, const int* __restrict__ pos,
                                    int mode, int n_cols, int d, int max_pos, float w) {
    const int c = blockIdx.x;
    const float* cur = h + (size_t)c * d;
    const float* prv = (c == 0) ? h_prev : h + (size_t)(c - 1) * d;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float x = cur[i] - prv[i]; s += x * x; }
    s = oe_block_sum(s);
    if (threadIdx.x == 0) {
        const int p = oe_pos(pos, mode, c);
        if (p >= 0 && p < max_pos) acc[p] += w * sqrtf(s / (float)d);
    }
}
// h_prev <- last column (separate launch: oe_drift column 0 reads h_prev).
extern "C" __global__ void oe_keep_last(const float* __restrict__ h, float* __restrict__ h_prev,
                                        int n_cols, int d) {
    const float* last = h + (size_t)(n_cols - 1) * d;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < d; i += gridDim.x * blockDim.x)
        h_prev[i] = last[i];
}
// Router-Gated Importance, entropy form (Eq. ir_entropy): acc[pos] += w * H(g)/log(E),
// g = softmax of the router logits (sigmoid gates are normalised to sum 1).
// Low entropy = specialised routing = important. grid = n_cols.
extern "C" __global__ void oe_router(const float* __restrict__ logits, int n_expert,
                                     float* __restrict__ acc, const int* __restrict__ pos,
                                     int mode, int n_cols, int max_pos, int sigmoid_gate, float w) {
    const int c = blockIdx.x;
    const float* l = logits + (size_t)c * n_expert;
    __shared__ float smx;
    float mx = -1e30f;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    __shared__ float rmx[32];
    if ((threadIdx.x & 31) == 0) rmx[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)(blockDim.x >> 5); i++) mx = fmaxf(mx, rmx[i]);
        smx = mx;
    }
    __syncthreads();
    mx = smx;
    // Unnormalised weights u_e; H = log S - (sum u log u) / S with S = sum u.
    float su = 0.0f, sul = 0.0f;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        float u, lu;
        if (sigmoid_gate) { u = 1.0f / (1.0f + expf(-l[e])); lu = logf(fmaxf(u, 1e-30f)); }
        else              { lu = l[e] - mx; u = expf(lu); }
        su += u; sul += u * lu;
    }
    su = oe_block_sum(su);
    __syncthreads();
    sul = oe_block_sum(sul);
    if (threadIdx.x == 0) {
        const float H = logf(fmaxf(su, 1e-30f)) - sul / fmaxf(su, 1e-30f);
        const int p = oe_pos(pos, mode, c);
        if (p >= 0 && p < max_pos) acc[p] += w * H / logf((float)max(2, n_expert));
    }
}
// Native Δ (reference: mean |dt| over channels and layers): the SSM / DeltaNet
// step size dt = softplus(raw + bias); acc[pos] += w * mean_i dt_i.
extern "C" __global__ void oe_native(const float* __restrict__ raw, int stride,
                                     const float* __restrict__ bias, int has_bias, int n,
                                     float* __restrict__ acc, const int* __restrict__ pos,
                                     int mode, int n_cols, int max_pos, float w) {
    const int c = blockIdx.x;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x = raw[(size_t)c * stride + i] + (has_bias ? bias[i] : 0.0f);
        s += (x > 20.0f) ? x : log1pf(expf(x));
    }
    s = oe_block_sum(s);
    if (threadIdx.x == 0) {
        const int p = oe_pos(pos, mode, c);
        if (p >= 0 && p < max_pos) acc[p] += w * s / (float)n;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(policy: Policy) -> OeConfig {
        OeConfig { budget: 64, sink: 2, recent: 4, policy, tier: Some(Tier::Chat), chunk: 8,
                   delta_ar_k: 0, ebar: false, snapshot: None, decay: 1.0,
                   layers: LayerProfile::Flat, ghost: 0.0, oracle: 0.0 }
    }

    #[test]
    fn protected_boundary_and_lowest_scores() {
        let mut oe = OpusEdge::new(cfg(Policy::SelKv), Capabilities { native_delta: true, router: false });
        let resident: Vec<usize> = (0..20).collect();
        let mut sig = Signals { native: vec![1.0; 20], ..Default::default() };
        sig.native[7] = 0.1; sig.native[11] = 0.2; sig.native[1] = 0.0; sig.native[18] = 0.0;
        let v = oe.select_victims(&resident, 19, 2, &sig);
        assert_eq!(v, vec![7, 11], "sinks (0,1) and recent (16..19) are protected");
    }

    #[test]
    fn auto_policy_follows_capabilities() {
        let p = |n, r| OpusEdge::new(cfg(Policy::Auto), Capabilities { native_delta: n, router: r }).effective_policy();
        assert_eq!(p(true, true), Policy::Gakv);
        assert_eq!(p(true, false), Policy::SelKv);
        assert_eq!(p(false, true), Policy::MoeImportance);
        assert_eq!(p(false, false), Policy::DenseEvic);
    }

    #[test]
    fn recency_evicts_oldest_and_cal_scales_budget() {
        let mut oe = OpusEdge::new(cfg(Policy::Recency), Capabilities::default());
        let v = oe.select_victims(&(0..30).collect::<Vec<_>>(), 29, 3, &Signals::default());
        assert_eq!(v, vec![2, 3, 4]);
        let mut c = cfg(Policy::SelKv); c.tier = None;
        let mut oe = OpusEdge::new(c, Capabilities::default());
        oe.set_prompt("```rust\nfn main() {}\n``` fix this");
        assert_eq!(oe.tier(), Tier::Code);
        assert!(oe.effective_budget() > 64);
    }

    #[test]
    fn layer_profiles_average_one() {
        for prof in [LayerProfile::Flat, LayerProfile::Pyramid, LayerProfile::Inverse, LayerProfile::Split] {
            for n in [6usize, 16, 24, 32, 41] {
                let mean: f32 = (0..n).map(|l| prof.weight(l, n)).sum::<f32>() / n as f32;
                assert!((mean - 1.0).abs() < 1e-3, "{prof:?} n={n} mean {mean}");
            }
        }
        assert!(LayerProfile::Pyramid.weight(0, 10) > LayerProfile::Pyramid.weight(9, 10));
        assert!(LayerProfile::Inverse.weight(0, 10) < LayerProfile::Inverse.weight(9, 10));
        assert_eq!(LayerProfile::Split.policy_override(0, 9), Some(Policy::Recency));
        assert_eq!(LayerProfile::Split.policy_override(5, 9), None);
    }
}
