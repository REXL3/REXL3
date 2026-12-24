//! Device-resident-position CUDA graphs of the `deepseek_v41` decode step: `REXL3_DSV41_GRAPH=1`.
//!
//! # Why this design
//!
//! The family used to hand `pos` to its launchers **by value** at every position-taking kernel, so a capture baked one
//! position in. The fix that suggests itself — keep the `cudaGraph_t` alive and rewrite the moving arguments with
//! `cudaGraphExecKernelNodeSetParams` before each replay — was measured on the 40-layer pack: **295 calls a token,
//! `49.55 -> 31.07 tok/s` (−37%)**, every call a driver round trip on the host's critical path.
//!
//! So the position is not rewritten; it is **read on the device**. `gb_cuda::dsv4_attn::Dsv4StepPos` is one 16-byte
//! device block (`pos`, `rows`, `slot`, pad) that the model owns, rewrites with a single 16-byte `cudaMemcpyAsync` H2D
//! on the compute stream before each segment, and installs with
//! [`gb_cuda::dsv4_attn::set_step_pos`]. The `*_step` launchers hand its pointer to the same kernels the eager path
//! runs, which then compute `pos`, `(pos + rows) / ratio`, `pos / ratio`, `pos % win` and `pos - pos % ratio` on the
//! device — the identical integer arithmetic the host used to do — and a captured graph replays unchanged as positions
//! advance. There is no `SetParams`, no `cudaGraphKernelNodeGetParams`, and no host work per replay beyond the
//! `cudaGraphLaunch` itself.
//!
//! # The segments
//!
//! The trunk is split at the two **host** ops — the engram lookups on layers 1 and 14 (`Op::Engram`: a host mmap walk,
//! a dequantisation on the calling thread and an H2D upload). They cannot be captured, so a decode step is three
//! contiguous GPU-only segments, exactly as the op plan orders them:
//!
//! ```text
//! Segment 0: Embed .. layer 0's FFN HcPost          (~18 launches)
//! host:      Engram L1
//! Segment 1: layer 1 .. layer 13's FFN HcPost       (~230 launches)
//! host:      Engram L14
//! Segment 2: layer 14 .. layer 39 + head            (~460 launches)
//! ```
//!
//! The engram ops between segments run eagerly, in order, on the same stream; their gather runs while the previous
//! segment's kernels drain.
//!
//! # The key, and why it closes the launch list
//!
//! [`Key`] is `(seg, rows, head, phase, slot, bits, wb)`. With the position on the device, the only host values left in
//! a segment that can change between two steps are the ones derived from `pos`, and each is closed by one of these:
//!
//! | value | closed by |
//! |---|---|
//! | the compressor's launch list (`pool` / `pool_state` / group stores) | `phase = pos % lcm(ratios)` |
//! | the carry-over state slot `(slot % 32) * ratio + phase + t` | `phase` + `slot` |
//! | the pooling group counts `groups = (phase + rows) / ratio`, `rem` | `phase` + `rows` |
//! | the window ring slot / plane group row / index lengths | read on the device |
//! | the indexer's grid (`(n_pos + 3) / 4` blocks) | `wb`, the power-of-two bucket `n_pos` rounds up to |
//! | the router's top-p pruning, the candidate-block path | `bits`, and the saturation gate below |
//!
//! `wb` is the one deliberate capacity: the indexer's grid is sized for the bucket and the kernel reads the exact
//! `(pos + rows) / ratio` from the block, so every row it writes is the host's, and one graph serves every step whose
//! compressed length falls in the bucket. A bucket is at most one full grid of no-op blocks.
//!
//! # What disqualifies a step (each is a hard refusal, checked before anything is captured)
//!
//! * **Prefill.** `Mode::Prefill` mutates `rows` / `start_pos` / `host_ids` inside the op walk (the CED tail) and makes
//!   host readbacks. Only `Mode::Window` (decode and MTP verify) is captured.
//! * **A step wider than [`GRAPH_MAX_ROWS`].** A decode step is 1 row and an MTP verify step is `2..=8`; anything wider
//!   is a prefill shape.
//! * **More than one sequence.** The multi-sequence MLA arm loops `b.n_seq()` with per-sequence positions and
//!   `subview`s whose entry count changes the launch list. `n_seq == 1` only.
//! * **A streamed or non-resident expert layer.** `Op::MoeRoute` synchronises the stream and reads the picks back when
//!   `experts.streamed.is_some()`, and the generic grouped MoE does a `st.sync()` plus a host read of the expert offsets
//!   and then launches one segment per active expert — a launch list that changes with the router's picks. Graphs need
//!   the resident path (`moe_experts_resident*`, a fixed launch count).
//! * **An unsaturated compressed plane.** Below `(pos + rows) / max_ratio > index_topk` the prune branch decides whether
//!   the indexer launches at all and `n_cmp` grows with the position. Captures start at saturation, and the gate is the
//!   step's own **last** row: a `rows = 8` verify covers eight compressed lengths, and gating on `pos` alone baked the
//!   wrong `idx_len` for the step's tail.
//! * **A partly filled window ring.** Below `pos >= win` the window index builder takes its `split < win` arm and
//!   `idx_len` moves with the position.
//! * **Instrumentation.** `REXL3_DSV41_OP_TIMING` / `_OP_NAN` / `DUMP_*` add `st.sync()` calls or host reads inside the
//!   walk.
//! * **Tensor parallel.** An NCCL collective inside a capture is legal (NCCL >= 2.11 captures the group as a graph
//!   node) but only if every rank captures the same graph in the same order; a capture that fails on one rank and not
//!   the other would desynchronise a lockstep pair. `REXL3_DSV41_GRAPH_TP=1` opts in; the default refuses TP.
//! * **A compressor phase wider than [`PHASE_LIMIT`].** `pos % lcm(compress_ratio)` is the phase key; an `lcm` above 64
//!   would have to be truncated to stay in a `u8`, and a truncated phase keys two different compressor launch lists to
//!   one graph. That is refused by name (`Off::Phase`) rather than truncated.
//! * **A launch site that baked a position-derived value.** [`gb_cuda::dsv4_attn::step_baked`] is the fail-closed half
//!   of the device-position port: see the `dsv4_attn` section comment.
//!
//! # Policy
//!
//! First sighting of a key runs eagerly (warming the kernels' lazy setup), the second captures, every later one
//! replays. A capture that fails for any non-sticky reason is logged with its reason, marks the key eager for the rest
//! of the process, and the segment is re-run eagerly; only a sticky device error is returned as a launch error. The
//! cache is bounded ([`default_limit`]) and evicts its least-recently-replayed graph — after a stream drain, so no
//! `cudaGraphExecDestroy` can race a queued launch — rather than silently starving the widths an adaptive MTP schedule
//! visits.

use super::config::DeepseekV41Config;
use gb_cuda::graph::Graph;
use std::collections::HashMap;

/// The switch: `1` / `true` / `yes` / `on` or unset is **on**, anything else is off.
pub const ENV: &str = "REXL3_DSV41_GRAPH";
/// Lets a cache built with a group already attached capture the collectives. The served model builds its cache before the group is
/// attached, so a two-node group has its graphs on without this switch.
pub const ENV_TP: &str = "REXL3_DSV41_GRAPH_TP";

/// The most instantiated graphs ever kept at once, whatever the slot count ([`default_limit`]) or the switch says.
pub const GRAPH_LIMIT: usize = 512;

/// Segments of a decode step: the runs between the Engram ops.
const STEP_SEGMENTS: usize = 3;

/// The graphs kept at once: one length bucket's whole set, every segment at every width ([`GRAPH_MAX_ROWS`]) and compressor phase, for
/// each sequence slot. One sequence on this model is 48.
///
/// A sequence that outgrows its bucket needs a new set. A larger cache keeps the old ones for a sequence that comes back to that length,
/// but recording them again costs about a millisecond each, while keeping them holds host and driver memory: a varied session with 192
/// allowed ran a tight box down to 0.76 GiB free. 48 and 96 record the same graphs, over a 7,000-token reply too, at the same speed.
fn default_limit(lcm: usize, slots: usize) -> usize {
    (STEP_SEGMENTS * GRAPH_MAX_ROWS * lcm * slots.max(1)).min(GRAPH_LIMIT)
}

/// `REXL3_DSV41_GRAPH_LIMIT`: the graphs kept at once, `1..=512`, in place of [`default_limit`]. It changes which steps replay, never
/// their results.
pub const ENV_LIMIT: &str = "REXL3_DSV41_GRAPH_LIMIT";

/// The limit `v` asks for: a whole number in `1..=GRAPH_LIMIT`, else `default`.
fn limit_from(v: Option<&str>, default: usize) -> usize {
    v.and_then(|v| v.trim().parse().ok()).filter(|n| (1..=GRAPH_LIMIT).contains(n)).unwrap_or(default)
}

/// The widest `rows` a decode step may take and still be captured: 1 is serial decode, `2..=8` is MTP verify (the
/// drafter's `block_size` — and so the trunk verify width — is at most eight rows).
pub const GRAPH_MAX_ROWS: usize = 8;

/// The widest compressor phase `lcm(compress_ratio)` a phase key may carry. Above it the graphs are refused: a
/// truncated phase would key two different compressor launch lists to one graph — a wrong graph, not a slow one.
pub const PHASE_LIMIT: usize = 64;

fn env_on(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1" | "true" | "yes" | "on"))
}

/// `REXL3_DSV41_GRAPH`: on / off when set (`None` when unset). Unset means **on**, in a tensor-parallel group
/// too (see [`ENV_TP`]).
fn env_requested() -> Option<bool> {
    std::env::var(ENV).ok().map(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
}

/// What identifies one captured segment: every host value in its launches that is not read from the step block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// Which of the three GPU-only segments.
    pub seg: u8,
    /// Rows in the step (1 serial decode, 2..=8 MTP verify).
    pub rows: u16,
    /// `Head::AllRows` vs `Head::LastRow`.
    pub head: u8,
    /// `pos % lcm(ratios)`: the compressor's launch list and the carry-over state slot.
    pub phase: u8,
    /// The sequence slot (`slot % 32` picks the carry-over state row).
    pub slot: u16,
    /// Bit 0: the router prunes by a top-p below 1. Bit 1: a q4 window ring (a different store kernel). Bit 2: an image
    /// mask row is present.
    pub bits: u8,
    /// `log2` of the compressed-length bucket the indexer's grid is sized for.
    pub wb: u8,
}

/// One instantiated segment graph: `cudaGraphLaunch` only.
pub struct SegGraph {
    g: Graph,
    /// The position the capture ran at (the second sighting of the key), a diagnostic.
    pub pos0: usize,
}

impl SegGraph {
    /// Replay on `stream`. One `cudaGraphLaunch`; no parameter is rewritten.
    pub fn replay(&self, stream: &gb_cuda::rt::Stream) -> Result<(), gb_cuda::rt::CudaError> {
        self.g.launch(stream)
    }
}

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub captures: u64,
    pub replays: u64,
    pub eager: u64,
    pub fallbacks: u64,
    pub evictions: u64,
    pub capture_ms: f64,
    pub last_failure: Option<String>,
}

/// Why the graphs are not in force, for the boot line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Off {
    /// `REXL3_DSV41_GRAPH=0` (the single-rank default is on).
    Unset,
    /// `REXL3_DSV41_GRAPH=1` with a TP group and no `REXL3_DSV41_GRAPH_TP=1`.
    Tp,
    /// A TP transport whose exchanges cannot be captured (CUDA-IPC rings).
    Transport,
    /// `lcm(compress_ratio)` is wider than [`PHASE_LIMIT`]: the phase key cannot close the compressor's launch list.
    Phase,
}

impl Off {
    pub fn name(self) -> &'static str {
        match self {
            Off::Unset => "unset",
            Off::Tp => "tp",
            Off::Transport => "transport",
            Off::Phase => "phase_lcm_too_wide",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// First sighting of the key: run eagerly, and capture next time.
    Warmup,
    /// Second sighting: capture.
    Capture,
    /// A graph exists: replay it.
    Replay,
    /// A previous attempt failed: always run eagerly.
    Eager,
}

enum Slot {
    Seen,
    Ready(Box<SegGraph>, u64),
    Eager,
}

/// The decode step's segmented graph cache.
pub struct TrunkGraphs {
    pub on: bool,
    pub off: Off,
    pub tp_ok: bool,
    /// The window ring's slots (`pos % win` is the ring slot a decode writes).
    win: usize,
    /// `lcm` of the trunk layers' `compress_ratio` values: `pos % lcm` closes the compressor's launch list.
    lcm: usize,
    /// `max` ratio: the saturation gate.
    max_ratio: usize,
    topk: usize,
    slots: HashMap<Key, Slot>,
    /// Instantiated graphs kept at once ([`ENV_LIMIT`]).
    limit: usize,
    /// Monotone step counter the LRU timestamps are taken from (one bump a decode step).
    lru_tick: u64,
    /// The drafter's round-graph shapes seen so far, for the `/metrics` draft counters ([`Self::note_draft_shape`]).
    draft_seen: HashMap<(u16, bool, bool, u16), u64>,
    pub stats: Stats,
    /// The drafter's own round-graph counters (`DsparkGpu::round_graphs`): a round's first sighting captures, every
    /// later one replays, and a round that never captured (graphs off, a refusal, a non-capturable shape) is eager.
    pub draft: DraftStats,
}

/// The drafter's round-graph counters, reported beside the trunk's (`rexl3_draft_graph_*` on `/metrics`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DraftStats {
    pub replays: u64,
    pub captures: u64,
    pub eager: u64,
}

/// The shape facts the cache keys on, without a whole config (the tests build one directly).
#[derive(Clone, Debug)]
pub struct Params {
    /// `compress_ratio` of every trunk layer that compresses (1s are ignored: they never change the phase).
    pub ratios: Vec<usize>,
    /// The sliding window's ring slots.
    pub win: usize,
    /// `indexer.topk`.
    pub topk: usize,
}

impl Params {
    pub fn of(cfg: &DeepseekV41Config, layers: usize) -> Self {
        Params {
            ratios: (0..layers).map(|l| cfg.compress.ratio(l) as usize).collect(),
            win: cfg.sliding_window.max(1),
            topk: cfg.indexer.topk.max(1),
        }
    }
}

impl TrunkGraphs {
    pub fn new(cfg: &DeepseekV41Config, layers: usize, slots: usize, tp_active: bool, tp_capturable: bool) -> Self {
        Self::with_params(Params::of(cfg, layers), slots, tp_active, tp_capturable)
    }

    /// [`Self::new`] over an explicit [`Params`].
    pub fn with_params(p: Params, slots: usize, tp_active: bool, tp_capturable: bool) -> Self {
        let env = env_requested();
        let tp_ok = env_on(ENV_TP);
        let mut lcm = 1usize;
        let mut max_ratio = 1usize;
        for r in p.ratios.iter().copied() {
            if r > 1 {
                max_ratio = max_ratio.max(r);
                lcm = lcm_of(lcm, r);
            }
        }
        let (on, off) = if env == Some(false) {
            (false, Off::Unset)
        } else if lcm > PHASE_LIMIT {
            // never silently truncate the phase: a truncated key would replay a graph whose compressor launch list is
            // another position's (a wrong result). Refusing by name costs the graphs, not the answers.
            (false, Off::Phase)
        } else if tp_active && !tp_capturable {
            (false, Off::Transport)
        } else if tp_active && !tp_ok {
            (false, Off::Tp)
        } else {
            (true, Off::Unset)
        };
        TrunkGraphs {
            on,
            off,
            tp_ok,
            win: p.win.max(1),
            lcm,
            max_ratio,
            topk: p.topk.max(1),
            slots: HashMap::new(),
            limit: limit_from(std::env::var(ENV_LIMIT).ok().as_deref(), default_limit(lcm, slots)),
            stats: Stats::default(),
            lru_tick: 0,
            draft_seen: HashMap::new(),
            draft: DraftStats::default(),
        }
    }

    /// Whether the compressed plane has filled for **every row of the step**: from here each layer's `n_cmp` is
    /// `index_topk`, so `idx_len` and the fill-vs-indexer branch stop moving with the position.
    ///
    /// The gate is the step's own last row, `(pos + rows) / max_ratio > topk`: a step occupies `pos .. pos + rows`, and
    /// gating on `(pos + 1) / max_ratio` alone let a `rows = 8` verify start one row before the plane filled and baked a
    /// different `idx_len` into the graph. The strict `>` keeps one position of margin on the clamp, so the capture never
    /// lands on the exact `n_cmp == topk` boundary (`pos = 1023 / 1024` at `topk = 512, ratio = 2`).
    pub fn saturated(&self, pos: usize, rows: usize) -> bool {
        (pos + rows.max(1)) / self.max_ratio > self.topk
    }

    /// The window ring has filled: `split` is `win` from here, so `idx_len` no longer moves with the position.
    pub fn window_full(&self, pos: usize) -> bool {
        pos >= self.win
    }

    /// The boot line (`event=dsv41_graph`).
    pub fn boot_line(&self) -> String {
        format!(
            "on={} off={} tp_ok={} win={} lcm={} max_ratio={} topk={} limit={}",
            self.on,
            self.off.name(),
            self.tp_ok,
            self.win,
            self.lcm,
            self.max_ratio,
            self.topk,
            self.limit
        )
    }

    /// `pos % lcm`: the compressor's phase.
    pub fn phase(&self, pos: usize) -> u8 {
        (pos % self.lcm.max(1)) as u8
    }

    pub fn decide(&mut self, key: Key) -> Decision {
        match self.slots.get_mut(&key) {
            Some(Slot::Ready(_, _)) => Decision::Replay,
            Some(Slot::Eager) => Decision::Eager,
            Some(Slot::Seen) => Decision::Capture,
            None => {
                self.slots.insert(key, Slot::Seen);
                Decision::Warmup
            }
        }
    }

    pub fn mark_failed(&mut self, key: Key, why: String) {
        self.slots.insert(key, Slot::Eager);
        self.stats.fallbacks += 1;
        self.stats.last_failure = Some(why);
    }

    pub fn mark_ready(&mut self, key: Key, g: SegGraph) {
        self.lru_tick += 1;
        let tick = self.lru_tick;
        self.slots.insert(key, Slot::Ready(Box::new(g), tick));
        self.stats.captures += 1;
    }

    pub fn graph(&self, key: Key) -> Option<&SegGraph> {
        match self.slots.get(&key) {
            Some(Slot::Ready(g, _)) => Some(g),
            _ => None,
        }
    }

    /// Stamp a replayed key so the LRU sees it as live.
    pub fn touch(&mut self, key: Key) {
        self.lru_tick += 1;
        let tick = self.lru_tick;
        if let Some(Slot::Ready(_, t)) = self.slots.get_mut(&key) {
            *t = tick;
        }
    }

    pub fn ready_len(&self) -> usize {
        self.slots.values().filter(|s| matches!(s, Slot::Ready(..))).count()
    }

    /// Room for one more instantiated graph.
    pub fn has_room(&self) -> bool {
        self.ready_len() < self.limit
    }

    /// Make room by dropping the least-recently-replayed graph, or report that there is none to drop.
    ///
    /// A `cudaGraphExecDestroy` of a graph that a queued launch may still be executing is not a thing to gamble on, so
    /// this drains `st` first: an eviction only ever makes way for a capture, so one stream drain
    /// there is cheaper than a stale-graph fault. The evicted key reverts to `Seen`, so its shape re-warms and captures
    /// again instead of starving for the rest of the process.
    pub fn evict_lru(&mut self, st: &gb_cuda::rt::Stream) -> bool {
        let victim = self
            .slots
            .iter()
            .filter_map(|(k, s)| match s {
                Slot::Ready(_, t) => Some((*t, *k)),
                _ => None,
            })
            .min_by_key(|(t, _)| *t)
            .map(|(_, k)| k);
        let Some(victim) = victim else { return false };
        if st.sync().is_err() {
            return false;
        }
        if matches!(self.slots.insert(victim, Slot::Seen), Some(Slot::Ready(..))) {
            self.stats.evictions += 1;
        }
        true
    }

    /// Note one drafter round: its graph shape's first sighting captures, later ones replay, and a round whose graphs
    /// are off runs eagerly. The shape is `DsparkGpu`'s own round key (`slot`, `seeded`, `keyed`, `walk_rows`), so the
    /// three counters mirror the drafter's `round_graphs` exactly.
    pub fn note_draft_shape(&mut self, slot: usize, seeded: bool, keyed: bool, walk_rows: usize, graphs_on: bool) {
        if !graphs_on {
            self.draft.eager += 1;
            return;
        }
        let k = ((slot % 32) as u16, seeded, keyed, walk_rows as u16);
        match self.draft_seen.get_mut(&k) {
            Some(_) => self.draft.replays += 1,
            None => {
                self.draft_seen.insert(k, 1);
                self.draft.captures += 1;
            }
        }
    }

    pub fn win(&self) -> usize {
        self.win
    }

    /// Emit the boot line once per process (`event=dsv41_graph`).
    pub fn log_boot(&self) {
        use std::sync::atomic::{AtomicBool, Ordering};
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!("rexl3 event=dsv41_graph {}", self.boot_line());
        }
    }

    /// The telemetry `backend.rs` reports.
    pub fn telemetry(&self) -> gb_engine::GraphTelemetry {
        if !self.on {
            return gb_engine::GraphTelemetry::NoGraphs;
        }
        gb_engine::GraphTelemetry::Counted(gb_engine::GraphCounters {
            replays: self.stats.replays,
            captures: self.stats.captures,
            eager_windows: self.stats.eager,
            capture_failures: self.stats.fallbacks,
            evictions: self.stats.evictions,
            capture_ms: self.stats.capture_ms,
            draft_replays: self.draft.replays,
            draft_captures: self.draft.captures,
            draft_eager: self.draft.eager,
        })
    }
}

fn lcm_of(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return a.max(b);
    }
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    a / x * b
}

/// The GPU-only runs of `plan`: the op ranges between the engram ops (exclusive of them), which are the host work that
/// splits a decode step into segments.
pub fn segment_bounds(plan: &[super::ops::Op]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut start = 0usize;
    for (i, op) in plan.iter().enumerate() {
        if matches!(op, super::ops::Op::Engram { .. }) {
            if i > start {
                v.push((start, i));
            }
            start = i + 1;
        }
    }
    if start < plan.len() {
        v.push((start, plan.len()));
    }
    v
}

/// A human-readable capture failure.
pub fn describe<E: std::fmt::Display>(e: &gb_cuda::graph::CaptureError<E>) -> String {
    match e {
        gb_cuda::graph::CaptureError::Refused(c) => format!("the runtime refused the capture: {c}"),
        gb_cuda::graph::CaptureError::Closure(m) => format!("a launch failed while capturing: {m}"),
    }
}

/// Whether a capture failure must be treated as a device fault (it then propagates as a launch error).
pub fn capture_failure_is_fatal<E>(e: &gb_cuda::graph::CaptureError<E>) -> bool {
    e.fatal().is_some()
}

/// Instantiate a captured segment and store it under `key`.
pub fn finish_capture(
    cap: gb_cuda::graph::Capture,
    key: Key,
    pos: usize,
    started: std::time::Instant,
    graphs: &mut TrunkGraphs,
) -> Result<(), String> {
    match cap.finish::<gb_cuda::rt::CudaError>(Ok(())) {
        Ok(g) => {
            // one node per launched kernel plus the memsets/copies the walk enqueued; the count is what the log reports
            graphs.stats.capture_ms += started.elapsed().as_secs_f64() * 1e3;
            graphs.mark_ready(key, SegGraph { g, pos0: pos });
            Ok(())
        }
        Err(e) => {
            let why = describe(&e);
            let fatal = capture_failure_is_fatal(&e);
            graphs.mark_failed(key, format!("seg {} pos {pos}: {why}", key.seg));
            if fatal {
                Err(why)
            } else {
                Ok(())
            }
        }
    }
}

/// Everything one decode step contributes to a key, plus the disqualifiers that are not in it.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub pos: usize,
    pub rows: usize,
    pub slot: usize,
    /// `Head::AllRows` (1) vs `Head::LastRow` (0).
    pub head: u8,
    /// Bit 0: the router prunes by a top-p below 1. Bit 1: a q4 window ring. Bit 2: an image mask row is present.
    pub bits: u8,
}

/// Why a step may not be captured or replayed, or `None` when it is eligible. Checked once a step, before the first
/// segment; the answer is the same for all three segments.
#[must_use]
pub fn ineligible(graphs: &TrunkGraphs, step: &Step) -> Option<&'static str> {
    if !graphs.on {
        return Some("graphs off");
    }
    if step.rows == 0 || step.rows > GRAPH_MAX_ROWS {
        return Some("rows outside 1..=8");
    }
    if step.pos < 2 {
        return Some("pos < 2");
    }
    if gb_cuda::dsv4_attn::step_baked() {
        return Some("a launch site baked a position-derived value (see dsv4_attn::note_baked_pos_value)");
    }
    None
}

/// The key of `seg` for `step`. `wb` is the step's compressed-length bucket (`gb_cuda::dsv4_attn::step_wb`), the same
/// value every layer of the segment sizes its indexer grid for. Below saturation, two sentinel `wb` buckets separate the
/// fill-all (`pos + rows <= topk`, `wb = 254`) and half-fill/half-index (`topk < pos + rows <= max_ratio * topk`,
/// `wb = 253`) regimes cleanly so short-context prompts (`pos = 2..1023`) capture and replay CUDA graphs identically.
pub fn key_for(graphs: &TrunkGraphs, seg: u8, step: &Step, wb: u8) -> Key {
    let eff_wb = if !graphs.saturated(step.pos, step.rows) {
        if step.pos + step.rows.max(1) <= graphs.topk {
            254
        } else {
            253
        }
    } else {
        wb
    };
    Key {
        seg,
        rows: step.rows as u16,
        head: step.head,
        phase: graphs.phase(step.pos),
        slot: (step.slot % 32) as u16,
        bits: step.bits,
        wb: eff_wb,
    }
}

/// What the walk does at op `i`.
pub enum Act {
    /// Enqueue the op as usual.
    Run,
    /// Skip it: the segment's graph was launched (or is being captured).
    Skip,
    /// The capture at the end of this segment failed; stop and re-run the whole step eagerly from `from`.
    Retry(usize),
}

/// The op-walk's segment bookkeeping: opens a capture at a segment's first op, replays a ready segment's graph in one
/// `cudaGraphLaunch`, and closes the capture at the segment's last op.
pub struct Walker {
    segs: Vec<(usize, usize)>,
    /// Index into `segs` of the segment being walked.
    seg: usize,
    /// While `Some`, every op before this index belongs to a segment whose graph was just launched.
    replaying_to: Option<usize>,
    /// The open capture, and the key it will be stored under.
    cap: Option<gb_cuda::graph::Capture>,
    cap_key: Option<Key>,
    cap_pos: usize,
    cap_started: std::time::Instant,
    /// Ops skipped because their segment is mid-capture.
    capturing_to: Option<usize>,
}

impl Walker {
    pub fn new(plan: &[super::ops::Op]) -> Self {
        Self {
            segs: segment_bounds(plan),
            seg: 0,
            replaying_to: None,
            cap: None,
            cap_key: None,
            cap_pos: 0,
            cap_started: std::time::Instant::now(),
            capturing_to: None,
        }
    }

    /// The segment containing op `i`, if `i` is its first op.
    fn starts(&self, i: usize) -> Option<(usize, (usize, usize))> {
        self.segs.iter().enumerate().find(|(_, (a, _))| *a == i).map(|(k, r)| (k, *r))
    }

    /// Decide at the op `i` of `step`. `st` is the compute stream. Returns what the walk does there.
    pub fn at(
        &mut self,
        i: usize,
        st: &gb_cuda::rt::Stream,
        graphs: &mut TrunkGraphs,
        step: &Step,
        wb: u8,
        head_disq: Option<&'static str>,
    ) -> Act {
        if let Some(to) = self.replaying_to {
            if i < to {
                return Act::Skip;
            }
            self.replaying_to = None;
        }
        if let Some(to) = self.capturing_to {
            if i < to {
                // The capture is open: the op must enqueue into it, or the graph misses it.
                return Act::Run;
            }
            self.capturing_to = None;
        }
        let Some((k, (_, end))) = self.starts(i) else { return Act::Run };
        self.seg = k;
        if head_disq.is_some() || ineligible(graphs, step).is_some() {
            graphs.stats.eager += 0; // counted by the caller
            return Act::Run;
        }
        let key = key_for(graphs, k as u8, step, wb);
        match graphs.decide(key) {
            Decision::Warmup => Act::Run,
            Decision::Eager => {
                graphs.stats.eager += 1;
                Act::Run
            }
            Decision::Replay => match graphs.graph(key) {
                Some(g) => {
                    // replay is the graph's only call; borrow it, then stamp the key so the LRU knows it is live
                    let res = g.replay(st);
                    match res {
                        Ok(()) => {
                            graphs.stats.replays += 1;
                            graphs.touch(key);
                            self.replaying_to = Some(end);
                            Act::Skip
                        }
                        Err(e) => {
                            let why = format!("seg {k} replay failed: {e}");
                            graphs.mark_failed(key, why);
                            Act::Run
                        }
                    }
                }
                None => Act::Run,
            },
            Decision::Capture => {
                if !graphs.has_room() && !graphs.evict_lru(st) {
                    graphs.stats.eager += 1;
                    return Act::Run;
                }
                match gb_cuda::graph::Graph::begin(st) {
                    Ok(cap) => {
                        self.cap = Some(cap);
                        self.cap_key = Some(key);
                        self.cap_pos = step.pos;
                        self.cap_started = std::time::Instant::now();
                        self.capturing_to = Some(end);
                        Act::Run
                    }
                    Err(e) => {
                        graphs.mark_failed(key, format!("seg {k}: capture refused: {e}"));
                        Act::Run
                    }
                }
            }
        }
    }

    /// At the last op of a segment: close an open capture, then replay it once. A stream capture records the
    /// launches without running them, so the step's own segment has to be replayed to produce its outputs.
    pub fn leave(&mut self, i: usize, st: &gb_cuda::rt::Stream, graphs: &mut TrunkGraphs) -> Act {
        if let Some(to) = self.capturing_to {
            if i + 1 == to {
                self.capturing_to = None;
                if let (Some(cap), Some(key)) = (self.cap.take(), self.cap_key.take()) {
                    let start = self.cap_pos;
                    let before = graphs.stats.captures;
                    match finish_capture(cap, key, start, self.cap_started, graphs) {
                        Ok(()) => {
                            if graphs.stats.captures > before {
                                let replayed = matches!(graphs.graph(key), Some(g) if g.replay(st).is_ok());
                                if replayed {
                                    graphs.stats.replays += 1;
                                } else {
                                    graphs.mark_failed(key, format!("seg {} first replay failed", key.seg));
                                    return Act::Retry(self.segs[self.seg].0);
                                }
                            }
                        }
                        Err(_) => return Act::Retry(self.segs[self.seg].0),
                    }
                }
            }
        }
        Act::Run
    }

    /// Abandon any open capture (a step that failed mid-walk). The launches went nowhere.
    pub fn abandon(&mut self) {
        self.cap = None;
        self.capturing_to = None;
        self.replaying_to = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 1214 pack's trunk: two compressing ratios (the `ratio = 1` source layers and the `ratio = 2` ones), a
    /// 128-slot sliding window and a 512-wide indexer. The tests below only assert relations, never these numbers.
    fn params() -> Params {
        Params { ratios: vec![1, 2, 1, 2], win: 128, topk: 512 }
    }

    fn graphs() -> TrunkGraphs {
        TrunkGraphs::with_params(params(), 1, false, true)
    }

    #[test]
    fn the_graph_limit_is_one_length_buckets_set_a_slot() {
        assert_eq!(default_limit(2, 1), 48, "three segments, eight widths, two phases");
        assert_eq!(default_limit(2, 4), 192);
        assert_eq!((default_limit(2, 0), default_limit(64, 32)), (48, GRAPH_LIMIT));
        for (v, want) in [(None, 48), (Some("96"), 96), (Some(" 1 "), 1), (Some("512"), 512)] {
            assert_eq!(limit_from(v, 48), want, "{v:?}");
        }
        for v in ["0", "513", "-1", "many", ""] {
            assert_eq!(limit_from(Some(v), 48), 48, "{v:?} is refused");
        }
    }

    #[test]
    fn the_phase_is_the_position_modulo_the_lcm_of_the_compress_ratios() {
        let g = graphs();
        assert_eq!(g.lcm, 2);
        for pos in [0usize, 1, 2, 3, 4095, 4096, 262_143] {
            assert_eq!(g.phase(pos) as usize, pos % 2, "pos {pos}");
        }
    }

    #[test]
    fn the_saturation_gate_is_the_compressed_plane_filling_for_the_whole_step() {
        let g = graphs();
        let (topk, max_ratio) = (g.topk, g.max_ratio);
        // (pos + rows) / max_ratio > topk  <=>  pos + rows > topk * max_ratio
        let edge = topk * max_ratio;
        assert!(!g.saturated(0, 1));
        assert!(!g.saturated(edge - 2, 1));
        assert!(!g.saturated(edge, 1), "the exact boundary is left eager");
        assert!(g.saturated(edge + 1, 1));
        // the last row of the step is what gates it: a rows = 8 verify fills eight compressed lengths, so it saturates
        // eight positions earlier than a rows = 1 decode
        assert!(!g.saturated(edge - 7, 8));
        assert!(g.saturated(edge - 6, 8));
    }

    #[test]
    fn a_rows_eight_verify_step_is_eligible_and_a_wider_one_is_not() {
        let mut g = graphs();
        g.on = true;
        let at = |rows: usize| Step { pos: 100_000, rows, slot: 0, head: 1, bits: 0 };
        assert_eq!(ineligible(&g, &at(1)), None);
        assert_eq!(ineligible(&g, &at(8)), None, "rows = 8 is the MTP verify width the graphs must cover");
        assert_eq!(ineligible(&g, &at(9)), Some("rows outside 1..=8"));
        assert_eq!(ineligible(&g, &at(0)), Some("rows outside 1..=8"));
    }

    #[test]
    fn a_phase_wider_than_the_limit_refuses_the_graphs_instead_of_truncating_it() {
        // ratios whose lcm is 72: 8 and 9 (nothing in the pack today, but the refusal is what keeps a truncated phase
        // from keying one graph to two different compressor launch lists)
        let wide = Params { ratios: vec![8, 9], win: 128, topk: 512 };
        let g = TrunkGraphs::with_params(wide, 1, false, true);
        if env_requested() != Some(false) {
            assert!(!g.on, "lcm 72 > 64 refuses the graphs");
            assert_eq!(g.off, Off::Phase, "refused by name, not truncated");
            assert_eq!(g.lcm, 72, "the lcm is kept whole, never truncated to 64");
        }
    }

    #[test]
    fn the_draft_counters_mirror_the_drafters_first_sighting_policy() {
        let mut g = graphs();
        g.note_draft_shape(0, true, false, 4, true);
        g.note_draft_shape(0, true, false, 4, true);
        g.note_draft_shape(1, true, false, 4, true);
        g.note_draft_shape(0, true, false, 4, false);
        assert_eq!((g.draft.captures, g.draft.replays, g.draft.eager), (2, 1, 1));
    }

    #[test]
    fn the_window_is_full_from_the_ring_width_on() {
        let g = graphs();
        let win = g.win;
        assert!(!g.window_full(win - 1));
        assert!(g.window_full(win));
    }

    #[test]
    fn a_key_is_warmed_then_captured_and_a_failed_capture_leaves_it_eager() {
        let mut g = graphs();
        let k = Key { seg: 1, rows: 1, head: 1, phase: 0, slot: 0, bits: 0, wb: 10 };
        assert_eq!(g.decide(k), Decision::Warmup);
        assert_eq!(g.decide(k), Decision::Capture);
        // a capture that failed is never retried: the key runs eagerly for the rest of the process
        g.mark_failed(k, "probe".into());
        assert_eq!(g.decide(k), Decision::Eager);
        assert_eq!(g.stats.fallbacks, 1);
    }

    #[test]
    fn every_key_field_separates_two_steps_that_differ_in_it() {
        // rows / head / phase / slot / bits / wb / seg all move the launch list or a baked shape, so each must key
        let base = Key { seg: 0, rows: 1, head: 1, phase: 0, slot: 0, bits: 0, wb: 10 };
        let variants = [
            Key { seg: 1, ..base },
            Key { rows: 2, ..base },
            Key { head: 0, ..base },
            Key { phase: 1, ..base },
            Key { slot: 3, ..base },
            Key { bits: 4, ..base },
            Key { wb: 11, ..base },
        ];
        for v in variants {
            assert_ne!(v, base, "{v:?}");
        }
    }

    #[test]
    fn the_segments_are_the_runs_between_the_engram_ops() {
        use super::super::ops::Op;
        // the pack's plan shape around its two engram layers (1 and 14): a GPU run, the host lookup, a GPU run, ...
        let plan = vec![
            Op::Embed,
            Op::HcMixes { layer: 0, kind: super::super::ops::SiteKind::Attn },
            Op::Engram { layer: 1 },
            Op::HcMixes { layer: 1, kind: super::super::ops::SiteKind::Attn },
            Op::Engram { layer: 14 },
            Op::HcMixes { layer: 14, kind: super::super::ops::SiteKind::Attn },
            Op::LmHead,
        ];
        let segs = segment_bounds(&plan);
        assert_eq!(segs, vec![(0, 2), (3, 4), (5, 7)]);
        for (a, b) in &segs {
            assert!(a < b);
            assert!(!matches!(plan[*a], Op::Engram { .. }));
            assert!(!matches!(plan[*b - 1], Op::Engram { .. }));
        }
    }

    #[test]
    fn a_plan_that_starts_or_ends_on_an_engram_has_no_empty_segment() {
        use super::super::ops::Op;
        let plan = vec![Op::Engram { layer: 1 }, Op::FinalNorm, Op::Engram { layer: 14 }];
        assert_eq!(segment_bounds(&plan), vec![(1, 2)]);
    }

    #[test]
    fn the_bucket_covers_the_length_it_was_computed_from() {
        for n in [1usize, 7, 8, 9, 1023, 1024, 1025, 131_072] {
            let (cap, exp) = gb_cuda::dsv4_attn::n_pos_bucket(n);
            assert!(cap >= n, "n {n} cap {cap}");
            assert!(cap < n.max(8) * 2 + 1, "n {n} cap {cap}");
            assert_eq!(cap, 1usize << exp);
        }
    }

    #[test]
    fn the_graphs_are_on_by_default_for_one_rank_and_an_off_cache_reports_none() {
        let mut g = graphs();
        assert!(g.on, "unset REXL3_DSV41_GRAPH now means on for a single rank");
        assert_eq!(g.off, Off::Unset);
        // a TP group still has to opt in
        let tp = TrunkGraphs::with_params(params(), 1, true, true);
        assert!(!tp.on);
        assert_eq!(tp.off, Off::Tp);
        // and an explicit off reports no graphs at all
        let mut off = graphs();
        off.on = false;
        off.off = Off::Unset;
        let k = Key { seg: 0, rows: 1, head: 1, phase: 0, slot: 0, bits: 0, wb: 10 };
        assert_eq!(off.decide(k), Decision::Warmup, "no capture is ever decided while off");
        assert_eq!(off.telemetry(), gb_engine::GraphTelemetry::NoGraphs);
        g.on = true;
        assert!(matches!(g.telemetry(), gb_engine::GraphTelemetry::Counted(_)));
    }
}
