//! CUDA graphs of the Hy4 forward's windows and of its DFly propose, always on (see the Hy4 flash docs). The propose graphs
//! are active while the forward graphs are.
//!
//! ## Forward windows
//!
//! A window of one request and at most [`DECODE_GRAPH_MAX_ROWS`] rows (a decode row, or a speculative verify of its drafts) launches about
//! 1,700 kernels, and the arguments of those launches are the same for every window of one shape. The host work of the forward is what
//! cuts it into graphs: the four Engram tables join on the host (`join_table`, then the staged H2D copy of their normalised rows) before
//! layers 1, 11, 21 and 31. Those four points split the forward into five segments, each GPU-only:
//!
//! | segment | layers | host work before it |
//! |---|---|---|
//! | 0 | embed, then layer 0 | none: the window's uploads (ids, slots, positions, alive flags) come first |
//! | 1 | 1 ..= 10 | join table 0, copy its rows |
//! | 2 | 11 ..= 20 | join table 1, copy its rows |
//! | 3 | 21 ..= 30 | join table 2, copy its rows |
//! | 4 | 31 ..= 41, then the head, the top-k and the hidden snapshots | join table 3, copy its rows |
//!
//! Each segment is captured once, on a non-blocking stream in thread-local capture mode, and replayed with one `cudaGraphLaunch`: five
//! launches per window in place of about 1,700. The host half of a boundary (the join, the H2D copy) is never captured. A replay reads
//! only device buffers that the window wrote before its first segment: token ids, slots, positions, alive flags, the staged Engram rows,
//! and the KV, indexer and snapshot state.
//!
//! A captured graph keeps the host values that were in its launches, so [`GraphKey`] names every host value a launch of the window takes
//! (the audit of `model.rs`: `layer_gpu`, `attention`, `tail_gpu`):
//!
//! | host value | what it decides | in the key |
//! |---|---|---|
//! | `rows` | row counts and grids, row offsets, the `rows <= 8` and `rows <= 16` kernel choices, `topk_fast_fits` | `rows` |
//! | a verify (`commit_prefill == false`, 2 ..= 16 rows) | the indexer's snapshot pointers (`prev_current`, `verify_cur`) on the sparse layers | `verify` |
//! | the forward's flags (`commit_prefill`, `need_output`) | the tail: none, one row, or every row ([`Head`]) | `head` |
//! | the sequence `slot` | the per-slot buffers the target layers and the tail copy into | `slot` |
//! | `candidates` | the top-k count | `candidates` |
//! | `min_pos >= 511` | no longer gates the decode split flash of the sparse layers (`mla_split_decode_eligible`): every decode window (1..=8 rows) takes the split, so `split` is constant true | `split` |
//! | positions, token ids, rope tables, KV and indexer contents | read from device buffers | not keyed |
//! | telemetry / NaN trace flags | host syncs inside the layer loop | graphs are off while either is on |
//!
//! ## Propose
//!
//! `Hy4Model::propose` runs the DFly trunk (`mtp_fusion` and five Sparse-MLA layers over the query rows: six for Hy4.0, seven
//! for Hy4.1), then one `hidden_correction`, `lm_head` and argmax per draft. The fast propose keeps the drafts on the device, so a cycle is two
//! graph launches, the trunk ([`TrunkKey`]) and the tail ([`TailKey`], one graph per draft count), around the host work:
//!
//! | host work | where it runs |
//! |---|---|
//! | the query block's ids, slots and positions, and the zeroed carry: uploads | before the trunk graph |
//! | the confidence gate (threshold, telemetry): a launch, a sync and a read | between the two graphs |
//! | the drafts' download, after one stream sync | after the tail graph |
//!
//! A propose's host values, and where each one goes:
//!
//! | host value | what it decides | in the key |
//! |---|---|---|
//! | `slot` | the slot's DFly snapshot buffers (`indices[slot * 5 + draft]`, `meta`, `hidden[slot]`), chosen by host pointer | trunk |
//! | `active_row` (`DflySnapshots::active_row`) | the snapshot row the trunk reads and extends (the hidden row, `idx_off`, `meta_off`), by host offset | trunk |
//! | `min_pos >= 511` | no longer gates the decode split flash of the DFly attention (`mla_split_decode_eligible`): every propose trunk (6 or 7 query rows) takes the split, so `sparse_regime` is constant true | trunk (`sparse_regime`) |
//! | `count` | the tail's loop bound | tail |
//! | the anchor token, the positions, the query ids | device buffers, uploaded before each launch | not keyed |
//! | the DFly indexer's `verify` flag | nothing: the DFly layers have no indexer (`has_draft_indexer: false`) | not keyed |
//! | the pool's group count | nothing: it is the fixed capacity's, computed on the device | not keyed |
//!
//! `slot` and `active_row` select device buffers by host pointer arithmetic, so the trunk keys them instead of reading them from the device.
//! A propose with the legacy path runs its correction and per-draft loop eagerly: DFly2.0's `Hidden` and DFly2.1's `Logit` correction
//! tails both keep their draft loop on the device and capture under the same policy. DFly2.1 runs its tail eagerly only when the
//! confidence early-stop threshold is above zero (or telemetry is on), and its trunk can still be graphed.
//!
//! ## Shape policy and failures
//!
//! Every graphed shape goes through one policy: its first sighting runs eagerly, its second captures, and later sightings replay. A capture
//! the runtime refuses marks the shape eager. A replay the runtime refuses without a sticky fault demotes the shape to eager (the stream is
//! drained first, its graphs are dropped, and the window or call runs its work eagerly once). A sticky device fault is fatal, as for any
//! launch. The shape caches are bounded: [`SHAPE_LIMIT`] (forward) and [`PROPOSE_TRUNK_LIMIT`] ready shapes hold graphs, and at most
//! [`UNREADY_LIMIT`] seen or eager entries are kept per cache, evicting the least recently used first (a seen entry before an eager one).
//!
//! The segments and stages run the same launches whether replayed or run eagerly, so graphs change speed only. They are always on
//! for eligible shapes (see [`enabled`]); there is no environment switch.

use super::alloc::DECODE_MOE_ROWS;
use super::model::mla_split_decode_eligible;
use gb_cuda::graph::Graph;
use gb_cuda::rt::{CudaError, Stream};
use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Range;

/// The most rows a graphed window has: a decode row, or a speculative verify of its drafts (an anchor and up to
/// seven drafts for DFly2.1, which is at most `DECODE_MOE_ROWS`).
pub const DECODE_GRAPH_MAX_ROWS: usize = 8;

/// Window shapes kept instantiated at once, least recently used out. A shape holds one graph per segment (five), so at most
/// `SHAPE_LIMIT * 5` graphs are instantiated.
pub const SHAPE_LIMIT: usize = 16;

/// Propose trunks kept instantiated at once, least recently used out. A trunk is one graph; its shapes are the slot, the snapshot row and
/// the sparse regime.
pub const PROPOSE_TRUNK_LIMIT: usize = 48;

fn propose_trunk_limit() -> usize {
    if !gb_cuda::rt::device_is_integrated() && matches!(gb_cuda::rt::compute_capability(), Some((10, 0 | 3))) {
        256
    } else {
        PROPOSE_TRUNK_LIMIT
    }
}

/// Seen and eager entries one shape cache keeps. They hold no device memory, but their key space grows with the slots and the uptime, so
/// the map is bounded (the eviction order is in [`ShapeCache`]).
pub const UNREADY_LIMIT: usize = 256;

/// The most drafts a propose asks for: seven for DFly2.1 / Hy4.1. The tail has one graph per count in `1..=draft_max_for(query_rows)`.
pub const DRAFT_MAX: usize = 7;

/// The DFly trunk's query rows for DFly2.0 / Hy4.0: the anchor and its five predictions. DFly2.1 / Hy4.1 uses
/// [`HY41_QUERY_ROWS`] (seven) at runtime (`DflyConfig::query_slots()`).
pub const QUERY_ROWS: usize = 6;

/// The DFly trunk's query rows for DFly2.1 / Hy4.1: one per prediction (`sample_from_anchor`), seven in all.
pub const HY41_QUERY_ROWS: usize = 7;

/// The draft count a propose with `query_rows` query rows may ask for: Hy4.0 keeps `1..=5`, Hy4.1 allows `1..=7`.
pub fn draft_max_for(query_rows: usize) -> usize {
    if query_rows <= QUERY_ROWS {
        QUERY_ROWS - 1
    } else {
        DRAFT_MAX
    }
}

/// Forwards between two graph-stats lines on stderr (`event=hy4_graph_stats`), whatever the graph state.
pub const STATS_EVERY: u64 = 100;

/// The Hy4 CUDA graphs are always on.
pub fn enabled() -> bool {
    true
}

/// The opt-in parse: `value` is the variable's value, `None` when it is unset. Case-insensitive: `ON` and `True` turn it on.
pub fn env_opt_in(value: Option<String>) -> bool {
    value.is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|on| v.trim().eq_ignore_ascii_case(*on)))
}

/// The default-on parse: on when unset, and otherwise on only for an opt-in value (see [`env_opt_in`]).
pub fn env_default_on(value: Option<String>) -> bool {
    value.is_none() || env_opt_in(value)
}

/// The propose graphs are always on while [`enabled`] is on.
pub fn propose_enabled_by_env() -> bool {
    true
}

/// What the forward does after its last segment's layers: nothing (an intermediate prefill chunk: `NoLogits`), the head of the window's last row
/// (`LastRow`, a committed prefill tail with one request), or the head of every row (`AllRows`, a decode or a speculative verify). `LastRow`
/// and `AllRows` are followed by the top-k; `NoLogits` runs neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Head {
    NoLogits,
    LastRow,
    AllRows,
}

/// The head of a forward, in the order `forward_ext` tests its tails: intermediate, last row, every row.
pub fn head_of(commit_prefill: bool, need_output: bool, requests: usize) -> Head {
    if commit_prefill && !need_output {
        Head::NoLogits
    } else if commit_prefill && need_output && requests == 1 {
        Head::LastRow
    } else {
        Head::AllRows
    }
}

/// What identifies a captured window: every host-side value that a launch of the window takes (the module table). Two windows with equal
/// keys launch the same kernels with the same scalars and the same device buffers; only the values in device memory differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphKey {
    pub rows: usize,
    pub verify: bool,
    pub head: Head,
    pub slot: usize,
    pub candidates: usize,
    pub split: bool,
}

/// The key of a window, or `None` when the window runs eagerly: more than one request, or not `1..=DECODE_GRAPH_MAX_ROWS` rows. `min_pos` is
/// the smallest position of the window's rows (the split gate reads it, nothing else does).
pub fn window_key(
    rows: usize,
    slot: usize,
    requests: usize,
    commit_prefill: bool,
    need_output: bool,
    candidates: usize,
    min_pos: i32,
) -> Option<GraphKey> {
    if requests != 1 || !(1..=DECODE_GRAPH_MAX_ROWS).contains(&rows) {
        return None;
    }
    let head = head_of(commit_prefill, need_output, requests);
    Some(GraphKey {
        rows,
        // the same condition under which `forward_ext` records a verify (`last_verify_meta`) for a single request
        verify: !commit_prefill && (2..=DECODE_MOE_ROWS).contains(&rows),
        head,
        slot,
        // a window without logits runs no top-k, so its count is not part of the graph: one key for every count
        candidates: if head == Head::NoLogits { 0 } else { candidates },
        split: mla_split_decode_eligible(true, rows, min_pos),
    })
}

/// The trunk of a propose: what one DFly trunk launch takes from the host. `slot` and `active_row` select device buffers by host pointer
/// arithmetic (the slot's snapshots, and the snapshot row the trunk reads and extends); `sparse_regime` is the decode split gate's bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrunkKey {
    pub slot: usize,
    pub active_row: usize,
    pub sparse_regime: bool,
}

/// The tail of a propose: the loop over `count` drafts (`1..=DRAFT_MAX`). Its launches take nothing else from the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TailKey {
    pub count: usize,
}

/// Whether the DFly trunk of a propose whose `query_rows` query rows start at `min_pos` takes the decode split flash: the gate
/// `mla_split_decode_eligible` on the trunk's actual query row count (6 for Hy4.0, 7 for Hy4.1) of a sparse layer.
pub fn sparse_regime(query_rows: usize, min_pos: i32) -> bool {
    mla_split_decode_eligible(true, query_rows, min_pos)
}

/// What identifies one propose: the host values its two graphs take. [`ProposeGraphKey::trunk`] and [`ProposeGraphKey::tail`] project it onto
/// the key each graph is cached under, so the trunk ignores `count` and the tail ignores the slot, the row and the regime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProposeGraphKey {
    pub slot: usize,
    pub active_row: usize,
    pub sparse_regime: bool,
    pub count: usize,
}

impl ProposeGraphKey {
    /// The key of a propose of `count` drafts for `slot`, whose snapshot row is `active_row` and whose trunk has `query_rows`
    /// query rows starting at `min_pos`. `None` when `count` is outside `1..=draft_max_for(query_rows)` (five for Hy4.0,
    /// seven for Hy4.1).
    pub fn new(slot: usize, active_row: usize, min_pos: i32, query_rows: usize, count: usize) -> Option<Self> {
        (1..=draft_max_for(query_rows)).contains(&count).then_some(Self {
            slot,
            active_row,
            sparse_regime: sparse_regime(query_rows, min_pos),
            count,
        })
    }

    pub fn trunk(&self) -> TrunkKey {
        TrunkKey { slot: self.slot, active_row: self.active_row, sparse_regime: self.sparse_regime }
    }

    pub fn tail(&self) -> TailKey {
        TailKey { count: self.count }
    }
}

/// One GPU-only run of a forward between two host points (see the module table).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The zero-based layers it runs, in order.
    pub layers: Range<usize>,
    /// The Engram table joined on the host right before it, when it starts at an Engram layer (table `t` is the `t`-th Engram layer).
    pub join: Option<usize>,
    /// Embed and the stream init run at its head (the first segment).
    pub embed: bool,
    /// The forward's tail runs at its end (the last segment).
    pub tail: bool,
}

/// The segments of a forward over `layers` layers whose Engram tables sit at `engram_layers` (zero-based; table `t` at `engram_layers[t]`). The
/// layer loop meets each table at its layer, the first table of a layer taking it (`engram_table_at_layer`), and a layer past the end is never
/// met. A segment starts at layer 0 and at each table's layer; the table joins before the segment that starts at its layer. With the four
/// Engram layers of the model that is five segments.
pub fn plan(engram_layers: &[usize], layers: usize) -> Vec<Segment> {
    let mut at: Vec<(usize, usize)> = engram_layers
        .iter()
        .enumerate()
        .filter(|&(t, &l)| l < layers && engram_layers.iter().position(|&x| x == l) == Some(t))
        .map(|(t, &l)| (l, t))
        .collect();
    at.sort_unstable();
    let mut segments: Vec<Segment> = Vec::with_capacity(at.len() + 1);
    let (mut start, mut join) = (0usize, None);
    for (layer, table) in at {
        segments.push(Segment { layers: start..layer, join, embed: segments.is_empty(), tail: false });
        start = layer;
        join = Some(table);
    }
    segments.push(Segment { layers: start..layers, join, embed: segments.is_empty(), tail: true });
    segments
}

/// What the cache says about one window or stage: run it eagerly, capture it on this call (its second sighting), or replay its graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Eager,
    Capture,
    Replay,
}

/// Where a shape stands in the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Unseen,
    /// Seen once: the next sighting of the shape captures.
    Seen,
    Ready,
    /// A capture was refused, or a replay failed: eager from here on (until the bound forgets the shape).
    Eager,
}

enum Shape<G> {
    /// Seen once: the next sighting captures.
    Seen {
        used: u64,
    },
    Ready {
        graphs: Vec<G>,
        used: u64,
    },
    /// A capture was refused, or a replay failed: eager.
    Eager {
        used: u64,
    },
}

impl<G> Shape<G> {
    /// The eviction rank of an unready entry: a seen shape goes before an eager one (dropping it costs one more eager window, while an eager
    /// shape would be captured and refused again), and within a kind the least recently used goes first. `None` for a ready shape.
    fn unready_rank(&self) -> Option<(u8, u64)> {
        match self {
            Shape::Seen { used } => Some((0, *used)),
            Shape::Eager { used } => Some((1, *used)),
            Shape::Ready { .. } => None,
        }
    }
}

/// The shapes of one cache: a policy over their graphs, bounded. At most `limit` shapes are `Ready` (their graphs held, least recently used
/// evicted), and at most `unready_limit` are `Seen` or `Eager` (host entries only), so the map stays bounded however long the process runs.
/// Generic over the key and the graph type so the policy is tested without a device.
pub struct ShapeCache<K, G> {
    limit: usize,
    unready_limit: usize,
    tick: u64,
    shapes: HashMap<K, Shape<G>>,
}

impl<K: Copy + Eq + Hash, G> ShapeCache<K, G> {
    pub fn new(limit: usize) -> Self {
        Self::with_bounds(limit, UNREADY_LIMIT)
    }

    pub fn with_bounds(limit: usize, unready_limit: usize) -> Self {
        Self { limit, unready_limit, tick: 0, shapes: HashMap::new() }
    }

    /// The policy for one window of `key`: the first sighting is eager and remembered, the second captures, every later one replays (the
    /// replay marks the shape used).
    pub fn sighting(&mut self, key: K) -> Mode {
        self.tick += 1;
        let tick = self.tick;
        match self.shapes.get_mut(&key) {
            Some(Shape::Ready { used, .. }) => {
                *used = tick;
                Mode::Replay
            }
            Some(Shape::Seen { used }) => {
                *used = tick;
                Mode::Capture
            }
            Some(Shape::Eager { used }) => {
                *used = tick;
                Mode::Eager
            }
            None => {
                self.insert_unready(key, Shape::Seen { used: tick });
                Mode::Eager
            }
        }
    }

    pub fn state(&self, key: &K) -> State {
        match self.shapes.get(key) {
            None => State::Unseen,
            Some(Shape::Seen { .. }) => State::Seen,
            Some(Shape::Ready { .. }) => State::Ready,
            Some(Shape::Eager { .. }) => State::Eager,
        }
    }

    /// The graphs of a ready shape, one per segment (a propose stage has one).
    pub fn ready(&self, key: &K) -> Option<&[G]> {
        match self.shapes.get(key) {
            Some(Shape::Ready { graphs, .. }) => Some(graphs.as_slice()),
            _ => None,
        }
    }

    pub fn ready_count(&self) -> usize {
        self.shapes.values().filter(|s| matches!(s, Shape::Ready { .. })).count()
    }

    /// The seen and eager entries held.
    pub fn unready_count(&self) -> usize {
        self.shapes.values().filter(|s| s.unready_rank().is_some()).count()
    }

    /// Every entry held: ready, seen and eager. Bounded by `limit + unready_limit`.
    pub fn entries(&self) -> usize {
        self.shapes.len()
    }

    /// Whether a new shape must evict one first to stay within the bound.
    pub fn is_full(&self) -> bool {
        self.ready_count() >= self.limit
    }

    /// Drops the least recently used ready shape back to `Seen` (its graphs are dropped with it: the caller has drained the stream).
    pub fn evict_lru(&mut self) -> Option<K> {
        let victim = self
            .shapes
            .iter()
            .filter_map(|(k, s)| match s {
                Shape::Ready { used, .. } => Some((*used, *k)),
                _ => None,
            })
            .min_by_key(|x| x.0)
            .map(|x| x.1)?;
        let used = self.tick;
        self.insert_unready(victim, Shape::Seen { used });
        Some(victim)
    }

    /// Keeps `graphs` (one per segment) as the ready graphs of `key`, used now. The caller has made room (see [`ShapeCache::is_full`]).
    pub fn install(&mut self, key: K, graphs: Vec<G>) {
        let used = self.tick;
        self.shapes.insert(key, Shape::Ready { graphs, used });
    }

    /// A capture of `key` was refused, or a replay of it failed: the shape runs eagerly from now on. A ready shape's graphs are dropped
    /// here, so the caller has drained the stream first.
    pub fn refuse(&mut self, key: K) {
        let used = self.tick;
        self.insert_unready(key, Shape::Eager { used });
    }

    /// Forgets every shape: each one captures again on its next two sightings. The caller has drained the stream.
    pub fn clear(&mut self) {
        self.shapes.clear();
    }

    /// Inserts an unready entry, then keeps the unready count within its bound by evicting others (never `key`).
    fn insert_unready(&mut self, key: K, shape: Shape<G>) {
        self.shapes.insert(key, shape);
        self.trim_unready(key);
    }

    fn trim_unready(&mut self, keep: K) {
        while self.unready_count() > self.unready_limit {
            let victim = self
                .shapes
                .iter()
                .filter(|(k, _)| **k != keep)
                .filter_map(|(k, s)| s.unready_rank().map(|rank| (rank, *k)))
                .min_by_key(|(rank, _)| *rank)
                .map(|(_, k)| k);
            match victim {
                Some(k) => {
                    self.shapes.remove(&k);
                }
                None => break,
            }
        }
    }
}

/// Why a graph replay did not run. A missing graph is a bookkeeping fault; a launch the runtime refused carries its code.
#[derive(Debug)]
pub enum ReplayFault {
    Missing(String),
    Launch(CudaError),
}

impl ReplayFault {
    /// A sticky device fault: no later call can be trusted, so the caller fails. Anything else demotes the shape to eager.
    pub fn is_fatal(&self) -> bool {
        matches!(self, ReplayFault::Launch(e) if e.is_fatal())
    }
}

impl std::fmt::Display for ReplayFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayFault::Missing(why) => write!(f, "{why}"),
            ReplayFault::Launch(e) => write!(f, "the graph launch failed: {e}"),
        }
    }
}

/// What the graph path did, for the server's log and for tests. The forward counters come first; the propose ones count the trunk and the
/// tail together. `demotions` counts both.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphStats {
    /// Windows replayed through their graphs.
    pub replays: u64,
    /// Window shapes captured (each one is five segment graphs).
    pub captures: u64,
    /// Windows that ran eagerly while graphs were on: first sightings, refused shapes.
    pub eager_windows: u64,
    /// Forward captures the runtime refused; each such shape runs eagerly from then on.
    pub capture_failures: u64,
    /// Ready window shapes dropped to keep the bound.
    pub evictions: u64,
    /// Propose stages (trunk or tail) replayed through their graphs.
    pub propose_replays: u64,
    /// Propose stage shapes captured.
    pub propose_captures: u64,
    /// Propose captures the runtime refused; each such shape runs eagerly from then on.
    pub propose_refusals: u64,
    /// Ready propose shapes dropped to keep the bound.
    pub propose_evictions: u64,
    /// Ready shapes (forward or propose) demoted to eager after a replay failed without a sticky fault.
    pub demotions: u64,
    /// Time spent capturing, instantiation included (forward and propose).
    pub capture_ms: f64,
    pub last_failure: Option<String>,
}

impl GraphStats {
    /// The counters as `key=value` pairs, for the stats line.
    pub fn summary(&self) -> String {
        format!(
            "replays={} captures={} eager_windows={} capture_failures={} evictions={} capture_ms={:.1} propose_replays={} propose_captures={} propose_refusals={} propose_evictions={} demotions={}",
            self.replays,
            self.captures,
            self.eager_windows,
            self.capture_failures,
            self.evictions,
            self.capture_ms,
            self.propose_replays,
            self.propose_captures,
            self.propose_refusals,
            self.propose_evictions,
            self.demotions
        )
    }

    pub fn note_propose_replay(&mut self) {
        self.propose_replays += 1;
    }

    pub fn note_propose_capture(&mut self, captured_ms: f64) {
        self.propose_captures += 1;
        self.capture_ms += captured_ms;
    }

    pub fn note_propose_refusal(&mut self, why: String) {
        self.propose_refusals += 1;
        self.last_failure = Some(why);
    }

    pub fn note_propose_eviction(&mut self) {
        self.propose_evictions += 1;
    }

    pub fn note_demotion(&mut self, why: String) {
        self.demotions += 1;
        self.last_failure = Some(why);
    }
}

/// One graphed stage of the propose: its shapes and the policy for each call. The stage touches no stream: the caller drains it before an
/// eviction or a demotion, and the counters go to the caller's [`GraphStats`]. `label` names the stage in the log.
pub struct Stage<K, G> {
    label: &'static str,
    shapes: ShapeCache<K, G>,
}

impl<K: Copy + Eq + Hash + std::fmt::Debug, G> Stage<K, G> {
    pub fn new(label: &'static str, limit: usize) -> Self {
        Self { label, shapes: ShapeCache::new(limit) }
    }

    /// This call's mode: eager while the stage is off, else the shape's policy (see [`ShapeCache::sighting`]).
    pub fn mode(&mut self, key: K, on: bool) -> Mode {
        if !on {
            return Mode::Eager;
        }
        self.shapes.sighting(key)
    }

    /// Whether a capture needs room first: the caller drains the stream, then calls [`Stage::evict_one`].
    pub fn needs_room(&self) -> bool {
        self.shapes.is_full()
    }

    pub fn evict_one(&mut self, stats: &mut GraphStats) {
        if self.shapes.evict_lru().is_some() {
            stats.note_propose_eviction();
        }
    }

    /// Replays the ready graph of `key` through `launch`. A key without a graph is [`ReplayFault::Missing`]; a launch the runtime refused is
    /// [`ReplayFault::Launch`].
    pub fn replay_with(
        &mut self,
        key: K,
        launch: impl FnOnce(&G) -> Result<(), CudaError>,
        stats: &mut GraphStats,
    ) -> Result<(), ReplayFault> {
        let label = self.label;
        let graph = self
            .shapes
            .ready(&key)
            .and_then(|graphs| graphs.first())
            .ok_or_else(|| ReplayFault::Missing(format!("HY4 propose {label} has no graph ready for {key:?}")))?;
        launch(graph).map_err(ReplayFault::Launch)?;
        stats.note_propose_replay();
        Ok(())
    }

    /// A capture of `key` recorded `graph`: it is ready from here on.
    pub fn install(&mut self, key: K, graph: G, captured_ms: f64, stats: &mut GraphStats) {
        stats.note_propose_capture(captured_ms);
        self.shapes.install(key, vec![graph]);
    }

    /// A capture of `key` was refused, or its first launch was: the shape runs eagerly from now on. Nothing of the shape ran.
    pub fn refuse(&mut self, key: K, why: String, stats: &mut GraphStats) {
        eprintln!(
            "rexl3 level=warn event=hy4_propose_graph_refused stage={} key={key:?} {why} (this shape runs eagerly)",
            self.label
        );
        stats.note_propose_refusal(why);
        self.shapes.refuse(key);
    }

    /// A replay of `key` failed without a sticky fault: its graph is dropped, and the shape runs eagerly from now on. The caller has drained
    /// the stream, so no graph of the shape is still running.
    pub fn demote(&mut self, key: K, why: String, stats: &mut GraphStats) {
        eprintln!("rexl3 level=warn event=hy4_graph_demoted stage={} key={key:?} {why} (this shape runs eagerly)", self.label);
        stats.note_demotion(why);
        self.shapes.refuse(key);
    }

    pub fn clear(&mut self) {
        self.shapes.clear();
    }

    pub fn ready_count(&self) -> usize {
        self.shapes.ready_count()
    }

    pub fn state(&self, key: &K) -> State {
        self.shapes.state(key)
    }
}

/// The graph cache of a model: the policy over its window shapes and its propose stages, the capture stream, and the stats.
pub struct GraphCache {
    on: bool,
    propose_on: bool,
    cap: Option<Stream>,
    shapes: ShapeCache<GraphKey, Graph>,
    /// The DFly trunk of a propose: one graph per (slot, snapshot row, sparse regime).
    pub trunk: Stage<TrunkKey, Graph>,
    /// The DFly tail of a propose: one graph per draft count.
    pub tail: Stage<TailKey, Graph>,
    pub stats: GraphStats,
    /// Forwards counted by [`GraphCache::note_forward`].
    forwards: u64,
}

impl GraphCache {
    /// The cache of a model: on when [`enabled`] says so and the capture stream could be created; the propose stages on with it
    /// (graphs are always on for eligible shapes, with no environment switch).
    pub fn new() -> Self {
        let cap = if enabled() { Stream::new_nonblocking().ok() } else { None };
        let on = cap.is_some();
        Self {
            on,
            propose_on: on && propose_enabled_by_env(),
            cap,
            shapes: ShapeCache::new(SHAPE_LIMIT),
            trunk: Stage::new("trunk", propose_trunk_limit()),
            tail: Stage::new("tail", DRAFT_MAX),
            stats: GraphStats::default(),
            forwards: 0,
        }
    }

    /// A cache that never graphs (what [`GraphCache::new`] gives when no capture stream is available).
    pub fn off() -> Self {
        Self {
            on: false,
            propose_on: false,
            cap: None,
            shapes: ShapeCache::new(SHAPE_LIMIT),
            trunk: Stage::new("trunk", propose_trunk_limit()),
            tail: Stage::new("tail", DRAFT_MAX),
            stats: GraphStats::default(),
            forwards: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.on
    }

    /// Whether the propose stages graph (on whenever the cache can graph: graphs are always on for eligible shapes).
    pub fn propose_enabled(&self) -> bool {
        self.propose_on
    }

    /// Counts one forward. Every [`STATS_EVERY`] forwards it logs the graph stats on stderr: the server log's record that the graphs
    /// capture and replay (`captures > 0`, `replays > 0`, `capture_failures == 0`).
    pub fn note_forward(&mut self) {
        self.forwards += 1;
        if self.forwards % STATS_EVERY == 0 {
            eprintln!(
                "rexl3 event=hy4_graph_stats forwards={} enabled={} propose_enabled={} ready_shapes={} ready_propose={} {}",
                self.forwards,
                self.on,
                self.propose_on,
                self.shapes.ready_count(),
                self.ready_propose(),
                self.stats.summary()
            );
        }
    }

    /// Records a window of `key` and says how it runs (see [`ShapeCache::sighting`]).
    pub fn sighting(&mut self, key: GraphKey) -> Mode {
        let mode = self.shapes.sighting(key);
        if mode == Mode::Eager {
            self.stats.eager_windows += 1;
        }
        mode
    }

    /// Replays segment `segment` of the ready shape `key` on `stream`. The first segment of a window counts as one replay.
    pub fn launch(&mut self, key: GraphKey, segment: usize, stream: &Stream) -> Result<(), ReplayFault> {
        let graph = self
            .shapes
            .ready(&key)
            .and_then(|gs| gs.get(segment))
            .ok_or_else(|| ReplayFault::Missing(format!("HY4 graph cache has no segment {segment} for {key:?}")))?;
        graph.launch(stream).map_err(ReplayFault::Launch)?;
        if segment == 0 {
            self.stats.replays += 1;
        }
        Ok(())
    }

    /// At the bound: drains `stream` and evicts the least recently used ready shape, so the new shape's graphs fit.
    pub fn make_room(&mut self, stream: &Stream) -> Result<(), String> {
        if !self.shapes.is_full() {
            return Ok(());
        }
        stream.sync().map_err(|e| e.to_string())?;
        if self.shapes.evict_lru().is_some() {
            self.stats.evictions += 1;
        }
        Ok(())
    }

    /// A shape whose every segment was captured: its graphs are kept.
    pub fn install(&mut self, key: GraphKey, graphs: Vec<Graph>, captured_ms: f64) {
        self.stats.captures += 1;
        self.stats.capture_ms += captured_ms;
        self.shapes.install(key, graphs);
    }

    /// A capture was refused: the shape runs eagerly from now on, and the reason is logged and kept.
    pub fn refuse(&mut self, key: GraphKey, why: String) {
        eprintln!("rexl3 level=warn event=hy4_graph_capture_failed key={key:?} {why} (this window shape runs eagerly)");
        self.stats.capture_failures += 1;
        self.stats.last_failure = Some(why);
        self.shapes.refuse(key);
    }

    /// A replay of the window shape `key` failed without a sticky fault: `stream` is drained (the shape's graphs may still be running), the
    /// graphs are dropped, and the shape runs eagerly from now on.
    pub fn demote(&mut self, key: GraphKey, why: String, stream: &Stream) -> Result<(), String> {
        stream.sync().map_err(|e| e.to_string())?;
        eprintln!("rexl3 level=warn event=hy4_graph_demoted key={key:?} {why} (this window shape runs eagerly)");
        self.stats.note_demotion(why);
        self.shapes.refuse(key);
        Ok(())
    }

    /// The capture stream, taken for one capture (`None` while another capture holds it).
    pub fn take_capture_stream(&mut self) -> Option<Stream> {
        self.cap.take()
    }

    pub fn put_capture_stream(&mut self, stream: Stream) {
        self.cap = Some(stream);
    }

    /// Drains `stream` and forgets every shape, the windows' and the propose stages' (each captures again on its next two sightings).
    pub fn clear(&mut self, stream: &Stream) -> Result<(), String> {
        stream.sync().map_err(|e| e.to_string())?;
        self.shapes.clear();
        self.trunk.clear();
        self.tail.clear();
        Ok(())
    }

    pub fn ready_shapes(&self) -> usize {
        self.shapes.ready_count()
    }

    pub fn ready_propose(&self) -> usize {
        self.trunk.ready_count() + self.tail.ready_count()
    }

    pub fn state(&self, key: &GraphKey) -> State {
        self.shapes.state(key)
    }
}

impl Default for GraphCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::config::HyV4FlashConfig;
    use gb_cuda::graph::CaptureError;
    use std::path::Path;

    /// The source of the model, for the source guards below.
    const MODEL_SRC: &str = include_str!("model.rs");

    /// A serial decode window of `rows` rows on `slot` (no commit: the way `Backend::step` runs it).
    fn window(rows: usize, slot: usize, candidates: usize, min_pos: i32) -> GraphKey {
        window_key(rows, slot, 1, false, true, candidates, min_pos).expect("a one-request window of 1..=6 rows is graphed")
    }

    /// A distinct window shape per `slot`, for the bound tests.
    fn slot_key(slot: usize) -> GraphKey {
        window_key(1, slot, 1, false, true, 5, 600).expect("a one-request window is graphed")
    }

    #[test]
    fn the_switch_is_on_unless_set_and_only_the_opt_in_values_keep_it_on() {
        assert!(env_default_on(None), "unset is on: the Hy4 CUDA graphs are the default");
        assert!(!env_opt_in(None), "the strict opt-in parse has no unset-on");
        for off in ["", "0", "off", "false", "no", "2", "enabled-ish", "ONN", "tr ue"] {
            assert!(!env_default_on(Some(off.to_string())), "an off value runs the eager forward");
            assert!(!env_opt_in(Some(off.to_string())), "{off:?}");
        }
        for on in ["1", "on", "true", "yes", " on ", "true\n", "ON", "True", "YES", " Yes "] {
            assert!(env_default_on(Some(on.to_string())), "an opt-in value keeps the graphs on");
            assert!(env_opt_in(Some(on.to_string())), "{on:?}");
        }
    }

    #[test]
    fn hy4_cuda_graphs_0_turns_the_graphs_off_and_unset_turns_them_on() {
        assert!(env_default_on(None), "unset: the graphs are on");
        assert!(!env_default_on(Some("0".to_string())), "0: the eager forward");
        assert!(!env_default_on(Some(" 0 ".to_string())), "a padded 0 is still 0");
    }

    #[test]
    fn the_propose_switch_is_on_when_unset_and_takes_the_opt_in_values_when_set() {
        assert!(env_default_on(None), "unset: the propose graphs are on by default");
        for on in ["1", "on", "TRUE", "yes", " Yes "] {
            assert!(env_default_on(Some(on.to_string())), "{on:?}");
        }
        for off in ["0", "off", "false", "no", "", "maybe"] {
            assert!(!env_default_on(Some(off.to_string())), "{off:?} turns the propose graphs off");
        }
    }

    #[test]
    fn the_forward_splits_into_five_segments_at_the_four_engram_joins() {
        let segs = plan(&[1, 11, 21, 31], 42);
        let spans: Vec<(usize, usize)> = segs.iter().map(|s| (s.layers.start, s.layers.end)).collect();
        assert_eq!(spans, vec![(0, 1), (1, 11), (11, 21), (21, 31), (31, 42)]);
        assert_eq!(segs.iter().map(|s| s.join).collect::<Vec<_>>(), vec![None, Some(0), Some(1), Some(2), Some(3)]);
        assert!(segs[0].embed && segs[1..].iter().all(|s| !s.embed), "the embed runs once, at the head");
        assert!(segs[4].tail && segs[..4].iter().all(|s| !s.tail), "the head, top-k and snapshots run once, at the end");
    }

    #[test]
    fn the_real_config_lays_out_five_segments_of_one_ten_ten_ten_and_eleven_layers() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/hy_v4_flash/testdata");
        let cfg = HyV4FlashConfig::from_dir(&dir).expect("the testdata config parses");
        assert_eq!(cfg.layers, 42);
        assert_eq!(cfg.engram.zero_based_layers(), vec![1, 11, 21, 31], "engram_layer_ids [2, 12, 22, 32], one-based");
        let segs = plan(&cfg.engram.zero_based_layers(), cfg.layers);
        assert_eq!(segs.iter().map(|s| s.layers.len()).collect::<Vec<_>>(), vec![1, 10, 10, 10, 11]);
    }

    #[test]
    fn every_layer_runs_once_and_each_table_joins_before_its_own_layer() {
        for (engram, layers) in [(vec![], 5usize), (vec![1, 11, 21, 31], 42), (vec![2], 3), (vec![0, 3], 4)] {
            let segs = plan(&engram, layers);
            assert_eq!(segs.len(), engram.len() + 1, "{engram:?}");
            let covered: Vec<usize> = segs.iter().flat_map(|s| s.layers.clone()).collect();
            assert_eq!(covered, (0..layers).collect::<Vec<_>>(), "{engram:?}: every layer exactly once, in order");
            let joins: Vec<(usize, usize)> = segs.iter().filter_map(|s| s.join.map(|t| (s.layers.start, t))).collect();
            let want: Vec<(usize, usize)> = engram.iter().enumerate().map(|(t, &l)| (l, t)).collect();
            assert_eq!(joins, want, "{engram:?}: table t joins before its layer, tables in order");
            assert_eq!(segs.iter().filter(|s| s.embed).count(), 1);
            assert_eq!(segs.iter().filter(|s| s.tail).count(), 1);
        }
    }

    #[test]
    fn the_segments_follow_the_layer_loop_not_the_table_order() {
        // an unsorted table list: the loop meets the table at layer 1 first, and joins it there
        let segs = plan(&[11, 1], 42);
        assert_eq!(
            segs.iter().map(|s| (s.layers.start, s.layers.end, s.join)).collect::<Vec<_>>(),
            vec![(0, 1, None), (1, 11, Some(1)), (11, 42, Some(0))]
        );
        // a layer that two tables name is met once, by the first of them (`engram_table_at_layer`)
        let segs = plan(&[5, 5], 42);
        assert_eq!(
            segs.iter().map(|s| (s.layers.start, s.layers.end, s.join)).collect::<Vec<_>>(),
            vec![(0, 5, None), (5, 42, Some(0))]
        );
        // a layer past the end is never reached by the loop, so nothing joins there
        let segs = plan(&[50], 42);
        assert_eq!(segs.iter().map(|s| (s.layers.start, s.layers.end, s.join)).collect::<Vec<_>>(), vec![(0, 42, None)]);
        for segs in [plan(&[11, 1], 42), plan(&[5, 5], 42), plan(&[50], 42)] {
            assert_eq!(segs.iter().flat_map(|s| s.layers.clone()).collect::<Vec<_>>(), (0..42).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_window_is_graphed_only_as_one_request_of_one_to_eight_rows() {
        for rows in 1..=DECODE_GRAPH_MAX_ROWS {
            assert!(window_key(rows, 0, 1, false, true, 5, 0).is_some(), "{rows} rows");
        }
        for rows in [0usize, 9, 16, 512] {
            assert!(window_key(rows, 0, 1, false, true, 5, 0).is_none(), "{rows} rows runs eagerly");
        }
        assert!(window_key(2, 0, 2, false, true, 5, 0).is_none(), "two requests run eagerly (the batched decode)");
    }

    #[test]
    fn the_key_holds_every_host_value_that_a_launch_takes() {
        let base = window(3, 0, 5, 600);
        // rows, slot and candidates each make another graph
        assert_ne!(base, window(4, 0, 5, 600));
        assert_ne!(base, window(3, 1, 5, 600));
        assert_ne!(base, window(3, 0, 64, 600));
        // the forward's flags: a committed row is another head, and not a verify
        assert_ne!(base, window_key(3, 0, 1, true, true, 5, 600).unwrap());
        // positions past the split gate share a graph: the position values are read from the device
        assert_eq!(base, window(3, 0, 5, 4000));
    }

    #[test]
    fn the_split_bucket_is_taken_at_every_position_for_decode_windows() {
        // Wave 13: the split sparse flash runs at every sequence length (0..1M); `split` is constant true for graphed rows.
        assert!(window(1, 0, 5, 0).split, "pos 0 takes the split flash");
        assert!(window(1, 0, 5, 510).split, "510: the split flash");
        assert!(window(1, 0, 5, 511).split, "511 keys: the split flash");
        assert!(window(6, 0, 5, 100_000).split);
        assert_eq!(window(1, 0, 5, 510), window(1, 0, 5, 511), "positions share one graph: they are device data");
        assert_eq!(window(1, 0, 5, 0), window(1, 0, 5, 511));
    }

    #[test]
    fn the_head_and_the_verify_flag_follow_the_forward_flags() {
        assert_eq!(head_of(true, false, 1), Head::NoLogits, "an intermediate prefill chunk");
        assert_eq!(head_of(true, true, 1), Head::LastRow, "a committed prefill tail");
        assert_eq!(head_of(true, true, 2), Head::AllRows, "two requests take every row");
        assert_eq!(head_of(false, true, 1), Head::AllRows, "a serial decode or a verify");
        assert_eq!(window(1, 0, 1, 0).head, Head::AllRows);
        assert!(!window_key(1, 0, 1, false, true, 1, 0).unwrap().verify, "one row is never a verify");
        assert!(window_key(2, 0, 1, false, true, 1, 0).unwrap().verify, "two rows without commit are a verify");
        assert!(!window_key(2, 0, 1, true, true, 1, 0).unwrap().verify, "a committed prefill row is not a verify");
    }

    #[test]
    fn a_window_without_logits_keys_on_no_top_k_count() {
        let a = window_key(4, 0, 1, true, false, 5, 0).unwrap();
        assert_eq!(a.head, Head::NoLogits);
        assert_eq!(a, window_key(4, 0, 1, true, false, 64, 0).unwrap(), "NoLogits runs no top-k: one graph for every count");
        assert_eq!(a.candidates, 0);
        assert_eq!(window(4, 0, 5, 0).candidates, 5, "a head that reads logits keeps its count");
    }

    #[test]
    fn the_first_window_of_a_shape_runs_eagerly_the_second_captures_and_later_ones_replay() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::new(4);
        let k = window(1, 0, 5, 600);
        assert_eq!(c.state(&k), State::Unseen);
        assert_eq!(c.sighting(k), Mode::Eager);
        assert_eq!(c.state(&k), State::Seen);
        assert_eq!(c.sighting(k), Mode::Capture);
        c.install(k, vec![10, 11, 12, 13, 14]);
        assert_eq!(c.state(&k), State::Ready);
        assert_eq!(c.sighting(k), Mode::Replay);
        assert_eq!(c.sighting(k), Mode::Replay);
        assert_eq!(c.ready(&k).map(|g| g.len()), Some(5), "one graph per segment");
        assert_eq!(c.ready_count(), 1);
    }

    #[test]
    fn shapes_of_other_rows_slots_and_candidates_are_their_own_entries() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::new(8);
        let a = window(1, 0, 5, 600);
        c.sighting(a);
        c.sighting(a);
        c.install(a, vec![0; 5]);
        for other in [window(2, 0, 5, 600), window(1, 1, 5, 600), window(1, 0, 6, 600)] {
            assert_eq!(c.sighting(other), Mode::Eager, "{other:?} has not been seen");
            assert_eq!(c.state(&a), State::Ready, "the other shape leaves {a:?} alone");
        }
    }

    #[test]
    fn the_least_recently_used_shape_is_evicted_and_captures_again_when_seen() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::new(2);
        let (a, b, d) = (window(1, 0, 5, 600), window(2, 0, 5, 600), window(3, 0, 5, 600));
        for k in [a, b] {
            c.sighting(k);
            c.sighting(k);
            c.install(k, vec![0; 5]);
        }
        assert_eq!(c.sighting(a), Mode::Replay, "a is the most recent now");
        assert!(c.is_full(), "two ready shapes fill the bound");
        assert_eq!(c.sighting(d), Mode::Eager);
        assert_eq!(c.sighting(d), Mode::Capture);
        assert_eq!(c.evict_lru(), Some(b), "b was used least recently");
        c.install(d, vec![0; 5]);
        assert_eq!(c.ready_count(), 2, "the bound holds");
        assert_eq!(c.state(&b), State::Seen, "an evicted shape is seen, not eager");
        assert_eq!(c.sighting(b), Mode::Capture, "its next window captures again");
    }

    #[test]
    fn a_refused_shape_runs_eagerly_for_the_rest_of_the_process() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::new(4);
        let k = window(4, 0, 5, 600);
        c.sighting(k);
        assert_eq!(c.sighting(k), Mode::Capture);
        c.refuse(k);
        for _ in 0..5 {
            assert_eq!(c.sighting(k), Mode::Eager);
        }
        assert_eq!(c.state(&k), State::Eager);
        assert_eq!(c.ready_count(), 0);
        // eviction never revives a refused shape
        c.evict_lru();
        assert_eq!(c.sighting(k), Mode::Eager);
    }

    #[test]
    fn clear_forgets_every_shape_so_each_captures_again() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::new(4);
        let k = window(4, 1, 5, 600);
        c.sighting(k);
        c.sighting(k);
        c.install(k, vec![7; 5]);
        assert_eq!(c.ready_count(), 1);
        c.clear();
        assert_eq!(c.state(&k), State::Unseen);
        assert_eq!(c.ready_count(), 0);
        assert_eq!(c.sighting(k), Mode::Eager, "invalidated: eager on the first sighting again");
    }

    #[test]
    fn a_refused_capture_is_not_fatal_but_a_sticky_device_fault_is() {
        // the capture's own refusals spoil the capture only
        for code in [900, 901, 906, 910] {
            assert!(CaptureError::<String>::Refused(CudaError(code)).fatal().is_none(), "{code}");
        }
        // a sticky fault seen while capturing is the device's, and fatal
        assert!(CaptureError::<String>::Refused(CudaError(700)).fatal().is_some());
        // a launch that failed while capturing is the closure's own error: the window runs eagerly, which reproduces a real fault
        assert!(CaptureError::Closure("a launch failed".to_string()).fatal().is_none());
    }

    #[test]
    fn the_graph_stats_start_at_zero() {
        assert_eq!(
            GraphStats::default(),
            GraphStats {
                replays: 0,
                captures: 0,
                eager_windows: 0,
                capture_failures: 0,
                evictions: 0,
                propose_replays: 0,
                propose_captures: 0,
                propose_refusals: 0,
                propose_evictions: 0,
                demotions: 0,
                capture_ms: 0.0,
                last_failure: None
            }
        );
        assert!(!GraphCache::off().enabled(), "a cache without the switch never graphs");
        assert!(!GraphCache::off().propose_enabled(), "nor does a propose");
        let s = GraphStats::default().summary();
        assert!(s.contains("propose_replays=0") && s.contains("demotions=0"), "{s}");
    }

    #[test]
    fn a_replay_that_fails_without_a_sticky_fault_demotes_the_shape_to_eager() {
        let mut stats = GraphStats::default();
        let mut stage: Stage<TailKey, ()> = Stage::new("tail", 4);
        let k = TailKey { count: 3 };
        assert_eq!(stage.mode(k, true), Mode::Eager);
        assert_eq!(stage.mode(k, true), Mode::Capture);
        stage.install(k, (), 1.5, &mut stats);
        assert_eq!(stage.mode(k, true), Mode::Replay);
        // the runtime refuses the launch with a per-call code (701: the launch did not fit): not a sticky fault
        let fault = stage.replay_with(k, |_| Err(CudaError(701)), &mut stats).unwrap_err();
        assert!(!fault.is_fatal(), "701 is retryable, so the shape is demoted, not the process");
        stage.demote(k, fault.to_string(), &mut stats);
        assert_eq!(stage.state(&k), State::Eager, "the demoted shape holds no graph");
        assert_eq!(stage.ready_count(), 0);
        assert_eq!(stage.mode(k, true), Mode::Eager, "and it runs eagerly from now on");
        assert_eq!(stats.demotions, 1);
        assert!(stats.last_failure.as_deref().is_some_and(|w| w.contains("701")), "{:?}", stats.last_failure);
    }

    #[test]
    fn a_sticky_replay_fault_is_fatal_and_leaves_the_shape_ready_for_the_caller_to_fail() {
        let mut stats = GraphStats::default();
        let mut stage: Stage<TrunkKey, ()> = Stage::new("trunk", 4);
        let k = TrunkKey { slot: 0, active_row: 0, sparse_regime: false };
        stage.mode(k, true);
        stage.mode(k, true);
        stage.install(k, (), 0.0, &mut stats);
        let fault = stage.replay_with(k, |_| Err(CudaError(700)), &mut stats).unwrap_err();
        assert!(fault.is_fatal(), "700 (an illegal address) is sticky: no later call can be trusted");
        assert_eq!(stage.state(&k), State::Ready, "the policy does not demote a sticky fault; the caller fails");
        assert_eq!(stats.demotions, 0);
    }

    #[test]
    fn a_replay_of_a_shape_without_a_graph_is_a_missing_fault_not_a_fatal_one() {
        let mut stats = GraphStats::default();
        let mut stage: Stage<TailKey, ()> = Stage::new("tail", 4);
        let fault = stage.replay_with(TailKey { count: 2 }, |_| Ok(()), &mut stats).unwrap_err();
        assert!(matches!(fault, ReplayFault::Missing(_)), "{fault}");
        assert!(!fault.is_fatal(), "a missing graph runs the work eagerly");
        assert_eq!(stats.propose_replays, 0);
    }

    #[test]
    fn launch_faults_split_into_retryable_and_sticky_by_the_runtime_code() {
        for code in [1, 2, 9, 600, 701] {
            assert!(!ReplayFault::Launch(CudaError(code)).is_fatal(), "{code} spoils the launch, not the engine");
        }
        for code in [700, 710, 714, 715, 719, 999] {
            assert!(ReplayFault::Launch(CudaError(code)).is_fatal(), "{code} is the device's");
        }
    }

    #[test]
    fn a_refused_propose_capture_runs_eagerly_and_is_counted() {
        let mut stats = GraphStats::default();
        let mut stage: Stage<TrunkKey, ()> = Stage::new("trunk", 4);
        let k = TrunkKey { slot: 2, active_row: 3, sparse_regime: true };
        assert_eq!(stage.mode(k, true), Mode::Eager, "the first sighting runs eagerly");
        assert_eq!(stage.mode(k, true), Mode::Capture, "the second captures");
        stage.refuse(k, "the runtime refused the capture".to_string(), &mut stats);
        assert_eq!(stage.mode(k, true), Mode::Eager, "a refused shape runs eagerly from then on");
        assert_eq!(stats.propose_refusals, 1);
        assert_eq!(stats.propose_captures, 0);
    }

    #[test]
    fn a_propose_stage_that_is_off_never_enters_the_cache() {
        let mut stage: Stage<TailKey, ()> = Stage::new("tail", 4);
        for _ in 0..3 {
            assert_eq!(stage.mode(TailKey { count: 1 }, false), Mode::Eager);
        }
        assert_eq!(stage.shapes.entries(), 0, "off means no bookkeeping either");
    }

    #[test]
    fn a_full_propose_stage_evicts_one_ready_trunk_before_it_captures_another() {
        let mut stats = GraphStats::default();
        let mut stage: Stage<TrunkKey, ()> = Stage::new("trunk", 1);
        let a = TrunkKey { slot: 0, active_row: 0, sparse_regime: false };
        let b = TrunkKey { slot: 0, active_row: 1, sparse_regime: false };
        stage.mode(a, true);
        stage.mode(a, true);
        stage.install(a, (), 0.0, &mut stats);
        assert!(stage.needs_room(), "one ready trunk fills a stage of one");
        stage.mode(b, true);
        assert_eq!(stage.mode(b, true), Mode::Capture);
        assert!(stage.needs_room());
        stage.evict_one(&mut stats);
        assert_eq!(stats.propose_evictions, 1);
        assert_eq!(stage.ready_count(), 0);
        assert_eq!(stage.state(&a), State::Seen, "an evicted trunk is seen again, not eager");
    }

    #[test]
    fn the_unready_map_stays_within_its_bound_however_many_shapes_arrive() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::with_bounds(4, 8);
        for slot in 0..1_000 {
            c.sighting(slot_key(slot));
            assert!(c.unready_count() <= 8, "after {slot}: {} unready", c.unready_count());
        }
        assert_eq!(c.unready_count(), 8);
        assert_eq!(c.entries(), 8, "no ready shape, so the whole map is the unready bound");
    }

    #[test]
    fn the_bound_never_evicts_a_ready_shape() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::with_bounds(4, 2);
        let ready = slot_key(0);
        c.sighting(ready);
        c.sighting(ready);
        c.install(ready, vec![1; 5]);
        for slot in 1..500 {
            c.sighting(slot_key(slot));
        }
        assert_eq!(c.state(&ready), State::Ready, "a flood of unready keys leaves the graphs alone");
        assert_eq!(c.ready_count(), 1);
        assert!(c.unready_count() <= 2);
    }

    #[test]
    fn the_bound_drops_seen_shapes_before_eager_ones() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::with_bounds(4, 2);
        let (a, b, d) = (slot_key(0), slot_key(1), slot_key(2));
        c.sighting(a);
        c.sighting(a);
        c.refuse(a); // eager, and the oldest entry
        c.sighting(b); // seen
        c.sighting(d); // a third unready entry: the seen one goes, the eager one stays
        assert_eq!(c.state(&a), State::Eager, "an eager shape outlives a seen one");
        assert_eq!(c.state(&b), State::Unseen, "the seen shape was dropped");
        assert_eq!(c.state(&d), State::Seen);
    }

    #[test]
    fn with_only_eager_shapes_the_bound_drops_the_least_recently_used_one() {
        let mut c: ShapeCache<GraphKey, u32> = ShapeCache::with_bounds(4, 2);
        let keys = [slot_key(0), slot_key(1), slot_key(2)];
        for &k in &keys {
            c.sighting(k);
            c.sighting(k);
            c.refuse(k);
        }
        assert_eq!(c.unready_count(), 2, "the bound holds with eager entries alone");
        assert_eq!(c.state(&keys[0]), State::Unseen, "the least recently used eager entry is the one forgotten");
        assert_eq!(c.state(&keys[1]), State::Eager);
        assert_eq!(c.state(&keys[2]), State::Eager);
    }

    #[test]
    fn a_propose_key_carries_the_trunk_and_the_tail_values_and_nothing_else() {
        let k = ProposeGraphKey::new(2, 3, 600, QUERY_ROWS, 4).unwrap();
        assert_eq!(k.trunk(), TrunkKey { slot: 2, active_row: 3, sparse_regime: true });
        assert_eq!(k.tail(), TailKey { count: 4 });
        // the trunk ignores the draft count: one trunk serves every count
        for count in 1..=draft_max_for(QUERY_ROWS) {
            assert_eq!(ProposeGraphKey::new(2, 3, 600, QUERY_ROWS, count).unwrap().trunk(), k.trunk(), "count {count}");
        }
        // the tail ignores the slot, the snapshot row and the regime: one tail serves every slot
        assert_eq!(ProposeGraphKey::new(7, 0, 100, QUERY_ROWS, 4).unwrap().tail(), k.tail());
        assert_ne!(ProposeGraphKey::new(2, 3, 600, QUERY_ROWS, 3).unwrap().tail(), k.tail(), "a count is a tail of its own");
    }

    #[test]
    fn a_propose_trunk_names_the_slot_the_active_row_and_the_regime() {
        let k = ProposeGraphKey::new(0, 0, 600, QUERY_ROWS, 5).unwrap().trunk();
        assert_ne!(k, ProposeGraphKey::new(1, 0, 600, QUERY_ROWS, 5).unwrap().trunk(), "a slot picks other snapshots");
        for row in 1..DECODE_MOE_ROWS {
            assert_ne!(k, ProposeGraphKey::new(0, row, 600, QUERY_ROWS, 5).unwrap().trunk(), "active row {row} is another trunk");
        }
        assert_eq!(
            k,
            ProposeGraphKey::new(0, 0, 510, QUERY_ROWS, 5).unwrap().trunk(),
            "the split always runs: 510 and 600 share a trunk"
        );
    }

    #[test]
    fn a_propose_key_counts_one_to_five_for_hy40_and_one_to_seven_for_hy41() {
        assert!(ProposeGraphKey::new(0, 0, 0, QUERY_ROWS, 0).is_none());
        assert!(ProposeGraphKey::new(0, 0, 0, QUERY_ROWS, 6).is_none(), "Hy4.0 keeps five drafts");
        for count in 1..=5 {
            assert!(ProposeGraphKey::new(0, 0, 0, QUERY_ROWS, count).is_some(), "{count} drafts");
        }
        assert!(ProposeGraphKey::new(0, 0, 0, HY41_QUERY_ROWS, 0).is_none());
        assert!(ProposeGraphKey::new(0, 0, 0, HY41_QUERY_ROWS, DRAFT_MAX + 1).is_none());
        for count in 1..=DRAFT_MAX {
            assert!(ProposeGraphKey::new(0, 0, 0, HY41_QUERY_ROWS, count).is_some(), "{count} drafts");
        }
        assert_eq!((draft_max_for(QUERY_ROWS), draft_max_for(HY41_QUERY_ROWS)), (5, 7));
    }

    #[test]
    fn the_trunk_regime_is_the_split_gate_at_every_position() {
        assert!(sparse_regime(QUERY_ROWS, 0), "pos 0 takes the split flash now");
        assert!(sparse_regime(QUERY_ROWS, 510));
        assert!(sparse_regime(QUERY_ROWS, 511));
        assert!(sparse_regime(QUERY_ROWS, 100_000));
        // the same rule as the forward's window gate, for the trunk's query rows of a sparse layer
        for pos in [0, 510, 511, 4_000] {
            assert_eq!(sparse_regime(QUERY_ROWS, pos), mla_split_decode_eligible(true, QUERY_ROWS, pos), "{pos}");
            assert_eq!(sparse_regime(7, pos), mla_split_decode_eligible(true, 7, pos), "Hy4.1 query rows: {pos}");
        }
        assert!(!mla_split_decode_eligible(true, 9, 4_000), "only decode windows (<= 8 rows) take the split");
    }

    #[test]
    fn the_trunk_key_ignores_the_anchor_position_inside_one_split_bucket() {
        let a = ProposeGraphKey::new(0, 1, 600, QUERY_ROWS, 5).unwrap();
        let b = ProposeGraphKey::new(0, 1, 4_000, QUERY_ROWS, 5).unwrap();
        assert_eq!(a.trunk(), b.trunk(), "positions past the gate read the same kernels: the positions are device data");
    }

    /// The body of the function whose signature begins `signature` in `src`, braces included.
    fn body_of(src: &str, signature: &str) -> String {
        let start = src.find(signature).unwrap_or_else(|| panic!("`{signature}` is not in model.rs"));
        let open = start + src[start..].find('{').expect("a function body");
        let mut depth = 0usize;
        for (i, c) in src[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return src[open..=open + i].to_string();
                    }
                }
                _ => {}
            }
        }
        panic!("`{signature}`: unbalanced braces");
    }

    /// Whether `word` occurs in `body` as a whole identifier.
    fn names(body: &str, word: &str) -> bool {
        let ident = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        body.match_indices(word)
            .any(|(i, _)| !ident(body[..i].chars().next_back()) && !ident(body[i + word.len()..].chars().next()))
    }

    /// Host-to-device and device-to-host moves and syncs: none may be captured in a propose graph.
    const HOST_TRAFFIC: [&str; 6] = [".sync(", "download", "upload", "stage", "confidence_gate", "from_slice"];

    #[test]
    fn the_trunk_body_is_capturable_and_reads_only_its_key() {
        let body = body_of(MODEL_SRC, "fn propose_trunk_gpu(&mut self");
        for bad in HOST_TRAFFIC {
            assert!(!body.contains(bad), "the trunk launches must not contain `{bad}`");
        }
        assert!(!names(&body, "count"), "the trunk does not depend on the draft count");
        assert!(
            names(&body, "slot") && names(&body, "active_row"),
            "the trunk reads the slot and the snapshot row it is keyed by"
        );
    }

    #[test]
    fn the_tail_body_is_capturable_and_reads_only_the_draft_count() {
        let body = body_of(MODEL_SRC, "fn propose_tail_gpu(&mut self");
        for bad in HOST_TRAFFIC {
            assert!(!body.contains(bad), "the tail launches must not contain `{bad}`");
        }
        for host in ["slot", "active_row", "min_pos", "sparse_regime"] {
            assert!(!names(&body, host), "the tail does not depend on `{host}`");
        }
        assert!(names(&body, "count"), "the tail loops over the draft count it is keyed by");
        assert!(body.contains("DraftCorrection::Hidden"), "the captured body covers the hidden-correction tail");
        assert!(body.contains("DraftCorrection::Logit"), "the captured body covers the logit-correction tail");
        assert!(body.contains("scale_bf16_by_slot") && body.contains("add_f32"), "the logit tail scales and adds on the device");
    }

    #[test]
    fn the_draft_carry_is_uploaded_before_the_trunk_graph_runs() {
        let body = body_of(MODEL_SRC, "pub fn propose(&mut self");
        let carry = body.find("dfly_carry, &vec![0u16").expect("the carry upload");
        let trunk = body.find("self.run_trunk(").expect("the trunk runs through the policy");
        assert!(carry < trunk, "the trunk reads the carry: its upload comes first");
        assert!(body.contains("self.run_tail("), "the tail runs through the policy");
        assert!(
            !body.contains("self.propose_trunk_gpu(") && !body.contains("self.propose_tail_gpu("),
            "no stage bypasses the policy"
        );
    }
}
