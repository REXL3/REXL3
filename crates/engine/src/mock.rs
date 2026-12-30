//! A deterministic CPU "model" for exercising the engine without a GPU. Its logits depend only on the
//! context, so it satisfies the row-invariance contract by construction. `Fault` makes it violate the
//! contract on purpose, to prove the harness catches a window-dependent kernel.
//!
//! `with_deep_state` adds what a hybrid model has and the plain mock lacks: a recurrent state, folded over
//! every token ever fed, that steers the logits. Rolling back after a rejected draft must restore it exactly;
//! `Fault::RollbackLeak` keeps the rejected rows' state instead.
//!
//! `with_prefix_cache` gives it what the prefix cache needs and the plain mock lacks, so the engine's cache logic can be tested without a
//! GPU: a paged KV (256-token pages with reference counts; the logits are computed from the tokens READ from the pages, so a shared page that
//! someone clobbered, or a page freed while still referenced, changes the replies), snapshot slots, the draft's context ring
//! (`with_native_draft`: drafts are computed from what the ring holds, so a window that was not restored changes the speculation counters),
//! and a recurrent state that depends on the prefill path (`with_path_dependent_state`, as the Qwen backend's does). `PrefixFault` breaks one
//! invariant at a time.
//!
//! `with_glm_shape` is the GLM-5.3-Flash backend's shape of the same contract (`docs/PREFIX_CACHE.md`, GLM): ONE arithmetic (no path rule: a prompt
//! of any length may be cached), and what a GLM sequence keeps outside its recurrent state and its pages: a per-slot ring of raw rows, whose last
//! `len % 4` rows complete the first pool group after a prefix is adopted at a length that is not a multiple of 4; a pooled-key plane that lives IN
//! the pages (so the copy of a partial page must carry it) and steers the logits; and a draft carry (the last committed position's tap) that steers
//! the drafts. Restoring any of them wrongly changes a reply or a speculation counter.

use crate::{Backend, BackendError, Captured, Drafter, PoolRoom, PrefixCaps, PrefixHandle, RowOutput, RowRequest};
use gb_sampling::{top_candidates, Sampling};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// Rows after the first in a window get a shifted logit: the classic "K split depends on row count" bug.
    WindowDependent,
    /// Prefill in chunks differs from one-shot prefill in the last bit.
    ChunkDependent,
    /// `commit(keep)` leaves the recurrent state at the end of the whole window instead of rolling it back to
    /// `keep` rows. Only visible with `with_deep_state`.
    RollbackLeak,
}

/// Failures the mock produces on purpose, to exercise the engine's and the server's error paths. Unlike [`Fault`] (which breaks the
/// exactness contract silently), these are loud: they are reported the way the CUDA backend reports its own (`Backend::take_error`
/// plus NaN rows), or they panic. Steps and prefill slices are counted from 1.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Faults {
    /// Panic inside this `step`.
    pub panic_at_step: Option<u64>,
    /// Record a fatal error at this `step` (and keep reporting it, as a sticky device error does).
    pub fatal_at_step: Option<u64>,
    /// Record a recoverable error at `retryable_steps` consecutive steps from this one.
    pub retryable_from_step: Option<u64>,
    pub retryable_steps: u64,
    /// Panic inside this `prefill_slice`.
    pub panic_at_prefill: Option<u64>,
    /// Return NaN rows from every `step` for a sequence whose prompt starts with this token: one poisoned sequence.
    pub poison_first_token: Option<u32>,
}

/// Options of the mock for the server's `--mock` flag (the CPU backend is for protocol tests, so these are test controls).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MockOptions {
    /// Sleep this long in every `step` (the mock is otherwise instantaneous, so a test could not observe a running request).
    pub step_ms: u64,
    pub boot_ms: u64,
    /// Hold the boot this long with no checkpoint, before the checkpointed `boot_ms` wait (a weight read between two checkpoints).
    pub boot_block_ms: u64,
    /// Sleep this long in every prefill slice.
    pub prefill_ms: u64,
    /// Prefill in slices of this many tokens (0: the whole prompt at once).
    pub slice: usize,
    /// Vocabulary size (0: the tokenizer's).
    pub vocab: usize,
    pub faults: Faults,
    /// Panic while the server builds the engine (the server checks this; the backend itself is never built).
    pub panic_boot: bool,
    /// Refuse the boot by name while the server builds the engine, as a memory plan that does not fit does (`gb_engine::boot::refuse`).
    pub refuse_boot: bool,
    /// A prefix cache of this many entries (0: none): paged KV, snapshot slots, a path-dependent state and a native draft, as
    /// `MockBackend::with_prefix_cache` gives them.
    pub prefix_cache: usize,
    /// Report CUDA-graph cache counters (`Backend::graph_counters`) as a backend with graphs does: every step a replay, every prefill slice
    /// an eager window. Off: the mock reports none, as before.
    pub graphs: bool,
    /// State a prefill floor (`Backend::prefill_floor`) of this many microseconds a token (0: none, as before).
    pub prefill_floor_us: u64,
    /// Score like a backend that reads out only the prompt's last row (`Backend::score_rows_supported` false), so a
    /// `prompt_logprobs` readout is refused.
    pub last_row_only: bool,
    /// Answer a `prompt_logprobs` readout in the compact form (`Backend::take_score_records`), as a backend that reduces
    /// each row on the device does, instead of with full rows.
    pub compact_rows: bool,
    /// Serve the `prompt_logprobs` readout only (`Backend::score_supported` false, `score_rows_supported` true).
    pub readout_only: bool,
    /// Refuse the `prompt_logprobs` readout by name, as a build whose `--prefill-chunk` is below one 64-row tile does
    /// (`Backend::score_rows_refusal`): the reason names `--prefill-chunk`.
    pub small_chunk_readout: bool,
    /// Do not read full logits rows back (`Backend::full_row`): the mock refuses sampling penalties and replies held to a format, as a
    /// backend without the readback does.
    pub no_full_rows: bool,
    /// Answer the readout the two-node way: full rows in one backend-wide vector that `release` drops unless the slot was
    /// taken first (`MockBackend::with_tp_score_rows`).
    pub tp_rows: bool,
}

impl MockOptions {
    /// `key=value,key=value`: `step_ms`, `prefill_ms`, `slice`, `vocab`, `panic_step`, `fatal_step`, `retry_step` (with
    /// `retry_count`, default 1), `panic_prefill`, `poison` (a token id), `panic_boot` (1: panic while building the engine),
    /// `refuse_boot` (1: refuse the boot by name while building the engine),
    /// `prefix_cache` (entries of a prefix cache), `graphs` (1: report graph-cache counters), `prefill_floor_us` (a prefill floor a token),
    /// `last_row_only` (1: score the prompt's last row only, refusing `prompt_logprobs`), `compact_rows` (1: answer the
    /// readout in the compact form), `readout_only` (1: serve the readout but not last-row scoring), `small_chunk_readout`
    /// (1: refuse the readout by name, as a prefill chunk below one tile does), `full_rows` (0: do not read full logits rows back,
    /// so sampling penalties and held formats are refused), `tp_rows` (1: answer the readout with full rows from one backend-wide vector).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut o = Self::default();
        for kv in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').ok_or_else(|| format!("--mock: `{kv}` is not key=value"))?;
            let n: u64 = v.parse().map_err(|_| format!("--mock: `{v}` is not a number (in `{kv}`)"))?;
            match k {
                "boot_ms" => o.boot_ms = n,
                "boot_block_ms" => o.boot_block_ms = n,
                "step_ms" => o.step_ms = n,
                "prefill_ms" => o.prefill_ms = n,
                "slice" => o.slice = n as usize,
                "vocab" => o.vocab = n as usize,
                "panic_step" => o.faults.panic_at_step = Some(n),
                "fatal_step" => o.faults.fatal_at_step = Some(n),
                "retry_step" => {
                    o.faults.retryable_from_step = Some(n);
                    o.faults.retryable_steps = o.faults.retryable_steps.max(1);
                }
                "retry_count" => o.faults.retryable_steps = n,
                "panic_prefill" => o.faults.panic_at_prefill = Some(n),
                "poison" => o.faults.poison_first_token = Some(n as u32),
                "panic_boot" => o.panic_boot = n != 0,
                "refuse_boot" => o.refuse_boot = n != 0,
                "prefix_cache" => o.prefix_cache = n as usize,
                "graphs" => o.graphs = n != 0,
                "prefill_floor_us" => o.prefill_floor_us = n,
                "last_row_only" => o.last_row_only = n != 0,
                "compact_rows" => o.compact_rows = n != 0,
                "readout_only" => o.readout_only = n != 0,
                "small_chunk_readout" => o.small_chunk_readout = n != 0,
                "full_rows" => o.no_full_rows = n == 0,
                "tp_rows" => o.tp_rows = n != 0,
                _ => return Err(format!("--mock: unknown option `{k}`")),
            }
        }
        Ok(o)
    }

    /// A backend with these options; `default_vocab` is used when `vocab` is 0.
    pub fn build(&self, default_vocab: usize, slots: usize) -> MockBackend {
        let vocab = if self.vocab == 0 { default_vocab } else { self.vocab };
        let mut b = MockBackend::new(vocab, slots, Fault::None)
            .with_latency(Duration::from_millis(self.step_ms), Duration::from_millis(self.prefill_ms))
            .with_faults(self.faults.clone());
        if self.slice > 0 {
            b = b.with_prefill_slice(self.slice);
        }
        if self.graphs {
            b.graphs = true;
        }
        if self.prefill_floor_us > 0 {
            b = b.with_prefill_floor(Duration::from_micros(self.prefill_floor_us));
        }
        if self.last_row_only {
            b = b.with_last_row_scores_only();
        }
        if self.compact_rows {
            b = b.with_compact_score_rows();
        }
        if self.small_chunk_readout {
            b = b.with_small_chunk_refusal();
        }
        if self.readout_only {
            b = b.with_readout_only();
        }
        if !self.no_full_rows {
            b = b.with_full_rows();
        }
        if self.tp_rows {
            b = b.with_tp_score_rows();
        }
        if self.prefix_cache > 0 {
            let units = self.prefix_cache;
            let budget = gb_sched::prefix::CacheBudget {
                snapshot_slots: units,
                page_blocks: units * 8,
                snapshot_bytes: 1 << 20,
                page_bytes: 1 << 16,
            };
            b = b.with_path_dependent_state().with_native_draft().with_prefix_cache(budget, PrefixFault::None);
        }
        b
    }
}

fn h(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E3779B97F4A7C15) ^ b.wrapping_add(0xD1B54A32D192ED03);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^ (x >> 29)
}

/// Logits for the position after `ctx`: two strong tokens chosen from the last two tokens plus
/// hashed background, so decoding is structured enough for drafts to be accepted sometimes.
pub fn mock_logits(ctx: &[u32], vocab: usize) -> Vec<f32> {
    let a = *ctx.last().unwrap_or(&0) as u64;
    let b = if ctx.len() >= 2 { ctx[ctx.len() - 2] as u64 } else { 0 };
    let v = vocab as u64;
    // copy behaviour, as real LLMs have: continue the latest earlier occurrence of the last bigram
    let n = ctx.len();
    let copied = (n >= 3)
        .then(|| (0..n - 2).rev().find(|&i| ctx[i] as u64 == b && ctx[i + 1] as u64 == a).map(|i| ctx[i + 2] as usize))
        .flatten()
        // a context can hold ids outside the mock's vocabulary (an image placeholder's content hash): never copy one
        .filter(|&t| t < vocab);
    let peak = copied.unwrap_or(((a * 31 + b * 7 + 3) % v) as usize);
    let second = ((a * 17 + 5) % v) as usize;
    let key = h(a, b);
    let mut out: Vec<f32> = (0..vocab as u64).map(|i| ((h(key, i) >> 40) as f32 / 16777216.0 * 4.0) - 2.0).collect();
    out[peak] = 6.0;
    out[second] = out[second].max(4.5);
    out
}

/// The recurrent state after feeding one more token.
fn fold_state(state: u64, token: u32) -> u64 {
    fold_state_on(state, token, 0)
}

/// [`fold_state`] on an arithmetic path: `salt` 0 is the plain fold, another salt makes the state the path's own.
fn fold_state_on(state: u64, token: u32, salt: u64) -> u64 {
    h(state ^ 0x5851F42D4C957F2D, (token as u64 + 1).wrapping_add(salt))
}

/// Tokens per page of the mock's KV (the Qwen backend's page size).
pub const MOCK_PAGE: usize = 256;
/// The draft ring's capacity and the positions its attention can look back over (the real draft's `DraftCtxLayout`).
pub const MOCK_RING: usize = 2560;
pub const MOCK_WINDOW: usize = 2048;
/// Positions behind the end of a prompt the draft's context is kept for (`draft::CTX_KEEP`).
pub const MOCK_CTX_KEEP: usize = MOCK_WINDOW + 16;
/// Longest prompt on the GEMV path (`PrefillPath::GEMV_MAX_PROMPT`).
pub const MOCK_GEMV_MAX: usize = 128;

/// One invariant of the prefix cache the mock can break on purpose: the engine-level test for it must fail under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PrefixFault {
    #[default]
    None,
    /// A restore shares the partial last page with the entry instead of copying it: the first write of the suffix clobbers the donor's page.
    NoCopyOnWrite,
    /// A restore leaves the draft's context ring as the slot's previous owner had it.
    DraftNotRestored,
    /// A restore leaves the recurrent state as it was (zero) instead of the snapshot's.
    StateNotRestored,
    /// Every prompt is cacheable on one path, the GEMV-path ones included (the path rule ignored).
    PathIgnored,
    /// Releasing a handle does not drop its page references: pages leak.
    RefcountLeak,
    /// Releasing a handle frees its pages whatever else still references them.
    FreeWhileReferenced,
    /// (GLM shape) A restore leaves the raw-row ring as the slot's previous owner had it: the first pool completed after a prefix of a length that is
    /// not a multiple of 4 is built from stale rows.
    RingTailNotRestored,
    /// (GLM shape) A restore leaves the draft's carry (the last position's tap) as the previous owner had it.
    CarryNotRestored,
    /// (GLM shape) The copy of the partial last page leaves the pooled-key plane behind (the tokens are copied, the pools are not).
    PoolsNotCopied,
}

/// Pools per page in the GLM shape (one per 4 tokens).
const MOCK_POOLS_PER_PAGE: usize = MOCK_PAGE / 4;
/// Raw rows the GLM shape's per-slot ring keeps.
const MOCK_RAW_RING: usize = 256;

struct MockKv {
    pages: Vec<Vec<u32>>,
    /// The pooled-key plane, per page (the GLM shape; never cleared, like device memory a page's previous holder wrote).
    pools: Vec<Vec<u64>>,
    /// The NextN drafter's cache entry of each position of a page (the GLM shape): a function of the position's token and the tap of the position before it.
    mtp: Vec<Vec<u64>>,
    refs: Vec<u32>,
    free: Vec<u32>,
    tables: Vec<Vec<u32>>,
}

impl MockKv {
    fn new(pages: usize, slots: usize) -> Self {
        Self {
            pages: vec![vec![0; MOCK_PAGE]; pages],
            pools: vec![vec![0; MOCK_POOLS_PER_PAGE]; pages],
            mtp: vec![vec![0; MOCK_PAGE]; pages],
            refs: vec![0; pages],
            free: (0..pages as u32).rev().collect(),
            tables: vec![Vec::new(); slots],
        }
    }
    fn alloc(&mut self) -> u32 {
        let p = self.free.pop().expect("the mock's page pool is exhausted (a test sized it too small)");
        self.refs[p as usize] = 1;
        p
    }
    fn retain(&mut self, p: u32) {
        assert!(self.refs[p as usize] > 0, "retain of a free page {p}");
        self.refs[p as usize] += 1;
    }
    fn release(&mut self, p: u32) {
        let r = &mut self.refs[p as usize];
        assert!(*r > 0, "double release of page {p}");
        *r -= 1;
        if *r == 0 {
            self.free.push(p);
        }
    }
    fn ensure(&mut self, slot: usize, tokens: usize) {
        while self.tables[slot].len() * MOCK_PAGE < tokens {
            let p = self.alloc();
            self.tables[slot].push(p);
        }
    }
    fn write(&mut self, slot: usize, pos: usize, token: u32) {
        self.ensure(slot, pos + 1);
        let p = self.tables[slot][pos / MOCK_PAGE] as usize;
        self.pages[p][pos % MOCK_PAGE] = token.wrapping_add(1);
    }
    fn read(&self, slot: usize, n: usize) -> Vec<u32> {
        (0..n)
            .map(|pos| match self.tables[slot].get(pos / MOCK_PAGE) {
                Some(&p) => self.pages[p as usize][pos % MOCK_PAGE].wrapping_sub(1),
                None => 0,
            })
            .collect()
    }
    fn release_slot(&mut self, slot: usize) {
        for p in std::mem::take(&mut self.tables[slot]) {
            self.release(p);
        }
    }
    fn in_use(&self) -> usize {
        self.refs.iter().filter(|&&r| r > 0).count()
    }
}

struct MockSnap {
    state: u64,
    /// (GLM shape) the raw rows of the incomplete pool group, positions `len - len % 4 .. len`.
    raw_tail: Vec<u64>,
    /// (GLM shape) the draft's carry after `len` tokens.
    carry: u64,
    /// The draft ring's entries for positions `[len - 2048, len)`, in position order: `(position written, token)`.
    ring: Vec<(i64, u32)>,
    lo: usize,
}

struct MockCache {
    caps: PrefixCaps,
    snaps: Vec<Option<MockSnap>>,
    fault: PrefixFault,
    /// A pool-page cache (`with_pool_prefix_cache`): entries live in the KV pool's idle pages, reported by `prefix_pool_room`.
    pool: bool,
    /// Faithfully run out of pages: a capture is skipped (returns `None`) when the entries already hold so many distinct pages that the
    /// new snapshot would exceed the budget's page block — as the real backends' block pools do. Off: captures always succeed page-wise (the
    /// pool is oversized), so only the index's page budget bites, at insert time.
    strict_pages: bool,
    /// Distinct pages the entries hold, and how many entries hold each (a capture shares pages with its slot; several captures of one prompt
    /// share pages with each other).
    held: std::collections::HashMap<u32, u32>,
    /// Distinct pages held (the sum's size).
    held_pages: usize,
}

pub struct MockBackend {
    pub vocab: usize,
    pub fault: Fault,
    deep: bool,
    ctx: Vec<Vec<u32>>,
    pending: Vec<Vec<u32>>,
    prefill_calls: Vec<usize>,
    /// Recurrent state after the committed context, per slot (deep mode).
    state: Vec<u64>,
    /// Recurrent state after each row of the slot's last step (deep mode).
    pending_state: Vec<Vec<u64>>,
    /// Parent row of each row of the slot's last step (a chain: `i - 1`).
    pending_parents: Vec<Vec<i32>>,
    /// Verify trees (`Backend::step_tree`): every row's logits and state come from its own root path.
    trees: bool,
    slice: Option<usize>,
    deadline_rows: Option<usize>,
    /// `set_prefill_row_limit` answers false (a backend that cannot limit its prefill rows): the engine's control case.
    no_row_limit: bool,
    faults: Faults,
    step_delay: Duration,
    prefill_delay: Duration,
    /// `step` and `prefill_slice` calls so far (what `Faults` counts).
    step_calls: u64,
    slice_calls: u64,
    /// The error `take_error` hands out next, and whether a fatal one has been seen (it sticks).
    error: Option<BackendError>,
    latched: Option<BackendError>,
    kv: Option<MockKv>,
    cache: Option<MockCache>,
    /// The draft's context ring per slot (`position written, token`; position -1: never written), when drafts are native.
    ring: Option<Vec<Vec<(i64, u32)>>>,
    /// The recurrent state depends on the arithmetic path that fed a token (prefill above 128 tokens, prefill up to 128, decode).
    path_state: bool,
    /// The GLM shape (see the module documentation): the raw-row ring per slot and the draft carry per slot.
    glm: Option<GlmMock>,
    /// Report graph-cache counters (`MockOptions::graphs`).
    graphs: bool,
    /// The prefill floor a token (`with_prefill_floor`).
    floor_per_token: Option<Duration>,
    /// The next score request wants every row (`Backend::score_all_rows`), and the rows of the one that finished
    /// (`Backend::take_score_rows`): row `i` is the logits after the scored context's tokens `0..=i`.
    score_rows_on: bool,
    score_rows: Vec<Vec<f32>>,
    /// Score like a backend that reads out only the prompt's last row (`Backend::score_rows_supported` false).
    last_row_only: bool,
    /// Refuse the readout by name (`Backend::score_rows_refusal`): a build whose prefill chunk is below one tile.
    small_chunk_refusal: bool,
    /// Answer a readout with [`crate::score::RowRecords`] per slot instead of full rows: the slots a readout is in flight
    /// in (`Backend::score_begin`), with the records of the ones that finished.
    compact_rows: bool,
    records: std::collections::BTreeMap<usize, Option<crate::score::RowRecords>>,
    /// The decision geometry/readouts admitted per slot, and the selected rows of the one that finished.
    decisions: std::collections::BTreeMap<usize, crate::score::DecisionScore>,
    decision_rows: std::collections::BTreeMap<usize, Vec<Vec<f32>>>,
    /// Drop the last decision row (`Backend::take_decision_rows`) so the engine's count check can be tested.
    short_decision_rows: bool,
    /// Put a NaN in the first decision row so the engine's finite-value check can be tested.
    nan_decision_rows: bool,
    /// Serve the readout but not last-row scoring.
    readout_only: bool,
    /// Answer a readout the two-node way: full rows in ONE backend-wide vector (`Backend::take_score_rows`, kept because the
    /// trait's getter has no slot argument), and `release` drops them when the slot's readout was never taken. A readout whose
    /// records are taken after the slot is released loses its rows, so this pins the engine's completion order.
    tp_rows: bool,
    /// The slots a two-node readout is in flight in (`score_begin` .. `take_score_records` / `release`).
    tp_in_flight: std::collections::BTreeSet<usize>,
    /// Keep every row's full logits for `Backend::full_row` (`with_full_rows`): the last step's, by request and row, and each slot's
    /// last prompt row.
    full_rows: bool,
    last_step_full: Vec<Vec<Vec<f32>>>,
    /// The slot of each request of the last step (`RowAt::Step { req, .. }`).
    last_step_slots: Vec<usize>,
    prefill_full: std::collections::HashMap<usize, Vec<f32>>,
    /// The slots the engine watches (`Backend::watch_full_rows`): `full_row` refuses any other slot, as a real reader does, and a slot
    /// must be unwatched before it is released.
    watched: Vec<bool>,
    /// How many times the engine started watching a slot (shared, so a test can read it while the engine owns the mock).
    watches: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// What the GLM shape keeps per slot outside the pages.
struct GlmMock {
    raw: Vec<Vec<u64>>,
    carry: Vec<u64>,
}

impl MockBackend {
    pub fn new(vocab: usize, slots: usize, fault: Fault) -> Self {
        Self {
            vocab,
            fault,
            deep: false,
            ctx: vec![Vec::new(); slots],
            pending: vec![Vec::new(); slots],
            prefill_calls: vec![0; slots],
            state: vec![0; slots],
            pending_state: vec![Vec::new(); slots],
            pending_parents: vec![Vec::new(); slots],
            trees: false,
            slice: None,
            deadline_rows: None,
            no_row_limit: false,
            faults: Faults::default(),
            step_delay: Duration::ZERO,
            prefill_delay: Duration::ZERO,
            step_calls: 0,
            slice_calls: 0,
            error: None,
            latched: None,
            kv: None,
            cache: None,
            ring: None,
            path_state: false,
            glm: None,
            graphs: false,
            floor_per_token: None,
            score_rows_on: false,
            score_rows: Vec::new(),
            tp_rows: false,
            tp_in_flight: Default::default(),
            last_row_only: false,
            small_chunk_refusal: false,
            compact_rows: false,
            records: Default::default(),
            decisions: Default::default(),
            decision_rows: Default::default(),
            short_decision_rows: false,
            nan_decision_rows: false,
            readout_only: false,
            full_rows: false,
            last_step_full: Vec::new(),
            last_step_slots: Vec::new(),
            prefill_full: Default::default(),
            watched: vec![false; slots],
            watches: Default::default(),
        }
    }
    /// A counter of how many times the engine started watching a slot's full rows (`Backend::watch_full_rows(slot, true)`), readable
    /// after the mock moved into an engine.
    pub fn full_row_watches(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.watches.clone()
    }
    /// Drop every held full row: the window of [`crate::RowAt`] closes at the next call into the backend.
    fn forget_full_rows(&mut self) {
        self.last_step_full.clear();
        self.prefill_full.clear();
    }
    /// Read full logits rows back (`Backend::full_row`): the sampling penalties' exact fallback.
    pub fn with_full_rows(mut self) -> Self {
        self.full_rows = true;
        self
    }
    /// Answer a `prompt_logprobs` readout in the compact form (`Backend::take_score_records`), kept per slot.
    pub fn with_compact_score_rows(mut self) -> Self {
        self.compact_rows = true;
        self
    }
    /// Serve the readout only: `Backend::score_supported` false, `Backend::score_rows_supported` true.
    pub fn with_readout_only(mut self) -> Self {
        self.readout_only = true;
        self
    }
    /// State a lower bound on prefill time (`Backend::prefill_floor`) of `per_token` a prompt token, as a family with measured rates does.
    /// Score like a backend whose readout is the prompt's last row only (`Backend::score_rows_supported` false).
    pub fn with_last_row_scores_only(mut self) -> Self {
        self.last_row_only = true;
        self
    }

    /// Answer the readout the two-node way: full rows in one backend-wide vector that `release` drops unless the slot's
    /// readout was taken first (`Backend::take_score_records`). Pins the engine's completion order.
    pub fn with_tp_score_rows(mut self) -> Self {
        self.tp_rows = true;
        self
    }
    /// Refuse the readout by name, as a build whose prefill chunk is below one 64-row tile does (`Backend::score_rows_refusal`).
    pub fn with_small_chunk_refusal(mut self) -> Self {
        self.small_chunk_refusal = true;
        self
    }
    /// Return one fewer decision row than the request asked for.
    pub fn with_short_decision_rows(mut self) -> Self {
        self.short_decision_rows = true;
        self
    }
    /// Return a non-finite value in the first decision row.
    pub fn with_nan_decision_rows(mut self) -> Self {
        self.nan_decision_rows = true;
        self
    }

    pub fn with_prefill_floor(mut self, per_token: Duration) -> Self {
        self.floor_per_token = Some(per_token);
        self
    }
    /// A paged KV the logits are read from (see the module documentation), with room for `pages` pages in all.
    pub fn with_paged_kv(mut self, pages: usize) -> Self {
        let slots = self.ctx.len();
        self.kv = Some(MockKv::new(pages, slots));
        self
    }
    /// A prefix cache of `budget`: paged KV (sized for every slot to hold 64 pages, plus the cache's pages), snapshot slots, and the fault to
    /// inject (`PrefixFault::None` for the honest backend).
    pub fn with_prefix_cache(mut self, budget: gb_sched::prefix::CacheBudget, fault: PrefixFault) -> Self {
        let slots = self.ctx.len();
        self.kv = Some(MockKv::new(slots * 64 + budget.page_blocks, slots));
        self.cache = Some(MockCache {
            caps: PrefixCaps { namespace: 0x6D6F_636B, budget },
            snaps: (0..budget.snapshot_slots).map(|_| None).collect(),
            fault,
            pool: false,
            strict_pages: false,
            held: std::collections::HashMap::new(),
            held_pages: 0,
        });
        self.deep = true;
        self
    }
    /// A pool-page prefix cache: `snapshot_slots` snapshot slots and NO pages of its own; the KV pool is exactly `pool_pages` pages, the
    /// entries keep idle ones and the engine's room step evicts them for a live sequence (`Backend::prefix_pool_room`). A page the pool
    /// cannot give panics, so a room step that kept too little shows at once.
    pub fn with_pool_prefix_cache(mut self, snapshot_slots: usize, pool_pages: usize, fault: PrefixFault) -> Self {
        let slots = self.ctx.len();
        let budget =
            gb_sched::prefix::CacheBudget { snapshot_slots, page_blocks: 0, snapshot_bytes: 141 << 20, page_bytes: 3 << 20 };
        self.kv = Some(MockKv::new(pool_pages, slots));
        self.cache = Some(MockCache {
            caps: PrefixCaps { namespace: 0x6D6F_636B, budget },
            snaps: (0..snapshot_slots).map(|_| None).collect(),
            fault,
            pool: true,
            strict_pages: false,
            held: std::collections::HashMap::new(),
            held_pages: 0,
        });
        self.deep = true;
        self
    }
    /// Free pages of the paged KV (0 without one).
    pub fn free_pages(&self) -> usize {
        self.kv.as_ref().map_or(0, |k| k.free.len())
    }
    /// [`MockBackend::with_prefix_cache`] where a capture also runs out of pages when the entries already hold the whole page budget
    /// (the real backends' block-pool behavior; the engine's page-aware planning exists to make room before that happens).
    pub fn with_strict_cache_pages(mut self) -> Self {
        if let Some(c) = self.cache.as_mut() {
            c.strict_pages = true;
        }
        self
    }
    /// Drafts come from the draft context ring (kept like the real draft's: prompt rows from `total - 2064`, accepted rows as they commit).
    pub fn with_native_draft(mut self) -> Self {
        self.ring = Some(vec![vec![(-1, 0); MOCK_RING]; self.ctx.len()]);
        self
    }
    /// The recurrent state a token leaves depends on the path that fed it, as the Qwen backend's does (the decode GEMV for a prompt of up to
    /// 128 tokens, the pinned GEMM above, the window kernels for generated tokens). Implies a deep state.
    pub fn with_path_dependent_state(mut self) -> Self {
        self.path_state = true;
        self.deep = true;
        self
    }
    /// The GLM shape (see the module documentation): one arithmetic for every prompt length, a raw-row ring, a pooled-key plane in the pages and a
    /// draft carry. Chains only (no verify trees). Implies a deep state and no path dependence.
    pub fn with_glm_shape(mut self) -> Self {
        let slots = self.ctx.len();
        self.glm = Some(GlmMock { raw: vec![vec![0xDEAD_BEEF; MOCK_RAW_RING]; slots], carry: vec![0; slots] });
        self.path_state = false;
        self.deep = true;
        self
    }
    /// Pages with at least one holder (a slot or an entry).
    pub fn pages_in_use(&self) -> usize {
        self.kv.as_ref().map_or(0, |k| k.in_use())
    }
    /// Snapshot slots holding a snapshot.
    pub fn snapshots_in_use(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.snaps.iter().filter(|s| s.is_some()).count())
    }
    /// Pages the slot's table holds, for a test that checks sharing.
    pub fn slot_pages(&self, slot: usize) -> Vec<u32> {
        self.kv.as_ref().map(|k| k.tables[slot].clone()).unwrap_or_default()
    }
    /// How many holders a page has.
    pub fn page_refs(&self, page: u32) -> u32 {
        self.kv.as_ref().map_or(0, |k| k.refs[page as usize])
    }
    fn salt_prefill(&self, total: usize) -> u64 {
        if !self.path_state {
            0
        } else if total > MOCK_GEMV_MAX {
            0x1111_0000_0000
        } else {
            0x2222_0000_0000
        }
    }
    fn salt_decode(&self) -> u64 {
        if self.path_state {
            0x3333_0000_0000
        } else {
            0
        }
    }
    /// (GLM shape) The tap of a position: a function of the whole prefix, as a hidden state is.
    fn tap(state: u64) -> u64 {
        h(state, 0xCA77_0000_0001)
    }
    /// (GLM shape) Append position `pos`'s raw row (after the state `st`) to the slot's ring and complete the pool this position completes: its four
    /// members come from the ring, the pool lands in the page the slot's table holds for it.
    /// The drafter's cache entry of the position is built from its token and `prev_tap` (the tap of the position before it: the carry, for the first row
    /// of a chunk that continues a prompt).
    fn glm_append(&mut self, slot: usize, pos: usize, st: u64, token: u32, prev_tap: u64) {
        let Some(g) = self.glm.as_mut() else { return };
        g.raw[slot][pos % MOCK_RAW_RING] = h(st ^ 0x7A77_0000_0000, pos as u64);
        {
            let kv = self.kv.as_mut().expect("the GLM shape needs the paged KV");
            let page = kv.tables[slot][pos / MOCK_PAGE] as usize;
            kv.mtp[page][pos % MOCK_PAGE] = h(prev_tap, token as u64 + 1);
        }
        if (pos + 1) % 4 == 0 {
            let p = (pos + 1) / 4 - 1;
            let v = (0..4).rev().fold(0x9001u64, |v, back| h(v, g.raw[slot][(pos - back) % MOCK_RAW_RING]));
            let kv = self.kv.as_mut().expect("the GLM shape needs the paged KV");
            let page = kv.tables[slot][p / MOCK_POOLS_PER_PAGE] as usize;
            kv.pools[page][p % MOCK_POOLS_PER_PAGE] = v;
        }
    }
    /// (GLM shape) A digest of the drafter's cache entries of positions `0..n`, read through the slot's pages: 0 for another shape.
    fn glm_mtp_digest(&self, slot: usize, n: usize) -> u64 {
        if self.glm.is_none() {
            return 0;
        }
        let kv = self.kv.as_ref().expect("the GLM shape needs the paged KV");
        (0..n).fold(0x77DEAD, |d, pos| h(d, kv.mtp[kv.tables[slot][pos / MOCK_PAGE] as usize][pos % MOCK_PAGE]))
    }
    /// (GLM shape) A digest of the pools a row at position `pos` sees (the complete ones), read through the slot's pages: 0 for another shape.
    fn glm_digest(&self, slot: usize, pos: usize) -> u64 {
        if self.glm.is_none() {
            return 0;
        }
        let kv = self.kv.as_ref().expect("the GLM shape needs the paged KV");
        (0..(pos + 1) / 4).fold(0x1D1E57u64, |d, p| {
            let page = kv.tables[slot][p / MOCK_POOLS_PER_PAGE] as usize;
            h(d, kv.pools[page][p % MOCK_POOLS_PER_PAGE])
        })
    }
    /// Feed `tokens` (positions `start..`) of a prompt of `total` tokens into `slot`: KV, recurrent state, the draft's ring, and a snapshot at
    /// every cut the feed passes. Returns the candidates after the last token.
    #[allow(clippy::too_many_arguments)]
    fn feed(
        &mut self,
        slot: usize,
        start: usize,
        tokens: &[u32],
        total: usize,
        cuts: &[usize],
        captured: &mut Vec<Captured>,
        candidates: usize,
    ) -> RowOutput {
        assert_eq!(self.ctx[slot].len(), start, "prefill must continue the slot's context");
        let salt = self.salt_prefill(total);
        // the draft's context starts at the end of the prompt minus its keep, or earlier when a snapshot needs the window before its cut
        let ctx_from = cuts
            .iter()
            .filter(|&&c| c > start)
            .map(|&c| c.saturating_sub(MOCK_WINDOW))
            .chain(std::iter::once(total.saturating_sub(MOCK_CTX_KEEP)))
            .min()
            .unwrap();
        // (GLM shape) the first row of a chunk that continues a prompt reads the carry: the tap of the position before it
        let mut prev_tap = match &self.glm {
            Some(g) if start > 0 => g.carry[slot],
            _ => 0,
        };
        for (i, &t) in tokens.iter().enumerate() {
            let pos = start + i;
            self.ctx[slot].push(t);
            if let Some(kv) = self.kv.as_mut() {
                kv.write(slot, pos, t);
            }
            self.state[slot] = fold_state_on(self.state[slot], t, salt);
            self.glm_append(slot, pos, self.state[slot], t, prev_tap);
            prev_tap = Self::tap(self.state[slot]);
            if let Some(ring) = self.ring.as_mut() {
                if pos >= ctx_from {
                    ring[slot][pos % MOCK_RING] = (pos as i64, t);
                }
            }
            if self.cache.is_some() && cuts.contains(&(pos + 1)) {
                if let Some(c) = self.capture(slot, pos + 1) {
                    captured.push(c);
                }
            }
        }
        self.prefill_calls[slot] += 1;
        let n = start + tokens.len();
        let ctx = match &self.kv {
            Some(kv) => kv.read(slot, n),
            None => self.ctx[slot].clone(),
        };
        if let Some(g) = self.glm.as_mut() {
            g.carry[slot] = Self::tap(self.state[slot]);
        }
        let st = self.state[slot] ^ self.glm_digest(slot, n - 1);
        let l = self.logits_at(&ctx, st);
        self.prefill_row(slot, l, candidates)
    }
    /// The candidates of a prompt's last row `l`, keeping `l` for `full_row` when full rows are on.
    fn prefill_row(&mut self, slot: usize, l: Vec<f32>, candidates: usize) -> RowOutput {
        let (ids, values) = top_candidates(&l, candidates);
        if self.full_rows {
            self.prefill_full.insert(slot, l);
        }
        RowOutput { ids, values }
    }
    /// A snapshot of `slot`'s state after `len` tokens: the recurrent state, the draft ring's window, references to the pages.
    fn capture(&mut self, slot: usize, len: usize) -> Option<Captured> {
        let cache = self.cache.as_mut()?;
        let snap = cache.snaps.iter().position(|s| s.is_none())?;
        let kv = self.kv.as_mut()?;
        let pages: Vec<u32> = kv.tables[slot][..len.div_ceil(MOCK_PAGE)].to_vec();
        // the block pool is short: skip the cut (the prompt still prefills uncached), as the real backends do when their pool has no free
        // blocks
        if cache.strict_pages {
            let new_pages = pages.iter().filter(|p| !cache.held.contains_key(p)).count();
            if cache.held_pages + new_pages > cache.caps.budget.page_blocks {
                return None;
            }
        }
        for &p in &pages {
            kv.retain(p);
        }
        for &p in &pages {
            let e = cache.held.entry(p).or_insert(0);
            *e += 1;
        }
        cache.held_pages = cache.held.len();
        let lo = len.saturating_sub(MOCK_WINDOW);
        let ring = match &self.ring {
            Some(r) => (lo..len).map(|pos| r[slot][pos % MOCK_RING]).collect(),
            None => Vec::new(),
        };
        let tail = len % 4;
        let raw_tail = match &self.glm {
            Some(g) => (0..tail).map(|i| g.raw[slot][(len - tail + i) % MOCK_RAW_RING]).collect(),
            None => Vec::new(),
        };
        cache.snaps[snap] = Some(MockSnap { state: self.state[slot], raw_tail, carry: Self::tap(self.state[slot]), ring, lo });
        Some(Captured { len, handle: PrefixHandle { snap: snap as u32, pages } })
    }
    fn clear_slot(&mut self, slot: usize) {
        self.ctx[slot].clear();
        self.pending[slot].clear();
        self.pending_state[slot].clear();
        self.pending_parents[slot].clear();
        self.state[slot] = 0;
        self.prefill_calls[slot] = 0;
        if let Some(kv) = self.kv.as_mut() {
            kv.release_slot(slot);
        }
    }
    /// Verify trees (`Backend::step_tree`): every row's logits come from its own root path, as serial decoding of that path gives them.
    pub fn with_trees(mut self) -> Self {
        self.trees = true;
        self
    }
    /// One window of every request: `(slot, tokens, parents, first position)`, parents as row indices (a chain is `i - 1`). Row `j`'s context is
    /// the committed context plus the tokens on its root path, its recurrent state the state folded along that path. A chain's rows are written
    /// to the paged KV at their positions (a rejected row's stays, beyond the committed length); a tree's never are (siblings share positions):
    /// `commit_path` writes the accepted path's.
    fn run_step(&mut self, reqs: &[(usize, Vec<u32>, Vec<i32>, u64)], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.step_calls += 1;
        let n = self.step_calls;
        if self.faults.panic_at_step == Some(n) {
            panic!("injected panic at step {n}");
        }
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        if self.faults.fatal_at_step.is_some_and(|f| n >= f) && self.latched.is_none() {
            self.latched = Some(BackendError::fatal(format!("injected fatal error at step {n}")));
        }
        if let Some(from) = self.faults.retryable_from_step {
            if n >= from && n < from + self.faults.retryable_steps {
                self.error = Some(BackendError::retryable(format!("injected recoverable error at step {n}")));
            }
        }
        // like the CUDA backend, a step that failed hands back NaN rows along with its error
        let failed = self.latched.is_some() || self.error.is_some();
        let poison = self.faults.poison_first_token;
        let keep_full = self.full_rows;
        let mut full: Vec<Vec<Vec<f32>>> = Vec::new();
        let out = reqs
            .iter()
            .map(|(slot, tokens, parents, first)| {
                let slot = *slot;
                let poisoned = failed || poison.is_some_and(|t| self.ctx[slot].first() == Some(&t));
                assert_eq!(self.ctx[slot].len() as u64, *first, "step must continue the slot's context");
                self.pending[slot] = tokens.clone();
                self.pending_parents[slot] = parents.clone();
                let salt = self.salt_decode();
                let mut states: Vec<u64> = Vec::with_capacity(tokens.len());
                for (j, &t) in tokens.iter().enumerate() {
                    let from = if parents[j] < 0 { self.state[slot] } else { states[parents[j] as usize] };
                    states.push(fold_state_on(from, t, salt));
                }
                self.pending_state[slot] = states.clone();
                let chain = parents.iter().enumerate().all(|(i, &p)| p == i as i32 - 1);
                assert!(chain || self.glm.is_none(), "the GLM shape verifies chains only");
                let base = match self.kv.as_mut() {
                    Some(kv) => {
                        if chain {
                            for (j, &t) in tokens.iter().enumerate() {
                                kv.write(slot, *first as usize + j, t);
                            }
                        }
                        Some(kv.read(slot, *first as usize))
                    }
                    None => None,
                };
                if chain && self.glm.is_some() {
                    // the window appends every row's raw row and completes the pools they complete (a rejected row's are overwritten by the next window)
                    for j in 0..tokens.len() {
                        let prev = Self::tap(if j == 0 { self.state[slot] } else { states[j - 1] });
                        self.glm_append(slot, *first as usize + j, states[j], tokens[j], prev);
                    }
                }
                (0..tokens.len())
                    .map(|j| {
                        let mut path = vec![j];
                        while parents[*path.last().unwrap()] >= 0 {
                            path.push(parents[*path.last().unwrap()] as usize);
                        }
                        let mut c = base.clone().unwrap_or_else(|| self.ctx[slot].clone());
                        c.extend(path.iter().rev().map(|&r| tokens[r]));
                        let l = self.logits_at(&c, states[j] ^ self.glm_digest(slot, *first as usize + j));
                        let (ids, values) = top_candidates(&l, candidates);
                        let mut r = RowOutput { ids, values };
                        if self.fault == Fault::WindowDependent && j >= 1 {
                            // demote the top candidate below the second one
                            if r.values.len() > 1 {
                                r.values[0] = r.values[1] - 0.25;
                                let (ids, vals) = reorder(&r.ids, &r.values);
                                r = RowOutput { ids, values: vals };
                            }
                        }
                        if poisoned {
                            r.values.iter_mut().for_each(|v| *v = f32::NAN);
                        }
                        (r, keep_full.then_some(l))
                    })
                    .collect::<Vec<_>>()
            })
            .map(|rows: Vec<(RowOutput, Option<Vec<f32>>)>| {
                full.push(rows.iter().filter_map(|(_, l)| l.clone()).collect());
                rows.into_iter().map(|(r, _)| r).collect()
            })
            .collect();
        if keep_full {
            self.last_step_full = full;
            self.last_step_slots = reqs.iter().map(|r| r.0).collect();
        }
        out
    }
    /// Loud failures on demand (see [`Faults`]).
    pub fn with_faults(mut self, faults: Faults) -> Self {
        self.faults = faults;
        self
    }
    /// Sleep in every `step` and every prefill slice, so a test can observe requests that are queued, prefilling or running.
    pub fn with_latency(mut self, step: Duration, prefill_slice: Duration) -> Self {
        self.step_delay = step;
        self.prefill_delay = prefill_slice;
        self
    }
    /// Prefill in slices of `n` tokens (the default prefills everything at once): lets tests interleave decoding with a prefill.
    pub fn with_prefill_slice(mut self, n: usize) -> Self {
        self.slice = Some(n.max(1));
        self
    }
    /// Refuse the engine's prefill row limit (`set_prefill_row_limit` returns false), as a backend that cannot slice row-invariantly.
    pub fn without_row_limit(mut self) -> Self {
        self.no_row_limit = true;
        self
    }
    /// Make the logits depend on a persisted recurrent state, not only on the token list.
    pub fn with_deep_state(mut self) -> Self {
        self.deep = true;
        self
    }
    /// The full logits of the row after `ctx` at recurrent state `state`.
    fn logits_at(&self, ctx: &[u32], state: u64) -> Vec<f32> {
        let mut l = mock_logits(ctx, self.vocab);
        if self.deep && h(state, 99) % 4 == 0 {
            // a quarter of positions have their argmax decided by the recurrent state alone
            let k = (h(state, 7) % self.vocab as u64) as usize;
            l[k] = 7.0;
        }
        l
    }
}

impl Backend for MockBackend {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> crate::RowLimit {
        if self.no_row_limit {
            return crate::RowLimit::Unsupported("mock built without a row limit");
        }
        self.deadline_rows = rows;
        crate::RowLimit::Applied
    }
    crate::plain_hooks!(step_budget);
    fn cold_step_budget(&self) -> Option<Duration> {
        Some(self.step_delay + self.prefill_delay + Duration::from_millis(50))
    }
    fn prefill_floor(&self, from: usize, to: usize) -> Option<Duration> {
        self.floor_per_token.map(|t| t.saturating_mul(to.saturating_sub(from) as u32))
    }
    fn graph_counters(&self) -> crate::GraphTelemetry {
        if !self.graphs {
            return crate::GraphTelemetry::NoGraphs;
        }
        crate::GraphTelemetry::Counted(crate::GraphCounters {
            replays: self.step_calls,
            eager_windows: self.slice_calls,
            ..Default::default()
        })
    }
    fn score_supported(&self) -> bool {
        self.glm.is_none() && !self.readout_only
    }
    fn score_rows_supported(&self) -> bool {
        self.glm.is_none() && !self.last_row_only && !self.small_chunk_refusal
    }
    fn score_rows_refusal(&self) -> Option<String> {
        self.small_chunk_refusal.then(|| {
            "--prefill-chunk is below 64: the readout runs whole 64-row tiles, and this build's prefill chunk cannot hold one; restart with --prefill-chunk 64 or more (generation is unaffected)".to_string()
        })
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        if self.tp_rows && all_rows {
            self.tp_in_flight.insert(slot);
        } else {
            self.tp_in_flight.remove(&slot);
        }
        self.decisions.remove(&slot);
        self.decision_rows.remove(&slot);
        if self.compact_rows && all_rows {
            self.records.insert(slot, None);
        } else {
            self.records.remove(&slot);
        }
    }
    fn decision_score_supported(&self) -> bool {
        self.glm.is_none() && !self.readout_only && !self.last_row_only
    }
    fn decision_max_rows(&self) -> Option<usize> {
        // `with_prefill_slice` is this mock's single-call cap. `None` prefills a whole prompt in one call.
        if self.decision_score_supported() {
            self.slice
        } else {
            None
        }
    }
    fn decision_begin(&mut self, slot: usize, decision: &crate::score::DecisionScore) {
        self.decisions.insert(slot, decision.clone());
    }
    fn take_decision_rows(&mut self, slot: usize) -> Vec<Vec<f32>> {
        let mut rows = self.decision_rows.remove(&slot).unwrap_or_default();
        if self.short_decision_rows {
            rows.pop();
        }
        if self.nan_decision_rows {
            if let Some(row) = rows.first_mut() {
                if let Some(v) = row.first_mut() {
                    *v = f32::NAN;
                }
            }
        }
        rows
    }
    fn take_score_records(&mut self, slot: usize) -> Option<crate::score::RowRecords> {
        // the entry goes with the take, which is what keeps a two-node readout's rows alive across the release
        self.tp_in_flight.remove(&slot);
        self.records.remove(&slot).flatten()
    }
    fn score_all_rows(&mut self, on: bool) {
        self.score_rows_on = on;
        self.score_rows.clear();
    }
    fn take_score_rows(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.score_rows)
    }
    fn score_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        cuts: &[usize],
    ) -> Result<crate::score::ScoreStep, BackendError> {
        if self.glm.is_some() || (self.readout_only && !self.records.contains_key(&slot)) {
            return Err(crate::score::unsupported_backend());
        }
        let decision = self.decisions.contains_key(&slot);
        if decision && (done != 0 || self.deadline_rows.is_some()) {
            return Err(BackendError::refused("a decision read is one complete slice"));
        }
        let c = self.prefill_slice_cuts(slot, prompt, &[], done, 1, cuts);
        if let Some(e) = self.take_error() {
            for h in c.captured {
                self.prefix_release(h.handle);
            }
            return Err(e);
        }
        let row = if c.step.done == prompt.len() {
            // Read the CURRENT slot's fed context, including any restored prefix, not the caller's
            // unexecuted prompt or a previous candidate buffer.
            let ctx = self.kv.as_ref().map_or_else(|| self.ctx[slot].clone(), |kv| kv.read(slot, self.ctx[slot].len()));
            let mut logits = mock_logits(&ctx, self.vocab);
            if self.deep && h(self.state[slot], 99) % 4 == 0 {
                logits[(h(self.state[slot], 7) % self.vocab as u64) as usize] = 7.0;
            }
            let wants_rows = self.records.contains_key(&slot) || self.score_rows_on || self.decisions.contains_key(&slot);
            if wants_rows {
                // every row of the scored context: row i follows tokens 0..=i (it predicts token i + 1); the last is the returned row
                let mut rows: Vec<Vec<f32>> = (1..ctx.len()).map(|n| mock_logits(&ctx[..n], self.vocab)).collect();
                rows.push(logits.clone());
                if let Some(rec) = self.records.get_mut(&slot) {
                    // the compact form of the same rows, for this slot alone: it REPLACES the full rows
                    *rec = Some(crate::score::RowRecords::from_rows(&rows, &ctx));
                } else if self.score_rows_on {
                    self.score_rows = rows.clone();
                }
                if let Some(decision) = self.decisions.get(&slot) {
                    self.decision_rows
                        .insert(slot, decision.readout_positions.iter().filter_map(|&p| rows.get(p).cloned()).collect());
                }
            }
            Some(logits)
        } else {
            None
        };
        Ok(crate::score::ScoreStep { done: c.step.done, row, captured: c.captured })
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn full_rows(&self) -> crate::FullRows {
        if self.full_rows {
            crate::FullRows::Readable
        } else {
            crate::FullRows::Unsupported("mock: full rows off (--mock full_rows=0)")
        }
    }
    fn full_row(&mut self, at: crate::RowAt) -> crate::FullRow {
        if !self.full_rows {
            return crate::FullRow::Unsupported("mock: full rows off (--mock full_rows=0)");
        }
        let slot = match at {
            crate::RowAt::Step { req, .. } => self.last_step_slots.get(req).copied(),
            crate::RowAt::Prefill { slot } => Some(slot),
        };
        if !slot.is_some_and(|s| self.watched.get(s).copied().unwrap_or(false)) {
            return crate::FullRow::Unsupported("mock: that slot is not watched (Backend::watch_full_rows)");
        }
        let row = match at {
            crate::RowAt::Step { req, row } => self.last_step_full.get(req).and_then(|r| r.get(row)).cloned(),
            crate::RowAt::Prefill { slot } => self.prefill_full.get(&slot).cloned(),
        };
        row.map_or(crate::FullRow::Unsupported("mock: that row is no longer held"), crate::FullRow::Row)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        assert!(self.watched[slot] != on, "slot {slot}: watch_full_rows({on}) twice in a row");
        self.watched[slot] = on;
        if on {
            self.watches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn take_error(&mut self) -> Option<BackendError> {
        // a fatal error sticks, as a device fault does; anything else is reported once
        self.latched.clone().or_else(|| self.error.take())
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[crate::ImageSpan],
        done: usize,
        candidates: usize,
    ) -> crate::PrefillStep {
        assert!(!self.decisions.contains_key(&slot), "slot {slot}: decision geometry leaked into a generation prefill");
        self.prefill_slice_cuts(slot, prompt, images, done, candidates, &[]).step
    }
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[crate::ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> crate::CutStep {
        // a prompt row of another slot may still be read (several prompts finish in one `prefill_slices`); a step's rows may not
        self.last_step_full.clear();
        self.slice_calls += 1;
        if self.faults.panic_at_prefill == Some(self.slice_calls) {
            panic!("injected panic in prefill slice {}", self.slice_calls);
        }
        if !self.prefill_delay.is_zero() {
            std::thread::sleep(self.prefill_delay);
        }
        let n = prompt.len();
        let end = (done + self.slice.unwrap_or(n).min(self.deadline_rows.unwrap_or(usize::MAX))).min(n);
        if self.kv.is_some() || self.ring.is_some() || self.path_state {
            // the prompt's total picks the path; a slice that starts a prompt begins its slot (a restored one has `done > 0`)
            if done == 0 {
                self.clear_slot(slot);
            }
            let mut captured = Vec::new();
            let r = self.feed(slot, done, &prompt[done..end], n, cuts, &mut captured, candidates);
            return crate::CutStep { step: crate::PrefillStep { done: end, row: (end == n).then_some(r) }, captured };
        }
        if done == 0 && images.is_empty() && self.slice.is_none() {
            let row = Some(self.prefill(slot, 0, prompt, candidates));
            return crate::CutStep { step: crate::PrefillStep { done: n, row }, captured: Vec::new() };
        }
        let r = self.prefill(slot, done as u64, &prompt[done..end], candidates);
        crate::CutStep { step: crate::PrefillStep { done: end, row: (end == n).then_some(r) }, captured: Vec::new() }
    }
    fn prefix_store(&self) -> crate::PrefixStore {
        crate::PrefixStore::from_caps(self.cache.as_ref().map(|c| c.caps), "mock built without a prefix cache")
    }
    fn prefix_path(&self, total: usize) -> Option<u32> {
        let c = self.cache.as_ref()?;
        // the GLM shape has one arithmetic for every length: no path rule, every prompt may be cached
        (total > MOCK_GEMV_MAX || c.fault == PrefixFault::PathIgnored || self.glm.is_some()).then_some(1)
    }
    fn prefix_free_snapshots(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.snaps.iter().filter(|s| s.is_none()).count())
    }
    fn prefix_pool_room(&self) -> Option<PoolRoom> {
        let (c, kv) = (self.cache.as_ref()?, self.kv.as_ref()?);
        c.pool.then(|| PoolRoom {
            page_tokens: MOCK_PAGE,
            pool_pages: kv.refs.len(),
            free_pages: kv.free.len(),
            slot_pages: kv.tables.iter().map(|t| t.len()).collect(),
            write_ahead_tokens: 0,
        })
    }
    fn prefix_free_pages(&self) -> crate::FreePages {
        // only the strict mode reports a real page count (the engine's page-aware planning then works against it); the loose mock's
        // oversized pool never runs out, so it keeps the pre-page-aware behavior
        crate::FreePages::from_count(
            self.cache.as_ref().and_then(|c| c.strict_pages.then(|| c.caps.budget.page_blocks - c.held_pages)),
            "the loose mock pool never runs out",
        )
    }
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        self.forget_full_rows();
        self.clear_slot(slot);
        let (Some(cache), Some(kv)) = (self.cache.as_ref(), self.kv.as_mut()) else { return Err("no prefix cache".into()) };
        let snap = cache.snaps.get(handle.snap as usize).and_then(|s| s.as_ref()).ok_or("the snapshot slot is empty")?;
        let fault = cache.fault;
        let full = len / MOCK_PAGE;
        for (i, &p) in handle.pages.iter().enumerate() {
            if i < full || fault == PrefixFault::NoCopyOnWrite {
                kv.retain(p);
                kv.tables[slot].push(p);
            } else {
                // the partial last page: the slot gets its own copy, so its first write cannot touch the entry's (or the donor's) page
                let np = kv.alloc();
                let content = kv.pages[p as usize].clone();
                kv.pages[np as usize] = content;
                if fault != PrefixFault::PoolsNotCopied {
                    let pools = kv.pools[p as usize].clone();
                    kv.pools[np as usize] = pools;
                }
                let entries = kv.mtp[p as usize].clone();
                kv.mtp[np as usize] = entries;
                kv.tables[slot].push(np);
            }
        }
        if let Some(g) = self.glm.as_mut() {
            // the raw rows of the incomplete pool group go back into the slot's ring, and the draft's carry with them
            if fault != PrefixFault::RingTailNotRestored {
                let tail = len % 4;
                for (i, &v) in snap.raw_tail.iter().enumerate() {
                    g.raw[slot][(len - tail + i) % MOCK_RAW_RING] = v;
                }
            }
            if fault != PrefixFault::CarryNotRestored {
                g.carry[slot] = snap.carry;
            }
        }
        if fault != PrefixFault::StateNotRestored {
            self.state[slot] = snap.state;
        }
        if let (Some(ring), true) = (self.ring.as_mut(), fault != PrefixFault::DraftNotRestored) {
            for (i, &e) in snap.ring.iter().enumerate() {
                ring[slot][(snap.lo + i) % MOCK_RING] = e;
            }
        }
        self.ctx[slot] = kv.read(slot, len);
        Ok(())
    }
    fn prefix_release(&mut self, handle: PrefixHandle) {
        let (Some(cache), Some(kv)) = (self.cache.as_mut(), self.kv.as_mut()) else { return };
        assert!(cache.snaps[handle.snap as usize].take().is_some(), "snapshot slot {} released twice", handle.snap);
        match cache.fault {
            PrefixFault::RefcountLeak => {}
            PrefixFault::FreeWhileReferenced => {
                for &p in &handle.pages {
                    if kv.refs[p as usize] > 0 {
                        kv.refs[p as usize] = 0;
                        kv.free.push(p);
                    }
                }
            }
            _ => {
                for &p in &handle.pages {
                    kv.release(p);
                }
            }
        }
        // the entries' page mirror drops the pages no entry holds any more (the index's `page_refs`)
        for &p in &handle.pages {
            match cache.held.get_mut(&p) {
                Some(n) if *n > 1 => *n -= 1,
                _ => {
                    cache.held.remove(&p);
                }
            }
        }
        cache.held_pages = cache.held.len();
    }
    fn propose(&mut self, slot: usize, tokens: &[u32], _s: &Sampling, max: usize) -> Option<Vec<u32>> {
        // a drafting head may overwrite the trunk's logits buffer (MTP, NextN): the rows of the last call are gone
        self.forget_full_rows();
        if self.glm.is_some() {
            // the GLM drafter reads its cache from the pages (a hit shares them): the entries of the committed positions `0..p` (the token at `p` has
            // not been fed), each built from its token and the tap before it (a restored carry builds the first entry after the cut); the pools of those
            // positions take part too, as the draft's own indexer reads them
            let p = tokens.len() - 1;
            let acc = h(h(0x5EED, self.glm_mtp_digest(slot, p)), if p > 0 { self.glm_digest(slot, p - 1) } else { 0 });
            let mut ctx = tokens.to_vec();
            let mut out = Vec::new();
            for i in 0..max {
                let l = mock_logits(&ctx, self.vocab);
                let (ids, _) = top_candidates(&l, 1);
                let mut t = ids[0];
                if h(acc, (p + i) as u64) % 5 == 0 {
                    t = (t + 1) % self.vocab as u32;
                }
                out.push(t);
                ctx.push(t);
            }
            return Some(out);
        }
        let ring = self.ring.as_ref()?;
        // the draft reads its context from the ring: the positions a block at the anchor's position can attend to
        let p = tokens.len() - 1;
        let lo = p.saturating_sub(MOCK_WINDOW);
        let mut acc = 0x5EED_u64;
        let mut ctx: Vec<u32> = (lo..p)
            .map(|pos| {
                let (at, t) = ring[slot][pos % MOCK_RING];
                let t = if at == pos as i64 { t } else { 0 };
                acc = h(acc, (t as u64) << 1 | (at == pos as i64) as u64);
                t
            })
            .collect();
        ctx.push(tokens[p]);
        let mut out = Vec::new();
        for i in 0..max {
            let l = mock_logits(&ctx, self.vocab);
            let (ids, _) = top_candidates(&l, 1);
            let mut t = ids[0];
            if h(acc, (p + i) as u64) % 5 == 0 {
                t = (t + 1) % self.vocab as u32;
            }
            out.push(t);
            ctx.push(t);
        }
        Some(out)
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        if self.kv.is_some() || self.ring.is_some() || self.path_state {
            let total = start as usize + tokens.len();
            return self.feed(slot, start as usize, tokens, total, &[], &mut Vec::new(), candidates);
        }
        assert_eq!(self.ctx[slot].len() as u64, start, "prefill must continue the slot's context");
        self.ctx[slot].extend_from_slice(tokens);
        self.prefill_calls[slot] += 1;
        for &t in tokens {
            self.state[slot] = fold_state(self.state[slot], t);
        }
        let l = self.logits_at(&self.ctx[slot], self.state[slot]);
        let mut r = self.prefill_row(slot, l, candidates);
        if self.fault == Fault::ChunkDependent && self.prefill_calls[slot] > 1 {
            r.values[0] = f32::from_bits(r.values[0].to_bits() ^ 1);
            // flip a tie-break-relevant bit and swap the top two so the sample can change
            if r.values.len() > 1 {
                r.values.swap(0, 1);
                r.ids.swap(0, 1);
            }
        }
        r
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.forget_full_rows();
        // a chain: every row's parent is the row before it
        let chains: Vec<(usize, Vec<u32>, Vec<i32>, u64)> = reqs
            .iter()
            .map(|q| (q.slot, q.tokens.clone(), (0..q.tokens.len() as i32).map(|i| i - 1).collect(), q.first_position))
            .collect();
        self.run_step(&chains, candidates)
    }
    fn supports_trees(&self) -> bool {
        self.trees
    }
    fn step_tree(&mut self, reqs: &[crate::TreeRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.forget_full_rows();
        assert!(
            self.trees || reqs.iter().all(crate::TreeRequest::is_chain),
            "this backend does not verify trees (supports_trees is false)"
        );
        let trees: Vec<(usize, Vec<u32>, Vec<i32>, u64)> =
            reqs.iter().map(|q| (q.slot, q.tokens.clone(), q.parents.clone(), q.first_position)).collect();
        self.run_step(&trees, candidates)
    }
    fn commit_path(&mut self, slot: usize, path: &[usize]) {
        self.forget_full_rows();
        let p = std::mem::take(&mut self.pending[slot]);
        let st = std::mem::take(&mut self.pending_state[slot]);
        let parents = std::mem::take(&mut self.pending_parents[slot]);
        assert!(
            self.trees || path.iter().enumerate().all(|(i, &r)| i == r),
            "this backend does not commit a tree path: {path:?}"
        );
        assert!(!path.is_empty() && path[0] == 0, "a committed path starts at the root: {path:?}");
        for w in path.windows(2) {
            assert_eq!(parents[w[1]], w[0] as i32, "row {} is not a child of row {} in {parents:?}", w[1], w[0]);
        }
        assert!(path.iter().all(|&r| r < p.len()), "commit_path({path:?}) of a {}-row step", p.len());
        let first = self.ctx[slot].len();
        self.ctx[slot].extend(path.iter().map(|&r| p[r]));
        // the accepted rows enter the paged KV at their places on the path (a tree window wrote none of its rows)
        if let Some(kv) = self.kv.as_mut() {
            for (j, &r) in path.iter().enumerate() {
                kv.write(slot, first + j, p[r]);
            }
        }
        // the draft's context grows by exactly the rows the target committed
        if let Some(ring) = self.ring.as_mut() {
            for (j, &r) in path.iter().enumerate() {
                ring[slot][(first + j) % MOCK_RING] = ((first + j) as i64, p[r]);
            }
        }
        self.state[slot] = if self.fault == Fault::RollbackLeak { *st.last().unwrap() } else { st[*path.last().unwrap()] };
        if let Some(g) = self.glm.as_mut() {
            g.carry[slot] = Self::tap(self.state[slot]);
        }
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.forget_full_rows();
        let p = std::mem::take(&mut self.pending[slot]);
        let st = std::mem::take(&mut self.pending_state[slot]);
        assert!(keep >= 1 && keep <= p.len(), "commit({keep}) of a {}-row step", p.len());
        let first = self.ctx[slot].len();
        self.ctx[slot].extend_from_slice(&p[..keep]);
        // the draft's context grows by exactly the rows the target committed
        if let Some(ring) = self.ring.as_mut() {
            for (j, &t) in p[..keep].iter().enumerate() {
                ring[slot][(first + j) % MOCK_RING] = ((first + j) as i64, t);
            }
        }
        self.state[slot] = if self.fault == Fault::RollbackLeak { *st.last().unwrap() } else { st[keep - 1] };
        if let Some(g) = self.glm.as_mut() {
            g.carry[slot] = Self::tap(self.state[slot]);
        }
    }
    fn release(&mut self, slot: usize) {
        assert!(!self.watched[slot], "slot {slot} released while its full rows are still watched");
        // a two-node readout that was never taken leaves its rows in the shared vector
        if self.tp_rows && self.tp_in_flight.remove(&slot) {
            self.score_rows.clear();
        }
        self.forget_full_rows();
        self.records.remove(&slot);
        self.decisions.remove(&slot);
        self.decision_rows.remove(&slot);
        self.prefill_full.remove(&slot);
        // the draft's ring is not cleared: the next owner of the slot finds the previous one's keys, as on the GPU
        self.clear_slot(slot);
    }
}

fn reorder(ids: &[u32], vals: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let mut idx: Vec<usize> = (0..ids.len()).collect();
    idx.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap().then(ids[a].cmp(&ids[b])));
    (idx.iter().map(|&i| ids[i]).collect(), idx.iter().map(|&i| vals[i]).collect())
}

/// Test drafter: follows the mock's argmax chain and corrupts some guesses deterministically, so rounds
/// see full, partial and zero acceptance. Stands in for DFlash2 until the GPU drafter exists.
pub struct ChainDrafter {
    pub vocab: usize,
    pub corrupt_every: u64,
}

/// A drafter with a distribution of its own, close to the target's: the mock's logits plus a deterministic perturbation of size `eps` per
/// token (`eps` 0: the drafter's logits ARE the target's). It chains like a NextN head (each draft is fed back as the next token) and proposes
/// by `pick`: its argmax, or the target's keyed draw over its own candidates at the draft's own position (`gb_spec::DraftPick`), which is what the
/// GLM NextN head does with `REXL3_GLM_DRAFT_NOISE`. `wrong_at` makes every draft of that depth (0-based) a wrong id, `shift_position` draws the
/// noise of another position (a deliberate bug for the mutation checks). Counts the proposals it made.
pub struct HeadDrafter {
    pub vocab: usize,
    pub eps: f32,
    pub pick: gb_spec::DraftPick,
    pub wrong_at: Option<usize>,
    /// Every draft is a wrong id (a head that is numerically clean and always wrong).
    pub always_wrong: bool,
    pub shift_position: i64,
}

impl HeadDrafter {
    pub fn new(vocab: usize, eps: f32, pick: gb_spec::DraftPick) -> Self {
        Self { vocab, eps, pick, wrong_at: None, always_wrong: false, shift_position: 0 }
    }

    /// The drafter's logits after `ctx`.
    pub fn logits(&self, ctx: &[u32]) -> Vec<f32> {
        let mut l = mock_logits(ctx, self.vocab);
        if self.eps != 0.0 {
            let key = h(ctx.len() as u64 ^ 0xA5A5, *ctx.last().unwrap_or(&0) as u64);
            for (i, v) in l.iter_mut().enumerate() {
                *v += self.eps * (((h(key, i as u64) >> 40) as f32 / 16777216.0) * 2.0 - 1.0);
            }
        }
        l
    }
}

impl Drafter for HeadDrafter {
    fn propose(&mut self, tokens: &[u32], s: &Sampling, max: usize) -> Vec<u32> {
        let mut ctx = tokens.to_vec();
        let mut out = Vec::new();
        for k in 0..max {
            // the target's own candidate count: the drafter reads exactly what the engine's sampler would read of a row
            let (ids, vals) = top_candidates(&self.logits(&ctx), s.candidate_count(self.vocab));
            let pos = (gb_spec::draft_position(tokens.len(), k) as i64 + self.shift_position) as u64;
            let mut t = gb_spec::try_draft_pick(&vals, &ids, pos, s, self.pick).expect("the mock's logits are finite");
            if self.always_wrong || self.wrong_at == Some(k) {
                t = (t + 1) % self.vocab as u32;
            }
            out.push(t);
            ctx.push(t);
        }
        out
    }
}

impl Drafter for ChainDrafter {
    fn propose(&mut self, tokens: &[u32], _s: &Sampling, max: usize) -> Vec<u32> {
        let mut ctx = tokens.to_vec();
        let mut out = Vec::new();
        for i in 0..max {
            let l = mock_logits(&ctx, self.vocab);
            let (ids, _) = top_candidates(&l, 1);
            let mut t = ids[0];
            if h(ctx.len() as u64, i as u64) % self.corrupt_every == 0 {
                t = (t + 1) % self.vocab as u32;
            }
            out.push(t);
            ctx.push(t);
        }
        out
    }
}

/// A token rule for the constrained-sampling tests ([`crate::TokenConstraint`]), with every verdict kind and a state that depends on the
/// path's CONTENT (so a row judged at the wrong state shows up as a diverged reply). Index `n` counts the tokens committed under the rule
/// plus the path; `prev` is the last of them (0 before any):
/// - before `free_until` is committed (a stand-in for a reasoning close token), anything goes ([`crate::Verdict::Free`]);
/// - `n == stop_at`: only `stop` ([`crate::Verdict::Forced`]);
/// - `n % 11 == 5`: only `forced` ([`crate::Verdict::Forced`]);
/// - `n % 7 == 3`: only ids `>= vocab - 4` (rarely among the candidates: the row is then read in full);
/// - otherwise: ids with `(id + prev) % 3 == 0`.
#[derive(Clone, Debug)]
pub struct MockRule {
    pub vocab: u32,
    pub free_until: Option<u32>,
    pub forced: u32,
    pub stop: u32,
    pub stop_at: usize,
    /// Tokens committed while the rule was active.
    pub committed: Vec<u32>,
    /// Whether `free_until` has been committed (or there is none).
    pub active: bool,
    /// Rows for the tests' vacuity checks: forced, read in full ([`crate::TokenConstraint::each_allowed`]), judged on their candidates.
    pub calls: std::sync::Arc<std::sync::Mutex<[u64; 3]>>,
}

impl MockRule {
    pub fn new(vocab: usize, stop: u32, stop_at: usize, free_until: Option<u32>) -> Self {
        Self {
            vocab: vocab as u32,
            free_until,
            forced: 7,
            stop,
            stop_at,
            committed: Vec::new(),
            active: free_until.is_none(),
            calls: Default::default(),
        }
    }

    /// The one token index `n` allows, where it allows only one.
    fn only(&self, n: usize) -> Option<u32> {
        if n == self.stop_at {
            Some(self.stop)
        } else {
            (n % 11 == 5).then_some(self.forced)
        }
    }

    /// Whether token `t` may stand at index `n` after `prev`.
    pub fn allows(&self, n: usize, prev: u32, t: u32) -> bool {
        match self.only(n) {
            Some(f) => t == f,
            None if n % 7 == 3 => t >= self.vocab - 4,
            None => (t + prev) % 3 == 0,
        }
    }

    /// The rule's state after the committed tokens plus `path`: (active, index, prev).
    pub fn state(&self, path: &[u32]) -> (bool, usize, u32) {
        let mut active = self.active;
        let mut n = self.committed.len();
        let mut prev = self.committed.last().copied().unwrap_or(0);
        for &t in path {
            if active {
                n += 1;
                prev = t;
            } else if Some(t) == self.free_until {
                active = true;
            }
        }
        (active, n, prev)
    }

    /// The reply to `r` under this rule by a decoder that sees the WHOLE vocabulary of [`mock_logits`]: at every step the tokens the rule
    /// allows, then the best of them up to the request's candidate count, then the keyed sampler. No candidate cut before the rule, no
    /// readback, no draft: what the engine's constrained replies must equal.
    pub fn reference(mut self, r: &crate::Request) -> Vec<u32> {
        let own = crate::constraint::candidates_for(&r.sampling, true, self.vocab as usize);
        let (mut ctx, mut reply) = (r.prompt.clone(), Vec::new());
        while reply.len() < r.max_new {
            let (active, n, prev) = self.state(&[]);
            let row = (0u32..).zip(mock_logits(&ctx, self.vocab as usize));
            let mut allowed: Vec<(u32, f32)> = row.filter(|&(t, _)| !active || self.allows(n, prev, t)).collect();
            allowed.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            allowed.truncate(own);
            let (ids, values): (Vec<u32>, Vec<f32>) = allowed.into_iter().unzip();
            let t = gb_sampling::try_choose(&values, &ids, ctx.len() as u64, &r.sampling).expect("the rule allows some token");
            crate::TokenConstraint::commit(&mut self, t).expect("the token it was asked for");
            ctx.push(t);
            reply.push(t);
            if r.stop.contains(&t) {
                break;
            }
        }
        reply
    }
}

impl crate::TokenConstraint for MockRule {
    fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<crate::Verdict, String> {
        // as a real grammar: nothing follows the end of the reply, so a path through the stop is a caller bug
        if self.active && path.contains(&self.stop) {
            return Err(format!("a path through the stop token {}", self.stop));
        }
        let (active, n, prev) = self.state(path);
        if !active {
            return Ok(crate::Verdict::Free);
        }
        if let Some(t) = self.only(n) {
            self.calls.lock().unwrap()[0] += 1;
            return Ok(crate::Verdict::Forced(t));
        }
        self.calls.lock().unwrap()[2] += 1;
        let keep: Vec<bool> = ids.iter().map(|&t| self.allows(n, prev, t)).collect();
        let more = (0..self.vocab).filter(|&t| self.allows(n, prev, t)).count() > keep.iter().filter(|&&k| k).count();
        Ok(crate::Verdict::Allowed { keep, more })
    }

    fn each_allowed(&mut self, path: &[u32], vocab: usize, each: &mut dyn FnMut(u32)) -> Result<(), String> {
        self.calls.lock().unwrap()[1] += 1;
        let (_, n, prev) = self.state(path);
        (0..vocab as u32).filter(|&t| self.allows(n, prev, t)).for_each(each);
        Ok(())
    }

    fn valid_prefix(&mut self, drafts: &[u32]) -> usize {
        for k in 0..drafts.len() {
            let (active, n, prev) = self.state(&drafts[..k]);
            if active && !self.allows(n, prev, drafts[k]) {
                return k;
            }
        }
        drafts.len()
    }

    fn commit(&mut self, t: u32) -> Result<(), String> {
        let (active, n, prev) = self.state(&[]);
        if !active {
            if Some(t) == self.free_until {
                self.active = true;
            }
            return Ok(());
        }
        if !self.allows(n, prev, t) {
            return Err(format!("token {t} is not allowed at index {n}"));
        }
        self.committed.push(t);
        Ok(())
    }
}
