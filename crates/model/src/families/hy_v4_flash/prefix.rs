//! The prefix cache of HY4-Flash (`docs/PREFIX_CACHE.md`, "HY4-Flash").
//!
//! A snapshot is an exact host copy of one slot's device state at a cut `len`:
//! - every SWA layer's ring rows for positions `[len - window, len)`, at the ring slots the kernels read them from
//!   (`pos % (window + chunk)`, see [`ring_runs`] for the wrap-around);
//! - every sparse layer's q4 KV for `[0, len)`, its pooled indexer groups for `[0, len / 4)` and the partial group (`current`, all
//!   four rows, so a cut with `len % 4 != 0` carries the rows the next group completes from);
//! - the slot's token history `tokens[..len]`, which the Engram n-gram hash of the next row reads (its last three tokens and `len`).
//!
//! A cut is taken after the forward that wrote its rows, never by splitting that forward (see [`plan_slice`] and [`snapshot_tokens`]):
//! the device state that forward leaves still holds everything a snapshot at the cut copies.
//!
//! Restoring writes those bytes back to the same device addresses and sets the host state a prefill of `len` tokens leaves: the
//! history and commit point are the prefix, the accept estimate starts over, nothing is pending. Nothing else is per-slot state: the
//! drafter's snapshots and the decode scratch are rewritten by the prefill that follows a restore, and the stale bytes past `len`
//! are never read (the kernels read a position only below the row that reads it).
//!
//! Every copy runs between requests, never inside a forward or a CUDA graph capture. A capture syncs the stream before its
//! reads; a restore syncs after its writes.

use super::alloc::{swa_ring_stride, LayerState};
use super::config::HyV4FlashConfig;
use super::memory::MEM_AVAILABLE_FLOOR_BYTES;
use super::model::{DraftAcceptance, Hy4Model};
use crate::hostmem::MemInfo;
use crate::serve::PrefixCacheOption;
use gb_cuda::rt::{DevBuf, Stream};
use gb_engine::{CacheBudget, CutPolicy, PrefixConfig};
use gb_sched::prefix::{PageId, BLOCK_TOKENS};

/// The cache's path id for HY4-Flash prompts. One arithmetic serves every prompt length (the prefill's row kernels follow the rows
/// of a call, not the prompt's total), so every total answers this id (`Backend::prefix_path`).
pub const PATH_ID: u32 = 2;
/// The largest automatic size, in MiB. `Auto` is this or half the headroom above the floor, whichever is less (`serve.rs`: "at most
/// half of it").
pub const DEFAULT_CACHE_MIB: u64 = 2048;
/// The least an `On` cache is built with: three snapshot slots and some pages. Its captures still wait for the floor.
pub const REQUIRED_MIN_MIB: u64 = 128;
/// The fewest snapshot slots a cache may hold: with one slot every insert evicts the entry it stores.
pub const MIN_SNAPSHOT_SLOTS: usize = 2;
/// q4 KV bytes of one position in one sparse layer.
pub const SPARSE_KV_ROW_BYTES: usize = 400;
/// Pooled indexer bytes of one completed four-token group in one sparse layer: 128 bf16.
pub const POOL_GROUP_BYTES: usize = 128 * 2;
/// The partial group of one sparse layer: four rows of 128 bf16.
pub const CURRENT_BYTES: usize = 4 * 128 * 2;
/// Rows of one indexer pool group (the `current` partial group holds this many).
pub const POOL_GROUP_ROWS: usize = 4;
/// The fewest tokens a warm restore leaves to prefill, and the fewest rows a prefill call of this family runs (see [`slice_end`]). Measured on
/// the device: a restored tail of 64 to 93 rows reproduces the cold prefill's bits on every prompt tried, and a tail of 1 to 63 rows did not
/// on 37 of 56. The MLA tensor-core kernels tile 64 rows (`hy4_mla_uk_kernel_tc`, `hy4_mla_uvt_gate_tc`), and a call of 16 rows or fewer
/// takes the decode MoE path (`DECODE_MOE_ROWS`), so a shorter call is not the arithmetic a cold prefill's rows took.
pub const PREFIX_MIN_TAIL: usize = 64;

/// One SWA ring row: `kv_rank + qk_rope` bf16 (576 for HY4-Flash).
pub fn swa_row_bytes(c: &HyV4FlashConfig) -> usize {
    (c.kv_rank + c.qk_rope) * 2
}

/// The ring geometry of the SWA layers: `stride = window + chunk` rows per slot (see `alloc::swa_ring_stride`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingGeom {
    pub window: usize,
    pub stride: usize,
    pub row_bytes: usize,
}

impl RingGeom {
    pub fn new(c: &HyV4FlashConfig, chunk: usize) -> Self {
        Self { window: c.sliding_window, stride: swa_ring_stride(c.sliding_window, chunk), row_bytes: swa_row_bytes(c) }
    }
}

/// The position capacity of the sparse layers (their KV is indexed by absolute position).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseGeom {
    pub capacity: usize,
}

impl SparseGeom {
    /// Completed pool groups per slot: `ceil(capacity / 4)`.
    pub fn groups(&self) -> usize {
        self.capacity.div_ceil(4)
    }
}

/// Bytes of one slot's SWA rows that a snapshot at `len` carries: the window, or fewer rows before it fills.
pub fn window_rows(len: usize, window: usize) -> usize {
    len.min(window)
}

/// Exact host bytes of a snapshot at `len`: the SWA rows of every SWA layer, the KV, pool and partial group of every sparse layer, and
/// the four-byte token history. The captures copy exactly these (`snapshot_bytes_is_what_the_captures_copy`).
pub fn snapshot_bytes(c: &HyV4FlashConfig, len: usize) -> u64 {
    let swa = c.swa_layers().len() as u64 * (window_rows(len, c.sliding_window) * swa_row_bytes(c)) as u64;
    let per_sparse = len * SPARSE_KV_ROW_BYTES + (len / 4) * POOL_GROUP_BYTES + CURRENT_BYTES;
    swa + c.sparse_layers().len() as u64 * per_sparse as u64 + (len * 4) as u64
}

/// Bytes every entry holds whatever its length: the full window of each SWA layer and the partial group of each sparse layer. One
/// snapshot slot of the budget is this many bytes.
pub fn slot_bytes(c: &HyV4FlashConfig) -> u64 {
    (c.swa_layers().len() * c.sliding_window * swa_row_bytes(c) + c.sparse_layers().len() * CURRENT_BYTES) as u64
}

/// Bytes of one page of the budget: one block of [`BLOCK_TOKENS`] prefix tokens, which is what the index counts as one page (an
/// entry of `len` tokens holds `ceil(len / BLOCK_TOKENS)` of them): the q4 KV and the pool of every sparse layer, and the history.
pub fn page_bytes(c: &HyV4FlashConfig) -> u64 {
    let per_token_per_sparse = SPARSE_KV_ROW_BYTES + POOL_GROUP_BYTES / 4;
    (BLOCK_TOKENS * (c.sparse_layers().len() * per_token_per_sparse + 4)) as u64
}

/// The cache's physical size for `budget_bytes` of host memory: half of it holds the entries' fixed parts (snapshot slots), the rest
/// the pages (so a long prefix costs pages, not slots). Zero snapshot slots (the cache is off) when that does not hold
/// [`MIN_SNAPSHOT_SLOTS`] entries and at least one page.
pub fn cache_budget(c: &HyV4FlashConfig, budget_bytes: u64) -> CacheBudget {
    let slot = slot_bytes(c).max(1);
    let page = page_bytes(c).max(1);
    let slots = ((budget_bytes / 2) / slot) as usize;
    let rest = budget_bytes.saturating_sub(slots as u64 * slot);
    let page_blocks = (rest / page) as usize;
    if slots < MIN_SNAPSHOT_SLOTS || page_blocks == 0 {
        return CacheBudget { snapshot_slots: 0, page_blocks: 0, snapshot_bytes: slot, page_bytes: page };
    }
    CacheBudget { snapshot_slots: slots, page_blocks, snapshot_bytes: slot, page_bytes: page }
}

/// The host bytes the cache may hold. `avail` is `MemAvailable` after the load; `floor` is what the captures keep free: the boot floor
/// with the Engram and chunk planes on top (see [`host_floor`]). `Auto` is `min(DEFAULT_CACHE_MIB, headroom / 2)` with
/// `headroom = avail - floor`, zero when the host reports no memory; a request in MiB (`env_mb`), when it parses, is capped the same way. `On` is that size, never under [`REQUIRED_MIN_MIB`]: a required cache stays on. `Mib(n)` is `n` MiB, required and
/// unclamped. Either way a capture still waits for the floor (`Hy4Model::can_snapshot_prefix`).
pub fn cache_budget_bytes(asked: PrefixCacheOption, env_mb: Option<&str>, avail: Option<u64>, floor: u64) -> u64 {
    let headroom = avail.map_or(0, |a| a.saturating_sub(floor));
    let cap = (DEFAULT_CACHE_MIB << 20).min(headroom / 2);
    let auto = match env_mb.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(mib) => mib.saturating_mul(1 << 20).min(cap),
        None => cap,
    };
    match asked {
        PrefixCacheOption::Off | PrefixCacheOption::Mib(0) => 0,
        PrefixCacheOption::Mib(mib) => mib.saturating_mul(1 << 20),
        PrefixCacheOption::On => auto.max(REQUIRED_MIN_MIB << 20),
        PrefixCacheOption::Auto => auto,
    }
}

/// The floor the host cache keeps free, in bytes: the boot floor (`o.floor_bytes`, which admission keeps; never under the 2.50 GiB
/// weight-load floor), the Engram plane still to fill, and the chunk's build planes. The chunk planes are already out of `MemAvailable`
/// when the budget is read (`Scratch::alloc` runs first), so counting them again is a conservative margin. Saturates, never wraps.
pub fn host_floor(boot_floor: u64, engram_plane: u64, chunk_planes: u64) -> u64 {
    boot_floor.max(MEM_AVAILABLE_FLOOR_BYTES).saturating_add(engram_plane).saturating_add(chunk_planes)
}

/// The index namespace: everything that makes two snapshots interchangeable (the pack, the prefill chunk, the layout).
pub fn namespace(pack_fingerprint: &str, chunk: usize) -> u64 {
    let text = format!("rexl3-hy4-prefix-cache-v1|{pack_fingerprint}|chunk={chunk}|kv=q4+bf16");
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// The cut policy of HY4-Flash. No cut below the sliding window (a snapshot's SWA rows are the window, and the chunk's rows before it
/// are not yet a full window); the end cut sits `tail` tokens before the prompt's end, past the generation prompt a chat's next turn
/// re-renders differently. The gaps and gains are the interactive family's.
pub fn cut_policy(window: usize) -> CutPolicy {
    CutPolicy { min_cut: window, tail: 64, ghost_min_gain: 256, min_gap: 128 }
}

/// The engine's configuration of the cache: [`cut_policy`], with the registered prefix overrides the environment sets.
pub fn prefix_config(window: usize) -> Result<PrefixConfig, crate::error::ModelError> {
    let mut cfg = crate::serve::prefix_config_from_env()?;
    let default = cut_policy(window);
    let unset = |name: &str| std::env::var_os(name).is_none();
    if unset("REXL3_PREFIX_MIN_CUT") {
        cfg.policy.min_cut = default.min_cut;
    }
    if unset("REXL3_PREFIX_TAIL") {
        cfg.policy.tail = default.tail;
    }
    if unset("REXL3_PREFIX_GHOST_GAIN") {
        cfg.policy.ghost_min_gain = default.ghost_min_gain;
    }
    if unset("REXL3_PREFIX_MIN_GAP") {
        cfg.policy.min_gap = default.min_gap;
    }
    Ok(cfg)
}

/// The runs a window of `rows` positions starting at `first` occupies in a ring of `stride` rows: `(first row of the window, ring row,
/// rows in the run)`. A window no longer than the ring is one run, or two when it wraps past the ring's end. The kernels place position
/// `p` at ring row `p % stride`, so the runs are where the window's bytes go on the device.
pub fn ring_runs(first: usize, rows: usize, stride: usize) -> Vec<(usize, usize, usize)> {
    assert!(stride > 0, "a ring has at least one row");
    let mut runs = Vec::new();
    let mut at = 0;
    while at < rows {
        let ring = (first + at) % stride;
        let n = (rows - at).min(stride - ring);
        runs.push((at, ring, n));
        at += n;
    }
    runs
}

/// Byte offset of SWA ring row `ring` of `slot`: `(slot * stride + ring) * row_bytes`, the kernels' element index times 576 bf16.
pub fn swa_row_offset(slot: usize, geom: &RingGeom, ring: usize) -> usize {
    (slot * geom.stride + ring) * geom.row_bytes
}

/// Byte offsets of one slot's sparse KV, pool and partial group: `(kv, pool, current)`.
pub fn sparse_offsets(slot: usize, geom: &SparseGeom) -> (usize, usize, usize) {
    let kv = slot * geom.capacity * SPARSE_KV_ROW_BYTES;
    let pool = slot * geom.groups() * POOL_GROUP_BYTES;
    let current = slot * CURRENT_BYTES;
    (kv, pool, current)
}

/// Byte access to one device region. A test region is a host buffer; the device one is [`DeviceRegion`].
pub trait Region {
    fn read(&self, byte_off: usize, out: &mut [u8]) -> Result<(), String>;
    fn write(&mut self, byte_off: usize, data: &[u8]) -> Result<(), String>;
}

fn check_bounds(size: usize, off: usize, len: usize) -> Result<(), String> {
    match off.checked_add(len) {
        Some(end) if end <= size => Ok(()),
        _ => Err(format!("region access of {len} bytes at {off} past its {size} bytes")),
    }
}

/// A device buffer: reads are synchronous (the caller has synced the stream), writes are stream-ordered H2D copies (the caller syncs
/// the stream before it returns).
pub struct DeviceRegion<'a> {
    pub buf: &'a DevBuf,
    pub stream: &'a Stream,
}

impl Region for DeviceRegion<'_> {
    fn read(&self, byte_off: usize, out: &mut [u8]) -> Result<(), String> {
        check_bounds(self.buf.bytes(), byte_off, out.len())?;
        self.buf.download_range(byte_off, out).map_err(|e| e.to_string())
    }
    fn write(&mut self, byte_off: usize, data: &[u8]) -> Result<(), String> {
        check_bounds(self.buf.bytes(), byte_off, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: the destination lies inside the buffer (checked above), and `data` is a host snapshot that the stream reads: the
        // caller syncs the stream before the snapshot is dropped or changed.
        unsafe { self.stream.memcpy_h2d_async(self.buf.ptr_at(byte_off), data.as_ptr(), data.len()) }.map_err(|e| e.to_string())
    }
}

/// One layer's state at a snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerSnap {
    /// The SWA rows of positions `first..first + bytes.len() / row_bytes`, in position order.
    Swa { first: usize, bytes: Vec<u8> },
    /// The sparse layer's KV rows `[0, len)`, its pool groups `[0, len / 4)` and its partial group.
    Sparse { kv: Vec<u8>, pool: Vec<u8>, current: Vec<u8> },
}

impl LayerSnap {
    pub fn bytes(&self) -> u64 {
        match self {
            LayerSnap::Swa { bytes, .. } => bytes.len() as u64,
            LayerSnap::Sparse { kv, pool, current } => (kv.len() + pool.len() + current.len()) as u64,
        }
    }
}

/// Copies the SWA rows of positions `[len - window, len)` of `slot` out of its ring.
pub fn capture_swa(ring: &dyn Region, slot: usize, geom: &RingGeom, len: usize) -> Result<LayerSnap, String> {
    let rows = window_rows(len, geom.window);
    let first = len - rows;
    let mut bytes = vec![0u8; rows * geom.row_bytes];
    for (at, ring_row, n) in ring_runs(first, rows, geom.stride) {
        let off = swa_row_offset(slot, geom, ring_row);
        ring.read(off, &mut bytes[at * geom.row_bytes..(at + n) * geom.row_bytes])?;
    }
    Ok(LayerSnap::Swa { first, bytes })
}

/// Writes a captured SWA window back to the ring rows its positions occupy in `slot`.
pub fn restore_swa(ring: &mut dyn Region, slot: usize, geom: &RingGeom, snap: &LayerSnap) -> Result<(), String> {
    let LayerSnap::Swa { first, bytes } = snap else {
        return Err("a sparse layer's snapshot restored into an SWA ring".into());
    };
    let rows = bytes.len() / geom.row_bytes;
    for (at, ring_row, n) in ring_runs(*first, rows, geom.stride) {
        let off = swa_row_offset(slot, geom, ring_row);
        ring.write(off, &bytes[at * geom.row_bytes..(at + n) * geom.row_bytes])?;
    }
    Ok(())
}

/// Copies one sparse layer's state at `len` out of its KV, pool and partial group.
pub fn capture_sparse(
    kv: &dyn Region,
    pool: &dyn Region,
    current: &dyn Region,
    slot: usize,
    geom: &SparseGeom,
    len: usize,
) -> Result<LayerSnap, String> {
    let (kv_off, pool_off, cur_off) = sparse_offsets(slot, geom);
    let mut kv_bytes = vec![0u8; len * SPARSE_KV_ROW_BYTES];
    kv.read(kv_off, &mut kv_bytes)?;
    let mut pool_bytes = vec![0u8; (len / 4) * POOL_GROUP_BYTES];
    pool.read(pool_off, &mut pool_bytes)?;
    // all four rows: the partial group's rows sit at `pos % 4`, and a cut inside a group keeps the ones before it
    let mut cur_bytes = vec![0u8; CURRENT_BYTES];
    current.read(cur_off, &mut cur_bytes)?;
    Ok(LayerSnap::Sparse { kv: kv_bytes, pool: pool_bytes, current: cur_bytes })
}

/// Writes one sparse layer's captured state back into `slot`.
pub fn restore_sparse(
    kv: &mut dyn Region,
    pool: &mut dyn Region,
    current: &mut dyn Region,
    slot: usize,
    geom: &SparseGeom,
    snap: &LayerSnap,
) -> Result<(), String> {
    let LayerSnap::Sparse { kv: kv_bytes, pool: pool_bytes, current: cur_bytes } = snap else {
        return Err("an SWA layer's snapshot restored into a sparse layer".into());
    };
    let (kv_off, pool_off, cur_off) = sparse_offsets(slot, geom);
    kv.write(kv_off, kv_bytes)?;
    pool.write(pool_off, pool_bytes)?;
    current.write(cur_off, cur_bytes)?;
    Ok(())
}

/// A complete prefix snapshot of one slot.
#[derive(Clone)]
pub struct Hy4Snapshot {
    /// The prefix length (tokens).
    pub len: usize,
    /// The slot's token history `[..len]`.
    pub tokens: Vec<u32>,
    /// One entry per model layer, in layer order.
    pub layers: Vec<LayerSnap>,
}

/// The snapshot slots of one model: entries by slot, the free list, the page counter (each entry's pages are fresh ids), and the
/// `MemAvailable` every capture leaves.
#[derive(Default)]
pub struct Hy4SnapPool {
    pub slots: Vec<Option<Hy4Snapshot>>,
    pub free: Vec<u32>,
    next_page: PageId,
    floor: u64,
}

impl Hy4SnapPool {
    pub fn new(n: usize, floor: u64) -> Self {
        Self { slots: vec![None; n], free: (0..n as u32).rev().collect(), next_page: 0, floor }
    }

    /// Fresh, never-shared page ids for an entry of `len` tokens.
    pub fn alloc_pages(&mut self, len: usize) -> Vec<PageId> {
        let n = len.div_ceil(BLOCK_TOKENS) as u32;
        let first = self.next_page;
        self.next_page = self.next_page.wrapping_add(n);
        (0..n).map(|i| first.wrapping_add(i)).collect()
    }
}

/// The end of the prefill slice that starts at `done` of an `n`-token prompt. A slice is ONE forward of at most `chunk` rows, and it never
/// leaves a last call of `1..PREFIX_MIN_TAIL` rows: when the rows after a full chunk would be fewer than that, the slice ends
/// `PREFIX_MIN_TAIL` rows before the prompt's end instead (so the chunk before it is a little shorter). Every call of a prefill is then
/// `chunk` rows or fewer and `PREFIX_MIN_TAIL` rows or more, except the single call of a prompt that is itself shorter.
pub fn slice_end(done: usize, n: usize, chunk: usize) -> usize {
    let end = (done + chunk).min(n);
    if n - end > 0 && n - end < PREFIX_MIN_TAIL {
        n - PREFIX_MIN_TAIL
    } else {
        end
    }
}

/// What one prefill slice runs: the slice `done..end` as one forward, and the cuts a snapshot is taken at after that forward (ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicePlan {
    pub end: usize,
    pub captures: Vec<usize>,
}

/// The plan of the slice that starts at `done` of an `n`-token prompt: [`slice_end`] for its end, and the cuts in `(done, end]` below `n` that
/// `ok` accepts (the model can take a snapshot there), the latest `free` of them when there are more. A cut is only ever taken where
/// [`snapshot_tokens`] admits it: on the pool-group grid, or at the forward's own end. The forward is never split at a cut: a split is one
/// more forward, and every forward streams the expert weights once, so a cold prompt costs one pass per chunk whatever its cuts. A cut that
/// falls inside the slice is captured after the slice's forward, while the rings still hold its window.
pub fn plan_slice(done: usize, n: usize, chunk: usize, cuts: &[usize], free: usize, ok: impl Fn(usize) -> bool) -> SlicePlan {
    let end = slice_end(done, n, chunk);
    let mut captures: Vec<usize> = cuts
        .iter()
        .copied()
        .filter(|&c| c > done && c <= end && c < n && (c % POOL_GROUP_ROWS == 0 || c == end) && ok(c))
        .collect();
    if captures.len() > free {
        captures.drain(..captures.len() - free);
    }
    SlicePlan { end, captures }
}

/// The host token history a snapshot at `len` carries, read from the slot's `history`, and whether the device state the slot's last forward
/// left (`committed` tokens, written through `history`) holds that snapshot. It does when:
/// - the SWA rings still hold the window before `len`: a ring has `window + chunk` rows and a forward of at most `chunk` rows writes one row
///   per position, so the ring keeps every position from `committed - chunk` on, and `len >= committed - chunk` puts the window inside it;
/// - the partial pool group at `len` is still on the device: `len` is a multiple of [`POOL_GROUP_ROWS`], or the forward ended at `len`.
///
/// The sparse KV and the pooled indexer are indexed by absolute position, so every position the forward wrote is still there. A history of
/// any other length, a cut past the forward's end, or one the rings no longer hold is not a snapshot.
pub fn snapshot_tokens(history: &[u32], committed: usize, len: usize, chunk: usize) -> Result<Vec<u32>, String> {
    if len == 0 || len > committed || committed > history.len() {
        return Err(format!("the slot holds {} tokens (committed {committed}), not a prefix of {len}", history.len()));
    }
    if committed > len.saturating_add(chunk) {
        return Err(format!(
            "the rings hold the last {chunk} rows of a forward that ended at {committed}, not the window before {len}"
        ));
    }
    if len % POOL_GROUP_ROWS != 0 && len != committed {
        return Err(format!("a cut at {len} inside a pool group is only on the device at the forward's end ({committed})"));
    }
    Ok(history[..len].to_vec())
}

/// The host state a slot is left in when a snapshot is restored: the history and the commit point are the restored prefix, the accept
/// estimate starts over (a request begins at five drafts), and the confidence scores of the last proposal are dropped.
pub fn settle_restored(
    history: &mut Vec<u32>,
    committed: &mut usize,
    accept: &mut DraftAcceptance,
    dfly_conf: &mut Vec<f32>,
    slot: usize,
    tokens: Vec<u32>,
) {
    *committed = tokens.len();
    *history = tokens;
    accept.reset(slot);
    dfly_conf.clear();
}

/// Whether `MemAvailable` (`avail`) still leaves `floor` bytes after `need` more are taken. Unknown memory, or a need that overflows, is
/// no room.
pub fn host_has_room(need: u64, avail: Option<u64>, floor: u64) -> bool {
    match (avail, need.checked_add(floor)) {
        (Some(a), Some(total)) => a >= total,
        _ => false,
    }
}

impl Hy4Model {
    /// Sizes the snapshot pool to `snapshot_slots` (zero: no cache) and the floor every capture keeps. Nothing is allocated until a capture.
    pub fn enable_prefix_cache(&mut self, snapshot_slots: usize, floor: u64) {
        self.snaps = Hy4SnapPool::new(snapshot_slots, floor);
    }

    /// Snapshot slots no capture or entry holds.
    pub fn prefix_free_snapshots(&self) -> usize {
        self.snaps.free.len()
    }

    pub fn alloc_snapshot(&mut self) -> Option<u32> {
        self.snaps.free.pop()
    }

    /// Gives a snapshot slot back (an entry was evicted, or a capture was discarded). Its host bytes are freed.
    pub fn release_prefix(&mut self, snap: u32) {
        if let Some(entry) = self.snaps.slots.get_mut(snap as usize) {
            *entry = None;
            if !self.snaps.free.contains(&snap) {
                self.snaps.free.push(snap);
            }
        }
    }

    /// Whether a snapshot at `len` may be taken now: a free slot, a cut at or past the window, inside the context, and `MemAvailable`
    /// above the snapshot's bytes and the floor.
    pub fn can_snapshot_prefix(&self, len: usize) -> bool {
        if len < self.cfg.sliding_window || len > self.state.capacity || self.snaps.free.is_empty() {
            return false;
        }
        host_has_room(snapshot_bytes(&self.cfg, len), MemInfo::read().map(|m| m.available), self.snaps.floor)
    }

    /// Copies `slot`'s state at `len` into snapshot slot `snap`, and returns the pages the index counts for it. `len` is a cut inside or at
    /// the end of the slot's last forward (see [`snapshot_tokens`] for what the device still holds then): the slice that spans it takes the
    /// snapshot after its forward, before the next forward runs.
    pub fn prefix_snapshot(&mut self, slot: usize, snap: u32, len: usize) -> Result<Vec<PageId>, String> {
        if slot >= self.histories.len() || (snap as usize) >= self.snaps.slots.len() || len == 0 || len > self.state.capacity {
            return Err(format!("invalid prefix snapshot (slot {slot}, snap {snap}, len {len})"));
        }
        let tokens = snapshot_tokens(&self.histories[slot], self.committed[slot], len, self.state.chunk)?;
        self.stream.sync().map_err(|e| e.to_string())?;
        let ring = RingGeom::new(&self.cfg, self.state.chunk);
        let sparse = SparseGeom { capacity: self.state.capacity };
        let mut layers = Vec::with_capacity(self.state.layers.len());
        for st in &self.state.layers {
            let layer = match st {
                LayerState::Swa { kv } => capture_swa(&DeviceRegion { buf: kv, stream: &self.stream }, slot, &ring, len)?,
                LayerState::Sparse { kv, pool, current, .. } => capture_sparse(
                    &DeviceRegion { buf: kv, stream: &self.stream },
                    &DeviceRegion { buf: pool, stream: &self.stream },
                    &DeviceRegion { buf: current, stream: &self.stream },
                    slot,
                    &sparse,
                    len,
                )?,
            };
            layers.push(layer);
        }
        let pages = self.snaps.alloc_pages(len);
        self.snaps.slots[snap as usize] = Some(Hy4Snapshot { len, tokens, layers });
        Ok(pages)
    }

    /// Puts `slot` in the state a prefill of the snapshot's `len` tokens leaves: the device state is written back and the host state
    /// settled. The next prefill slice runs at `done == len`.
    pub fn restore_prefix(&mut self, slot: usize, snap: u32, len: usize) -> Result<(), String> {
        if slot >= self.histories.len() || len == 0 || len > self.state.capacity {
            return Err(format!("invalid prefix restore (slot {slot}, len {len})"));
        }
        let entry = self
            .snaps
            .slots
            .get(snap as usize)
            .and_then(|s| s.as_ref())
            .filter(|s| s.len == len)
            .ok_or_else(|| format!("snapshot {snap} does not hold a prefix of {len} tokens"))?;
        if entry.layers.len() != self.state.layers.len() {
            return Err(format!("snapshot has {} layers, the model {}", entry.layers.len(), self.state.layers.len()));
        }
        let ring = RingGeom::new(&self.cfg, self.state.chunk);
        let sparse = SparseGeom { capacity: self.state.capacity };
        for (st, snap_layer) in self.state.layers.iter().zip(&entry.layers) {
            match st {
                LayerState::Swa { kv } => {
                    restore_swa(&mut DeviceRegion { buf: kv, stream: &self.stream }, slot, &ring, snap_layer)?
                }
                LayerState::Sparse { kv, pool, current, .. } => restore_sparse(
                    &mut DeviceRegion { buf: kv, stream: &self.stream },
                    &mut DeviceRegion { buf: pool, stream: &self.stream },
                    &mut DeviceRegion { buf: current, stream: &self.stream },
                    slot,
                    &sparse,
                    snap_layer,
                )?,
            }
        }
        self.stream.sync().map_err(|e| e.to_string())?;
        self.last_verify_meta = None;
        if let Some(a) = self.snapshots.active_row.get_mut(slot) {
            *a = 0;
        }
        settle_restored(
            &mut self.histories[slot],
            &mut self.committed[slot],
            &mut self.accept,
            &mut self.dfly_conf[slot],
            slot,
            entry.tokens.clone(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::memory::MEM_AVAILABLE_FLOOR_BYTES;
    use crate::families::hy_v4_flash::model::ACCEPT_EWMA_INIT;
    use crate::serve::PrefixCacheOption as P;
    use std::sync::Arc;

    /// A host stand-in for a device region.
    struct Mem(Vec<u8>);

    impl Region for Mem {
        fn read(&self, off: usize, out: &mut [u8]) -> Result<(), String> {
            check_bounds(self.0.len(), off, out.len())?;
            out.copy_from_slice(&self.0[off..off + out.len()]);
            Ok(())
        }
        fn write(&mut self, off: usize, data: &[u8]) -> Result<(), String> {
            check_bounds(self.0.len(), off, data.len())?;
            self.0[off..off + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    /// Deterministic filler, distinct for every byte index and seed.
    fn fill(n: usize, seed: u64) -> Vec<u8> {
        (0..n).map(|i| ((i as u64).wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(97)) >> 3) as u8).collect()
    }

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap()
    }

    /// Ring rows a window of `window` positions ending before `len` occupies, expanded one row at a time (the reference the runs are
    /// checked against).
    fn reference_rows(first: usize, rows: usize, stride: usize) -> Vec<usize> {
        (0..rows).map(|i| (first + i) % stride).collect()
    }

    #[test]
    fn ring_runs_cover_each_window_row_once_and_wrap_at_most_once() {
        for stride in [5usize, 7, 1024, 1536] {
            for window in [1usize, 3, 512usize.min(stride), stride] {
                for first in (0..3 * stride).step_by(stride / 8 + 1).chain([stride - 1, stride, 2 * stride - 1]) {
                    for rows in [0usize, 1, window.min(stride), stride.min(window + 1)] {
                        let runs = ring_runs(first, rows, stride);
                        assert!(runs.len() <= 2, "stride {stride} first {first} rows {rows}: {} runs", runs.len());
                        let mut ring_rows = Vec::new();
                        let mut expect_at = 0;
                        for &(at, ring, n) in &runs {
                            assert_eq!(at, expect_at, "runs are contiguous in the window");
                            assert!(ring + n <= stride, "a run stays inside the ring");
                            ring_rows.extend(ring..ring + n);
                            expect_at = at + n;
                        }
                        assert_eq!(expect_at, rows, "the runs cover the window");
                        assert_eq!(ring_rows, reference_rows(first, rows, stride), "stride {stride} first {first} rows {rows}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_window_across_the_end_of_the_ring_is_two_runs() {
        // window 512, chunk 512: stride 1024. A cut at 1100 keeps positions 588..1100, which the ring holds at rows 588..1024 then 0..76
        let runs = ring_runs(588, 512, 1024);
        assert_eq!(runs, vec![(0, 588, 436), (436, 0, 76)]);
        // a window that does not reach the end is one run
        assert_eq!(ring_runs(100, 512, 1024), vec![(0, 100, 512)]);
    }

    #[test]
    fn swa_capture_and_restore_are_exact_across_the_wrap_and_touch_nothing_else() {
        let c = config();
        let window = c.sliding_window;
        let geom = RingGeom::new(&c, 512);
        let slots = 3usize;
        let ring_bytes = slots * geom.stride * geom.row_bytes;
        // every lookup of `len` covers the pre-window (len < window), the aligned end, and the wrap at the ring end
        for len in [1usize, 100, window, window + 1, geom.stride, geom.stride + 37, 2 * geom.stride + 5] {
            let src = Mem(fill(ring_bytes, 1));
            let snap = capture_swa(&src, 1, &geom, len).unwrap();
            let rows = window_rows(len, window);
            match &snap {
                LayerSnap::Swa { first, bytes } => {
                    assert_eq!(*first, len - rows);
                    assert_eq!(bytes.len(), rows * geom.row_bytes);
                }
                _ => panic!("an SWA capture"),
            }
            let mut dst = Mem(fill(ring_bytes, 2));
            let before = dst.0.clone();
            restore_swa(&mut dst, 2, &geom, &snap).unwrap();
            // every window position of slot 1 in the source reads back from the same ring row in slot 2 of the destination
            for pos in len - rows..len {
                let ring = pos % geom.stride;
                let a = swa_row_offset(1, &geom, ring);
                let b = swa_row_offset(2, &geom, ring);
                assert_eq!(&dst.0[b..b + geom.row_bytes], &src.0[a..a + geom.row_bytes], "len {len} position {pos}");
            }
            // slot 2's rows outside the window are untouched, and so is slot 0
            let window_ring: Vec<usize> = (len - rows..len).map(|p| p % geom.stride).collect();
            for ring in 0..geom.stride {
                if window_ring.contains(&ring) {
                    continue;
                }
                let b = swa_row_offset(2, &geom, ring);
                assert_eq!(&dst.0[b..b + geom.row_bytes], &before[b..b + geom.row_bytes], "len {len} untouched ring row {ring}");
            }
            assert_eq!(&dst.0[..swa_row_offset(2, &geom, 0)], &before[..swa_row_offset(2, &geom, 0)], "slot 0 and 1 untouched");
        }
    }

    #[test]
    fn sparse_capture_and_restore_carry_kv_pool_and_the_partial_group_for_every_cut_residue() {
        let geom = SparseGeom { capacity: 2048 };
        let groups = geom.groups();
        let kv_len = 2 * geom.capacity * SPARSE_KV_ROW_BYTES;
        let pool_len = 2 * groups * POOL_GROUP_BYTES;
        let cur_len = 2 * CURRENT_BYTES;
        // residues 0..3 of `len % 4`, a group boundary, a page boundary, and a long cut
        for len in [1usize, 2, 3, 4, 5, 255, 256, 257, 1023, 1024, 1026, 2047] {
            let kv = Mem(fill(kv_len, 3));
            let pool = Mem(fill(pool_len, 4));
            let cur = Mem(fill(cur_len, 5));
            let snap = capture_sparse(&kv, &pool, &cur, 0, &geom, len).unwrap();
            let (kv_bytes, pool_bytes, cur_bytes) = match &snap {
                LayerSnap::Sparse { kv, pool, current } => (kv.clone(), pool.clone(), current.clone()),
                _ => panic!("a sparse capture"),
            };
            assert_eq!(kv_bytes.len(), len * SPARSE_KV_ROW_BYTES, "len {len}: KV of [0, len)");
            assert_eq!(pool_bytes.len(), (len / 4) * POOL_GROUP_BYTES, "len {len}: pool of the completed groups");
            assert_eq!(cur_bytes.len(), CURRENT_BYTES, "len {len}: the partial group, all four rows");
            assert_eq!(cur_bytes, &cur.0[..CURRENT_BYTES], "len {len}: current is the slot's whole partial group");

            let mut kv2 = Mem(fill(kv_len, 6));
            let mut pool2 = Mem(fill(pool_len, 7));
            let mut cur2 = Mem(fill(cur_len, 8));
            let (kv_before, pool_before, cur_before) = (kv2.0.clone(), pool2.0.clone(), cur2.0.clone());
            restore_sparse(&mut kv2, &mut pool2, &mut cur2, 1, &geom, &snap).unwrap();
            let (kv_off, pool_off, cur_off) = sparse_offsets(1, &geom);
            assert_eq!(&kv2.0[kv_off..kv_off + len * SPARSE_KV_ROW_BYTES], &kv.0[..len * SPARSE_KV_ROW_BYTES], "len {len}: KV");
            assert_eq!(
                &pool2.0[pool_off..pool_off + (len / 4) * POOL_GROUP_BYTES],
                &pool.0[..(len / 4) * POOL_GROUP_BYTES],
                "len {len}: pool"
            );
            assert_eq!(&cur2.0[cur_off..cur_off + CURRENT_BYTES], &cur.0[..CURRENT_BYTES], "len {len}: partial group");
            // the bytes past the prefix in slot 1 keep their old values: nothing beyond `len` is copied
            assert_eq!(
                &kv2.0[kv_off + len * SPARSE_KV_ROW_BYTES..kv_off + geom.capacity * SPARSE_KV_ROW_BYTES],
                &kv_before[kv_off + len * SPARSE_KV_ROW_BYTES..kv_off + geom.capacity * SPARSE_KV_ROW_BYTES]
            );
            assert_eq!(&pool2.0[..pool_off], &pool_before[..pool_off], "slot 0's pool untouched");
            assert_eq!(&cur2.0[..cur_off], &cur_before[..cur_off], "slot 0's partial group untouched");
        }
    }

    #[test]
    fn a_layer_of_the_wrong_kind_is_refused_not_misread() {
        let geom = RingGeom { window: 4, stride: 8, row_bytes: 2 };
        let sparse = LayerSnap::Sparse { kv: vec![], pool: vec![], current: vec![] };
        let mut ring = Mem(vec![0; 64]);
        assert!(restore_swa(&mut ring, 0, &geom, &sparse).is_err());
        let swa = LayerSnap::Swa { first: 0, bytes: vec![0; 4] };
        let (mut kv, mut pool, mut cur) = (Mem(vec![0; 64]), Mem(vec![0; 64]), Mem(vec![0; 64]));
        assert!(restore_sparse(&mut kv, &mut pool, &mut cur, 0, &SparseGeom { capacity: 8 }, &swa).is_err());
    }

    #[test]
    fn snapshot_bytes_is_what_the_captures_copy() {
        let c = config();
        // the memory profile's constants: 30 SWA layers of 512 rows, 12 sparse layers at 400 B a token (and 64 pool B a token)
        assert_eq!((c.swa_layers().len(), c.sparse_layers().len()), (30, 12));
        assert_eq!(snapshot_bytes(&c, 16_384), 108_998_656, "a 16K prefix is about 104 MiB");
        assert_eq!(snapshot_bytes(&c, 100), 4_025_488, "below the window the SWA rows are the rows there are");
        assert_eq!(slot_bytes(&c), 30 * 512 * 1152 + 12 * 1024);
        assert_eq!(page_bytes(&c), 256 * (12 * (400 + 64) + 4));
        // the captures copy exactly those bytes, layer by layer
        let ring = RingGeom::new(&c, 512);
        let sparse = SparseGeom { capacity: 16_384 };
        let ring_mem = Mem(fill(ring.stride * ring.row_bytes, 1));
        let kv = Mem(fill(sparse.capacity * SPARSE_KV_ROW_BYTES, 2));
        let pool = Mem(fill(sparse.groups() * POOL_GROUP_BYTES, 3));
        let cur = Mem(fill(CURRENT_BYTES, 4));
        for len in [100usize, 1027, 16_384] {
            let swa = capture_swa(&ring_mem, 0, &ring, len).unwrap().bytes();
            let layer = capture_sparse(&kv, &pool, &cur, 0, &sparse, len).unwrap().bytes();
            let copied = 30 * swa + 12 * layer + 4 * len as u64;
            assert_eq!(copied, snapshot_bytes(&c, len), "len {len}");
        }
    }

    #[test]
    fn a_snapshot_of_a_length_costs_its_fixed_slot_plus_one_page_per_block() {
        let c = config();
        for len in [512usize, 1000, 4096, 16_384] {
            let pages = len.div_ceil(BLOCK_TOKENS) as u64;
            let budgeted = slot_bytes(&c) + pages * page_bytes(&c);
            let real = snapshot_bytes(&c, len);
            assert!(real <= budgeted, "len {len}: {real} real bytes under the budget's {budgeted}");
            // the budget over-counts by at most one partial block of pages
            assert!(budgeted - real <= page_bytes(&c), "len {len}: the budget is at most one page over");
        }
    }

    #[test]
    fn the_budget_splits_bytes_into_slots_and_pages_and_never_exceeds_them() {
        let c = config();
        let two_gib = 2u64 << 30;
        let b = cache_budget(&c, two_gib);
        assert!(b.enabled());
        assert_eq!(b.snapshot_slots, 60, "half of 2 GiB in fixed slots of {} bytes", slot_bytes(&c));
        assert_eq!(b.page_blocks, 760);
        assert!(b.bytes() <= two_gib, "{} bytes over the budget", b.bytes());
        assert!(b.reach_tokens() >= 194_000, "a 2 GiB cache reaches about 194K tokens");
        for budget in [0u64, 1 << 20, 64 << 20, 300 << 20, 2 << 30, 9 << 30] {
            let b = cache_budget(&c, budget);
            assert!(b.bytes() <= budget, "budget {budget}: {} bytes", b.bytes());
            if b.enabled() {
                assert!(b.snapshot_slots >= MIN_SNAPSHOT_SLOTS && b.page_blocks >= 1);
            } else {
                assert_eq!((b.snapshot_slots, b.page_blocks), (0, 0), "budget {budget} is off");
            }
        }
        assert!(!cache_budget(&c, 0).enabled());
    }

    #[test]
    fn the_budget_follows_mem_available_above_the_floor() {
        let gib = 1u64 << 30;
        let floor = MEM_AVAILABLE_FLOOR_BYTES;
        let engram = 2 * gib;
        // off stays off, and zero MiB is off
        assert_eq!(cache_budget_bytes(P::Off, None, Some(64 * gib), floor), 0);
        assert_eq!(cache_budget_bytes(P::Mib(0), None, Some(64 * gib), floor), 0);
        // the automatic size: at most 2 GiB and at most half the headroom above the floor
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(16 * gib), floor), 2 * gib);
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(6 * gib), floor), (6 * gib - floor) / 2);
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(floor), floor), 0, "at the floor there is nothing to spend");
        // the Engram plane still to fill comes out of the same headroom
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(6 * gib), floor + engram), (6 * gib - floor - engram) / 2);
        // a host that reports no memory gets no automatic cache
        assert_eq!(cache_budget_bytes(P::Auto, None, None, floor), 0);
        // the environment sizes the automatic cache, capped the same way; unparsable means the default
        assert_eq!(cache_budget_bytes(P::Auto, Some("512"), Some(16 * gib), floor), 512 << 20);
        assert_eq!(cache_budget_bytes(P::Auto, Some(" 0 "), Some(16 * gib), floor), 0);
        assert_eq!(cache_budget_bytes(P::Auto, Some("lots"), Some(16 * gib), floor), 2 * gib);
        assert_eq!(cache_budget_bytes(P::Auto, Some("4096"), Some(16 * gib), floor), 2 * gib, "capped at 2 GiB");
        assert_eq!(
            cache_budget_bytes(P::Auto, Some("4096"), Some(4 * gib), floor),
            (4 * gib - floor) / 2,
            "capped at half the headroom"
        );
        // an explicit size is required: not clamped, and its captures wait for the floor
        assert_eq!(cache_budget_bytes(P::Mib(4096), None, Some(4 * gib), floor), 4 * gib);
        assert_eq!(cache_budget_bytes(P::Mib(512), None, None, floor), 512 << 20);
        // On is required: sized like Auto, never off for want of spare memory
        assert_eq!(cache_budget_bytes(P::On, None, Some(8 * gib), floor), 2 * gib);
        assert_eq!(cache_budget_bytes(P::On, None, Some(2 * gib), floor), REQUIRED_MIN_MIB << 20);
        assert_eq!(cache_budget_bytes(P::On, None, None, floor), REQUIRED_MIN_MIB << 20);
        // Auto is at most half the headroom and at most 2 GiB, and it leaves the floor free; On never falls under the required minimum
        for avail in [0u64, floor - 1, floor, floor + 1, 3 * gib, 8 * gib - 1, 8 * gib, 100 * gib] {
            for env in [None, Some("999999")] {
                let auto = cache_budget_bytes(P::Auto, env, Some(avail), floor);
                assert!(auto <= avail.saturating_sub(floor) / 2 && auto <= 2 * gib, "auto at {avail}");
                assert!(avail < floor || avail - auto >= floor, "auto leaves the floor free at {avail}");
                assert!(cache_budget_bytes(P::On, env, Some(avail), floor) >= REQUIRED_MIN_MIB << 20, "on at {avail}");
            }
        }
    }

    #[test]
    fn the_host_floor_is_the_boot_floor_with_the_planes_on_top() {
        let gib = 1u64 << 30;
        // the server's 8 GiB boot floor, not the 2.50 GiB weight-load floor, with the Engram plane and the chunk planes on top
        assert_eq!(host_floor(8 * gib, 2 * gib, 0), 10 * gib);
        assert_eq!(host_floor(8 * gib, 2 * gib, 1_836_913_408), 10 * gib + 1_836_913_408, "the 2048 chunk's build bytes");
        // a smaller boot floor still keeps the weight-load floor
        assert_eq!(host_floor(gib / 2, 0, 0), MEM_AVAILABLE_FLOOR_BYTES);
        assert_eq!(host_floor(0, 0, 0), MEM_AVAILABLE_FLOOR_BYTES);
        // the sum saturates
        assert_eq!(host_floor(u64::MAX, 1, 1), u64::MAX);
        // the 119 GiB box gets the full automatic cache; a 12 GiB host only the sliver above that floor
        let floor = host_floor(8 * gib, 2 * gib, 1_836_913_408);
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(119 * gib), floor), 2 * gib);
        assert_eq!(cache_budget_bytes(P::Auto, None, Some(12 * gib), floor), (12 * gib - floor) / 2);
    }

    #[test]
    fn host_room_needs_the_snapshot_and_the_floor_together() {
        let floor = MEM_AVAILABLE_FLOOR_BYTES;
        assert!(host_has_room(1 << 20, Some(floor + (1 << 20)), floor));
        assert!(!host_has_room(1 << 20, Some(floor + (1 << 20) - 1), floor), "one byte short");
        assert!(!host_has_room(1 << 20, Some(floor + (1 << 20)), floor + (1 << 30)), "the Engram plane is part of the floor");
        assert!(!host_has_room(0, None, floor), "unknown memory is no room");
        assert!(!host_has_room(u64::MAX, Some(u64::MAX), floor), "an overflowing need is no room");
    }

    #[test]
    fn the_namespace_separates_packs_and_chunks() {
        let a = namespace("sha256:aaaa", 1024);
        assert_eq!(a, namespace("sha256:aaaa", 1024));
        assert_ne!(a, namespace("sha256:bbbb", 1024));
        assert_ne!(a, namespace("sha256:aaaa", 512));
    }

    #[test]
    fn a_slice_is_one_forward_of_at_most_a_chunk_and_never_leaves_a_short_last_call() {
        // a cold prompt that fits one chunk is one forward, and so is every prompt whose rest after one chunk is 64 rows or more
        assert_eq!(slice_end(0, 1635, 2048), 1635);
        assert_eq!(slice_end(0, 2048, 2048), 2048, "a prompt of exactly one chunk");
        assert_eq!(slice_end(0, 2112, 2048), 2048, "64 rows after the first chunk: that is the last call's floor");
        // one row or 63 rows after a full chunk would be a short last call: the chunk before it gives those rows back
        assert_eq!(slice_end(0, 2049, 2048), 1985, "the last call is 64 rows");
        assert_eq!(slice_end(0, 2111, 2048), 2047, "63 rows after the chunk: the last call is 64");
        // a warm restore's tail runs the same way from its restored length
        assert_eq!(slice_end(1000, 1000 + 2050, 2048), 1000 + 1986);
        // every call of a prefill is at most a chunk and, except the whole of a prompt shorter than the floor, at least the floor
        for chunk in [512usize, 1024, 2048, 4096] {
            for n in (PREFIX_MIN_TAIL + 1..4 * chunk + 200).step_by(7) {
                for start in [0usize, n / 2, n - PREFIX_MIN_TAIL, chunk - 10] {
                    // a restore leaves at least the minimum tail to prefill (the engine's `prefix_min_tail`): only such starts are prefills
                    if start > n - PREFIX_MIN_TAIL {
                        continue;
                    }
                    let mut done = start;
                    while done < n {
                        let end = slice_end(done, n, chunk);
                        assert!(end > done && end <= n, "n {n} chunk {chunk} from {done}: end {end}");
                        assert!(end - done <= chunk, "n {n} chunk {chunk} from {done}: a call of {} rows", end - done);
                        assert!(
                            n - end == 0 || n - end >= PREFIX_MIN_TAIL,
                            "n {n} chunk {chunk} from {done}: {} rows left",
                            n - end
                        );
                        done = end;
                    }
                }
            }
        }
    }

    #[test]
    fn a_cut_inside_a_slice_is_captured_after_its_one_forward_and_never_splits_it() {
        let all = |_: usize| true;
        // a cold prompt of 1,635 tokens with its end cut (1,571 aligned down to a pool group: 1,568) is one forward and one capture
        assert_eq!(plan_slice(0, 1635, 2048, &[1568], usize::MAX, all), SlicePlan { end: 1635, captures: vec![1568] });
        // a long prompt: every chunk is one forward, and the end cut is captured by the chunk that spans it, the last one here
        let (n, chunk, cut) = (12_817usize, 2048usize, 12_752usize);
        let mut done = 0;
        let mut plans = Vec::new();
        while done < n {
            let p = plan_slice(done, n, chunk, &[cut], usize::MAX, all);
            plans.push((done, p.end, p.captures.clone()));
            done = p.end;
        }
        assert_eq!(plans.len(), 7, "ceil(12,817 / 2,048) forwards, no more");
        assert_eq!(plans.iter().filter(|p| !p.2.is_empty()).map(|p| (p.0, p.1)).collect::<Vec<_>>(), vec![(12_288, 12_817)]);
        assert_eq!(plans.last().unwrap().2, vec![cut]);
        // a cut on a chunk boundary is captured by the chunk that ends there, not the next one
        let at_boundary = plan_slice(2048, n, chunk, &[4096], usize::MAX, all);
        assert_eq!((at_boundary.end, at_boundary.captures.clone()), (4096, vec![4096]));
        assert!(
            plan_slice(4096, n, chunk, &[4096], usize::MAX, all).captures.is_empty(),
            "a cut at the start of a slice is not its own"
        );
    }

    #[test]
    fn a_cut_is_admitted_only_on_the_pool_grid_or_at_the_forwards_end_and_only_where_the_model_takes_it() {
        let all = |_: usize| true;
        // 1,571 is inside the slice and off the pool grid: it is not captured here (the family aligns its cuts, `prefix_cut_align`)
        assert!(plan_slice(0, 1635, 2048, &[1571], usize::MAX, all).captures.is_empty());
        // at the slice's own end it is: the forward ended there, so the partial group is on the device (this slice ends at 1,571 of 3,000)
        assert_eq!(plan_slice(0, 3000, 1571, &[1571], usize::MAX, all).captures, vec![1571]);
        // cuts at or past the prompt's end, past the slice, or before it are not this slice's
        assert_eq!(plan_slice(0, 100, 2048, &[100, 120, 0], usize::MAX, all).captures, Vec::<usize>::new());
        // the model may refuse one (no free slot, no host room): the others stay
        assert_eq!(plan_slice(0, 2000, 2048, &[500, 1000], usize::MAX, |c| c != 500).captures, vec![1000]);
        // no more snapshots than free slots: the latest cuts are the ones a next turn resumes from
        assert_eq!(plan_slice(0, 2000, 2048, &[512, 1024, 1536], 2, all).captures, vec![1024, 1536]);
        assert!(plan_slice(0, 2000, 2048, &[512, 1024], 0, all).captures.is_empty());
    }

    #[test]
    fn a_snapshot_takes_its_tokens_from_the_forward_and_only_where_the_rings_hold_its_window() {
        let h: Vec<u32> = (0..10).collect();
        // the whole history is a snapshot of itself, and so is any cut of it on the pool grid or at the forward's end
        assert_eq!(snapshot_tokens(&h, 10, 10, 8).unwrap(), h);
        assert!(snapshot_tokens(&h, 9, 10, 8).is_err(), "a committed prefix shorter than the history is not a snapshot");
        assert!(snapshot_tokens(&h[..9], 9, 10, 8).is_err(), "a history shorter than the cut is not a snapshot");
        assert_eq!(
            snapshot_tokens(&h, 10, 8, 8).unwrap(),
            h[..8].to_vec(),
            "a cut inside the forward, on the grid, is the prompt's prefix"
        );
        assert!(snapshot_tokens(&h, 10, 9, 8).is_err(), "9 is off the pool grid and not the forward's end");
        // the rings hold `chunk` rows past the window: a cut more than a chunk behind the forward's end has lost its window
        let h: Vec<u32> = (0..3000).collect();
        assert!(snapshot_tokens(&h, 3000, 400, 2048).is_err(), "400 is 2,600 rows behind the end: the ring was overwritten");
        assert!(snapshot_tokens(&h, 3000, 952, 2048).is_ok(), "952 is the last cut the ring still holds for this forward");
        assert!(snapshot_tokens(&h, 3000, 2000, 2048).is_ok());
        assert!(snapshot_tokens(&h, 3000, 0, 2048).is_err());
    }

    #[test]
    fn the_cut_policy_never_cuts_below_the_window_and_leaves_a_tail() {
        let c = config();
        let p = cut_policy(c.sliding_window);
        assert_eq!(p.min_cut, 512);
        assert!(p.tail >= 48, "the generation prompt's re-rendering stays outside an entry");
        assert_eq!(PATH_ID, 2);
    }

    #[test]
    fn the_history_of_a_snapshot_is_exactly_the_committed_prefix() {
        let h: Vec<u32> = (0..10).collect();
        assert_eq!(snapshot_tokens(&h, 10, 10, 8).unwrap(), h);
        assert!(snapshot_tokens(&h, 9, 10, 8).is_err(), "a committed prefix shorter than the history is not a snapshot");
        assert!(snapshot_tokens(&h[..9], 9, 10, 8).is_err(), "a history shorter than the cut is not a snapshot");
    }

    #[test]
    fn a_restore_settles_the_host_state_like_a_fresh_prefill_of_the_prefix() {
        let mut accept = DraftAcceptance::new(2);
        // an earlier request lowered slot 1's estimate (one of five drafts accepted) and left a confidence score behind
        accept.set_pending(1, 5);
        accept.commit(1, 2);
        assert!(accept.ewma(1) < ACCEPT_EWMA_INIT);
        let mut history = vec![9u32; 40];
        let mut committed = 40usize;
        let mut conf = vec![0.5f32, 0.25];
        let tokens: Vec<u32> = (100..612).collect();
        settle_restored(&mut history, &mut committed, &mut accept, &mut conf, 1, tokens.clone());
        assert_eq!(history, tokens, "the history is the restored prefix");
        assert_eq!(committed, 512, "the commit point is the prefix's length");
        assert_eq!(accept.ewma(1), ACCEPT_EWMA_INIT, "a restored request starts at five drafts");
        assert!(conf.is_empty(), "no proposal's confidences carry over");
    }

    #[test]
    fn page_ids_are_fresh_per_entry_and_counted_as_the_index_counts_them() {
        let mut pool = Hy4SnapPool::new(4, 0);
        let a = pool.alloc_pages(512);
        let b = pool.alloc_pages(1000);
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 4, "ceil(1000 / 256) pages");
        assert!(a.iter().all(|p| !b.contains(p)), "no page is shared between entries");
        assert_eq!(pool.free, vec![3, 2, 1, 0], "the free list hands out the lowest slot first");
    }

    /// The index holds a budget of pages: an entry of `len` tokens holds `ceil(len / 256)` of them, and an insert evicts the least
    /// recently used entries until the pages and the slots fit. This is the cache's byte budget at the index.
    #[test]
    fn the_index_evicts_by_pages_and_slots_under_the_budget() {
        let c = config();
        let budget =
            CacheBudget { snapshot_slots: 3, page_blocks: 6, snapshot_bytes: slot_bytes(&c), page_bytes: page_bytes(&c) };
        let mut index = gb_sched::prefix::PrefixIndex::new(7, budget.limits());
        let mut pool = Hy4SnapPool::new(3, 0);
        let mut released = 0usize;
        for (i, len) in [512usize, 512, 1024, 512].into_iter().enumerate() {
            let prompt: Arc<Vec<u32>> = Arc::new((0..len as u32).map(|t| t + 1000 * i as u32).collect());
            let snap = pool.free.pop().unwrap_or(0);
            let pages = pool.alloc_pages(len);
            let cap = gb_sched::prefix::Captured { len, handle: gb_sched::prefix::PrefixHandle { snap, pages } };
            let outcome = index.insert(PATH_ID, prompt, cap);
            for h in outcome.into_release() {
                released += 1;
                pool.free.push(h.snap);
            }
            index.check().unwrap();
            assert!(index.pages_held() <= 6, "pages {}", index.pages_held());
            assert!(index.snapshots_held() <= 3);
        }
        assert!(released >= 1, "the fourth entry needed room");
    }

    /// The engine's contract for this family: with the cut policy and the budget the family builds, a prompt whose prefix an earlier
    /// request prefilled is restored (`cached_tokens > 0`), and the reply equals the uncached reply. Runs on the CPU mock, which
    /// implements the same `Backend` snapshot contract as the device backend.
    #[test]
    fn an_engine_on_this_families_policy_serves_a_repeated_prefix_from_the_cache() {
        use gb_engine::mock::{Fault, MockBackend, PrefixFault};
        use gb_engine::{Engine, EngineConfig, NoDrafts, Request};
        use gb_sampling::Sampling;
        use gb_sched::{Admission, CostModel, ModelMemory};

        let c = config();
        let gib = 1u64 << 30;
        let budget = cache_budget(&c, cache_budget_bytes(P::Auto, None, Some(16 * gib), MEM_AVAILABLE_FLOOR_BYTES));
        assert!(budget.enabled());
        let mm = ModelMemory {
            weights_bytes: 1 << 30,
            kv_bytes_per_token: 65536,
            state_bytes_per_slot: 150 << 20,
            activation_reserve: 1 << 30,
        };
        let admission = Admission::new(64 << 30, 6 << 30, mm, 2).unwrap();
        let mock = MockBackend::new(512, 2, Fault::None).with_prefix_cache(budget, PrefixFault::None);
        let cfg = EngineConfig {
            max_rows: 64,
            max_drafts: 0,
            cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
            drafting: false,
        };
        let mut engine = Engine::new(mock, admission, cfg, Box::new(|| Box::new(NoDrafts) as Box<dyn gb_engine::Drafter>))
            .with_prefix_cache(PrefixConfig { policy: cut_policy(c.sliding_window), ..Default::default() });
        let request = |prompt: Vec<u32>| Request {
            prompt,
            sampling: Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
            max_new: 4,
            stop: vec![],
            draft: false,
            images: vec![],
            cache: true,
        };
        // turn 1: a 1200-token prompt, whose end cut (1200 - tail) is stored when its prefill completes
        let shared: Vec<u32> = (0..1200u32).map(|t| 1 + (t * 7) % 500).collect();
        engine.submit(request(shared.clone())).expect("accepted");
        engine.run().expect("turn 1 runs");
        let first = engine.take_outputs();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].cached_tokens, 0, "the first prompt is cold");
        // turn 2: the same conversation with 60 more tokens: its prefix is restored, and only the rest is prefilled
        let mut turn2 = shared.clone();
        turn2.extend((0..60u32).map(|t| 3 + (t * 11) % 400));
        engine.submit(request(turn2)).expect("accepted");
        engine.run().expect("turn 2 runs");
        let second = engine.take_outputs();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].cached_tokens, 1200 - cut_policy(c.sliding_window).tail, "turn 2 restores turn 1's end cut");
        assert!(second[0].cached_tokens >= c.sliding_window, "the cut is past the window");
    }

    /// The family's warm restores at its own policy (`cut_policy`, the pool-group cut grid, the minimum tail), on the CPU mock: a request
    /// that shares a long prefix with an earlier one is served from the cache for all of it but the tail, and a restore that would leave
    /// less than the minimum tail is not taken (the cold prefill is exact too). Replies equal the uncached replies.
    #[test]
    fn prefix_cache_min_tail_serves_the_shared_prefix_of_a_long_prompt_and_leaves_the_minimum_tail() {
        use gb_engine::mock::{Fault, MockBackend, PrefixFault};
        use gb_engine::{Engine, EngineConfig, NoDrafts, Output, PrefixConfig, Request};
        use gb_sampling::Sampling;
        use gb_sched::{Admission, CostModel, ModelMemory};

        let c = config();
        let gib = 1u64 << 30;
        let budget = cache_budget(&c, cache_budget_bytes(P::Auto, None, Some(16 * gib), MEM_AVAILABLE_FLOOR_BYTES));
        let mm = ModelMemory {
            weights_bytes: 1 << 30,
            kv_bytes_per_token: 65536,
            state_bytes_per_slot: 150 << 20,
            activation_reserve: 1 << 30,
        };
        let engine = |cache: bool| {
            let admission = Admission::new(64 << 30, 6 << 30, mm.clone(), 2).unwrap();
            let mock = MockBackend::new(512, 2, Fault::None)
                .with_prefix_cache(budget, PrefixFault::None)
                .with_prefix_min_tail(PREFIX_MIN_TAIL);
            let cfg = EngineConfig {
                max_rows: 64,
                max_drafts: 0,
                cost: CostModel::from_table(vec![(1, 70.0), (16, 74.0), (32, 110.0), (64, 190.0)]),
                drafting: false,
            };
            let e = Engine::new(mock, admission, cfg, Box::new(|| Box::new(NoDrafts) as Box<dyn gb_engine::Drafter>));
            if cache {
                e.with_prefix_cache(PrefixConfig {
                    policy: cut_policy(c.sliding_window),
                    cut_align: POOL_GROUP_ROWS,
                    ..Default::default()
                })
            } else {
                e
            }
        };
        let request = |prompt: Vec<u32>, cache: bool| Request {
            prompt,
            sampling: Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
            max_new: 4,
            stop: vec![],
            draft: false,
            images: vec![],
            cache,
        };
        let run = |e: &mut Engine<MockBackend>, r: Request| -> Output {
            let id = e.submit(r).unwrap();
            e.run().unwrap();
            let mut outs = e.take_outputs();
            outs.retain(|o| o.id == id);
            outs.remove(0)
        };
        // pseudo-random tokens below the mock's vocabulary: no period, so no block of one prompt repeats another
        let stream = |seed: u64, n: usize| -> Vec<u32> {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    1 + (x % 511) as u32
                })
                .collect()
        };

        // a 1,932-token prompt, then one that shares 1,920 tokens with it: the entry of the first one ends 64 tokens before its end
        let shared = stream(1, 1920);
        let mut first = shared.clone();
        first.extend(stream(2, 12));
        let mut second = shared.clone();
        second.extend(stream(3, 12));
        let mut e = engine(true);
        let cold = run(&mut e, request(first.clone(), true));
        assert_eq!(cold.cached_tokens, 0);
        let warm = run(&mut e, request(second.clone(), true));
        assert_eq!(
            warm.cached_tokens, 1868,
            "the entry ends 64 tokens before the first prompt's end and the tail is the 64 that remain"
        );
        assert_eq!(warm.cached_tokens * 100 / second.len(), 96, "96% of the 1,932 tokens are served from the cache");
        let reference = run(&mut engine(false), request(second.clone(), false));
        assert_eq!(warm.tokens, reference.tokens, "the restored reply is the uncached reply");

        // a 12,783-token prompt, and one 64 tokens longer than it
        let long = stream(4, 12_719);
        let mut longer = long.clone();
        longer.extend(stream(5, 64));
        let mut e = engine(true);
        assert_eq!(run(&mut e, request(long.clone(), true)).cached_tokens, 0);
        let warm = run(&mut e, request(longer.clone(), true));
        assert_eq!(warm.cached_tokens, 12_652, "the entry is 12,655 aligned down to the pool group");
        assert!(warm.cached_tokens * 100 / longer.len() >= 95, "more than 95% of the 12,783 tokens are served from the cache");
        assert_eq!(warm.tokens, run(&mut engine(false), request(longer.clone(), false)).tokens);

        // a prompt that ends 48 tokens after the entry: the restore would leave less than the minimum tail, so it is not taken
        let short_tail = long[..12_700].to_vec();
        let mut e = engine(true);
        run(&mut e, request(long.clone(), true));
        let refused = run(&mut e, request(short_tail.clone(), true));
        assert_eq!(refused.cached_tokens, 0, "a tail of 48 rows is not restored");
        assert_eq!(refused.tokens, run(&mut engine(false), request(short_tail, false)).tokens);
    }
}
