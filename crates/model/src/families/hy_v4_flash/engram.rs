//! NVMe Engram storage and the sharded, per-table RAM cache of packed rows.
//!
//! Row reads run on one persistent pool of 16 workers. Each sidecar shard is opened
//! once as a read-only `File`, and a row is a positional `pread` of its 96 FP8 bytes plus its scale. No thread is
//! spawned per admission, and no page is faulted through a mapping. `pread` row reads are the default; `mmap` is the
//! bit-exact reference transport.
//! Admissions are staged per table: L01 is queued first, and each table is joined at its own layer.
//! A cache hit returns the whole row, FP8 bytes and scale, so it costs no read. `DEFAULT_ENGRAM_CACHE_MB` sizes the cache
//! (512 MiB by default, clamped to 8192 MiB).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

pub const ENGRAM_ROW_BYTES: usize = 96;
/// The most RAM one cached row costs: its `Entry` (key, FP8 bytes, bf16 scale, LRU links; 120 B) and at most 16 B of index.
/// The index holds `next_power_of_two(2 * rows)` four-byte slots, under four per row, and nothing grows after construction.
/// So `N` bytes of budget hold `N / ENGRAM_CACHE_ROW_RAM_BYTES` rows and own at most `N` bytes.
pub const ENGRAM_CACHE_ROW_RAM_BYTES: usize = std::mem::size_of::<Entry>() + 16;
/// The budget `PackedLru::new` uses: 2 GiB of RAM.
pub const ENGRAM_LRU_BUDGET: usize = 2_147_483_648;
pub const ENGRAM_LRU_CAPACITY: usize = ENGRAM_LRU_BUDGET / ENGRAM_CACHE_ROW_RAM_BYTES;
pub type PackedRow = [u8; ENGRAM_ROW_BYTES];
/// Lock shards per table cache. Row `r` lives in shard `r & (ENGRAM_CACHE_SHARDS - 1)`.
pub const ENGRAM_CACHE_SHARDS: usize = 16;
/// Share of the cache budget per table slot (L01, L11, L21, L31), in percent. L01's join is the slowest, so it gets most.
pub const ENGRAM_CACHE_WEIGHTS: [usize; 4] = [60, 30, 5, 5];
/// The cache budget in MiB.
pub const DEFAULT_ENGRAM_CACHE_MB: usize = 512;
/// The largest cache budget in MiB; requests clamp to it.
pub const MAX_ENGRAM_CACHE_MB: usize = 8192;

const NIL: u32 = u32::MAX;

/// The four Engram layers in table-slot order (zero-based). Slots 0 and 1 live in shard 1, slots 2 and 3 in shard 2.
const ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

#[derive(Clone)]
struct Entry {
    key: u64,
    raw: RawRow,
    prev: u32,
    next: u32,
}

impl Entry {
    fn vacant() -> Self {
        Self { key: 0, raw: RawRow::default(), prev: NIL, next: NIL }
    }
}

/// An open-addressing map from a row key to its slot in `PackedLru::entries`. It is sized once, at no more than half full,
/// so it never grows. Deleting shifts the rest of its probe run back, so no tombstone is left and the table never needs a
/// rehash.
struct SlotIndex {
    /// `NIL`, or an index into `entries`. Empty for a zero-row cache.
    slots: Box<[u32]>,
    /// `64 - log2(slots.len())`: the top bits of the hash pick a key's home slot.
    shift: u32,
}

impl SlotIndex {
    fn for_rows(rows: usize) -> Self {
        if rows == 0 {
            return Self { slots: Vec::new().into_boxed_slice(), shift: 64 };
        }
        let len = (2 * rows).next_power_of_two();
        Self { slots: vec![NIL; len].into_boxed_slice(), shift: 64 - len.trailing_zeros() }
    }

    fn bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<u32>()
    }

    fn home(&self, key: u64) -> usize {
        // Fibonacci hashing: the rows of one shard share their low four bits, and the multiply spreads them.
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    /// The slot that indexes `key`, if any. `entries` gives the key of each indexed entry.
    fn find(&self, entries: &[Entry], key: u64) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = self.home(key);
        loop {
            match self.slots[pos] {
                NIL => return None,
                index if entries[index as usize].key == key => return Some(pos),
                _ => pos = (pos + 1) & mask,
            }
        }
    }

    /// Indexes `key` at entry `index`. The key must not be indexed yet, and the table must have a free slot.
    fn insert(&mut self, key: u64, index: u32) {
        let mask = self.slots.len() - 1;
        let mut pos = self.home(key);
        while self.slots[pos] != NIL {
            pos = (pos + 1) & mask;
        }
        self.slots[pos] = index;
    }

    /// Clears the slot at `hole`, then shifts later entries of the same probe run back into the gap wherever their home
    /// allows. Every indexed key stays reachable from its home slot, and no tombstone is left behind.
    fn remove(&mut self, entries: &[Entry], mut hole: usize) {
        let mask = self.slots.len() - 1;
        self.slots[hole] = NIL;
        let mut pos = hole;
        loop {
            pos = (pos + 1) & mask;
            let index = self.slots[pos];
            if index == NIL {
                return;
            }
            let home = self.home(entries[index as usize].key);
            // The entry at `pos` may move into `hole` unless its home lies cyclically in (hole, pos].
            if (pos.wrapping_sub(home) & mask) >= (pos.wrapping_sub(hole) & mask) {
                self.slots[hole] = index;
                self.slots[pos] = NIL;
                hole = pos;
            }
        }
    }
}

/// A true LRU over whole rows (FP8 bytes and their bf16 scale), so a hit needs no disk read. It holds `capacity` rows, the
/// most a RAM budget holds at `ENGRAM_CACHE_ROW_RAM_BYTES` each. Its entries and index are reserved up front, so
/// `owned_bytes` is fixed at construction.
pub struct PackedLru {
    entries: Vec<Entry>,
    index: SlotIndex,
    head: u32,
    tail: u32,
    capacity: usize,
    stats: CacheStats,
}

impl PackedLru {
    pub fn new() -> Self {
        Self::with_budget(ENGRAM_LRU_BUDGET)
    }

    /// A cache whose rows fit in `budget` bytes of RAM. The entry storage and the index are reserved up front, so filling
    /// the cache never reallocates.
    pub fn with_budget(budget: usize) -> Self {
        let capacity = budget / ENGRAM_CACHE_ROW_RAM_BYTES;
        Self {
            entries: Vec::with_capacity(capacity),
            index: SlotIndex::for_rows(capacity),
            head: NIL,
            tail: NIL,
            capacity,
            stats: CacheStats::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The RAM this cache owns: its entry storage and its index. Both are fixed at construction, and the total is at most
    /// `capacity * ENGRAM_CACHE_ROW_RAM_BYTES`.
    pub fn owned_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<Entry>() + self.index.bytes()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn get(&mut self, key: u64) -> Option<RawRow> {
        let Some(pos) = self.index.find(&self.entries, key) else {
            self.stats.misses += 1;
            return None;
        };
        let index = self.index.slots[pos];
        self.stats.hits += 1;
        self.detach(index);
        self.attach_head(index);
        Some(self.entries[index as usize].raw)
    }

    pub fn insert(&mut self, key: u64, raw: RawRow) {
        if self.capacity == 0 {
            return;
        }
        if let Some(pos) = self.index.find(&self.entries, key) {
            let index = self.index.slots[pos];
            self.entries[index as usize].raw = raw;
            self.detach(index);
            self.attach_head(index);
            return;
        }
        let index = if self.entries.len() < self.capacity {
            self.entries.push(Entry::vacant());
            (self.entries.len() - 1) as u32
        } else {
            let oldest = self.tail;
            let old_key = self.entries[oldest as usize].key;
            let pos = self.index.find(&self.entries, old_key).expect("the least recent row is indexed");
            self.index.remove(&self.entries, pos);
            self.detach(oldest);
            self.stats.evictions += 1;
            oldest
        };
        self.entries[index as usize].key = key;
        self.entries[index as usize].raw = raw;
        self.index.insert(key, index);
        self.attach_head(index);
    }

    fn detach(&mut self, index: u32) {
        let (prev, next) = {
            let entry = &self.entries[index as usize];
            (entry.prev, entry.next)
        };
        if prev == NIL {
            self.head = next;
        } else {
            self.entries[prev as usize].next = next;
        }
        if next == NIL {
            self.tail = prev;
        } else {
            self.entries[next as usize].prev = prev;
        }
        let entry = &mut self.entries[index as usize];
        entry.prev = NIL;
        entry.next = NIL;
    }

    fn attach_head(&mut self, index: u32) {
        let old_head = self.head;
        {
            let entry = &mut self.entries[index as usize];
            entry.prev = NIL;
            entry.next = old_head;
        }
        if old_head == NIL {
            self.tail = index;
        } else {
            self.entries[old_head as usize].prev = index;
        }
        self.head = index;
    }
}

impl Default for PackedLru {
    fn default() -> Self {
        Self::new()
    }
}

/// One table's RAM cache: `ENGRAM_CACHE_SHARDS` LRUs, each behind its own mutex. Row `r` lives in shard
/// `r & (ENGRAM_CACHE_SHARDS - 1)`, so a token's lookups spread over the locks instead of queueing on one.
pub struct RowCache {
    shards: Vec<Mutex<PackedLru>>,
}

fn add_stats(a: CacheStats, b: CacheStats) -> CacheStats {
    CacheStats { hits: a.hits + b.hits, misses: a.misses + b.misses, evictions: a.evictions + b.evictions }
}

fn shard_of(row: usize) -> usize {
    row & (ENGRAM_CACHE_SHARDS - 1)
}

/// Positions of `rows`, grouped by the shard each row lives in.
fn positions_by_shard(rows: &[usize]) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); ENGRAM_CACHE_SHARDS];
    for (pos, &row) in rows.iter().enumerate() {
        groups[shard_of(row)].push(pos);
    }
    groups
}

impl RowCache {
    /// A cache whose rows fit in `budget` bytes of RAM, split evenly across the shards.
    pub fn with_budget(budget: usize) -> Self {
        let per_shard = budget / ENGRAM_CACHE_SHARDS;
        Self { shards: (0..ENGRAM_CACHE_SHARDS).map(|_| Mutex::new(PackedLru::with_budget(per_shard))).collect() }
    }

    pub fn capacity(&self) -> usize {
        self.shards.iter().map(|s| s.lock().map_or(0, |c| c.capacity())).sum()
    }

    /// RAM the cache owns across its shards (see `PackedLru::owned_bytes`).
    pub fn owned_bytes(&self) -> usize {
        self.shards.iter().map(|s| s.lock().map_or(0, |c| c.owned_bytes())).sum()
    }

    pub fn stats(&self) -> CacheStats {
        self.shards.iter().map(|s| s.lock().map_or(CacheStats::default(), |c| c.stats())).fold(CacheStats::default(), add_stats)
    }

    /// One `Item` per row, in input order. Each shard's lock is taken once, for the rows it holds.
    pub fn lookup(&self, rows: &[usize]) -> Result<Vec<Item>, String> {
        let mut items: Vec<Item> = rows.iter().map(|&row| Item { row, cached: None }).collect();
        for (shard, positions) in positions_by_shard(rows).iter().enumerate() {
            if positions.is_empty() {
                continue;
            }
            let mut lru = self.shards[shard].lock().map_err(|_| "Engram cache lock poisoned".to_string())?;
            for &pos in positions {
                items[pos].cached = lru.get(rows[pos] as u64);
            }
        }
        Ok(items)
    }

    /// Stores the rows read from disk. `fresh` holds `(position in rows, row)`. Each shard's lock is taken once.
    pub fn insert_fresh(&self, rows: &[usize], fresh: &[(usize, RawRow)]) -> Result<(), String> {
        let mut by_shard: Vec<Vec<(u64, RawRow)>> = vec![Vec::new(); ENGRAM_CACHE_SHARDS];
        for &(pos, raw) in fresh {
            by_shard[shard_of(rows[pos])].push((rows[pos] as u64, raw));
        }
        for (shard, group) in by_shard.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let mut lru = self.shards[shard].lock().map_err(|_| "Engram cache lock poisoned".to_string())?;
            for (key, raw) in group {
                lru.insert(key, raw);
            }
        }
        Ok(())
    }
}

// -------------------------------------------------------------------------- read-only sidecar mappings

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorLoc {
    pub path: PathBuf,
    pub offset: u64,
    pub bytes: usize,
}

struct Mapping {
    base: *mut libc::c_void,
    ptr: *const u8,
    map_len: usize,
    len: usize,
}

// SAFETY: the mapping is read-only and remains live until `Drop`.
unsafe impl Send for Mapping {}
// SAFETY: concurrent reads of shared read-only bytes are safe.
unsafe impl Sync for Mapping {}

fn os_page_size() -> usize {
    // SAFETY: sysconf has no memory preconditions and is thread-safe.
    let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if value <= 0 {
        4096
    } else {
        value as usize
    }
}

impl Mapping {
    fn open(loc: &TensorLoc) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let page_size = os_page_size() as u64;
        if loc.bytes == 0 {
            return Err(format!("{}: zero-length tensor mapping", loc.path.display()));
        }
        let file = std::fs::File::open(&loc.path).map_err(|e| format!("{}: {e}", loc.path.display()))?;
        let file_len = file.metadata().map_err(|e| format!("{}: {e}", loc.path.display()))?.len();
        if loc.offset.checked_add(loc.bytes as u64).is_none_or(|end| end > file_len) {
            return Err(format!(
                "{}: tensor extent {}/{} B exceeds file size {file_len}",
                loc.path.display(),
                loc.offset,
                loc.bytes
            ));
        }
        let delta = (loc.offset % page_size) as usize;
        let map_offset = loc.offset - delta as u64;
        let map_len = loc.bytes.checked_add(delta).ok_or("mapping length overflow")?;
        // SAFETY: the extent is inside a read-only regular file and MAP_FAILED is checked.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                map_offset as libc::off_t,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(format!("{}: mmap failed: {}", loc.path.display(), std::io::Error::last_os_error()));
        }
        // SAFETY: base/map_len describe the live mapping. Random gathers must not trigger read-ahead.
        let random = unsafe { libc::madvise(base, map_len, libc::MADV_RANDOM) };
        if random != 0 {
            // SAFETY: base/map_len came from the successful mmap above.
            unsafe { libc::munmap(base, map_len) };
            return Err(format!("{}: madvise(MADV_RANDOM) failed: {}", loc.path.display(), std::io::Error::last_os_error()));
        }
        // SAFETY: delta is inside the mapping and loc.bytes was included in map_len.
        let ptr = unsafe { base.cast::<u8>().add(delta) };
        Ok(Self { base, ptr, map_len, len: loc.bytes })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: ptr/len describe this live read-only mapping.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn advise(&self, offset: usize, len: usize, advice: libc::c_int) {
        let page_size = os_page_size();
        debug_assert!(offset.checked_add(len).is_some_and(|end| end <= self.len));
        let start = self.ptr as usize + offset;
        let page = start & !(page_size - 1);
        let end = (start + len + page_size - 1) & !(page_size - 1);
        // SAFETY: rounding only expands to pages covered by this mapping's original aligned extent.
        unsafe {
            libc::madvise(page as *mut libc::c_void, end - page, advice);
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: base/map_len are the original mmap values and are released exactly once.
        unsafe {
            libc::munmap(self.base, self.map_len);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdviceSnapshot {
    pub willneed: u64,
    pub dontneed: u64,
}

#[derive(Default)]
struct AdviceCounters {
    willneed: AtomicUsize,
    dontneed: AtomicUsize,
}

impl AdviceCounters {
    fn snapshot(&self) -> AdviceSnapshot {
        AdviceSnapshot {
            willneed: self.willneed.load(Ordering::Relaxed) as u64,
            dontneed: self.dontneed.load(Ordering::Relaxed) as u64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawRow {
    pub q: PackedRow,
    pub scale: u16,
}

impl Default for RawRow {
    fn default() -> Self {
        Self { q: [0; ENGRAM_ROW_BYTES], scale: 0 }
    }
}

pub struct MmapTable {
    q: Mapping,
    scale: Mapping,
    rows: usize,
    scale_is_f32: bool,
    advice: AdviceCounters,
}

fn sidecar_loc(
    root: &serde_json::Value,
    path: &Path,
    name: &str,
    dtype: &str,
    shape: &[usize],
    data_base: u64,
) -> Result<TensorLoc, String> {
    let entry = root.get(name).ok_or_else(|| format!("{}: missing `{name}`", path.display()))?;
    if entry.get("dtype").and_then(serde_json::Value::as_str) != Some(dtype) {
        return Err(format!("{}: `{name}` is not {dtype}", path.display()));
    }
    let got_shape: Vec<usize> = entry
        .get("shape")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{}: `{name}` has no shape", path.display()))?
        .iter()
        .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| format!("{}: bad shape for `{name}`", path.display())))
        .collect::<Result<_, _>>()?;
    if got_shape != shape {
        return Err(format!("{}: `{name}` shape {:?}, expected {:?}", path.display(), got_shape, shape));
    }
    let offsets = entry
        .get("data_offsets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{}: `{name}` has no data_offsets", path.display()))?;
    let (Some(start), Some(end)) =
        (offsets.first().and_then(serde_json::Value::as_u64), offsets.get(1).and_then(serde_json::Value::as_u64))
    else {
        return Err(format!("{}: `{name}` has invalid data_offsets", path.display()));
    };
    Ok(TensorLoc { path: path.to_path_buf(), offset: data_base + start, bytes: (end - start) as usize })
}

/// Locates one canonical table's q and scale extents in a safetensors sidecar, and reports whether the scale is F32.
fn sidecar_locs(path: &Path, zero_based_layer: usize, rows: usize) -> Result<(TensorLoc, TensorLoc, bool), String> {
    use std::io::Read;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut size = [0u8; 8];
    file.read_exact(&mut size).map_err(|e| format!("{}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(size) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(format!("{}: invalid safetensors header length {header_len}", path.display()));
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: serde_json::Value = serde_json::from_slice(&header).map_err(|e| format!("{}: {e}", path.display()))?;
    let data_base = 8 + header_len as u64;
    let real = json.get(&format!("model.layers.{zero_based_layer}.engram_layer.engram_q")).is_some();
    let (q, scale, scale_is_f32) = if real {
        let q = sidecar_loc(
            &json,
            path,
            &format!("model.layers.{zero_based_layer}.engram_layer.engram_q"),
            "F8_E4M3",
            &[rows, ENGRAM_ROW_BYTES],
            data_base,
        )?;
        let scale_name = format!("model.layers.{zero_based_layer}.engram_layer.engram_scale");
        let scale = match sidecar_loc(&json, path, &scale_name, "F32", &[rows], data_base) {
            Ok(loc) => loc,
            Err(_) => sidecar_loc(&json, path, &scale_name, "F32", &[rows, 1], data_base)?,
        };
        (q, scale, true)
    } else {
        let base = format!("model.layers.{zero_based_layer}.engram_layer.multi_head_embedding.embedding.weight");
        let q = sidecar_loc(&json, path, &base, "F8_E4M3", &[rows, ENGRAM_ROW_BYTES], data_base)?;
        let scale = sidecar_loc(&json, path, &format!("{base}.scale_bf16"), "BF16", &[rows, 1], data_base)?;
        (q, scale, false)
    };
    Ok((q, scale, scale_is_f32))
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn f32_to_bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return ((x.to_bits() >> 16) as u16) | 0x0040;
    }
    let bits = x.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn dequant_row(raw: RawRow) -> [u16; ENGRAM_ROW_BYTES] {
    let scale = bf16_to_f32(raw.scale);
    let mut out = [0u16; ENGRAM_ROW_BYTES];
    for (dst, &q) in out.iter_mut().zip(&raw.q) {
        *dst = f32_to_bf16_bits(gb_cuda::fp8_linear::e4m3_to_f32(q) * scale);
    }
    out
}

// -------------------------------------------------------------------------- default transport, thread and cache policy
//
// These value parsers are unit-tested policy helpers. Production uses the fixed defaults below
// ([`engram_transport`], [`engram_threads`], [`engram_cache_mb`]); there is no registered environment switch.

/// How Engram rows leave the sidecar files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    /// Positional `pread(2)` on one read-only handle per shard. Default.
    Pread,
    /// Read-only `mmap` with `MADV_RANDOM`, kept as the bit-exact reference transport.
    Mmap,
}

pub const DEFAULT_ENGRAM_THREADS: usize = 16;
pub const MAX_ENGRAM_THREADS: usize = 256;

/// Policy helper for a supplied value: `None` means pread; `0`, `false` or `off` select mmap. Production does not read
/// an environment variable and always uses [`engram_transport`] (pread).
pub fn transport_from_env(value: Option<&str>) -> Transport {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off") => Transport::Mmap,
        _ => Transport::Pread,
    }
}

/// Policy helper for a supplied value: unset, unparsable or zero means [`DEFAULT_ENGRAM_THREADS`], and larger values clamp to 256. Production
/// does not read an environment variable and always uses [`DEFAULT_ENGRAM_THREADS`].
pub fn threads_from_env(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map_or(DEFAULT_ENGRAM_THREADS, |n| n.min(MAX_ENGRAM_THREADS))
}

/// The process-wide transport: pread.
pub fn engram_transport() -> Transport {
    Transport::Pread
}

/// The process-wide read-pool size: [`DEFAULT_ENGRAM_THREADS`].
pub fn engram_threads() -> usize {
    DEFAULT_ENGRAM_THREADS
}

/// A cache request in MiB, or `None` when it is not a number. Digits too large for `u64` ask for `u64::MAX`, so they clamp
/// rather than fall back to the default.
fn requested_cache_mb(value: &str) -> Option<u64> {
    match value.parse::<u64>() {
        Ok(mb) => Some(mb),
        Err(_) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => Some(u64::MAX),
        Err(_) => None,
    }
}

/// Policy helper for a supplied value: unset or unparsable means the default, `0` turns the cache off, and a larger
/// number clamps to `MAX_ENGRAM_CACHE_MB`. Production does not read an environment variable and always uses
/// [`DEFAULT_ENGRAM_CACHE_MB`].
pub fn cache_mb_from_env(value: Option<&str>) -> usize {
    match value.map(str::trim).and_then(requested_cache_mb) {
        Some(mb) => mb.min(MAX_ENGRAM_CACHE_MB as u64) as usize,
        None => DEFAULT_ENGRAM_CACHE_MB,
    }
}

/// The process-wide Engram cache budget in MiB: [`DEFAULT_ENGRAM_CACHE_MB`].
pub fn engram_cache_mb() -> usize {
    DEFAULT_ENGRAM_CACHE_MB
}

/// The cache budget in bytes that production opens the store with.
pub fn engram_cache_bytes() -> usize {
    engram_cache_mb().saturating_mul(1 << 20)
}

// -------------------------------------------------------------------------- table row sources

/// One Engram table's row reads, whichever transport serves them. Pool workers call it from their own threads.
pub trait RowSource: Send + Sync {
    fn raw_row(&self, row: usize) -> Result<RawRow, String>;
    fn scale_bits(&self, row: usize) -> Result<u16, String>;

    /// Reads a batch of distinct rows given in ascending order, returning one `RawRow` per entry in that same order.
    /// The default walks them one at a time; transports that benefit from sequential I/O override it.
    fn raw_rows_sorted(&self, rows: &[usize]) -> Result<Vec<RawRow>, String> {
        rows.iter().map(|&row| self.raw_row(row)).collect()
    }
}

/// Bytes per row of the scale tensor: F32 for the real layout, BF16 for the multi-head layout.
fn scale_width(scale_is_f32: bool) -> usize {
    if scale_is_f32 {
        4
    } else {
        2
    }
}

/// One row's scale as bf16 bits. F32 scales round to bf16, so both layouts yield the same `RawRow::scale`.
fn scale_from_bytes(bytes: &[u8], scale_is_f32: bool) -> u16 {
    if scale_is_f32 {
        f32_to_bf16_bits(f32::from_bits(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
    } else {
        u16::from_le_bytes([bytes[0], bytes[1]])
    }
}

fn check_extents(q: &TensorLoc, scale: &TensorLoc, rows: usize, scale_is_f32: bool) -> Result<(), String> {
    if rows == 0 {
        return Err("an Engram table must have rows".into());
    }
    let q_bytes = rows.checked_mul(ENGRAM_ROW_BYTES).ok_or("Engram q size overflow")?;
    let scale_bytes = rows.checked_mul(scale_width(scale_is_f32)).ok_or("Engram scale size overflow")?;
    if q.bytes != q_bytes || scale.bytes != scale_bytes {
        return Err(format!("Engram extents are {}/{} B, expected {q_bytes}/{scale_bytes} B", q.bytes, scale.bytes));
    }
    Ok(())
}

impl MmapTable {
    pub fn open_with_scale_dtype(q: TensorLoc, scale: TensorLoc, rows: usize, scale_is_f32: bool) -> Result<Self, String> {
        check_extents(&q, &scale, rows, scale_is_f32)?;
        Ok(Self { q: Mapping::open(&q)?, scale: Mapping::open(&scale)?, rows, scale_is_f32, advice: AdviceCounters::default() })
    }

    /// Open one canonical table directly from a safetensors sidecar header.
    pub fn from_safetensors(path: &Path, zero_based_layer: usize, rows: usize) -> Result<Self, String> {
        let (q, scale, scale_is_f32) = sidecar_locs(path, zero_based_layer, rows)?;
        Self::open_with_scale_dtype(q, scale, rows, scale_is_f32)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn madvise_random(&self) -> bool {
        // Mapping::open fails closed when either MADV_RANDOM call fails.
        true
    }

    pub fn advice_stats(&self) -> AdviceSnapshot {
        self.advice.snapshot()
    }

    fn scale_bytes_per_row(&self) -> usize {
        scale_width(self.scale_is_f32)
    }

    /// Sequential reference gather: no pool, no cache.
    pub fn gather_bf16_uncached(&self, rows: &[usize]) -> Result<Vec<u16>, String> {
        let mut out = Vec::with_capacity(rows.len() * ENGRAM_ROW_BYTES);
        for &row in rows {
            let raw = self.raw_row(row)?;
            out.extend(dequant_row(raw));
        }
        Ok(out)
    }
}

impl RowSource for MmapTable {
    fn raw_row(&self, row: usize) -> Result<RawRow, String> {
        if row >= self.rows {
            return Err(format!("Engram row {row} is outside a table of {}", self.rows));
        }
        if self.rows <= 4096 {
            self.q.advise(row * ENGRAM_ROW_BYTES, ENGRAM_ROW_BYTES, libc::MADV_WILLNEED);
            self.scale.advise(row * self.scale_bytes_per_row(), self.scale_bytes_per_row(), libc::MADV_WILLNEED);
        }
        self.advice.willneed.fetch_add(2, Ordering::Relaxed);
        let mut q = [0u8; ENGRAM_ROW_BYTES];
        q.copy_from_slice(&self.q.bytes()[row * ENGRAM_ROW_BYTES..(row + 1) * ENGRAM_ROW_BYTES]);
        let scale_at = row * self.scale_bytes_per_row();
        let width = self.scale_bytes_per_row();
        let scale = scale_from_bytes(&self.scale.bytes()[scale_at..scale_at + width], self.scale_is_f32);
        if self.rows <= 4096 {
            self.q.advise(row * ENGRAM_ROW_BYTES, ENGRAM_ROW_BYTES, libc::MADV_DONTNEED);
            self.scale.advise(scale_at, self.scale_bytes_per_row(), libc::MADV_DONTNEED);
        }
        self.advice.dontneed.fetch_add(2, Ordering::Relaxed);
        Ok(RawRow { q, scale })
    }

    fn scale_bits(&self, row: usize) -> Result<u16, String> {
        if row >= self.rows {
            return Err(format!("Engram row {row} is outside a table of {}", self.rows));
        }
        if self.rows <= 4096 {
            self.scale.advise(row * self.scale_bytes_per_row(), self.scale_bytes_per_row(), libc::MADV_WILLNEED);
        }
        self.advice.willneed.fetch_add(1, Ordering::Relaxed);
        let width = self.scale_bytes_per_row();
        let at = row * width;
        let scale = scale_from_bytes(&self.scale.bytes()[at..at + width], self.scale_is_f32);
        if self.rows <= 4096 {
            self.scale.advise(at, width, libc::MADV_DONTNEED);
        }
        self.advice.dontneed.fetch_add(1, Ordering::Relaxed);
        Ok(scale)
    }
}

/// One Engram table served by positional reads on its shard's shared, read-only `File`.
pub struct PreadTable {
    file: Arc<File>,
    q_offset: u64,
    scale_offset: u64,
    rows: usize,
    scale_is_f32: bool,
}

impl PreadTable {
    pub fn open(
        file: Arc<File>,
        path: &Path,
        q: TensorLoc,
        scale: TensorLoc,
        rows: usize,
        scale_is_f32: bool,
    ) -> Result<Self, String> {
        check_extents(&q, &scale, rows, scale_is_f32)?;
        let len = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
        for loc in [&q, &scale] {
            if loc.offset.checked_add(loc.bytes as u64).is_none_or(|end| end > len) {
                return Err(format!("{}: tensor extent {}/{} B exceeds file size {len}", path.display(), loc.offset, loc.bytes));
            }
        }
        advise_random(&file);
        Ok(Self { file, q_offset: q.offset, scale_offset: scale.offset, rows, scale_is_f32 })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    fn check_row(&self, row: usize) -> Result<(), String> {
        if row >= self.rows {
            return Err(format!("Engram row {row} is outside a table of {}", self.rows));
        }
        Ok(())
    }

    fn read_at(&self, buf: &mut [u8], offset: u64) -> Result<(), String> {
        self.file.read_exact_at(buf, offset).map_err(|e| format!("Engram pread at {offset}: {e}"))
    }
}

impl RowSource for PreadTable {
    fn raw_row(&self, row: usize) -> Result<RawRow, String> {
        self.check_row(row)?;
        let mut q = [0u8; ENGRAM_ROW_BYTES];
        self.read_at(&mut q, self.q_offset + (row * ENGRAM_ROW_BYTES) as u64)?;
        Ok(RawRow { q, scale: self.scale_bits(row)? })
    }

    fn scale_bits(&self, row: usize) -> Result<u16, String> {
        self.check_row(row)?;
        let width = scale_width(self.scale_is_f32);
        let mut buf = [0u8; 4];
        self.read_at(&mut buf[..width], self.scale_offset + (row * width) as u64)?;
        Ok(scale_from_bytes(&buf[..width], self.scale_is_f32))
    }

    /// Two sequential sweeps over the ascending row list: all distinct `q` rows in one pass (contiguous runs coalesced
    /// into one `pread`), then all scales in one pass. No per-row ping-pong between the two distant file offsets.
    fn raw_rows_sorted(&self, rows: &[usize]) -> Result<Vec<RawRow>, String> {
        for &row in rows {
            self.check_row(row)?;
        }
        let mut out = vec![RawRow::default(); rows.len()];
        // Sweep 1: FP8 q rows.
        let mut i = 0;
        while i < rows.len() {
            let start = i;
            let first = rows[i];
            let mut end = i + 1;
            while end < rows.len() && rows[end] == rows[end - 1] + 1 {
                end += 1;
            }
            let n = end - start;
            let mut buf = vec![0u8; n * ENGRAM_ROW_BYTES];
            self.read_at(&mut buf, self.q_offset + (first * ENGRAM_ROW_BYTES) as u64)?;
            for k in 0..n {
                out[start + k].q.copy_from_slice(&buf[k * ENGRAM_ROW_BYTES..(k + 1) * ENGRAM_ROW_BYTES]);
            }
            i = end;
        }
        // Sweep 2: scales (F32 or BF16), likewise ascending with contiguous runs coalesced.
        let width = scale_width(self.scale_is_f32);
        let mut i = 0;
        while i < rows.len() {
            let start = i;
            let first = rows[i];
            let mut end = i + 1;
            while end < rows.len() && rows[end] == rows[end - 1] + 1 {
                end += 1;
            }
            let n = end - start;
            let mut buf = vec![0u8; n * width];
            self.read_at(&mut buf, self.scale_offset + (first * width) as u64)?;
            for k in 0..n {
                out[start + k].scale = scale_from_bytes(&buf[k * width..(k + 1) * width], self.scale_is_f32);
            }
            i = end;
        }
        Ok(out)
    }
}

/// Random row reads must not trigger read-ahead, as `MADV_RANDOM` does for the mapping. A hint only, so errors are ignored.
#[cfg(target_os = "linux")]
fn advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor stays open for the call, and posix_fadvise only sets a hint.
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
    }
}

#[cfg(target_os = "macos")]
fn advise_random(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor stays open for the call, and F_RDAHEAD only toggles a hint.
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn advise_random(_file: &File) {}

// -------------------------------------------------------------------------- persistent read pool

/// One row lookup. `cached` carries the cache's copy of the whole row (FP8 bytes and scale), so a hit reads nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub row: usize,
    pub cached: Option<RawRow>,
}

/// One table's dequantised rows plus the rows read from disk, for the cache. `fresh` holds positions within the table.
pub struct TableOut {
    pub bf16: Vec<u16>,
    pub fresh: Vec<(usize, RawRow)>,
}

struct ChunkOut {
    bf16: Vec<u16>,
    fresh: Vec<(usize, RawRow)>,
}

struct Job {
    src: Arc<dyn RowSource>,
    start: usize,
    items: Vec<Item>,
    reply: mpsc::Sender<(usize, Result<ChunkOut, String>)>,
}

/// One table's submitted lookups. `wait` collects only this table's chunks.
pub struct Ticket {
    rx: mpsc::Receiver<(usize, Result<ChunkOut, String>)>,
    chunks: usize,
    len: usize,
}

impl Ticket {
    pub fn wait(self) -> Result<TableOut, String> {
        let mut bf16 = vec![0u16; self.len * ENGRAM_ROW_BYTES];
        let mut fresh = Vec::new();
        for _ in 0..self.chunks {
            let (start, result) = self.rx.recv().map_err(|_| "Engram read pool dropped a reply".to_string())?;
            let out = result?;
            let at = start * ENGRAM_ROW_BYTES;
            bf16[at..at + out.bf16.len()].copy_from_slice(&out.bf16);
            fresh.extend(out.fresh);
        }
        fresh.sort_unstable_by_key(|&(pos, _)| pos);
        Ok(TableOut { bf16, fresh })
    }
}

fn read_chunk(src: &dyn RowSource, start: usize, items: &[Item]) -> Result<ChunkOut, String> {
    let mut bf16 = Vec::with_capacity(items.len() * ENGRAM_ROW_BYTES);
    let mut fresh = Vec::new();
    // Collect the missing row IDs, then sort ascending and deduplicate: repeated n-grams inside one chunk cost one read
    // instead of one per token, and the disk sees ascending offsets instead of random ping-pong. Output stays in exact
    // original token order below.
    let mut misses: Vec<usize> = items.iter().filter(|it| it.cached.is_none()).map(|it| it.row).collect();
    misses.sort_unstable();
    misses.dedup();
    let fetched = if misses.is_empty() { Vec::new() } else { src.raw_rows_sorted(&misses)? };
    for (i, item) in items.iter().enumerate() {
        let raw = match item.cached {
            Some(raw) => raw,
            None => {
                let at = misses
                    .binary_search(&item.row)
                    .map_err(|_| format!("Engram row {} missing from its read batch", item.row))?;
                let raw = fetched[at];
                fresh.push((start + i, raw));
                raw
            }
        };
        bf16.extend_from_slice(&dequant_row(raw));
    }
    Ok(ChunkOut { bf16, fresh })
}

fn serve(rx: mpsc::Receiver<Job>, liveness: Arc<AtomicUsize>, queued: Arc<AtomicUsize>, ready: mpsc::Sender<()>) {
    liveness.fetch_add(1, Ordering::SeqCst);
    let _ = ready.send(());
    drop(ready);
    while let Ok(job) = rx.recv() {
        let Job { src, start, items, reply } = job;
        let result = read_chunk(src.as_ref(), start, &items);
        queued.fetch_sub(1, Ordering::SeqCst);
        let _ = reply.send((start, result));
    }
    liveness.fetch_sub(1, Ordering::SeqCst);
}

/// `threads` workers, started once and kept for the store's life. Each worker has its own FIFO, so a table submitted
/// earlier is always ahead of a later table on every worker they share. Chunks are dealt across workers in rotation.
pub struct ReadPool {
    senders: Vec<mpsc::Sender<Job>>,
    joins: Vec<JoinHandle<()>>,
    cursor: AtomicUsize,
    queued: Arc<AtomicUsize>,
    liveness: Arc<AtomicUsize>,
}

impl ReadPool {
    pub fn new(threads: usize) -> Result<Self, String> {
        let threads = threads.max(1);
        let liveness = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(AtomicUsize::new(0));
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let mut senders = Vec::with_capacity(threads);
        let mut joins = Vec::with_capacity(threads);
        for id in 0..threads {
            let (tx, rx) = mpsc::channel::<Job>();
            let (live, depth, ready) = (Arc::clone(&liveness), Arc::clone(&queued), ready_tx.clone());
            let join = std::thread::Builder::new()
                .name(format!("hy4-engram-pread-{id}"))
                .spawn(move || serve(rx, live, depth, ready))
                .map_err(|e| format!("spawn Engram read worker {id}: {e}"))?;
            senders.push(tx);
            joins.push(join);
        }
        drop(ready_tx);
        for _ in 0..threads {
            ready_rx.recv().map_err(|_| "an Engram read worker exited before it was ready".to_string())?;
        }
        Ok(Self { senders, joins, cursor: AtomicUsize::new(0), queued, liveness })
    }

    pub fn threads(&self) -> usize {
        self.senders.len()
    }

    pub fn worker_liveness(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.liveness)
    }

    pub fn queue_depth(&self) -> usize {
        self.queued.load(Ordering::SeqCst)
    }

    /// Queues one table's lookups and returns without waiting. Never spawns a thread.
    pub fn submit(&self, src: Arc<dyn RowSource>, items: Vec<Item>) -> Result<Ticket, String> {
        let len = items.len();
        let (reply, rx) = mpsc::channel();
        if len == 0 {
            return Ok(Ticket { rx, chunks: 0, len });
        }
        let workers = self.senders.len();
        let chunk = len.div_ceil(workers);
        let chunks = len.div_ceil(chunk);
        let base = self.cursor.fetch_add(chunks, Ordering::Relaxed) % workers;
        let mut rest = items.into_iter();
        for c in 0..chunks {
            let slice: Vec<Item> = rest.by_ref().take(chunk).collect();
            let job = Job { src: Arc::clone(&src), start: c * chunk, items: slice, reply: reply.clone() };
            self.queued.fetch_add(1, Ordering::SeqCst);
            if self.senders[(base + c) % workers].send(job).is_err() {
                self.queued.fetch_sub(1, Ordering::SeqCst);
                return Err("Engram read worker is gone".into());
            }
        }
        Ok(Ticket { rx, chunks, len })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        // Disconnecting each FIFO lets its worker drain queued chunks, then exit.
        self.senders.clear();
        for join in self.joins.drain(..) {
            let _ = join.join();
        }
    }
}

// -------------------------------------------------------------------------- four tables and staged admission

/// One table's submitted lookups, waiting to be joined. `slot` names the table, and so the cache its rows go into.
struct Pending {
    slot: usize,
    rows: Vec<usize>,
    ticket: Ticket,
}

impl Pending {
    fn finish(self, caches: &[RowCache]) -> Result<Vec<u16>, String> {
        let out = self.ticket.wait()?;
        caches[self.slot].insert_fresh(&self.rows, &out.fresh)?;
        Ok(out.bf16)
    }
}

/// One Engram sidecar table resident in GPU HBM (F8_E4M3 rows + BF16/F32 scales).
pub struct GpuEngramTable {
    pub q: gb_cuda::rt::DevBuf,
    pub scale: gb_cuda::rt::DevBuf,
    pub scale_is_f32: bool,
}
// Safety: GpuEngramTable holds immutable read-only device buffers initialized once at load.
unsafe impl Send for GpuEngramTable {}
unsafe impl Sync for GpuEngramTable {}

pub struct EngramStore {
    tables: Vec<Arc<dyn RowSource>>,
    pool: ReadPool,
    /// One cache per table slot, each with its own share of the budget and its own locks.
    caches: Arc<Vec<RowCache>>,
    transport: Transport,
    shard_handles: usize,
    /// Optional GPU-resident copies of all 4 Engram sidecar tables (populated on high-VRAM discrete GPUs like B300).
    gpu_tables: OnceLock<Vec<GpuEngramTable>>,
}

impl EngramStore {
    pub fn open(dir: &Path, config: &super::config::EngramConfig) -> Result<Self, String> {
        Self::open_with_rows(dir, config.table_rows, engram_cache_bytes())
    }

    /// Production open: the transport and pool size are the defaults, and `cache_budget` is the
    /// RAM budget in bytes (`engram_cache_bytes()` in production).
    pub fn open_with_rows(dir: &Path, rows: [usize; 4], cache_budget: usize) -> Result<Self, String> {
        Self::open_with(dir, rows, cache_budget, engram_transport(), engram_threads())
    }

    /// Explicit open. Shard 1 holds layers 1 and 11 and shard 2 holds 21 and 31; each shard gets one read-only handle.
    pub fn open_with(
        dir: &Path,
        rows: [usize; 4],
        cache_budget: usize,
        transport: Transport,
        threads: usize,
    ) -> Result<Self, String> {
        let mut tables: Vec<Arc<dyn RowSource>> = Vec::with_capacity(4);
        let mut handles: HashMap<PathBuf, Arc<File>> = HashMap::new();
        for slot in 0..4 {
            let shard = if slot < 2 { 1 } else { 2 };
            let layer = ENGRAM_LAYERS[slot];
            let path = dir.join(format!("engram-0000{shard}-of-00002.safetensors"));
            match transport {
                Transport::Mmap => tables.push(Arc::new(MmapTable::from_safetensors(&path, layer, rows[slot])?)),
                Transport::Pread => {
                    let (q, scale, scale_is_f32) = sidecar_locs(&path, layer, rows[slot])?;
                    let file = match handles.get(&path) {
                        Some(file) => Arc::clone(file),
                        None => {
                            let file = Arc::new(File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?);
                            handles.insert(path.clone(), Arc::clone(&file));
                            file
                        }
                    };
                    tables.push(Arc::new(PreadTable::open(file, &path, q, scale, rows[slot], scale_is_f32)?));
                }
            }
        }
        let shard_handles = if transport == Transport::Pread { handles.len() } else { 0 };
        // Table `t` gets its weight of the budget, and that share is split across the table's shards.
        let caches: Vec<RowCache> = ENGRAM_CACHE_WEIGHTS.iter().map(|&w| RowCache::with_budget(cache_budget / 100 * w)).collect();
        Ok(Self {
            tables,
            pool: ReadPool::new(threads)?,
            caches: Arc::new(caches),
            transport,
            shard_handles,
            gpu_tables: OnceLock::new(),
        })
    }

    /// Whether all 4 Engram tables are resident in GPU HBM.
    pub fn has_gpu(&self) -> bool {
        self.gpu_tables.get().is_some()
    }

    /// The GPU-resident table for slot `0..4`, if loaded.
    pub fn gpu_table(&self, slot: usize) -> Option<&GpuEngramTable> {
        self.gpu_tables.get().and_then(|v| v.get(slot))
    }

    /// Loads all 4 Engram sidecar tables into GPU HBM via the pinned parallel loader when VRAM permits.
    /// Controlled by `REXL3_ENGRAM_GPU` (`auto` default: enabled on discrete GPUs with >= table_bytes + 32 GiB free;
    /// `1`/`on`/`true` forces on with 8 GiB margin; `0`/`off`/`false` disables).
    pub fn try_load_gpu(&self, dir: &Path, rows: [usize; 4]) -> Result<bool, String> {
        if self.gpu_tables.get().is_some() {
            return Ok(true);
        }
        let env = std::env::var("REXL3_ENGRAM_GPU").ok();
        let mode = env.as_deref().map(str::trim).unwrap_or("auto").to_ascii_lowercase();
        let force_on = matches!(mode.as_str(), "1" | "on" | "true" | "yes");
        let force_off = matches!(mode.as_str(), "0" | "off" | "false" | "no");
        if force_off {
            return Ok(false);
        }
        if !force_on && gb_cuda::rt::device_is_integrated() {
            return Ok(false);
        }
        let mut locs = Vec::with_capacity(4);
        let mut total_bytes: usize = 0;
        for slot in 0..4 {
            let shard = if slot < 2 { 1 } else { 2 };
            let layer = ENGRAM_LAYERS[slot];
            let path = dir.join(format!("engram-0000{shard}-of-00002.safetensors"));
            let (q, scale, scale_is_f32) = sidecar_locs(&path, layer, rows[slot])?;
            total_bytes = total_bytes.saturating_add(q.bytes).saturating_add(scale.bytes);
            locs.push((q, scale, scale_is_f32));
        }
        let margin: usize = if force_on { 8usize << 30 } else { 32usize << 30 };
        let Ok((free_vram, _)) = gb_cuda::rt::mem_info() else {
            return Ok(false);
        };
        if free_vram < total_bytes.saturating_add(margin) {
            eprintln!(
                "hy4 engram gpu: skipped (need {:.2} GiB + {:.0} GiB margin, free {:.2} GiB)",
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                margin as f64 / (1024.0 * 1024.0 * 1024.0),
                free_vram as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            return Ok(false);
        }
        let arena = gb_cuda::arena::Arena::new(64 << 20);
        let mut loader = gb_cuda::loader::Loader::new();
        let mut gpu_tables = Vec::with_capacity(4);
        for (q_loc, s_loc, scale_is_f32) in locs {
            let q_buf = arena.alloc(q_loc.bytes).map_err(|e| format!("engram gpu alloc q: {e}"))?;
            let s_buf = arena.alloc(s_loc.bytes).map_err(|e| format!("engram gpu alloc scale: {e}"))?;
            let q_fid = loader.file(&q_loc.path);
            let s_fid = loader.file(&s_loc.path);
            loader
                .copy_file(&q_buf, q_fid, q_loc.offset, q_loc.bytes, gb_cuda::loader::Xform::None)
                .map_err(|e| format!("engram gpu queue q: {e}"))?;
            loader
                .copy_file(&s_buf, s_fid, s_loc.offset, s_loc.bytes, gb_cuda::loader::Xform::None)
                .map_err(|e| format!("engram gpu queue scale: {e}"))?;
            gpu_tables.push(GpuEngramTable { q: q_buf, scale: s_buf, scale_is_f32 });
        }
        let rep = loader.run(&gb_cuda::loader::Options::from_env()).map_err(|e| format!("engram gpu loader: {e}"))?;
        let gib = rep.bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let gbps = if rep.seconds > 0.0 { (rep.bytes as f64 / 1e9) / rep.seconds } else { 0.0 };
        eprintln!(
            "rexl3 event=hy4_engram_gpu resident=true gib={:.2} load_s={:.2} gbps={:.1} workers={}",
            gib, rep.seconds, gbps, rep.workers
        );
        let _ = self.gpu_tables.set(gpu_tables);
        Ok(true)
    }

    pub fn transport(&self) -> Transport {
        self.transport
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Read-only file handles held by the pread transport: one per sidecar shard. Zero for mmap.
    pub fn shard_handles(&self) -> usize {
        self.shard_handles
    }

    /// Rows the cache holds across all four tables.
    pub fn cache_capacity(&self) -> usize {
        self.caches.iter().map(RowCache::capacity).sum()
    }

    /// RAM the cache owns across all four tables: never more than the cache budget.
    pub fn cache_owned_bytes(&self) -> usize {
        self.caches.iter().map(RowCache::owned_bytes).sum()
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.caches.iter().map(RowCache::stats).fold(CacheStats::default(), add_stats)
    }

    pub fn worker_liveness(&self) -> Arc<AtomicUsize> {
        self.pool.worker_liveness()
    }

    pub fn queue_depth(&self) -> usize {
        self.pool.queue_depth()
    }

    fn submit_table(&self, slot: usize, rows: Vec<usize>) -> Result<Pending, String> {
        let table = self.tables.get(slot).ok_or_else(|| format!("no Engram table slot {slot}"))?;
        let cache = self.caches.get(slot).ok_or_else(|| format!("no Engram cache for slot {slot}"))?;
        let items = cache.lookup(&rows)?;
        let ticket = self.pool.submit(Arc::clone(table), items)?;
        Ok(Pending { slot, rows, ticket })
    }

    /// Queues all four tables on the shared pool, L01 first, and returns without waiting. Join each table at its layer.
    pub fn start_staged_prefetch(&self, rows: Vec<Vec<usize>>) -> Result<StagedPrefetch, String> {
        if rows.len() != self.tables.len() {
            return Err(format!("prefetch has {} row lists, expected {}", rows.len(), self.tables.len()));
        }
        let mut pending = Vec::with_capacity(rows.len());
        for (slot, list) in rows.into_iter().enumerate() {
            pending.push(Some(self.submit_table(slot, list)?));
        }
        Ok(StagedPrefetch { caches: Arc::clone(&self.caches), pending })
    }

    /// Synchronous single-table gather for tests and diagnostics.
    pub fn gather(&self, table_slot: usize, rows: &[usize]) -> Result<Vec<u16>, String> {
        self.submit_table(table_slot, rows.to_vec())?.finish(&self.caches)
    }
}

/// The four tables of one admission in flight. Each slot joins at most once, at its own layer.
pub struct StagedPrefetch {
    caches: Arc<Vec<RowCache>>,
    pending: Vec<Option<Pending>>,
}

impl StagedPrefetch {
    /// Waits for this table alone and returns its dequantised bf16 rows: 96 per lookup, in input order.
    pub fn join_table(&mut self, slot: usize) -> Result<Vec<u16>, String> {
        let pending = self
            .pending
            .get_mut(slot)
            .ok_or_else(|| format!("no Engram table slot {slot}"))?
            .take()
            .ok_or_else(|| format!("Engram table slot {slot} was already joined"))?;
        pending.finish(&self.caches)
    }

    pub fn unjoined(&self) -> usize {
        self.pending.iter().filter(|p| p.is_some()).count()
    }

    /// Whether this admission queued exactly `rows` table by table: every table still unjoined and its row list equal.
    pub fn matches(&self, rows: &[Vec<usize>]) -> bool {
        self.pending.len() == rows.len() && self.pending.iter().zip(rows).all(|(p, r)| p.as_ref().is_some_and(|p| p.rows == *r))
    }
}

/// PCG64 draws from the pinned checkpoint recipe (`numpy.default_rng(10007 * layer)`).
pub const NGRAM_MULTIPLIERS: [[i64; 3]; 4] = [
    [62_742_304_940_187, 30_423_196_829_293, 18_572_685_455_693],
    [14_914_883_044_181, 34_286_046_113_571, 64_984_968_118_255],
    [55_936_119_470_901, 16_503_611_365_097, 42_923_563_806_405],
    [22_327_550_282_255, 12_835_476_264_597, 17_227_194_522_967],
];

/// The checkpoint's compressed-id rolling hash. Each returned list is
/// 2-gram heads 0..8 followed by 3-gram heads 0..8.
pub fn ngram_rows(
    config: &super::config::EngramConfig,
    table_slot: usize,
    lookup: &[i32],
    tokens: &[u32],
) -> Result<Vec<usize>, String> {
    let primes = config.head_vocab_sizes.get(table_slot).ok_or("invalid Engram table slot")?;
    let mut offset = 0usize;
    let mut out = Vec::with_capacity(16);
    for order in 0..2 {
        let mut rolling = 0i64;
        for lookback in 0..=order + 1 {
            let compressed = if lookback >= tokens.len() {
                config.pad_id as i64
            } else {
                let token = tokens[tokens.len() - 1 - lookback];
                *lookup.get(token as usize).ok_or_else(|| format!("token {token} is outside the Engram lookup"))? as i64
            };
            rolling ^= compressed.wrapping_mul(NGRAM_MULTIPLIERS[table_slot][lookback]);
        }
        for head in 0..8 {
            let prime = primes[order * 8 + head];
            if prime == 0 {
                return Err("an Engram prime is zero".into());
            }
            let rem = rolling.rem_euclid(prime as i64) as usize;
            let row = offset + rem;
            out.push(row);
            offset += prime;
        }
    }
    Ok(out)
}

/// Tail-only variant of [`ngram_rows`] that reads from `history` + `new_tokens`
/// without cloning the full history. Only the last up to 3 tokens of the
/// concatenated prefix matter, so we gather just those.
pub fn ngram_rows_tail(
    config: &super::config::EngramConfig,
    table_slot: usize,
    lookup: &[i32],
    history: &[u32],
    new_tokens: &[u32],
    j: usize,
) -> Result<Vec<usize>, String> {
    let at = history.len() + j + 1;
    let take = at.min(3);
    let mut tail = Vec::with_capacity(take);
    for i in 0..take {
        let idx = at - take + i;
        let tok = if idx < history.len() { history[idx] } else { new_tokens[idx - history.len()] };
        tail.push(tok);
    }
    ngram_rows(config, table_slot, lookup, &tail)
}

/// Ngram rows for `next[j]` given the full token sequence `history ++ prev ++ next`, without concatenating:
/// the same as [`ngram_rows_tail`] run on the next chunk after `prev` is committed to `history`.
pub fn ngram_rows_from_parts(
    config: &super::config::EngramConfig,
    table_slot: usize,
    lookup: &[i32],
    history: &[u32],
    prev: &[u32],
    next: &[u32],
    j: usize,
) -> Result<Vec<usize>, String> {
    let before_next = history.len() + prev.len();
    let at = before_next + j + 1;
    let take = at.min(3);
    let mut tail = Vec::with_capacity(take);
    for i in 0..take {
        let idx = at - take + i;
        let tok = if idx < history.len() {
            history[idx]
        } else if idx < before_next {
            prev[idx - history.len()]
        } else {
            next[idx - before_next]
        };
        tail.push(tok);
    }
    ngram_rows(config, table_slot, lookup, &tail)
}
pub fn normalise_engram_bf16(rows: &[u16], gammas: &[[f32; 96]; 16]) -> Vec<u16> {
    let mut out = vec![0u16; rows.len()];
    for (chunk_idx, row) in rows.chunks_exact(96).enumerate() {
        let head = chunk_idx % 16;
        let ms = row
            .iter()
            .map(|&v| {
                let x = bf16_to_f32(v);
                x * x
            })
            .sum::<f32>()
            / 96.0;
        let rstd = (ms + 1.1920929e-7).sqrt().recip();
        for j in 0..96 {
            let x = bf16_to_f32(row[j]) * rstd * gammas[head % 16][j];
            out[chunk_idx * 96 + j] = gb_exl3::f16::f64_to_f16(x as f64);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Condvar;
    use std::time::Duration;

    /// splitmix64: deterministic fixture bytes and lookups, no RNG crate.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    struct TableSpec {
        layer: usize,
        rows: usize,
        /// `true`: `engram_q` plus F32 `engram_scale`. `false`: `multi_head_embedding` plus BF16 `scale_bf16`.
        real: bool,
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hy4-engram-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Writes a safetensors sidecar with an unrelated leading tensor, so every engram extent sits at a non-zero offset.
    fn write_sidecar(path: &Path, lead: usize, specs: &[TableSpec], rng: &mut Rng) {
        let mut payload: Vec<u8> = (0..lead).map(|_| rng.next() as u8).collect();
        let mut header = serde_json::Map::new();
        if lead > 0 {
            header.insert(
                "model.embed_tokens.weight".into(),
                serde_json::json!({"dtype": "U8", "shape": [lead], "data_offsets": [0, lead]}),
            );
        }
        for spec in specs {
            let base = format!("model.layers.{}.engram_layer", spec.layer);
            let (q_name, s_name) = if spec.real {
                (format!("{base}.engram_q"), format!("{base}.engram_scale"))
            } else {
                let w = format!("{base}.multi_head_embedding.embedding.weight");
                (w.clone(), format!("{w}.scale_bf16"))
            };
            let q_start = payload.len();
            for _ in 0..spec.rows * ENGRAM_ROW_BYTES {
                // Finite E4M3 codes with a random sign bit.
                let b = rng.next() as u8;
                payload.push((b & 0x80) | (b % 0x78));
            }
            let q_meta = serde_json::json!({
                "dtype": "F8_E4M3", "shape": [spec.rows, ENGRAM_ROW_BYTES], "data_offsets": [q_start, payload.len()]
            });
            header.insert(q_name, q_meta);
            let s_start = payload.len();
            for _ in 0..spec.rows {
                let x = 0.25 + (rng.next() % 4096) as f32 / 1024.0;
                if spec.real {
                    payload.extend_from_slice(&x.to_bits().to_le_bytes());
                } else {
                    payload.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
                }
            }
            let (dtype, shape) =
                if spec.real { ("F32", serde_json::json!([spec.rows])) } else { ("BF16", serde_json::json!([spec.rows, 1])) };
            header.insert(s_name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [s_start, payload.len()]}));
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&payload).unwrap();
    }

    /// The production split: shard 1 holds layers 1 and 11, shard 2 holds 21 and 31. Naming mixes real and multi-head layouts.
    fn write_engram_dir(dir: &Path, rows: usize, seed: u64) {
        let mut rng = Rng(seed);
        write_sidecar(
            &dir.join("engram-00001-of-00002.safetensors"),
            24,
            &[TableSpec { layer: 1, rows, real: true }, TableSpec { layer: 11, rows, real: false }],
            &mut rng,
        );
        write_sidecar(
            &dir.join("engram-00002-of-00002.safetensors"),
            40,
            &[TableSpec { layer: 21, rows, real: false }, TableSpec { layer: 31, rows, real: true }],
            &mut rng,
        );
    }

    /// Lookups in the forward's shape: 16 per token per table. Rows 0 and `rows - 1` lead each list, and every third
    /// lookup comes from a 64-row hot set, so warm passes hit the cache and read nothing.
    fn lookups(tokens: usize, rows: usize, rng: &mut Rng) -> Vec<Vec<usize>> {
        (0..4)
            .map(|_| {
                (0..tokens * 16)
                    .map(|k| match k {
                        0 => 0,
                        1 => rows - 1,
                        _ if k % 3 == 0 => (rng.next() % 64) as usize,
                        _ => (rng.next() % rows as u64) as usize,
                    })
                    .collect()
            })
            .collect()
    }

    fn mmap_tables(dir: &Path, rows: usize) -> Vec<MmapTable> {
        [(1usize, "00001"), (11, "00001"), (21, "00002"), (31, "00002")]
            .iter()
            .map(|&(layer, shard)| {
                MmapTable::from_safetensors(&dir.join(format!("engram-{shard}-of-00002.safetensors")), layer, rows).unwrap()
            })
            .collect()
    }

    /// Sequential mmap reads, one table at a time: no pool, no cache.
    fn reference(dir: &Path, rows: usize, lists: &[Vec<usize>]) -> Vec<Vec<u16>> {
        mmap_tables(dir, rows).iter().zip(lists).map(|(t, l)| t.gather_bf16_uncached(l).unwrap()).collect()
    }

    fn pread_tables(dir: &Path, rows: usize) -> Vec<PreadTable> {
        [(1usize, "00001"), (11, "00001"), (21, "00002"), (31, "00002")]
            .iter()
            .map(|&(layer, shard)| {
                let path = dir.join(format!("engram-{shard}-of-00002.safetensors"));
                let (q, scale, f32s) = sidecar_locs(&path, layer, rows).unwrap();
                let file = Arc::new(File::open(&path).unwrap());
                PreadTable::open(file, &path, q, scale, rows, f32s).unwrap()
            })
            .collect()
    }

    fn assert_bits_equal(label: &str, got: &[u16], want: &[u16]) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!("{label}: first differing bf16 at {i}: got {:#06x}, want {:#06x}", got[i], want[i]);
        }
    }

    fn plain_items(rows: &[usize]) -> Vec<Item> {
        rows.iter().map(|&row| Item { row, cached: None }).collect()
    }

    #[test]
    fn transport_and_pool_size_default_to_pread_and_16_threads() {
        assert_eq!(transport_from_env(None), Transport::Pread);
        assert_eq!(transport_from_env(Some("1")), Transport::Pread);
        assert_eq!(transport_from_env(Some(" OFF ")), Transport::Mmap);
        assert_eq!(transport_from_env(Some("0")), Transport::Mmap);
        assert_eq!(transport_from_env(Some("false")), Transport::Mmap);
        assert_eq!(threads_from_env(None), DEFAULT_ENGRAM_THREADS);
        assert_eq!(DEFAULT_ENGRAM_THREADS, 16);
        assert_eq!(threads_from_env(Some("8")), 8);
        assert_eq!(threads_from_env(Some("0")), DEFAULT_ENGRAM_THREADS);
        assert_eq!(threads_from_env(Some("lots")), DEFAULT_ENGRAM_THREADS);
        assert_eq!(threads_from_env(Some("100000")), MAX_ENGRAM_THREADS);
    }

    #[test]
    fn pread_raw_rows_equal_mmap_rows_for_every_row_of_every_table() {
        let dir = scratch_dir("raw-rows");
        const ROWS: usize = 2048;
        write_engram_dir(&dir, ROWS, 0xA11C_E000);
        let mmap = mmap_tables(&dir, ROWS);
        let pread = pread_tables(&dir, ROWS);
        for slot in 0..4 {
            for row in 0..ROWS {
                assert_eq!(pread[slot].raw_row(row).unwrap(), mmap[slot].raw_row(row).unwrap(), "slot {slot} row {row}");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pread_pool_gather_is_bit_identical_to_mmap_for_rows_1_6_64_512_across_shards() {
        let dir = scratch_dir("bitexact");
        const ROWS: usize = 2048;
        write_engram_dir(&dir, ROWS, 0xB17_E8AC7);
        let mut rng = Rng(7);
        for budget in [0usize, 1 << 20, 64 << 20] {
            for tokens in [1usize, 6, 64, 512] {
                let lists = lookups(tokens, ROWS, &mut rng);
                let want = reference(&dir, ROWS, &lists);
                for transport in [Transport::Pread, Transport::Mmap] {
                    let store = EngramStore::open_with(&dir, [ROWS; 4], budget, transport, DEFAULT_ENGRAM_THREADS).unwrap();
                    // The cold pass joins in layer order. The warm pass joins in a shuffled order.
                    for (pass, order) in [("cold", [0usize, 1, 2, 3]), ("warm", [3, 1, 0, 2])] {
                        let mut pre = store.start_staged_prefetch(lists.clone()).unwrap();
                        for slot in order {
                            let got = pre.join_table(slot).unwrap();
                            let label = format!("{transport:?} budget={budget} tokens={tokens} {pass} slot={slot}");
                            assert_bits_equal(&label, &got, &want[slot]);
                        }
                        assert_eq!(pre.unjoined(), 0);
                    }
                    if budget > 0 {
                        assert!(store.cache_stats().hits > 0, "warm pass must hit the cache");
                    } else {
                        assert_eq!(store.cache_stats().hits, 0, "a zero budget keeps no rows");
                    }
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A row source that can hold every read until released, to show one table's join never waits on another's reads.
    struct Gate {
        open: Mutex<bool>,
        cv: Condvar,
    }

    impl Gate {
        fn pass(&self) -> Result<(), String> {
            let guard = self.open.lock().unwrap();
            let (guard, _) = self.cv.wait_timeout_while(guard, Duration::from_secs(30), |open| !*open).unwrap();
            if *guard {
                Ok(())
            } else {
                Err("gate never opened".into())
            }
        }

        fn release(&self) {
            *self.open.lock().unwrap() = true;
            self.cv.notify_all();
        }
    }

    struct GatedRows {
        raw: Vec<RawRow>,
        gate: Option<Arc<Gate>>,
    }

    impl GatedRows {
        fn pass(&self) -> Result<(), String> {
            self.gate.as_ref().map_or(Ok(()), |gate| gate.pass())
        }
    }

    impl RowSource for GatedRows {
        fn raw_row(&self, row: usize) -> Result<RawRow, String> {
            self.pass()?;
            self.raw.get(row).copied().ok_or_else(|| format!("row {row} is outside the test table"))
        }

        fn scale_bits(&self, row: usize) -> Result<u16, String> {
            self.pass()?;
            self.raw.get(row).map(|r| r.scale).ok_or_else(|| format!("row {row} is outside the test table"))
        }
    }

    fn fixture_rows(seed: u8, gate: Option<Arc<Gate>>) -> GatedRows {
        let raw = (0..64u8).map(|i| RawRow { q: [seed ^ i; ENGRAM_ROW_BYTES], scale: 0x3f80 }).collect();
        GatedRows { raw, gate }
    }

    #[test]
    fn l01_ticket_completes_while_l11_reads_are_still_blocked() {
        let pool = ReadPool::new(DEFAULT_ENGRAM_THREADS).unwrap();
        let gate = Arc::new(Gate { open: Mutex::new(false), cv: Condvar::new() });
        // Staged order: L01, then the blocked L11, then L21 and L31. Submitting must not block.
        let l01 = pool.submit(Arc::new(fixture_rows(1, None)), plain_items(&(0..16).collect::<Vec<_>>())).unwrap();
        let l11 =
            pool.submit(Arc::new(fixture_rows(2, Some(Arc::clone(&gate)))), plain_items(&(0..16).collect::<Vec<_>>())).unwrap();
        let l21 = pool.submit(Arc::new(fixture_rows(3, None)), plain_items(&(0..16).collect::<Vec<_>>())).unwrap();
        let l31 = pool.submit(Arc::new(fixture_rows(4, None)), plain_items(&(0..16).collect::<Vec<_>>())).unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(l01.wait());
        });
        let l01_out = rx.recv_timeout(Duration::from_secs(10)).expect("L01 must not wait on the blocked L11 reads").unwrap();
        assert_eq!(l01_out.bf16.len(), 16 * ENGRAM_ROW_BYTES);
        assert_eq!(l01_out.fresh.len(), 16);
        gate.release();
        assert_eq!(l11.wait().unwrap().bf16.len(), 16 * ENGRAM_ROW_BYTES);
        l21.wait().unwrap();
        l31.wait().unwrap();
    }

    #[test]
    fn admissions_queue_onto_the_persistent_pool_without_spawning() {
        let pool = ReadPool::new(DEFAULT_ENGRAM_THREADS).unwrap();
        let live = pool.worker_liveness();
        assert_eq!(live.load(Ordering::SeqCst), DEFAULT_ENGRAM_THREADS);
        let src: Arc<dyn RowSource> = Arc::new(fixture_rows(9, None));
        for admission in 0..200usize {
            let rows: Vec<usize> = (0..16).map(|k| (admission * 16 + k) % 64).collect();
            let out = pool.submit(Arc::clone(&src), plain_items(&rows)).unwrap().wait().unwrap();
            assert_eq!(out.bf16.len(), 16 * ENGRAM_ROW_BYTES);
        }
        assert_eq!(pool.threads(), DEFAULT_ENGRAM_THREADS);
        assert_eq!(live.load(Ordering::SeqCst), DEFAULT_ENGRAM_THREADS);
        drop(pool);
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn pread_store_holds_one_read_only_handle_per_shard() {
        let dir = scratch_dir("handles");
        write_engram_dir(&dir, 64, 3);
        let pread = EngramStore::open_with(&dir, [64; 4], 1 << 20, Transport::Pread, 4).unwrap();
        assert_eq!((pread.transport(), pread.shard_handles(), pread.threads()), (Transport::Pread, 2, 4));
        let mmap = EngramStore::open_with(&dir, [64; 4], 1 << 20, Transport::Mmap, 4).unwrap();
        assert_eq!((mmap.transport(), mmap.shard_handles()), (Transport::Mmap, 0));
        drop((pread, mmap));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn concurrent_staged_prefetches_on_one_store_do_not_cross() {
        let dir = scratch_dir("concurrent");
        const ROWS: usize = 1024;
        write_engram_dir(&dir, ROWS, 0xC0C0);
        let store =
            Arc::new(EngramStore::open_with(&dir, [ROWS; 4], 64 << 20, Transport::Pread, DEFAULT_ENGRAM_THREADS).unwrap());
        let mut rng = Rng(11);
        let lists_a = lookups(64, ROWS, &mut rng);
        let lists_b = lookups(6, ROWS, &mut rng);
        let want_a = reference(&dir, ROWS, &lists_a);
        let want_b = reference(&dir, ROWS, &lists_b);
        let (store_a, store_b) = (Arc::clone(&store), Arc::clone(&store));
        let a = std::thread::spawn(move || {
            let mut pre = store_a.start_staged_prefetch(lists_a).unwrap();
            (0..4).rev().map(|slot| (slot, pre.join_table(slot).unwrap())).collect::<Vec<_>>()
        });
        let b = std::thread::spawn(move || {
            let mut pre = store_b.start_staged_prefetch(lists_b).unwrap();
            (0..4).map(|slot| (slot, pre.join_table(slot).unwrap())).collect::<Vec<_>>()
        });
        for (slot, got) in a.join().unwrap() {
            assert_bits_equal(&format!("A slot {slot}"), &got, &want_a[slot]);
        }
        for (slot, got) in b.join().unwrap() {
            assert_bits_equal(&format!("B slot {slot}"), &got, &want_b[slot]);
        }
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mmap_pool_gather_is_bit_identical_cold_warm_and_concurrent_then_stops() {
        let dir = scratch_dir("mmap-pool");
        let mut rng = Rng(5);
        let path = dir.join("engram-test.safetensors");
        write_sidecar(&path, 0, &[TableSpec { layer: 1, rows: 64, real: false }], &mut rng);
        let table = Arc::new(MmapTable::from_safetensors(&path, 1, 64).unwrap());
        assert!(table.madvise_random());
        let ids: Vec<usize> = (0..48).map(|i| (i * 17) % 64).collect();
        let reversed: Vec<usize> = ids.iter().rev().copied().collect();
        let want_fwd = table.gather_bf16_uncached(&ids).unwrap();
        let want_rev = table.gather_bf16_uncached(&reversed).unwrap();
        let pool = Arc::new(ReadPool::new(3).unwrap());
        let live = pool.worker_liveness();
        let src: Arc<dyn RowSource> = table.clone();
        let gather = |pool: &ReadPool, src: &Arc<dyn RowSource>, ids: &[usize]| {
            pool.submit(Arc::clone(src), plain_items(ids)).unwrap().wait().unwrap().bf16
        };
        assert_eq!(gather(&pool, &src, &ids), want_fwd, "cold");
        assert_eq!(gather(&pool, &src, &ids), want_fwd, "warm");
        let joins: Vec<_> = [(ids.clone(), want_fwd.clone()), (reversed.clone(), want_rev.clone())]
            .into_iter()
            .map(|(ids, want)| {
                let (pool, src) = (Arc::clone(&pool), Arc::clone(&src));
                std::thread::spawn(move || assert_eq!(gather(&pool, &src, &ids), want))
            })
            .collect();
        for join in joins {
            join.join().unwrap();
        }
        assert!(table.advice_stats().willneed > 0 && table.advice_stats().dontneed > 0);
        assert_eq!(live.load(Ordering::SeqCst), 3);
        drop(src);
        drop(pool);
        assert_eq!(live.load(Ordering::SeqCst), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ngram_rows_tail_matches_full_prefix_across_positions() {
        let c = super::super::config::HyV4FlashConfig::from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/hy_v4_flash/testdata").as_path(),
        )
        .unwrap()
        .engram;
        let lookup: Vec<i32> = (0..120_832).map(|x| x % 100_000).collect();
        let history: Vec<u32> = (0..17).map(|x| (x * 37 + 5) as u32).collect();
        let new_tokens: Vec<u32> = (0..17).map(|x| (x * 71 + 11) as u32).collect();
        for j in 0..17usize {
            for table in 0..4usize {
                let mut sequence = history.clone();
                sequence.extend_from_slice(&new_tokens[..=j]);
                let at = history.len() + j + 1;
                let full = ngram_rows(&c, table, &lookup, &sequence[..at]).unwrap();
                let tail = ngram_rows_tail(&c, table, &lookup, &history, &new_tokens, j).unwrap();
                assert_eq!(tail, full, "table {table} j {j}");
            }
        }
        // also positions up to 32 with longer history
        let history2: Vec<u32> = (0..20).map(|x| (x * 13 + 2) as u32).collect();
        let new2: Vec<u32> = (0..12).map(|x| (x * 19 + 7) as u32).collect();
        for j in 0..12usize {
            for table in 0..4usize {
                let mut sequence = history2.clone();
                sequence.extend_from_slice(&new2[..=j]);
                let at = history2.len() + j + 1;
                let full = ngram_rows(&c, table, &lookup, &sequence[..at]).unwrap();
                let tail = ngram_rows_tail(&c, table, &lookup, &history2, &new2, j).unwrap();
                assert_eq!(tail, full, "table {table} j {j} (long)");
            }
        }
    }

    #[test]
    fn hash_uses_the_pinned_prime_tiling_and_pcq_multipliers() {
        let c = super::super::config::HyV4FlashConfig::from_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families/hy_v4_flash/testdata").as_path(),
        )
        .unwrap()
        .engram;
        let lookup: Vec<i32> = (0..120_832).map(|x| x % 100_000).collect();
        let rows = ngram_rows(&c, 0, &lookup, &[100, 200, 300]).unwrap();
        assert_eq!(rows.len(), 16);
        for (i, &row) in rows.iter().enumerate() {
            assert!(row < c.table_rows[0], "row {i} = {row}");
            let start: usize = c.head_vocab_sizes[0][..i].iter().sum();
            let end = start + c.head_vocab_sizes[0][i];
            assert!((start..end).contains(&row), "row {i} = {row}, bucket {start}..{end}");
        }
        let rolling = 300i64.wrapping_mul(NGRAM_MULTIPLIERS[0][0]) ^ 200i64.wrapping_mul(NGRAM_MULTIPLIERS[0][1]);
        assert_eq!(rows[0], rolling.rem_euclid(c.head_vocab_sizes[0][0] as i64) as usize);
        let normalised = normalise_engram_bf16(&vec![0x3f80; 16 * 96], &[[1.0; 96]; 16]);
        assert!(normalised.iter().all(|&x| x == 0x3c00));
    }

    #[test]
    fn packed_lru_budget_counts_ram_per_row_and_evicts_least_recently_used() {
        assert_eq!(ENGRAM_LRU_BUDGET, 2_147_483_648);
        assert_eq!(std::mem::size_of::<Entry>(), 120, "key, a 98 B row, and two links, padded to 8");
        assert_eq!(ENGRAM_CACHE_ROW_RAM_BYTES, 136);
        assert_eq!(ENGRAM_LRU_CAPACITY, 15_790_320);
        let mut cache = PackedLru::with_budget(3 * ENGRAM_CACHE_ROW_RAM_BYTES);
        assert_eq!(cache.capacity(), 3);
        let rows: Vec<RawRow> = (1..=3u8).map(raw_of).collect();
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(cache.get(i as u64 + 10), None);
            cache.insert(i as u64 + 10, *row);
        }
        assert_eq!(cache.get(10), Some(rows[0])); // 10 becomes MRU; 11 is LRU
        cache.insert(13, raw_of(9));
        assert_eq!(cache.get(11), None);
        assert_eq!(cache.get(10), Some(rows[0]));
        assert_eq!(cache.get(12), Some(rows[2]));
        assert_eq!(cache.len(), 3);
        assert_eq!((cache.stats().hits, cache.stats().misses, cache.stats().evictions), (3, 4, 1));
    }

    #[test]
    fn from_safetensors_supports_real_engram_q_and_f32_scale() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("hy4-engram-real-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engram-test.safetensors");
        let rows = 64usize;
        let q: Vec<u8> = (0..rows * ENGRAM_ROW_BYTES).map(|i| ((i * 13 + 7) % 0x70) as u8).collect();
        let scale: Vec<u8> = (0..rows).flat_map(|i| (1.0f32 + i as f32 * 0.01).to_le_bytes()).collect();
        let header = format!(
            "{{\"model.layers.1.engram_layer.engram_q\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{rows},96],\"data_offsets\":[0,{}]}},\"model.layers.1.engram_layer.engram_scale\":{{\"dtype\":\"F32\",\"shape\":[{rows}],\"data_offsets\":[{},{}]}}}}",
            q.len(),
            q.len(),
            q.len() + scale.len()
        );
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&q).unwrap();
        file.write_all(&scale).unwrap();
        drop(file);
        let table = MmapTable::from_safetensors(&path, 1, rows).unwrap();
        assert_eq!(table.rows(), rows);
        let _ = table.scale_bits(0).unwrap();
        let ids: Vec<usize> = (0..8).collect();
        let out = table.gather_bf16_uncached(&ids).unwrap();
        assert_eq!(out.len(), 8 * ENGRAM_ROW_BYTES);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn raw_of(seed: u8) -> RawRow {
        RawRow { q: [seed; ENGRAM_ROW_BYTES], scale: 0x3f80 + u16::from(seed) }
    }

    /// Serves rows derived from their index and counts every read, so a test can tell a cache hit from a miss.
    struct CountingRows {
        reads: AtomicUsize,
    }

    impl RowSource for CountingRows {
        fn raw_row(&self, row: usize) -> Result<RawRow, String> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            Ok(raw_of((row % 251) as u8))
        }

        fn scale_bits(&self, row: usize) -> Result<u16, String> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            Ok(0x3f80 + u16::from((row % 251) as u8))
        }
    }

    #[test]
    fn a_cache_hit_reads_nothing_and_a_miss_reads_the_whole_row_once() {
        let cache = RowCache::with_budget(1 << 20);
        let src = CountingRows { reads: AtomicUsize::new(0) };
        let rows: Vec<usize> = vec![1, 17, 33, 2, 18, 1];
        let items = cache.lookup(&rows).unwrap();
        assert!(items.iter().all(|i| i.cached.is_none()), "a cold cache misses every lookup");
        let cold = read_chunk(&src, 0, &items).unwrap();
        assert_eq!(
            src.reads.load(Ordering::SeqCst),
            5,
            "one read per DISTINCT missing row (row 1 appears twice): the FP8 row, scale included"
        );
        cache.insert_fresh(&rows, &cold.fresh).unwrap();
        let before = src.reads.load(Ordering::SeqCst);
        let items = cache.lookup(&rows).unwrap();
        assert!(items.iter().all(|i| i.cached.is_some()), "every row is cached after its fresh read");
        let warm = read_chunk(&src, 0, &items).unwrap();
        assert_eq!(src.reads.load(Ordering::SeqCst), before, "a hit costs no read, scale included");
        assert!(warm.fresh.is_empty());
        assert_eq!(warm.bf16, cold.bf16, "a hit returns the bits the read returned");
    }

    #[test]
    fn read_chunk_dedups_sorts_misses_and_preserves_original_token_order() {
        let src = CountingRows { reads: AtomicUsize::new(0) };
        // Out of order, with repeats: distinct ascending misses are [1, 2, 17, 33].
        let order = [33usize, 2, 33, 17, 1, 2, 17];
        let items = plain_items(&order);
        let out = read_chunk(&src, 10, &items).unwrap();
        assert_eq!(src.reads.load(Ordering::SeqCst), 4, "each distinct missing row is read once");
        let mut want = Vec::new();
        for &row in &order {
            want.extend_from_slice(&dequant_row(raw_of((row % 251) as u8)));
        }
        assert_eq!(out.bf16, want, "bf16 output follows the original token order, repeats included");
        let positions: Vec<usize> = out.fresh.iter().map(|&(pos, _)| pos).collect();
        assert_eq!(positions, vec![10, 11, 12, 13, 14, 15, 16], "fresh positions stay in original order");
    }

    #[test]
    fn pread_raw_rows_sorted_matches_row_by_row_reads_in_order() {
        let dir = scratch_dir("sorted-batch");
        const ROWS: usize = 512;
        write_engram_dir(&dir, ROWS, 0x50A7);
        let tables = pread_tables(&dir, ROWS);
        let mut rng = Rng(99);
        // Sorted, deduplicated rows with both isolated and contiguous runs.
        let mut rows: Vec<usize> = (0..64).map(|_| (rng.next() % ROWS as u64) as usize).collect();
        rows.extend([0, 1, 2, 100, 101, ROWS - 1]);
        rows.sort_unstable();
        rows.dedup();
        for (slot, table) in tables.iter().enumerate() {
            let batch = table.raw_rows_sorted(&rows).unwrap();
            let one_by_one: Vec<RawRow> = rows.iter().map(|&r| table.raw_row(r).unwrap()).collect();
            assert_eq!(batch, one_by_one, "slot {slot}: batched two-sweep reads match per-row reads in sorted order");
            assert_eq!(batch.len(), rows.len());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rows_shard_by_their_low_four_bits_and_each_shard_is_its_own_lru() {
        let cache = RowCache::with_budget(1 << 20);
        let rows: Vec<usize> = (0..64).collect();
        let src = CountingRows { reads: AtomicUsize::new(0) };
        let fresh = read_chunk(&src, 0, &cache.lookup(&rows).unwrap()).unwrap().fresh;
        cache.insert_fresh(&rows, &fresh).unwrap();
        for (shard, lock) in cache.shards.iter().enumerate() {
            assert_eq!(
                lock.lock().unwrap().len(),
                4,
                "shard {shard} holds rows {shard}, {}, {}, {}",
                shard + 16,
                shard + 32,
                shard + 48
            );
        }
        assert_eq!(cache.stats().misses, 64);
        assert_eq!(cache.capacity(), 16 * ((1usize << 20) / 16 / ENGRAM_CACHE_ROW_RAM_BYTES));
    }

    #[test]
    fn the_cache_takes_concurrent_lookups_and_inserts_without_losing_a_count() {
        let cache = Arc::new(RowCache::with_budget(1 << 20));
        let src = Arc::new(CountingRows { reads: AtomicUsize::new(0) });
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let (cache, src) = (Arc::clone(&cache), Arc::clone(&src));
                std::thread::spawn(move || {
                    let mut rng = Rng(t + 1);
                    let mut looked = 0u64;
                    for _ in 0..200 {
                        let rows: Vec<usize> = (0..16).map(|_| (rng.next() % 4096) as usize).collect();
                        let items = cache.lookup(&rows).unwrap();
                        looked += rows.len() as u64;
                        let out = read_chunk(src.as_ref(), 0, &items).unwrap();
                        cache.insert_fresh(&rows, &out.fresh).unwrap();
                    }
                    looked
                })
            })
            .collect();
        let looked: u64 = threads.into_iter().map(|t| t.join().unwrap()).sum();
        let stats = cache.stats();
        assert_eq!(stats.hits + stats.misses, looked, "every lookup is counted exactly once");
        assert!(stats.hits > 0, "random rows over a 4096-row space repeat within the run");
    }

    #[test]
    fn the_cache_budget_defaults_to_512_mib_and_zero_turns_it_off() {
        assert_eq!(DEFAULT_ENGRAM_CACHE_MB, 512);
        assert_eq!(cache_mb_from_env(None), 512);
        assert_eq!(cache_mb_from_env(Some("0")), 0);
        assert_eq!(cache_mb_from_env(Some(" 4096 ")), 4096);
        assert_eq!(cache_mb_from_env(Some("8192")), 8192);
        assert_eq!(cache_mb_from_env(Some("lots")), 512, "unparsable means the default");
        assert_eq!(cache_mb_from_env(Some("-1")), 512, "negative means the default");
    }

    #[test]
    fn an_oversized_cache_budget_clamps_to_the_maximum_and_never_falls_back_to_the_default() {
        assert_eq!(MAX_ENGRAM_CACHE_MB, 8192);
        assert_eq!(cache_mb_from_env(Some("4096")), 4096);
        assert_eq!(cache_mb_from_env(Some("8193")), 8192);
        assert_eq!(cache_mb_from_env(Some("4294967296")), 8192);
        assert_eq!(cache_mb_from_env(Some("99999999999999999999999999")), 8192, "digits too large for u64 still clamp");
        assert_eq!(cache_mb_from_env(Some("")), 512, "empty means the default");
        assert_eq!(cache_mb_from_env(Some("1e9")), 512, "not a plain number means the default");
        assert_eq!(requested_cache_mb(""), None);
    }

    /// Small capacities put probe runs across the wrap point, and every delete has to shift a run back. The reference is a
    /// plain recency list, so any index slip shows up as a wrong hit, miss or count.
    #[test]
    fn the_fixed_index_agrees_with_a_reference_lru_under_churn() {
        for capacity in [1usize, 2, 3, 7, 37, 301] {
            let mut lru = PackedLru::with_budget(capacity * ENGRAM_CACHE_ROW_RAM_BYTES);
            assert_eq!(lru.capacity(), capacity);
            let mut model: Vec<u64> = Vec::new(); // recency order, least recent first
            let mut rng = Rng(capacity as u64 + 9);
            let keys = 3 * capacity as u64 + 5;
            for step in 0..20_000 {
                let key = rng.next() % keys;
                let value = raw_of((key % 251) as u8);
                if rng.next() % 3 == 0 {
                    let got = lru.get(key);
                    match model.iter().position(|&k| k == key) {
                        Some(at) => {
                            assert_eq!(got, Some(value), "capacity {capacity} step {step}: hit on row {key}");
                            model.remove(at);
                            model.push(key);
                        }
                        None => assert_eq!(got, None, "capacity {capacity} step {step}: miss on row {key}"),
                    }
                } else {
                    match model.iter().position(|&k| k == key) {
                        Some(at) => {
                            model.remove(at);
                        }
                        None if model.len() == capacity => {
                            model.remove(0);
                        }
                        None => {}
                    }
                    model.push(key);
                    lru.insert(key, value);
                }
                assert_eq!(lru.len(), model.len(), "capacity {capacity} step {step}: resident rows");
            }
            for key in 0..keys {
                assert_eq!(lru.get(key).is_some(), model.contains(&key), "capacity {capacity}: row {key} after churn");
            }
        }
    }

    #[test]
    fn a_churned_cache_owns_the_bytes_it_started_with_and_stays_within_its_budget() {
        for budget in [1usize << 20, (3 << 20) + 77, 5 << 20] {
            let mut lru = PackedLru::with_budget(budget);
            let at_start = lru.owned_bytes();
            assert!(at_start <= budget, "budget {budget}: a packed LRU owns {at_start} B");
            let cap = lru.capacity();
            for key in 0..(5 * cap) as u64 {
                lru.insert(key, raw_of((key % 251) as u8));
            }
            assert_eq!(lru.len(), cap);
            assert_eq!(lru.stats().evictions as usize, 4 * cap);
            assert_eq!(lru.owned_bytes(), at_start, "budget {budget}: churn reallocated the packed LRU");
            assert!(lru.get(5 * cap as u64 - 1).is_some(), "the newest row survives");

            let cache = RowCache::with_budget(budget);
            let at_start = cache.owned_bytes();
            assert!(at_start <= budget, "budget {budget}: the row cache owns {at_start} B");
            let src = CountingRows { reads: AtomicUsize::new(0) };
            let rows: Vec<usize> = (0..5 * cache.capacity() + 97).collect();
            for batch in rows.chunks(64) {
                let items = cache.lookup(batch).unwrap();
                let out = read_chunk(&src, 0, &items).unwrap();
                cache.insert_fresh(batch, &out.fresh).unwrap();
            }
            assert!(cache.stats().evictions > 0, "budget {budget}: the churn evicted rows");
            assert_eq!(cache.owned_bytes(), at_start, "budget {budget}: churn reallocated the row cache");
            assert!(cache.owned_bytes() <= budget, "budget {budget}: the row cache owns {} B", cache.owned_bytes());
        }
    }

    #[test]
    fn the_budget_splits_60_30_5_5_across_the_tables_and_16_shards() {
        assert_eq!(ENGRAM_CACHE_WEIGHTS, [60, 30, 5, 5]);
        assert_eq!(ENGRAM_CACHE_SHARDS, 16);
        let dir = scratch_dir("split");
        write_engram_dir(&dir, 64, 7);
        let budget = 64usize << 20;
        let store = EngramStore::open_with(&dir, [64; 4], budget, Transport::Pread, 4).unwrap();
        let per_table: Vec<usize> = store.caches.iter().map(RowCache::capacity).collect();
        let want: Vec<usize> = ENGRAM_CACHE_WEIGHTS
            .iter()
            .map(|&w| (budget / 100 * w / ENGRAM_CACHE_SHARDS / ENGRAM_CACHE_ROW_RAM_BYTES) * ENGRAM_CACHE_SHARDS)
            .collect();
        assert_eq!(per_table, want);
        assert!(store.cache_owned_bytes() <= budget);
        assert!(per_table[0] > per_table[1] && per_table[1] > per_table[2] && per_table[2] == per_table[3]);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_zero_budget_keeps_no_rows_and_the_gather_stays_bit_exact() {
        let dir = scratch_dir("cache-off");
        const ROWS: usize = 512;
        write_engram_dir(&dir, ROWS, 0xCAC4E);
        let mut rng = Rng(3);
        let lists = lookups(6, ROWS, &mut rng);
        let want = reference(&dir, ROWS, &lists);
        let store = EngramStore::open_with(&dir, [ROWS; 4], 0, Transport::Pread, DEFAULT_ENGRAM_THREADS).unwrap();
        assert_eq!(store.cache_capacity(), 0);
        for pass in ["cold", "warm"] {
            let mut pre = store.start_staged_prefetch(lists.clone()).unwrap();
            for (slot, expect) in want.iter().enumerate() {
                assert_bits_equal(&format!("{pass} slot {slot}"), &pre.join_table(slot).unwrap(), expect);
            }
        }
        assert_eq!(store.cache_stats().hits, 0);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The production open is the default cache on pread and must gather the same bits.
    #[test]
    fn the_production_open_takes_the_default_cache_and_stays_bit_exact() {
        let dir = scratch_dir("env-open");
        const ROWS: usize = 256;
        write_engram_dir(&dir, ROWS, 0xE4F);
        let store = EngramStore::open_with_rows(&dir, [ROWS; 4], engram_cache_bytes()).unwrap();
        assert_eq!(store.cache_capacity() == 0, engram_cache_mb() == 0);
        assert_eq!(store.transport(), engram_transport());
        let mut rng = Rng(21);
        let lists = lookups(6, ROWS, &mut rng);
        let want = reference(&dir, ROWS, &lists);
        for pass in ["cold", "warm"] {
            let mut pre = store.start_staged_prefetch(lists.clone()).unwrap();
            for (slot, expect) in want.iter().enumerate() {
                assert_bits_equal(&format!("{pass} slot {slot}"), &pre.join_table(slot).unwrap(), expect);
            }
        }
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
