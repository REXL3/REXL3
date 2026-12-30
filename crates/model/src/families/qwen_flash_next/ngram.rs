//! Host n-gram sidecar reader and per-request token context.
//!
//! `NgramTable::open(dir, cfg)` mmaps only the n-gram safetensors file (the stored rows when the pack
//! has them, `inventory::ngram_file`, else the coded table), validates its metadata,
//! and keeps the rows on the host; `gather(history, 2, output)` returns interleaved u16 words
//! for the PLE device decoder. Rows that are not in memory are read from the disk side by side: a prompt
//! chunk's by several threads, a reply step's by asking for all of them before the first is copied
//! (`request_rows`). `row_ids` is pure and shared by the oracle test. `warm` streams
//! the whole file on a completion-tracked worker. Before ready (`REXL3_NGRAM_WARM=1`), readiness
//! waits for its successful completion (`finish_warm` / `warm_preflight`), so cold mapped-table
//! faults never hit the first decode rounds. In the background (`background`, or `auto` when the
//! plan leaves room), the boot registers the table ([`defer_background_warm`]) and the same worker
//! starts only after the last boot allocation ([`start_deferred_warm`]): it never delays ready, it
//! steps aside while a request reads the table (a gather or its read-ahead), it stops when the table is dropped, and it reports
//! progress and completion as log events and a `/metrics` counter. The file's pages are reclaimable
//! page cache, not an anonymous/device reservation, so the memory plan never deducts the table
//! twice; only pages are touched, so no output changes. Qwen4-MoE keeps its own warm behind
//! readiness, started by its load ([`warm_background`]).

use super::{config::FlashNextConfig, inventory};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    sync::{Arc, Mutex, OnceLock, Weak},
    time::{Duration, Instant},
};

/// Flash-Next's row width, for the tests (the table reads its own from the config: `FlashNextConfig::geom`).
#[cfg(test)]
const ROW: usize = 160;
const RING: usize = 128;
/// Bytes faulted per read of the warm worker: small enough that progress and cancellation stay
/// responsive, large enough that a 36 GiB table streams with few syscalls.
const WARM_CHUNK: usize = 1 << 20;
/// The longest a background warm steps aside for request-time table reads before it reads its next chunk anyway (so a
/// stream of back-to-back prompt chunks cannot starve it).
const YIELD_MAX: Duration = Duration::from_millis(50);
/// How often (in bytes read) a background warm logs its progress.
const PROGRESS_EVERY: u64 = 4 << 30;
/// The task name of the warm's `/metrics` progress counter.
pub const WARM_TASK: &str = "ngram_warm";

/// Completion state of the n-gram warm worker. `done` flips only after every byte of the file is
/// read (or an error ended the read); [`WarmHandle::wait`] never returns before that.
pub struct WarmHandle {
    done: AtomicBool,
    result: Mutex<Option<Result<(), String>>>,
    read: AtomicU64,
    /// Set when the table is dropped (the engine shuts down): the worker ends at its next chunk.
    stop: AtomicBool,
}

impl WarmHandle {
    fn new() -> Self {
        Self { done: AtomicBool::new(false), result: Mutex::new(None), read: AtomicU64::new(0), stop: AtomicBool::new(false) }
    }
    /// Ask the worker to end at its next chunk (it then finishes with an error saying it was stopped).
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
    /// A handle that already failed (test-only): the same completion state a real read error
    /// produces, so the gate's propagation can be checked without a GPU or a large file.
    #[cfg(test)]
    pub fn new_failed_for_test(error: String) -> Self {
        let h = Self::new();
        h.finish(Err(error));
        h
    }
    fn finish(&self, out: Result<(), String>) {
        *self.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
        self.done.store(true, Ordering::Release);
    }
    /// The worker's outcome once it has finished; `None` while it still runs.
    pub fn done(&self) -> Option<Result<(), String>> {
        if self.done.load(Ordering::Acquire) {
            Some(self.result.lock().unwrap_or_else(|e| e.into_inner()).clone().expect("result is set with done"))
        } else {
            None
        }
    }
    /// Bytes read (faulted) so far, on the way to the whole file.
    pub fn bytes_read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }
    /// Block until the worker finishes and report its outcome. Parks briefly between polls: the
    /// caller is the boot/readiness path, which may wait for a multi-GiB read.
    pub fn wait(&self) -> Result<(), String> {
        while !self.done.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        self.result.lock().unwrap_or_else(|e| e.into_inner()).clone().expect("result is set with done")
    }
}

/// Request-time reads of the table in flight ([`NgramTable::gather`], [`NgramTable::readahead`]). A background warm steps aside while any runs.
static TABLE_READERS: AtomicUsize = AtomicUsize::new(0);

/// Counts one request-time reader of the table while it lives.
struct Reader;
impl Reader {
    fn new() -> Self {
        TABLE_READERS.fetch_add(1, Ordering::AcqRel);
        Reader
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        TABLE_READERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Wait (at most [`YIELD_MAX`]) while a request reads the table. Returns how long it waited.
fn step_aside() -> Duration {
    let start = Instant::now();
    while TABLE_READERS.load(Ordering::Acquire) > 0 && start.elapsed() < YIELD_MAX {
        std::thread::sleep(Duration::from_micros(500));
    }
    start.elapsed()
}

/// `MemAvailable`, `MemFree` and `Cached` in GiB, for the progress events (the warm's pages count as available and cached).
fn meminfo_words() -> String {
    match crate::hostmem::MemInfo::read() {
        Some(m) => format!(
            "mem_available_gib={:.1} mem_free_gib={:.1} cached_gib={:.1}",
            m.available as f64 / (1u64 << 30) as f64,
            m.free as f64 / (1u64 << 30) as f64,
            m.cached as f64 / (1u64 << 30) as f64
        ),
        None => "mem_available_gib=unknown".into(),
    }
}

/// Sequentially fault/read the whole file on the warm worker and record the outcome. In the `background`, the worker steps
/// aside while a request reads the table, publishes its progress counter, and logs every [`PROGRESS_EVERY`] bytes.
fn warm_read(path: PathBuf, total: u64, h: &WarmHandle, background: bool) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0u8; WARM_CHUNK];
    let mut read = 0u64;
    let (start, mut yielded, mut logged) = (Instant::now(), Duration::ZERO, 0u64);
    loop {
        if h.stop.load(Ordering::Acquire) {
            return Err(format!("{}: warm stopped after {read} of {total} bytes", path.display()));
        }
        if background {
            yielded += step_aside();
        }
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                read += n as u64;
                h.read.store(read.min(total), Ordering::Relaxed);
                if background {
                    gb_engine::boot::progress(WARM_TASK, read.min(total), total);
                    if read - logged >= PROGRESS_EVERY {
                        logged = read;
                        eprintln!(
                            "rexl3 event=qwen_ngram_warm mode=background state=progress bytes={read} of={total} secs={:.3} yielded_secs={:.3} {}",
                            start.elapsed().as_secs_f64(),
                            yielded.as_secs_f64(),
                            meminfo_words()
                        );
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    if background {
        eprintln!(
            "rexl3 event=qwen_ngram_warm mode=background state=done bytes={read} secs={:.3} yielded_secs={:.3} {}",
            start.elapsed().as_secs_f64(),
            yielded.as_secs_f64(),
            meminfo_words()
        );
        gb_engine::boot::mark("ngram_background_warmed", Some(read as f64 / (1u64 << 30) as f64));
    }
    Ok(())
}

struct Mapped {
    ptr: *const u8,
    len: usize,
}
// SAFETY: the map is read-only and is released only when Mapped is dropped.
unsafe impl Send for Mapped {}
// SAFETY: shared read-only bytes are safe to read from multiple threads.
unsafe impl Sync for Mapped {}
impl Mapped {
    fn open(path: &Path) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = usize::try_from(file.metadata().map_err(|e| e.to_string())?.len()).map_err(|e| e.to_string())?;
        if len < 8 {
            return Err(format!("{}: short safetensors file", path.display()));
        }
        // SAFETY: a read-only shared mapping of an open regular file; MAP_FAILED is checked.
        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        if ptr == libc::MAP_FAILED {
            return Err(format!("{}: mmap failed", path.display()));
        }
        // SAFETY: ptr is a valid len-byte mapping.
        unsafe {
            libc::madvise(ptr, len, libc::MADV_RANDOM);
        }
        Ok(Self { ptr: ptr.cast(), len })
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: ptr and len are owned by this live mapping.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: ptr and len were returned by mmap and not otherwise unmapped.
        unsafe {
            libc::munmap(self.ptr.cast_mut().cast(), self.len);
        }
    }
}

/// Wrapped signed hash arithmetic, Euclidean modulo, and an EOS boundary before t2.
pub fn row_ids(
    tokens: [u32; 3],
    eos: u32,
    multipliers: &[i64],
    offsets: &[i64],
    sizes: &[i64],
    heads_per_ngram: usize,
    out: &mut [i64],
) -> Result<(), String> {
    let [t0, t1, t2] = tokens;
    let ngram = multipliers.len();
    if ngram != 3
        || heads_per_ngram == 0
        || offsets.len() != 2 * heads_per_ngram
        || sizes.len() != offsets.len()
        || out.len() < offsets.len()
        || sizes.contains(&0)
        || sizes.iter().any(|&s| s < 0)
    {
        return Err("invalid 3-gram hash parameters or output".into());
    }
    let tokens = [t0 as i64, t1 as i64, if t1 == eos { eos as i64 } else { t2 as i64 }];
    let mut mix = tokens[0].wrapping_mul(multipliers[0]);
    for n in 1..3 {
        mix ^= tokens[n].wrapping_mul(multipliers[n]);
        for j in (n - 1) * heads_per_ngram..n * heads_per_ngram {
            out[j] = mix.rem_euclid(sizes[j]) + offsets[j];
        }
    }
    Ok(())
}

/// Read-only mmap of packed table rows plus small hash parameters.
/// The fewest positions a gather spreads over threads (a decode window's few rows stay on the caller's thread).
const GATHER_PARALLEL_FROM: usize = 64;
/// The most threads a gather uses (enough outstanding faults to keep the disk busy; the GB10 has 20 cores).
const GATHER_THREADS: usize = 64;
/// The threads of a read-ahead (fewer than a gather's: it shares the cores with the running chunk's host work).
const READAHEAD_THREADS: usize = 8;
/// Set while a read-ahead worker runs (one table a process).
static READAHEAD_BUSY: AtomicBool = AtomicBool::new(false);

/// Rows [`NgramTable::request_rows`] asked for on this thread.
#[cfg(test)]
thread_local!(static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// Heads a gather keeps its row ids on the stack for. Every Flash-Next and Qwen4-MoE table has 16 (`(ngram_size - 1) * heads_per_ngram`); a
/// wider table gets one buffer hoisted above the gather's loop, so it allocates once per gather, never per position.
const STACK_HEADS: usize = 32;

/// The shape of a stored table read from its shard headers, for a file whose metadata does not carry it: `(rows, shard_rows, row_dim)`.
/// Shard 0's shape gives the shard rows and the width, and the rows of the consecutive `shard_<i>.weight` tensors give the table's. The
/// caller checks every shard's extent against these counts, so a shard set that does not add up to them is refused there.
fn stored_extent(head: &Value, prefix: &str) -> Result<(usize, usize, usize), String> {
    let shape = |i: usize| -> Option<Vec<usize>> {
        head.get(format!("{prefix}.shard_{i}.weight").as_str())?["shape"]
            .as_array()?
            .iter()
            .map(|d| d.as_u64().map(|n| n as usize))
            .collect()
    };
    let mut shards = Vec::new();
    while let Some(s) = shape(shards.len()) {
        shards.push(s);
    }
    let first = shards.first().filter(|s| s.len() == 2).ok_or("ngram stored rows: no shard_0.weight of [rows, row_dim]")?;
    let rows = shards
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.first().copied().unwrap_or(0)))
        .ok_or("ngram stored rows: row count overflow")?;
    Ok((rows, first[0], first[1]))
}

/// Writes one row's words into `dst` from `src`, its `2 * dst.len()` bytes as the file holds them (little-endian u16 words). On a
/// little-endian target the bytes are the words' memory, so they are copied as they lie.
#[cfg(target_endian = "little")]
#[inline]
fn copy_row_words(src: &[u8], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len() * 2, "a row's bytes and words disagree");
    // SAFETY: `dst` is `dst.len()` initialised u16 values, which are `2 * dst.len() == src.len()` bytes of writable memory (asserted
    // above). `src` lies in the table's read-only mapping and `dst` is the caller's buffer, so the two cannot overlap. Every bit pattern is
    // a valid u16, so the file's bytes are a valid value of `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
}

/// Writes one row's words into `dst` from `src` (little-endian u16 words) by decoding each word, on a big-endian target.
#[cfg(not(target_endian = "little"))]
#[inline]
fn copy_row_words(src: &[u8], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len() * 2, "a row's bytes and words disagree");
    for (w, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *w = u16::from_le_bytes([b[0], b[1]]);
    }
}

pub struct NgramTable {
    map: Mapped,
    path: PathBuf,
    base: usize,
    pub rows: usize,
    /// Code bits of a row (1..=8), or `inventory::NGRAM_STORED_BITS` for stored rows.
    pub k: usize,
    /// u16 words of one row as gathered: a scale and the codes, or a stored row's values.
    pub words: usize,
    pub heads: usize,
    pub heads_per_ngram: usize,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    multipliers: Vec<i64>,
    pub eos: u32,
    pub head_bias: Vec<u16>,
    /// The completion-tracked warm worker, started at most once per table.
    warm: OnceLock<Arc<WarmHandle>>,
}

impl NgramTable {
    pub fn open(dir: &Path, cfg: &FlashNextConfig) -> Result<Self, String> {
        let path = dir.join(inventory::ngram_file(dir));
        let map = Mapped::open(&path)?;
        let bytes = map.bytes();
        let hlen = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).map_err(|e| e.to_string())?;
        let data = 8usize
            .checked_add(hlen)
            .filter(|&n| n <= bytes.len() && hlen <= gb_exl3::checkpoint::MAX_HEADER_BYTES as usize)
            .ok_or("ngram header exceeds file")?;
        let head: Value = serde_json::from_slice(&bytes[8..data]).map_err(|e| e.to_string())?;
        let meta = &head["__metadata__"];
        // stored rows: the source table's bf16 values, gathered as they are (a row is `row_dim` words, no scale, no code). Two spellings of
        // that format: `ngram_rows_bf16` (the file `tools/ngram_rows_pack.py` writes) and `qwen4_ngram_bf16` (a Qwen4 pack's own
        // `ngram_embedding.safetensors`: the table as the source checkpoint holds it, with the hash parameters under its names).
        let is_qwen4_bf16 = meta["format"].as_str() == Some("qwen4_ngram_bf16");
        let stored = is_qwen4_bf16 || meta["format"].as_str() == Some("ngram_rows_bf16");
        if !stored && (meta["format"] != "exl3_ngram_trellis" || meta["codebook"] != "mul1") {
            return Err("unsupported ngram format or codebook".into());
        }
        let number = |n: &str| -> Result<usize, String> {
            meta[n].as_str().ok_or_else(|| format!("metadata {n}"))?.parse().map_err(|_| format!("metadata {n}"))
        };
        let k = if stored { inventory::NGRAM_STORED_BITS } else { number("K")? };
        let layer = cfg.ple_layer_ids.first().and_then(|&id| id.checked_sub(1)).ok_or("no valid PLE layer")?;
        let stage = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let prefix = format!("{stage}.ngram_embedding");
        // For `qwen4_ngram_bf16` (or stored tables without metadata counts), derive exact `(rows, shard_rows, row_dim)` from shard
        // headers (source shards are prime-padded per shard while metadata may record nominal counts). `ngram_rows_bf16` and coded
        // tables keep strict metadata checking.
        let (rows, shard_rows, dim) = if is_qwen4_bf16 || (stored && meta["rows"].is_null()) {
            let (r, sr, d) = stored_extent(&head, &prefix)?;
            if !meta["row_dim"].is_null() && number("row_dim")? != d {
                return Err("unsupported ngram row geometry".into());
            }
            (r, sr, d)
        } else {
            (number("rows")?, number("shard_rows")?, number("row_dim")?)
        };
        let geom = cfg.geom()?;
        if dim != geom.ple_row || !(stored || (1..=8).contains(&k)) || shard_rows == 0 || rows == 0 || cfg.ngram_size != 3 {
            return Err("unsupported ngram row geometry".into());
        }
        let words = if stored { geom.ple_row } else { geom.ple_row_words(k) };
        let (shard_suffix, shard_dtype) = if stored { ("weight", "BF16") } else { ("trellis", "I16") };
        let span_named = |full: &str, dtype: &str, shape: &[usize]| -> Result<std::ops::Range<usize>, String> {
            let t = head.get(full).ok_or_else(|| format!("{full}: missing"))?;
            if t["dtype"] != dtype
                || t["shape"].as_array().is_none_or(|a| {
                    a.iter().map(Value::as_u64).collect::<Option<Vec<_>>>().as_deref()
                        != Some(&shape.iter().map(|&x| x as u64).collect::<Vec<_>>())
                })
            {
                return Err(format!("{full}: dtype or shape mismatch"));
            }
            let a = t["data_offsets"][0].as_u64().ok_or_else(|| format!("{full}: start"))?;
            let b = t["data_offsets"][1].as_u64().ok_or_else(|| format!("{full}: end"))?;
            let unit = gb_exl3::checkpoint::dtype_size(dtype).ok_or("dtype")?;
            let size = shape.iter().try_fold(unit, |v, &d| v.checked_mul(d as u64)).ok_or("shape overflow")?;
            if b.checked_sub(a) != Some(size) || b > (bytes.len() - data) as u64 {
                return Err(format!("{full}: extent"));
            }
            Ok(data + a as usize..data + b as usize)
        };
        let span = |name: &str, dtype: &str, shape: &[usize]| span_named(&format!("{prefix}.{name}"), dtype, shape);
        let n_shards = rows.div_ceil(shard_rows);
        let base = span(&format!("shard_0.{shard_suffix}"), shard_dtype, &[rows.min(shard_rows), words])?.start;
        for s in 0..n_shards {
            let used = s.checked_mul(shard_rows).ok_or("ngram shard row offset overflow")?;
            let rem = rows.checked_sub(used).ok_or("ngram shard row count overflow")?;
            let count = shard_rows.min(rem);
            let range = span(&format!("shard_{s}.{shard_suffix}"), shard_dtype, &[count, words])?;
            let expected = used
                .checked_mul(words)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| base.checked_add(n))
                .ok_or("ngram shard byte offset overflow")?;
            if range.start != expected {
                return Err(format!("shard_{s} is not contiguous"));
            }
        }
        let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        // The hash parameters sit under the table's prefix. A stored table may instead keep the source checkpoint's names beside its stage
        // (`<stage>.ngram_heads_offsets`, ...), read only when the renamed name is absent: a file that has both is read as it always was.
        let param = |renamed: &str, source: &str, len: usize| -> Result<std::ops::Range<usize>, String> {
            if stored && head.get(format!("{prefix}.{renamed}").as_str()).is_none() {
                span_named(&format!("{stage}.{source}"), "I64", &[len])
            } else {
                span(renamed, "I64", &[len])
            }
        };
        let i64s = |range: std::ops::Range<usize>| -> Vec<i64> {
            bytes[range].chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let offsets = i64s(param("head_offsets", "ngram_heads_offsets", heads)?);
        let sizes = i64s(param("head_vocab_sizes", "ngram_heads_vocab_sizes", heads)?);
        let multipliers = i64s(param("layer_multipliers", "layer_multipliers", cfg.ngram_size)?);
        // A stored table's bias may be absent: its rows are the table's own values, so the bias is the zero the stored-rows writer stores.
        // A coded table's bias is a real per-head value and stays required.
        let head_bias: Vec<u16> = if stored && head.get(format!("{prefix}.head_bias").as_str()).is_none() {
            vec![0; heads * geom.ple_row]
        } else {
            let bias = span("head_bias", "F16", &[heads, geom.ple_row])?;
            bytes[bias].chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect()
        };
        for (j, (&offset, &size)) in offsets.iter().zip(&sizes).enumerate() {
            if offset < 0 || size <= 0 || offset.checked_add(size).is_none_or(|end| end as u64 > rows as u64) {
                return Err(format!("head {j} outside the ngram table"));
            }
        }
        Ok(Self {
            map,
            path,
            base,
            rows,
            k,
            words,
            heads,
            heads_per_ngram: cfg.heads_per_ngram,
            offsets,
            sizes,
            multipliers,
            eos: cfg.eos_token_id,
            head_bias,
            warm: OnceLock::new(),
        })
    }

    pub fn row_ids(&self, t0: u32, t1: u32, t2: u32, out: &mut [i64]) -> Result<(), String> {
        row_ids([t0, t1, t2], self.eos, &self.multipliers, &self.offsets, &self.sizes, self.heads_per_ngram, out)
    }

    /// Gather packed rows (u16 words), with ctx >= 2 context tokens before the positions to decode.
    pub fn gather(&self, history: &[u32], ctx: usize, out: &mut [u16]) -> Result<(), String> {
        if ctx < 2 || ctx > history.len() {
            return Err("history needs two context tokens".into());
        }
        let n = history.len() - ctx;
        if out.len() < n * self.heads * self.words {
            return Err("packed row buffer is too short".into());
        }
        let per = self.heads * self.words;
        let out = &mut out[..n * per];
        let _reading = Reader::new();
        // A long gather (a prompt chunk) reads its rows on several threads: a row the page cache does not hold is a page fault served by
        // the disk, one at a time on one thread, so a cold table's chunk was latency-bound; the threads overlap the faults. Each thread
        // fills its own positions' rows with the same bytes, so the result is the one-thread gather's.
        let threads = if n >= GATHER_PARALLEL_FROM { GATHER_THREADS } else { 1 };
        if threads == 1 {
            self.request_rows(history, ctx);
            return self.gather_rows(history, ctx, 0, out);
        }
        let span = n.div_ceil(threads);
        std::thread::scope(|sc| {
            let jobs: Vec<_> = out
                .chunks_mut(span * per)
                .enumerate()
                .map(|(t, part)| sc.spawn(move || self.gather_rows(history, ctx, t * span, part)))
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().map_err(|_| "an n-gram gather thread panicked".to_string())?)
        })
    }

    /// Starts reading the table pages a later [`Self::gather`] of `history` (two context tokens, then the positions) will need,
    /// on a background worker, and returns at once. The table is read through the page cache, so a chunk whose rows are not
    /// resident stalls its gather on the disk; a prompt's next chunk is known while the GPU runs the current one, and its pages
    /// can be faulted in during that time. Only pages are touched: no row is copied and nothing the gather returns changes. At
    /// most one read-ahead runs at a time (a second call while one is in flight is dropped), and a short history is ignored.
    pub fn readahead(self: &Arc<Self>, history: Vec<u32>) {
        if history.len() < 2 + GATHER_PARALLEL_FROM || READAHEAD_BUSY.swap(true, Ordering::AcqRel) {
            return;
        }
        let table = Arc::clone(self);
        let spawned = std::thread::Builder::new().name("ngram-readahead".into()).spawn(move || {
            // a request's read of the table: a background warm steps aside for it as for the gather
            let _reading = Reader::new();
            let n = history.len() - 2;
            let span = n.div_ceil(READAHEAD_THREADS);
            std::thread::scope(|sc| {
                for t in 0..READAHEAD_THREADS {
                    let (table, history) = (&table, &history);
                    let first = t * span;
                    if first < n {
                        sc.spawn(move || table.touch_rows(history, 2, first, span.min(n - first)));
                    }
                }
            });
            READAHEAD_BUSY.store(false, Ordering::Release);
        });
        if spawned.is_err() {
            READAHEAD_BUSY.store(false, Ordering::Release);
        }
    }

    /// Reads one byte of every page under the rows of positions `first..first + count` (after `ctx` context tokens).
    fn touch_rows(&self, history: &[u32], ctx: usize, first: usize, count: usize) {
        const PAGE: usize = 4096;
        let all = self.map.bytes();
        let row_bytes = self.words * 2;
        let mut ids = vec![0; self.heads];
        let mut sink = 0u8;
        for q in first + ctx..first + ctx + count {
            if self.row_ids(history[q], history[q - 1], history[q - 2], &mut ids).is_err() {
                return;
            }
            for &id in &ids {
                let at = self.base + id as usize * row_bytes;
                let Some(row) = all.get(at..at + row_bytes) else { return };
                let mut o = 0;
                while o < row_bytes {
                    sink ^= row[o];
                    o += PAGE;
                }
                sink ^= row[row_bytes - 1];
            }
        }
        std::hint::black_box(sink);
    }

    /// Asks Linux (`MADV_WILLNEED`) to start reading the pages under the rows of `history`'s positions (after `ctx` context tokens) and
    /// returns without waiting for them. The rows of a reply step (16 a position) lie all over the table: copied one after another, each row
    /// that is not in memory waits for the disk alone, about 0.25 ms on a GB10's drive; asked for together, the waits overlap. Only advice
    /// is given: nothing is copied here, and a request the kernel turns down costs no more than the wait it would have saved. Once the whole
    /// table has been read into memory ([`Self::warm`]) nothing is asked. Returns how many rows were asked for.
    fn request_rows(&self, history: &[u32], ctx: usize) -> usize {
        if self.warm.get().is_some_and(|h| matches!(h.done(), Some(Ok(())))) {
            return 0;
        }
        // SAFETY: a query of a system constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let row_bytes = self.words * 2;
        let mut on_stack = [0i64; STACK_HEADS];
        let mut hoisted = Vec::new();
        let ids = self.id_buffer(&mut on_stack, &mut hoisted);
        let mut asked = 0;
        for q in ctx..history.len() {
            if self.row_ids(history[q], history[q - 1], history[q - 2], ids).is_err() {
                break; // the gather that follows reports it
            }
            for &id in ids.iter() {
                let at = self.base + id as usize * row_bytes;
                if at + row_bytes > self.map.len {
                    continue;
                }
                let start = at / page * page;
                // SAFETY: `start..at + row_bytes` lies in this live, page-aligned mapping, and the advice changes no byte of it.
                unsafe { libc::madvise(self.map.ptr.add(start).cast_mut().cast(), at + row_bytes - start, libc::MADV_WILLNEED) };
                asked += 1;
            }
        }
        #[cfg(test)]
        ASKED.with(|n| n.set(n.get() + asked));
        asked
    }

    /// The buffer a position's row ids go into: on the stack for a table of up to [`STACK_HEADS`] heads, else `hoisted`, allocated once.
    fn id_buffer<'a>(&self, on_stack: &'a mut [i64; STACK_HEADS], hoisted: &'a mut Vec<i64>) -> &'a mut [i64] {
        if self.heads <= STACK_HEADS {
            &mut on_stack[..self.heads]
        } else {
            hoisted.resize(self.heads, 0);
            &mut hoisted[..]
        }
    }

    /// The rows of positions `first..first + out.len() / (heads * words)` (after `ctx` context tokens of `history`) into `out`. One buffer of
    /// row ids serves the whole gather (on the stack for a table of up to [`STACK_HEADS`] heads), so no position allocates, and each row's
    /// words go in through [`copy_row_words`].
    fn gather_rows(&self, history: &[u32], ctx: usize, first: usize, out: &mut [u16]) -> Result<(), String> {
        let all = self.map.bytes();
        let row_bytes = self.words * 2;
        let mut on_stack = [0i64; STACK_HEADS];
        let mut hoisted = Vec::new();
        let ids = self.id_buffer(&mut on_stack, &mut hoisted);
        for (p, dst) in out.chunks_exact_mut(self.heads * self.words).enumerate() {
            let q = first + p + ctx;
            self.row_ids(history[q], history[q - 1], history[q - 2], ids)?;
            for (j, &id) in ids.iter().enumerate() {
                let at = self.base + id as usize * row_bytes;
                copy_row_words(&all[at..at + row_bytes], &mut dst[j * self.words..(j + 1) * self.words]);
            }
        }
        Ok(())
    }

    /// Sequentially fault/read the whole mmap file on a completion-tracked worker, idempotently:
    /// repeated calls share one worker and its handle. The returned handle's [`WarmHandle::wait`]
    /// reports success or the explicit read failure; readiness waits on it before serving.
    pub fn warm(self: &Arc<Self>) -> Arc<WarmHandle> {
        self.start_warm(false)
    }

    /// [`Self::warm`] for a server that is already serving (or about to): the same one worker, stepping aside while a
    /// request reads the table and reporting its progress. Nothing waits for it; it ends when the file is read or the
    /// table is dropped. If a warm already started, its handle is returned.
    pub fn warm_background(self: &Arc<Self>) -> Arc<WarmHandle> {
        self.start_warm(true)
    }

    fn start_warm(&self, background: bool) -> Arc<WarmHandle> {
        self.warm
            .get_or_init(|| {
                let path = self.path.clone();
                let total = self.map.len as u64;
                let h = Arc::new(WarmHandle::new());
                let hw = Arc::clone(&h);
                if background {
                    gb_engine::boot::progress(WARM_TASK, 0, total);
                    eprintln!("rexl3 event=qwen_ngram_warm mode=background state=start bytes=0 of={total} {}", meminfo_words());
                }
                std::thread::Builder::new()
                    .name("qwen-ngram-warm".into())
                    .spawn(move || {
                        let out = warm_read(path, total, &hw, background);
                        match (background, &out) {
                            // the engine shut down while the table was read: not a fault
                            (true, Err(_)) if hw.stop.load(Ordering::Acquire) => {
                                eprintln!("rexl3 event=qwen_ngram_warm mode=background state=stopped bytes={}", hw.bytes_read())
                            }
                            // a background warm that ends early changes no output: the table is read on demand as before
                            (true, Err(e)) => eprintln!(
                                "rexl3 level=warn event=qwen_ngram_warm mode=background state=ended bytes={} error=\"{e}\"",
                                hw.bytes_read()
                            ),
                            _ => {}
                        }
                        hw.finish(out)
                    })
                    .expect("spawn the n-gram warm worker");
                h
            })
            .clone()
    }
}

impl Drop for NgramTable {
    fn drop(&mut self) {
        // the worker reads through its own file handle; a running one is told to end at its next chunk
        if let Some(h) = self.warm.get() {
            h.stop();
        }
    }
}

/// The table a boot will warm in the background, registered before its last allocations ([`defer_background_warm`]) and
/// started after them ([`start_deferred_warm`]). Weak: a boot that fails before the start keeps no table alive.
static DEFERRED: Mutex<Option<Weak<NgramTable>>> = Mutex::new(None);
static DEFERRED_SET: AtomicBool = AtomicBool::new(false);

/// Register `table` for a background warm that starts at [`start_deferred_warm`]. `None` (no PLE stage) registers nothing.
pub fn defer_background_warm(table: Option<&Arc<NgramTable>>) {
    if let Some(t) = table {
        *DEFERRED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(t));
        DEFERRED_SET.store(true, Ordering::Release);
    }
}

/// Start the registered background warm, once: the boot calls this after its last allocation (the end of the engine's
/// build). Returns the worker's handle when one started.
pub fn start_deferred_warm() -> Option<Arc<WarmHandle>> {
    if !DEFERRED_SET.swap(false, Ordering::AcqRel) {
        return None;
    }
    let table = DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).take()?.upgrade()?;
    Some(table.warm_background())
}

/// Start the completion-tracked warm worker when `warm` is on. Off bypasses without touching the
/// table: no worker and no file access.
pub fn warm_if(warm: bool, table: &Arc<NgramTable>) -> Option<Arc<WarmHandle>> {
    warm.then(|| table.warm())
}

/// The readiness gate: block until the warm worker (if any) completes. Failures are reported
/// explicitly (naming the file) and abort load before the server can become ready.
pub fn finish_warm(handle: Option<Arc<WarmHandle>>) -> Result<(), String> {
    handle.map_or(Ok(()), |h| h.wait())
}

/// The warm preflight the loader runs: start warm if requested and wait for its successful
/// completion before load proceeds. `None` table (no PLE stage) or off bypasses outright.
pub fn warm_preflight(warm: bool, table: Option<&Arc<NgramTable>>) -> Result<(), String> {
    match (warm, table) {
        (false, _) | (_, None) => Ok(()),
        (true, Some(t)) => {
            let start = std::time::Instant::now();
            let handle = t.warm();
            finish_warm(Some(Arc::clone(&handle)))?;
            let bytes = handle.bytes_read();
            eprintln!("rexl3 event=qwen_ngram_warm done bytes={} secs={:.3}", bytes, start.elapsed().as_secs_f64());
            gb_engine::boot::mark("ngram_warmed", Some(bytes as f64 / (1u64 << 30) as f64));
            Ok(())
        }
    }
}

/// The warm that does not hold readiness: start the same completion-tracked worker and return at once; a reporter thread logs
/// the outcome. The rows are served from the map while the worker runs, so the bits are those of a warmed table; what differs
/// is where the first reads wait. Measured for Qwen4-35B-A3B's stored rows (38.15 GiB, one GB10, file not in the page cache):
/// the preflight holds readiness for 37 s (ready at 40 s against 6 s), while serving unwarmed costs prefill nothing and decode
/// of new text about 3.5 ms a token until its rows are resident. Off or no table bypasses outright, as in the preflight. A read
/// failure is logged with the file's name and does not stop the server: the preflight is the form that refuses to serve.
pub fn warm_background(warm: bool, table: Option<&Arc<NgramTable>>) -> Option<Arc<WarmHandle>> {
    let handle = warm_if(warm, table?)?;
    let start = std::time::Instant::now();
    gb_engine::boot::mark("ngram_warm_started", None);
    let h = Arc::clone(&handle);
    std::thread::Builder::new()
        .name("qwen-ngram-warm-report".into())
        .spawn(move || match h.wait() {
            Ok(()) => {
                eprintln!(
                    "rexl3 event=qwen_ngram_warm done bytes={} secs={:.3} background=1",
                    h.bytes_read(),
                    start.elapsed().as_secs_f64()
                )
            }
            // the engine shut down while the table was read (`Drop for NgramTable`): not a fault
            Err(_) if h.stop.load(Ordering::Acquire) => {
                eprintln!("rexl3 event=qwen_ngram_warm stopped bytes={} background=1", h.bytes_read())
            }
            Err(e) => eprintln!("rexl3 level=error event=qwen_ngram_warm failed background=1 error=\"{e}\""),
        })
        .expect("spawn the n-gram warm reporter");
    Some(handle)
}

/// Per-slot token ring. Rejected draft positions are replaced by the next store at the same indices.
pub struct TokContext {
    ring: Vec<[u32; RING]>,
}
impl TokContext {
    pub fn new(slots: usize) -> Self {
        Self { ring: vec![[0; RING]; slots] }
    }
    pub fn history(&self, slot: usize, first: usize, ids: &[i32], eos: u32) -> Vec<u32> {
        let at = |q: isize| if q < 0 { eos } else { self.ring[slot][q as usize % RING] };
        let mut out = Vec::with_capacity(ids.len() + 2);
        out.push(at(first as isize - 2));
        out.push(at(first as isize - 1));
        out.extend(ids.iter().map(|&v| v as u32));
        out
    }
    pub fn store(&mut self, slot: usize, first: usize, ids: &[i32]) {
        let skip = ids.len().saturating_sub(RING);
        for (j, &token) in ids.iter().enumerate().skip(skip) {
            self.ring[slot][(first + j) % RING] = token as u32;
        }
    }
}

#[cfg(test)]
#[path = "ngram_tests.rs"]
mod tests;

/// The native-format tests: a table in the source checkpoint's spelling (BF16 shards, the hash parameters under the source names, no
/// bias), the coded table's unchanged spelling and refusals, the gather against a word-by-word reference, and the stack buffer's fallback.
#[cfg(test)]
mod native_format_tests {
    use super::*;
    use crate::families::qwen4_moe::config::tests::real;
    use std::io::Write;

    /// The code bits of the coded fixture table.
    const K: usize = 8;

    /// The Qwen4-MoE text config: 16 heads of 128-wide stored rows, the geometry the source checkpoint's table has.
    fn qwen4_cfg() -> FlashNextConfig {
        real().text
    }

    /// The word of row `r` at position `w` in every fixture table: an arbitrary 16-bit pattern, NaN and infinity bit patterns among them.
    /// A gather moves words and never decodes them, so the checks compare bits.
    fn word(r: usize, w: usize) -> u16 {
        ((r.wrapping_mul(40_503) ^ w.wrapping_mul(9_973) ^ 0x5a5a) & 0xffff) as u16
    }

    fn fresh_dir(tag: &str) -> PathBuf {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = CALLS.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rexl3-ngram-native-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// How a fixture table is spelled on disk.
    #[derive(Clone, Copy, Default)]
    struct Spell {
        /// Coded (`I16` `trellis` shards, `exl3_ngram_trellis`) rather than stored (`BF16` `weight` shards).
        coded: bool,
        /// The hash parameters under the source checkpoint's names, beside the stage, rather than under the table's prefix.
        source: bool,
        /// A `head_bias` tensor of nonzero values.
        bias: bool,
        /// The metadata carries `rows`, `shard_rows` and `row_dim` (a coded table always does).
        counts: bool,
        /// A hash parameter the file leaves out, by its renamed or source name (`""`: none).
        drop: &'static str,
    }

    /// Writes a `rows`-row table in `shard_rows`-row shards of `dim` words per stored row to `dir/ngram_embedding.safetensors`, spelled as
    /// `spell` says, under the PLE layer of `cfg`. A coded row is `1 + dim * K / 16` words. Heads take the table's two halves (offset 0 or
    /// `rows / 2`, size `rows / 2`), so every row id lands in the table, and a row's words are [`word`] of its global index.
    fn write_table(dir: &Path, cfg: &FlashNextConfig, spell: Spell, rows: usize, shard_rows: usize, dim: usize) -> PathBuf {
        let layer = cfg.ple_layer_ids.first().copied().unwrap() - 1;
        let stage = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let prefix = format!("{stage}.ngram_embedding");
        let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let words = if spell.coded { 1 + dim * K / 16 } else { dim };
        let (shard, dtype) = if spell.coded { ("trellis", "I16") } else { ("weight", "BF16") };
        let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        for i in 0..rows.div_ceil(shard_rows) {
            let first = i * shard_rows;
            let count = shard_rows.min(rows - first);
            let bytes: Vec<u8> =
                (first..first + count).flat_map(|g| (0..words).flat_map(move |w| word(g, w).to_le_bytes())).collect();
            entries.push((format!("{prefix}.shard_{i}.{shard}"), dtype, vec![count, words], bytes));
        }
        let as_i64 = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let offsets: Vec<i64> = (0..heads).map(|j| if j % 2 == 0 { 0 } else { (rows / 2) as i64 }).collect();
        let sizes = vec![(rows / 2) as i64; heads];
        let params: [(&str, &str, Vec<i64>, usize); 3] = [
            ("head_offsets", "ngram_heads_offsets", offsets, heads),
            ("head_vocab_sizes", "ngram_heads_vocab_sizes", sizes, heads),
            ("layer_multipliers", "layer_multipliers", vec![101, 1009, 10007], cfg.ngram_size),
        ];
        for (renamed, source, values, len) in params {
            if spell.drop == renamed || spell.drop == source {
                continue;
            }
            let name = if spell.source { format!("{stage}.{source}") } else { format!("{prefix}.{renamed}") };
            entries.push((name, "I64", vec![len], as_i64(&values)));
        }
        if spell.bias {
            let bias: Vec<u8> = (0..heads * dim).flat_map(|k| word(1 + k / dim, k % dim).to_le_bytes()).collect();
            entries.push((format!("{prefix}.head_bias"), "F16", vec![heads, dim], bias));
        }
        let mut meta = serde_json::Map::new();
        if spell.coded {
            meta.insert("format".into(), "exl3_ngram_trellis".into());
            meta.insert("codebook".into(), "mul1".into());
            meta.insert("K".into(), K.to_string().into());
        } else {
            meta.insert("format".into(), (if spell.source { "qwen4_ngram_bf16" } else { "ngram_rows_bf16" }).into());
        }
        if spell.counts || spell.coded {
            meta.insert("rows".into(), rows.to_string().into());
            meta.insert("shard_rows".into(), shard_rows.to_string().into());
            meta.insert("row_dim".into(), dim.to_string().into());
        }
        let mut root = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in entries {
            let at = data.len();
            data.extend_from_slice(&bytes);
            root.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}));
        }
        root.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let header = serde_json::Value::Object(root).to_string();
        let path = dir.join(inventory::NGRAM_FILE);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&data).unwrap();
        path
    }

    /// `n` token ids spread over the vocabulary (the rows the gather reads land all over the table).
    fn history(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect()
    }

    /// The gather of `history` (two context tokens) equals the table's rows read one word at a time from the mapping, on one thread
    /// (a short history) and on several (a long one), and is not all one value.
    fn assert_gather_is_the_reference(t: &NgramTable, history: &[u32]) {
        let ctx = 2;
        let mut got = vec![0u16; (history.len() - ctx) * t.heads * t.words];
        t.gather(history, ctx, &mut got).unwrap();
        let all = t.map.bytes();
        let mut want = Vec::with_capacity(got.len());
        for q in ctx..history.len() {
            let mut ids = vec![0i64; t.heads];
            t.row_ids(history[q], history[q - 1], history[q - 2], &mut ids).unwrap();
            for &id in &ids {
                let at = t.base + id as usize * t.words * 2;
                for w in 0..t.words {
                    want.push(u16::from_le_bytes([all[at + 2 * w], all[at + 2 * w + 1]]));
                }
            }
        }
        assert_eq!(got, want, "the gather differs from the word-by-word reference");
        assert!(want.iter().any(|&w| w != want[0]), "the rows read are all one value: the comparison is vacuous");
    }

    #[test]
    fn a_stored_table_in_the_source_spelling_opens_without_a_bias_or_counts_and_gathers_exactly() {
        let cfg = qwen4_cfg();
        let dir = fresh_dir("source");
        write_table(&dir, &cfg, Spell { source: true, ..Spell::default() }, 64, 16, 128);
        let t = NgramTable::open(&dir, &cfg).unwrap();
        assert_eq!((t.k, t.words, t.rows, t.heads), (inventory::NGRAM_STORED_BITS, 128, 64, 16));
        assert_eq!(t.head_bias, vec![0u16; 16 * 128], "an absent bias reads as the zero the stored-rows writer stores");
        assert_eq!(t.offsets[1], 32);
        assert_gather_is_the_reference(&t, &history(102));
        assert_gather_is_the_reference(&t, &history(12));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_stored_table_in_the_renamed_spelling_reads_its_bias_and_counts_from_its_metadata() {
        let cfg = qwen4_cfg();
        let dir = fresh_dir("renamed");
        write_table(&dir, &cfg, Spell { bias: true, counts: true, ..Spell::default() }, 64, 16, 128);
        let t = NgramTable::open(&dir, &cfg).unwrap();
        assert_eq!((t.k, t.words, t.rows), (inventory::NGRAM_STORED_BITS, 128, 64));
        assert_eq!((t.head_bias[0], t.head_bias[128 + 5]), (word(1, 0), word(2, 5)), "the bias the file holds is read");
        assert_gather_is_the_reference(&t, &history(102));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_coded_table_keeps_its_renamed_spelling_and_its_required_bias() {
        let cfg = qwen4_cfg();
        let dir = fresh_dir("coded");
        write_table(&dir, &cfg, Spell { coded: true, bias: true, ..Spell::default() }, 64, 16, 128);
        let t = NgramTable::open(&dir, &cfg).unwrap();
        assert_eq!((t.k, t.words), (K, 1 + 128 * K / 16));
        assert_eq!(t.head_bias[128 + 5], word(2, 5));
        assert_gather_is_the_reference(&t, &history(102));
        // a coded table without its bias, or spelled the source checkpoint's way, is refused by name as it always was
        let dir_nb = fresh_dir("coded-no-bias");
        write_table(&dir_nb, &cfg, Spell { coded: true, ..Spell::default() }, 64, 16, 128);
        assert!(NgramTable::open(&dir_nb, &cfg).err().expect("refused").contains("head_bias: missing"));
        let dir_src = fresh_dir("coded-source");
        write_table(&dir_src, &cfg, Spell { coded: true, source: true, bias: true, ..Spell::default() }, 64, 16, 128);
        assert!(NgramTable::open(&dir_src, &cfg).err().expect("refused").contains("head_offsets: missing"));
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(dir_nb);
        let _ = std::fs::remove_dir_all(dir_src);
    }

    #[test]
    fn a_malformed_huge_shard_shape_is_refused_without_overflow_panic() {
        let cfg = qwen4_cfg();
        let dir = fresh_dir("huge-shape");
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let header = serde_json::json!({
            "__metadata__": { "format": "qwen4_ngram_bf16" },
            format!("{prefix}.shard_0.weight"): { "dtype": "BF16", "shape": [u64::MAX, 128], "data_offsets": [0, 256] },
            format!("{prefix}.shard_1.weight"): { "dtype": "BF16", "shape": [1, 128], "data_offsets": [256, 512] },
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut raw = Vec::with_capacity(8 + hbytes.len() + 512);
        raw.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hbytes);
        raw.resize(8 + hbytes.len() + 512, 0);
        std::fs::write(dir.join(inventory::NGRAM_FILE), raw).unwrap();
        let e = NgramTable::open(&dir, &cfg).err().expect("refused without panic");
        assert!(e.contains("overflow"), "{e}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_source_spelled_table_missing_a_hash_parameter_is_refused_by_that_name() {
        let cfg = qwen4_cfg();
        let dir = fresh_dir("source-missing");
        write_table(&dir, &cfg, Spell { source: true, drop: "ngram_heads_vocab_sizes", ..Spell::default() }, 64, 16, 128);
        let e = NgramTable::open(&dir, &cfg).err().expect("refused");
        assert!(e.contains("ngram_heads_vocab_sizes: missing"), "{e}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_table_of_more_heads_than_the_stack_buffer_gathers_through_the_hoisted_one() {
        let mut cfg = qwen4_cfg();
        cfg.heads_per_ngram = 20; // (3 - 1) * 20 = 40 heads of 128 words
        cfg.ple_embed_dim = 40 * 128;
        let dir = fresh_dir("wide");
        write_table(&dir, &cfg, Spell { source: true, ..Spell::default() }, 64, 16, 128);
        let t = NgramTable::open(&dir, &cfg).unwrap();
        assert_eq!(t.heads, 40);
        assert!(t.heads > STACK_HEADS, "the table must take the hoisted buffer");
        assert_gather_is_the_reference(&t, &history(40));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_row_copy_is_the_scalar_decode_bit_for_bit_at_every_length() {
        for words in [1usize, 2, 7, 64, 128, 129] {
            let src: Vec<u8> = (0..2 * words).map(|i| (i.wrapping_mul(131) ^ 0x80) as u8).collect();
            let mut dst = vec![0u16; words];
            copy_row_words(&src, &mut dst);
            let want: Vec<u16> = src.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            assert_eq!(dst, want, "{words} words");
        }
        // the patterns a float decoder would trip on (negative zero, bf16 NaNs, the smallest subnormal) move as they lie
        let mut dst = [0u16; 4];
        copy_row_words(&[0x00, 0x80, 0xc0, 0x7f, 0xff, 0xff, 0x01, 0x00], &mut dst);
        assert_eq!(dst, [0x8000, 0x7fc0, 0xffff, 0x0001]);
    }

    #[test]
    #[should_panic(expected = "a row's bytes and words disagree")]
    fn a_row_whose_bytes_and_words_disagree_is_refused() {
        copy_row_words(&[0u8; 3], &mut [0u16; 1]);
    }

    #[test]
    fn the_stored_extent_is_read_from_the_shard_headers() {
        let shard = |n: usize, w: usize| serde_json::json!({"dtype": "BF16", "shape": [n, w], "data_offsets": [0, 0]});
        let head = serde_json::json!({
            "p.shard_0.weight": shard(16, 128),
            "p.shard_1.weight": shard(16, 128),
            "p.shard_2.weight": shard(8, 128),
        });
        assert_eq!(stored_extent(&head, "p"), Ok((40, 16, 128)));
        assert!(stored_extent(&serde_json::json!({}), "p").is_err());
    }
}
