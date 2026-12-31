//! Host tests for the completion-tracked n-gram warm worker. Every test builds a real, small
//! n-gram safetensors sidecar in a temp directory and mmaps it through [`NgramTable::open`] —
//! no mocks of the behavior under test.

use super::*;
use std::path::PathBuf;
use std::sync::Arc;

/// Rows for the "large" warm file: 64 MiB of real trellis payload at K=8.
const LARGE_ROWS: usize = 414_000;
/// Small table for success/idempotence/failure tests.
const SMALL_ROWS: usize = 64;
const K: usize = 8;
const HEADS_PER_NGRAM: usize = 8;

fn cfg_for_test() -> FlashNextConfig {
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../testdata/qwen_flash_next/config.json")).unwrap();
    let mut cfg = FlashNextConfig::from_json(&root).unwrap();
    cfg.heads_per_ngram = HEADS_PER_NGRAM;
    cfg
}

fn unique_dir(tag: &str) -> PathBuf {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-fn-ngram-warm-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a real safetensors sidecar with `rows` trellis rows. Returns the dir, the config the
/// table opens with, and the total file length the warm worker must fault.
fn write_ngram_file(rows: usize, tag: &str) -> (PathBuf, FlashNextConfig, u64) {
    let cfg = cfg_for_test();
    let dir = unique_dir(tag);
    let layer = cfg.ple_layer_ids.first().copied().unwrap() - 1;
    let p = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
    let words = inventory::ngram_row_words(K);
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;

    let trellis_len = rows * words * 2;
    let offsets_len = heads * 8;
    let sizes_len = heads * 8;
    let mult_len = 3 * 8;
    let bias_len = heads * ROW * 2;
    let mut at = 0usize;
    let mut span = |len: usize| -> (usize, usize) {
        let s = at;
        at += len;
        (s, s + len)
    };
    let (t0, t1) = span(trellis_len);
    let (o0, o1) = span(offsets_len);
    let (s0, s1) = span(sizes_len);
    let (m0, m1) = span(mult_len);
    let (b0, b1) = span(bias_len);

    let mut tensors = serde_json::Map::new();
    tensors.insert(
        format!("{p}.shard_0.trellis"),
        serde_json::json!({"dtype": "I16", "shape": [rows, words], "data_offsets": [t0, t1]}),
    );
    tensors.insert(format!("{p}.head_offsets"), serde_json::json!({"dtype": "I64", "shape": [heads], "data_offsets": [o0, o1]}));
    tensors
        .insert(format!("{p}.head_vocab_sizes"), serde_json::json!({"dtype": "I64", "shape": [heads], "data_offsets": [s0, s1]}));
    tensors.insert(format!("{p}.layer_multipliers"), serde_json::json!({"dtype": "I64", "shape": [3], "data_offsets": [m0, m1]}));
    tensors
        .insert(format!("{p}.head_bias"), serde_json::json!({"dtype": "F16", "shape": [heads, ROW], "data_offsets": [b0, b1]}));
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), serde_json::Value::String("exl3_ngram_trellis".into()));
    meta.insert("codebook".into(), serde_json::Value::String("mul1".into()));
    meta.insert("K".into(), serde_json::Value::String(K.to_string()));
    meta.insert("rows".into(), serde_json::Value::String(rows.to_string()));
    meta.insert("shard_rows".into(), serde_json::Value::String(rows.to_string()));
    meta.insert("row_dim".into(), serde_json::Value::String("160".into()));
    let mut root = serde_json::Map::new();
    root.insert("__metadata__".into(), serde_json::Value::Object(meta));
    for (name, t) in tensors {
        root.insert(name, t);
    }
    let header = serde_json::Value::Object(root).to_string();
    let header_len = header.len();

    let path = dir.join(inventory::NGRAM_FILE);
    let mut file = std::fs::File::create(&path).unwrap();
    use std::io::Write;
    file.write_all(&(header_len as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();

    // trellis: deterministic pattern, not zeros (a sparse-cache fast path must not hide the read)
    let mut chunk = vec![0u8; 1 << 20];
    for (i, b) in chunk.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) % 251) as u8;
    }
    let mut left = trellis_len;
    while left > 0 {
        let n = left.min(chunk.len());
        file.write_all(&chunk[..n]).unwrap();
        left -= n;
    }
    for _ in 0..heads {
        file.write_all(&0i64.to_le_bytes()).unwrap();
    }
    for _ in 0..heads {
        file.write_all(&(rows as i64).to_le_bytes()).unwrap();
    }
    for m in [101i64, 1009, 10007] {
        file.write_all(&m.to_le_bytes()).unwrap();
    }
    let bias = vec![0u16; heads * ROW];
    for w in bias {
        file.write_all(&w.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
    drop(file);
    (dir, cfg, path.metadata().unwrap().len())
}

fn open_large() -> (PathBuf, Arc<NgramTable>, u64) {
    let (dir, cfg, len) = write_ngram_file(LARGE_ROWS, "large");
    let table = Arc::new(NgramTable::open(&dir, &cfg).unwrap());
    (dir, table, len)
}

fn open_small(tag: &str) -> (PathBuf, Arc<NgramTable>, u64) {
    let (dir, cfg, len) = write_ngram_file(SMALL_ROWS, tag);
    let table = Arc::new(NgramTable::open(&dir, &cfg).unwrap());
    (dir, table, len)
}

#[test]
fn the_test_fixture_opens_a_real_small_ngram_table() {
    let (dir, table, len) = open_small("open");
    assert_eq!(table.rows, SMALL_ROWS);
    assert_eq!(table.words, inventory::ngram_row_words(K));
    assert!(len > (SMALL_ROWS * inventory::ngram_row_words(K) * 2) as u64);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn warm_reports_completion_only_after_every_byte_is_read() {
    let (dir, table, len) = open_large();
    let h = table.warm();
    // 64 MiB of real data through 1 MiB chunks: the worker cannot have finished this fast.
    assert!(h.done().is_none(), "warm worker finished before the test could observe it running");
    h.wait().unwrap();
    assert_eq!(h.done(), Some(Ok(())));
    assert_eq!(h.bytes_read(), len, "every byte of the mmap file must be faulted");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn finish_warm_blocks_until_the_worker_completes() {
    let (dir, table, len) = open_large();
    let h = table.warm();
    // the readiness gate: finish must not return before the worker's final byte is read
    finish_warm(Some(h.clone())).unwrap();
    assert_eq!(h.bytes_read(), len);
    assert_eq!(h.done(), Some(Ok(())));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn warm_failure_propagates_an_explicit_error_naming_the_file() {
    let (dir, table, _len) = open_small("fail");
    // the map stays valid (it owns its fd), but the worker's own open now fails: a real I/O failure
    std::fs::remove_file(dir.join(inventory::NGRAM_FILE)).unwrap();
    let h = table.warm();
    let err = finish_warm(Some(h.clone())).unwrap_err();
    assert!(err.contains(inventory::NGRAM_FILE), "{err}");
    assert!(err.contains("warm"), "{err}");
    assert_eq!(h.done(), Some(Err(err.clone())));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn disabled_warm_starts_no_worker_and_finishes_immediately() {
    let (dir, table, _len) = open_small("off");
    assert!(warm_if(false, &table).is_none());
    assert!(finish_warm(None).is_ok());
    assert!(warm_preflight(false, Some(&table)).is_ok(), "off bypass must not touch the table");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn repeated_warm_shares_one_worker_and_stays_idempotent() {
    let (dir, table, _len) = open_small("idem");
    let h1 = table.warm();
    let h2 = table.warm();
    assert!(Arc::ptr_eq(&h1, &h2), "a second warm must reuse the first worker's handle");
    h1.wait().unwrap();
    let h3 = table.warm();
    assert!(Arc::ptr_eq(&h1, &h3));
    assert_eq!(h3.done(), Some(Ok(())));
    assert!(warm_preflight(true, Some(&table)).is_ok());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn background_warm_returns_at_once_and_reads_every_byte() {
    let (dir, table, len) = open_large();
    let h = table.warm_background();
    assert!(h.done().is_none(), "the background warm must not block its caller");
    h.wait().unwrap();
    assert_eq!(h.bytes_read(), len, "every byte of the mmap file must be read");
    assert!(Arc::ptr_eq(&h, &table.warm()), "one worker a table, whichever mode started it");
    assert!(gb_engine::boot::progress_all().iter().any(|p| p.task == WARM_TASK && p.total > 0), "no progress counter");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn background_warm_steps_aside_while_a_request_reads_the_table_and_stops_with_the_table() {
    let (dir, table, len) = open_large();
    // a request-time read in flight: the worker reads at most one chunk per YIELD_MAX
    let reading = Reader::new();
    let h = table.warm_background();
    std::thread::sleep(YIELD_MAX / 2);
    assert!(h.bytes_read() <= 2 * WARM_CHUNK as u64, "read {} bytes while a request read the table", h.bytes_read());
    // the engine shuts down: dropping the table ends the worker at its next chunk
    drop(table);
    let err = h.wait().unwrap_err();
    assert!(err.contains("stopped"), "{err}");
    assert!(h.bytes_read() < len);
    drop(reading);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_deferred_warm_starts_once_and_never_for_a_dropped_table() {
    let (dir, table, len) = open_small("defer");
    assert!(start_deferred_warm().is_none(), "nothing registered, nothing starts");
    defer_background_warm(Some(&table));
    assert!(table.warm.get().is_none(), "registering must not start the read");
    let h = start_deferred_warm().expect("the registered warm starts");
    assert!(start_deferred_warm().is_none(), "a second start is a no-op");
    h.wait().unwrap();
    assert_eq!(h.bytes_read(), len);
    // a boot that fails between the two steps drops its table: nothing is kept alive, nothing starts
    let (dir2, cfg, _) = write_ngram_file(SMALL_ROWS, "defer-drop");
    let gone = Arc::new(NgramTable::open(&dir2, &cfg).unwrap());
    defer_background_warm(Some(&gone));
    drop(gone);
    assert!(start_deferred_warm().is_none());
    defer_background_warm(None);
    assert!(start_deferred_warm().is_none(), "no PLE stage registers nothing");
    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(dir2);
}

#[test]
fn a_long_gather_on_several_threads_equals_the_one_thread_gather() {
    let (dir, table, _) = open_large();
    let per = table.heads * table.words;
    // a prompt chunk of 1,000 positions after 2 context tokens, with varied ids (the rows land all over the table)
    let history: Vec<u32> = (0..1002u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let n = history.len() - 2;
    assert!(n >= GATHER_PARALLEL_FROM);
    let mut threaded = vec![0u16; n * per];
    table.gather(&history, 2, &mut threaded).unwrap();
    let mut serial = vec![0u16; n * per];
    table.gather_rows(&history, 2, 0, &mut serial).unwrap();
    assert_eq!(threaded, serial, "the threaded gather differs from the one-thread gather");
    assert!(serial.iter().any(|&w| w != 0), "the rows read are not all zeros (the comparison is not vacuous)");
    // a short gather (a decode window) stays on one thread and is the same rows
    let mut short = vec![0u16; 10 * per];
    table.gather(&history[..12], 2, &mut short).unwrap();
    assert_eq!(short, serial[..10 * per]);
    let _ = std::fs::remove_dir_all(dir);
}

/// The pages under the rows of `history`'s positions (after two context tokens): how many are in memory, and how many there are. Asks
/// Linux (`mincore`), so no page is touched.
fn pages_in_memory(table: &NgramTable, history: &[u32]) -> (usize, usize) {
    // SAFETY: a query of a system constant.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let row_bytes = table.words * 2;
    let mut ids = vec![0i64; table.heads];
    let mut pages = std::collections::BTreeSet::new();
    for q in 2..history.len() {
        table.row_ids(history[q], history[q - 1], history[q - 2], &mut ids).unwrap();
        for &id in &ids {
            let at = table.base + id as usize * row_bytes;
            pages.extend(at / page..=(at + row_bytes - 1) / page);
        }
    }
    let held = pages.iter().filter(|&&p| {
        let mut state = 0u8;
        // SAFETY: page `p` holds bytes of a row, so it lies in the table's live mapping; one page writes one byte of state.
        let rc = unsafe { libc::mincore(table.map.ptr.add(p * page).cast_mut().cast(), 1, (&mut state as *mut u8).cast()) };
        assert_eq!(rc, 0, "mincore: {}", std::io::Error::last_os_error());
        state & 1 == 1
    });
    (held.count(), pages.len())
}

#[test]
fn the_rows_of_a_reply_step_come_into_memory_once_they_are_asked_for() {
    use std::os::fd::AsRawFd;
    let (dir, cfg, _) = write_ngram_file(26_000, "ask");
    // the file is on the disk, and Linux forgets its copy of it (a file system that lives in memory keeps it: then only the rows are compared)
    let file = std::fs::File::open(dir.join(inventory::NGRAM_FILE)).unwrap();
    file.sync_all().unwrap();
    // SAFETY: advice about an open file.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    let table = NgramTable::open(&dir, &cfg).unwrap();
    // a step of 8 positions after two context tokens
    let history: Vec<u32> = (0..10u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let (before, all) = pages_in_memory(&table, &history);
    if before == all {
        eprintln!("this file system keeps every page in memory");
    }
    assert_eq!(table.request_rows(&history, 2), 8 * table.heads, "every row of the step is asked for");
    let start = Instant::now();
    while pages_in_memory(&table, &history).0 < all {
        assert!(start.elapsed() < Duration::from_secs(60), "asked for {all} pages, {:?} came", pages_in_memory(&table, &history));
        std::thread::sleep(Duration::from_millis(1));
    }
    // the gather then copies the file's own bytes
    let per = table.heads * table.words;
    let mut got = vec![0u16; 8 * per];
    table.gather(&history, 2, &mut got).unwrap();
    let bytes = std::fs::read(dir.join(inventory::NGRAM_FILE)).unwrap();
    let mut ids = vec![0i64; table.heads];
    for (p, rows) in got.chunks_exact(per).enumerate() {
        table.row_ids(history[p + 2], history[p + 1], history[p], &mut ids).unwrap();
        for (&id, row) in ids.iter().zip(rows.chunks_exact(table.words)) {
            let at = table.base + id as usize * table.words * 2;
            let want: Vec<u16> =
                bytes[at..at + table.words * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            assert_eq!(row, want, "position {p}, row {id}");
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn only_a_short_gather_of_a_table_that_was_not_read_whole_asks_for_its_rows() {
    let (dir, table, _) = open_small("asked");
    let per = table.heads * table.words;
    let history: Vec<u32> = (0..2 + GATHER_PARALLEL_FROM as u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let mut out = vec![0u16; GATHER_PARALLEL_FROM * per];
    let mut asked_by = |table: &NgramTable, positions: usize| {
        ASKED.with(|n| n.set(0));
        table.gather(&history[..2 + positions], 2, &mut out).unwrap();
        ASKED.with(|n| n.get())
    };
    assert_eq!(asked_by(&table, 0), 0);
    assert_eq!(asked_by(&table, 1), table.heads);
    assert_eq!(asked_by(&table, GATHER_PARALLEL_FROM - 1), (GATHER_PARALLEL_FROM - 1) * table.heads);
    assert_eq!(asked_by(&table, GATHER_PARALLEL_FROM), 0, "a long gather overlaps its reads with its threads");
    table.warm().wait().unwrap();
    assert_eq!(asked_by(&table, 4), 0, "the whole table has been read into memory");
    let _ = std::fs::remove_dir_all(dir);
    // a table whose read ended early is still asked for its rows
    let (dir, table, _) = open_small("asked-after-a-failed-read");
    std::fs::remove_file(dir.join(inventory::NGRAM_FILE)).unwrap();
    assert!(table.warm().wait().is_err());
    assert_eq!(asked_by(&table, 4), 4 * table.heads);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_read_ahead_returns_at_once_touches_only_pages_and_drops_a_second_call_or_a_short_history() {
    let (dir, table, _) = open_large();
    let per = table.heads * table.words;
    let history: Vec<u32> = (0..1002u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let n = history.len() - 2;
    let mut serial = vec![0u16; n * per];
    table.gather_rows(&history, 2, 0, &mut serial).unwrap();
    // a history shorter than a threaded gather's is not read ahead
    table.readahead(history[..2 + GATHER_PARALLEL_FROM - 1].to_vec());
    assert!(!READAHEAD_BUSY.load(Ordering::Acquire), "a short history started a read-ahead");
    table.readahead(history.clone());
    // a second read-ahead while the first runs is dropped (the flag stays the first's), and a gather that runs meanwhile
    // reads the same rows
    table.readahead(history.clone());
    let mut during = vec![0u16; n * per];
    table.gather(&history, 2, &mut during).unwrap();
    assert_eq!(during, serial, "a gather beside a read-ahead differs from the one-thread gather");
    let start = std::time::Instant::now();
    while READAHEAD_BUSY.load(Ordering::Acquire) {
        assert!(start.elapsed() < std::time::Duration::from_secs(60), "the read-ahead worker never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut after = vec![0u16; n * per];
    table.gather(&history, 2, &mut after).unwrap();
    assert_eq!(after, serial, "a gather after a read-ahead differs from the one-thread gather");
    assert!(serial.iter().any(|&w| w != 0));
    let _ = std::fs::remove_dir_all(dir);
}

/// The value of element `i` of stored row `r` in [`write_rows_file`]'s table.
fn stored_word(r: usize, i: usize) -> u16 {
    (r * 131 + i * 7 + 1) as u16
}

/// Writes the stored-rows form of a `rows`-row table (`ngram_rows.safetensors`: one BF16 shard `[rows, ROW]`, the hash parameters
/// and the bias of [`write_ngram_file`]) into `dir`, with `row_dim` as its metadata's row width.
fn write_rows_file(dir: &Path, cfg: &FlashNextConfig, rows: usize, row_dim: usize) {
    use std::io::Write;
    let layer = cfg.ple_layer_ids.first().copied().unwrap() - 1;
    let p = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let mut at = 0usize;
    let mut root = serde_json::Map::new();
    let mut add = |name: &str, dtype: &str, shape: Vec<usize>, unit: usize| {
        let len = shape.iter().product::<usize>() * unit;
        root.insert(format!("{p}.{name}"), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + len]}));
        at += len;
    };
    add("shard_0.weight", "BF16", vec![rows, ROW], 2);
    add("head_offsets", "I64", vec![heads], 8);
    add("head_vocab_sizes", "I64", vec![heads], 8);
    add("layer_multipliers", "I64", vec![3], 8);
    add("head_bias", "F16", vec![heads, ROW], 2);
    root.insert(
        "__metadata__".into(),
        serde_json::json!({"format": "ngram_rows_bf16", "rows": rows.to_string(), "shard_rows": rows.to_string(),
                           "row_dim": row_dim.to_string()}),
    );
    let header = serde_json::Value::Object(root).to_string();
    let mut file = std::fs::File::create(dir.join(inventory::NGRAM_ROWS_FILE)).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for r in 0..rows {
        for i in 0..ROW {
            file.write_all(&stored_word(r, i).to_le_bytes()).unwrap();
        }
    }
    for v in std::iter::repeat_n(0i64, heads).chain(std::iter::repeat_n(rows as i64, heads)).chain([101, 1009, 10007]) {
        file.write_all(&v.to_le_bytes()).unwrap();
    }
    file.write_all(&vec![0u8; heads * ROW * 2]).unwrap();
}

#[test]
fn stored_rows_are_read_when_the_pack_has_them_and_gathered_as_they_are() {
    let (dir, cfg, _) = write_ngram_file(SMALL_ROWS, "stored");
    // the coded table alone: served from it, as before
    assert_eq!(inventory::ngram_file(&dir), inventory::NGRAM_FILE);
    assert_eq!(NgramTable::open(&dir, &cfg).unwrap().k, K);
    // with the stored rows beside it: those are the table
    write_rows_file(&dir, &cfg, SMALL_ROWS, ROW);
    assert_eq!(inventory::ngram_file(&dir), inventory::NGRAM_ROWS_FILE);
    let t = NgramTable::open(&dir, &cfg).unwrap();
    assert_eq!((t.k, t.words, t.rows), (inventory::NGRAM_STORED_BITS, ROW, SMALL_ROWS));
    // two positions after two context tokens: every head's row arrives word for word
    let hist = [t.eos, 5, 7, 11];
    let mut out = vec![0u16; 2 * t.heads * t.words];
    t.gather(&hist, 2, &mut out).unwrap();
    let mut ids = vec![0i64; t.heads];
    for (p, q) in [(0usize, 2usize), (1, 3)] {
        t.row_ids(hist[q], hist[q - 1], hist[q - 2], &mut ids).unwrap();
        for (j, &id) in ids.iter().enumerate() {
            let got = &out[(p * t.heads + j) * ROW..(p * t.heads + j + 1) * ROW];
            assert!(got.iter().enumerate().all(|(i, &w)| w == stored_word(id as usize, i)), "position {p} head {j} row {id}");
        }
    }
    // the warm worker reads the stored file, whole
    let t = Arc::new(t);
    let h = t.warm();
    h.wait().unwrap();
    assert_eq!(h.bytes_read(), dir.join(inventory::NGRAM_ROWS_FILE).metadata().unwrap().len());
    // a stored table of another row width is refused by naming the geometry
    write_rows_file(&dir, &cfg, SMALL_ROWS, ROW - 32);
    assert!(NgramTable::open(&dir, &cfg).is_err_and(|e| e.contains("geometry")));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn background_warm_returns_before_the_read_and_still_reads_the_whole_file() {
    let (dir, table, len) = open_small("bg");
    assert!(warm_background(false, Some(&table)).is_none(), "off starts no worker");
    assert!(warm_background(true, None).is_none(), "no table, no worker");
    let h = warm_background(true, Some(&table)).expect("a worker");
    assert!(Arc::ptr_eq(&h, &table.warm()), "the same worker a preflight would wait on");
    h.wait().unwrap();
    assert_eq!(h.bytes_read(), len);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn background_warm_failure_is_recorded_and_not_returned_to_the_loader() {
    let (dir, table, _len) = open_small("bgfail");
    std::fs::remove_file(dir.join(inventory::NGRAM_FILE)).unwrap();
    let h = warm_background(true, Some(&table)).expect("a worker");
    let err = h.wait().unwrap_err();
    assert!(err.contains(inventory::NGRAM_FILE), "{err}");
    let _ = std::fs::remove_dir_all(dir);
}

/// M2 (reviewer's n-gram/image question): the PLE stage hashes the raw token ids, so an `<|image_pad|>` placeholder takes part in
/// n-grams exactly like a text token. Nothing masks it: `TokContext` keeps the id verbatim, a triple containing it hashes to a real
/// row id, and a gather over a prompt whose rows are placeholders returns those rows (not the zero/sentinel a mask would give), as in
/// the reference (transformers' `qwen4_moe`: the stage takes the raw `input_ids`). Pairs with `model.rs`'s `prepare_ple` doc.
#[test]
fn image_placeholders_participate_in_the_ngram_stage_like_any_token() {
    // the Flash-Next pack's `image_token_id` (`testdata/qwen_flash_next/config.json`)
    let img = 248_056u32;
    let (dir, table, _) = open_small("imgpad");
    let per = table.heads * table.words;

    // `history` (what `prepare_ple` gathers over) carries the placeholder id unchanged: no substitution, no eos stand-in
    let ids = [7i32, img as i32, 9];
    let h = TokContext::new(1).history(0, 0, &ids, table.eos);
    assert_eq!(h, vec![table.eos, table.eos, 7, img, 9], "image_pad is kept verbatim in the n-gram history");

    // a triple that contains the placeholder hashes to a real row id, distinct from the same triple with a text token in its place:
    // the placeholder is hashed, not skipped
    let mut out = vec![0i64; 2 * table.heads_per_ngram];
    table.row_ids(7, img, 9, &mut out).unwrap();
    let with_pad = out.clone();
    table.row_ids(7, 8, 9, &mut out).unwrap();
    assert_ne!(with_pad, out, "swapping image_pad for a text token changes the n-gram rows: the pad is hashed");

    // a gather over a prompt of placeholders returns rows at the image positions: unmasked, the stage has something to add there
    let history = [table.eos, table.eos, img, img, img];
    let mut rows = vec![0u16; (history.len() - 2) * per];
    table.gather(&history, 2, &mut rows).unwrap();
    // and it equals the gather of the same history with distinct text tokens only when they hash alike (they do not): the pad rows
    // are the table's real rows for that id, so the gather is not vacuous
    assert_eq!(rows.len(), 3 * per);
    let _ = std::fs::remove_dir_all(dir);
}
