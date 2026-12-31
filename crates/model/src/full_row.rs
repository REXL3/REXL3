//! One row of a family's head output read back to the host as f32, bit-identical to the values its device top-k was cut from:
//! what the sampling penalties' exact fallback reads (`gb_engine::Backend::full_row`).
//!
//! **Exact widening.** Every family's head writes its logits in one of three types before its top-k, and every top-k kernel widens
//! the value it reports the same way: f32 as is, bf16 by putting its 16 bits on top of an f32 (`bf16 << 16`), f16 by the exact
//! binary16 -> binary32 conversion (every f16, subnormals and -0.0 included, is exactly an f32). [`widen`] does the same, so a
//! candidate's value equals the read row's value at its id bit for bit (the engine checks it).
//!
//! **Which row is still there.** A head buffer holds the rows of the last call that ran the head. Step rows are read from it
//! directly, because the engine samples them before it calls the backend again. A prompt's last row is not: the engine samples a
//! burst's prompts after one `prefill_slices` call that may run the head once per prompt, so a family downloads a finished prompt's
//! last row to the host as the head writes it, into [`HostRows`], and only for a slot whose request reads full rows (the engine says
//! which at admission, `Backend::watch_full_rows`). A family whose step runs several head passes keeps the step rows
//! that a later pass overwrites the same way ([`crate::head_rows`]). Nothing is planned or reserved on the device, and a slot nobody
//! watches makes no copy.
use gb_cuda::rt::{CudaError, DevBuf, Stream};

/// The element type of a head's logits rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowDtype {
    F32,
    F16,
    Bf16,
}

impl RowDtype {
    /// Bytes per element.
    pub const fn bytes(self) -> usize {
        match self {
            RowDtype::F32 => 4,
            RowDtype::F16 | RowDtype::Bf16 => 2,
        }
    }
}

/// Exact binary16 -> binary32 (what `__half2float` gives).
pub fn f16_to_f32(h: u16) -> f32 {
    gb_exl3::f16::f16_to_f64(h) as f32
}

/// The f32 values of `raw` (little-endian elements of `dtype`), widened exactly.
pub fn widen(raw: &[u8], dtype: RowDtype) -> Vec<f32> {
    match dtype {
        RowDtype::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        RowDtype::F16 => raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        RowDtype::Bf16 => {
            raw.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
        }
    }
}

/// Where one row sits in a row-major `[rows, stride]` buffer and how much of it is the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLayout {
    pub dtype: RowDtype,
    /// Elements between two rows (a padded head width).
    pub stride: usize,
    /// The leading elements of a row that are the vocabulary the sampler sees.
    pub valid: usize,
}

impl RowLayout {
    pub fn row_bytes(&self) -> usize {
        self.stride * self.dtype.bytes()
    }
    fn check(&self) {
        assert!(
            self.valid <= self.stride && self.valid > 0,
            "a row of {} valid elements in a stride of {}",
            self.valid,
            self.stride
        );
    }
}

/// Row `row` of `buf` laid out as `layout`, its valid part widened to f32. The caller has synchronised the stream that wrote it.
pub fn read_row(buf: &DevBuf, row: usize, layout: RowLayout) -> Result<Vec<f32>, CudaError> {
    layout.check();
    let mut raw = vec![0u8; layout.valid * layout.dtype.bytes()];
    buf.download_range(row * layout.row_bytes(), &mut raw)?;
    Ok(widen(&raw, layout.dtype))
}

/// Rows kept on the HOST, and only for the slots whose request reads full rows ([`HostRows::watch`], which the engine sets through
/// `Backend::watch_full_rows` when it admits a penalised request). A slot nobody watches costs nothing: no device memory is planned
/// or reserved for this, and [`HostRows::keep`] returns before touching the stream, so a request without penalties runs exactly the
/// path it ran before. A watched slot's row is downloaded (stream sync, widened) at the moment its head buffer would be overwritten;
/// GB10 memory is unified, so the few hundred KB a watched slot keeps on the host come out of the same pool as everything else.
/// Entries are `(slot, index)`: a prompt's last row is index 0; a family whose step runs several head passes keeps its step rows by
/// their row index.
#[derive(Debug, Default)]
pub struct HostRows {
    layout: Option<RowLayout>,
    watched: Vec<bool>,
    rows: Vec<Vec<Option<Vec<f32>>>>,
    copies: u64,
}

impl HostRows {
    /// Rows of `layout` for `slots` slots, none watched.
    pub fn new(slots: usize, layout: RowLayout) -> Self {
        layout.check();
        Self { layout: Some(layout), watched: vec![false; slots], rows: vec![Vec::new(); slots], copies: 0 }
    }

    pub fn layout(&self) -> Option<RowLayout> {
        self.layout
    }

    /// Whether `slot`'s request reads full rows. Turning it off drops the slot's rows.
    pub fn watch(&mut self, slot: usize, on: bool) {
        if let Some(w) = self.watched.get_mut(slot) {
            *w = on;
        }
        if !on {
            self.forget(slot);
        }
    }

    pub fn watched(&self, slot: usize) -> bool {
        self.watched.get(slot).copied().unwrap_or(false)
    }

    /// Whether any slot is watched (a family skips even its row bookkeeping when none is).
    pub fn any(&self) -> bool {
        self.watched.iter().any(|&w| w)
    }

    /// Host copies made since the backend was built: zero for as long as no slot is watched.
    pub fn copies(&self) -> u64 {
        self.copies
    }

    /// Keep entry `(slot, i)` from `fetch` when `slot` is watched; otherwise do nothing (`fetch` is never called). Returns whether a
    /// row was kept.
    pub fn keep_with<E>(&mut self, slot: usize, i: usize, fetch: impl FnOnce() -> Result<Vec<f32>, E>) -> Result<bool, E> {
        if !self.watched(slot) {
            return Ok(false);
        }
        let v = fetch()?;
        let r = &mut self.rows[slot];
        if r.len() <= i {
            r.resize(i + 1, None);
        }
        r[i] = Some(v);
        self.copies += 1;
        Ok(true)
    }

    /// Keep row `src_row` of `src` (laid out as these rows) as entry `(slot, i)` when `slot` is watched: synchronises `stream` (it
    /// wrote the row) and downloads it. Nothing at all happens for a slot that is not watched.
    pub fn keep(&mut self, slot: usize, i: usize, src: &DevBuf, src_row: usize, stream: &Stream) -> Result<bool, CudaError> {
        let Some(layout) = self.layout else { return Ok(false) };
        self.keep_with(slot, i, || {
            stream.sync()?;
            read_row(src, src_row, layout)
        })
    }

    /// Drop `slot`'s rows (its sequence ended or restarted); whether it is watched does not change.
    pub fn forget(&mut self, slot: usize) {
        if let Some(r) = self.rows.get_mut(slot) {
            r.clear();
        }
    }

    /// Drop the entries of `slot` from index `from` on (a new step's rows replace the last step's).
    pub fn forget_from(&mut self, slot: usize, from: usize) {
        if let Some(r) = self.rows.get_mut(slot) {
            r.truncate(from);
        }
    }

    /// Entry `(slot, i)`: `Err` names why there is none (the slot is not watched, or nothing was kept there).
    pub fn get(&self, slot: usize, i: usize) -> Result<Vec<f32>, String> {
        if !self.watched(slot) {
            return Err(format!("slot {slot}'s request did not ask for full rows (Backend::watch_full_rows)"));
        }
        self.rows
            .get(slot)
            .and_then(|r| r.get(i))
            .and_then(|v| v.clone())
            .ok_or_else(|| format!("no row {i} kept for slot {slot}"))
    }
}

/// The slot and head-buffer rows of each request of a backend's last step (`RowBatch::seq_rows`), recorded only while some slot is
/// watched ([`HostRows::any`]).
pub type StepRows = Vec<(usize, Vec<usize>)>;

/// Record `reqs`' rows of a step into `last` when some slot is watched (else leave it empty: a step nobody reads costs nothing).
pub fn record_step<'a>(last: &mut StepRows, host: Option<&HostRows>, slots_rows: impl Iterator<Item = (usize, Vec<usize>)> + 'a) {
    last.clear();
    if host.is_some_and(HostRows::any) {
        last.extend(slots_rows);
    }
}

/// The head-buffer row that holds row `row` of request `req` of the last step, refused by name for a slot not watched.
pub fn step_row_at(last: &StepRows, host: Option<&HostRows>, req: usize, row: usize) -> Result<usize, String> {
    let (slot, rows) = last.get(req).ok_or_else(|| format!("no request {req} in the last step"))?;
    if !host.is_some_and(|h| h.watched(*slot)) {
        return Err(format!("slot {slot}'s request did not ask for full rows (Backend::watch_full_rows)"));
    }
    rows.get(row).copied().ok_or_else(|| format!("no row {row} of request {req} in the last step"))
}

/// The backend's answer to `Backend::full_row` from a reader's result: the row, or (logged with the reason, which the trait's
/// `&'static str` cannot carry) `unsupported`.
pub fn answer(
    family: &str,
    unsupported: &'static str,
    at: gb_engine::RowAt,
    got: Result<Vec<f32>, String>,
) -> gb_engine::FullRow {
    match got {
        Ok(v) => gb_engine::FullRow::Row(v),
        Err(why) => {
            eprintln!("rexl3 event=full_row_unavailable family={family} at={at:?} reason={why:?}");
            gb_engine::FullRow::Unsupported(unsupported)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_matches_the_device_conversions() {
        // bf16: the bits on top of an f32
        let b: Vec<u8> = [0x3F80u16, 0xBF80, 0x0001, 0x7F80, 0x8000].iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = widen(&b, RowDtype::Bf16);
        assert_eq!(w[0], 1.0);
        assert_eq!(w[1], -1.0);
        assert_eq!(w[2].to_bits(), 0x0001_0000);
        assert!(w[3].is_infinite());
        assert_eq!(w[4].to_bits(), 0x8000_0000, "-0.0 keeps its sign");
        // f16: exact, subnormals and -0.0 included
        for h in 0u16..=u16::MAX {
            let v = f16_to_f32(h);
            let e = (h >> 10) & 0x1F;
            if e == 31 && h & 0x3FF != 0 {
                assert!(v.is_nan());
                continue;
            }
            assert_eq!(gb_exl3::f16::f64_to_f16(v as f64), h, "f16 {h:#06x} round-trips through its f32");
        }
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        // f32: as is
        let f: Vec<u8> = [1.5f32, -2.25].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(widen(&f, RowDtype::F32), vec![1.5, -2.25]);
    }

    #[test]
    fn host_rows_copy_only_for_watched_slots() {
        let layout = RowLayout { dtype: RowDtype::F32, stride: 4, valid: 3 };
        let mut h = HostRows::new(3, layout);
        let mut fetched = 0;
        let mut fetch = |v: f32| {
            fetched += 1;
            Ok::<_, String>(vec![v; 3])
        };
        // no slot watched: nothing is fetched, nothing is kept, every read is refused by name
        for s in 0..3 {
            assert_eq!(h.keep_with(s, 0, || fetch(1.0)), Ok(false));
        }
        assert!(!h.any());
        assert_eq!(h.copies(), 0);
        assert!(h.get(0, 0).unwrap_err().contains("did not ask for full rows"));
        // slot 1 watched: only its rows are fetched
        h.watch(1, true);
        for s in 0..3 {
            let _ = h.keep_with(s, 0, || fetch(s as f32));
        }
        assert_eq!(h.copies(), 1);
        assert_eq!(h.get(1, 0).unwrap(), vec![1.0; 3]);
        assert!(h.get(1, 2).unwrap_err().contains("no row 2"));
        h.keep_with(1, 2, || fetch(7.0)).unwrap();
        h.forget_from(1, 1);
        assert!(h.get(1, 2).is_err());
        h.forget(1);
        assert!(h.get(1, 0).is_err(), "a restarted slot never reads its old row");
        h.keep_with(1, 0, || fetch(2.0)).unwrap();
        h.watch(1, false);
        h.watch(1, true);
        assert!(h.get(1, 0).is_err(), "unwatching drops the rows");
        assert_eq!(fetched, 3);
    }
}
