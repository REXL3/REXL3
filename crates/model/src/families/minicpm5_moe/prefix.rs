//! The pure-KV prefix cache of MiniCPM5-MoE.
//!
//! This model has no recurrent state at all, so a cached prefix is exactly its paged K/V rows. A snapshot slot is a piece
//! of host bookkeeping (length and arithmetic path) plus references the handle takes to the donor's pages
//! (`KvTables::retain_prefix`); there is no device snapshot arena. The only copy is the restore-side copy-on-write of a
//! partially filled trailing page: full pages are shared by reference and are never written again, while the private
//! partial page lets the resumed sequence overwrite the donor's foreign continuation. The copied page's tail at and
//! after the cut is scrubbed, so even a misuse cannot read the donor's continuation as context.
//!
//! Two safeguards carry over from the other families:
//!
//! * snapshots are bound to a namespace: pack fingerprint, the pinned prefill GEMM algorithm, the KV format and the
//!   page size, so bytes produced under one arithmetic/configuration are never found under another;
//! * only the `total > 128` pinned-GEMM prefill arm is cached (`path`). A short prompt's GEMV state is bit-different
//!   and is never snapshotted or looked up. The engine's keys carry the path id, so a cross-arm hit cannot occur in
//!   serving; the backend still re-checks the first resumed slice because `prefix_restore` cannot see the prompt.
//!
//! **The draft (M7).** The DSpark draft's context K and V ride in the SAME page ids (`dspark.rs`: the draft's page `i` is the
//! page with the target's id `i`), so a shared page carries the draft's rows for free and the partial page's copy-on-write copies
//! the draft's page with the target's. What a snapshot adds is one fact: whether the donor's draft context was the target's committed
//! length at the cut (`spec.rs`, `SlotBook`), recorded with the identity of the draft that made it ([`SnapshotArena::draft_ctx`]). A
//! restore resumes the draft's context only when the model's draft is that very draft (pack fingerprint, tap layers and page layout:
//! [`MiniCpm5MoeModel::draft_identity`]); otherwise the slot has the target's state and no draft context, and never drafts (plain
//! decoding: the draft's rows for a prefix cannot be rebuilt without running the target over it, which is what the cache saves). The
//! namespace carries the same identity, so a snapshot made with one draft is not even found by an engine with another or with none.

use super::model::{MiniCpm5MoeModel, PREFILL_GEMV_ROWS};
use crate::error::ModelError;
use crate::forward::HeadMode;
use crate::kvtables::BLOCK_TOKENS;
use gb_engine::prefix::{CacheBudget, Captured, PrefixCaps, PrefixHandle};

/// The prefill path id snapshots of this family carry. There is exactly one cacheable arithmetic: the pinned-GEMM arm.
pub const PATH_ID: u32 = 1;

/// What the planner is told one snapshot slot costs. The arena itself is zero bytes; one byte is the accounting
/// sentinel the shared window/pool planners require (they treat a zero-byte slot as a malformed budget). At one byte a
/// slot this is still the zero-MiB recurrent-state arena the architecture implies.
pub const SNAPSHOT_BYTES: u64 = 1;

/// The cacheable prefill path of a prompt of `total` rows: only the pinned-GEMM arm. The decision is by the whole
/// prompt's length, never by one slice's row count, exactly as `PrefillPath::for_prompt` decides the arithmetic.
pub fn path(total: usize) -> Option<u32> {
    (total > PREFILL_GEMV_ROWS).then_some(PATH_ID)
}

/// `(full pages, has a partial trailing page)` of a prefix of `len` tokens.
pub fn page_plan(len: usize) -> (usize, bool) {
    (len / BLOCK_TOKENS, len % BLOCK_TOKENS != 0)
}

fn check_fingerprint(fingerprint: &str) -> Result<(), ModelError> {
    let hex = fingerprint.strip_prefix("sha256:").unwrap_or("");
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(ModelError::Config(format!("a MiniCPM5-MoE prefix namespace needs a sha256 pack fingerprint, not `{fingerprint}`")))
    }
}

/// The namespace slot of an engine with no draft; with one it is the draft's identity (`SpecRig::identity`: the draft pack's
/// fingerprint, the tap layers, the page layout).
pub const NO_DRAFT: &str = "none";

/// The hash a snapshot's record keeps of the draft identity that made its draft context (FNV-1a 64, as the namespace's).
pub fn draft_key(identity: &str) -> u64 {
    identity.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// The namespace every cache key of this pack lives in. Every input that can change snapshot bytes or their meaning is
/// in the key string; the tokens themselves are chained by the engine's index. `draft` is the attached draft's identity
/// or [`NO_DRAFT`]: the draft's rows ride in the same pages, so a snapshot made under one draft is another draft's or no
/// draft's foreign bytes.
pub fn namespace_of(fingerprint: &str, pinned_algorithm: &str, draft: &str) -> Result<u64, ModelError> {
    check_fingerprint(fingerprint)?;
    let text = format!(
        "rexl3-minicpm5_moe-prefix-v2|family=minicpm5_moe|pack={fingerprint}|arith=exl3|pin={pinned_algorithm}|page={BLOCK_TOKENS}|kv=bf16|state=none|draft={draft}"
    );
    Ok(text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)))
}

/// The backend's declaration to the engine: namespace plus the exact physical budget the boot planned.
pub fn caps(arena: &SnapshotArena, fingerprint: &str, pinned_algorithm: &str, draft: &str) -> Result<PrefixCaps, ModelError> {
    Ok(PrefixCaps { namespace: namespace_of(fingerprint, pinned_algorithm, draft)?, budget: arena.budget })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapMeta {
    pub len: usize,
    pub path: u32,
}

/// Host bookkeeping for snapshot slots. No device allocation exists behind it: `allocated_bytes` is always zero.
#[derive(Debug)]
struct SlotBook {
    free: Vec<u32>,
    meta: Vec<Option<SnapMeta>>,
    /// Per snapshot id: the identity hash ([`draft_key`]) of the draft whose context was the target's committed length
    /// at the cut, `None` when there was no draft or its context was not valid.
    draft_ctx: Vec<Option<u64>>,
}

impl SlotBook {
    fn new(n: usize) -> Self {
        Self { free: (0..n as u32).rev().collect(), meta: vec![None; n], draft_ctx: vec![None; n] }
    }
    fn alloc(&mut self, meta: SnapMeta) -> Option<u32> {
        let id = self.free.pop()?;
        self.meta[id as usize] = Some(meta);
        Some(id)
    }
    fn free_slot(&mut self, id: u32) -> Result<(), ModelError> {
        let Some(slot) = self.meta.get_mut(id as usize) else {
            return Err(ModelError::Request(format!("prefix snapshot slot {id} does not exist")));
        };
        if slot.take().is_none() {
            return Err(ModelError::Request(format!("prefix snapshot slot {id} is already free")));
        }
        self.draft_ctx[id as usize] = None;
        self.free.push(id);
        Ok(())
    }
    fn meta(&self, id: u32) -> Option<SnapMeta> {
        self.meta.get(id as usize).copied().flatten()
    }
    fn free_count(&self) -> usize {
        self.free.len()
    }
}

/// The snapshot arena of a pure-attention model: slot metadata only. The KV pages are the entries' contents, held by
/// reference counts in `KvTables` rather than by copies here.
#[derive(Debug)]
pub struct SnapshotArena {
    slots: SlotBook,
    budget: CacheBudget,
}

impl SnapshotArena {
    pub fn new(budget: CacheBudget, page_bytes: u64) -> Result<Self, ModelError> {
        if !budget.enabled() {
            return Err(ModelError::Config("a MiniCPM5-MoE prefix arena needs at least one snapshot slot".into()));
        }
        if budget.snapshot_bytes != SNAPSHOT_BYTES {
            return Err(ModelError::Config(format!(
                "a MiniCPM5-MoE prefix snapshot is host bookkeeping only ({SNAPSHOT_BYTES} accounting byte), not {} bytes",
                budget.snapshot_bytes
            )));
        }
        if budget.page_bytes != page_bytes {
            return Err(ModelError::Config(format!(
                "the prefix cache page is {page_bytes} B of MiniCPM5-MoE KV, not {} B",
                budget.page_bytes
            )));
        }
        Ok(Self { slots: SlotBook::new(budget.snapshot_slots), budget })
    }

    pub fn free_count(&self) -> usize {
        self.slots.free_count()
    }
    pub fn meta(&self, snap: u32) -> Option<SnapMeta> {
        self.slots.meta(snap)
    }
    /// The identity hash of the draft whose context was valid at snapshot `snap`'s cut (`None`: no draft, or no valid context).
    pub fn draft_ctx(&self, snap: u32) -> Option<u64> {
        self.slots.draft_ctx.get(snap as usize).copied().flatten()
    }
    pub fn budget(&self) -> CacheBudget {
        self.budget
    }
    /// Device bytes held by the snapshot arena itself. This is deliberately zero for the whole life of the process:
    /// entries own KV page references, never copied recurrent state.
    pub fn allocated_bytes(&self) -> u64 {
        0
    }
}

/// Snapshot `slot` after exactly `len` prefill rows. The pages are retained, not copied; `Ok(None)` means no snapshot
/// slot was free and is not an error.
pub fn capture(m: &mut MiniCpm5MoeModel, a: &mut SnapshotArena, slot: usize, len: usize) -> Result<Option<Captured>, ModelError> {
    if slot >= m.opts.slots || len == 0 || len > m.opts.max_context {
        return Err(ModelError::Request(format!("prefix capture of slot {slot} at {len} tokens")));
    }
    let pages = len.div_ceil(BLOCK_TOKENS);
    if m.kv_tab.blocks_of(slot).len() < pages {
        return Err(ModelError::Request(format!(
            "prefix capture of slot {slot} at {len}: the slot holds {} pages for {pages}",
            m.kv_tab.blocks_of(slot).len()
        )));
    }
    let Some(id) = a.slots.alloc(SnapMeta { len, path: PATH_ID }) else { return Ok(None) };
    let pages = m.kv_tab.retain_prefix(slot, pages);
    // the draft's context rows of the prefix are in the retained pages (same page ids); whether they are valid is the book's word
    // at this very cut, and whose they are is the draft's identity
    a.slots.draft_ctx[id as usize] = if m.draft_context_is(slot, len) { m.draft_identity().map(draft_key) } else { None };
    Ok(Some(Captured { len, handle: PrefixHandle { snap: id, pages } }))
}

/// Copy the partially filled page `src` into the resumed slot's private page `dst`, then scrub the rows at and after
/// `len` in the copy. Whole pages are shared instead; this routine is never called for a page-aligned cut.
fn copy_page(m: &mut MiniCpm5MoeModel, src: usize, dst: usize, len: usize) -> Result<(), ModelError> {
    let rows = len % BLOCK_TOKENS;
    if rows == 0 {
        return Err(ModelError::Request("copy-on-write of a page-aligned prefix page".into()));
    }
    for kv in m.kv.iter_mut() {
        let bytes = gb_cuda::minicpm5_attn::KvPool::block_bytes();
        let row = bytes / BLOCK_TOKENS;
        kv.k.copy_within(dst * bytes, src * bytes, bytes, &m.stream)?;
        kv.v.copy_within(dst * bytes, src * bytes, bytes, &m.stream)?;
        kv.k.memset_range_async(dst * bytes + rows * row, (BLOCK_TOKENS - rows) * row, 0, &m.stream)?;
        kv.v.memset_range_async(dst * bytes + rows * row, (BLOCK_TOKENS - rows) * row, 0, &m.stream)?;
    }
    // the draft's page of the same id goes with the target's (its context pages are indexed by the target's page ids). The draft
    // never attends past the committed length, so the copy's tail needs no scrub.
    m.copy_draft_page(src, dst)?;
    Ok(())
}

/// Restore `slot` to the state after the entry's first `len` tokens: full pages adopted by reference, a partial
/// trailing page copied privately, no recurrent state at all. On an error the slot is empty.
pub fn restore(
    m: &mut MiniCpm5MoeModel,
    a: &SnapshotArena,
    slot: usize,
    handle: &PrefixHandle,
    len: usize,
) -> Result<(), ModelError> {
    if slot >= m.opts.slots {
        return Err(ModelError::Request(format!("prefix restore into slot {slot} of {}", m.opts.slots)));
    }
    let meta =
        a.meta(handle.snap).ok_or_else(|| ModelError::Request(format!("prefix snapshot slot {} is empty", handle.snap)))?;
    let pages = len.div_ceil(BLOCK_TOKENS);
    if meta.len != len || meta.path != PATH_ID || len == 0 || len > m.opts.max_context || handle.pages.len() != pages {
        return Err(ModelError::Request(format!(
            "prefix restore of slot {slot}: entry len/path/pages do not match the restore ({len} tokens, {} pages)",
            handle.pages.len()
        )));
    }
    if handle.pages.iter().any(|&p| p as usize >= m.kv_tab.total_blocks()) {
        return Err(ModelError::Request(format!("prefix restore of slot {slot}: a page id is outside the KV pool")));
    }
    // the draft's context comes back only from a snapshot that holds one of THIS model's draft (same pack, taps and layout)
    let adopt = a.draft_ctx(handle.snap).is_some() && a.draft_ctx(handle.snap) == m.draft_identity().map(draft_key);
    let (full, partial) = page_plan(len);
    m.release(slot);
    let result = (|| {
        m.kv_tab.adopt_shared(slot, &handle.pages[..full]);
        if partial {
            let dst = m.kv_tab.alloc_block(slot).map_err(|e| ModelError::Request(format!("{e:?}")))?;
            copy_page(m, handle.pages[full] as usize, dst as usize, len)?;
        }
        m.upload_table()?;
        m.flush()?;
        if adopt {
            // the shared pages and the copied one hold the draft's rows `0..len`: the slot's draft context is `len` rows
            m.adopt_draft_context(slot, len)?;
        }
        Ok(())
    })();
    if result.is_err() {
        m.release(slot);
        let _ = m.upload_table();
    }
    result
}

/// Release one handle exactly once: its metadata slot and its page references. Index eviction is the engine's side.
pub fn release(m: &mut MiniCpm5MoeModel, a: &mut SnapshotArena, handle: PrefixHandle) -> Result<(), ModelError> {
    a.slots.free_slot(handle.snap)?;
    m.kv_tab.release_pages(&handle.pages);
    Ok(())
}

/// A resumed slice ends at the next absolute chunk boundary, never at `done + chunk`, and at the first cut inside that
/// natural end. The boundary rule keeps a restore on the same absolute grid as a cold prefill.
pub fn slice_end(done: usize, total: usize, chunk: usize, cuts: &[usize]) -> usize {
    let natural = done.saturating_add(chunk - done % chunk).min(total);
    cuts.iter().copied().filter(|&c| c > done && c < natural).min().unwrap_or(natural)
}

pub struct SliceResult {
    pub end: usize,
    pub row: Option<crate::forward::Candidates>,
    pub captured: Vec<Captured>,
}

/// One backend slice's arguments; `prompt` is the entire prompt, not only the chunk.
pub struct SliceRequest<'a> {
    pub slot: usize,
    pub prompt: &'a [u32],
    pub done: usize,
    pub candidates: usize,
    pub cuts: &'a [usize],
    pub chunk: usize,
}

/// One slice that also snapshots at every planned cut it reaches. A cut at the prompt end is useless (a hit must be a
/// strict prefix), so captures happen only while `end < prompt.len()`; the engine plans its end cut one row earlier.
pub fn slice_with_cuts(
    m: &mut MiniCpm5MoeModel,
    a: &mut SnapshotArena,
    req: SliceRequest<'_>,
) -> Result<SliceResult, ModelError> {
    let SliceRequest { slot, prompt, done, candidates, cuts, chunk } = req;
    if prompt.is_empty() || done >= prompt.len() || slot >= m.opts.slots || cuts.windows(2).any(|w| w[0] >= w[1]) {
        return Err(ModelError::Request("invalid MiniCPM5-MoE prefill slice or unordered cuts".into()));
    }
    if done == 0 {
        m.release(slot);
    }
    let cuts = if path(prompt.len()).is_some() { cuts } else { &[] };
    let end = slice_end(done, prompt.len(), chunk.min(m.opts.prefill_rows).max(1), cuts);
    let ids = prompt[done..end].to_vec();
    let head = if end == prompt.len() { HeadMode::Candidates(candidates) } else { HeadMode::None };
    let row = m.prefill_chunk(slot, done, &ids, prompt.len(), head)?;
    let captured =
        if end < prompt.len() && cuts.contains(&end) { capture(m, a, slot, end)?.into_iter().collect() } else { Vec::new() };
    Ok(SliceResult { end, row, captured })
}

/// A small helper for the backend's uncached slice path: same absolute-grid end, no capture handling.
pub fn uncached_end(done: usize, total: usize, chunk: usize) -> usize {
    slice_end(done, total, chunk, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_pinned_gemm_arm_is_cacheable() {
        assert_eq!(path(0), None);
        assert_eq!(path(PREFILL_GEMV_ROWS), None);
        assert_eq!(path(PREFILL_GEMV_ROWS + 1), Some(PATH_ID));
        assert_eq!(super::super::model::PrefillPath::for_prompt(PREFILL_GEMV_ROWS), super::super::model::PrefillPath::Gemv);
        assert_eq!(super::super::model::PrefillPath::for_prompt(PREFILL_GEMV_ROWS + 1), super::super::model::PrefillPath::Gemm);
    }

    #[test]
    fn page_plans_and_slice_ends_are_the_prefix_rules() {
        assert_eq!(page_plan(255), (0, true));
        assert_eq!(page_plan(256), (1, false));
        assert_eq!(page_plan(257), (1, true));
        assert_eq!(slice_end(0, 1000, 256, &[]), 256);
        assert_eq!(slice_end(100, 1000, 256, &[]), 256);
        assert_eq!(slice_end(256, 1000, 256, &[]), 512);
        assert_eq!(slice_end(100, 1000, 256, &[200, 700]), 200);
        assert_eq!(slice_end(200, 1000, 256, &[200, 700]), 256);
        assert_eq!(slice_end(900, 1000, 256, &[]), 1000);
    }

    #[test]
    fn the_namespace_is_pack_algorithm_format_and_draft_bound() {
        let fp = format!("sha256:{}", "ab".repeat(32));
        let a = namespace_of(&fp, "algo 67, split-K 1", NO_DRAFT).unwrap();
        assert_eq!(a, namespace_of(&fp, "algo 67, split-K 1", NO_DRAFT).unwrap());
        assert_ne!(a, namespace_of(&fp, "algo 21, split-K 1", NO_DRAFT).unwrap());
        assert_ne!(a, namespace_of(&fp, "algo 67, split-K 1", "dspark|pack=x|taps=[1, 7]|kv=bf16|page=1310720").unwrap());
        let other = format!("sha256:{}", "cd".repeat(32));
        assert_ne!(a, namespace_of(&other, "algo 67, split-K 1", NO_DRAFT).unwrap());
        assert!(namespace_of("not-a-fingerprint", "algo 67", NO_DRAFT).is_err());
    }

    #[test]
    fn the_snapshot_arena_is_host_bookkeeping_only() {
        let budget = CacheBudget { snapshot_slots: 2, page_blocks: 8, snapshot_bytes: SNAPSHOT_BYTES, page_bytes: 7_340_032 };
        let mut a = SnapshotArena::new(budget, 7_340_032).unwrap();
        assert_eq!(a.allocated_bytes(), 0);
        assert_eq!(a.free_count(), 2);
        let x = a.slots.alloc(SnapMeta { len: 300, path: PATH_ID }).unwrap();
        assert_eq!(a.meta(x), Some(SnapMeta { len: 300, path: PATH_ID }));
        a.slots.free_slot(x).unwrap();
        assert!(a.slots.free_slot(x).is_err(), "a double release is an error, not a second free");
        assert_eq!(a.free_count(), 2);
        assert!(SnapshotArena::new(CacheBudget { snapshot_bytes: 4096, ..budget }, 7_340_032).is_err());
    }
}
