//! The NemoChonk prefix cache's store: a slot's state at a cut.
//!
//! The state a prefill of `len` tokens leaves in a slot is (1) per Gated DeltaProduct block the slot's fp32 recurrence state and its
//! BF16 conv history (this rank's heads, [`super::split::Share`]), and (2) per sparse-attention layer the attention and indexer-key
//! rows of positions `0..len` (pages of [`nck_dsa::PAGE`] positions). [`Forward::snapshot`] copies (1) into a snapshot slot of a
//! [`SnapshotStore`] and the first `ceil(len / 256)` pages of every layer into store pages; [`Forward::restore`] copies them back into a
//! slot and sets its position to `len`. The last page of a cut that is not a multiple of 256 is copied whole: its rows past `len` are
//! the donor's, and a row reads positions up to its own only and writes its own before any row reads it, so they are never read.
//!
//! **Exact by construction.** The forward gives a row the same bits however the prompt is cut into calls (one arithmetic for every
//! row count and every cut), and a restored slot holds the bits a prefill of the cached prefix left: the continuation after a hit is
//! the continuation of a cold prompt cut at the hit. The backend's tests prove it on the synthetic trunk at cuts on and off a page,
//! across the indexer's 2,048-key selection, and through the engine.
//!
//! **Where the pages are.** By default the forward's attention cache is one identity table of whole-window slots (see `forward`) and the
//! store has pages of its own: a snapshot and a restore each copy the prefix (660 bytes a token a sparse-attention layer, 5,280 at the
//! model's eight: 173 MB at 32K tokens). With `--prefix-cache pool` ([`SnapshotStore::pooled`]) the store has none: the attention pages are
//! one pool, a snapshot takes a reference to the slot's pages, and a restore shares them and copies one page at most. `super::pool` has
//! that mode's invariant. The recurrent state is copied in both.

use super::forward::{shape, Forward, R};
use super::mtp_device::DeviceMtp;
use gb_cuda::nck_dsa::{self, KvRows};
use gb_cuda::rt::{DevBuf, Stream};

/// Snapshot slots and pages for one forward's prefix cache, allocated once.
pub struct SnapshotStore {
    /// Per Gated DeltaProduct block, in block order: `[snapshots]` recurrence states and conv histories.
    states: Vec<(DevBuf, DevBuf)>,
    /// Per sparse-attention layer, in block order: `[pages]` attention pages and indexer-key pages.
    pages: Vec<(DevBuf, DevBuf)>,
    snapshots: usize,
    page_count: usize,
    free_snapshots: Vec<u32>,
    free_pages: Vec<u32>,
    /// The length each snapshot slot was taken at (0: free).
    lens: Vec<usize>,
    /// With the MTP drafter: `[pages]` of the block's own attention and indexer-key pages (the same page ids as the trunk's), and per
    /// snapshot slot the drafter's host state for the stream (`None`: the block had not seen the stream's prefix).
    mtp_pages: Option<(DevBuf, DevBuf)>,
    drafted: Vec<Option<DrafterSaved>>,
    /// The entries' pages are the forward's pool's: per snapshot slot, the pages it holds a reference to (empty: free).
    held: Option<Vec<Vec<u32>>>,
}

/// The MTP drafter's host state for one stream at a cut: the rows it has run (`done`), and the trunk's hidden rows and tokens it has
/// not (`super::backend::Drafter`).
#[derive(Clone, Debug, PartialEq)]
pub struct DrafterSaved {
    pub done: usize,
    pub pending: Vec<f32>,
    pub tokens: Vec<u32>,
}

/// A snapshot in a [`SnapshotStore`]: its slot and its pages in position order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub snap: u32,
    pub pages: Vec<u32>,
}

impl SnapshotStore {
    /// Bytes of one snapshot slot (every recurrence state and conv history of a sequence) for `f`'s blocks.
    pub fn snapshot_bytes(f: &Forward) -> u64 {
        f.blocks.iter().filter(|b| b.gdp_pools.is_some()).count() as u64
            * (f.share.state_elems() * 4 + f.share.history_elems() * 2) as u64
    }

    /// Bytes of one page of positions (every sparse-attention layer's attention and indexer-key page, and the MTP block's when `mtp` names
    /// the form of its K and V rows) for `f`'s blocks.
    pub fn page_bytes(f: &Forward, mtp: Option<KvRows>) -> u64 {
        let layers = f.blocks.iter().filter(|b| b.dsa.is_some()).count();
        let block = mtp.map_or(0, |rows| rows.page_bytes() + nck_dsa::IK_PAGE_BYTES);
        (layers * (nck_dsa::KV_PAGE_BYTES + nck_dsa::IK_PAGE_BYTES) + block) as u64
    }

    /// `snapshots` snapshot slots and `pages` pages for `f`'s blocks (and the MTP block's, with `mtp` the form of its K and V rows).
    pub fn new(f: &Forward, snapshots: usize, pages: usize, mtp: Option<KvRows>) -> R<Self> {
        let mut states = Vec::new();
        let mut kv = Vec::new();
        for b in &f.blocks {
            if b.gdp_pools.is_some() {
                states.push((
                    DevBuf::zeroed(snapshots.max(1) * f.share.state_elems() * 4)?,
                    DevBuf::zeroed(snapshots.max(1) * f.share.history_elems() * 2)?,
                ));
            }
            if b.dsa.is_some() {
                kv.push((
                    DevBuf::zeroed(pages.max(1) * nck_dsa::KV_PAGE_BYTES)?,
                    DevBuf::zeroed(pages.max(1) * nck_dsa::IK_PAGE_BYTES)?,
                ));
            }
        }
        Ok(Self {
            states,
            pages: kv,
            snapshots,
            page_count: pages,
            free_snapshots: (0..snapshots as u32).rev().collect(),
            free_pages: (0..pages as u32).rev().collect(),
            lens: vec![0; snapshots],
            mtp_pages: match mtp {
                Some(rows) => Some((
                    DevBuf::zeroed(pages.max(1) * rows.page_bytes())?,
                    DevBuf::zeroed(pages.max(1) * nck_dsa::IK_PAGE_BYTES)?,
                )),
                None => None,
            },
            drafted: vec![None; snapshots],
            held: None,
        })
    }

    /// `snapshots` snapshot slots for a forward whose attention pages are a pool: the entries hold references to its pages, and the store
    /// has no page of its own.
    pub fn pooled(f: &Forward, snapshots: usize) -> R<Self> {
        if !f.pooled() {
            return shape("a pool-page prefix cache over a forward whose slots own their pages".into());
        }
        let mut states = Vec::new();
        for _ in f.blocks.iter().filter(|b| b.gdp_pools.is_some()) {
            states.push((
                DevBuf::zeroed(snapshots.max(1) * f.share.state_elems() * 4)?,
                DevBuf::zeroed(snapshots.max(1) * f.share.history_elems() * 2)?,
            ));
        }
        Ok(Self {
            states,
            pages: Vec::new(),
            snapshots,
            page_count: 0,
            free_snapshots: (0..snapshots as u32).rev().collect(),
            free_pages: Vec::new(),
            lens: vec![0; snapshots],
            mtp_pages: None,
            drafted: vec![None; snapshots],
            held: Some(vec![Vec::new(); snapshots]),
        })
    }

    /// The pages each snapshot slot holds a reference to, of a pooled store.
    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<Vec<u32>> {
        self.held.clone().unwrap_or_default()
    }

    /// Whether snapshot slot `snap` holds the block's state.
    #[cfg(test)]
    pub(super) fn holds_block(&self, snap: usize) -> bool {
        self.drafted[snap].is_some()
    }

    /// Whether the entries' pages are the forward's pool's.
    pub fn is_pooled(&self) -> bool {
        self.held.is_some()
    }

    /// The first position a stream restored from snapshot `s` of `len` tokens writes (`super::pool`): the MTP block's first row it has
    /// not run, or `len` without the block's state.
    pub(super) fn first_write(&self, snap: usize, len: usize) -> usize {
        self.drafted[snap].as_ref().map_or(len, |d| d.done.min(len))
    }

    /// Host bytes of the drafter's states the snapshots hold (`memory::prefix_snapshot_host_bytes` each).
    pub fn host_bytes(&self) -> u64 {
        self.drafted.iter().flatten().map(|d| ((d.pending.len() + d.tokens.len()) * 4) as u64).sum()
    }

    /// Device bytes the store holds.
    pub fn bytes(&self) -> u64 {
        let s: usize = self.states.iter().map(|(a, b)| a.bytes() + b.bytes()).sum();
        let p: usize = self.pages.iter().chain(&self.mtp_pages).map(|(a, b)| a.bytes() + b.bytes()).sum();
        (s + p) as u64
    }

    pub fn snapshots(&self) -> usize {
        self.snapshots
    }

    pub fn pages(&self) -> usize {
        self.page_count
    }

    pub fn free_snapshots(&self) -> usize {
        self.free_snapshots.len()
    }

    pub fn free_pages(&self) -> usize {
        self.free_pages.len()
    }

    /// Gives a snapshot's slot and pages back. A snapshot that is not this store's (an id out of range, or already free) is refused
    /// by name and nothing is freed. Of a pooled store use [`Forward::release_snapshot`], which also drops the page references.
    pub fn release(&mut self, s: &Snapshot) -> R<()> {
        if self.is_pooled() {
            return shape(format!("snapshot {}: its pages are the forward's, which releases them", s.snap));
        }
        self.give_back(s)
    }

    fn give_back(&mut self, s: &Snapshot) -> R<()> {
        let snap_ok = (s.snap as usize) < self.snapshots && !self.free_snapshots.contains(&s.snap);
        let pages_ok = match &self.held {
            Some(h) => snap_ok && h[s.snap as usize] == s.pages,
            None => s.pages.iter().all(|&p| (p as usize) < self.page_count && !self.free_pages.contains(&p)),
        };
        if !snap_ok || !pages_ok {
            return shape(format!("snapshot {} with pages {:?} is not held by this store", s.snap, s.pages));
        }
        self.free_snapshots.push(s.snap);
        self.lens[s.snap as usize] = 0;
        self.drafted[s.snap as usize] = None;
        match &mut self.held {
            Some(h) => h[s.snap as usize].clear(),
            None => self.free_pages.extend(s.pages.iter().rev()),
        }
        Ok(())
    }
}

impl SnapshotStore {
    /// Adds the MTP block's state for `slot` to snapshot `s` (just taken of the same slot): its pages and the drafter's host state.
    /// The block runs on its own stream and waits for it after every part, so its pages are final when this is called.
    pub fn save_mtp(&mut self, st: &Stream, mtp: &DeviceMtp, slot: usize, s: &Snapshot, saved: DrafterSaved) -> R<()> {
        if self.is_pooled() {
            // the block's rows are in the pages the snapshot already references. The engine makes room for one copied page before a restore:
            // of a block so far behind that a restore would copy more, nothing is kept, and the streams restored run without its drafts
            let copied = s.pages.len() - saved.done.min(self.lens[s.snap as usize]) / nck_dsa::PAGE;
            self.drafted[s.snap as usize] = (copied <= 1).then_some(saved);
            return Ok(());
        }
        let Some((kv, ik)) = self.mtp_pages.as_mut() else {
            return shape("this store keeps no MTP pages".into());
        };
        let row = mtp.window().div_ceil(nck_dsa::PAGE);
        for (i, &p) in s.pages.iter().enumerate() {
            let from = slot * row + i;
            let (kb, ib) = (mtp.kv_rows().page_bytes(), nck_dsa::IK_PAGE_BYTES);
            kv.copy_from_at(p as usize * kb, &mtp.kv_pages, from * kb, kb, st)?;
            ik.copy_from_at(p as usize * ib, &mtp.ik_pages, from * ib, ib, st)?;
        }
        self.drafted[s.snap as usize] = Some(saved);
        Ok(())
    }

    /// Copies snapshot `s`'s MTP pages into `slot` of the block and returns the drafter's host state; `None` (nothing copied) when the
    /// snapshot holds none. Of a pooled store only `copies` are copied, the pages the trunk's restore copied ([`Forward::restore`]).
    /// Waits for `st`, so the block (on its own stream) reads the copied pages.
    pub fn load_mtp(
        &self,
        st: &Stream,
        mtp: &mut DeviceMtp,
        slot: usize,
        s: &Snapshot,
        copies: &[(u32, u32)],
    ) -> R<Option<DrafterSaved>> {
        if self.is_pooled() {
            let Some(saved) = self.drafted.get(s.snap as usize).cloned().flatten() else { return Ok(None) };
            mtp.copy_pages(st, copies)?;
            st.sync()?;
            return Ok(Some(saved));
        }
        let (Some((kv, ik)), Some(saved)) = (self.mtp_pages.as_ref(), self.drafted.get(s.snap as usize).cloned().flatten())
        else {
            return Ok(None);
        };
        let row = mtp.window().div_ceil(nck_dsa::PAGE);
        for (i, &p) in s.pages.iter().enumerate() {
            let to = slot * row + i;
            let (kb, ib) = (mtp.kv_rows().page_bytes(), nck_dsa::IK_PAGE_BYTES);
            mtp.kv_pages.copy_from_at(to * kb, kv, p as usize * kb, kb, st)?;
            mtp.ik_pages.copy_from_at(to * ib, ik, p as usize * ib, ib, st)?;
        }
        st.sync()?;
        Ok(Some(saved))
    }
}

impl Forward<'_> {
    /// Pages of positions a slot owns in every sparse-attention layer (the identity table's row).
    fn slot_pages(&self) -> usize {
        self.window.div_ceil(nck_dsa::PAGE)
    }

    /// Copies `slot`'s state (it holds `pos[slot]` rows) into `store`. `None` when the store has no free snapshot slot or too few free
    /// pages (a capture that cannot be taken is skipped, not an error). The copies are queued on `st`, behind the calls that made the
    /// state; the slot may run on at once (later calls on `st` run after the copies). A pooled store takes references to the slot's pages
    /// instead of copying them, so only its snapshot slots can run out.
    pub fn snapshot(&mut self, st: &Stream, slot: usize, store: &mut SnapshotStore) -> R<Option<Snapshot>> {
        self.check_sound()?;
        if self.spec.as_ref().is_some_and(|sp| sp.awaiting()) {
            return shape("a verify window awaits its commit".into());
        }
        if slot >= self.slots {
            return shape(format!("slot {slot} of {}", self.slots));
        }
        let len = self.pos[slot];
        if len == 0 {
            return shape(format!("slot {slot} is empty: there is nothing to snapshot"));
        }
        let n = len.div_ceil(nck_dsa::PAGE);
        if store.is_pooled() != self.pooled() {
            return shape("a snapshot store and a forward that keep their pages in different places".into());
        }
        if store.free_snapshots.is_empty() || (!store.is_pooled() && store.free_pages.len() < n) {
            return Ok(None);
        }
        let snap = store.free_snapshots.pop().expect("checked");
        let pages: Vec<u32> = match (self.pool.as_mut(), store.held.as_mut()) {
            (Some(p), Some(h)) => {
                let pages = p.kv.retain_prefix(slot, n);
                h[snap as usize] = pages.clone();
                p.changed(false);
                pages
            }
            _ => (0..n).map(|_| store.free_pages.pop().expect("checked")).collect(),
        };
        let s = Snapshot { snap, pages };
        if let Err(e) = self.copy_out(st, slot, store, &s) {
            self.release_snapshot(store, &s).expect("taken from this store just now");
            return Err(e);
        }
        store.lens[snap as usize] = len;
        Ok(Some(s))
    }

    /// Gives a snapshot back to `store` ([`SnapshotStore::release`]) and, of a pooled store, its page references to the pool: the pages no
    /// slot and no other entry holds are free again. A snapshot that is not the store's is refused and nothing changes.
    pub fn release_snapshot(&mut self, store: &mut SnapshotStore, s: &Snapshot) -> R<()> {
        store.give_back(s)?;
        if let (true, Some(p)) = (store.is_pooled(), self.pool.as_mut()) {
            p.kv.release_pages(&s.pages);
            p.changed(false);
        }
        Ok(())
    }

    /// Puts `slot` in the state the snapshot's prefill of `len` tokens left: the recurrence state and conv history, the attention rows
    /// of positions `0..len`, position `len`. `len` must be the snapshot's length (its pages are `ceil(len / 256)`). The copies are queued
    /// on `st`. On an error the slot is left empty (position 0). Of a pooled store the slot shares every page below the first position it
    /// will write and gets a copy of the rest (`super::pool`): the `(from, to)` pages copied are returned, for the MTP block's rows of
    /// them ([`SnapshotStore::load_mtp`]). Empty otherwise.
    pub fn restore(&mut self, st: &Stream, slot: usize, store: &SnapshotStore, s: &Snapshot, len: usize) -> R<Vec<(u32, u32)>> {
        self.check_sound()?;
        if self.spec.as_ref().is_some_and(|sp| sp.awaiting()) {
            return shape("a verify window awaits its commit".into());
        }
        if slot >= self.slots {
            return shape(format!("slot {slot} of {}", self.slots));
        }
        if len == 0 || len > self.window || len.div_ceil(nck_dsa::PAGE) != s.pages.len() {
            return shape(format!("a restore of {len} tokens from a snapshot of {} pages", s.pages.len()));
        }
        let known = (s.snap as usize) < store.snapshots
            && match &store.held {
                Some(h) => h[s.snap as usize] == s.pages,
                None => s.pages.iter().all(|&p| (p as usize) < store.page_count),
            };
        if !known || store.is_pooled() != self.pooled() {
            return shape(format!("snapshot {} with pages {:?} is not in this store", s.snap, s.pages));
        }
        if store.lens[s.snap as usize] != len {
            return shape(format!("snapshot {} was taken at {} tokens, not {len}", s.snap, store.lens[s.snap as usize]));
        }
        self.pos[slot] = 0;
        if store.is_pooled() {
            let copies = self.adopt_pages(slot, &s.pages, store.first_write(s.snap as usize, len))?;
            let filled = self.copy_pages(st, &copies).and_then(|_| self.copy_in(st, slot, store, s));
            if let Err(e) = filled {
                self.free_slot(slot);
                return Err(e);
            }
            self.pos[slot] = len;
            return Ok(copies);
        }
        self.copy_in(st, slot, store, s)?;
        self.pos[slot] = len;
        Ok(Vec::new())
    }

    /// The slot's state into the snapshot's slot and pages (a pooled store has no pages: the recurrent state alone).
    fn copy_out(&self, st: &Stream, slot: usize, store: &mut SnapshotStore, s: &Snapshot) -> R<()> {
        let (sb, cb) = (self.share.state_elems() * 4, self.share.history_elems() * 2);
        let snap = s.snap as usize;
        let mut gi = 0;
        let mut di = 0;
        let row = self.slot_pages();
        for b in &self.blocks {
            if let Some((state, conv)) = &b.gdp_pools {
                let (ds, dc) = &mut store.states[gi];
                ds.copy_from_at(snap * sb, state, slot * sb, sb, st)?;
                dc.copy_from_at(snap * cb, conv, slot * cb, cb, st)?;
                gi += 1;
            }
            if let (false, Some(d)) = (store.is_pooled(), &b.dsa) {
                let (dk, di_) = &mut store.pages[di];
                for (i, &p) in s.pages.iter().enumerate() {
                    let from = slot * row + i;
                    dk.copy_from_at(
                        p as usize * nck_dsa::KV_PAGE_BYTES,
                        &d.kv_pages,
                        from * nck_dsa::KV_PAGE_BYTES,
                        nck_dsa::KV_PAGE_BYTES,
                        st,
                    )?;
                    di_.copy_from_at(
                        p as usize * nck_dsa::IK_PAGE_BYTES,
                        &d.ik_pages,
                        from * nck_dsa::IK_PAGE_BYTES,
                        nck_dsa::IK_PAGE_BYTES,
                        st,
                    )?;
                }
                di += 1;
            }
        }
        Ok(())
    }

    /// The snapshot's slot and pages into the slot's state.
    fn copy_in(&mut self, st: &Stream, slot: usize, store: &SnapshotStore, s: &Snapshot) -> R<()> {
        let (sb, cb) = (self.share.state_elems() * 4, self.share.history_elems() * 2);
        let snap = s.snap as usize;
        let row = self.slot_pages();
        let mut gi = 0;
        let mut di = 0;
        for b in &mut self.blocks {
            if let Some((state, conv)) = &mut b.gdp_pools {
                let (ss, sc) = &store.states[gi];
                state.copy_from_at(slot * sb, ss, snap * sb, sb, st)?;
                conv.copy_from_at(slot * cb, sc, snap * cb, cb, st)?;
                gi += 1;
            }
            if let (false, Some(d)) = (store.is_pooled(), &mut b.dsa) {
                let (sk, si) = &store.pages[di];
                for (i, &p) in s.pages.iter().enumerate() {
                    let to = slot * row + i;
                    d.kv_pages.copy_from_at(
                        to * nck_dsa::KV_PAGE_BYTES,
                        sk,
                        p as usize * nck_dsa::KV_PAGE_BYTES,
                        nck_dsa::KV_PAGE_BYTES,
                        st,
                    )?;
                    d.ik_pages.copy_from_at(
                        to * nck_dsa::IK_PAGE_BYTES,
                        si,
                        p as usize * nck_dsa::IK_PAGE_BYTES,
                        nck_dsa::IK_PAGE_BYTES,
                        st,
                    )?;
                }
                di += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::forward::tests::{assert_same, ids, run, small, Rng, WINDOW};
    use super::*;

    /// Every byte of `slot`'s state: each recurrence state and conv history, and each sparse-attention layer's attention and
    /// indexer-key pages up to the one that holds the slot's last row.
    fn slot_bytes(f: &Forward, st: &Stream, slot: usize) -> Vec<u8> {
        st.sync().unwrap();
        let (sb, cb) = (f.share.state_elems() * 4, f.share.history_elems() * 2);
        let (kv, ik) = (nck_dsa::KV_PAGE_BYTES, nck_dsa::IK_PAGE_BYTES);
        let pages = f.pos[slot].div_ceil(nck_dsa::PAGE);
        let row = f.slot_pages();
        let mut out = Vec::new();
        let mut take = |b: &DevBuf, off: usize, n: usize| {
            let mut v = vec![0u8; n];
            b.download_range(off, &mut v).unwrap();
            out.extend(v);
        };
        for b in &f.blocks {
            if let Some((s, c)) = &b.gdp_pools {
                take(s, slot * sb, sb);
                take(c, slot * cb, cb);
            }
            if let Some(d) = &b.dsa {
                take(&d.kv_pages, slot * row * kv, pages * kv);
                take(&d.ik_pages, slot * row * ik, pages * ik);
            }
        }
        out
    }

    fn same_bytes(what: &str, got: &[u8], want: &[u8]) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
            panic!("{what}: first difference at byte {i} of {}", got.len());
        }
    }

    /// The store holds what the memory model prices (`memory::prefix_snapshot_lines` a snapshot slot, `prefix_page_lines` a page,
    /// with and without the MTP block's), the figures the boot sizes the cache with.
    #[test]
    fn the_priced_store_bytes_equal_the_allocated_bytes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        use super::super::config::{DrafterKv, MtpShape};
        use super::super::memory::{prefix_page_lines, prefix_snapshot_lines};
        let snapshot: u64 = prefix_snapshot_lines(&cfg).iter().map(|l| l.1).sum();
        // the synthetic trunk carries no `mtp` block in its config; the real one's prices the block's pages
        let mut with_block = cfg.clone();
        with_block.mtp = super::super::forward::tests::model().mtp;
        for kv in [None, Some(DrafterKv::Fp8), Some(DrafterKv::Bf16)] {
            let (with_mtp, rows) = (kv.is_some(), kv.map(DrafterKv::rows));
            with_block.mtp = with_block.mtp.map(|m| MtpShape { kv: kv.unwrap_or_default(), ..m });
            let page: u64 = prefix_page_lines(&with_block, with_mtp).iter().map(|l| l.1).sum();
            assert_eq!((SnapshotStore::snapshot_bytes(&f), SnapshotStore::page_bytes(&f, rows)), (snapshot, page));
            for (snapshots, pages) in [(1usize, 1usize), (2, 32), (5, 7)] {
                let store = SnapshotStore::new(&f, snapshots, pages, rows).unwrap();
                let want = snapshots as u64 * snapshot + pages as u64 * page;
                assert_eq!(store.bytes(), want, "{snapshots} snapshots, {pages} pages, drafter {with_mtp}");
            }
        }
    }

    /// A snapshot inside a page and past the indexer's 2,048-key selection, restored into another slot, holds the donor's bytes (every
    /// recurrence state, conv history and attention page); the donor advanced without the snapshot and the restored slot advanced from it
    /// give the same logits and end with the same bytes. A snapshot or a restore while a verify window awaits its commit is refused, and
    /// the store's books balance.
    #[test]
    fn a_restored_slot_holds_and_advances_to_the_donors_bytes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 3, WINDOW).unwrap();
        let mut r = Rng(0x6e6d_6809);
        let p = ids(&mut r, 2700);
        let mut store = SnapshotStore::new(&f, 2, 32, None).unwrap();
        run(&mut f, &st, &p[..2100], 0, &[128]);
        let s = f.snapshot(&st, 0, &mut store).unwrap().expect("room in the store");
        assert_eq!(s.pages.len(), 9);
        assert_eq!((store.free_snapshots(), store.free_pages()), (1, 23));
        let at_cut = slot_bytes(&f, &st, 0);
        // another sequence first in the slot it is restored into: nothing of it may survive the restore
        run(&mut f, &st, &ids(&mut r, 700), 1, &[128]);
        f.restore(&st, 1, &store, &s, 2100).unwrap();
        assert_eq!(f.position(1), 2100);
        same_bytes("the restored slot at the cut", &slot_bytes(&f, &st, 1), &at_cut);
        let donor = run(&mut f, &st, &p[2100..], 0, &[37]);
        let restored = run(&mut f, &st, &p[2100..], 1, &[128]);
        assert_same("logits after the cut", &restored, &donor);
        same_bytes("the two slots after 600 more rows", &slot_bytes(&f, &st, 1), &slot_bytes(&f, &st, 0));
        // an open verify window refuses both
        f.enable_verify(8).unwrap();
        f.verify(&st, &p[..3], &[3], &[2]).unwrap();
        assert!(f.snapshot(&st, 0, &mut store).is_err());
        assert!(f.restore(&st, 2, &store, &s, 2100).is_err());
        f.commit(&st, &[0]).unwrap();
        // a wrong length is refused, on another page count and on the same one
        assert!(f.restore(&st, 2, &store, &s, 1700).is_err());
        assert!(f.restore(&st, 2, &store, &s, 2099).is_err());
        store.release(&s).unwrap();
        assert_eq!((store.free_snapshots(), store.free_pages()), (2, 32));
        assert!(store.release(&s).is_err(), "released twice");
    }

    use crate::families::nemochonk::forward::tests::also_on_flash;
    also_on_flash! {
        the_priced_store_bytes_equal_the_allocated_bytes,
        a_restored_slot_holds_and_advances_to_the_donors_bytes,
    }
}
