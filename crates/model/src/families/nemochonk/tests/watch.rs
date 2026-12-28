//! What the tests of the page pool (`super::super::pool`) watch of a running backend: its books, its guard page, and the rows nobody may
//! write again. A child module of the backend's, for its private fields.

use super::NemoChonkBackend;
use crate::kvtables::KvTables;
use gb_cuda::nck_dsa::{KvRows, ID, IK_PAGE_BYTES, KV_PAGE_BYTES, KV_ROW, PAGE};
use gb_cuda::rt::DevBuf;
use gb_sched::prefix::Captured;
use std::collections::{hash_map::DefaultHasher, BTreeMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// The rows of the entries below their `first_write`, of the pages somebody still holds.
#[derive(Default)]
pub(super) struct Frozen {
    pages: BTreeMap<u32, FrozenPage>,
    /// Pages found unchanged when their last holder let go.
    thawed: usize,
}

/// One page's: its generation, and of the trunk's buffers and of the block's how many of its first rows are an entry's, with their hash.
#[derive(Clone, Copy, PartialEq, Debug)]
struct FrozenPage {
    generation: u32,
    trunk: (usize, u64),
    block: (usize, u64),
}

impl NemoChonkBackend<'_> {
    /// The page pool's books.
    pub(in crate::families::nemochonk) fn pool_tables(&self) -> Option<&KvTables> {
        self.f.pool.as_ref().map(|p| &p.kv)
    }

    /// [`KvTables::audit`] of the page pool against the slots and the store's entries (captures not yet committed included), and the device's
    /// table, when it is up to date, against the books: every unmapped entry names the guard page.
    pub(in crate::families::nemochonk) fn audit_pool(&self) {
        let held = self.prefix.as_ref().map(|p| p.2.held()).unwrap_or_default();
        let pool = self.f.pool.as_ref().expect("a pool");
        pool.kv.audit(held.iter().map(Vec::as_slice)).unwrap();
        if !pool.stale {
            self.st.sync().unwrap();
            let guard = pool.kv.total_blocks() as i32;
            let books: Vec<i32> = pool.kv.flat().iter().map(|&p| if p < 0 { guard } else { p }).collect();
            let device = self.f.dsa.as_ref().expect("a pool's layers").table.ids.to_vec::<i32>().unwrap();
            assert_eq!(device, books, "the device's table is not the books'");
        }
    }

    /// Records the page pool's books after every change from now on.
    pub(in crate::families::nemochonk) fn trace_pool(&mut self) -> Arc<Mutex<Vec<u64>>> {
        self.f.pool.as_mut().expect("a pool").trace.insert(Default::default()).clone()
    }

    /// The buffers of the pool's pages: K and V rows, the bytes of one of them, and the indexer's keys. The trunk's layers' or the block's.
    fn page_buffers(&self, block: bool) -> Vec<(&DevBuf, usize, &DevBuf)> {
        if block {
            return self.drafter.iter().map(|d| (&d.mtp.kv_pages, d.mtp.kv_rows().row_bytes(), &d.mtp.ik_pages)).collect();
        }
        self.f.blocks.iter().filter_map(|b| b.dsa.as_ref()).map(|d| (&d.kv_pages, KV_ROW, &d.ik_pages)).collect()
    }

    /// A hash of the first `rows` positions of `page` in every buffer of the trunk or the block.
    fn rows_hash(&self, block: bool, page: u32, rows: usize) -> u64 {
        let mut h = DefaultHasher::new();
        if rows == 0 {
            return h.finish();
        }
        self.st.sync().unwrap();
        let mut take = |buf: &DevBuf, at: usize, bytes: usize| {
            let mut v = vec![0u8; bytes];
            buf.download_range(at, &mut v).unwrap();
            v.hash(&mut h);
        };
        for (kv, row, ik) in self.page_buffers(block) {
            let at = page as usize * IK_PAGE_BYTES;
            take(kv, page as usize * PAGE * row, rows * row);
            take(ik, at, rows * ID);
            take(ik, at + PAGE * ID, rows * 4);
        }
        h.finish()
    }

    /// Watches the rows of the entries captured from now on until the last holder of their page lets go of it.
    pub(in crate::families::nemochonk) fn watch_frozen_rows(&mut self) {
        self.frozen = Some(Frozen::default());
    }

    /// `page` as it was recorded, or `None` when nothing of it was (or of an earlier life of it).
    fn recorded(&self, page: u32) -> Option<FrozenPage> {
        let now = self.pool_tables()?.generation(page);
        self.frozen.as_ref()?.pages.get(&page).copied().filter(|p| p.generation == now)
    }

    fn assert_frozen(&self, page: u32, was: FrozenPage) {
        for (block, (rows, hash)) in [(false, was.trunk), (true, was.block)] {
            assert_eq!(
                self.rows_hash(block, page, rows),
                hash,
                "page {page}: a row of an entry changed (the block's: {block}): {was:?}"
            );
        }
    }

    /// Records the rows of a capture just taken, below its `first_write`. A page an earlier entry holds rows of must still hold them.
    pub(super) fn freeze(&mut self, c: &Captured) {
        let (true, Some(store)) = (self.frozen.is_some(), self.prefix.as_ref().map(|p| &p.2)) else { return };
        let (snap, pages) = (c.handle.snap as usize, &c.handle.pages);
        let (first_write, with_block) = (store.first_write(snap, c.len), store.holds_block(snap));
        for (i, &page) in pages.iter().enumerate() {
            let was = self.recorded(page);
            if let Some(was) = was {
                self.assert_frozen(page, was);
            }
            let rows = first_write.saturating_sub(i * PAGE).min(PAGE);
            let trunk = rows.max(was.map_or(0, |w| w.trunk.0));
            let block = (if with_block { rows } else { 0 }).max(was.map_or(0, |w| w.block.0));
            let now = FrozenPage {
                generation: self.pool_tables().expect("a pool").generation(page),
                trunk: (trunk, self.rows_hash(false, page, trunk)),
                block: (block, self.rows_hash(true, page, block)),
            };
            self.frozen.as_mut().expect("checked").pages.insert(page, now);
        }
    }

    /// A holder of `pages` is about to let go of them: the recorded rows of each page it is the last holder of must be what they were.
    pub(super) fn thaw(&mut self, pages: &[u32]) {
        for &page in pages {
            let last = self.pool_tables().is_some_and(|kv| kv.refcount(page) == 1);
            if let (true, Some(was)) = (last, self.recorded(page)) {
                self.assert_frozen(page, was);
                let f = self.frozen.as_mut().expect("recorded");
                f.pages.remove(&page);
                f.thawed += 1;
            }
        }
    }

    /// [`NemoChonkBackend::thaw`] of the pages `slot` holds.
    pub(super) fn thaw_slot(&mut self, slot: usize) {
        if self.frozen.is_some() && slot < self.slots {
            let pages = self.pool_tables().map(|kv| kv.blocks_of(slot).to_vec()).unwrap_or_default();
            self.thaw(&pages);
        }
    }

    /// Checks the pages still held as well; how many pages were checked, at their last release and now.
    pub(in crate::families::nemochonk) fn frozen_rows_held(&self) -> (usize, usize) {
        let f = self.frozen.as_ref().expect("watched");
        let held: Vec<(u32, FrozenPage)> = f.pages.keys().filter_map(|&p| Some((p, self.recorded(p)?))).collect();
        held.iter().for_each(|&(page, was)| self.assert_frozen(page, was));
        assert_eq!(held.len(), f.pages.len(), "a recorded page was freed unseen");
        (f.thawed, held.len())
    }

    /// Fills the pool's guard page with `byte` in every buffer.
    pub(in crate::families::nemochonk) fn fill_guard(&mut self, byte: u8) {
        let guard = self.pool_tables().expect("a pool").total_blocks();
        let bytes = DevBuf::from_slice(&vec![byte; KvRows::Bf16.page_bytes()]).unwrap();
        let st = &self.st;
        let fill = |buf: &mut DevBuf, page: usize| {
            assert_eq!(buf.bytes(), (guard + 1) * page, "the guard is the page after the pool's last");
            buf.copy_from_at(guard * page, &bytes, 0, page, st).unwrap();
        };
        for d in self.f.blocks.iter_mut().filter_map(|b| b.dsa.as_mut()) {
            fill(&mut d.kv_pages, KV_PAGE_BYTES);
            fill(&mut d.ik_pages, IK_PAGE_BYTES);
        }
        if let Some(d) = self.drafter.as_mut() {
            let page = d.mtp.kv_rows().page_bytes();
            fill(&mut d.mtp.kv_pages, page);
            fill(&mut d.mtp.ik_pages, IK_PAGE_BYTES);
        }
        st.sync().unwrap();
    }

    /// Whether every buffer's guard page still holds what [`NemoChonkBackend::fill_guard`] wrote.
    pub(in crate::families::nemochonk) fn guard_holds(&self, byte: u8) -> bool {
        self.st.sync().unwrap();
        let guard = self.pool_tables().expect("a pool").total_blocks();
        let all = [self.page_buffers(false), self.page_buffers(true)].concat();
        all.into_iter().flat_map(|(kv, row, ik)| [(kv, PAGE * row), (ik, IK_PAGE_BYTES)]).all(|(buf, page)| {
            let mut now = vec![0u8; page];
            buf.download_range(guard * page, &mut now).unwrap();
            now.iter().all(|&b| b == byte)
        })
    }
}
