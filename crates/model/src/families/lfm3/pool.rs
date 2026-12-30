//! The shared page pool of `--prefix-cache pool`: cached prompts live in the KV pool's idle pages.
//!
//! In every other mode a slot owns `ceil(window / 256)` pages of each full-attention layer from the start (an identity block table) and
//! the prefix cache copies them into a region of its own, one whole window an entry (`super::backend`). With a [`PagePool`] the same
//! buffers are one pool: a slot takes a page when a row is about to be written there, a prefix-cache entry holds references to the pages
//! its donor filled, and an idle entry's pages go back when a live request needs them (the engine's room step, `gb_engine::Engine`
//! `pool_room`; `docs/PREFIX_CACHE.md`, "The pool-page cache"). The books are `crate::kvtables`, shared with the other families, and the
//! kernels are the same ones: they read a page id from the block table, and never an entry past a row's position.
//!
//! **What an entry holds.** The full-attention pages by reference. The five sliding-window rings, the thirteen short-convolution states
//! and the draft's context ring are rewritten by every row, so they are copied, once an entry, as in the region cache.
//!
//! **The rows of an entry below its length never change while anyone holds a reference to their page.** A slot writes from its committed
//! length on, and an entry is taken at the slot's committed length, so the donor's later rows land behind the entry's. A restored slot
//! shares the full pages and gets a copy of a partial last page ([`KvTables::adopt_prefix`]). A page is written from its start again only
//! when its last holder has let it go.
//!
//! **The guard page.** The device's table names a page only for the positions a slot has taken; every other entry names one page past the
//! pool's last, which no slot and no entry can hold. No kernel reads those entries: a fault that did would find that page and never
//! another conversation's rows.
//!
//! **Order.** One stream runs every kernel of the model and the draft. A table is written on it before the pass that needs it is queued
//! and never inside a captured graph; the table's address is fixed, so the graphs captured over it stay valid.

use crate::kvtables::{pool_room_of, KvError, KvTables, BLOCK_TOKENS};
use crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS;

/// Pages of the pool's buffers beyond the pool: the page unmapped table entries name.
pub const GUARD_PAGES: usize = 1;

/// Which slot and which prefix-cache entry holds which page.
pub struct PagePool {
    kv: KvTables,
    /// The books changed since the device's table was written.
    stale: bool,
}

fn refused(e: KvError) -> String {
    match e {
        KvError::OutOfPages { slot, needed, free } => {
            format!("slot {slot} needs {needed} more pages and the pool has {free} free")
        }
        KvError::ContextTooLong { slot, tokens, max } => format!("slot {slot}: {tokens} positions in a table of {max}"),
    }
}

impl PagePool {
    /// The pages of a pool for `slots` windows of `max_pages` pages: the windows and one page more a slot. No slot is admitted past its
    /// window, so that page covers what the engine's room step claims for the rows a round writes ahead, and every claim fits once the
    /// entries have given way. While a slot is idle, its pages keep entries.
    pub fn pages(slots: usize, max_pages: usize) -> usize {
        slots * (max_pages + 1)
    }

    /// A pool for `slots` windows of `max_pages` pages, nothing held. The device's table must name the guard page everywhere
    /// ([`PagePool::empty_table`]).
    pub fn new(slots: usize, max_pages: usize) -> Self {
        Self { kv: KvTables::new(Self::pages(slots, max_pages), slots, max_pages), stale: false }
    }

    /// The table of a pool for `slots` windows of `max_pages` pages that nobody has taken a page of.
    pub fn empty_table(slots: usize, max_pages: usize) -> Vec<i32> {
        vec![Self::pages(slots, max_pages) as i32; slots * max_pages]
    }

    /// The pool as the engine's room step sees it (`gb_engine::Backend::prefix_pool_room`).
    pub fn room(&self) -> gb_engine::PoolRoom {
        pool_room_of(&self.kv, POOL_WRITE_AHEAD_MAX_TOKENS)
    }

    /// Takes the pages positions `0..tokens` of `slot` need that it does not hold yet. A refusal says what is missing and takes nothing.
    pub fn take(&mut self, slot: usize, tokens: usize) -> Result<(), String> {
        let had = self.kv.blocks_of(slot).len();
        self.kv.ensure(slot, tokens).map_err(refused)?;
        self.stale |= self.kv.blocks_of(slot).len() != had;
        Ok(())
    }

    /// Gives back every page `slot` holds.
    pub fn free_slot(&mut self, slot: usize) {
        self.stale |= !self.kv.blocks_of(slot).is_empty();
        self.kv.release(slot);
    }

    /// The pages of an entry of the first `len` tokens of `slot`, one more reference to each.
    pub fn retain(&mut self, slot: usize, len: usize) -> Result<Vec<u32>, String> {
        let (pages, held) = (len.div_ceil(BLOCK_TOKENS), self.kv.blocks_of(slot).len());
        if pages > held {
            return Err(format!("an entry of {len} tokens of slot {slot}, which holds {held} pages"));
        }
        Ok(self.kv.retain_prefix(slot, pages))
    }

    /// Drops an entry's references.
    pub fn release(&mut self, pages: &[u32]) {
        self.kv.release_pages(pages);
    }

    /// Starts `slot` over an entry of `len` tokens, giving back what it held. Returns the `(from, to)` pages whose rows the caller must
    /// copy before anything reads them. On a refusal the slot is empty.
    pub fn adopt(&mut self, slot: usize, pages: &[u32], len: usize) -> Result<Vec<(u32, u32)>, String> {
        self.free_slot(slot);
        let copies = self.kv.adopt_prefix(slot, pages, len).map_err(refused)?;
        self.stale = true;
        Ok(copies)
    }

    /// The device's table when it is out of date, the guard page for every entry nobody holds. The caller writes it and says so
    /// ([`PagePool::table_written`]).
    pub fn table_to_write(&self) -> Option<Vec<i32>> {
        let guard = self.kv.total_blocks() as i32;
        self.stale.then(|| self.kv.flat().into_iter().map(|p| if p < 0 { guard } else { p }).collect())
    }

    pub fn table_written(&mut self) {
        self.stale = false;
    }

    /// Checks the books against every holder: the slots and `entries` ([`KvTables::audit`]).
    pub fn audit<'a>(&'a self, entries: impl IntoIterator<Item = &'a [u32]>) -> Result<(), String> {
        self.kv.audit(entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = BLOCK_TOKENS;

    /// The table a caller writes now.
    fn written(p: &mut PagePool) -> Option<Vec<i32>> {
        let t = p.table_to_write();
        p.table_written();
        t
    }

    #[test]
    fn a_slot_takes_pages_as_it_grows_and_the_table_is_written_only_when_it_changed() {
        let mut p = PagePool::new(2, 4);
        assert_eq!(p.table_to_write(), None, "the empty table is the one the state was built with");
        p.take(0, P + 1).unwrap();
        assert_eq!(p.table_to_write(), p.table_to_write(), "until it is written");
        let t = written(&mut p).expect("two pages were taken");
        assert_eq!(&t[..2], &[0, 1]);
        assert_eq!(&t[2..], &PagePool::empty_table(2, 4)[2..], "all the rest is the guard page");
        p.take(0, P + 2).unwrap();
        assert_eq!(p.table_to_write(), None, "the same page: nothing to write");
        p.take(1, 4 * P).unwrap();
        assert!(written(&mut p).unwrap()[4..].iter().all(|&i| i < 10), "slot 1 has its whole window");
        assert!(p.take(1, 4 * P + 1).unwrap_err().contains("positions"), "past the window");
        p.free_slot(1);
        assert_eq!(written(&mut p).unwrap()[4..], [10; 4], "a freed slot names the guard page again");
        p.free_slot(1);
        assert_eq!(p.table_to_write(), None);
        p.audit([]).unwrap();
    }

    #[test]
    fn an_entry_outlives_its_slot_and_a_restore_shares_all_but_a_partial_last_page() {
        let mut p = PagePool::new(2, 4);
        p.take(0, 2 * P + 10).unwrap();
        assert!(p.retain(0, 3 * P + 1).is_err(), "no entry past what the slot has written");
        let e = p.retain(0, 2 * P + 10).unwrap();
        assert_eq!(e.len(), 3);
        p.free_slot(0);
        p.audit([e.as_slice()]).unwrap();
        assert_eq!(p.room().free_pages, 7, "the entry alone keeps its three pages");

        // the slot it goes into still holds a page, and the device has the table of that
        p.take(1, 1).unwrap();
        written(&mut p).unwrap();
        let copies = p.adopt(1, &e, 2 * P + 10).unwrap();
        assert_eq!(p.room().free_pages, 6, "the slot's old page is free again, the copy's is taken");
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].0, e[2], "the partial page is copied");
        assert!(!e.contains(&copies[0].1), "into a page of the slot's own");
        let t = p.table_to_write().expect("a restore changes the table");
        assert_eq!(&t[4..7], &[e[0] as i32, e[1] as i32, copies[0].1 as i32]);
        p.audit([e.as_slice()]).unwrap();

        // a cut on a page boundary shares everything, and into an empty slot it changes the table too
        let whole = p.retain(1, 2 * P).unwrap();
        written(&mut p).unwrap();
        assert!(p.adopt(0, &whole, 2 * P).unwrap().is_empty());
        assert_eq!(p.table_to_write().expect("two shared pages")[..4], [whole[0] as i32, whole[1] as i32, 10, 10]);
        p.audit([e.as_slice(), whole.as_slice()]).unwrap();
        p.release(&e);
        p.release(&whole);
        p.free_slot(0);
        p.free_slot(1);
        p.audit([]).unwrap();
        assert_eq!(p.room().free_pages, 10);
    }

    #[test]
    fn a_full_pool_refuses_and_changes_nothing() {
        let mut p = PagePool::new(2, 4);
        let mut entries = Vec::new();
        for len in [4 * P, 2 * P] {
            p.take(0, len).unwrap();
            entries.push(p.retain(0, len).unwrap());
            p.free_slot(0);
        }
        p.take(0, 4 * P).unwrap();
        assert_eq!(p.room().free_pages, 0, "two entries and a full window");
        assert!(p.take(1, 1).unwrap_err().contains("0 free"));
        assert!(p.adopt(1, &entries[0][..1], 5).is_err(), "no page for the copy");
        assert_eq!(p.room().slot_pages, [4, 0]);
        p.audit(entries.iter().map(Vec::as_slice)).unwrap();
        p.release(&entries[0]);
        p.take(1, 4 * P).unwrap();
        p.audit([entries[1].as_slice()]).unwrap();
    }

    /// Without entries, every claim the engine's room step can make for the live slots is met: a full window each and the write-ahead.
    #[test]
    fn the_pool_holds_every_slots_claim() {
        for (slots, max_pages) in [(1, 1024), (4, 1024), (8, 500), (32, 1024), (64, 2)] {
            let claim = (max_pages * P + POOL_WRITE_AHEAD_MAX_TOKENS).div_ceil(P);
            assert!(PagePool::pages(slots, max_pages) >= slots * claim, "{slots} slots of {max_pages} pages");
            let p = PagePool::new(slots, max_pages);
            assert_eq!(
                (p.room().pool_pages, p.room().free_pages),
                (PagePool::pages(slots, max_pages), PagePool::pages(slots, max_pages))
            );
            assert_eq!(p.room().write_ahead_tokens, POOL_WRITE_AHEAD_MAX_TOKENS);
        }
    }
}
