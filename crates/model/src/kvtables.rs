//! Host-side bookkeeping for the paged KV cache: which pages each sequence slot owns.
//!
//! Pages are 256 tokens. A slot's table lists its pages in position order. Pages are taken from a shared pool as the
//! sequence grows and returned when it ends. The device sees a flat `[slots][max_blocks]` i32 table, -1 for unused.

use gb_sched::{BlockId, BlockPool};

pub const BLOCK_TOKENS: usize = 256;

pub struct KvTables {
    pool: BlockPool,
    tables: Vec<Vec<BlockId>>,
    pub max_blocks: usize,
    /// Per page, how many times it has been handed out ([`KvTables::generation`]).
    gens: Vec<u32>,
}

/// The pool-page prefix cache's view of a KV page table (`gb_engine::Backend::prefix_pool_room`): the pool's pages, the free ones, the pages
/// each slot's table holds (its own and those it shares by reference), and the write-ahead. A pure function of the table, so the host suite
/// can pin it. Shared by every family that keeps `--prefix-cache pool` entries in this table.
pub fn pool_room_of(kv: &KvTables, write_ahead_tokens: usize) -> gb_engine::PoolRoom {
    gb_engine::PoolRoom {
        page_tokens: BLOCK_TOKENS,
        pool_pages: kv.total_blocks(),
        free_pages: kv.free_blocks(),
        slot_pages: kv.slot_blocks(),
        write_ahead_tokens,
    }
}

/// The check a pool-page prefix cache runs before anything is allocated: a budget holds no pages of its own. A budget that did would have
/// the pool hold pages nobody may use.
pub fn refuse_own_pages(budget: &gb_engine::prefix::CacheBudget) -> Result<(), crate::error::ModelError> {
    if budget.page_blocks != 0 {
        return Err(crate::error::ModelError::Config(format!(
            "a pool-page prefix cache has no pages of its own, not {} (plan it with plan_memory_pool_cached)",
            budget.page_blocks
        )));
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub enum KvError {
    /// The pool has no free pages for this growth (callers pre-reserve via admission; this is the backstop).
    OutOfPages {
        slot: usize,
        needed: usize,
        free: usize,
    },
    ContextTooLong {
        slot: usize,
        tokens: usize,
        max: usize,
    },
}

impl KvTables {
    pub fn new(n_blocks: usize, slots: usize, max_blocks: usize) -> Self {
        Self {
            pool: BlockPool::new(n_blocks, BLOCK_TOKENS),
            tables: vec![Vec::new(); slots],
            max_blocks,
            gens: vec![0; n_blocks],
        }
    }

    /// How many times `block` has been taken from the pool. A page a prefix-cache entry holds is never freed, so its generation does not move
    /// while the entry lives; a page freed and handed out again under an entry that still names it (a reference-count bug) shows a new
    /// generation, which the entry's content digest catches.
    pub fn generation(&self, block: BlockId) -> u32 {
        self.gens.get(block as usize).copied().unwrap_or(0)
    }

    fn handed_out(&mut self, blocks: &[BlockId]) {
        for &b in blocks {
            if let Some(g) = self.gens.get_mut(b as usize) {
                *g = g.wrapping_add(1);
            }
        }
    }

    pub fn free_blocks(&self) -> usize {
        self.pool.free_blocks()
    }

    /// Pages in the pool, free or not.
    pub fn total_blocks(&self) -> usize {
        self.pool.total_blocks()
    }

    /// Pages each slot's table holds (its own and those it shares by reference), by slot.
    pub fn slot_blocks(&self) -> Vec<usize> {
        self.tables.iter().map(|t| t.len()).collect()
    }

    pub fn blocks_of(&self, slot: usize) -> &[BlockId] {
        &self.tables[slot]
    }

    /// Make sure `slot` has pages for positions `0..tokens`. Atomic: on failure nothing changes.
    pub fn ensure(&mut self, slot: usize, tokens: usize) -> Result<(), KvError> {
        let need = tokens.div_ceil(BLOCK_TOKENS);
        if need > self.max_blocks {
            return Err(KvError::ContextTooLong { slot, tokens, max: self.max_blocks * BLOCK_TOKENS });
        }
        let have = self.tables[slot].len();
        if need <= have {
            return Ok(());
        }
        match self.pool.alloc(need - have) {
            Some(b) => {
                self.handed_out(&b);
                self.tables[slot].extend(b);
                Ok(())
            }
            None => Err(KvError::OutOfPages { slot, needed: need - have, free: self.pool.free_blocks() }),
        }
    }

    /// Take a reference to the first `pages` pages of `slot`'s table (a prefix-cache entry keeps them alive after the slot is gone) and return
    /// them. The slot keeps its own references; a page is returned to the pool when the last holder lets go.
    pub fn retain_prefix(&mut self, slot: usize, pages: usize) -> Vec<BlockId> {
        let blocks: Vec<BlockId> = self.tables[slot][..pages].to_vec();
        self.pool.retain(&blocks);
        blocks
    }

    /// Drop references taken by [`KvTables::retain_prefix`] (an entry was evicted, a capture was discarded).
    pub fn release_pages(&mut self, blocks: &[BlockId]) {
        self.pool.release(blocks);
    }

    /// Start `slot`'s table with pages another holder owns: one more reference to each, in position order. The slot must be empty. The caller
    /// guarantees nothing writes to those pages through this slot (a prefix's full pages are never written again).
    pub fn adopt_shared(&mut self, slot: usize, blocks: &[BlockId]) {
        assert!(self.tables[slot].is_empty(), "adopting pages into a slot that holds some");
        self.pool.retain(blocks);
        self.tables[slot].extend_from_slice(blocks);
    }

    /// Append one fresh page to `slot`'s table and return it (the copy-on-write page of an adopted prefix). Fails when the pool is empty.
    pub fn alloc_block(&mut self, slot: usize) -> Result<BlockId, KvError> {
        if self.tables[slot].len() >= self.max_blocks {
            return Err(KvError::ContextTooLong {
                slot,
                tokens: (self.tables[slot].len() + 1) * BLOCK_TOKENS,
                max: self.max_blocks * BLOCK_TOKENS,
            });
        }
        match self.pool.alloc(1) {
            Some(b) => {
                self.handed_out(&b);
                self.tables[slot].push(b[0]);
                Ok(b[0])
            }
            None => Err(KvError::OutOfPages { slot, needed: 1, free: 0 }),
        }
    }

    /// Start `slot`, which must be empty, over a prefix whose pages other holders keep, the slot writing positions `first_write ..` from now
    /// on: the pages below the one that holds `first_write` by reference, a fresh page in the place of each of the rest. Returns the
    /// `(from, to)` pages whose rows the caller must copy before anything reads them. For a prefix of `len` tokens whose every layer has
    /// run all of it, `first_write` is `len`: the full pages are shared and a partial last page is copied. Atomic: on failure nothing
    /// changes and the slot stays empty.
    pub fn adopt_prefix(
        &mut self,
        slot: usize,
        pages: &[BlockId],
        first_write: usize,
    ) -> Result<Vec<(BlockId, BlockId)>, KvError> {
        if pages.len() > self.max_blocks {
            return Err(KvError::ContextTooLong {
                slot,
                tokens: pages.len() * BLOCK_TOKENS,
                max: self.max_blocks * BLOCK_TOKENS,
            });
        }
        let (shared, copied) = pages.split_at(pages.len().min(first_write / BLOCK_TOKENS));
        // the free pages first: nothing below can fail, and a page shared here is held, so never one of them
        let Some(fresh) = self.pool.alloc(copied.len()) else {
            return Err(KvError::OutOfPages { slot, needed: copied.len(), free: self.pool.free_blocks() });
        };
        self.handed_out(&fresh);
        self.adopt_shared(slot, shared);
        self.tables[slot].extend_from_slice(&fresh);
        Ok(copied.iter().copied().zip(fresh).collect())
    }

    /// References held on `block` (all slots and entries).
    pub fn refcount(&self, block: BlockId) -> u32 {
        self.pool.refcount(block)
    }

    /// Checks the books against every holder there is: the slots' tables and `entries`, the page lists taken with
    /// [`KvTables::retain_prefix`] and not released. Each page must have as many references as it has holders, no holder may name a page
    /// twice, and the pages nobody holds must be the free ones, so free and referenced pages together are the pool. `Err` names what is
    /// off (a leak, or a page freed under a holder). For the tests of the families whose prefix cache shares pages.
    pub fn audit<'a>(&'a self, entries: impl IntoIterator<Item = &'a [BlockId]>) -> Result<(), String> {
        let mut holders = vec![0u32; self.total_blocks()];
        for (i, pages) in self.tables.iter().map(Vec::as_slice).chain(entries).enumerate() {
            let mut seen = std::collections::BTreeSet::new();
            for &b in pages {
                let n = holders.get_mut(b as usize).ok_or_else(|| format!("holder {i}: page {b} is not the pool's"))?;
                if !seen.insert(b) {
                    return Err(format!("holder {i} names page {b} twice"));
                }
                *n += 1;
            }
        }
        if let Some(b) = (0..holders.len()).find(|&b| holders[b] != self.refcount(b as BlockId)) {
            return Err(format!("page {b} has {} references and {} holders", self.refcount(b as BlockId), holders[b]));
        }
        let unheld = holders.iter().filter(|&&n| n == 0).count();
        if unheld != self.free_blocks() {
            return Err(format!("{} pages are free and {unheld} have no holder", self.free_blocks()));
        }
        Ok(())
    }

    /// Give back every page of `slot`.
    pub fn release(&mut self, slot: usize) {
        let blocks = std::mem::take(&mut self.tables[slot]);
        self.pool.release(&blocks);
    }

    /// The device table: `[slots][max_blocks]`, unused entries -1.
    pub fn flat(&self) -> Vec<i32> {
        let mut v = vec![-1i32; self.tables.len() * self.max_blocks];
        for (s, t) in self.tables.iter().enumerate() {
            for (i, &b) in t.iter().enumerate() {
                v[s * self.max_blocks + i] = b as i32;
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_grow_and_return() {
        let mut t = KvTables::new(10, 3, 8);
        t.ensure(0, 1).unwrap();
        assert_eq!(t.blocks_of(0).len(), 1);
        t.ensure(0, 256).unwrap();
        assert_eq!(t.blocks_of(0).len(), 1, "256 tokens still fit one page");
        t.ensure(0, 257).unwrap();
        assert_eq!(t.blocks_of(0).len(), 2);
        t.ensure(1, 1000).unwrap(); // 4 pages
        assert_eq!(t.free_blocks(), 10 - 2 - 4);
        let flat = t.flat();
        assert_eq!(flat.len(), 3 * 8);
        assert_eq!(flat[2..8], [-1; 6]);
        assert_eq!(flat[8 + 4..16], [-1; 4]);
        // pages are distinct across slots
        let mut seen: Vec<i32> = flat.iter().copied().filter(|&b| b >= 0).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 6);
        t.release(0);
        assert_eq!(t.free_blocks(), 10 - 4);
        assert!(t.blocks_of(0).is_empty());
    }

    #[test]
    fn shared_pages_live_until_their_last_holder_lets_go() {
        let mut t = KvTables::new(8, 3, 8);
        t.ensure(0, 600).unwrap(); // 3 pages
        let kept = t.retain_prefix(0, 3); // an entry's references
        assert_eq!(kept.iter().map(|&b| t.refcount(b)).collect::<Vec<_>>(), vec![2, 2, 2]);
        // another sequence adopts the first two pages and gets a page of its own where the prefix's last page was partial
        t.adopt_shared(1, &kept[..2]);
        let fresh = t.alloc_block(1).unwrap();
        assert!(!kept.contains(&fresh));
        assert_eq!(t.blocks_of(1).len(), 3);
        assert_eq!((t.refcount(kept[0]), t.refcount(kept[1]), t.refcount(kept[2])), (3, 3, 2));
        // the donor goes away: nothing is freed, the entry and the other sequence still hold the pages
        t.release(0);
        assert_eq!((t.refcount(kept[0]), t.refcount(kept[1]), t.refcount(kept[2])), (2, 2, 1));
        assert_eq!(t.free_blocks(), 8 - 4);
        // the entry is evicted while the other sequence still runs: the page only the entry held goes back, the pages the sequence uses stay
        t.release_pages(&kept);
        assert_eq!((t.refcount(kept[0]), t.refcount(kept[1]), t.refcount(kept[2])), (1, 1, 0));
        assert_eq!(t.free_blocks(), 8 - 3);
        // the sequence ends: everything is back
        t.release(1);
        assert_eq!(t.free_blocks(), 8);
    }

    /// A prefix is adopted whole or not at all: the pages below the first position the slot writes are shared, each of the rest gets a fresh
    /// page, and a pool that cannot give them leaves the slot empty and every page as it was.
    #[test]
    fn a_prefix_is_adopted_whole_or_not_at_all() {
        let mut t = KvTables::new(8, 3, 4);
        t.ensure(0, 700).unwrap();
        let kept = t.retain_prefix(0, 3);
        t.release(0);
        // the positions a prefix of 700 tokens may be written from: past it, inside its last page, on a page boundary, a page behind
        for (first_write, shared) in [(768, 3), (700, 2), (512, 2), (511, 1), (0, 0)] {
            let free = t.free_blocks();
            let copies = t.adopt_prefix(1, &kept, first_write).unwrap();
            let now = t.blocks_of(1).to_vec();
            assert_eq!((now.len(), &now[..shared]), (3, &kept[..shared]), "written from {first_write}");
            assert_eq!(copies, kept[shared..].iter().copied().zip(now[shared..].iter().copied()).collect::<Vec<_>>());
            assert!(copies.iter().all(|&(from, to)| from != to && t.refcount(to) == 1));
            assert_eq!(t.free_blocks(), free - copies.len());
            assert_eq!(t.audit([kept.as_slice()]), Ok(()));
            t.release(1);
        }
        // one page free: two copies are refused with nothing taken and nothing shared, one copy fits
        t.ensure(2, 4 * 256).unwrap();
        let free = t.free_blocks();
        assert_eq!(free, 1);
        assert_eq!(t.adopt_prefix(1, &kept, 511), Err(KvError::OutOfPages { slot: 1, needed: 2, free }));
        assert_eq!((t.blocks_of(1).len(), t.free_blocks(), t.refcount(kept[0])), (0, free, 1));
        assert_eq!(t.audit([kept.as_slice()]), Ok(()));
        assert_eq!(t.adopt_prefix(1, &kept, 512).unwrap().len(), 1);
        t.release(1);
        let long = [kept.as_slice(), t.blocks_of(2)].concat();
        assert_eq!(t.adopt_prefix(1, &long, 0), Err(KvError::ContextTooLong { slot: 1, tokens: 7 * 256, max: 4 * 256 }));
        assert_eq!((t.blocks_of(1).len(), t.free_blocks()), (0, free));
    }

    #[test]
    fn an_audit_finds_a_leak_and_a_page_freed_under_its_holder() {
        let mut t = KvTables::new(6, 2, 4);
        t.ensure(0, 600).unwrap();
        let kept = t.retain_prefix(0, 2);
        t.adopt_shared(1, &kept[..1]);
        assert_eq!(t.audit([kept.as_slice()]), Ok(()));
        assert!(t.audit([]).unwrap_err().contains("references"), "an entry nobody remembers");
        assert!(t.audit([kept.as_slice(), &kept[..1]]).unwrap_err().contains("holders"), "an entry whose reference is gone");
        assert!(t.audit([&[kept[0], kept[0]][..]]).unwrap_err().contains("twice"));
        assert!(t.audit([&[9][..]]).unwrap_err().contains("not the pool's"));
        t.release(0);
        t.release(1);
        assert_eq!(t.audit([kept.as_slice()]), Ok(()));
        t.release_pages(&kept);
        assert_eq!((t.audit([]), t.free_blocks()), (Ok(()), 6));
    }

    #[test]
    fn failures_change_nothing() {
        let mut t = KvTables::new(3, 2, 4);
        t.ensure(0, 512).unwrap(); // 2 pages
        assert_eq!(t.ensure(1, 512), Err(KvError::OutOfPages { slot: 1, needed: 2, free: 1 }));
        assert!(t.blocks_of(1).is_empty());
        assert_eq!(t.free_blocks(), 1);
        assert_eq!(t.ensure(1, 4 * 256 + 1), Err(KvError::ContextTooLong { slot: 1, tokens: 1025, max: 1024 }));
    }

    /// A page's generation moves each time the pool hands it out, never while a holder keeps it: a page an entry retained keeps its
    /// generation as slots come and go, and one freed and handed out again shows a new one (what a prefix-cache digest reads).
    #[test]
    fn a_pages_generation_moves_only_when_it_is_handed_out_again() {
        let mut t = KvTables::new(2, 2, 4);
        t.ensure(0, 512).unwrap();
        let pages = t.blocks_of(0).to_vec();
        let g: Vec<u32> = pages.iter().map(|&b| t.generation(b)).collect();
        assert_eq!(g, vec![1, 1]);
        let kept = t.retain_prefix(0, 1);
        t.release(0);
        t.adopt_shared(1, &kept);
        assert_eq!(t.generation(kept[0]), 1, "retained and adopted: the same generation");
        t.release(1);
        t.release_pages(&kept);
        t.ensure(0, 512).unwrap();
        assert!(t.blocks_of(0).iter().all(|&b| t.generation(b) == 2), "freed and handed out again: a new generation");
        assert_eq!(t.alloc_block(1), Err(KvError::OutOfPages { slot: 1, needed: 1, free: 0 }));
        assert_eq!(t.generation(99), 0, "a page that does not exist");
    }
}
