//! The shared page pool of `--prefix-cache pool`: cached prompts live in the KV pool's idle pages.
//!
//! In every other mode a slot owns `ceil(window / 256)` pages of each sparse-attention layer from the start (an identity block table) and
//! the prefix cache copies pages into a region of its own (`super::prefix`). With a [`PagePool`] the same buffers are one pool: a slot takes
//! a page when a row is about to be written there, a prefix-cache entry holds references to the pages its donor filled, and an idle entry's
//! pages go back when a live request needs them (the engine's room step, `gb_engine::Engine` `pool_room`; `docs/PREFIX_CACHE.md`, "The
//! pool-page cache"). The bookkeeping is `crate::kvtables`, the planner `crate::plan::plan_memory_pool_cached_reserved`, both shared with
//! the other families. The kernels are the same ones: they read a page id from the block table, and never an entry past a row's position.
//!
//! **The invariant: the rows of an entry below its `first_write` never change while anyone holds a reference to their page.**
//! - The trunk writes positions `len ..` after a cut at `len`. The MTP block is one row behind: the row of the last token reads the token
//!   after it, so its rows from `DrafterSaved::done` (`len - 1` at a prompt's cut) are written by whoever continues the prefix, each with
//!   its own next token. So `first_write = min(len, done)`, the first position anyone who continues the prefix writes, the donor or a
//!   restored stream. A snapshot that holds no state of the block has the trunk's rows alone, and `first_write = len`.
//! - A restore takes the pages below the one that holds `first_write` by reference: every row of them is an entry's, so a restored stream
//!   never writes a page it shares. It gets a copy of the rest, at most one page (`SnapshotStore::save_mtp` leaves a block that is further
//!   behind out of the snapshot). With the drafter there is one at a cut on a page boundary too: the trunk has filled the page, the block
//!   has not.
//! - The last page of an entry is shared and still written: by the donor alone, at `first_write` and past it. Nobody reads those rows
//!   through the entry: a restored stream has its copy of the page, and writes each row there before it reads it.
//! - A page is written from its start again only when its last holder has let it go and the pool hands it out anew.
//! - The recurrent state cannot be shared (each row rewrites it): it stays a copy per snapshot slot.
//!
//! **The device table** is one buffer that the trunk and the MTP block both read (the page ids are the same), at a fixed address, so the
//! CUDA graphs captured over it stay valid. The host's table is the truth: [`Forward::reserve`] takes the pages of the rows a call will
//! write and, when anything changed, rewrites the buffer and waits, before any kernel of the call is queued and never inside a capture.
//!
//! **The guard page.** A slot's table names a page only for the positions the slot has taken. Every other entry names one page past the
//! pool's last ([`BlockTable::pooled`]), which no slot and no entry can hold and the plan prices (`super::engine::pool_plan`). No kernel
//! reads those entries: a fault that did would find that page and never another sequence's rows.
//!
//! **Order.** Pages change hands between calls only, and the forward's stream alone orders it: a page's next holder writes it behind
//! every kernel still queued for the last one. The block's host path has a stream of its own, and the rule that makes one stream enough
//! is the block's: its own stream is idle whenever no call of the block is running, after a failed call too (`DeviceMtp::on_own_stream`).
//! The other way round, the block reads on its own stream what the forward's stream wrote (the table, a restore's copies), so
//! [`Forward::reserve`] and [`super::prefix::SnapshotStore::load_mtp`] wait before they return.
//!
//! **An open commit never reaches an entry.** With fused steps the last round's commit waits for the next call. An entry is made in one
//! place, a prompt's slice that ends at a cut (`Backend::prefill_slice_cuts`): the slice settles the open round first, and the state's copy
//! and the page references are one call after it ([`Forward::snapshot`]). Nothing is captured when a request ends, and the entries kept of
//! a cancelled prompt are the ones its slices took. A slot's release and a restore settle before its pages go back and before it takes an
//! entry's. [`Forward::snapshot`], [`Forward::restore`] and `reset_slot` refuse an open window themselves.
//!
//! **A planned cut is skipped for one reason**, no free snapshot slot, which the engine makes room for before the slice and counts in
//! `no_room` when it could not. Any other failure to capture fails the slice with its error. (A block two pages behind is left out of the
//! entry, not the entry: the resumed stream then has no drafts of the block, `DrafterStats::restored`.) The readout of every prompt row
//! (`Backend::score_slice`) takes no snapshot: the server sends those requests with the cache off, and cuts planned for one all the same
//! count in `no_room`.
//!
//! **Two ranks** run the same calls in the same order over pools of one size (`super::tp_boot`), and every page taken, shared or freed is a
//! function of those calls, so the ranks' tables are equal; the page ids of a capture are in the group's digest.

use super::forward::{shape, Forward, R};
use super::mtp_device::DeviceMtp;
use crate::kvtables::{pool_room_of, KvError, KvTables, BLOCK_TOKENS};
use crate::plan::POOL_WRITE_AHEAD_MAX_TOKENS;
use gb_cuda::nck_dsa::{self, BlockTable};
use gb_cuda::rt::{HostStage, Stream};

const _: () = assert!(BLOCK_TOKENS == nck_dsa::PAGE);
// A window is verified at the block's full depth even when the engine asked for fewer rows, so a slot may write its last token's row and
// a whole round past the tokens it reserved: the room step must owe it that much.
const _: () = assert!(super::mtp::MAX_DEPTH < POOL_WRITE_AHEAD_MAX_TOKENS);
const _: () = assert!(super::engine::COPY_DRAFTS < POOL_WRITE_AHEAD_MAX_TOKENS);

/// Which slot and which prefix-cache entry holds which page.
pub(super) struct PagePool {
    pub(super) kv: KvTables,
    stage: HostStage,
    /// The host's table changed since the device's was written.
    pub(super) stale: bool,
    /// The books after every change, for the tests that compare ranks ([`PagePool::changed`]).
    #[cfg(test)]
    pub(super) trace: Option<std::sync::Arc<std::sync::Mutex<Vec<u64>>>>,
}

impl PagePool {
    pub(super) fn new(pages: usize, slots: usize, max_blocks: usize) -> Self {
        Self {
            kv: KvTables::new(pages, slots, max_blocks),
            stage: HostStage::new(),
            stale: true,
            #[cfg(test)]
            trace: None,
        }
    }

    /// Notes a change of who holds what: `table` when a slot's pages changed, so the device's table is out of date.
    pub(super) fn changed(&mut self, table: bool) {
        self.stale |= table;
        #[cfg(test)]
        if let Some(t) = &self.trace {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let of = |p: u32| (self.kv.refcount(p), self.kv.generation(p));
            (self.kv.flat(), self.kv.free_blocks()).hash(&mut h);
            (0..self.kv.total_blocks() as u32).map(of).collect::<Vec<_>>().hash(&mut h);
            t.lock().unwrap().push(h.finish());
        }
    }
}

fn refused(e: KvError) -> super::forward::ForwardError {
    super::forward::ForwardError::Shape(match e {
        KvError::OutOfPages { slot, needed, free } => {
            format!("slot {slot} needs {needed} more pages and the pool has {free} free")
        }
        KvError::ContextTooLong { slot, tokens, max } => format!("slot {slot}: {tokens} positions in a table of {max}"),
    })
}

impl Forward<'_> {
    /// Whether the attention pages are a shared pool (`--prefix-cache pool`).
    pub fn pooled(&self) -> bool {
        self.pool.is_some()
    }

    /// The pool's pages, free pages and the pages each slot holds (`gb_engine::Backend::prefix_pool_room`); `None` without a pool.
    pub fn pool_room(&self) -> Option<gb_engine::PoolRoom> {
        self.pool.as_ref().map(|p| pool_room_of(&p.kv, POOL_WRITE_AHEAD_MAX_TOKENS))
    }

    /// The pool's block table for the MTP block (`DeviceMtp::with_table`): the same device buffer. `None` without a pool.
    pub fn pool_table(&self) -> Option<BlockTable> {
        self.pool.as_ref()?;
        self.dsa.as_ref().map(|d| d.table.alias())
    }

    /// Takes the pages of positions `0..tokens` of each `(slot, tokens)` (clamped to the window) that the slot does not hold yet, and
    /// brings the device's table up to date. Nothing to do without a pool. A refusal names what is missing; the pages taken before it
    /// stay the slots' own.
    pub fn reserve(&mut self, st: &Stream, want: &[(usize, usize)]) -> R<()> {
        let window = self.window;
        let Some(p) = self.pool.as_mut() else { return Ok(()) };
        for &(slot, tokens) in want {
            let had = p.kv.blocks_of(slot).len();
            p.kv.ensure(slot, tokens.min(window)).map_err(refused)?;
            if p.kv.blocks_of(slot).len() != had {
                p.changed(true);
            }
        }
        self.sync_table(st)
    }

    /// [`Forward::reserve`] for a call that writes `lens[i]` rows from the position of `slots[i]`.
    pub(super) fn reserve_rows(&mut self, st: &Stream, lens: &[usize], slots: &[usize]) -> R<()> {
        if self.pool.is_none() {
            return Ok(());
        }
        let want: Vec<(usize, usize)> = slots.iter().zip(lens).map(|(&s, &n)| (s, self.pos[s] + n)).collect();
        self.reserve(st, &want)
    }

    /// Writes the host's table to the device when it changed, and waits: the block's own stream reads it next, behind nothing. No kernel
    /// of the block can be reading the old table: its stream is idle between calls (the module's "Order").
    fn sync_table(&mut self, st: &Stream) -> R<()> {
        let (Some(p), Some(d)) = (self.pool.as_mut(), self.dsa.as_mut()) else { return Ok(()) };
        if p.stale {
            d.table.write(&mut p.stage, &p.kv.flat(), st)?;
            p.stage.sync(st)?;
            p.stale = false;
        }
        Ok(())
    }

    /// Gives back every page `slot` holds and sets its position to 0 (a position without its pages would name rows that are gone).
    /// Nothing without a pool: a slot then owns its pages for good. Kernels may still be queued on the forward's stream for those pages:
    /// whoever takes them next writes them in that stream's order. None can be queued on the block's own (the module's "Order").
    pub fn free_slot(&mut self, slot: usize) {
        let Some(p) = self.pool.as_mut() else { return };
        if slot < self.slots {
            p.kv.release(slot);
            p.changed(true);
            self.pos[slot] = 0;
        }
    }

    /// Gives back `slot`'s pages and starts it over a prefix of `pages`, the slot writing from `first_write` on
    /// ([`KvTables::adopt_prefix`]). Returns `(from, to)` of the pages to copy. On a refusal the slot is empty.
    pub(super) fn adopt_pages(&mut self, slot: usize, pages: &[u32], first_write: usize) -> R<Vec<(u32, u32)>> {
        self.free_slot(slot);
        let Some(p) = self.pool.as_mut() else { return shape("no page pool".into()) };
        let copies = p.kv.adopt_prefix(slot, pages, first_write).map_err(refused)?;
        p.changed(true);
        Ok(copies)
    }

    /// Copies whole pages inside every sparse-attention layer's buffers, in `st`'s order.
    pub(super) fn copy_pages(&mut self, st: &Stream, copies: &[(u32, u32)]) -> R<()> {
        for d in self.blocks.iter_mut().filter_map(|b| b.dsa.as_mut()) {
            for &(from, to) in copies {
                let (from, to) = (from as usize, to as usize);
                let (kb, ib) = (nck_dsa::KV_PAGE_BYTES, nck_dsa::IK_PAGE_BYTES);
                d.kv_pages.copy_within(to * kb, from * kb, kb, st)?;
                d.ik_pages.copy_within(to * ib, from * ib, ib, st)?;
            }
        }
        Ok(())
    }
}

impl DeviceMtp<'_> {
    /// [`Forward::copy_pages`] of the block's own pages.
    pub(super) fn copy_pages(&mut self, st: &Stream, copies: &[(u32, u32)]) -> R<()> {
        let (kb, ib) = (self.kv_rows().page_bytes(), nck_dsa::IK_PAGE_BYTES);
        for &(from, to) in copies {
            let (from, to) = (from as usize, to as usize);
            self.kv_pages.copy_within(to * kb, from * kb, kb, st)?;
            self.ik_pages.copy_within(to * ib, from * ib, ib, st)?;
        }
        Ok(())
    }
}
