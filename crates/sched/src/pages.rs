//! Page-based dynamic KV admission with hold and resume (X140).
//!
//! [`crate::Admission`] reserves `prompt + max_new` tokens when a request is admitted, so one long request
//! blocks everything behind it. [`PagePool`] reserves what a sequence holds now: its prompt pages plus a
//! headroom of decode pages. Decode growth is claimed a page at a time through [`PagePool::try_grow_pages`],
//! or through [`PagePool::ensure_context`], the policy form. When growth finds no free page, sequences that
//! are less important than the requester are moved to [`SeqState::Held`], youngest and lowest priority first,
//! and their pages return to the pool. Nothing they have committed is lost: a held sequence keeps its context,
//! and it resumes, re-reserving the pages of that context, as soon as a release frees enough room.
//!
//! Importance: a higher `priority` is more important. Among equal priorities the older sequence (smaller
//! admission age) is more important. A requester can only hold sequences that are less important than itself.
//! The most important active sequence therefore always gets its pages (its whole budget fits the pool, which
//! admission checks), finishes, and releases. A requester that cannot be satisfied even by holding every less
//! important sequence is held itself, so the pool never waits on a sequence that cannot move.
//!
//! The pool never runs a model and never touches KV bytes. Holding a sequence hands its context to the pool's
//! [`PageStore`] before the pages are released, and resuming restores that context into the pages the sequence
//! is granted. A resumed sequence therefore holds the KV it held: nothing is recomputed, so no exactness question
//! arises. Pages come from [`BlockPool`]: a double release panics there, and a leak shows as
//! `free_pages() != total_pages()` once every sequence has ended. A page can have holders besides slots:
//! [`PagePool::pin`] keeps a page alive for a prefix-cache entry, and [`PagePool::admit_shared`] starts a slot on
//! pages another holder keeps. The audit counts holders, so a shared page is one page in memory.
//!
//! Not wired into the engine yet. `gb_engine` still admits with [`crate::Admission`]. Adopting this pool means
//! the engine implements [`PageStore`] over its KV tables, calls `ensure_context` before each decode step, and
//! skips held sequences.

use crate::{BlockId, BlockPool};

/// KV page size in tokens. `gb_model::kvtables::BLOCK_TOKENS` has the same value, and a server test pins the two.
pub const KV_PAGE_TOKENS: usize = 256;

/// Lifecycle of an admitted sequence. A held sequence owns no pages and must not be stepped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqState {
    Active,
    Held,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageError {
    /// Every slot is taken. Active and held sequences both hold one.
    NoSlot,
    /// Not enough free pages for the reservation now. Queue the request; it fits once pages are released.
    NoPages { needed: usize, free: usize },
    /// Held sequences are waiting to resume, and they get the pages first.
    ResumePending { held: usize },
    /// The request's budget needs more pages than the whole pool, so it can never be admitted.
    NeverFits { needed: usize, pool: usize },
    /// The slot is empty or held.
    NotActive(usize),
    /// Growth past the budget the request was admitted with.
    Overrun { slot: usize, wanted_pages: usize, budget_pages: usize },
    /// A pin asked for more pages than the slot's table holds.
    TableShort { slot: usize, wanted: usize, have: usize },
    /// A shared page that no holder keeps: its contents are gone, so it cannot be shared.
    NotLive(BlockId),
    /// A shared page listed twice.
    SharedTwice(BlockId),
    /// More shared pages than the request's whole budget.
    SharedBeyondBudget { shared: usize, budget_pages: usize },
}

/// What a policy growth cost the pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Growth {
    /// The requester got the pages it asked for. False when the requester itself was held.
    pub granted: bool,
    /// Sequences moved to `Held` by this call, in the order they were held. The requester is last when it is held.
    pub held: Vec<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageStats {
    pub admitted: u64,
    pub holds: u64,
    pub resumes: u64,
    pub released: u64,
    pub pages_granted: u64,
    pub peak_active: usize,
    /// Held contexts handed to the store before their pages were released.
    pub saves: u64,
    /// Held contexts restored into the pages of a resumed sequence.
    pub restores: u64,
}

/// Moves a held sequence's KV between the device pages and host memory. The pool calls `save` before it releases a
/// held sequence's pages, because the next grant may overwrite them, and `restore` after it grants the pages of a
/// resumed sequence. `discard` drops the kept context of a sequence that ends while it is held. The pool never reads
/// the bytes itself; it only decides when each call happens.
pub trait PageStore: std::fmt::Debug {
    /// Keep the first `tokens` tokens of `slot`'s context, read from `pages` in position order.
    fn save(&mut self, slot: usize, pages: &[BlockId], tokens: usize);
    /// Write the context kept for `slot` back into `pages` (the pages the slot was granted on resume), in position order.
    fn restore(&mut self, slot: usize, pages: &[BlockId], tokens: usize);
    /// `slot` ended while held: its kept context is no longer needed.
    fn discard(&mut self, slot: usize);
}

/// The store of a pool that never holds a sequence. A hold would lose the held context, so it panics instead.
#[derive(Debug, Default)]
pub struct NoStore;

impl PageStore for NoStore {
    fn save(&mut self, slot: usize, _pages: &[BlockId], _tokens: usize) {
        panic!("slot {slot} held with no page store: its context would be lost");
    }
    fn restore(&mut self, slot: usize, _pages: &[BlockId], _tokens: usize) {
        panic!("slot {slot} resumed with no page store: its context was never saved");
    }
    fn discard(&mut self, _slot: usize) {}
}

/// A store for bookkeeping that needs no bytes: the pool still counts every save and restore, but nothing is kept. Use it
/// only where the contents are not read back.
#[derive(Debug, Default)]
pub struct Bookkeeping;

impl PageStore for Bookkeeping {
    fn save(&mut self, _slot: usize, _pages: &[BlockId], _tokens: usize) {}
    fn restore(&mut self, _slot: usize, _pages: &[BlockId], _tokens: usize) {}
    fn discard(&mut self, _slot: usize) {}
}

#[derive(Clone, Debug)]
struct Seq {
    /// Admission order: a smaller age is an older sequence.
    age: u64,
    priority: u8,
    state: SeqState,
    /// prompt + max_new tokens: the most this sequence may ever hold.
    budget_tokens: usize,
    /// Tokens of context committed so far (prompt plus generated). Set only when the growth to it was granted.
    context_tokens: usize,
    /// Pages this sequence holds, in position order. Empty while held.
    pages: Vec<BlockId>,
}

/// Fixed pool of KV pages with page-granular, dynamic per-sequence reservations.
#[derive(Debug)]
pub struct PagePool {
    blocks: BlockPool,
    page_tokens: usize,
    headroom_pages: usize,
    slots: Vec<Option<Seq>>,
    next_age: u64,
    held: usize,
    /// References held by something other than a slot (a prefix-cache entry from [`PagePool::pin`]), per page.
    pinned: Vec<u32>,
    store: Box<dyn PageStore>,
    stats: PageStats,
}

impl PagePool {
    /// A pool of `pool_tokens` tokens in pages of `page_tokens`, with room for `max_active` sequences (active and held).
    /// The headroom defaults to one decode page; see [`PagePool::with_headroom_pages`]. The store defaults to
    /// [`NoStore`]; a pool that holds sequences needs [`PagePool::with_store`].
    pub fn new(pool_tokens: usize, page_tokens: usize, max_active: usize) -> Self {
        assert!(page_tokens > 0, "a page holds at least one token");
        assert!(max_active > 0, "a pool serves at least one sequence");
        let pages = pool_tokens / page_tokens;
        Self {
            blocks: BlockPool::new(pages, page_tokens),
            page_tokens,
            headroom_pages: 1,
            slots: vec![None; max_active],
            next_age: 0,
            held: 0,
            pinned: vec![0; pages],
            store: Box::new(NoStore),
            stats: PageStats::default(),
        }
    }

    /// Decode pages reserved beyond the committed context, on admission and on resume.
    pub fn with_headroom_pages(mut self, pages: usize) -> Self {
        self.headroom_pages = pages;
        self
    }

    /// The store that keeps held contexts (see [`PageStore`]).
    pub fn with_store(mut self, store: impl PageStore + 'static) -> Self {
        self.store = Box::new(store);
        self
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }
    pub fn total_pages(&self) -> usize {
        self.blocks.total_blocks()
    }
    pub fn free_pages(&self) -> usize {
        self.blocks.free_blocks()
    }
    pub fn pages_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.page_tokens)
    }
    /// Sequences that hold a slot, active or held.
    pub fn live(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
    pub fn active(&self) -> usize {
        self.live() - self.held
    }
    pub fn held(&self) -> usize {
        self.held
    }
    pub fn state(&self, slot: usize) -> Option<SeqState> {
        self.slots.get(slot)?.as_ref().map(|s| s.state)
    }
    pub fn pages_of(&self, slot: usize) -> usize {
        self.slots.get(slot).and_then(|s| s.as_ref()).map_or(0, |s| s.pages.len())
    }
    /// The pages `slot` holds, in position order (empty when it is empty or held).
    pub fn page_ids_of(&self, slot: usize) -> Vec<BlockId> {
        self.slots.get(slot).and_then(|s| s.as_ref()).map_or_else(Vec::new, |s| s.pages.clone())
    }
    pub fn context_of(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot)?.as_ref().map(|s| s.context_tokens)
    }
    pub fn budget_of(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot)?.as_ref().map(|s| s.budget_tokens)
    }
    pub fn stats(&self) -> &PageStats {
        &self.stats
    }

    /// Admit a request at default priority. See [`PagePool::admit_with_priority`].
    pub fn admit(&mut self, prompt_tokens: usize, max_new: usize) -> Result<usize, PageError> {
        self.admit_with_priority(prompt_tokens, max_new, 0)
    }

    /// Admit a request, reserving its prompt pages plus the headroom, never more than its whole budget. Returns the
    /// slot. Refused with nothing reserved when the pool can never hold the budget, when no slot is free, when held
    /// sequences are waiting to resume, or when the reservation does not fit now.
    pub fn admit_with_priority(&mut self, prompt_tokens: usize, max_new: usize, priority: u8) -> Result<usize, PageError> {
        let budget = prompt_tokens.saturating_add(max_new);
        let budget_pages = self.pages_for(budget);
        if budget_pages > self.total_pages() {
            return Err(PageError::NeverFits { needed: budget_pages, pool: self.total_pages() });
        }
        if self.held > 0 {
            return Err(PageError::ResumePending { held: self.held });
        }
        let slot = self.slots.iter().position(|s| s.is_none()).ok_or(PageError::NoSlot)?;
        let initial = (self.pages_for(prompt_tokens) + self.headroom_pages).min(budget_pages);
        let free = self.free_pages();
        if free < initial {
            return Err(PageError::NoPages { needed: initial, free });
        }
        let pages = self.blocks.alloc(initial).expect("checked free above");
        let age = self.next_age;
        self.next_age += 1;
        self.slots[slot] =
            Some(Seq { age, priority, state: SeqState::Active, budget_tokens: budget, context_tokens: prompt_tokens, pages });
        self.stats.admitted += 1;
        self.stats.pages_granted += initial as u64;
        self.stats.peak_active = self.stats.peak_active.max(self.active());
        Ok(slot)
    }

    /// Admit a request that starts on pages another holder keeps: `shared` are the pages [`PagePool::pin`] returned, in
    /// position order. The slot takes one more reference to each and reserves the rest of its initial pages fresh, so a
    /// shared prefix occupies memory once however many slots read it. Refused with nothing reserved when a shared page is
    /// not live or repeats, when the shared pages exceed the budget, and when the request does not fit now.
    pub fn admit_shared(
        &mut self,
        prompt_tokens: usize,
        max_new: usize,
        priority: u8,
        shared: &[BlockId],
    ) -> Result<usize, PageError> {
        let budget = prompt_tokens.saturating_add(max_new);
        let budget_pages = self.pages_for(budget);
        if budget_pages > self.total_pages() {
            return Err(PageError::NeverFits { needed: budget_pages, pool: self.total_pages() });
        }
        if shared.len() > budget_pages {
            return Err(PageError::SharedBeyondBudget { shared: shared.len(), budget_pages });
        }
        for (i, &b) in shared.iter().enumerate() {
            if self.blocks.refcount(b) == 0 {
                return Err(PageError::NotLive(b));
            }
            if shared[..i].contains(&b) {
                return Err(PageError::SharedTwice(b));
            }
        }
        if self.held > 0 {
            return Err(PageError::ResumePending { held: self.held });
        }
        let slot = self.slots.iter().position(|s| s.is_none()).ok_or(PageError::NoSlot)?;
        let initial = (self.pages_for(prompt_tokens) + self.headroom_pages).min(budget_pages).max(shared.len());
        let fresh = initial - shared.len();
        let free = self.free_pages();
        if free < fresh {
            return Err(PageError::NoPages { needed: fresh, free });
        }
        self.blocks.retain(shared);
        let mut pages = shared.to_vec();
        pages.extend(self.blocks.alloc(fresh).expect("checked free above"));
        let age = self.next_age;
        self.next_age += 1;
        self.slots[slot] =
            Some(Seq { age, priority, state: SeqState::Active, budget_tokens: budget, context_tokens: prompt_tokens, pages });
        self.stats.admitted += 1;
        self.stats.pages_granted += fresh as u64;
        self.stats.peak_active = self.stats.peak_active.max(self.active());
        Ok(slot)
    }

    /// Take a reference, for a holder that is not a slot (a prefix-cache entry), to the first `pages` pages of an active
    /// slot's table, and return them. The slot keeps its own references, and a page is freed only when its last holder
    /// lets go, so the pinned contents survive the slot's end.
    pub fn pin(&mut self, slot: usize, pages: usize) -> Result<Vec<BlockId>, PageError> {
        let blocks = {
            let s = self.active_seq(slot)?;
            if pages > s.pages.len() {
                return Err(PageError::TableShort { slot, wanted: pages, have: s.pages.len() });
            }
            s.pages[..pages].to_vec()
        };
        self.blocks.retain(&blocks);
        for &b in &blocks {
            self.pinned[b as usize] += 1;
        }
        Ok(blocks)
    }

    /// Drop references taken by [`PagePool::pin`]: an entry was evicted or a capture discarded. A page is freed when
    /// nothing else holds it.
    ///
    /// # Panics
    /// On a page that holds no pin: the same kind of misuse as a double release.
    pub fn unpin(&mut self, blocks: &[BlockId]) {
        for &b in blocks {
            let pins = &mut self.pinned[b as usize];
            assert!(*pins > 0, "unpin of page {b} that holds no pin");
            *pins -= 1;
        }
        self.blocks.release(blocks);
    }

    /// Primitive growth: take `delta_pages` more pages for an active sequence, or fail with no side effects. It never
    /// holds anyone; see [`PagePool::ensure_context`] for the policy form.
    pub fn try_grow_pages(&mut self, slot: usize, delta_pages: usize) -> Result<(), PageError> {
        let (have, budget) = {
            let s = self.active_seq(slot)?;
            (s.pages.len(), s.budget_tokens)
        };
        let budget_pages = self.pages_for(budget);
        if have + delta_pages > budget_pages {
            return Err(PageError::Overrun { slot, wanted_pages: have + delta_pages, budget_pages });
        }
        let free = self.free_pages();
        if free < delta_pages {
            return Err(PageError::NoPages { needed: delta_pages, free });
        }
        self.grant(slot, delta_pages);
        Ok(())
    }

    /// Policy growth. The sequence has committed `context_tokens`, and it needs the pages of that context plus the
    /// headroom, capped at its budget. If the free pages fall short, the less important sequences are held (youngest
    /// and lowest priority first) until the growth fits. If holding all of them is not enough, the requester itself is
    /// held. Nothing is ever failed.
    pub fn ensure_context(&mut self, slot: usize, context_tokens: usize) -> Result<Growth, PageError> {
        let budget = self.active_seq(slot)?.budget_tokens;
        if context_tokens > budget {
            return Err(PageError::Overrun {
                slot,
                wanted_pages: self.pages_for(context_tokens),
                budget_pages: self.pages_for(budget),
            });
        }
        let want = self.target_pages(budget, context_tokens);
        let have = self.pages_of(slot);
        let mut held = Vec::new();
        if want > have {
            let delta = want - have;
            if self.free_pages() < delta {
                let victims = self.victims_below(slot);
                let reclaimable = self.free_pages() + self.reclaimable_pages(&victims);
                if reclaimable < delta {
                    self.hold(slot);
                    return Ok(Growth { granted: false, held: vec![slot] });
                }
                for v in victims {
                    if self.free_pages() >= delta {
                        break;
                    }
                    self.hold(v);
                    held.push(v);
                }
            }
            self.grant(slot, delta);
        }
        self.seq_mut(slot).context_tokens = context_tokens;
        Ok(Growth { granted: true, held })
    }

    /// The sequence in `slot` finished or was cancelled. Its pages return to the pool, and held sequences resume, most
    /// important first, as far as the free pages allow. Returns the slots that resumed. Releasing an empty slot does
    /// nothing.
    pub fn release(&mut self, slot: usize) -> Vec<usize> {
        let Some(seq) = self.slots.get_mut(slot).and_then(|s| s.take()) else {
            return Vec::new();
        };
        if seq.state == SeqState::Held {
            self.held -= 1;
            self.store.discard(slot);
        }
        self.blocks.release(&seq.pages);
        self.stats.released += 1;
        self.resume_pass()
    }

    /// Check every invariant. Each page's refcount equals its holders (the slots that list it, plus the pins), so a page
    /// is in use exactly when something holds it. Each slot lists a page once, held sequences own no pages, budgets and
    /// counts add up, and the free pages and the pages in use make the whole pool.
    pub fn audit(&self) -> Result<(), String> {
        let total = self.total_pages();
        let mut holders = vec![0u32; total];
        let mut held = 0usize;
        for (i, s) in self.slots.iter().enumerate() {
            let Some(s) = s else { continue };
            if s.context_tokens > s.budget_tokens {
                return Err(format!("slot {i}: context {} past budget {}", s.context_tokens, s.budget_tokens));
            }
            match s.state {
                SeqState::Held => {
                    held += 1;
                    if !s.pages.is_empty() {
                        return Err(format!("slot {i}: held but owns {} pages", s.pages.len()));
                    }
                }
                SeqState::Active => {
                    if s.pages.len() > self.pages_for(s.budget_tokens) {
                        return Err(format!("slot {i}: {} pages past budget", s.pages.len()));
                    }
                }
            }
            let mut listed = s.pages.clone();
            listed.sort_unstable();
            if listed.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("slot {i}: a page listed twice in its table"));
            }
            for &b in &s.pages {
                if b as usize >= total {
                    return Err(format!("slot {i}: page {b} is outside the pool"));
                }
                holders[b as usize] += 1;
            }
        }
        for (page, &pins) in self.pinned.iter().enumerate() {
            holders[page] += pins;
        }
        let mut in_use = 0usize;
        for (page, &count) in holders.iter().enumerate() {
            let refs = self.blocks.refcount(page as BlockId);
            if refs != count {
                return Err(format!("page {page} has refcount {refs} but {count} holders"));
            }
            if refs > 0 {
                in_use += 1;
            }
        }
        if held != self.held {
            return Err(format!("held count {} but {} held slots", self.held, held));
        }
        if in_use + self.free_pages() != total {
            return Err(format!("{in_use} in use + {} free != {total} total", self.free_pages()));
        }
        Ok(())
    }

    fn target_pages(&self, budget: usize, context: usize) -> usize {
        (self.pages_for(context) + self.headroom_pages).min(self.pages_for(budget))
    }

    fn active_seq(&self, slot: usize) -> Result<&Seq, PageError> {
        match self.slots.get(slot).and_then(|s| s.as_ref()) {
            Some(s) if s.state == SeqState::Active => Ok(s),
            _ => Err(PageError::NotActive(slot)),
        }
    }

    fn seq_mut(&mut self, slot: usize) -> &mut Seq {
        self.slots[slot].as_mut().expect("the caller checked the slot is live")
    }

    /// Give `slot` `delta` pages. The caller checked there are that many free.
    fn grant(&mut self, slot: usize, delta: usize) {
        let pages = self.blocks.alloc(delta).expect("the caller checked the free pages");
        self.seq_mut(slot).pages.extend(pages);
        self.stats.pages_granted += delta as u64;
    }

    /// The active sequences less important than `slot`, least important first: lower priority, then younger.
    fn victims_below(&self, slot: usize) -> Vec<usize> {
        let me = self.slots[slot].as_ref().expect("live");
        let mine = (me.priority, std::cmp::Reverse(me.age));
        let mut victims: Vec<((u8, std::cmp::Reverse<u64>), usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let s = s.as_ref()?;
                if i == slot || s.state != SeqState::Active {
                    return None;
                }
                let key = (s.priority, std::cmp::Reverse(s.age));
                (key < mine).then_some((key, i))
            })
            .collect();
        victims.sort_by_key(|&(key, _)| key);
        victims.into_iter().map(|(_, i)| i).collect()
    }

    /// The pages that holding `victims` would free: those whose every reference comes from a victim. A page that a pin or
    /// another slot also holds stays allocated when the victims let go, so it is not counted.
    fn reclaimable_pages(&self, victims: &[usize]) -> usize {
        let mut dropped = vec![0u32; self.total_pages()];
        for &v in victims {
            for &b in &self.slots[v].as_ref().expect("live").pages {
                dropped[b as usize] += 1;
            }
        }
        dropped.iter().enumerate().filter(|&(b, &d)| d > 0 && d == self.blocks.refcount(b as BlockId)).count()
    }

    /// Move an active sequence to `Held`. Its context goes to the store before its pages return to the pool, so the next
    /// grant may overwrite them without losing anything. The sequence keeps its context and owns no pages.
    fn hold(&mut self, slot: usize) {
        let seq = self.slots[slot].as_mut().expect("live");
        let pages = std::mem::take(&mut seq.pages);
        let tokens = seq.context_tokens;
        self.store.save(slot, &pages, tokens);
        seq.state = SeqState::Held;
        self.blocks.release(&pages);
        self.held += 1;
        self.stats.holds += 1;
        self.stats.saves += 1;
    }

    /// Resume held sequences in importance order. It stops at the first one that does not fit, so a less important
    /// sequence never takes pages from a more important one. A resumed sequence gets its context back from the store,
    /// written into the pages it is granted.
    fn resume_pass(&mut self) -> Vec<usize> {
        let mut order: Vec<(u8, u64, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let s = s.as_ref()?;
                (s.state == SeqState::Held).then_some((s.priority, s.age, i))
            })
            .collect();
        order.sort_by_key(|&(priority, age, _)| (std::cmp::Reverse(priority), age));
        let mut resumed = Vec::new();
        for (_, _, i) in order {
            let (want, tokens) = {
                let s = self.slots[i].as_ref().expect("live");
                (self.target_pages(s.budget_tokens, s.context_tokens), s.context_tokens)
            };
            if self.free_pages() < want {
                break;
            }
            let pages = self.blocks.alloc(want).expect("checked free above");
            self.store.restore(i, &pages, tokens);
            let seq = self.slots[i].as_mut().expect("live");
            seq.pages = pages;
            seq.state = SeqState::Active;
            self.held -= 1;
            self.stats.resumes += 1;
            self.stats.restores += 1;
            self.stats.pages_granted += want as u64;
            resumed.push(i);
        }
        self.stats.peak_active = self.stats.peak_active.max(self.active());
        resumed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    const TOKENS_262K: usize = 262_144;

    /// The device: one vector of token cells per page, shared between a test and its store.
    type Device = Rc<RefCell<Vec<Vec<u32>>>>;

    /// A store that keeps each held context in host memory and moves it between the device pages and the host.
    #[derive(Debug)]
    struct HostStore {
        device: Device,
        page_tokens: usize,
        kept: Rc<RefCell<HashMap<usize, Vec<u32>>>>,
    }

    impl PageStore for HostStore {
        fn save(&mut self, slot: usize, pages: &[BlockId], tokens: usize) {
            let device = self.device.borrow();
            let kept: Vec<u32> =
                (0..tokens).map(|t| device[pages[t / self.page_tokens] as usize][t % self.page_tokens]).collect();
            self.kept.borrow_mut().insert(slot, kept);
        }
        fn restore(&mut self, slot: usize, pages: &[BlockId], tokens: usize) {
            let kept = self.kept.borrow_mut().remove(&slot).expect("a resumed slot was saved");
            assert_eq!(kept.len(), tokens, "the restored context is the saved one");
            let mut device = self.device.borrow_mut();
            for (t, &v) in kept.iter().enumerate() {
                device[pages[t / self.page_tokens] as usize][t % self.page_tokens] = v;
            }
        }
        fn discard(&mut self, slot: usize) {
            self.kept.borrow_mut().remove(&slot);
        }
    }

    /// The value the engine writes for token `t` of sequence `seq`.
    fn value(seq: usize, t: usize) -> u32 {
        (seq as u32 + 1) * 1000 + t as u32
    }

    /// Write tokens `from..to` of `slot`'s context into its pages, as the engine does after each committed token.
    fn write(p: &PagePool, device: &Device, page_tokens: usize, slot: usize, seq: usize, from: usize, to: usize) {
        let pages = p.page_ids_of(slot);
        let mut device = device.borrow_mut();
        for t in from..to {
            device[pages[t / page_tokens] as usize][t % page_tokens] = value(seq, t);
        }
    }

    /// Read tokens `0..n` of `slot`'s context back from its pages.
    fn read(p: &PagePool, device: &Device, page_tokens: usize, slot: usize, n: usize) -> Vec<u32> {
        let pages = p.page_ids_of(slot);
        let device = device.borrow();
        (0..n).map(|t| device[pages[t / page_tokens] as usize][t % page_tokens]).collect()
    }

    #[test]
    fn admission_reserves_prompt_pages_plus_headroom_not_max_new() {
        let mut p = PagePool::new(TOKENS_262K, KV_PAGE_TOKENS, 4);
        let total = p.total_pages();
        assert_eq!(total, 1024);
        let s = p.admit(8192, 32768).unwrap();
        assert_eq!(p.pages_of(s), 33, "8192 tokens = 32 pages, plus one headroom page");
        assert_eq!(p.free_pages(), total - 33);
        p.audit().unwrap();
    }

    #[test]
    fn headroom_is_capped_at_the_budget() {
        let mut p = PagePool::new(40, 4, 2); // 10 pages of 4 tokens
        let s = p.admit(2, 2).unwrap(); // budget 4 tokens = 1 page: the prompt page alone reaches it
        assert_eq!(p.pages_of(s), 1);
        p.audit().unwrap();
    }

    #[test]
    fn held_sequence_keeps_its_committed_context_and_resumes_after_a_release() {
        // 10 pages of 4 tokens. A (older) and B (younger): prompt 8, max_new 20, budget 28 tokens = 7 pages.
        let mut p = PagePool::new(40, 4, 4).with_store(Bookkeeping);
        let a = p.admit(8, 20).unwrap();
        let b = p.admit(8, 20).unwrap();
        assert_eq!((p.pages_of(a), p.pages_of(b), p.free_pages()), (3, 3, 4));
        for ctx in [12, 16, 20, 24] {
            assert!(p.ensure_context(a, ctx).unwrap().granted);
        }
        assert_eq!((p.pages_of(a), p.free_pages()), (7, 0));
        let g = p.ensure_context(b, 12).unwrap();
        assert_eq!(g, Growth { granted: false, held: vec![b] }, "B is younger and the pool has no room: B is held");
        assert_eq!(p.state(b), Some(SeqState::Held));
        assert_eq!((p.pages_of(b), p.context_of(b)), (0, Some(8)), "B keeps its committed context and owns no pages");
        assert_eq!(p.free_pages(), 3, "B's three pages came back");
        p.audit().unwrap();
        assert!(matches!(p.admit(4, 4), Err(PageError::ResumePending { held: 1 })), "new work waits behind a held sequence");
        let resumed = p.release(a);
        assert_eq!(resumed, vec![b], "freeing A resumes B");
        assert_eq!(p.state(b), Some(SeqState::Active));
        assert_eq!(p.pages_of(b), 3, "B re-reserves its committed context (8 tokens = 2 pages) plus one headroom page");
        assert_eq!(p.context_of(b), Some(8));
        p.audit().unwrap();
        p.release(b);
        assert_eq!(p.free_pages(), p.total_pages());
    }

    #[test]
    fn a_held_context_is_saved_before_its_pages_are_reused_and_restored_on_resume() {
        // 6 pages of 4 tokens. A (older) budgets 24 tokens. B (younger) budgets 12 tokens and has 6 committed.
        let device: Device = Rc::new(RefCell::new(vec![vec![0; 4]; 6]));
        let kept = Rc::new(RefCell::new(HashMap::new()));
        let store = HostStore { device: device.clone(), page_tokens: 4, kept: kept.clone() };
        let mut p = PagePool::new(24, 4, 4).with_store(store);
        let a = p.admit(4, 20).unwrap();
        let b = p.admit(6, 6).unwrap();
        write(&p, &device, 4, a, 0, 0, 4);
        write(&p, &device, 4, b, 1, 0, 6);
        assert_eq!((p.pages_of(a), p.pages_of(b), p.free_pages()), (2, 3, 1));
        // A grows from the one free page; then it needs B's pages, and B is held with its context saved first
        for ctx in [8, 12] {
            let g = p.ensure_context(a, ctx).unwrap();
            write(&p, &device, 4, a, 0, ctx - 4, ctx);
            if ctx == 12 {
                assert_eq!(g, Growth { granted: true, held: vec![b] });
                assert_eq!(kept.borrow().get(&b).map(Vec::len), Some(6), "B's context was saved before its pages went back");
            }
        }
        // A keeps growing into B's old pages, overwriting B's tokens on the device
        for ctx in [16, 20, 24] {
            assert!(p.ensure_context(a, ctx).unwrap().granted);
            write(&p, &device, 4, a, 0, ctx - 4, ctx);
        }
        assert_eq!(read(&p, &device, 4, a, 24), (0..24).map(|t| value(0, t)).collect::<Vec<_>>());
        assert_eq!(p.state(b), Some(SeqState::Held));
        // A ends: B resumes into fresh pages, and its saved context comes back exactly
        assert_eq!(p.release(a), vec![b]);
        assert_eq!(read(&p, &device, 4, b, 6), (0..6).map(|t| value(1, t)).collect::<Vec<_>>(), "B's context is back");
        assert!(kept.borrow().is_empty(), "a restored context is no longer kept on the host");
        assert_eq!((p.stats().saves, p.stats().restores), (1, 1));
        p.audit().unwrap();
        p.release(b);
        p.audit().unwrap();
        assert_eq!(p.free_pages(), p.total_pages());
    }

    #[test]
    fn a_sequence_that_ends_while_held_is_discarded_from_the_store() {
        let device: Device = Rc::new(RefCell::new(vec![vec![0; 4]; 10]));
        let kept = Rc::new(RefCell::new(HashMap::new()));
        let store = HostStore { device, page_tokens: 4, kept: kept.clone() };
        let mut p = PagePool::new(40, 4, 4).with_store(store);
        let a = p.admit(8, 20).unwrap();
        let b = p.admit(8, 20).unwrap();
        for ctx in [12, 16, 20, 24] {
            p.ensure_context(a, ctx).unwrap();
        }
        assert!(!p.ensure_context(b, 12).unwrap().granted);
        assert!(kept.borrow().contains_key(&b));
        p.release(b);
        assert!(kept.borrow().is_empty(), "the cancelled held context is dropped from the host");
        p.audit().unwrap();
    }

    #[test]
    #[should_panic(expected = "no page store")]
    fn a_pool_without_a_store_refuses_to_hold_a_sequence() {
        let mut p = PagePool::new(40, 4, 4);
        let a = p.admit(8, 20).unwrap();
        let b = p.admit(8, 20).unwrap();
        for ctx in [12, 16, 20, 24] {
            p.ensure_context(a, ctx).unwrap();
        }
        let _ = p.ensure_context(b, 12); // B would be held and its context lost
    }

    #[test]
    fn try_grow_pages_fails_without_side_effects_and_never_holds() {
        // 10 pages of 4 tokens. Budgets of 40 tokens (the whole pool), so growth is never capped by the budget.
        let mut p = PagePool::new(40, 4, 4);
        let a = p.admit(8, 32).unwrap(); // 3 pages
        let _b = p.admit(8, 32).unwrap(); // 3 pages, free 4
        assert!(matches!(p.try_grow_pages(a, 5), Err(PageError::NoPages { needed: 5, free: 4 })));
        assert_eq!((p.free_pages(), p.pages_of(a), p.held()), (4, 3, 0), "a failed growth changes nothing");
        p.try_grow_pages(a, 2).unwrap();
        assert_eq!((p.pages_of(a), p.free_pages()), (5, 2));
        assert!(matches!(p.try_grow_pages(a, 6), Err(PageError::Overrun { wanted_pages: 11, budget_pages: 10, .. })));
        p.audit().unwrap();
    }

    #[test]
    fn the_oldest_sequence_is_never_held_and_younger_ones_are() {
        let mut p = PagePool::new(40, 4, 4).with_store(Bookkeeping);
        let a = p.admit(8, 32).unwrap(); // oldest
        let b = p.admit(8, 32).unwrap();
        p.try_grow_pages(a, 2).unwrap(); // A: 5 pages, free 2
        let g = p.ensure_context(a, 40).unwrap(); // A wants 10 pages: 5 more, covered by the 2 free plus B's 3
        assert_eq!(g, Growth { granted: true, held: vec![b] });
        assert_eq!((p.pages_of(a), p.state(b)), (10, Some(SeqState::Held)));
        p.audit().unwrap();
    }

    #[test]
    fn priority_outranks_age_when_holding() {
        let mut p = PagePool::new(40, 4, 4).with_store(Bookkeeping);
        let low = p.admit_with_priority(8, 20, 0).unwrap(); // older, low priority
        let high = p.admit_with_priority(8, 20, 5).unwrap(); // younger, high priority
        for ctx in [12, 16, 20, 24] {
            p.ensure_context(low, ctx).unwrap();
        }
        assert_eq!(p.free_pages(), 0);
        // the high-priority sequence needs a page: it holds the older low-priority one, not itself
        let g = p.ensure_context(high, 12).unwrap();
        assert_eq!(g, Growth { granted: true, held: vec![low] });
        assert_eq!(p.state(low), Some(SeqState::Held));
        assert_eq!(p.state(high), Some(SeqState::Active));
        p.audit().unwrap();
    }

    #[test]
    fn a_hold_reclaims_only_the_pages_its_victim_alone_holds() {
        // 8 pages of 4 tokens. V (younger) holds 3 pages, two of them pinned for a prefix-cache entry. R (older) budgets 32.
        let mut p = PagePool::new(32, 4, 4).with_store(Bookkeeping);
        let v = p.admit(8, 8).unwrap(); // 3 pages
        let r = p.admit(4, 28).unwrap(); // 2 pages: its prompt page and the headroom
        let prefix = p.pin(v, 2).unwrap();
        assert_eq!(p.free_pages(), 3);
        // R needs 5 more pages for 24 tokens. Holding V would free only its one unpinned page: 3 + 1 < 5, so R is held
        let g = p.ensure_context(r, 24).unwrap();
        assert_eq!(g, Growth { granted: false, held: vec![r] }, "the pinned pages of V do not come back");
        assert_eq!(p.state(v), Some(SeqState::Active));
        assert_eq!(p.context_of(r), Some(4), "R keeps the context it had");
        p.audit().unwrap();
        p.unpin(&prefix);
        assert_eq!(p.release(v), vec![r], "V's release frees the pages and resumes R");
        p.release(r);
        p.audit().unwrap();
        assert_eq!(p.free_pages(), p.total_pages());
    }

    #[test]
    fn the_audit_counts_holders_not_owners() {
        let mut p = PagePool::new(40, 4, 4);
        let a = p.admit(8, 8).unwrap();
        let prefix = p.pin(a, 2).unwrap();
        let _b = p.admit_shared(8, 8, 0, &prefix).unwrap();
        // every shared page has three holders: A, the pin and B
        assert!(prefix.iter().all(|&x| p.blocks.refcount(x) == 3));
        p.audit().unwrap();
        // a reference that no holder accounts for is a leak, and the audit names it
        p.blocks.retain(&[prefix[0]]);
        let err = p.audit().unwrap_err();
        assert!(err.contains("refcount 4 but 3 holders"), "{err}");
    }

    #[test]
    fn a_shared_prefix_is_one_set_of_pages_and_survives_its_first_slot() {
        // 10 pages of 4 tokens. A holds 3 pages (budget 16 tokens); its first two are pinned for a prefix-cache entry.
        let mut p = PagePool::new(40, 4, 4);
        let a = p.admit(8, 8).unwrap();
        let prefix = p.pin(a, 2).unwrap();
        // B adopts the prefix: 2 shared pages plus 1 fresh page for its initial reservation of 3
        let b = p.admit_shared(8, 8, 0, &prefix).unwrap();
        assert_eq!(p.page_ids_of(b)[..2], prefix[..]);
        assert_eq!(p.free_pages(), 10 - 3 - 1, "the shared pages are counted once");
        p.audit().unwrap();
        // A ends: the pin and B still hold the prefix, and only A's own third page comes back
        p.release(a);
        assert_eq!(p.free_pages(), 10 - 2 - 1);
        p.audit().unwrap();
        // B ends: the pin alone keeps the prefix
        p.release(b);
        assert_eq!(p.free_pages(), 10 - 2);
        p.audit().unwrap();
        // the cache lets go: every page comes back
        p.unpin(&prefix);
        assert_eq!(p.free_pages(), p.total_pages());
        p.audit().unwrap();
    }

    #[test]
    fn admit_shared_refuses_a_page_nobody_keeps_or_a_page_twice() {
        let mut p = PagePool::new(40, 4, 4);
        let a = p.admit(8, 8).unwrap();
        let prefix = p.pin(a, 1).unwrap();
        let free_page = (0..p.total_pages() as BlockId).find(|&b| p.blocks.refcount(b) == 0).unwrap();
        assert_eq!(p.admit_shared(4, 4, 0, &[free_page]), Err(PageError::NotLive(free_page)));
        assert_eq!(p.admit_shared(4, 4, 0, &[prefix[0], prefix[0]]), Err(PageError::SharedTwice(prefix[0])));
        assert!(p.admit_shared(4, 4, 0, &[prefix[0], free_page, free_page]).is_err());
        assert_eq!(p.live(), 1, "nothing was admitted");
        p.audit().unwrap();
    }

    #[test]
    fn never_fits_refuses_a_budget_larger_than_the_pool() {
        let mut p = PagePool::new(40, 4, 4);
        assert!(matches!(p.admit(30, 30), Err(PageError::NeverFits { needed: 15, pool: 10 })));
        assert_eq!(p.free_pages(), 10, "nothing reserved");
    }
}
