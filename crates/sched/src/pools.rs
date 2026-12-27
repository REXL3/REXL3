//! One value for the KV pool a model allocates and the [`Admission`] that goes with it.
//!
//! The two were built at different places of every family's boot, from the same plan by convention only: a family that sized the pool one way
//! and admitted another prefilled a prompt for minutes and then ran out of pages. [`Pools::planned`] builds both from one set of numbers, and
//! the engine's builder takes a `Pools`, so a production engine cannot be handed an admission that was sized apart from its pool.
//! `gb-sched` sees no model types, so the planner's decision arrives as plain numbers ([`PlannedPool`]).

use crate::prefix::CacheBudget;
use crate::{Admission, MemoryError, ModelMemory};

/// The KV pool a model allocates, as the planner sized it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolSpec {
    page_tokens: usize,
    live_pages: usize,
    cache_pages: usize,
}

impl KvPoolSpec {
    /// A pool of `live_pages` pages the sequences share plus `cache_pages` the prefix cache owns on top. Errors when the sum does not fit.
    pub fn new(page_tokens: usize, live_pages: usize, cache_pages: usize) -> Result<Self, MemoryError> {
        if live_pages.checked_add(cache_pages).is_none() {
            return Err(MemoryError::Overflow("the KV pool's page count (live pages plus the prefix cache's)".into()));
        }
        Ok(Self { page_tokens, live_pages, cache_pages })
    }
    /// Tokens a page holds.
    /// For a pool no plan sized ([`Pools::hand_derived`]) by a family that does not count it in pages here: all zero, and never read.
    pub fn unsized_() -> Self {
        Self { page_tokens: 0, live_pages: 0, cache_pages: 0 }
    }
    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }
    /// Pages the live sequences share (the plan's `kv_blocks`).
    pub fn live_pages(&self) -> usize {
        self.live_pages
    }
    /// Pages the prefix cache owns on top (0 for a pool-page cache and for no cache).
    pub fn cache_pages(&self) -> usize {
        self.cache_pages
    }
    /// What the model must allocate.
    pub fn total_pages(&self) -> usize {
        self.live_pages + self.cache_pages
    }
}

/// What the planner decided, as numbers: the only input [`Pools::planned`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedPool {
    /// Bytes admission may hand out.
    pub admit_bytes: u64,
    /// The most tokens in flight across all sequences.
    pub kv_tokens: u64,
    /// Pages in the KV pool for the live sequences.
    pub kv_blocks: usize,
    /// Tokens a page holds.
    pub page_tokens: usize,
    /// The prefix cache's share.
    pub cache: CacheBudget,
}

/// A pool and the admission that matches it.
#[derive(Debug)]
pub struct Pools {
    kv: KvPoolSpec,
    admission: Admission,
    cache: CacheBudget,
    hand_derived: Option<&'static str>,
}

impl Pools {
    /// Builds both from one set of numbers: the admission from `admit_bytes`, the context limit and `kv_tokens` (the byte capacity alone
    /// cannot state the pool, so the pool in tokens is always declared), and the pool as `kv_blocks` live pages plus `cache.page_blocks`
    /// cache pages.
    pub fn planned(p: PlannedPool, model: ModelMemory, slots: usize, max_model_len: usize) -> Result<Pools, MemoryError> {
        let admission =
            Admission::new(p.admit_bytes, 0, model, slots)?.with_max_context(max_model_len as u64).with_kv_tokens(p.kv_tokens);
        let kv = KvPoolSpec::new(p.page_tokens, p.kv_blocks, p.cache.page_blocks)?;
        Ok(Pools { kv, admission, cache: p.cache, hand_derived: None })
    }

    /// For an engine whose pool no memory plan sizes yet: it passes its own admission and pool, with the reason. The name is the audit trail;
    /// a source test lists the callers and fails on a new one.
    pub fn hand_derived(why: &'static str, kv: KvPoolSpec, admission: Admission) -> Pools {
        Pools { kv, admission, cache: CacheBudget::NONE, hand_derived: Some(why) }
    }

    /// For a test that builds an engine over an admission of its own. Shipped code never calls this (a source test checks), and a
    /// build without the `testing` feature cannot name it (as `Engine::new`).
    #[cfg(any(test, feature = "testing"))]
    pub fn for_tests(admission: Admission) -> Pools {
        Pools::hand_derived("a test's own admission", KvPoolSpec::unsized_(), admission)
    }

    pub fn kv(&self) -> &KvPoolSpec {
        &self.kv
    }
    /// The prefix cache's share of the plan ([`CacheBudget::NONE`] for a hand-derived pool).
    pub fn cache(&self) -> CacheBudget {
        self.cache
    }
    /// The same pools with `n` snapshot slots in the cache: a group of nodes takes the count its smallest node can hold. The pages and the
    /// admission stay the plan's.
    pub fn with_snapshot_slots(mut self, n: usize) -> Pools {
        self.cache.snapshot_slots = n;
        self
    }
    /// The admission that matches the pool, to read its limits.
    pub fn admission(&self) -> &Admission {
        &self.admission
    }
    /// `Some(reason)` when a family sized this pool itself ([`Pools::hand_derived`]).
    pub fn hand_derived_reason(&self) -> Option<&'static str> {
        self.hand_derived
    }
    /// The admission, for the engine that is built over this pool. Only the engine's builder should call this.
    pub fn into_admission(self) -> Admission {
        self.admission
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mm() -> ModelMemory {
        ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 }
    }

    #[test]
    fn planned_gives_the_admission_the_plan_method_gave() {
        let cache = CacheBudget { snapshot_slots: 4, page_blocks: 32, snapshot_bytes: 1 << 20, page_bytes: 1 << 18 };
        for (admit, kv_tokens, blocks, slots, len) in [
            (1u64 << 30, 262_144u64, 1025usize, 1usize, 262_144usize),
            (3 << 30, 1_048_576, 4100, 4, 1_048_576),
            (1 << 28, 4096, 17, 2, 8192),
        ] {
            let p = PlannedPool { admit_bytes: admit, kv_tokens, kv_blocks: blocks, page_tokens: 256, cache };
            let pools = Pools::planned(p, mm(), slots, len).unwrap();
            // the expression `MemoryPlan::admission` has always used
            let old = Admission::new(admit, 0, mm(), slots).unwrap().with_max_context(len as u64).with_kv_tokens(kv_tokens);
            assert_eq!(format!("{:?}", pools.admission()), format!("{old:?}"));
            assert_eq!(pools.kv().total_pages(), blocks + cache.page_blocks);
            assert_eq!(pools.kv().live_pages(), blocks);
            assert_eq!(pools.kv().cache_pages(), 32);
            assert_eq!(pools.cache(), cache);
            assert_eq!(pools.hand_derived_reason(), None);
        }
    }

    #[test]
    fn a_page_count_that_does_not_fit_is_refused() {
        let cache = CacheBudget { page_blocks: 2, ..CacheBudget::NONE };
        let p = PlannedPool { admit_bytes: 1 << 30, kv_tokens: 4096, kv_blocks: usize::MAX - 1, page_tokens: 256, cache };
        assert!(matches!(Pools::planned(p, mm(), 1, 4096), Err(MemoryError::Overflow(_))));
    }

    #[test]
    fn a_model_admission_refuses_is_refused_here_too() {
        let zero = ModelMemory { kv_bytes_per_token: 0, ..mm() };
        let p = PlannedPool { admit_bytes: 1 << 30, kv_tokens: 4096, kv_blocks: 17, page_tokens: 256, cache: CacheBudget::NONE };
        assert!(Pools::planned(p, zero, 1, 4096).is_err());
    }

    #[test]
    fn a_hand_derived_pool_keeps_its_reason_and_its_admission() {
        let adm = Admission::new(1 << 30, 0, mm(), 2).unwrap().with_kv_tokens(8192);
        let want = format!("{adm:?}");
        let pools = Pools::hand_derived("sized by the model", KvPoolSpec::new(256, 32, 0).unwrap(), adm);
        assert_eq!(pools.hand_derived_reason(), Some("sized by the model"));
        assert_eq!(format!("{:?}", pools.into_admission()), want);
    }
}
