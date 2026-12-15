//! The one way a server builds an [`Engine`]: from a backend and the [`Pools`] its model was allocated from.
//!
//! [`Engine::new`] takes a backend and an admission as two unrelated values, so nothing ties the admission's limits to the KV pool the
//! model allocated. [`Pools`] is the two derived together (by `MemoryPlan::pools` in gb-model, or, for a family that still sizes its own
//! pool, by `Pools::hand_derived` with the reason). The builder takes that one value, so a family cannot hand the engine an admission
//! from one plan and a model from another. `Engine::new` stays for tests only (the `testing` feature).
//!
//! The builder also says what the backend declared (`event=backend_caps`) and what it was built over (`event=engine_pools`), once, at
//! boot. Where a declaration and the pool disagree it warns and builds the same engine [`Engine::new`] would: this change moves no
//! decision. The options an engine takes after construction (`with_trees`, `with_budget`, `with_prefix_cache` and the rest) are
//! unchanged and are called on the built engine as before.

use gb_sched::Pools;

use crate::{Backend, DeclaredCaps, Drafter, Engine, EngineConfig, PrefixStore};

/// Builds an [`Engine`] over a backend and its [`Pools`]. See the module documentation.
pub struct EngineBuilder<B: Backend> {
    backend: B,
    pools: Pools,
    cfg: EngineConfig,
    make_drafter: Box<dyn Fn() -> Box<dyn Drafter>>,
    quiet: bool,
}

impl<B: Backend> EngineBuilder<B> {
    pub fn new(backend: B, pools: Pools, cfg: EngineConfig, make_drafter: Box<dyn Fn() -> Box<dyn Drafter>>) -> Self {
        Self { backend, pools, cfg, make_drafter, quiet: false }
    }

    /// Do not print the boot lines (a test that builds many engines).
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// What the backend declares, read without changing it. The row limit is not here: asking for it is a call that sets it, so it is
    /// reported the first time the engine needs it (`event=urgent_steps_skipped`).
    pub fn declared(&self) -> DeclaredCaps {
        DeclaredCaps {
            step_budget: self.backend.step_budget(),
            graphs: self.backend.graph_counters(),
            prefix: self.backend.prefix_store(),
            free_pages: self.backend.prefix_free_pages(),
            full_rows: self.backend.full_rows(),
        }
    }

    /// The disagreements between what the backend declares and the pool it is built over. Each is a warning: the engine is built the
    /// same either way.
    pub fn findings(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.pools.hand_derived_reason().is_some() {
            // a family that sized its own pool gave no cache budget to compare with
            return out;
        }
        let planned = self.pools.cache();
        match self.backend.prefix_store() {
            PrefixStore::On(caps)
                if caps.budget.page_blocks != planned.page_blocks || caps.budget.snapshot_slots != planned.snapshot_slots =>
            {
                out.push(format!(
                    "the backend's prefix store ({} slots, {} pages) is not the plan's ({} slots, {} pages)",
                    caps.budget.snapshot_slots, caps.budget.page_blocks, planned.snapshot_slots, planned.page_blocks
                ));
            }
            PrefixStore::Off(why) if planned.enabled() => {
                out.push(format!("the plan reserved a prefix cache and the backend has none ({why})"));
            }
            _ => {}
        }
        out
    }

    pub fn build(self) -> Engine<B> {
        if !self.quiet {
            let kv = self.pools.kv();
            eprintln!("rexl3 event=backend_caps {}", self.declared().line());
            match self.pools.hand_derived_reason() {
                Some(why) => eprintln!("rexl3 event=engine_pools derived=by_hand reason=\"{why}\""),
                None => eprintln!(
                    "rexl3 event=engine_pools derived=plan page_tokens={} live_pages={} cache_pages={}",
                    kv.page_tokens(),
                    kv.live_pages(),
                    kv.cache_pages()
                ),
            }
            for f in self.findings() {
                eprintln!("rexl3 level=warn event=engine_pools_mismatch detail=\"{f}\"");
            }
        }
        Engine::assemble(self.backend, self.pools.into_admission(), self.cfg, self.make_drafter)
    }
}
