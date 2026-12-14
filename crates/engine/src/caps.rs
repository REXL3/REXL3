//! What a backend says about the controls the engine offers it.
//!
//! Each hook below used to have a default body on [`crate::Backend`], so a backend that left one out compiled and the control was inert
//! with no trace. The hooks are now required and return one of these types: "this backend does not do it" is a value the backend writes,
//! with a reason, and the engine prints every declared value once when it is built ([`crate::Backend`], `EngineBuilder::build`).

use crate::{GraphCounters, PrefixCaps, StepBudget};

/// A backend's answer to [`crate::Backend::set_prefill_row_limit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowLimit {
    /// The next prefill slices run at most the rows asked for (or uncapped, for `None`).
    Applied,
    /// The backend slices by a rule of its own; the engine's cap does not reach it. The reason is printed at boot.
    Unsupported(&'static str),
}

impl RowLimit {
    /// `true` for a cap that took effect, `false` for a backend (or a mode of one) that cannot cap.
    pub fn from_applied(applied: bool, why_not: &'static str) -> RowLimit {
        if applied {
            RowLimit::Applied
        } else {
            RowLimit::Unsupported(why_not)
        }
    }

    /// Whether the cap took effect.
    pub fn applied(self) -> bool {
        matches!(self, RowLimit::Applied)
    }
}

/// Where a backend's step-time table ([`StepBudget`]) comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepBudgetSource {
    /// Measured on this family.
    Measured(StepBudget),
    /// Another family's table, used until this one is measured.
    Borrowed { table: StepBudget, from: &'static str },
}

impl StepBudgetSource {
    /// The GB10 Qwen table, borrowed: what every family without its own measurement used before the hook was required.
    pub const BORROWED_GB10_QWEN: StepBudgetSource = StepBudgetSource::Borrowed { table: StepBudget::GB10_QWEN, from: "qwen" };

    /// The table the engine sizes prefill slices with.
    pub fn table(&self) -> StepBudget {
        match *self {
            StepBudgetSource::Measured(table) | StepBudgetSource::Borrowed { table, .. } => table,
        }
    }
}

/// A backend's CUDA-graph cache counters, or why there are none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GraphTelemetry {
    Counted(GraphCounters),
    /// The backend runs graphs and does not count them (or does not pass its counts on).
    Uncounted(&'static str),
    /// The backend runs no graphs.
    NoGraphs,
}

impl GraphTelemetry {
    /// `Some(counters)` for a backend that counts, `None` for one whose cache is off or absent at this boot: the two cases of the hook
    /// before it was typed.
    pub fn from_counters(counters: Option<GraphCounters>, why_uncounted: &'static str) -> GraphTelemetry {
        match counters {
            Some(c) => GraphTelemetry::Counted(c),
            None => GraphTelemetry::Uncounted(why_uncounted),
        }
    }

    /// The counters, when the backend reports them.
    pub fn counted(self) -> Option<GraphCounters> {
        match self {
            GraphTelemetry::Counted(c) => Some(c),
            GraphTelemetry::Uncounted(_) | GraphTelemetry::NoGraphs => None,
        }
    }
}

/// Whether a backend can snapshot and restore a prompt's state, and what it reserved for that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixStore {
    /// No snapshot and restore: the engine never looks anything up.
    Off(&'static str),
    On(PrefixCaps),
}

impl PrefixStore {
    /// `Some(caps)` for a backend with a store, `None` for one without: the two cases of the hook before it was typed.
    pub fn from_caps(caps: Option<PrefixCaps>, why_off: &'static str) -> PrefixStore {
        match caps {
            Some(c) => PrefixStore::On(c),
            None => PrefixStore::Off(why_off),
        }
    }

    /// What the backend reserved, when it has a store.
    pub fn caps(self) -> Option<PrefixCaps> {
        match self {
            PrefixStore::On(c) => Some(c),
            PrefixStore::Off(_) => None,
        }
    }
}

/// Pages of the prefix cache's block store no entry holds now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreePages {
    Reported(usize),
    /// The backend does not report a page count; planning then skips the page-aware eviction.
    NotReported(&'static str),
}

impl FreePages {
    /// `Some(n)` for a count, `None` for a backend (or a mode of one) that has none.
    pub fn from_count(count: Option<usize>, why_not: &'static str) -> FreePages {
        match count {
            Some(n) => FreePages::Reported(n),
            None => FreePages::NotReported(why_not),
        }
    }

    /// The count, when the backend reports one.
    pub fn reported(self) -> Option<usize> {
        match self {
            FreePages::Reported(n) => Some(n),
            FreePages::NotReported(_) => None,
        }
    }
}

/// Every declared value of one backend, for the boot line and for the snapshot test that makes a change to any of them a visible diff.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeclaredCaps {
    pub step_budget: StepBudgetSource,
    pub graphs: GraphTelemetry,
    pub prefix: PrefixStore,
    pub free_pages: FreePages,
    pub full_rows: crate::FullRows,
}

impl DeclaredCaps {
    /// One line, stable in form: `step_budget=borrowed:qwen graphs=counted prefix=on free_pages=not_reported(<reason>) full_rows=readable`. Counts and sizes are
    /// left out on purpose, so the line is a function of what the backend declares and not of what it has done.
    pub fn line(&self) -> String {
        let step = match self.step_budget {
            StepBudgetSource::Measured(_) => "measured".to_string(),
            StepBudgetSource::Borrowed { from, .. } => format!("borrowed:{from}"),
        };
        let graphs = match self.graphs {
            GraphTelemetry::Counted(_) => "counted".to_string(),
            GraphTelemetry::Uncounted(why) => format!("uncounted({why})"),
            GraphTelemetry::NoGraphs => "none".to_string(),
        };
        let prefix = match self.prefix {
            PrefixStore::On(_) => "on".to_string(),
            PrefixStore::Off(why) => format!("off({why})"),
        };
        let pages = match self.free_pages {
            FreePages::Reported(_) => "reported".to_string(),
            FreePages::NotReported(why) => format!("not_reported({why})"),
        };
        let rows = match self.full_rows {
            crate::FullRows::Readable => "readable".to_string(),
            crate::FullRows::Unsupported(why) => format!("unsupported({why})"),
        };
        format!("step_budget={step} graphs={graphs} prefix={prefix} free_pages={pages} full_rows={rows}")
    }
}

/// The required hooks with the bodies their defaults had, for a test double: name the ones the double does not write itself (`full_row`
/// writes both `full_rows` and `full_row`, answering that the double cannot read rows back).
///
/// ```ignore
/// impl Backend for Toy {
///     gb_engine::plain_hooks!(set_prefill_row_limit, step_budget, graph_counters, take_error, prefix_store, prefix_free_pages, full_row);
///     fn vocab_size(&self) -> usize { 16 }
///     // ...
/// }
/// ```
///
/// A production backend writes all of them by hand, with its own reasons; a source test keeps this macro out of `crates/model/src`.
#[macro_export]
macro_rules! plain_hooks {
    (@one set_prefill_row_limit) => {
        fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> $crate::RowLimit {
            $crate::RowLimit::Unsupported("test double")
        }
    };
    (@one step_budget) => {
        fn step_budget(&self) -> $crate::StepBudgetSource {
            $crate::StepBudgetSource::BORROWED_GB10_QWEN
        }
    };
    (@one graph_counters) => {
        fn graph_counters(&self) -> $crate::GraphTelemetry {
            $crate::GraphTelemetry::NoGraphs
        }
    };
    (@one take_error) => {
        fn take_error(&mut self) -> Option<$crate::BackendError> {
            None
        }
    };
    (@one prefix_store) => {
        fn prefix_store(&self) -> $crate::PrefixStore {
            $crate::PrefixStore::Off("test double")
        }
    };
    (@one full_row) => {
        fn full_rows(&self) -> $crate::FullRows {
            $crate::FullRows::Unsupported("test double")
        }
        fn full_row(&mut self, _at: $crate::RowAt) -> $crate::FullRow {
            $crate::FullRow::Unsupported("test double")
        }
        fn watch_full_rows(&mut self, _slot: usize, _on: bool) {}
    };
    (@one prefix_free_pages) => {
        fn prefix_free_pages(&self) -> $crate::FreePages {
            $crate::FreePages::NotReported("test double")
        }
    };
    ($($name:ident),+ $(,)?) => {
        $( $crate::plain_hooks!(@one $name); )+
    };
}
