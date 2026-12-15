//! The speculation budget of a Flash-Next server that drafts with the pack's MTP head (`--spec mtp`, no `--draft`): which streams the
//! head drafts for in a round, and how deep, decided BEFORE the head runs, from what the round costs.
//!
//! Why: the head drafts one stream at a time (its own chain and its own sync for each), so a round of `n` drafting streams pays about
//! `n` head calls whatever the verify step then keeps. The engine's first-release budget (`BudgetPolicy::Legacy`) asks every stream
//! for its whole draft and only trims the verify rows afterwards, by the verify step's cost alone: the head's cost is never counted.
//! With one or two streams that is the right call (the head is cheap next to a verify step that serves a lone stream). With many it is
//! not: on a GB10 serving Qwen4-35B-A3B at 16 streams the head took 34 ms of a 104 ms round and bought about one and a half accepted
//! tokens, and every row past the streams' own costs more than a row of a dense target (each row of a mixture-of-experts window reads
//! its own experts), so the 16-stream aggregate fell 30-35% below serving without drafts.
//!
//! `BudgetPolicy::Plan` already decides before the draft, with the draft's own cost in the denominator: given a round cost that prices
//! the verify step by (streams, rows) and the head by the number of streams it drafts for, it drafts where the expected tokens per
//! millisecond of the whole round rise and nowhere else. This module supplies that cost per model ([`MtpCost`]) and the policy a
//! server uses (`REXL3_SPEC_BUDGET` overrides it, `legacy` restores the old behaviour). A model without a measured table keeps
//! `Legacy`. Drafts only decide how many rows a window carries, never which token is committed, so replies do not change.

use gb_engine::BudgetPolicy;
use gb_sched::{DraftCost, RoundCost, StepCost};

/// What a round of one Flash-Next model costs when it drafts with its MTP head, measured on the hardware named in the table's notes.
pub struct MtpCost {
    /// The verify step: `(streams, rows, ms)`, read by [`StepCost::from_grid`] (one rows-to-ms line per stream count, interpolated
    /// between stream counts).
    pub verify: &'static [(usize, usize, f64)],
    /// The head's drafts for a round: `(drafting streams, ms)`, with every stream's own catch-up, chain and sync.
    pub draft_streams: &'static [(usize, f64)],
    /// The head's cost by drafted tokens over all streams: `(rows, ms)` (the chain runs as one captured graph per stream, so depth
    /// adds little).
    pub draft_rows: &'static [(usize, f64)],
    /// The policy a server uses unless `REXL3_SPEC_BUDGET` says otherwise.
    pub default_policy: BudgetPolicy,
}

impl MtpCost {
    /// The round cost the engine's budget reads. Past the widest window measured for a stream count, a row costs what the measured
    /// rows of that count cost on average (from its narrowest to its widest point), up to the engine's window: a measured line that
    /// happens to end on a flat segment must not make every wider window look nearly free.
    pub fn round_cost(&self) -> RoundCost {
        RoundCost {
            verify: StepCost::from_grid(extended(self.verify, super::memory::WINDOW_ROWS)),
            tree_verify: None,
            draft: Some(DraftCost::new(self.draft_streams.to_vec(), self.draft_rows.to_vec(), 0.0)),
            kv_ms_per_token: 0.0,
            kv_pass_ms_per_token: 0.0,
            fixed_ms: 0.0,
        }
    }
}

/// `grid` with each stream count's line carried to `rows` rows at the line's mean cost per row (a line of one point is left as it is).
fn extended(grid: &[(usize, usize, f64)], rows: usize) -> Vec<(usize, usize, f64)> {
    let mut out = grid.to_vec();
    let mut streams: Vec<usize> = grid.iter().map(|p| p.0).collect();
    streams.sort_unstable();
    streams.dedup();
    for s in streams {
        let line: Vec<&(usize, usize, f64)> = grid.iter().filter(|p| p.0 == s).collect();
        let (first, last) = (line.iter().min_by_key(|p| p.1).unwrap(), line.iter().max_by_key(|p| p.1).unwrap());
        if last.1 > first.1 && last.1 < rows {
            let per_row = ((last.2 - first.2) / (last.1 - first.1) as f64).max(0.0);
            out.push((s, rows, last.2 + per_row * (rows - last.1) as f64));
        }
    }
    out
}

/// The measured round cost of the model `cfg` describes, if one was measured. A model without one keeps the engine's `Legacy` budget.
pub fn table_for(_cfg: &super::config::FlashNextConfig) -> Option<&'static MtpCost> {
    None
}

/// The budget of a server whose MTP head drafts for `cost`'s model: the policy (`REXL3_SPEC_BUDGET`, else the table's default) and
/// the round cost it plans with. `None` when the model has no measured table: the engine keeps its `Legacy` budget.
pub fn budget(cost: Option<&MtpCost>) -> Result<Option<(BudgetPolicy, RoundCost)>, crate::error::ModelError> {
    let Some(cost) = cost else { return Ok(None) };
    let policy = crate::costs::budget_policy_from_env(cost.default_policy)?;
    Ok(Some((policy, cost.round_cost())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gb_sched::{plan_round, Demand};

    /// A table shaped like a mixture-of-experts target: one stream's verify step is cheap next to many streams', a row past the
    /// streams costs a few ms, and the head costs about 2 ms a drafting stream.
    const TEST: MtpCost = MtpCost {
        verify: &[
            (1, 1, 16.7),
            (1, 4, 24.7),
            (1, 7, 32.6),
            (2, 2, 21.4),
            (2, 6, 32.4),
            (2, 9, 43.8),
            (4, 4, 29.7),
            (4, 8, 51.3),
            (4, 12, 66.8),
            (16, 16, 70.0),
            (16, 18, 75.0),
            (16, 19, 93.6),
            (16, 32, 150.0),
        ],
        draft_streams: &[(1, 3.1), (2, 6.3), (4, 12.5), (16, 34.0)],
        draft_rows: &[(1, 0.01), (64, 0.64)],
        default_policy: BudgetPolicy::Plan,
    };

    /// The demand the engine's `Plan` budget builds for a stream with no history yet: the measured class prior (greedy).
    fn demand() -> Demand {
        Demand::from_conditional(&gb_spec::measured::CLASS_PRIOR[0], 6)
    }

    fn plan(streams: usize) -> gb_sched::Plan {
        plan_round(&TEST.round_cost(), &vec![demand(); streams], 64, false)
    }

    #[test]
    fn one_stream_still_drafts() {
        let p = plan(1);
        assert!(p.alloc[0] >= 2, "a lone stream keeps its drafts: {:?}", p.alloc);
    }

    #[test]
    fn two_streams_still_draft() {
        let p = plan(2);
        assert!(p.alloc.iter().all(|&a| a >= 1), "both streams draft: {:?}", p.alloc);
    }

    #[test]
    fn sixteen_streams_run_no_head_at_all() {
        let p = plan(16);
        assert_eq!(p.drafting, 0, "the head's 34 ms and the rows past 18 cost more than they bring: {:?}", p.alloc);
        assert_eq!(p.rows, 16);
    }

    #[test]
    fn the_planned_draft_is_charged() {
        // the same round with the head free would draft: the head's cost is what turns it off
        let demands: Vec<Demand> = (0..16).map(|_| Demand::geometric(0.95, 6)).collect();
        let free = plan_round(&TEST.round_cost(), &demands, 64, true);
        let charged = plan_round(&TEST.round_cost(), &demands, 64, false);
        assert!(charged.drafting <= free.drafting);
    }

    #[test]
    fn a_line_is_carried_past_its_widest_point_at_its_mean_cost_per_row() {
        let g = extended(&[(4, 4, 30.0), (4, 8, 50.0), (4, 12, 52.0), (16, 16, 70.0)], 64);
        // 4 streams: 22 ms over 8 rows from 4 to 12, so 2.75 ms a row past 12; one point at 16 streams stays one point
        assert!(g.contains(&(4, 64, 52.0 + 2.75 * 52.0)));
        assert_eq!(g.iter().filter(|p| p.0 == 16).count(), 1);
    }

    #[test]
    fn a_model_without_a_table_keeps_legacy() {
        assert!(budget(None).unwrap().is_none());
    }
}
