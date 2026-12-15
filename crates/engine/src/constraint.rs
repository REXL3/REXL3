//! Constrained sampling: a per-request rule over which token may be committed next (a JSON schema, a tool-call grammar), applied by the
//! engine to the rows it samples. The rule lives on the host, in the engine; no backend, kernel or drafter knows it exists.
//!
//! **Exactness (drafted == serial, cached == cold).** The rule's state is a pure function of the tokens committed so far. A row of a verify
//! window is sampled at the state reached by the committed tokens plus the drafts on that row's path; a row is sampled only when every draft
//! on its path matched the masked sample of its parent row ([`walk`]). So every committed token was sampled at exactly the state the serial
//! path samples it at, from a row that is bit-identical to the serial row (the backend contract), with the same keyed draw: the committed
//! tokens are the serial ones. A draft the rule does not allow can never equal a masked sample, so it ends the accepted run like any other
//! miss; trimming such drafts before the verify ([`TokenConstraint::valid_prefix`]) only saves rows. The prefix cache supplies prompt rows
//! that are bit-identical to cold ones and the rule starts at the same state either way, so cached == cold holds unchanged.
//!
//! **What the rule sees.** Backends return the top candidates of each row, not the whole vocabulary (`Sampling::candidate_count`, at most
//! [`CONSTRAINED_CANDIDATES`]). A constrained row is cut to its own request's candidate count (so the batch around it cannot change it),
//! the candidates the rule refuses are dropped, and the keyed sampler then runs on what is left exactly as on an unconstrained row (top_k,
//! top_p, min_p within the allowed candidates). A state with exactly one allowed token commits it without sampling
//! ([`Verdict::Forced`]). When no candidate is allowed, the rule names the token to commit ([`Verdict::Allowed::otherwise`]) or, with
//! none, the sequence fails with the rule's message: both are functions of the state alone, so both are exact.
use crate::RowOutput;
use gb_sampling::{try_choose, Sampling, SamplingError};

/// The candidates a constrained row asks the backend for: the most the backends' top-k returns (`TOP_K_CAP` 56 plus `gb_sampling::MARGIN`),
/// so the rule has as many candidates to choose among as the engine can give it.
pub const CONSTRAINED_CANDIDATES: usize = 64;

/// A row index that was not sampled: a row past the first draft the walk rejected. No token id equals it, so no draft is accepted against it.
pub const UNSAMPLED: u32 = u32::MAX;

/// What may follow at one state of a [`TokenConstraint`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Anything may follow (for example inside a reasoning block, before the constrained answer starts): the row is sampled as if
    /// unconstrained.
    Free,
    /// Exactly this token may follow: it is committed without sampling.
    Forced(u32),
    /// `keep[i]`: candidate `i` of the row may follow. When none may, `otherwise` is committed; with `None` the sequence fails.
    Allowed { keep: Vec<bool>, otherwise: Option<u32> },
}

/// A per-request rule over the tokens a reply may commit. The engine calls it only from its own thread.
pub trait TokenConstraint: Send {
    /// What may follow the committed tokens plus `path` (tokens not committed yet, in order), for a row whose candidates are `ids` (ordered
    /// by value descending, id ascending). `Err` fails the sequence with the message.
    fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String>;
    /// How many leading tokens of `drafts` the rule allows one after the other, from the committed state. The drafts past them can never be
    /// accepted, so the engine does not verify them. The default keeps them all (always correct, only slower).
    fn valid_prefix(&mut self, drafts: &[u32]) -> usize {
        drafts.len()
    }
    /// `token` was committed. `Err` fails the sequence (the reply so far is kept).
    fn commit(&mut self, token: u32) -> Result<(), String>;
}

/// Why a constrained row could not be sampled.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstraintError {
    Sampling(SamplingError),
    Rule(String),
}

/// The candidates a request asks the backend for: its sampling's own count, raised to [`CONSTRAINED_CANDIDATES`] when it is constrained.
pub fn candidates_for(sampling: &Sampling, constrained: bool, vocab: usize) -> usize {
    let own = sampling.candidate_count(vocab);
    if constrained {
        own.max(CONSTRAINED_CANDIDATES).min(vocab)
    } else {
        own
    }
}

/// Sample one row under `rule` at the state of the committed tokens plus `path`. `own` is the request's candidate count
/// ([`candidates_for`]): the row is cut to it before anything else, so a wider batch never changes the answer.
pub fn choose(
    rule: &mut dyn TokenConstraint,
    path: &[u32],
    row: &RowOutput,
    own: usize,
    position: u64,
    sampling: &Sampling,
) -> Result<u32, ConstraintError> {
    let n = own.min(row.ids.len()).min(row.values.len());
    let (ids, values) = (&row.ids[..n], &row.values[..n]);
    match rule.verdict(path, ids).map_err(ConstraintError::Rule)? {
        Verdict::Free => try_choose(values, ids, position, sampling).map_err(ConstraintError::Sampling),
        Verdict::Forced(t) => Ok(t),
        Verdict::Allowed { keep, otherwise } => {
            if keep.len() != n {
                return Err(ConstraintError::Rule(format!("the rule judged {} candidates of {n}", keep.len())));
            }
            // a NaN anywhere in the row is a model bug whether or not the rule keeps that candidate
            if values.iter().any(|v| v.is_nan()) {
                return Err(ConstraintError::Sampling(SamplingError::NanLogit));
            }
            let (mut kid, mut kval) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for ((&id, &v), &k) in ids.iter().zip(values).zip(&keep) {
                if k {
                    kid.push(id);
                    kval.push(v);
                }
            }
            if kid.is_empty() {
                return otherwise.ok_or_else(|| {
                    ConstraintError::Rule(format!(
                        "none of the {n} most likely next tokens is allowed by the request's constraint"
                    ))
                });
            }
            try_choose(&kval, &kid, position, sampling).map_err(ConstraintError::Sampling)
        }
    }
}

/// Sample a verify window under `rule`, lazily: from the root, each row at the state its path reached, following the child whose token
/// equals the sample, and stopping at the first row whose sample no child carries, or whose sample is one of the request's `stops` (the
/// reply ends there, so nothing after it is committed and the rule is never asked about a state past the end). A chain is the tree whose
/// parents are `i - 1`. Returns one sample per row, [`UNSAMPLED`] for the rows the walk never reached (they can never be on the accepted
/// path). `position(r)` is row `r`'s absolute position.
#[allow(clippy::too_many_arguments)]
pub fn walk(
    rule: &mut dyn TokenConstraint,
    tokens: &[u32],
    parents: &[i32],
    rows: &[RowOutput],
    own: usize,
    position: impl Fn(usize) -> u64,
    sampling: &Sampling,
    stops: &[u32],
) -> Result<Vec<u32>, ConstraintError> {
    walk_with(tokens, parents, rows.len(), stops, |path, r| choose(rule, path, &rows[r], own, position(r), sampling))
}

/// The lazy path walk of [`walk`] for any per-row rule whose state is a function of the committed tokens plus the path: `sample(path,
/// r)` samples row `r` at the state of the committed tokens followed by `path` (the drafts on row `r`'s root path, in order). Used by
/// the token constraint ([`walk`]) and by the sampling penalties (`crate::penalty`): a row is sampled only once every draft on its path
/// equals its parent's sample, so every committed token was sampled at exactly the history the serial path samples it at.
pub fn walk_with<E>(
    tokens: &[u32],
    parents: &[i32],
    rows: usize,
    stops: &[u32],
    mut sample: impl FnMut(&[u32], usize) -> Result<u32, E>,
) -> Result<Vec<u32>, E> {
    let mut samples = vec![UNSAMPLED; rows];
    let mut path = Vec::new();
    let mut cur = 0usize;
    loop {
        let t = sample(&path, cur)?;
        samples[cur] = t;
        if stops.contains(&t) {
            return Ok(samples);
        }
        match (cur + 1..tokens.len().min(parents.len()).min(rows)).find(|&r| parents[r] == cur as i32 && tokens[r] == t) {
            Some(r) => {
                path.push(t);
                cur = r;
            }
            None => return Ok(samples),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Allows only even ids; forces `forced` when the path is `at` long.
    struct Even {
        forced: Option<(usize, u32)>,
        seen: Vec<Vec<u32>>,
    }

    impl TokenConstraint for Even {
        fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
            self.seen.push(path.to_vec());
            if let Some((at, t)) = self.forced {
                if path.len() == at {
                    return Ok(Verdict::Forced(t));
                }
            }
            Ok(Verdict::Allowed { keep: ids.iter().map(|&i| i % 2 == 0).collect(), otherwise: Some(2) })
        }
        fn commit(&mut self, _: u32) -> Result<(), String> {
            Ok(())
        }
    }

    fn row(ids: &[u32]) -> RowOutput {
        RowOutput { ids: ids.to_vec(), values: (0..ids.len()).map(|i| 10.0 - i as f32).collect() }
    }

    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, ..Default::default() }
    }

    #[test]
    fn the_highest_allowed_candidate_wins_greedy_and_nothing_allowed_takes_the_rules_token() {
        let mut r = Even { forced: None, seen: vec![] };
        assert_eq!(choose(&mut r, &[], &row(&[5, 3, 8, 6]), 64, 0, &greedy()), Ok(8));
        assert_eq!(choose(&mut r, &[], &row(&[5, 3, 7]), 64, 0, &greedy()), Ok(2));
    }

    #[test]
    fn the_row_is_cut_to_the_requests_own_count_before_the_rule_reads_it() {
        // 8 is fourth: with an own count of 3 the rule sees [5, 3, 7] and the fallback is committed, as a narrower batch would give
        let mut r = Even { forced: None, seen: vec![] };
        assert_eq!(choose(&mut r, &[], &row(&[5, 3, 7, 8]), 3, 0, &greedy()), Ok(2));
    }

    #[test]
    fn a_free_verdict_samples_only_the_requests_own_count() {
        // every candidate counts (top_k 0) and the 4th id is reachable: a Free row with an own count of 3 must equal the sample of its
        // first 3 ids at every position, and at some positions the full 4-id row would have picked the 4th
        struct Free;
        impl TokenConstraint for Free {
            fn verdict(&mut self, _: &[u32], _: &[u32]) -> Result<Verdict, String> {
                Ok(Verdict::Free)
            }
            fn commit(&mut self, _: u32) -> Result<(), String> {
                Ok(())
            }
        }
        let s = Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 7 };
        let wide = RowOutput { ids: vec![5, 3, 7, 8], values: vec![1.0, 0.9, 0.8, 0.7] };
        let mut differs = 0;
        for p in 0..256u64 {
            let own = try_choose(&wide.values[..3], &wide.ids[..3], p, &s).unwrap();
            assert_eq!(choose(&mut Free, &[], &wide, 3, p, &s), Ok(own), "position {p}");
            differs += usize::from(try_choose(&wide.values, &wide.ids, p, &s).unwrap() != own);
        }
        assert!(differs > 0, "the row never reached the 4th id, so this test proves nothing");
        // a NaN past the request's own count is not its row
        let nan = RowOutput { ids: vec![5, 3, 7, 8], values: vec![1.0, 0.9, 0.8, f32::NAN] };
        assert!(choose(&mut Free, &[], &nan, 3, 0, &s).is_ok());
    }

    #[test]
    fn a_rule_without_a_fallback_fails_by_name() {
        struct Never;
        impl TokenConstraint for Never {
            fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
                Ok(Verdict::Allowed { keep: vec![false; ids.len()], otherwise: None })
            }
            fn commit(&mut self, _: u32) -> Result<(), String> {
                Ok(())
            }
        }
        let e = choose(&mut Never, &[], &row(&[1, 2]), 64, 0, &greedy()).unwrap_err();
        assert!(matches!(e, ConstraintError::Rule(m) if m.contains("constraint")));
    }

    #[test]
    fn the_walk_samples_each_row_at_its_own_path_and_stops_at_the_first_miss() {
        // chain [root, 4, 9, 6]: row 0 picks 4 (accepted), row 1 picks 6 != 9 (miss): rows 2 and 3 are never sampled
        let mut r = Even { forced: None, seen: vec![] };
        let rows = vec![row(&[4, 1]), row(&[6, 9]), row(&[2]), row(&[2])];
        let s = walk(&mut r, &[0, 4, 9, 6], &[-1, 0, 1, 2], &rows, 64, |j| j as u64, &greedy(), &[]).unwrap();
        assert_eq!(s, vec![4, 6, UNSAMPLED, UNSAMPLED]);
        assert_eq!(r.seen, vec![vec![], vec![4]]);
    }

    #[test]
    fn the_walk_follows_the_branch_whose_token_was_sampled() {
        // tree: root -> {3 (row 1), 4 (row 2)}; row 2 -> 8 (row 3). The rule picks 4 at the root, so row 1 is skipped.
        let mut r = Even { forced: None, seen: vec![] };
        let rows = vec![row(&[4, 3]), row(&[2]), row(&[8]), row(&[10])];
        let s = walk(&mut r, &[0, 3, 4, 8], &[-1, 0, 0, 2], &rows, 64, |j| j as u64, &greedy(), &[]).unwrap();
        assert_eq!(s, vec![4, UNSAMPLED, 8, 10]);
        assert_eq!(r.seen, vec![vec![], vec![4], vec![4, 8]]);
    }

    #[test]
    fn the_walk_ends_at_a_sampled_stop_even_when_a_draft_carries_it() {
        // chain [root, 4, STOP=6, 8]: row 1 samples the stop and the draft agrees; the walk ends there and never judges a path past it
        let mut r = Even { forced: None, seen: vec![] };
        let rows = vec![row(&[4]), row(&[6]), row(&[8]), row(&[2])];
        let s = walk(&mut r, &[0, 4, 6, 8], &[-1, 0, 1, 2], &rows, 64, |j| j as u64, &greedy(), &[6]).unwrap();
        assert_eq!(s, vec![4, 6, UNSAMPLED, UNSAMPLED]);
        assert_eq!(r.seen, vec![vec![], vec![4]]);
    }

    #[test]
    fn a_forced_token_is_committed_without_reading_the_row() {
        let mut r = Even { forced: Some((0, 7)), seen: vec![] };
        let nan = RowOutput { ids: vec![1], values: vec![f32::NAN] };
        assert_eq!(choose(&mut r, &[], &nan, 64, 0, &greedy()), Ok(7));
    }

    #[test]
    fn constrained_requests_ask_for_the_widest_candidate_window() {
        let s = Sampling { top_k: 20, ..Default::default() };
        assert_eq!(candidates_for(&s, false, 1000), 28);
        assert_eq!(candidates_for(&s, true, 1000), CONSTRAINED_CANDIDATES);
        assert_eq!(candidates_for(&s, true, 40), 40);
    }
}
