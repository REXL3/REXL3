//! Constrained sampling: a per-request rule over which token may be committed next (a JSON schema, a tool-call grammar), applied by the
//! engine to the rows it samples. The rule lives on the host, in the engine; no backend, kernel or drafter knows it exists.
//!
//! **Exactness (drafted == serial, cached == cold).** The rule's state is a pure function of the tokens committed so far. A row of a verify
//! window is sampled at the state reached by the committed tokens plus the drafts on that row's path; a row is sampled only when every draft
//! on its path matched the masked sample of its parent row ([`walk_with`]). So every committed token was sampled at exactly the state the serial
//! path samples it at, from a row that is bit-identical to the serial row (the backend contract), with the same keyed draw: the committed
//! tokens are the serial ones. A draft the rule does not allow can never equal a masked sample, so it ends the accepted run like any other
//! miss; trimming such drafts before the verify ([`TokenConstraint::valid_prefix`]) only saves rows. The prefix cache supplies prompt rows
//! that are bit-identical to cold ones and the rule starts at the same state either way, so cached == cold holds unchanged.
//!
//! **What the reply is.** At every step the keyed sampler runs on the allowed tokens alone, taken from the WHOLE vocabulary: a constraint
//! only removes tokens, it never changes the order of the ones that are left. Backends return the top candidates of each row, not the whole
//! vocabulary (`Sampling::candidate_count`, at most [`CONSTRAINED_CANDIDATES`]), so [`choose`] first asks the rule about those. When they
//! hold as many allowed tokens as the sampler reads (`gb_sampling::penalty::needed`: its `top_k`, one at temperature 0), or every token the
//! rule allows, they hold the answer, because every other token of the row ranks below all of them. Otherwise the row's full logits are read
//! back (`Backend::full_row`, as for the sampling penalties) and the best allowed tokens of the vocabulary are sampled. A constrained
//! request is refused by name on a backend without that readback.
//!
//! A constrained row is cut to its own request's candidate count first, so the batch around it cannot change it. A state with exactly one
//! allowed token commits it without sampling ([`Verdict::Forced`]). A state where the row holds no allowed token at all fails the sequence by
//! name: no token is ever committed that the model did not rank.
use crate::{FullRow, RowOutput};
use gb_sampling::penalty::needed;
use gb_sampling::{try_choose, Sampling, SamplingError};
use std::cmp::Ordering;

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
    /// `keep[i]`: candidate `i` of the row may follow. `more`: tokens that are not among the candidates may follow too
    /// ([`TokenConstraint::each_allowed`] names them all). A `more` with nothing behind it costs a row readback; one left out loses tokens.
    Allowed { keep: Vec<bool>, more: bool },
}

/// A per-request rule over the tokens a reply may commit. The engine calls it only from its own thread.
pub trait TokenConstraint: Send {
    /// What may follow the committed tokens plus `path` (tokens not committed yet, in order), for a row whose candidates are `ids` (ordered
    /// by value descending, id ascending). `Err` fails the sequence with the message.
    fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String>;
    /// Hand `each` every token id below `vocab` that may follow the committed tokens plus `path`, once, in any order. The engine asks right after a
    /// [`TokenConstraint::verdict`] on the same `path` that answered [`Verdict::Allowed`] with `more`. The default puts the whole vocabulary
    /// to `verdict`; a rule that keeps what it worked out there answers from that.
    fn each_allowed(&mut self, path: &[u32], vocab: usize, each: &mut dyn FnMut(u32)) -> Result<(), String> {
        let ids: Vec<u32> = (0..vocab as u32).collect();
        match self.verdict(path, &ids)? {
            Verdict::Free => ids.into_iter().for_each(each),
            Verdict::Forced(t) => each(t),
            Verdict::Allowed { keep, .. } => ids.into_iter().zip(keep).filter(|&(_, k)| k).for_each(|(t, _)| each(t)),
        }
        Ok(())
    }
    /// How many leading tokens of `drafts` the rule allows one after the other, from the committed state. The drafts past them can never be
    /// accepted, so the engine does not verify them. The default keeps them all (always correct, only slower).
    fn valid_prefix(&mut self, drafts: &[u32]) -> usize {
        drafts.len()
    }
    /// `token` was committed. `Err` fails the sequence (the reply so far is kept).
    fn commit(&mut self, token: u32) -> Result<(), String>;
    /// How many tokens at the end of the prompt start with what tells the model about this rule (the line that names the reply's format).
    /// The conversation's next turn does not repeat that line, so the prompt's last cached prefix has to end before it, by the margin the
    /// cache keeps from the end of any prompt ([`gb_sched::prefix::CutPolicy::tail`]). The default is none.
    fn prompt_tail(&self) -> usize {
        0
    }
}

/// Why a constrained row could not be sampled.
#[derive(Clone, Debug, PartialEq)]
pub enum ConstraintError {
    Sampling(SamplingError),
    Rule(String),
    /// The row had to be read in full and the backend gave no usable one.
    Row(String),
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

/// Sample one row under `rule` at the state of the committed tokens plus `path`: the keyed sampler's token among the allowed ones of the
/// whole vocabulary. `own` is the request's candidate count ([`candidates_for`]): the row is cut to it before anything else, so a wider batch
/// never changes the answer, and it is also the most allowed tokens a request without a `top_k` samples from. `full` reads the row's full
/// logits back; it is called only when the candidates do not hold enough allowed tokens.
#[allow(clippy::too_many_arguments)]
pub fn choose(
    rule: &mut dyn TokenConstraint,
    path: &[u32],
    row: &RowOutput,
    own: usize,
    vocab: usize,
    position: u64,
    sampling: &Sampling,
    full: impl FnOnce() -> FullRow,
) -> Result<u32, ConstraintError> {
    let n = own.min(row.ids.len()).min(row.values.len());
    let (ids, values) = (&row.ids[..n], &row.values[..n]);
    let (keep, more) = match rule.verdict(path, ids).map_err(ConstraintError::Rule)? {
        Verdict::Free => return try_choose(values, ids, position, sampling).map_err(ConstraintError::Sampling),
        Verdict::Forced(t) => return Ok(t),
        Verdict::Allowed { keep, more } => (keep, more),
    };
    if keep.len() != n {
        return Err(ConstraintError::Rule(format!("the rule judged {} candidates of {n}", keep.len())));
    }
    // a NaN anywhere in the row is a model bug whether or not the rule keeps that candidate
    if values.iter().any(|v| v.is_nan()) {
        return Err(ConstraintError::Sampling(SamplingError::NanLogit));
    }
    let mut allowed: Vec<(u32, f32)> =
        ids.iter().zip(values).zip(&keep).filter(|&(_, &k)| k).map(|((&t, &v), _)| (t, v)).filter(possible).collect();
    if more && allowed.len() < needed(sampling, n) {
        let logits = full().logits_of(ids, values, vocab).map_err(ConstraintError::Row)?;
        if logits.iter().any(|v| v.is_nan()) {
            return Err(ConstraintError::Sampling(SamplingError::NanLogit));
        }
        allowed.clear();
        rule.each_allowed(path, vocab, &mut |t| allowed.extend(logits.get(t as usize).map(|&v| (t, v)).filter(possible)))
            .map_err(ConstraintError::Rule)?;
        // the best `n` in the sampler's own order: value descending, id ascending (no value is NaN)
        if allowed.len() > n {
            allowed.select_nth_unstable_by(n - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
            allowed.truncate(n);
        }
    }
    if allowed.is_empty() {
        return Err(ConstraintError::Rule("the request's constraint leaves no token the model can say here".into()));
    }
    let (ids, values): (Vec<u32>, Vec<f32>) = allowed.into_iter().unzip();
    try_choose(&values, &ids, position, sampling).map_err(ConstraintError::Sampling)
}

/// Whether the model can say the token: a logit of minus infinity marks one it never does.
fn possible(&(_, v): &(u32, f32)) -> bool {
    v > f32::NEG_INFINITY
}

/// Sample a verify window lazily, for any per-row rule whose state is a function of the committed tokens plus the path: from the root, each
/// row at the state its path reached, following the child whose token equals the sample, and stopping at the first row whose sample no child
/// carries, or whose sample is one of the request's `stops` (the reply ends there, so nothing after it is committed and no rule is ever asked
/// about a state past the end). A chain is the tree whose parents are `i - 1`. `sample(path, r)` samples row `r` at the state of the
/// committed tokens followed by `path` (the drafts on row `r`'s root path, in order). Returns one sample per row, [`UNSAMPLED`] for the rows
/// the walk never reached (they can never be on the accepted path).
///
/// The token constraint ([`choose`]) and the sampling penalties (`crate::penalty`) both go through it: a row is sampled only once every draft
/// on its path equals its parent's sample, so every committed token was sampled at exactly the state the serial path samples it at.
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

    const VOCAB: usize = 12;

    /// Allows only even ids; forces `forced` when the path is `at` long.
    struct Even {
        forced: Option<(usize, u32)>,
        seen: Vec<Vec<u32>>,
    }

    fn even() -> Even {
        Even { forced: None, seen: vec![] }
    }

    impl TokenConstraint for Even {
        fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
            self.seen.push(path.to_vec());
            if let Some((at, t)) = self.forced {
                if path.len() == at {
                    return Ok(Verdict::Forced(t));
                }
            }
            Ok(Verdict::Allowed { keep: ids.iter().map(|&i| i % 2 == 0).collect(), more: ids.len() < VOCAB })
        }
        fn commit(&mut self, _: u32) -> Result<(), String> {
            Ok(())
        }
    }

    /// The candidates of a row whose other tokens all rank below them.
    fn row(ids: &[u32]) -> RowOutput {
        RowOutput { ids: ids.to_vec(), values: (0..ids.len()).map(|i| 10.0 - i as f32).collect() }
    }

    /// The whole row `row(ids)` was cut from: its other tokens rank by id, the highest first.
    fn whole(ids: &[u32]) -> FullRow {
        let cut = row(ids);
        let at = |t: u32| ids.iter().position(|&i| i == t).map_or(t as f32 / 100.0 - 5.0, |i| cut.values[i]);
        FullRow::Row((0..VOCAB as u32).map(at).collect())
    }

    fn unread() -> FullRow {
        panic!("the candidates hold the answer: the whole row must not be read")
    }

    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, ..Default::default() }
    }

    #[test]
    fn the_best_allowed_token_wins_wherever_it_ranks() {
        // among the candidates: nothing is read back
        assert_eq!(choose(&mut even(), &[], &row(&[5, 3, 8, 6]), 64, VOCAB, 0, &greedy(), unread), Ok(8));
        // none of the candidates is allowed: the best allowed token of the whole row, never the lowest id
        assert_eq!(choose(&mut even(), &[], &row(&[5, 3, 7]), 64, VOCAB, 0, &greedy(), || whole(&[5, 3, 7])), Ok(10));
    }

    #[test]
    fn the_row_is_cut_to_the_requests_own_count_before_the_rule_reads_it() {
        // 8 is the fourth candidate. With an own count of 3 the rule does not see it there; it is still the best allowed token of the row
        let ids = [5, 3, 7, 8];
        assert_eq!(choose(&mut even(), &[], &row(&ids), 3, VOCAB, 0, &greedy(), || whole(&ids)), Ok(8));
    }

    /// The keyed sampler on the allowed tokens of the whole row, for any sampling: what [`choose`] must give from the candidates.
    #[test]
    fn a_constrained_row_equals_the_whole_vocabulary_masked_first() {
        struct Mask(Vec<bool>);
        impl TokenConstraint for Mask {
            fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
                let keep: Vec<bool> = ids.iter().map(|&t| self.0[t as usize]).collect();
                let more = self.0.iter().filter(|&&k| k).count() > keep.iter().filter(|&&k| k).count();
                Ok(Verdict::Allowed { keep, more })
            }
            fn commit(&mut self, _: u32) -> Result<(), String> {
                Ok(())
            }
        }
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let (vocab, mut read, mut answered) = (300usize, 0, 0);
        for case in 0..4000u64 {
            // ties are frequent (64 levels), and from none to every token is allowed
            let logits: Vec<f32> = (0..vocab).map(|_| (next() % 64) as f32 / 8.0 - 4.0).collect();
            let share = [1, 2, 5, 20, 60, 100][(next() % 6) as usize];
            let mut mask: Vec<bool> = (0..vocab).map(|_| next() % 100 < share).collect();
            mask[(next() % vocab as u64) as usize] = true;
            let sampling = Sampling {
                seed: next(),
                temperature: [0.0, 0.7, 1.0, 1.6][(next() % 4) as usize],
                top_k: [1, 5, 20, 56][(next() % 4) as usize],
                top_p: [1.0, 0.95, 0.5][(next() % 3) as usize],
                min_p: [0.0, 0.05][(next() % 2) as usize],
            };
            let own = candidates_for(&sampling, true, vocab);
            let mut allowed: Vec<(u32, f32)> = (0u32..).zip(logits.iter().copied()).filter(|&(t, _)| mask[t as usize]).collect();
            allowed.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            allowed.truncate(own);
            let (ids, values): (Vec<u32>, Vec<f32>) = allowed.into_iter().unzip();
            let want = try_choose(&values, &ids, case, &sampling).unwrap();
            // a batch around the request may bring more candidates than it asked for
            let (ids, values) = gb_sampling::top_candidates(&logits, own + (next() % 3) as usize * 8);
            let mut reads = 0;
            let full = || {
                reads += 1;
                FullRow::Row(logits.clone())
            };
            let got = choose(&mut Mask(mask), &[], &RowOutput { ids, values }, own, vocab, case, &sampling, full);
            assert_eq!(got, Ok(want), "case {case}: {sampling:?}");
            read += reads;
            answered += 1 - reads;
        }
        assert!(read > 500 && answered > 500, "both ways must run: {read} rows read, {answered} answered by the candidates");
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
            assert_eq!(choose(&mut Free, &[], &wide, 3, VOCAB, p, &s, unread), Ok(own), "position {p}");
            differs += usize::from(try_choose(&wide.values, &wide.ids, p, &s).unwrap() != own);
        }
        assert!(differs > 0, "the row never reached the 4th id, so this test proves nothing");
        // a NaN past the request's own count is not its row
        let nan = RowOutput { ids: vec![5, 3, 7, 8], values: vec![1.0, 0.9, 0.8, f32::NAN] };
        assert!(choose(&mut Free, &[], &nan, 3, VOCAB, 0, &s, unread).is_ok());
    }

    #[test]
    fn a_row_without_an_allowed_token_fails_by_name_and_so_does_one_the_model_never_says() {
        struct Only(Option<u32>);
        impl TokenConstraint for Only {
            fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
                let keep: Vec<bool> = ids.iter().map(|&t| Some(t) == self.0).collect();
                let more = !keep.contains(&true);
                Ok(Verdict::Allowed { keep, more })
            }
            fn commit(&mut self, _: u32) -> Result<(), String> {
                Ok(())
            }
        }
        let logits = |never: usize| (0..VOCAB).map(|t| if t == never { f32::NEG_INFINITY } else { whole_at(t) }).collect();
        fn whole_at(t: usize) -> f32 {
            [0.0, 10.0, 9.0].get(t).copied().unwrap_or(-1.0)
        }
        let ask = |only: Option<u32>, never: usize, temperature: f64| {
            let full = || FullRow::Row(logits(never));
            choose(&mut Only(only), &[], &row(&[1, 2]), 64, VOCAB, 0, &Sampling { temperature, ..Default::default() }, full)
        };
        for temperature in [0.0, 1.0] {
            assert_eq!(ask(Some(4), 5, temperature), Ok(4));
            for (only, never) in [(None, 5), (Some(4), 4), (Some(VOCAB as u32), 5)] {
                let e = ask(only, never, temperature).unwrap_err();
                assert!(matches!(&e, ConstraintError::Rule(m) if m.contains("constraint leaves no token")), "{only:?}: {e:?}");
            }
        }
    }

    #[test]
    fn a_row_that_cannot_be_read_back_fails_and_is_never_guessed() {
        let read = |full: FullRow| choose(&mut even(), &[], &row(&[5, 3, 7]), 64, VOCAB, 0, &greedy(), move || full);
        let why = |r: Result<u32, ConstraintError>| match r {
            Err(ConstraintError::Row(m)) => m,
            other => panic!("expected a row error, got {other:?}"),
        };
        assert!(why(read(FullRow::Unsupported("gone"))).contains("gone"));
        assert!(why(read(FullRow::Row(vec![0.0; VOCAB - 1]))).contains("11 values for a vocabulary of 12"));
        assert!(why(read(whole(&[5, 7, 3]))).contains("disagrees with the candidates at token 3"));
        let FullRow::Row(mut nan) = whole(&[5, 3, 7]) else { unreachable!() };
        nan[9] = f32::NAN;
        assert_eq!(read(FullRow::Row(nan)), Err(ConstraintError::Sampling(SamplingError::NanLogit)));
    }

    /// The device's top-k names a -0.0 of the row 0.0.
    #[test]
    fn a_zero_of_either_sign_is_the_same_candidate() {
        let mut logits = vec![-1.0; VOCAB];
        (logits[4], logits[6]) = (1.0, -0.0);
        let row = FullRow::Row(logits.clone());
        assert_eq!(row.logits_of(&[4, 6], &[1.0, 0.0], VOCAB).map(|v| v[6].to_bits()), Ok((-0.0f32).to_bits()));
        assert!(FullRow::Row(logits).logits_of(&[4, 6], &[1.0, 0.5], VOCAB).unwrap_err().contains("at token 6"));
    }

    /// The walk over rows whose first candidate the rule allows, so that no row is read back.
    fn walk(rule: &mut Even, tokens: &[u32], parents: &[i32], rows: &[RowOutput], stops: &[u32]) -> Vec<u32> {
        let at = |path: &[u32], r: usize| choose(rule, path, &rows[r], 64, VOCAB, r as u64, &greedy(), unread);
        walk_with(tokens, parents, rows.len(), stops, at).unwrap()
    }

    #[test]
    fn the_walk_samples_each_row_at_its_own_path_and_stops_at_the_first_miss() {
        // chain [root, 4, 9, 6]: row 0 picks 4 (accepted), row 1 picks 6 != 9 (miss): rows 2 and 3 are never sampled
        let mut r = even();
        let rows = vec![row(&[4, 1]), row(&[6, 9]), row(&[2]), row(&[2])];
        let s = walk(&mut r, &[0, 4, 9, 6], &[-1, 0, 1, 2], &rows, &[]);
        assert_eq!(s, vec![4, 6, UNSAMPLED, UNSAMPLED]);
        assert_eq!(r.seen, vec![vec![], vec![4]]);
    }

    #[test]
    fn the_walk_follows_the_branch_whose_token_was_sampled() {
        // tree: root -> {3 (row 1), 4 (row 2)}; row 2 -> 8 (row 3). The rule picks 4 at the root, so row 1 is skipped.
        let mut r = even();
        let rows = vec![row(&[4, 3]), row(&[2]), row(&[8]), row(&[10])];
        let s = walk(&mut r, &[0, 3, 4, 8], &[-1, 0, 0, 2], &rows, &[]);
        assert_eq!(s, vec![4, UNSAMPLED, 8, 10]);
        assert_eq!(r.seen, vec![vec![], vec![4], vec![4, 8]]);
    }

    #[test]
    fn the_walk_ends_at_a_sampled_stop_even_when_a_draft_carries_it() {
        // chain [root, 4, STOP=6, 8]: row 1 samples the stop and the draft agrees; the walk ends there and never judges a path past it
        let mut r = even();
        let rows = vec![row(&[4]), row(&[6]), row(&[8]), row(&[2])];
        let s = walk(&mut r, &[0, 4, 6, 8], &[-1, 0, 1, 2], &rows, &[6]);
        assert_eq!(s, vec![4, 6, UNSAMPLED, UNSAMPLED]);
        assert_eq!(r.seen, vec![vec![], vec![4]]);
    }

    #[test]
    fn a_forced_token_is_committed_without_reading_the_row() {
        let mut r = Even { forced: Some((0, 7)), seen: vec![] };
        let nan = RowOutput { ids: vec![1], values: vec![f32::NAN] };
        assert_eq!(choose(&mut r, &[], &nan, 64, VOCAB, 0, &greedy(), unread), Ok(7));
    }

    #[test]
    fn constrained_requests_ask_for_the_widest_candidate_window() {
        let s = Sampling { top_k: 20, ..Default::default() };
        assert_eq!(candidates_for(&s, false, 1000), 28);
        assert_eq!(candidates_for(&s, true, 1000), CONSTRAINED_CANDIDATES);
        assert_eq!(candidates_for(&s, true, 40), 40);
    }
}
