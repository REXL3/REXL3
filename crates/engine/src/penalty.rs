//! Sampling penalties (`presence_penalty`, `frequency_penalty`, `repetition_penalty`, non-positive `logit_bias`): a per-request rule
//! the engine applies on the host to the candidates of the rows it samples, before the keyed sampler. The arithmetic and the cut
//! certificate are `gb_sampling::penalty`'s; this module holds a request's history and walks its rows.
//!
//! **What is counted** (vLLM's scopes). Presence and frequency count the GENERATED tokens only: every token the reply committed,
//! thinking tokens included, a token the reasoning budget forced included. A prefilled assistant message (text the client put at the
//! start of the reply, which the chat template renders into the prompt) is part of the prompt, so it is not counted for presence or
//! frequency, as in vLLM, where it is prompt too. The repetition penalty counts the prompt and the generated tokens.
//!
//! **Exactness (drafted == serial, batched == solo, chunked == whole, cached == cold).** The rule's state is a pure function of the
//! prompt and the committed tokens. A row of a verify window (chain or tree) is sampled with the history of the committed tokens plus
//! the drafts on its own root path, and only when every draft on that path equalled its parent's sample (`constraint::walk_with`, the
//! seam the token constraint uses), so every committed token was sampled at exactly the history the serial path samples it at, from a
//! row bit-identical to the serial row (the backend contract), with the same keyed draw. The row is first cut to the request's own
//! candidate count ([`crate::constraint::CONSTRAINED_CANDIDATES`]), so the batch around it cannot change it. The prefix cache supplies
//! prompt rows bit-identical to cold ones, and the history is rebuilt from the prompt either way.
//!
//! **Exact against the whole vocabulary.** The backend hands over the row's top candidates, not the vocabulary. When the cut
//! certificate (`gb_sampling::penalty::cut_is_exact`) holds, the candidates already contain the penalised answer. When it does not,
//! the row is recomputed from the backend's full logits row (`Backend::full_row`) with the penalties applied, never approximated;
//! these rows are counted ([`PenaltyStats::fallbacks`]). A penalised request is refused on a backend without that readback.
//!
//! **Why the candidates are wide enough to try.** Without penalties a row gets `top_k + 8` candidates from the device, and a host
//! penalty on those alone would be wrong as soon as more than 8 of them were pushed down. A penalised stream therefore asks for
//! [`crate::constraint::CONSTRAINED_CANDIDATES`] (64, every family's device cap): every family's `Backend::step` hands the engine's
//! count straight to its device top-k, so no family code changes. Even 64 is a guess, not a proof; the certificate decides, and the
//! fallback covers the rest. (A device-side seen-token mask before the top-k would avoid the fallback but changes every family's head and
//! the shared top-k on the neutral path too; this rule touches no device code, so the neutral path is the same code as before.)
//!
//! **Drafts.** Drafters propose without the penalties (a drafted token is a proposal; the verify row decides it), so the committed
//! tokens are unchanged by them. A drafter that proposes a token the penalties now push down is rejected more often: that is a cost in
//! speed, never in bytes.
use crate::constraint::{ConstraintError, Verdict};
use crate::RowOutput;
use gb_sampling::penalty::{cut_is_exact, needed, penalised, Penalties};
use gb_sampling::uncapped::{certify, choose_full, Certificate};
use gb_sampling::{try_choose, try_top_candidates, Sampling, SamplingError};
use std::collections::{HashMap, HashSet};

/// How often the penalties and the uncapped sampler ran, and how often the candidates were not enough
/// ([`crate::Engine::penalty_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PenaltyStats {
    /// Penalised rows sampled.
    pub rows: u64,
    /// Of those, the rows the cut certificate could not prove exact: recomputed from the full logits row.
    pub fallbacks: u64,
    /// Rows of uncapped requests (no `top_k` cutoff, [`crate::Engine::submit_deferred_with_rules`]) sampled.
    pub uncapped_rows: u64,
    /// Of those, the rows the candidates answered exactly with more tokens kept than the capped `top_k` keeps (the reply differs
    /// from the capped one there).
    pub uncapped_widened: u64,
    /// Of those, the rows read back in full (`gb_sampling::uncapped::Certificate::ReadFull`): every row of a request with neither min_p
    /// nor top_p, and the rows whose min_p floor reaches past the candidates.
    pub uncapped_full_reads: u64,
}

/// Why a penalised row could not be sampled.
#[derive(Clone, Debug, PartialEq)]
pub enum PenaltyFailure {
    Sampling(SamplingError),
    /// The exact fallback had no usable full row.
    Fallback(String),
    /// The request's token constraint, applied to the penalised row, failed it ([`crate::constraint::choose`]).
    Constraint(ConstraintError),
}

/// One request's penalties and the history they read, and whether it samples with no `top_k` cutoff (`uncapped`).
pub struct PenaltyRule {
    p: Penalties,
    /// `p` changes nothing: only the uncapped sampler runs.
    neutral: bool,
    /// Sample with no `top_k` cutoff, exactly (`gb_sampling::uncapped`).
    uncapped: bool,
    /// The prompt's distinct ids (the repetition scope's prompt half); empty without a repetition penalty.
    prompt: HashSet<u32>,
    /// How often each id was generated (committed).
    counts: HashMap<u32, u32>,
}

impl PenaltyRule {
    /// The rule at the start of a reply to `prompt`. `p` is not neutral and passed `Penalties::validate`.
    pub fn new(p: Penalties, prompt: &[u32]) -> Self {
        Self::with_uncapped(Some(p), false, prompt)
    }

    /// The rule of a request with penalties `p` (`None`: neutral) that samples with no `top_k` cutoff when `uncapped`. At least one of
    /// the two is set; `uncapped` only when `gb_sampling::uncapped::applies` to the request's sampling and it has no token constraint.
    pub fn with_uncapped(p: Option<Penalties>, uncapped: bool, prompt: &[u32]) -> Self {
        let p = p.unwrap_or_default();
        let prompt = if p.repetition != 1.0 { prompt.iter().copied().collect() } else { HashSet::new() };
        Self { neutral: p.is_neutral(), p, uncapped, prompt, counts: HashMap::new() }
    }

    /// `token` was committed to the reply.
    pub fn commit(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
    }

    fn count(&self, path: &[u32], id: u32) -> u32 {
        self.counts.get(&id).copied().unwrap_or(0) + path.iter().filter(|&&t| t == id).count() as u32
    }

    /// Token `id`'s logit `v` after the penalties, at the history of the committed tokens followed by `path`.
    fn adjust(&self, path: &[u32], id: u32, v: f32) -> f32 {
        let count = self.count(path, id);
        penalised(v, &self.p, self.p.bias(id), count > 0 || self.prompt.contains(&id), count)
    }

    /// Sample one row at the history of the committed tokens followed by `path`. `own` is the request's candidate count: the row is cut
    /// to it first. `full` reads the row's full logits back when the cut certificate fails.
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        &self,
        path: &[u32],
        row: &RowOutput,
        own: usize,
        vocab: usize,
        position: u64,
        sampling: &Sampling,
        full: impl FnOnce() -> crate::FullRow,
        stats: &mut PenaltyStats,
    ) -> Result<u32, PenaltyFailure> {
        if self.uncapped && sampling.temperature > 0.0 {
            return self.choose_uncapped(path, row, own, vocab, position, sampling, full, stats);
        }
        let n = own.min(row.ids.len()).min(row.values.len());
        stats.rows += 1;
        let (ids, values) = self.ranked(path, row, n, vocab, needed(sampling, n), full, stats)?;
        try_choose(&values, &ids, position, sampling).map_err(PenaltyFailure::Sampling)
    }

    /// [`PenaltyRule::choose`] with no `top_k` cutoff: the token `gb_sampling::uncapped::reference` gives on the whole (penalised) row.
    /// The candidates answer when `gb_sampling::uncapped::certify` proves they hold every kept token (min_p's floor is above everything
    /// outside them); otherwise the full row is read back and sampled. With `top_p` on and the floor inside the candidates the row keeps
    /// the capped behaviour ([`Certificate::Capped`]).
    #[allow(clippy::too_many_arguments)]
    fn choose_uncapped(
        &self,
        path: &[u32],
        row: &RowOutput,
        own: usize,
        vocab: usize,
        position: u64,
        sampling: &Sampling,
        full: impl FnOnce() -> crate::FullRow,
        stats: &mut PenaltyStats,
    ) -> Result<u32, PenaltyFailure> {
        let n = own.min(row.ids.len()).min(row.values.len());
        let (ids, raw) = (&row.ids[..n], &row.values[..n]);
        if raw.iter().any(|v| v.is_nan()) {
            return Err(PenaltyFailure::Sampling(SamplingError::NanLogit));
        }
        stats.uncapped_rows += 1;
        if !self.neutral {
            stats.rows += 1;
        }
        let adjusted: Vec<f32> =
            if self.neutral { raw.to_vec() } else { ids.iter().zip(raw).map(|(&id, &v)| self.adjust(path, id, v)).collect() };
        // every token outside the cut has a raw value at most the cut's smallest; penalties that only lower keep it there, and the cut's
        // best adjusted token is the row's best when `cut_is_exact` proves its top 1
        let outside_max = raw.iter().copied().fold(f32::INFINITY, f32::min);
        let max_certified = self.neutral || (self.p.lowers_only() && cut_is_exact(raw, &adjusted, ids, 1, vocab));
        match certify(&adjusted, ids, outside_max, max_certified, sampling, vocab).map_err(PenaltyFailure::Sampling)? {
            Certificate::Exact { widened } => {
                if widened {
                    stats.uncapped_widened += 1;
                }
                try_choose(&adjusted, ids, position, &Sampling { top_k: 0, ..*sampling }).map_err(PenaltyFailure::Sampling)
            }
            Certificate::Capped if self.neutral => try_choose(raw, ids, position, sampling).map_err(PenaltyFailure::Sampling),
            Certificate::Capped => {
                let (ids, values) = self.ranked(path, row, n, vocab, needed(sampling, n), full, stats)?;
                try_choose(&values, &ids, position, sampling).map_err(PenaltyFailure::Sampling)
            }
            Certificate::ReadFull => {
                stats.uncapped_full_reads += 1;
                if !self.neutral {
                    stats.fallbacks += 1;
                }
                let logits = self.full_logits(path, ids, raw, vocab, full)?;
                choose_full(&logits, position, sampling).map_err(PenaltyFailure::Sampling)
            }
        }
    }

    /// [`PenaltyRule::choose`] for a request that also carries a token constraint: the token [`crate::constraint::choose`] gives on the
    /// PENALISED row. The candidates answer when the cut certificate proves as many of the best as the sampler reads and the rule refused
    /// among the candidates together: whatever the rule takes out of those, the ones the sampler reads are left, and they are the
    /// vocabulary's best allowed ones. Otherwise the row is read back in full, and the constraint has the whole penalised row at hand.
    #[allow(clippy::too_many_arguments)]
    pub fn choose_constrained(
        &self,
        rule: &mut dyn crate::TokenConstraint,
        path: &[u32],
        row: &RowOutput,
        own: usize,
        vocab: usize,
        position: u64,
        sampling: &Sampling,
        full: impl FnOnce() -> crate::FullRow,
        stats: &mut PenaltyStats,
    ) -> Result<u32, PenaltyFailure> {
        let n = own.min(row.ids.len()).min(row.values.len());
        let (ids, raw) = (&row.ids[..n], &row.values[..n]);
        stats.rows += 1;
        if raw.iter().any(|v| v.is_nan()) {
            return Err(PenaltyFailure::Sampling(SamplingError::NanLogit));
        }
        if self.p.lowers_only() {
            let keep = match rule.verdict(path, ids).map_err(|e| PenaltyFailure::Constraint(ConstraintError::Rule(e)))? {
                Verdict::Forced(t) => return Ok(t),
                Verdict::Free => vec![true; n],
                Verdict::Allowed { keep, .. } => keep,
            };
            let refused = keep.iter().filter(|&&k| !k).count();
            let reads = needed(sampling, n);
            let adjusted: Vec<f32> = ids.iter().zip(raw).map(|(&id, &v)| self.adjust(path, id, v)).collect();
            if keep.len() == n && reads + refused <= n && cut_is_exact(raw, &adjusted, ids, reads + refused, vocab) {
                let (ids, values): (Vec<u32>, Vec<f32>) =
                    ids.iter().zip(adjusted).zip(keep).filter_map(|((&t, v), k)| k.then_some((t, v))).unzip();
                return try_choose(&values, &ids, position, sampling).map_err(PenaltyFailure::Sampling);
            }
        }
        stats.fallbacks += 1;
        let logits = self.full_logits(path, ids, raw, vocab, full)?;
        let (ids, values) = try_top_candidates(&logits, n).map_err(PenaltyFailure::Sampling)?;
        let ranked = RowOutput { ids, values };
        crate::constraint::choose(rule, path, &ranked, n, vocab, position, sampling, || crate::FullRow::Row(logits))
            .map_err(PenaltyFailure::Constraint)
    }

    /// The row's `n` candidates after the penalties, as `(ids, values)`: the cut's own candidates when the cut certificate proves the
    /// `reads` best of them, which are all the sampler reads, else the top `n` of the whole penalised row (best first), read back with `full`.
    #[allow(clippy::too_many_arguments)]
    fn ranked(
        &self,
        path: &[u32],
        row: &RowOutput,
        n: usize,
        vocab: usize,
        reads: usize,
        full: impl FnOnce() -> crate::FullRow,
        stats: &mut PenaltyStats,
    ) -> Result<(Vec<u32>, Vec<f32>), PenaltyFailure> {
        let (ids, raw) = (&row.ids[..n], &row.values[..n]);
        if raw.iter().any(|v| v.is_nan()) {
            return Err(PenaltyFailure::Sampling(SamplingError::NanLogit));
        }
        let adjusted: Vec<f32> = ids.iter().zip(raw).map(|(&id, &v)| self.adjust(path, id, v)).collect();
        if self.p.lowers_only() && cut_is_exact(raw, &adjusted, ids, reads, vocab) {
            return Ok((ids.to_vec(), adjusted));
        }
        stats.fallbacks += 1;
        let logits = self.full_logits(path, ids, raw, vocab, full)?;
        try_top_candidates(&logits, n).map_err(PenaltyFailure::Sampling)
    }

    /// The row's full logits (read with `full`) after the penalties, checked against the candidates `ids`/`raw` it must have been cut
    /// from.
    fn full_logits(
        &self,
        path: &[u32],
        ids: &[u32],
        raw: &[f32],
        vocab: usize,
        full: impl FnOnce() -> crate::FullRow,
    ) -> Result<Vec<f32>, PenaltyFailure> {
        let mut logits = full().logits_of(ids, raw, vocab).map_err(PenaltyFailure::Fallback)?;
        if self.neutral {
            return Ok(logits);
        }
        // only listed, prompt and generated ids can change: adjust those (ids outside the vocabulary, such as image placeholders, never
        // are candidates)
        let mut touched: HashSet<u32> = self.p.logit_bias.iter().map(|&(id, _)| id).collect();
        touched.extend(self.prompt.iter().copied());
        touched.extend(self.counts.keys().copied());
        touched.extend(path.iter().copied());
        for id in touched {
            if let Some(v) = logits.get_mut(id as usize) {
                *v = self.adjust(path, id, *v);
            }
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gb_sampling::top_candidates;

    fn rule(presence: f32, frequency: f32, repetition: f32, bias: Vec<(u32, f32)>, prompt: &[u32]) -> PenaltyRule {
        PenaltyRule::new(Penalties::new(presence, frequency, repetition, bias).unwrap(), prompt)
    }

    /// The scopes: presence and frequency read the generated tokens (committed, then the path) only; repetition reads the prompt too.
    #[test]
    fn presence_and_frequency_count_generated_tokens_and_repetition_counts_the_prompt_too() {
        let mut r = rule(1.5, 0.5, 2.0, vec![], &[7, 8]);
        // 7 is in the prompt only: repetition divides it, presence and frequency leave it alone
        assert_eq!(r.adjust(&[], 7, 4.0), 2.0);
        // 9 is nowhere: untouched
        assert_eq!(r.adjust(&[], 9, 4.0), 4.0);
        r.commit(9);
        // generated once: 4 / 2 = 2, - 0.5, - 1.5 = 0
        assert_eq!(r.adjust(&[], 9, 4.0), 0.0);
        // and once more on the path: 2 - 1.0 - 1.5
        assert_eq!(r.adjust(&[9], 9, 4.0), -0.5);
        // a token on the path only counts for that path
        assert_eq!(r.adjust(&[5], 5, 4.0), 0.0);
        assert_eq!(r.adjust(&[], 5, 4.0), 4.0);
        // without a repetition penalty the prompt is not even stored
        let r = rule(1.5, 0.0, 1.0, vec![], &[7, 8]);
        assert!(r.prompt.is_empty());
        assert_eq!(r.adjust(&[], 7, 4.0), 4.0, "presence never reads the prompt (a prefilled assistant message is prompt)");
    }

    fn row_of(logits: &[f32], n: usize) -> RowOutput {
        let (ids, values) = top_candidates(logits, n);
        RowOutput { ids, values }
    }

    /// A row whose penalised best tokens fall below the cut takes the full-row fallback, and its answer equals the full-vocabulary oracle.
    #[test]
    fn a_failed_certificate_takes_the_full_row_and_matches_the_full_vocabulary() {
        let vocab = 200usize;
        let logits: Vec<f32> = (0..vocab).map(|i| ((i * 37 % 101) as f32) / 10.0 - 5.0).collect();
        let row = row_of(&logits, 64);
        // push every candidate down by 100: the best of the vocabulary are now outside the cut
        let bias: Vec<(u32, f32)> = row.ids.iter().map(|&t| (t, -100.0)).collect();
        let r = rule(0.0, 0.0, 1.0, bias, &[]);
        let s = Sampling { seed: 3, temperature: 0.9, top_k: 20, top_p: 0.95, min_p: 0.0 };
        let mut stats = PenaltyStats::default();
        let mut oracle = logits.clone();
        for &t in &row.ids {
            oracle[t as usize] += -100.0;
        }
        let (oid, oval) = top_candidates(&oracle, 64);
        for pos in 0..32 {
            let got = r.choose(&[], &row, 64, vocab, pos, &s, || crate::FullRow::Row(logits.clone()), &mut stats).unwrap();
            assert_eq!(got, try_choose(&oval, &oid, pos, &s).unwrap(), "position {pos}");
            assert!(!row.ids.contains(&got), "the answer comes from outside the cut");
        }
        assert_eq!(stats, PenaltyStats { rows: 32, fallbacks: 32, ..Default::default() });
        // no full row: the sequence fails, it never re-ranks the cut
        let e = r.choose(&[], &row, 64, vocab, 0, &s, || crate::FullRow::Unsupported("test"), &mut stats).unwrap_err();
        assert!(matches!(e, PenaltyFailure::Fallback(_)));
        // a full row that is not the candidates' row is refused
        let mut other = logits.clone();
        other[row.ids[3] as usize] += 1.0;
        let e = r.choose(&[], &row, 64, vocab, 0, &s, || crate::FullRow::Row(other), &mut stats).unwrap_err();
        assert!(matches!(e, PenaltyFailure::Fallback(m) if m.contains("disagrees")));
    }

    /// A certified row never reads the full row.
    #[test]
    fn a_certified_row_never_reads_the_full_row() {
        let vocab = 200usize;
        let logits: Vec<f32> = (0..vocab).map(|i| if i < 5 { 10.0 + i as f32 } else { (i % 13) as f32 / 10.0 }).collect();
        let row = row_of(&logits, 64);
        let mut r = rule(0.0, 0.0, 1.05, vec![], &[1, 2]);
        r.commit(4);
        let s = Sampling { seed: 1, temperature: 0.7, top_k: 4, top_p: 1.0, min_p: 0.0 };
        let mut stats = PenaltyStats::default();
        r.choose(&[3], &row, 64, vocab, 9, &s, || panic!("read the full row"), &mut stats).unwrap();
        assert_eq!(stats, PenaltyStats { rows: 1, fallbacks: 0, ..Default::default() });
    }

    /// Penalties and a token constraint together: always the keyed sampler on the allowed tokens of the whole penalised row, whether the
    /// candidates answered or the row was read back.
    #[test]
    fn a_penalised_constrained_row_equals_the_whole_vocabulary_penalised_and_masked() {
        struct Mask(Vec<bool>);
        impl crate::TokenConstraint for Mask {
            fn verdict(&mut self, _: &[u32], ids: &[u32]) -> Result<Verdict, String> {
                let keep: Vec<bool> = ids.iter().map(|&t| self.0[t as usize]).collect();
                let all = keep.iter().all(|&k| k) && ids[0] % 2 == 0;
                Ok(if all { Verdict::Free } else { Verdict::Allowed { keep, more: true } })
            }
            fn commit(&mut self, _: u32) -> Result<(), String> {
                Ok(())
            }
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let (vocab, mut read, mut answered) = (300usize, 0, 0);
        for case in 0..6000u64 {
            // ties are frequent; some rows have a few tokens far above the rest, as a model's rows do
            let peaked = next() % 2 == 0;
            let logits: Vec<f32> = (0..vocab)
                .map(|_| (next() % 64) as f32 / 8.0 - 4.0 + if peaked && next() % 40 == 0 { 9.0 } else { 0.0 })
                .collect();
            let share = [1, 5, 20, 60, 95, 100][(next() % 6) as usize];
            let mut mask: Vec<bool> = (0..vocab).map(|_| next() % 100 < share).collect();
            mask[(next() % vocab as u64) as usize] = true;
            let sampling = Sampling {
                seed: next(),
                temperature: [0.0, 0.7, 1.0][(next() % 3) as usize],
                top_k: [1, 5, 20, 56][(next() % 4) as usize],
                top_p: [1.0, 0.95, 0.5][(next() % 3) as usize],
                min_p: [0.0, 0.05][(next() % 2) as usize],
            };
            // a repetition below 1 or a negative presence raises: such a row is always read back
            let (presence, repetition) = ([0.0, 0.5, 2.0, -0.5][(next() % 4) as usize], [1.0, 1.05, 1.5][(next() % 3) as usize]);
            let bias = if next() % 3 == 0 { vec![((next() % vocab as u64) as u32, -100.0)] } else { vec![] };
            let prompt: Vec<u32> = (0..20).map(|_| (next() % vocab as u64) as u32).collect();
            let Ok(p) = Penalties::new(presence, 0.25, repetition, bias) else { continue };
            let mut r = PenaltyRule::new(p, &prompt);
            (0..30).for_each(|_| r.commit((next() % vocab as u64) as u32));
            let path = [(next() % vocab as u64) as u32];
            let own = crate::constraint::candidates_for(&sampling, true, vocab);
            let mut allowed: Vec<(u32, f32)> =
                (0u32..).zip(&logits).filter(|&(t, _)| mask[t as usize]).map(|(t, &v)| (t, r.adjust(&path, t, v))).collect();
            allowed.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            allowed.truncate(own);
            let (ids, values): (Vec<u32>, Vec<f32>) = allowed.into_iter().unzip();
            let want = try_choose(&values, &ids, case, &sampling).unwrap();
            // a batch around the request may bring more candidates than it asked for
            let row = row_of(&logits, own + (next() % 3) as usize * 8);
            let mut stats = PenaltyStats::default();
            let full = || crate::FullRow::Row(logits.clone());
            let got = r.choose_constrained(&mut Mask(mask), &path, &row, own, vocab, case, &sampling, full, &mut stats);
            assert_eq!(got.unwrap(), want, "case {case}: {sampling:?}");
            read += stats.fallbacks;
            answered += 1 - stats.fallbacks;
        }
        assert!(read > 500 && answered > 500, "both ways must run: {read} rows read, {answered} answered by the candidates");
    }

    /// The row is cut to the request's own count before anything else: a wider batch never changes the answer.
    #[test]
    fn the_row_is_cut_to_the_requests_own_count() {
        let vocab = 300usize;
        let logits: Vec<f32> = (0..vocab).map(|i| ((i * 53 % 97) as f32) / 9.0).collect();
        let narrow = row_of(&logits, 64);
        let wide = row_of(&logits, 80);
        let r = rule(1.0, 0.0, 1.0, vec![], &[]);
        let s = Sampling { seed: 5, temperature: 1.0, top_k: 56, top_p: 1.0, min_p: 0.0 };
        for pos in 0..64 {
            let (mut a, mut b) = (PenaltyStats::default(), PenaltyStats::default());
            let x =
                r.choose(&[narrow.ids[0]], &narrow, 64, vocab, pos, &s, || crate::FullRow::Row(logits.clone()), &mut a).unwrap();
            let y =
                r.choose(&[narrow.ids[0]], &wide, 64, vocab, pos, &s, || crate::FullRow::Row(logits.clone()), &mut b).unwrap();
            assert_eq!((x, a), (y, b), "position {pos}");
        }
    }
}
