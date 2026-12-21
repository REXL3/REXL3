//! Sampling with no `top_k` cutoff, exactly: the answer [`crate::try_choose`] gives when it is handed the WHOLE logits row with
//! `top_k` 0, from a backend that hands the host only the row's top candidates (64: `TOP_K_CAP` 56 plus [`crate::MARGIN`]).
//!
//! **The reference.** For a row `logits` (one value per token id) at absolute position `p`, the uncapped answer is
//! `try_choose(logits, [0, 1, .., vocab), p, s')` with `s'` = `s` and `top_k` 0 ([`reference`]). Everything here returns that token,
//! bit for bit, or says it cannot without the full row.
//!
//! **When the candidates suffice ([`certify`]).** With `min_p > 0` the sampler keeps only tokens whose scaled value reaches the floor
//! `max / t + ln(min_p)` (the same f64 expressions as `try_choose`). Let C be the candidates (the row's top by value, ties to the lower
//! id), `m` the smallest value in C, and suppose the row's maximum is in C. Every token t outside C has `value(t) <= m`; dividing by the
//! positive `t` and rounding are monotone, so `value(t) / t <= m / t`. If `m / t < floor` (strict), no token outside C is kept, so the
//! kept set, its order and its values are the same in C as in the whole row, and `try_choose` on C with `top_k` 0 returns the reference
//! token (top_p off). The strictness rules out a token outside C tied with the floor. When C is the whole vocabulary the claim is trivial.
//! With `top_p` on, the probabilities are normalised over every token, so no subset of the row can certify the cumulative cut: such a
//! row is answered from the full row whenever it is read (min_p could not be certified), and otherwise keeps the capped behaviour
//! ([`Certificate::Capped`]).
//!
//! **Temperature 0** is the argmax, which candidate 0 already is: the cutoff never matters. **min_p 0 and top_p off** (no cutoff of any
//! kind) keeps every token of the vocabulary, so every row needs the full row.
use crate::{check_row, try_choose, uniform, Sampling, SamplingError};

/// Whether an uncapped request differs from the capped one at all for `s`: not at temperature 0 (the argmax), and not with `top_p` on
/// and `min_p` off (the cumulative cut cannot be certified, and nothing would ever read the full row, so the capped behaviour stays).
pub fn applies(s: &Sampling) -> bool {
    let top_p_on = s.top_p > 0.0 && s.top_p < 1.0;
    s.temperature > 0.0 && !(top_p_on && s.min_p <= 0.0)
}

/// What the candidates prove for one uncapped row ([`certify`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Certificate {
    /// The candidates hold every token the uncapped sampler keeps: sample them with `top_k` 0. `widened` says whether more tokens are kept
    /// than the capped `top_k` would have kept (the reply differs from the capped one on this row).
    Exact { widened: bool },
    /// `top_p` is on and min_p proved the kept set inside the candidates: the cumulative cut needs the whole vocabulary's mass, so the row
    /// keeps the capped behaviour (`try_choose` with the request's `top_k`).
    Capped,
    /// The candidates may miss a kept token: read the full row and sample it with [`choose_full`].
    ReadFull,
}

/// Decide one row from its candidates. `values`/`ids` are the candidates in any order (the values the sampler ranks: after penalties,
/// when there are any), `outside_max` an upper bound on the value of every token NOT among the candidates (the smallest raw candidate
/// value: penalties that only lower a logit keep every outside token at or below it), `max_certified` whether the row's maximum is
/// known to be among the candidates, `vocab` the vocabulary size. `s` passed [`applies`] and `Sampling::validate`.
pub fn certify(
    values: &[f32],
    ids: &[u32],
    outside_max: f32,
    max_certified: bool,
    s: &Sampling,
    vocab: usize,
) -> Result<Certificate, SamplingError> {
    check_row(values, ids)?;
    let top_p_on = s.top_p > 0.0 && s.top_p < 1.0;
    let t = s.temperature.max(1e-6);
    let kept_over_cap = |floor: f64| s.top_k > 0 && values.iter().filter(|&&v| v as f64 / t >= floor).count() > s.top_k;
    if values.len() >= vocab {
        // the candidates are the vocabulary
        if top_p_on {
            return Ok(Certificate::ReadFull);
        }
        let floor = if s.min_p > 0.0 { max_scaled(values, t) + s.min_p.ln() } else { f64::NEG_INFINITY };
        return Ok(Certificate::Exact { widened: kept_over_cap(floor) });
    }
    if s.min_p <= 0.0 || !max_certified || outside_max.is_nan() {
        return Ok(Certificate::ReadFull);
    }
    let floor = max_scaled(values, t) + s.min_p.ln();
    if (outside_max as f64 / t) < floor {
        if top_p_on {
            return Ok(Certificate::Capped);
        }
        return Ok(Certificate::Exact { widened: kept_over_cap(floor) });
    }
    Ok(Certificate::ReadFull)
}

fn max_scaled(values: &[f32], t: f64) -> f64 {
    let mx = values.iter().copied().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    mx as f64 / t
}

/// The row as (ids, values) in `try_choose`'s order: value descending (0.0 and -0.0 equal), id ascending. No NaN.
fn sorted_row(logits: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let mut keys: Vec<u64> = logits
        .iter()
        .enumerate()
        .map(|(id, &v)| {
            let b = if v == 0.0 { 0u32 } else { v.to_bits() };
            // a total order on the bits that is ascending in value, inverted for descending, then the id ascending
            let ascending = if b >> 31 == 1 { !b } else { b | 0x8000_0000 };
            ((!ascending as u64) << 32) | id as u64
        })
        .collect();
    keys.sort_unstable();
    let ids: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
    let values = ids.iter().map(|&i| logits[i as usize]).collect();
    (ids, values)
}

/// The reference: `try_choose` on the whole row with `top_k` 0. Sorts the vocabulary; [`choose_full`] gives the same token faster.
pub fn reference(logits: &[f32], position: u64, s: &Sampling) -> Result<u32, SamplingError> {
    let ids: Vec<u32> = (0..logits.len() as u32).collect();
    try_choose(logits, &ids, position, &Sampling { top_k: 0, ..*s })
}

/// The uncapped answer from a full logits row (one value per token id): exactly [`reference`]. With `top_p` off it does not sort the
/// vocabulary: it keeps the tokens at or above the min_p floor and takes the best `value / t + g` among them, an exact score tie going to
/// the token `try_choose` meets first (higher value, then lower id). With `top_p` on it is `try_choose` itself (the cumulative sum
/// follows the sorted order).
pub fn choose_full(logits: &[f32], position: u64, s: &Sampling) -> Result<u32, SamplingError> {
    s.validate()?;
    if logits.is_empty() {
        return Err(SamplingError::NoCandidates);
    }
    if logits.iter().any(|v| v.is_nan()) {
        return Err(SamplingError::NanLogit);
    }
    if s.temperature == 0.0 {
        return reference(logits, position, s);
    }
    if s.top_p > 0.0 && s.top_p < 1.0 {
        // the cumulative cut follows the sorted order: hand `try_choose` the row already in its order (value descending, id ascending),
        // sorted as packed integer keys, which is several times faster than its comparison sort of indices (its own stable sort of an
        // already sorted row is one linear pass)
        let (ids, values) = sorted_row(logits);
        return try_choose(&values, &ids, position, &Sampling { top_k: 0, ..*s });
    }
    let t = s.temperature.max(1e-6);
    let floor = if s.min_p > 0.0 { max_scaled(logits, t) + s.min_p.ln() } else { f64::NEG_INFINITY };
    let mut best: Option<(u32, f32)> = None;
    let mut best_score = f64::NEG_INFINITY;
    // ids ascending: a later id beats an equal score only with a strictly higher value (try_choose meets higher values first, and
    // among equal values the lower id)
    for (id, &v) in logits.iter().enumerate() {
        let scaled = v as f64 / t;
        if scaled < floor {
            continue;
        }
        let u = uniform(s.seed, position, id as u64);
        let g = -((-(u.ln())).ln());
        let score = scaled + g;
        let wins = match best {
            None => true,
            Some((_, bv)) => score > best_score || (score == best_score && v > bv),
        };
        if wins {
            best = Some((id as u32, v));
            best_score = score;
        }
    }
    // the maximum always reaches the floor (ln(min_p) <= 0), so `best` is set
    Ok(best.map(|(id, _)| id).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::top_candidates;

    fn rng(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn row(vocab: usize, seed: u64, ties: bool) -> Vec<f32> {
        let mut r = seed;
        (0..vocab)
            .map(|_| if ties { (rng(&mut r) % 9) as f32 - 4.0 } else { (rng(&mut r) % 100_000) as f32 / 7919.0 - 6.0 })
            .collect()
    }

    /// The packed-key sort is `try_choose`'s order: signed zeros tie, infinities and subnormals sort by value, ties by id.
    #[test]
    fn sorted_row_is_the_samplers_order() {
        let mut logits = row(300, 5, true);
        logits[3] = -0.0;
        logits[9] = 0.0;
        logits[1] = 0.0;
        logits[20] = f32::INFINITY;
        logits[21] = f32::NEG_INFINITY;
        logits[22] = f32::MIN_POSITIVE / 4.0;
        logits[23] = -f32::MIN_POSITIVE / 4.0;
        let (ids, values) = sorted_row(&logits);
        let all: Vec<u32> = (0..logits.len() as u32).collect();
        let want = crate::order(&logits, &all);
        assert_eq!(ids, want.iter().map(|&i| i as u32).collect::<Vec<_>>());
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|&i| logits[i].to_bits()).collect::<Vec<_>>()
        );
    }

    /// `choose_full` is the reference token for token, ties and every parameter shape included.
    #[test]
    fn choose_full_equals_the_reference() {
        for (vocab, ties) in [(1usize, false), (7, true), (300, false), (300, true), (5000, false)] {
            let logits = row(vocab, vocab as u64 * 7 + ties as u64, ties);
            for &(temperature, top_p, min_p) in &[
                (1.0, 1.0, 0.0),
                (0.7, 1.0, 0.05),
                (1.3, 0.0, 0.2),
                (1.0, 1.0, 1.0),
                (0.0, 1.0, 0.0),
                (0.9, 0.9, 0.05),
                (2.0, 0.5, 0.0),
            ] {
                for pos in 0..40u64 {
                    let s = Sampling { seed: pos * 31 + 5, temperature, top_k: 56, top_p, min_p };
                    assert_eq!(
                        choose_full(&logits, pos, &s),
                        reference(&logits, pos, &s),
                        "vocab {vocab} ties {ties} {s:?} position {pos}"
                    );
                }
            }
        }
    }

    /// Exact score ties (values so large that the noise is absorbed): the token `try_choose` meets first wins, the lowest id among
    /// equal values, whatever order `choose_full` scans in.
    #[test]
    fn exact_score_ties_go_to_the_lowest_id() {
        let mut logits = row(3000, 3, false);
        for id in [2900usize, 5, 9, 1700] {
            logits[id] = 1e30;
        }
        for (top_p, min_p) in [(1.0, 0.0), (1.0, 0.5), (0.9, 0.0)] {
            for pos in 0..20u64 {
                let s = Sampling { seed: pos, temperature: 1.0, top_k: 56, top_p, min_p };
                assert_eq!(choose_full(&logits, pos, &s), Ok(5), "{s:?}");
                assert_eq!(reference(&logits, pos, &s), Ok(5), "{s:?}");
            }
        }
    }

    /// The certificate's three cases on one row family: the 57th candidate below the floor (nothing past the capped cut is kept), the
    /// 57th above but the 64th below (the kept set widens inside the candidates), and the 64th above (the full row is needed). In the
    /// first two the candidates' answer is the reference's.
    #[test]
    fn certificate_cases_match_the_reference() {
        let vocab = 4000usize;
        let s0 = Sampling { seed: 3, temperature: 1.0, top_k: 56, top_p: 1.0, min_p: 0.0 };
        // a steep head: token i of the head has value 20 - i * step
        for (step, min_p, want) in [
            (1.0f32, 1e-3f64, "in-cap"), // ln(1e-3) = -6.9: about 7 kept
            (0.15, 1e-4, "widened"),     // ln(1e-4) = -9.2: about 61 kept
            (0.05, 1e-4, "full"),        // about 184 kept
        ] {
            let mut logits = row(vocab, 99, false); // background in [-6, 6.6)
            for (i, v) in logits.iter_mut().enumerate().take(400) {
                *v = 20.0 - i as f32 * step;
            }
            let (ids, vals) = top_candidates(&logits, 64);
            let s = Sampling { min_p, ..s0 };
            let c = certify(&vals, &ids, vals[63], true, &s, vocab).unwrap();
            match want {
                "in-cap" => assert_eq!(c, Certificate::Exact { widened: false }),
                "widened" => assert_eq!(c, Certificate::Exact { widened: true }),
                _ => assert_eq!(c, Certificate::ReadFull),
            }
            for pos in 0..64 {
                let r = reference(&logits, pos, &s).unwrap();
                if let Certificate::Exact { widened } = c {
                    let got = try_choose(&vals, &ids, pos, &Sampling { top_k: 0, ..s }).unwrap();
                    assert_eq!(got, r, "{want} position {pos}");
                    if !widened {
                        // and in the capped cut it is today's answer
                        assert_eq!(try_choose(&vals, &ids, pos, &s).unwrap(), r);
                    }
                }
                assert_eq!(choose_full(&logits, pos, &s).unwrap(), r);
            }
        }
    }

    /// The certificate never claims what it cannot: random rows, random floors; whenever it says Exact, the candidates' answer is the
    /// reference's.
    #[test]
    fn certificate_is_sound_on_random_rows() {
        let vocab = 700usize;
        let mut seed = 17u64;
        let mut exact = 0;
        for case in 0..300u64 {
            let ties = case % 3 == 0;
            let logits = row(vocab, case + 1000, ties);
            let (ids, vals) = top_candidates(&logits, 64);
            let min_p = [0.0, 1e-6, 1e-3, 0.05, 0.3, 1.0][(rng(&mut seed) % 6) as usize];
            let temperature = [0.3, 1.0, 2.5][(rng(&mut seed) % 3) as usize];
            let top_p = [1.0, 0.0, 0.9][(rng(&mut seed) % 3) as usize];
            let s = Sampling { seed: case, temperature, top_k: 56, top_p, min_p };
            match certify(&vals, &ids, vals[63], true, &s, vocab).unwrap() {
                Certificate::Exact { .. } => {
                    exact += 1;
                    for pos in 0..8 {
                        let got = try_choose(&vals, &ids, pos, &Sampling { top_k: 0, ..s }).unwrap();
                        assert_eq!(got, reference(&logits, pos, &s).unwrap(), "case {case} {s:?}");
                    }
                }
                Certificate::Capped => assert!(s.top_p > 0.0 && s.top_p < 1.0 && s.min_p > 0.0),
                Certificate::ReadFull => {}
            }
        }
        assert!(exact > 20, "the random cases hardly ever certified ({exact})");
    }

    #[test]
    fn applies_only_where_the_cutoff_can_matter() {
        let s = Sampling { seed: 0, temperature: 1.0, top_k: 56, top_p: 1.0, min_p: 0.0 };
        assert!(applies(&s));
        assert!(applies(&Sampling { top_p: 0.0, ..s }), "top_p 0 is off");
        assert!(applies(&Sampling { min_p: 0.1, ..s }));
        assert!(applies(&Sampling { top_p: 0.9, min_p: 0.1, ..s }));
        assert!(!applies(&Sampling { top_p: 0.9, ..s }), "top_p on, min_p off: capped");
        assert!(!applies(&Sampling { temperature: 0.0, ..s }), "greedy");
        // the whole vocabulary as candidates: no read
        let logits = row(40, 1, true);
        let (ids, vals) = top_candidates(&logits, 64);
        assert!(matches!(certify(&vals, &ids, vals[39], true, &s, 40).unwrap(), Certificate::Exact { .. }));
        // max not certified, or min_p off: read
        assert_eq!(
            certify(&vals[..30], &ids[..30], vals[29], false, &Sampling { min_p: 0.1, ..s }, 40).unwrap(),
            Certificate::ReadFull
        );
        assert_eq!(certify(&vals[..30], &ids[..30], vals[29], true, &s, 40).unwrap(), Certificate::ReadFull);
    }
}
