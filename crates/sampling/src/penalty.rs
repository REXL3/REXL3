//! Sampling penalties with vLLM's semantics: `logit_bias`, `repetition_penalty`, `frequency_penalty` and `presence_penalty`.
//!
//! The arithmetic is the one of vLLM's `_penalties_kernel` (`vllm/v1/worker/gpu/sample/penalties.py`, Apache-2.0, re-expressed here):
//! on the row's f32 logits, in this order,
//!
//! 1. `logit_bias`: `v = v + bias` for the listed ids;
//! 2. repetition, for every id seen in the prompt or the generated tokens: `v = v * (v > 0 ? 1/θ : θ)` (`1/θ` rounded to f32 first, as
//!    vLLM computes `1.0 / scale`);
//! 3. frequency: `v = v - freq * count` (the product rounded to f32), for every id generated `count > 0` times;
//! 4. presence: `v = v - pres`, for every id generated at least once.
//!
//! Every step is one IEEE f32 operation (Rust never contracts them into a fused multiply-add). vLLM's Triton kernel may fuse step 3 into
//! one FMA, which can differ from this in the last bit of a penalised logit; nothing else differs. The keyed sampler (`try_choose`:
//! temperature, top_k, top_p, min_p) then runs on the adjusted values unchanged.
//!
//! **Ranges** are vLLM's and OpenAI's: presence and frequency from -2 to 2, a repetition penalty above 0 up to 2 (vLLM takes any positive
//! value; 2 is SGLang's bound and twice what any model card recommends), a bias from -100 to 100.
//!
//! **Lowering and raising.** Backends hand the sampler the top candidates of each row, at most 64, not the vocabulary. Penalties that can
//! only lower a logit ([`Penalties::lowers_only`]) keep every token outside that cut below the cut, so [`cut_is_exact`] can prove from
//! the candidates alone when the penalised answer equals the full-vocabulary one. Negative presence or frequency, a repetition penalty
//! below 1 and a positive bias can lift a token from outside the cut, so a row under them is always recomputed from the backend's full
//! logits row: exact, at the cost of reading that row every time.
use std::cmp::Ordering;
use std::fmt;

/// The most `logit_bias` entries one request may carry.
pub const MAX_LOGIT_BIAS: usize = 1024;
/// The bias range is -100 to 100 (OpenAI's and vLLM's); this is its lower end.
pub const MIN_LOGIT_BIAS: f32 = -100.0;
/// The upper end of the bias range.
pub const MAX_LOGIT_BIAS_VALUE: f32 = 100.0;
/// The largest `repetition_penalty` accepted.
pub const MAX_REPETITION: f64 = 2.0;

/// One request's penalties. [`Penalties::default`] is neutral (0, 0, 1, no bias) and changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Penalties {
    /// Subtracted once from every token generated at least once. [-2, 2].
    pub presence: f32,
    /// Subtracted per generation of a token. [-2, 2].
    pub frequency: f32,
    /// θ for every token of the prompt or the generated tokens: a positive logit is divided by it, a negative one multiplied. (0, 2].
    pub repetition: f32,
    /// `(token id, bias)`, ids ascending and unique, every bias in [-100, 100] and not 0.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for Penalties {
    fn default() -> Self {
        Self { presence: 0.0, frequency: 0.0, repetition: 1.0, logit_bias: Vec::new() }
    }
}

/// A penalty a request cannot have, with the request field it is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PenaltyError {
    pub field: &'static str,
    pub message: String,
}

impl fmt::Display for PenaltyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PenaltyError {}

fn refuse(field: &'static str, message: impl Into<String>) -> PenaltyError {
    PenaltyError { field, message: message.into() }
}

impl Penalties {
    /// Penalties from request values: the bias list is sorted by id, and entries of exactly 0 (which change nothing) are dropped, so a
    /// neutral request is [`Penalties::is_neutral`]. A repeated id is refused.
    pub fn new(presence: f32, frequency: f32, repetition: f32, mut logit_bias: Vec<(u32, f32)>) -> Result<Self, PenaltyError> {
        logit_bias.retain(|&(_, b)| b != 0.0);
        logit_bias.sort_by_key(|&(id, _)| id);
        if let Some(w) = logit_bias.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(refuse("logit_bias", format!("logit_bias names token {} twice", w[0].0)));
        }
        let p = Self { presence, frequency, repetition, logit_bias };
        p.validate()?;
        Ok(p)
    }

    /// Whether these penalties change nothing: the engine then takes exactly the path it takes without them.
    pub fn is_neutral(&self) -> bool {
        self.presence == 0.0 && self.frequency == 0.0 && self.repetition == 1.0 && self.logit_bias.iter().all(|&(_, b)| b == 0.0)
    }

    /// Whether these penalties can only lower a logit (no negative presence or frequency, no repetition below 1, no positive bias): only
    /// then can [`cut_is_exact`] prove the candidates hold the penalised answer. Penalties that may raise a token always read the full row.
    pub fn lowers_only(&self) -> bool {
        self.presence >= 0.0 && self.frequency >= 0.0 && self.repetition >= 1.0 && self.logit_bias.iter().all(|&(_, b)| b <= 0.0)
    }

    /// The first request field that is not neutral (for messages), or `None`.
    pub fn first_field(&self) -> Option<&'static str> {
        if self.presence != 0.0 {
            Some("presence_penalty")
        } else if self.frequency != 0.0 {
            Some("frequency_penalty")
        } else if self.repetition != 1.0 {
            Some("repetition_penalty")
        } else if self.logit_bias.iter().any(|&(_, b)| b != 0.0) {
            Some("logit_bias")
        } else {
            None
        }
    }

    /// Refuse what is out of range or not finite, naming the field.
    pub fn validate(&self) -> Result<(), PenaltyError> {
        check_additive("presence_penalty", self.presence as f64)?;
        check_additive("frequency_penalty", self.frequency as f64)?;
        check_repetition(self.repetition as f64)?;
        if self.logit_bias.len() > MAX_LOGIT_BIAS {
            return Err(refuse(
                "logit_bias",
                format!("logit_bias takes at most {MAX_LOGIT_BIAS} tokens, got {}", self.logit_bias.len()),
            ));
        }
        for &(id, b) in &self.logit_bias {
            check_bias(id, b as f64)?;
        }
        if self.logit_bias.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(refuse("logit_bias", "logit_bias ids must be unique"));
        }
        Ok(())
    }

    /// The bias of token `id`, if listed.
    pub fn bias(&self, id: u32) -> Option<f32> {
        self.logit_bias.binary_search_by_key(&id, |&(t, _)| t).ok().map(|i| self.logit_bias[i].1)
    }
}

/// `presence_penalty` or `frequency_penalty` as the request sent it: finite, from -2 to 2.
pub fn check_additive(field: &'static str, v: f64) -> Result<(), PenaltyError> {
    if !v.is_finite() {
        return Err(refuse(field, format!("{field} must be a finite number")));
    }
    if !(-2.0..=2.0).contains(&v) {
        return Err(refuse(field, format!("{field} must be from -2 to 2")));
    }
    Ok(())
}

/// `repetition_penalty` as the request sent it: finite, above 0, at most [`MAX_REPETITION`].
pub fn check_repetition(v: f64) -> Result<(), PenaltyError> {
    if !v.is_finite() {
        return Err(refuse("repetition_penalty", "repetition_penalty must be a finite number"));
    }
    // above 0 once rounded to f32 too, with a finite reciprocal (a positive logit is divided by it)
    let r = v as f32;
    if v <= 0.0 || v > MAX_REPETITION || r <= 0.0 || !(1.0f32 / r).is_finite() {
        return Err(refuse("repetition_penalty", "repetition_penalty must be above 0 and at most 2"));
    }
    Ok(())
}

/// One `logit_bias` value as the request sent it: finite, from -100 to 100.
pub fn check_bias(id: u32, b: f64) -> Result<(), PenaltyError> {
    if !b.is_finite() {
        return Err(refuse("logit_bias", format!("logit_bias for token {id} must be a finite number")));
    }
    if b < MIN_LOGIT_BIAS as f64 || b > MAX_LOGIT_BIAS_VALUE as f64 {
        return Err(refuse("logit_bias", format!("logit_bias for token {id} must be from -100 to 100")));
    }
    Ok(())
}

/// One logit `v` of token `id` after the penalties: `bias` is the token's `logit_bias` entry, `seen` whether it occurs in the prompt or
/// the generated tokens (the repetition scope), `count` how often it was generated (the presence and frequency scope). Never larger than
/// `v` when [`Penalties::lowers_only`] (see [`cut_is_exact`]).
#[inline]
pub fn penalised(v: f32, p: &Penalties, bias: Option<f32>, seen: bool, count: u32) -> f32 {
    let mut v = v;
    if let Some(b) = bias {
        v += b;
    }
    if seen && p.repetition != 1.0 {
        v *= if v > 0.0 { 1.0f32 / p.repetition } else { p.repetition };
    }
    if count > 0 {
        v -= p.frequency * count as f32;
        v -= p.presence;
    }
    v
}

/// How many of a row's best candidates `try_choose` reads with `s` when it is handed `n`: 1 at temperature 0 (the argmax), otherwise
/// `top_k` (top_p and min_p then act inside those), or all `n` without a `top_k`. Its answer is a function of those candidates' ids and
/// values alone.
pub fn needed(s: &crate::Sampling, n: usize) -> usize {
    let k = if s.temperature == 0.0 {
        1
    } else if s.top_k > 0 {
        s.top_k.min(n)
    } else {
        n
    };
    k.max(1).min(n.max(1))
}

/// The cut certificate: whether the penalised top `k` of a row's candidates is the penalised top `k` of the whole vocabulary.
///
/// `raw` are the candidates' logits as the backend returned them, `adjusted` the same candidates after [`penalised`], `ids` their token
/// ids, `vocab` the vocabulary size. The candidates are the backend's top `raw.len()` of the row (by value, ties to the lower id).
///
/// **Claim.** Let C be the candidates, `m` the smallest raw value in C, and `a_k` the k-th largest adjusted value in C under the
/// sampler's order (value descending, id ascending). If `a_k > m`, the k best tokens of the whole vocabulary after the penalties are
/// exactly the k best of C, in the same order, with the same values.
///
/// **Precondition.** [`Penalties::lowers_only`]; the caller never asks otherwise (raising penalties always read the full row).
///
/// **Proof.** Every step of [`penalised`] lowers or keeps a logit when [`Penalties::lowers_only`]: adding a bias
/// `b <= 0` gives `v + b <= v`, and IEEE rounding is monotone, so the rounded sum is `<= v`; for `θ >= 1` the rounded `1/θ` is `<= 1`, so a
/// positive `v` times it is `<= v`, and a non-positive `v` times `θ >= 1` is `<= v`; subtracting `freq * count >= 0` and `pres >= 0` gives
/// `<= v`. So every token t has `adjusted(t) <= raw(t)`. A token t outside C has `raw(t) <= m`, because C is the top of the row. Hence
/// `adjusted(t) <= m < a_k`: t ranks below each of C's k best (all of which have adjusted value `>= a_k`), whatever its id. So the full
/// vocabulary's k best are C's k best. `try_choose` reads only those k (see [`needed`]), so its answer from C equals its answer from
/// the whole vocabulary. The inequality is strict so that a token outside C tied with `a_k` (and perhaps of a lower id) cannot exist.
/// When C is the whole vocabulary the claim holds trivially.
///
/// When the certificate fails the answer from C may differ, and the caller must recompute the row from the full logits (it never
/// approximates).
pub fn cut_is_exact(raw: &[f32], adjusted: &[f32], ids: &[u32], k: usize, vocab: usize) -> bool {
    debug_assert!(raw.len() == adjusted.len() && raw.len() == ids.len());
    if raw.len() >= vocab {
        return true;
    }
    if k == 0 || k > raw.len() {
        return false;
    }
    let m = raw.iter().copied().fold(f32::INFINITY, f32::min);
    let mut idx: Vec<usize> = (0..adjusted.len()).collect();
    idx.sort_by(|&a, &b| adjusted[b].partial_cmp(&adjusted[a]).unwrap_or(Ordering::Equal).then(ids[a].cmp(&ids[b])));
    adjusted[idx[k - 1]] > m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{top_candidates, try_choose, Sampling};

    fn p(presence: f32, frequency: f32, repetition: f32) -> Penalties {
        Penalties { presence, frequency, repetition, logit_bias: Vec::new() }
    }

    /// Hand-computed vectors for each field and their combinations (vLLM's order and f32 arithmetic). Values are chosen so every result
    /// is exact in f32 except where the expected value is written as the same f32 expression.
    #[test]
    fn vllm_semantics_vectors() {
        // (logit, penalties, bias, seen, count, expected)
        let cases: Vec<(f32, Penalties, Option<f32>, bool, u32, f32)> = vec![
            // neutral: nothing changes, signs of zero included
            (2.5, Penalties::default(), None, true, 3, 2.5),
            (-0.0, Penalties::default(), None, true, 3, -0.0),
            // presence: once, whatever the count; not for an id never generated (even if in the prompt)
            (2.5, p(1.5, 0.0, 1.0), None, true, 1, 1.0),
            (2.5, p(1.5, 0.0, 1.0), None, true, 4, 1.0),
            (2.5, p(1.5, 0.0, 1.0), None, true, 0, 2.5),
            // frequency: per generation
            (2.5, p(0.0, 0.5, 1.0), None, true, 3, 1.0),
            (-1.0, p(0.0, 0.25, 1.0), None, true, 2, -1.5),
            // repetition: a positive logit is divided, a negative one multiplied, zero stays zero; unseen ids untouched
            (3.0, p(0.0, 0.0, 1.5), None, true, 0, 3.0 * (1.0f32 / 1.5)),
            (3.0, p(0.0, 0.0, 2.0), None, true, 0, 1.5),
            (-3.0, p(0.0, 0.0, 2.0), None, true, 0, -6.0),
            (0.0, p(0.0, 0.0, 2.0), None, true, 0, 0.0),
            (3.0, p(0.0, 0.0, 2.0), None, false, 0, 3.0),
            // bias first: it can flip the sign the repetition penalty branches on (bias and repetition do not commute)
            (1.0, p(0.0, 0.0, 2.0), Some(-3.0), true, 0, -4.0),
            (1.0, p(0.0, 0.0, 2.0), Some(-0.5), true, 0, 0.25),
            (-100.0, Penalties::default(), Some(-100.0), false, 0, -200.0),
            // all four, in vLLM's order: bias, repetition, frequency, presence
            (5.0, p(1.0, 0.5, 2.0), Some(-1.0), true, 2, 0.0),
            (-1.0, p(1.0, 0.5, 2.0), Some(-1.0), true, 2, -6.0),
            // repetition then presence on a negative logit
            (-2.0, p(0.5, 0.0, 1.5), None, true, 1, -3.5),
        ];
        for (i, (v, pen, bias, seen, count, want)) in cases.into_iter().enumerate() {
            let got = penalised(v, &pen, bias, seen, count);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "case {i}: penalised({v}, {pen:?}, {bias:?}, {seen}, {count}) = {got}, want {want}"
            );
        }
        // the two four-field cases spelled out: 5 - 1 = 4, 4 > 0 so 4 * (1/2) = 2, 2 - 0.5 * 2 = 1, 1 - 1 = 0; and -1 - 1 = -2,
        // -2 <= 0 so -2 * 2 = -4, -4 - 0.5 * 2 = -5, -5 - 1 = -6
    }

    /// vLLM multiplies a positive logit by the f32 `1/θ`; dividing by θ can differ in the last bit. Pin the multiply.
    #[test]
    fn repetition_multiplies_by_the_rounded_reciprocal() {
        let theta = 1.05f32;
        let mut differs = 0;
        for i in 1..20_000u32 {
            let v = i as f32 * 0.000_731;
            let got = penalised(v, &p(0.0, 0.0, theta), None, true, 0);
            assert_eq!(got.to_bits(), (v * (1.0f32 / theta)).to_bits());
            differs += usize::from(got.to_bits() != (v / theta).to_bits());
        }
        assert!(differs > 0, "no value tells the multiply from the divide, so this test pins nothing");
    }

    #[test]
    fn validation_refuses_by_name_what_is_out_of_range() {
        for (pen, field) in [
            (p(-2.1, 0.0, 1.0), "presence_penalty"),
            (p(0.0, -2.01, 1.0), "frequency_penalty"),
            (p(2.5, 0.0, 1.0), "presence_penalty"),
            (p(0.0, 2.01, 1.0), "frequency_penalty"),
            (p(0.0, 0.0, 0.0), "repetition_penalty"),
            (p(0.0, 0.0, -0.5), "repetition_penalty"),
            (p(0.0, 0.0, 2.5), "repetition_penalty"),
            (p(f32::NAN, 0.0, 1.0), "presence_penalty"),
            (p(0.0, 0.0, f32::INFINITY), "repetition_penalty"),
            (Penalties { logit_bias: vec![(3, 100.5)], ..Default::default() }, "logit_bias"),
            (Penalties { logit_bias: vec![(3, -100.5)], ..Default::default() }, "logit_bias"),
            (Penalties { logit_bias: vec![(3, f32::NEG_INFINITY)], ..Default::default() }, "logit_bias"),
        ] {
            let e = pen.validate().unwrap_err();
            assert_eq!(e.field, field, "{pen:?}");
            assert!(e.message.contains(field), "{}", e.message);
        }
        assert!(Penalties::new(0.0, 0.0, 1.0, vec![(4, -1.0), (4, -2.0)]).is_err());
        let many: Vec<(u32, f32)> = (0..=MAX_LOGIT_BIAS as u32).map(|i| (i, -1.0)).collect();
        assert_eq!(Penalties::new(0.0, 0.0, 1.0, many).unwrap_err().field, "logit_bias");
        // the edges of every range are accepted, raising values included
        for pen in [
            p(0.0, 0.0, 1.0),
            p(2.0, 2.0, 2.0),
            p(-2.0, -2.0, 0.01),
            Penalties { logit_bias: vec![(1, -100.0), (2, 100.0)], ..Default::default() },
        ] {
            pen.validate().unwrap();
        }
    }

    #[test]
    fn lowers_only_is_false_for_every_raising_field() {
        assert!(p(1.5, 0.5, 1.2).lowers_only() && Penalties::default().lowers_only());
        for pen in [
            p(-0.1, 0.0, 1.0),
            p(0.0, -0.1, 1.0),
            p(0.0, 0.0, 0.9),
            Penalties { logit_bias: vec![(1, -5.0), (2, 0.5)], ..Default::default() },
        ] {
            assert!(!pen.lowers_only(), "{pen:?}");
        }
    }

    #[test]
    fn zero_biases_are_dropped_so_a_neutral_request_is_neutral() {
        let n = Penalties::new(0.0, 0.0, 1.0, vec![(7, 0.0), (2, -0.0)]).unwrap();
        assert!(n.is_neutral() && n.logit_bias.is_empty() && n.first_field().is_none());
        let b = Penalties::new(0.0, 0.0, 1.0, vec![(9, -1.0), (2, -2.0)]).unwrap();
        assert_eq!(b.logit_bias, vec![(2, -2.0), (9, -1.0)]);
        assert_eq!((b.bias(9), b.bias(3)), (Some(-1.0), None));
        assert_eq!(b.first_field(), Some("logit_bias"));
        assert_eq!(p(0.0, 0.0, 1.05).first_field(), Some("repetition_penalty"));
    }

    #[test]
    fn needed_is_what_try_choose_reads() {
        let s = Sampling { temperature: 0.7, top_k: 20, ..Default::default() };
        assert_eq!(needed(&s, 64), 20);
        assert_eq!(needed(&s, 5), 5);
        assert_eq!(needed(&Sampling { temperature: 0.0, ..s }, 64), 1);
        assert_eq!(needed(&Sampling { top_k: 0, ..s }, 64), 64);
    }

    /// A small deterministic generator for the property tests.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next() % 10_000) as f32 / 10_000.0 * (hi - lo)
        }
    }

    /// The certificate's claim, checked against the full vocabulary: whenever `cut_is_exact` says yes, the penalised sample from the
    /// cut equals the penalised sample from the whole row, at every position; and both branches are taken (else the test proves nothing).
    /// A mutation that weakens the strict inequality to `>=` is caught by `the_certificate_is_strict_at_a_tie`.
    #[test]
    fn a_certified_cut_samples_exactly_what_the_full_vocabulary_samples() {
        let vocab = 400usize;
        let cut = 64usize;
        let mut g = Lcg(41);
        let (mut certified, mut refused, mut refused_and_differs) = (0, 0, 0);
        for trial in 0..300 {
            let row: Vec<f32> = (0..vocab).map(|_| g.f(-6.0, 6.0)).collect();
            let pen = Penalties::new(
                [0.0, 0.5, 1.5, 2.0][trial % 4],
                [0.0, 0.3, 1.0][trial % 3],
                [1.0, 1.05, 1.3, 2.0][trial % 4],
                if trial % 5 == 0 {
                    (0..8).map(|i| (g.next() as u32 % vocab as u32, -(i as f32 + 1.0) * 3.0)).collect()
                } else {
                    vec![]
                },
            )
            .unwrap_or_default();
            // a history over the most likely tokens, as a looping reply has
            let (top_ids, _) = top_candidates(&row, 80);
            let counts: Vec<u32> = (0..vocab)
                .map(|t| u32::from(top_ids[..40].contains(&(t as u32)) && g.next() % 2 == 0) * (1 + g.next() as u32 % 3))
                .collect();
            let prompt: Vec<bool> = (0..vocab).map(|_| g.next() % 3 == 0).collect();
            let adj = |t: usize, v: f32| penalised(v, &pen, pen.bias(t as u32), prompt[t] || counts[t] > 0, counts[t]);
            let full: Vec<f32> = (0..vocab).map(|t| adj(t, row[t])).collect();
            let (ids, raw) = top_candidates(&row, cut);
            let adjusted: Vec<f32> = ids.iter().zip(&raw).map(|(&t, &v)| adj(t as usize, v)).collect();
            for s in [
                Sampling { seed: trial as u64, temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 },
                Sampling { seed: trial as u64, temperature: 0.0, top_k: 20, top_p: 1.0, min_p: 0.0 },
                Sampling { seed: trial as u64, temperature: 1.0, top_k: 56, top_p: 1.0, min_p: 0.05 },
            ] {
                let k = needed(&s, cut);
                let (fid, fval) = top_candidates(&full, cut);
                let ok = cut_is_exact(&raw, &adjusted, &ids, k, vocab);
                for pos in 0..8u64 {
                    let from_cut = try_choose(&adjusted, &ids, pos, &s).unwrap();
                    let from_full = try_choose(&fval, &fid, pos, &s).unwrap();
                    if ok {
                        assert_eq!(
                            from_cut, from_full,
                            "trial {trial} {s:?} position {pos}: a certified cut sampled differently"
                        );
                    } else if from_cut != from_full {
                        refused_and_differs += 1;
                    }
                }
                if ok {
                    certified += 1;
                } else {
                    refused += 1;
                }
            }
        }
        assert!(certified > 0 && refused > 0, "certified {certified}, refused {refused}: both branches must be exercised");
        assert!(refused_and_differs > 0, "no refused cut ever differed: the fallback would be untested by need");
    }

    #[test]
    fn the_certificate_is_strict_at_a_tie() {
        // vocab 4, cut of 2: the cut's boundary raw value is 1.0; token 0 (outside, raw 1.0, lowest id) ties the penalised 2nd best
        let ids = [2u32, 3];
        let raw = [3.0f32, 1.0];
        let adjusted = [3.0f32, 1.0]; // unpenalised
        assert!(
            !cut_is_exact(&raw, &adjusted, &ids, 2, 4),
            "a tie at the boundary must not certify: token 0 could outrank token 3"
        );
        assert!(cut_is_exact(&raw, &adjusted, &ids, 1, 4), "the best is strictly above the boundary");
        // the whole vocabulary is always exact
        assert!(cut_is_exact(&raw, &[-9.0, -9.0], &ids, 2, 2));
    }

    #[test]
    fn lowering_penalties_never_raise_a_logit() {
        let mut g = Lcg(7);
        for _ in 0..50_000 {
            let v = match g.next() % 6 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::MAX,
                3 => -f32::MAX,
                _ => g.f(-80.0, 80.0),
            };
            let pen = Penalties {
                presence: g.f(0.0, 2.0),
                frequency: g.f(0.0, 2.0),
                repetition: g.f(1.0, 2.0),
                logit_bias: vec![(0, g.f(-100.0, 0.0))],
            };
            let bias = (g.next() % 2 == 0).then(|| pen.logit_bias[0].1);
            let out = penalised(v, &pen, bias, g.next() % 2 == 0, (g.next() % 4) as u32);
            assert!(out <= v, "{v} -> {out} under {pen:?}");
        }
    }
}
