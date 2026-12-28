//! A long random run through the engine for the page-pool tests, on one node and on a group: admissions into every slot, prompts forked
//! from documents and from earlier replies, repeats, and cancels in the middle of a prefill or a decode, with a check after every one.

use super::forward::tests::Rng;
use gb_engine::{Backend, Engine, Output, Request, SubmitError};
use gb_sampling::Sampling;

/// One request of a run and what it got.
pub(super) struct Served {
    pub request: Request,
    pub tokens: Vec<u32>,
    pub cancelled: bool,
    pub cached: usize,
}

/// The shape of a run: its seed, how many requests, and the model's vocabulary and window.
pub(super) struct Churn {
    pub seed: u64,
    pub requests: usize,
    pub vocab: usize,
    pub window: usize,
}

impl Churn {
    fn below(r: &mut Rng, n: usize) -> usize {
        (r.next() % n as u64) as usize
    }

    fn text(&self, r: &mut Rng, n: usize) -> Vec<u32> {
        (0..n).map(|_| Self::below(r, self.vocab) as u32).collect()
    }

    /// The next request: a document's head with a new tail, a recent conversation continued or sent again, or a new text.
    fn request(&self, r: &mut Rng, docs: &[Vec<u32>], past: &[Vec<u32>]) -> Request {
        let max_new = 1 + Self::below(r, 24);
        let most = self.window - max_new;
        let kind = Self::below(r, 100);
        let mut prompt = if kind < 45 {
            let d = &docs[Self::below(r, docs.len())];
            // now and then a cut on a page boundary
            let k = 64 + Self::below(r, d.len() - 64);
            d[..if kind < 10 { k.next_multiple_of(256).min(d.len()) } else { k }].to_vec()
        } else if kind < 80 && !past.is_empty() {
            // one of the last eight: the pool holds a handful of entries, and those of older conversations are gone
            past[past.len() - 1 - Self::below(r, past.len().min(8))].clone()
        } else {
            let n = 20 + Self::below(r, self.window - 200);
            self.text(r, n)
        };
        if kind < 70 {
            let n = 1 + Self::below(r, 60);
            prompt.extend(self.text(r, n));
        }
        prompt.truncate(most);
        let sampling = if Self::below(r, 2) == 0 {
            Sampling { temperature: 0.0, top_k: 20, ..Default::default() }
        } else {
            Sampling { seed: r.next(), temperature: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 }
        };
        Request { prompt, sampling, max_new, stop: vec![], draft: true, images: vec![], cache: true }
    }

    /// Runs the requests, every slot busy while any is left, cancelling a random live one about every hundredth step. `check` runs after
    /// every admission, cancel and step. No request may fail, and the engine may not stop making progress.
    pub fn run<B: Backend>(&self, e: &mut Engine<B>, mut check: impl FnMut(&Engine<B>)) -> Vec<Served> {
        let mut r = Rng(self.seed);
        let docs: Vec<Vec<u32>> = (0..5).map(|_| self.text(&mut r, self.window - 400)).collect();
        let (mut past, mut served) = (Vec::new(), Vec::new());
        let mut live: Vec<(u64, Request)> = Vec::new();
        let (mut sent, mut waiting) = (0, None);
        for round in 0.. {
            while waiting.is_some() || sent < self.requests {
                let q = waiting.take().unwrap_or_else(|| {
                    sent += 1;
                    self.request(&mut r, &docs, &past)
                });
                match e.submit_deferred(q.clone()) {
                    Ok(id) => live.push((id, q)),
                    Err(SubmitError::Admit(_)) => {
                        waiting = Some(q);
                        break;
                    }
                    Err(why) => panic!("request {sent}: {why:?}"),
                }
                check(e);
            }
            if live.is_empty() {
                return served;
            }
            if Self::below(&mut r, 100) == 0 {
                let id = live[Self::below(&mut r, live.len())].0;
                assert!(e.cancel(id), "a live request");
                check(e);
            }
            e.step().unwrap();
            assert_eq!(e.take_failed(), Vec::<(u64, String)>::new());
            check(e);
            for o in e.take_outputs() {
                let (_, request) = live.remove(live.iter().position(|l| l.0 == o.id).expect("a live request"));
                let cancelled = o.finish == Some(gb_engine::FinishReason::Cancelled);
                assert!(cancelled || o.tokens.len() == request.max_new, "a request ended early: {:?}", o.finish);
                past.push(request.prompt.iter().chain(&o.tokens).copied().collect());
                served.push(Served { request, tokens: o.tokens, cancelled, cached: o.cached_tokens });
            }
            assert!(round < 400 * self.requests, "the engine stopped making progress");
        }
        unreachable!()
    }
}

/// `reqs` through `e`, each admitted as soon as a slot is free, with `check` after every step; the outputs in the requests' order. No
/// request may fail or stall.
pub(super) fn serve<B: Backend>(e: &mut Engine<B>, reqs: &[Request], mut check: impl FnMut(&Engine<B>)) -> Vec<Output> {
    let (mut ids, mut outs) = (Vec::new(), Vec::<Output>::new());
    let mut steps = 0;
    while outs.len() < reqs.len() {
        while let Some(q) = reqs.get(ids.len()) {
            match e.submit_deferred(q.clone()) {
                Ok(id) => ids.push(id),
                Err(SubmitError::Admit(_)) => break,
                Err(why) => panic!("request {}: {why:?}", ids.len()),
            }
        }
        e.step().unwrap();
        assert_eq!(e.take_failed(), Vec::<(u64, String)>::new());
        check(e);
        outs.extend(e.take_outputs());
        steps += 1;
        assert!(steps < 400 * reqs.len(), "the engine stopped making progress");
    }
    outs.sort_by_key(|o| ids.iter().position(|&i| i == o.id));
    outs
}

/// What a run served is what `e`, an engine without a cache, serves: every token of a request that finished, and the head of it for one
/// that was cancelled. The hits and the cancelled requests, counted.
pub(super) fn same_as_uncached<B: Backend>(served: &[Served], e: &mut Engine<B>) -> (usize, usize) {
    let reqs: Vec<Request> = served.iter().map(|s| s.request.clone()).collect();
    for (i, (s, o)) in served.iter().zip(serve(e, &reqs, |_| ())).enumerate() {
        assert_eq!(o.cached_tokens, 0);
        let n = s.tokens.len();
        assert!(s.cancelled || n == o.tokens.len());
        assert_eq!(s.tokens, o.tokens[..n], "request {i} of {} tokens, {} from the cache", s.request.prompt.len(), s.cached);
    }
    (served.iter().filter(|s| s.cached > 0).count(), served.iter().filter(|s| s.cancelled).count())
}
