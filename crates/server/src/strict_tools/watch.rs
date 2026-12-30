//! The engine-side rule of a reply that is free text with strict tools: it watches the text for the opening of a call and holds the call, token
//! by token, to the grammar of the request's calls ([`super::grammar`]). Outside the calls a token is refused only when it opens a call and
//! goes on with what no call can.
//!
//! **Where a call opens** is what the reply's reader goes by too ([`super::Reader`], [`super::heads`]): after the reasoning block, the head of a
//! call to an offered function in the text, however its tokens are cut; in Mistral's syntax the token `[TOOL_CALLS]`, inside the reasoning
//! too.
//!
//! **Exactness.** The state is a pure function of the committed tokens, as in `structured`: the last bytes of the text, or the matcher after
//! the call's tokens. A verify window may cross the opening or the end of a call: [`CallRule::along`] follows it and takes everything back.
use super::heads::{Heads, Scan};
use super::Calls;
use crate::structured::{failed, next_in_grammar, Counters, GrammarEnv, Next};
use gb_engine::{TokenConstraint, Verdict};
use llguidance::toktrie::{TokEnv, TokTrie};
use llguidance::Matcher;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::Instant;

/// The rule of one reply ([`TokenConstraint`]).
pub struct CallRule {
    watch: Watch,
    place: Place,
    /// The committed call; at the grammar's start outside of one.
    call: Held,
    /// A call that begins inside a verify path; at the grammar's start between verdicts.
    ahead: Held,
    /// The path of the last verdict inside a call and what may follow it. The engine asks again when it reads the row in full.
    judged: Option<(Vec<u32>, Next)>,
    counters: Arc<Counters>,
}

/// Where a reply is: a pure function of its committed tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    /// In free text. `tail`: its last bytes when a call's head may have begun in them. `thinking`: in the reasoning block, whose end is looked
    /// for first.
    Text {
        thinking: bool,
        tail: Vec<u8>,
    },
    Call,
}

/// A grammar's matcher and how many tokens of a call it has taken.
struct Held {
    m: Matcher,
    taken: usize,
}

impl Held {
    /// Take all of `tokens`. False when the grammar refuses one: then none is taken.
    fn take(&mut self, tokens: &[u32]) -> bool {
        let n = self.m.try_consume_tokens(tokens).unwrap_or(0);
        self.taken += n;
        n == tokens.len() || {
            let _ = self.back_to(self.taken - n);
            false
        }
    }

    fn back_to(&mut self, taken: usize) -> Result<(), String> {
        let n = self.taken - taken;
        self.taken = taken;
        if n == 0 {
            return Ok(());
        }
        self.m.rollback(n).map_err(|e| failed(&e))
    }
}

/// What the rule looks for in the text.
struct Watch {
    tokens: TokEnv,
    vocab: u32,
    /// The text and the token that end the reasoning.
    close: (String, Option<u32>),
    heads: Heads,
    /// The control token that opens a call, and its text.
    token: Option<(u32, Vec<u8>)>,
    /// Whether that token alone opens one, and the calls run to the end of the reply (Mistral's syntax).
    by_id: bool,
    /// Whether the reply's text leaves the special tokens out (`skip_special_tokens`).
    skip_special: bool,
    stops: Vec<u32>,
}

/// What a token does in free text.
enum Read {
    Text(Place),
    /// It opens a call; the grammar reads these tokens for it.
    Opens(Vec<u32>),
}

/// Where a reply begins and how its text is read.
pub struct Start {
    /// Inside a reasoning block, which `close` ends: its text and, when it is one token, that token.
    pub in_reasoning: bool,
    pub close: (String, Option<u32>),
    pub skip_special: bool,
    /// The reply's stop ids.
    pub stops: Vec<u32>,
}

impl Watch {
    fn new(env: &GrammarEnv, calls: &Calls, start: Start) -> Self {
        let (tokens, layout) = (env.tok_env(), calls.layout);
        let spelled = |t| tokens.tok_trie().token(t).get(1..).unwrap_or_default().to_vec();
        Self {
            vocab: env.trie_vocab,
            close: start.close,
            heads: Heads::new(layout, calls.tools.iter().map(|t| t.name.as_str())),
            token: layout.opening_token().map(|t| (t, spelled(t))),
            by_id: layout.by_id(),
            skip_special: start.skip_special,
            stops: start.stops,
            tokens,
        }
    }

    /// Token `t` after `tail` in free text. The new tail is as much of the text's end as the next token may continue: the beginning of a
    /// call's head, or of the reasoning's end.
    fn read(&self, thinking: bool, tail: &[u8], t: u32) -> Read {
        let trie = self.tokens.tok_trie();
        let bytes = if t < self.vocab { trie.token(t) } else { &[] };
        let bytes = match (bytes.strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER]), &self.token) {
            (None, _) => bytes,
            (Some(_), _) if thinking && self.close.1 == Some(t) => self.close.0.as_bytes(),
            (Some(_), Some((token, _))) if !thinking && self.by_id && *token == t => return Read::Opens(vec![t]),
            // the reader is shown the text of this one
            (Some(name), Some((token, _))) if *token == t => name,
            (Some(_), _) if self.skip_special => &[],
            (Some(name), _) => name,
        };
        let free = |thinking, tail: &[u8]| Read::Text(Place::Text { thinking, tail: tail.to_vec() });
        let first = if thinking { self.close.0.as_bytes().first().copied() } else { Some(b'<') };
        if tail.is_empty() && !first.is_some_and(|b| bytes.contains(&b)) {
            return free(thinking, &[]);
        }
        let text = [tail, bytes].concat();
        let mut text = &text[..];
        if thinking {
            let close = self.close.0.as_bytes();
            match text.windows(close.len().max(1)).position(|w| w == close) {
                Some(at) => text = &text[at + close.len()..],
                None => {
                    let kept = (0..close.len()).rev().find(|&n| text.ends_with(&close[..n])).unwrap_or(0);
                    return free(true, &text[text.len() - kept..]);
                }
            }
        }
        match self.heads.scan(text) {
            Scan::No => free(false, &[]),
            Scan::Maybe(at) => free(false, &text[at..]),
            Scan::Opens { at, .. } => {
                let call = &text[at..];
                // the grammar reads a control token by its id, whichever tokens spelled it
                let by_token = self.token.as_ref().and_then(|(t, spelled)| Some((*t, call.strip_prefix(&spelled[..])?)));
                let (token, rest) = by_token.map_or((None, call), |(t, rest)| (Some(t), rest));
                Read::Opens(token.into_iter().chain(trie.greedy_tokenize(rest)).collect())
            }
        }
    }

    /// The place after token `t` at `place`; `None` when the rule refuses it. `held` takes the tokens of a call.
    fn step(&self, place: &Place, t: u32, held: &mut Held) -> Option<Place> {
        match place {
            Place::Text { thinking, tail } => match self.read(*thinking, tail, t) {
                Read::Text(place) => Some(place),
                Read::Opens(tokens) => held.take(&tokens).then_some(Place::Call),
            },
            // the end of the reply, where the grammar is complete
            Place::Call if self.stops.contains(&t) => held.m.is_accepting().unwrap_or(false).then_some(Place::Call),
            Place::Call if t >= self.vocab || !held.take(&[t]) => None,
            Place::Call if !self.by_id && held.m.is_accepting().unwrap_or(false) => Some(Place::after_a_call()),
            Place::Call => Some(Place::Call),
        }
    }
}

impl Place {
    fn after_a_call() -> Self {
        Self::Text { thinking: false, tail: Vec::new() }
    }
}

impl CallRule {
    /// The rule of a reply whose `calls` `matcher` holds, at the start of their grammar ([`super::grammar`]).
    pub fn new(matcher: Matcher, env: &GrammarEnv, calls: &Calls, start: Start, counters: Arc<Counters>) -> Self {
        counters.requests.fetch_add(1, Relaxed);
        // a control token opens Mistral's calls inside the reasoning too, so nothing is looked for there
        let place = Place::Text { thinking: start.in_reasoning && !calls.layout.by_id(), tail: Vec::new() };
        let ahead = Held { m: matcher.deep_clone(), taken: 0 };
        let call = Held { m: matcher, taken: 0 };
        Self { watch: Watch::new(env, calls, start), place, call, ahead, judged: None, counters }
    }

    /// Whether the committed reply stands inside a call.
    #[cfg(test)]
    pub(super) fn in_call(&self) -> bool {
        self.place == Place::Call
    }

    /// Follow `path` from the committed place as far as the rule allows, and give `then` the place it led to, the matcher there and how many
    /// tokens were allowed. Both matchers are then back where they were.
    fn along<T>(
        &mut self,
        path: &[u32],
        then: impl FnOnce(&Watch, &Place, &mut Held, usize) -> Result<T, String>,
    ) -> Result<T, String> {
        let taken = self.call.taken;
        let mut place = self.place.clone();
        let mut held = if place == Place::Call { &mut self.call } else { &mut self.ahead };
        let mut allowed = 0;
        for &t in path {
            let Some(next) = self.watch.step(&place, t, held) else { break };
            if place == Place::Call && next != Place::Call {
                // the call has ended: `ahead` takes the next one
                held = &mut self.ahead;
                held.back_to(0)?;
            }
            place = next;
            allowed += 1;
            if self.watch.stops.contains(&t) {
                break; // nothing follows the end of the reply
            }
        }
        let out = then(&self.watch, &place, held, allowed);
        self.ahead.back_to(0)?;
        self.call.back_to(taken)?;
        out
    }

    /// Whether the rule allows `t` at `place`, in free text.
    fn free(watch: &Watch, place: &Place, held: &mut Held, t: u32) -> bool {
        let allowed = watch.step(place, t, held).is_some();
        held.back_to(0).is_ok() && allowed
    }
}

const REFUSED: &str = "a token inside a verify path is not one the rule allows";

impl TokenConstraint for CallRule {
    fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
        let t0 = Instant::now();
        self.judged = None;
        let mut judged = None;
        let verdict = self.along(path, |watch, place, held, allowed| {
            if allowed < path.len() {
                return Err(REFUSED.to_string());
            }
            if *place != Place::Call {
                let keep: Vec<bool> = ids.iter().map(|&t| Self::free(watch, place, held, t)).collect();
                return Ok(if keep.iter().all(|&k| k) { Verdict::Free } else { Verdict::Allowed { keep, more: true } });
            }
            let next = next_in_grammar(&mut held.m, &watch.stops, watch.vocab, Vec::new())?;
            let verdict = next.verdict(ids);
            judged = Some(next);
            Ok(verdict)
        })?;
        match &judged {
            Some(Next::One(_)) => self.counters.forced.fetch_add(1, Relaxed),
            Some(_) => self.counters.filtered.fetch_add(1, Relaxed),
            None => 0,
        };
        self.judged = judged.map(|next| (path.to_vec(), next));
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(verdict)
    }

    fn each_allowed(&mut self, path: &[u32], vocab: usize, each: &mut dyn FnMut(u32)) -> Result<(), String> {
        let t0 = Instant::now();
        let judged = self.judged.take_if(|(at, _)| at == path).map(|(_, next)| next);
        self.along(path, |watch, place, held, allowed| {
            if allowed < path.len() {
                return Err(REFUSED.to_string());
            }
            match judged {
                Some(next) => next.each(vocab, each),
                None if *place == Place::Call => {
                    next_in_grammar(&mut held.m, &watch.stops, watch.vocab, Vec::new())?.each(vocab, each)
                }
                None => (0..vocab as u32).filter(|&t| Self::free(watch, place, held, t)).for_each(each),
            }
            Ok(())
        })?;
        self.counters.full_rows.fetch_add(1, Relaxed);
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    fn valid_prefix(&mut self, drafts: &[u32]) -> usize {
        let t0 = Instant::now();
        let allowed = self.along(drafts, |_, _, _, allowed| Ok(allowed)).unwrap_or(0);
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        allowed
    }

    fn commit(&mut self, token: u32) -> Result<(), String> {
        let t0 = Instant::now();
        self.judged = None;
        let next = self.watch.step(&self.place, token, &mut self.call);
        let next = next.ok_or_else(|| format!("token {token} is not one the grammar allows"))?;
        if next != Place::Call {
            self.call.back_to(0)?;
        }
        self.place = next;
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

#[cfg(test)]
#[path = "watch_tests.rs"]
mod watch_tests;
