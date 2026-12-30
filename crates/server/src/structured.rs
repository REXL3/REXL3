//! Structured output: `response_format` `json_object` and `json_schema` on chat completions, enforced token by token through the engine's
//! constrained sampling (`gb_engine::constraint`) with a grammar compiled by llguidance (MIT, `THIRD_PARTY_NOTICES.md`).
//!
//! **What a reply is held to.** After the reasoning block (when the reply starts inside one), the content must be a JSON value the
//! grammar accepts, and the reply ends with the model's end-of-turn token as soon as the grammar is complete and the model chooses to,
//! or when nothing but the end is allowed. Inside the reasoning block nothing is constrained: the rule starts at the family's one-token
//! reasoning close (a reasoning budget's forced close counts). Special tokens are never allowed inside the JSON.
//!
//! A model that writes its own reasoning block (its prompt never ends inside one) may open it before the answer, once, as its reply's first
//! tokens ([`OwnBlocks`]): the reply reasons exactly when the model would, and a reply that starts with the answer is held to the grammar
//! from its first token.
//!
//! **Exactness.** The rule's state is a pure function of the committed tokens (the llguidance matcher's state after consuming them), so
//! drafted == serial and cached == cold hold as the engine's constraint module explains. llguidance's limits are counted in work units,
//! never in time, so a mask never depends on how fast the host is.
//!
//! **The model chooses every value.** The backend returns a row's 64 most likely tokens. When too few of them are ones the grammar allows,
//! the engine reads the whole row and samples the most likely of all the allowed tokens (`gb_engine::constraint::choose`), so the reply is
//! what a mask over the whole vocabulary gives. The rule never picks a value itself. The count of such rows is reported
//! (`rexl3_structured_full_rows_total`).
//!
//! **Compiled grammars are cached.** A [`GrammarEnv`] keeps the compiled start state of up to [`GRAMMAR_CACHE_ENTRIES`] grammars, and of
//! up to [`GRAMMAR_CACHE_SCHEMA_BYTES`] of canonical schema text, least recently used out first. A request's grammar is looked up by its
//! [`GrammarKey`]. A hit and a compile give the same matcher (each request gets a deep copy of the cached state), and a refused schema is
//! never kept. The `rexl3_structured_grammar_*` counters say how often the cache served, and what the compiles cost.
//!
//! **Refused by name (400, `param` set).** `response_format` types other than `text`, `json_object` and `json_schema`; a `json_schema`
//! without an object `schema`, or one llguidance cannot compile (an unsupported keyword is named in the message) or whose start exceeds
//! llguidance's limits ([`GrammarEnv::admit`]); structured output together with `tools` (unless `tool_choice` is `"none"`); a model
//! whose reply starts in a reasoning block it has no one-token close for.
use crate::api::ApiError;
use crate::field_policy::bad;
use gb_engine::{TokenConstraint, Verdict};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// The whitespace a constrained reply may start with (the templates' separator after the reasoning close), as a Lark terminal.
pub const LEAD: &str = "LEAD: /[ \\n]{1,4}/";

/// Bytes a `json_schema.schema` may serialize to (the request body limit bounds it too).
pub const MAX_SCHEMA_BYTES: usize = 1 << 20;

/// Gives each [`GrammarEnv`] its identity in the cache keys.
static NEXT_ENV: AtomicU64 = AtomicU64::new(1);

/// The tokenizer as the grammar engine sees it: every token id's bytes, built once per server from `tokenizer.json`.
pub struct GrammarEnv {
    factory: ParserFactory,
    /// Token ids the tokenizer knows; the model's logits may have more columns (padding), which are never allowed.
    pub(crate) trie_vocab: u32,
    /// This environment's identity in the cache keys: its factory is never shared with another environment.
    id: u64,
    /// The compiled grammars of this environment, by [`GrammarKey`].
    cache: GrammarCache,
}

impl GrammarEnv {
    /// From the text of `tokenizer.json` and the reply's end-of-turn id.
    pub fn from_tokenizer_json(json: &str, eos: u32) -> Result<Self, String> {
        let v: Value = serde_json::from_str(json).map_err(|e| format!("tokenizer.json: {e}"))?;
        let words = llguidance::token_bytes_from_tokenizer_json(&v).map_err(|e| format!("tokenizer.json token bytes: {e}"))?;
        Self::from_words(words, eos)
    }

    /// From each token id's bytes (special tokens carry the `TokTrie::SPECIAL_TOKEN_MARKER` prefix, as llguidance's own reader writes them).
    pub fn from_words(mut words: Vec<Vec<u8>>, eos: u32) -> Result<Self, String> {
        if words.len() <= eos as usize {
            words.resize(eos as usize + 1, Vec::new());
        }
        let info = TokRxInfo::new(words.len() as u32, eos);
        let trie = TokTrie::from(&info, &words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env).map_err(|e| format!("grammar engine: {e}"))?;
        factory.quiet();
        let id = NEXT_ENV.fetch_add(1, Relaxed);
        let cache = GrammarCache::new(GRAMMAR_CACHE_ENTRIES, GRAMMAR_CACHE_SCHEMA_BYTES);
        Ok(Self { factory, trie_vocab: words.len() as u32, id, cache })
    }

    /// The tokens' bytes, shared.
    pub(crate) fn tok_env(&self) -> TokEnv {
        self.factory.tok_env().clone()
    }

    /// The bytes token `id` stands for (special tokens with the marker prefix).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.factory.tok_env().tok_trie().token(id).to_vec()
    }

    /// The matcher a structured reply of `format` starts from when `close` is the reasoning close token: a deep copy of the start state the
    /// cache holds for its grammar, compiled and cached by the first request that asks. `None` for text. Lookups, compiles, evictions and
    /// the time spent here are counted in `counters`.
    pub fn matcher_for(
        &self,
        format: &ResponseFormat,
        close: Option<u32>,
        param: &str,
        counters: &Counters,
    ) -> Result<Option<Matcher>, ApiError> {
        let Some(key) = GrammarKey::new(self.id, format, close) else { return Ok(None) };
        self.cached(key, counters, || match format.grammar() {
            Some(grammar) => self.compile(grammar, param),
            None => Err(bad(param, "a text reply has no grammar")),
        })
        .map(Some)
    }

    /// The matcher of a reply's tool calls, from the same cache: `tool_choice::grammar` or `strict_tools::grammar` writes `lark`, and `head`
    /// is the most bytes one of its calls writes before the first value (`tool_choice::head_bytes`), which the admission walk goes through
    /// first.
    pub fn matcher_for_calls(
        &self,
        lark: String,
        head: usize,
        close: Option<u32>,
        param: &str,
        counters: &Counters,
    ) -> Result<Matcher, ApiError> {
        let key = GrammarKey { env: self.id, kind: "tool_calls", schema: lark.clone().into_bytes(), layout: LAYOUT, close };
        let steps = head.min(ADMISSION_HEAD) + ADMISSION_STEPS;
        self.cached(key, counters, || self.compile_walking(TopLevelGrammar::from_lark(lark), param, steps))
    }

    fn cached(
        &self,
        key: GrammarKey,
        counters: &Counters,
        compile: impl FnOnce() -> Result<Matcher, ApiError>,
    ) -> Result<Matcher, ApiError> {
        let t0 = Instant::now();
        let matcher = self.cache.get_or_compile(key, counters, || {
            counters.grammar_compiles.fetch_add(1, Relaxed);
            compile()
        });
        counters.grammar_setup_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        matcher
    }

    /// Compile `grammar` into a matcher at its start state; a grammar llguidance refuses, or one whose start breaks its limits (see
    /// [`GrammarEnv::admit`]), is a 400 on `param`.
    pub fn compile(&self, grammar: TopLevelGrammar, param: &str) -> Result<Matcher, ApiError> {
        self.compile_walking(grammar, param, ADMISSION_STEPS)
    }

    /// [`GrammarEnv::compile`] with an admission walk of `steps` tokens.
    fn compile_walking(&self, grammar: TopLevelGrammar, param: &str, steps: usize) -> Result<Matcher, ApiError> {
        // llguidance recurses once per schema property, so the compile runs on a thread with [`COMPILE_STACK_BYTES`] of stack, not on
        // the caller's (a Tokio blocking thread has 2 MiB, and a flat schema of about 10,000 enum properties overflows that and aborts).
        let compiled = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("grammar-compile".into())
                .stack_size(COMPILE_STACK_BYTES)
                .spawn_scoped(scope, move || -> Result<Matcher, String> {
                    let parser = self.factory.create_parser(grammar).map_err(|e| e.to_string())?;
                    let mut m = Matcher::new(Ok(parser));
                    match m.get_error() {
                        Some(e) => Err(e.to_string()),
                        None => self.admit(&mut m, steps).map(|()| m),
                    }
                })
                .map(|worker| worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
        })
        .map_err(|e| {
            ApiError::status(500, "server_error", format!("structured output: could not start the grammar compile: {e}"))
        })?;
        compiled.map_err(|e| bad(param, format!("{param}: {}", short(&e))))
    }

    /// The admission walk: from the start of a reply, take the lowest-id token the grammar allows (never the end of the reply; a control
    /// token where the grammar names one), `most` times at most, reading the mask before each token and after the last, then
    /// roll the walk back to the start state. llguidance checks its limits (items per row, items per mask) as it builds each row and mask. A
    /// schema whose start, or first rows, break them fails on the first decode step as an engine error, which is an HTTP 500; it is the
    /// client's schema that breaks them, so the walk refuses it here, before the request is queued, as a 400 naming the field it came in.
    /// The walk follows one path: a limit broken only on another branch of the grammar still fails while decoding.
    fn admit(&self, m: &mut Matcher, most: usize) -> Result<(), String> {
        let mut steps = 0;
        let trie = self.factory.tok_env().tok_trie();
        loop {
            let mask = m.compute_mask_or_eos().map_err(|e| e.to_string())?;
            if steps == most {
                break;
            }
            let Some(t) =
                (0..self.trie_vocab).find(|&t| mask.is_allowed(t) && t != trie.eos_token() && !trie.token(t).is_empty())
            else {
                break;
            };
            m.consume_token(t).map_err(|e| e.to_string())?;
            steps += 1;
        }
        if steps > 0 {
            m.rollback(steps).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// The compiled grammars a [`GrammarEnv`] keeps before the least recently used one is evicted.
pub const GRAMMAR_CACHE_ENTRIES: usize = 256;

/// The canonical schema bytes the cached grammars may hold together. A compiled grammar grows with its schema, so this bounds the cache's
/// memory along with the entry cap. A schema over it is compiled for its request and not kept.
///
/// The growth is measured by `compiled_size_of_large_schemas_is_measured` (`tests/grammar_cache_size.rs`) on a flat object of required enum
/// properties: its start state keeps 30.5 to 31.1 bytes per serialized schema byte (64, 128 and 256 KiB; the test asserts at most 64x).
/// At this budget that is about 124 MiB of compiled state for that shape. An object of optional properties keeps about 59 bytes per
/// serialized byte (32 and 64 KiB), so other shapes may expand more; lower the budget if the cache must hold less.
pub const GRAMMAR_CACHE_SCHEMA_BYTES: usize = 4 << 20;

/// The layout `ResponseFormat::grammar` writes. Every key carries it: a change to what `grammar` compiles changes this name too.
const LAYOUT: &str = "compact";

/// What a compiled grammar is compiled from. Two requests share an entry only when they would compile the same grammar in the same
/// environment: the environment (its tokenizer and parser factory), the format's kind and the canonical bytes of its schema, the layout,
/// and the reasoning close token the rule starts at. The schema is keyed as serialized, key order included and never normalized: the
/// grammar may depend on that order, so a reordered schema is a separate entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GrammarKey {
    env: u64,
    kind: &'static str,
    schema: Vec<u8>,
    layout: &'static str,
    close: Option<u32>,
}

impl GrammarKey {
    /// The key of `format` in environment `env` under `close`; `None` for text, which has no grammar.
    fn new(env: u64, format: &ResponseFormat, close: Option<u32>) -> Option<Self> {
        let (kind, schema) = match format {
            ResponseFormat::Text => return None,
            ResponseFormat::JsonObject => ("json_object", serde_json::to_vec(&serde_json::json!({"type": "object"}))),
            ResponseFormat::JsonSchema(s) => ("json_schema", serde_json::to_vec(s)),
        };
        Some(Self { env, kind, schema: schema.expect("a JSON value serializes"), layout: LAYOUT, close })
    }
}

/// The start states of one environment's compiled grammars, least recently used first out. A cached state is never handed out: each request
/// gets a deep copy, so no request's state reaches the cache, and a hit starts exactly where a fresh compile starts.
///
/// The cache lock covers bookkeeping only (a lookup, an insert, an eviction). A compile runs with no lock held, so a hit on one grammar never
/// waits for a slow compile of another. The first request for a grammar that is not cached starts a flight for it; a request for the same
/// grammar meanwhile waits on that flight and takes its start state (a hit), so racing requests for one schema still compile it once. A
/// refused grammar is an error for every request that waited on it, and nothing is kept for it.
pub struct GrammarCache {
    state: Mutex<CacheState>,
    max_entries: usize,
    max_schema_bytes: usize,
}

/// A compiled start state, shared by the cache and by the requests that hit it. A copy is taken under this state's own lock, never the
/// cache's: copies of one grammar serialize on it, and copies of different grammars do not meet at all.
type Shared = Arc<Mutex<Matcher>>;

fn copy_of(shared: &Shared) -> Matcher {
    shared.lock().unwrap_or_else(PoisonError::into_inner).deep_clone()
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<Arc<GrammarKey>, Entry>,
    /// The compiles in progress, by key.
    flights: HashMap<Arc<GrammarKey>, Arc<Flight>>,
    /// Each entry's last use (a unique tick) to its key: the first is the least recently used.
    recency: BTreeMap<u64, Arc<GrammarKey>>,
    clock: u64,
    /// The schema bytes of the entries, summed.
    schema_bytes: usize,
}

struct Entry {
    /// The matcher at the grammar's start state.
    start: Shared,
    /// The tick of the last use.
    used: u64,
}

/// One compile in progress: the requests for its grammar wait on `ready` and take the outcome from `done` once it is set.
#[derive(Default)]
struct Flight {
    done: Mutex<Option<Result<Shared, ApiError>>>,
    ready: Condvar,
}

impl Flight {
    fn finish(&self, outcome: Result<Shared, ApiError>) {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner) = Some(outcome);
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<Shared, ApiError> {
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(outcome) = done.as_ref() {
                return outcome.clone();
            }
            done = self.ready.wait(done).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Ends a flight whose compile unwinds, so its waiters get an error instead of waiting forever.
struct FlightGuard<'a> {
    cache: &'a GrammarCache,
    key: &'a Arc<GrammarKey>,
    flight: &'a Arc<Flight>,
    counters: &'a Counters,
    armed: bool,
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let interrupted = ApiError::status(500, "server_error", "the grammar compile was interrupted");
            self.cache.end_flight(self.key, self.flight, Err(interrupted), self.counters);
        }
    }
}

impl GrammarCache {
    pub fn new(max_entries: usize, max_schema_bytes: usize) -> Self {
        Self { state: Mutex::new(CacheState::default()), max_entries: max_entries.max(1), max_schema_bytes }
    }

    fn lock(&self) -> MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A copy of the start state under `key`: from the cache, from a compile already in flight for `key`, or from `compile`, which runs with
    /// no lock held. A compiled state is kept unless its schema is over the byte budget.
    fn get_or_compile(
        &self,
        key: GrammarKey,
        counters: &Counters,
        compile: impl FnOnce() -> Result<Matcher, ApiError>,
    ) -> Result<Matcher, ApiError> {
        let key = Arc::new(key);
        let flight = {
            let mut st = self.lock();
            if let Some(start) = st.hit(&key) {
                drop(st);
                counters.grammar_cache_hits.fetch_add(1, Relaxed);
                return Ok(copy_of(&start));
            }
            if let Some(flight) = st.flights.get(&key).cloned() {
                drop(st);
                counters.grammar_cache_hits.fetch_add(1, Relaxed);
                return flight.wait().map(|start| copy_of(&start));
            }
            counters.grammar_cache_misses.fetch_add(1, Relaxed);
            let flight = Arc::new(Flight::default());
            st.flights.insert(key.clone(), flight.clone());
            flight
        };
        let mut guard = FlightGuard { cache: self, key: &key, flight: &flight, counters, armed: true };
        let outcome = compile().map(|m| Arc::new(Mutex::new(m)));
        guard.armed = false;
        self.end_flight(&key, &flight, outcome.clone(), counters);
        outcome.map(|start| copy_of(&start))
    }

    /// Ends the flight for `key`: it leaves the in-flight set, a compiled state within the byte budget becomes the newest entry (the least
    /// recently used go while a bound is exceeded), and every waiter receives `outcome`.
    fn end_flight(&self, key: &Arc<GrammarKey>, flight: &Flight, outcome: Result<Shared, ApiError>, counters: &Counters) {
        {
            let mut st = self.lock();
            st.flights.remove(key);
            if let Ok(start) = &outcome {
                if key.schema.len() <= self.max_schema_bytes {
                    let evicted = st.insert(key.clone(), start.clone(), self.max_entries, self.max_schema_bytes);
                    counters.grammar_cache_evictions.fetch_add(evicted, Relaxed);
                }
            }
            counters.grammar_cache_entries.store(st.entries.len() as u64, Relaxed);
        }
        flight.finish(outcome);
    }
}

impl CacheState {
    /// A shared start state under `key`, which becomes the most recently used.
    fn hit(&mut self, key: &GrammarKey) -> Option<Shared> {
        let entry = self.entries.get_mut(key)?;
        self.clock += 1;
        let old = std::mem::replace(&mut entry.used, self.clock);
        let k = self.recency.remove(&old).expect("an entry is in the recency order under its last use");
        self.recency.insert(self.clock, k);
        Some(entry.start.clone())
    }

    /// Keep `start` under `key` as the most recently used entry, then evict the least recently used while a bound is exceeded. Returns how
    /// many were evicted.
    fn insert(&mut self, key: Arc<GrammarKey>, start: Shared, max_entries: usize, max_schema_bytes: usize) -> u64 {
        debug_assert!(!self.entries.contains_key(&key), "a key is inserted only after its flight, under the same lock");
        self.clock += 1;
        self.schema_bytes += key.schema.len();
        self.recency.insert(self.clock, key.clone());
        self.entries.insert(key, Entry { start, used: self.clock });
        let mut evicted = 0;
        while self.entries.len() > max_entries || self.schema_bytes > max_schema_bytes {
            let Some((_, lru)) = self.recency.pop_first() else { break };
            self.entries.remove(&*lru);
            self.schema_bytes -= lru.schema.len();
            evicted += 1;
        }
        evicted
    }
}
/// Tokens the admission walk takes from the start of a reply (see [`GrammarEnv::admit`]).
const ADMISSION_STEPS: usize = 32;

/// The most tokens it takes before those to reach the first value of a tool call.
const ADMISSION_HEAD: usize = 256;

fn short(s: &str) -> String {
    let line = s.lines().next().unwrap_or(s);
    line.chars().take(400).collect()
}

/// The stack of the thread a grammar compiles on. llguidance keeps a frame per schema property, and a debug build needs roughly 1 KiB of
/// stack per property: the largest flat schema the byte cap admits (about 23,000 enum properties) overflowed 16 MiB and compiled in 32
/// MiB, so 256 MiB leaves a wide margin. It is reserved address space; pages are committed only as the compile touches them.
const COMPILE_STACK_BYTES: usize = 256 << 20;

/// A request's `response_format`.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseFormat {
    Text,
    /// Any JSON object.
    JsonObject,
    /// A JSON value the schema accepts.
    JsonSchema(Value),
}

impl ResponseFormat {
    /// Read and check `response_format` (absent or null is text).
    pub fn parse(body: &Value) -> Result<Self, ApiError> {
        const P: &str = "response_format";
        let Some(v) = body.get(P).filter(|v| !v.is_null()) else { return Ok(Self::Text) };
        let o = v.as_object().ok_or_else(|| bad(P, "response_format must be an object"))?;
        let ty = o.get("type").and_then(Value::as_str).ok_or_else(|| bad(P, "response_format.type must be a string"))?;
        let only = |keys: &[&str]| -> Result<(), ApiError> {
            match o.keys().find(|k| !keys.contains(&k.as_str())) {
                Some(k) => Err(bad(P, format!("response_format.{k} is not supported for type {ty}"))),
                None => Ok(()),
            }
        };
        match ty {
            "text" => only(&["type"]).map(|_| Self::Text),
            "json_object" => only(&["type"]).map(|_| Self::JsonObject),
            "json_schema" => {
                only(&["type", "json_schema"])?;
                let js = o
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .ok_or_else(|| bad(P, "response_format.json_schema must be an object"))?;
                if let Some(k) = js.keys().find(|k| !["name", "description", "schema", "strict"].contains(&k.as_str())) {
                    return Err(bad(P, format!("response_format.json_schema.{k} is not supported")));
                }
                match js.get("name") {
                    Some(Value::String(n)) if !n.is_empty() && n.len() <= 64 => {}
                    _ => return Err(bad(P, "response_format.json_schema.name must be a string of 1 to 64 bytes")),
                }
                if js.get("description").is_some_and(|d| !d.is_null() && !d.is_string()) {
                    return Err(bad(P, "response_format.json_schema.description must be a string"));
                }
                // every schema is enforced in full: `strict` true and false both get the full schema
                if js.get("strict").is_some_and(|s| !s.is_null() && !s.is_boolean()) {
                    return Err(bad(P, "response_format.json_schema.strict must be a boolean"));
                }
                let schema = match js.get("schema") {
                    None | Some(Value::Null) => serde_json::json!({}),
                    Some(Value::Object(o)) if o.contains_key("x-guidance") => {
                        return Err(bad(P, "response_format.json_schema.schema.x-guidance is not supported"))
                    }
                    Some(s @ Value::Object(_)) => s.clone(),
                    Some(Value::Bool(true)) => serde_json::json!({}),
                    Some(_) => return Err(bad(P, "response_format.json_schema.schema must be an object")),
                };
                let mut w = crate::budget::BoundedWriter::new(MAX_SCHEMA_BYTES);
                if serde_json::to_writer(&mut w, &schema).is_err() {
                    return Err(bad(P, format!("response_format.json_schema.schema exceeds {MAX_SCHEMA_BYTES} bytes")));
                }
                Ok(Self::JsonSchema(schema))
            }
            other => {
                Err(bad(P, format!("response_format type {other:?} is not supported; use text, json_object or json_schema")))
            }
        }
    }

    /// The grammar of this format; `None` for text. The JSON is written in one line with `", "` and `": "` between items (what models
    /// write by habit): no free whitespace inside it, so a reply can never spend its budget on blank space. Up to four spaces or newlines
    /// may come before it: what the templates put after the reasoning close (`</think>\n\n`).
    pub fn grammar(&self) -> Option<TopLevelGrammar> {
        let layout = |mut schema: Value| {
            if let Some(o) = schema.as_object_mut() {
                o.insert(
                    "x-guidance".into(),
                    serde_json::json!({"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": false}),
                );
            }
            TopLevelGrammar::from_lark(format!("{LEAD}\nstart: LEAD? value\nvalue: %json {schema}"))
        };
        match self {
            Self::Text => None,
            Self::JsonObject => Some(layout(serde_json::json!({"type": "object"}))),
            Self::JsonSchema(s) => Some(layout(s.clone())),
        }
    }
}

/// What structured replies have cost, for `/metrics`.
#[derive(Default, Debug)]
pub struct Counters {
    /// Requests served under a grammar.
    pub requests: AtomicU64,
    /// Rows the grammar judged by filtering the candidates.
    pub filtered: AtomicU64,
    /// Tokens committed because the grammar allowed only them (no sampling).
    pub forced: AtomicU64,
    /// Rows read in full because too few of their candidates were allowed (each is one of `filtered`).
    pub full_rows: AtomicU64,
    /// Nanoseconds spent computing masks and advancing the grammar on the engine thread.
    pub grammar_ns: AtomicU64,
    /// Structured requests whose compiled grammar was in the cache.
    pub grammar_cache_hits: AtomicU64,
    /// Structured requests whose compiled grammar was not in the cache (each one compiles it).
    pub grammar_cache_misses: AtomicU64,
    /// Grammars compiled by llguidance: one per miss, a refused schema included.
    pub grammar_compiles: AtomicU64,
    /// Compiled grammars evicted from the cache to keep it within its bounds.
    pub grammar_cache_evictions: AtomicU64,
    /// Compiled grammars the cache holds.
    pub grammar_cache_entries: AtomicU64,
    /// Nanoseconds spent building each structured request's matcher: the cache lookup, and the compile on a miss.
    pub grammar_setup_ns: AtomicU64,
}

impl Counters {
    pub fn render(&self, out: &mut String) {
        use std::fmt::Write;
        let g = |a: &AtomicU64| a.load(Relaxed);
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_requests_total Chat requests served under a grammar (response_format, a forced tool_choice, or strict tools).\n\
             # TYPE rexl3_structured_requests_total counter\nrexl3_structured_requests_total {}",
            g(&self.requests)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_tokens_total Constrained rows by how the grammar decided them: filtered (the model chose among the \
             allowed tokens) or forced (one token allowed). fallback stays 0: no token is chosen without the model.\n\
             # TYPE rexl3_structured_tokens_total counter\n\
             rexl3_structured_tokens_total{{kind=\"filtered\"}} {}\nrexl3_structured_tokens_total{{kind=\"forced\"}} {}\n\
             rexl3_structured_tokens_total{{kind=\"fallback\"}} 0",
            g(&self.filtered),
            g(&self.forced)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_full_rows_total Filtered rows whose most likely tokens held too few allowed ones, so the whole row was \
             read.\n# TYPE rexl3_structured_full_rows_total counter\nrexl3_structured_full_rows_total {}",
            g(&self.full_rows)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_grammar_seconds_total Engine-thread time spent in the grammar (masks, draft checks, commits).\n\
             # TYPE rexl3_structured_grammar_seconds_total counter\nrexl3_structured_grammar_seconds_total {:.6}",
            g(&self.grammar_ns) as f64 / 1e9
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_grammar_cache_lookups_total Structured requests by whether their compiled grammar was cached (hit) or \
             compiled (miss).\n# TYPE rexl3_structured_grammar_cache_lookups_total counter\n\
             rexl3_structured_grammar_cache_lookups_total{{result=\"hit\"}} {}\n\
             rexl3_structured_grammar_cache_lookups_total{{result=\"miss\"}} {}",
            g(&self.grammar_cache_hits),
            g(&self.grammar_cache_misses)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_grammar_compiles_total Grammars compiled by llguidance: one per cache miss, a refused schema included.\n\
             # TYPE rexl3_structured_grammar_compiles_total counter\nrexl3_structured_grammar_compiles_total {}",
            g(&self.grammar_compiles)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_grammar_cache_evictions_total Compiled grammars evicted from the cache, least recently used first.\n\
             # TYPE rexl3_structured_grammar_cache_evictions_total counter\nrexl3_structured_grammar_cache_evictions_total {}\n\
             # HELP rexl3_structured_grammar_cache_entries Compiled grammars the cache holds.\n\
             # TYPE rexl3_structured_grammar_cache_entries gauge\nrexl3_structured_grammar_cache_entries {}",
            g(&self.grammar_cache_evictions),
            g(&self.grammar_cache_entries)
        );
        let _ = writeln!(
            out,
            "# HELP rexl3_structured_grammar_setup_seconds_total Time building each structured request's matcher: the cache lookup, and the \
             compile on a miss.\n# TYPE rexl3_structured_grammar_setup_seconds_total counter\n\
             rexl3_structured_grammar_setup_seconds_total {:.6}",
            g(&self.grammar_setup_ns) as f64 / 1e9
        );
    }
}

/// The blocks a model writes itself around its answer, by token id: what a constrained reply may carry besides the constrained text
/// ([`GrammarRule::with_own_blocks`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnBlocks {
    /// The tokens that open the reasoning block, in order. Empty: the reply cannot open one.
    pub think: Vec<u32>,
    /// The tokens that open the answer, in order. Empty: the answer has no opening.
    pub answer: Vec<u32>,
    /// The tokens, besides the reasoning close, at which the reply's reader ends the reasoning block. They are refused inside it: the text
    /// after one would reach the answer unconstrained.
    pub breaks: Vec<u32>,
}

/// Where a constrained reply is: a pure function of its committed tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Before the answer, in a family whose model writes its own blocks: the first `matched` tokens of a block's opening have been written.
    /// `think`, `answer`: which openings those tokens still fit. With none written the answer may also start without an opening.
    Lead { think: bool, answer: bool, matched: usize },
    /// Inside the reasoning block: free, up to the close.
    Thinking,
    /// The constrained part.
    Answer,
}

/// What one token does to a reply's phase.
enum Step {
    To(Phase),
    /// The token belongs to the constrained part: the grammar judges it.
    Grammar,
    /// The rule never allows the token here.
    Refused,
}

/// What may follow at one point of a reply.
pub(crate) enum Next {
    /// Any token.
    Any,
    /// Any token but these.
    AnyBut(Vec<u32>),
    /// One token.
    One(u32),
    /// The grammar's tokens and the few `beside` them (a block's opening, the end of a complete reply); no id is in both.
    Among { grammar: SimpleVob, beside: Vec<u32> },
}

impl Next {
    fn allows(&self, t: u32) -> bool {
        match self {
            Self::Any => true,
            Self::AnyBut(out) => !out.contains(&t),
            Self::One(one) => t == *one,
            Self::Among { grammar, beside } => ((t as usize) < grammar.len() && grammar.is_allowed(t)) || beside.contains(&t),
        }
    }

    /// Call `each` for every token below `vocab` that may follow, once.
    pub(crate) fn each(&self, vocab: usize, each: &mut dyn FnMut(u32)) {
        match self {
            Self::Among { grammar, beside } => {
                let mut below = |t: u32| {
                    if (t as usize) < vocab {
                        each(t)
                    }
                };
                grammar.iter_set_entries(|t| below(t as u32));
                beside.iter().for_each(|&t| below(t));
            }
            _ => (0..vocab as u32).filter(|&t| self.allows(t)).for_each(each),
        }
    }

    /// The verdict on the candidates `ids`, which are distinct.
    pub(crate) fn verdict(&self, ids: &[u32]) -> Verdict {
        let keep = || ids.iter().map(|&t| self.allows(t)).collect::<Vec<bool>>();
        match self {
            Self::Any => Verdict::Free,
            Self::AnyBut(out) if !ids.iter().any(|t| out.contains(t)) => Verdict::Free,
            Self::AnyBut(_) => Verdict::Allowed { keep: keep(), more: true },
            Self::One(t) => Verdict::Forced(*t),
            Self::Among { grammar, beside } => {
                let keep = keep();
                let more = held(grammar) + beside.len() > keep.iter().filter(|&&k| k).count();
                Verdict::Allowed { keep, more }
            }
        }
    }
}

/// How many ids `mask` holds. The library may keep a mark of its own past the last id; it is not one.
fn held(mask: &SimpleVob) -> usize {
    mask.num_set() - (mask.len()..mask.as_slice().len() * 32).filter(|&i| mask.get(i)).count()
}

/// What the grammar allows next, and `open`, the block tokens allowed beside it. `stops`: the reply's stop ids.
pub(crate) fn next_in_grammar(m: &mut Matcher, stops: &[u32], trie_vocab: u32, open: Vec<u32>) -> Result<Next, String> {
    let accepting = m.is_accepting().map_err(|e| failed(&e))?;
    let mut grammar = m.compute_mask_or_eos().map_err(|e| failed(&e))?;
    // every stop id (not only the first): any of them ends the reply, so none may come from the mask; they are allowed exactly when the
    // grammar is complete
    for &t in stops.iter().chain(&open).filter(|&&t| t < trie_vocab) {
        grammar.disallow_token(t);
    }
    // the tokens (other than the end) the grammar allows here: none means only the end, one means that token
    Ok(match held(&grammar) {
        0 if accepting || m.is_stopped() => {
            Next::One(*stops.first().ok_or_else(|| "the reply has no end-of-turn token".to_string())?)
        }
        0 => return Err("the grammar allows no token and is not complete".into()),
        1 if !accepting && open.is_empty() => Next::One(grammar.first_bit_set().expect("one is set") as u32),
        _ => {
            let mut beside = open;
            if accepting {
                beside.extend(stops);
                beside.sort_unstable();
                beside.dedup();
            }
            Next::Among { grammar, beside }
        }
    })
}

/// An error of the grammar library, on one line.
pub(crate) fn failed(e: &impl std::fmt::Display) -> String {
    format!("grammar: {}", short(&e.to_string()))
}

/// The engine-side rule of one structured reply ([`TokenConstraint`]).
pub struct GrammarRule {
    m: Matcher,
    phase: Phase,
    /// The path the last verdict was asked about and what may follow it. The engine asks again when it reads the row in full.
    judged: Option<(Vec<u32>, Next)>,
    /// The reasoning close token that ends [`Phase::Thinking`].
    close: Option<u32>,
    own: OwnBlocks,
    /// The reply's stop ids: allowed exactly when the grammar is complete.
    stops: Vec<u32>,
    /// The tokens at the end of the prompt from the line on that names the format ([`TokenConstraint::prompt_tail`]).
    prompt_tail: usize,
    trie_vocab: u32,
    counters: Arc<Counters>,
}

impl GrammarRule {
    /// The rule for `matcher`. `in_reasoning`: the reply starts inside a reasoning block that `close` ends (it must then be `Some`).
    pub fn new(
        matcher: Matcher,
        env: &GrammarEnv,
        in_reasoning: bool,
        close: Option<u32>,
        stops: Vec<u32>,
        counters: Arc<Counters>,
    ) -> Self {
        counters.requests.fetch_add(1, Relaxed);
        let phase = if in_reasoning { Phase::Thinking } else { Phase::Answer };
        let (own, trie_vocab) = (OwnBlocks::default(), env.trie_vocab);
        Self { m: matcher, phase, judged: None, close, own, stops, prompt_tail: 0, trie_vocab, counters }
    }

    /// The line that names the format of this reply (`format_line`) starts `tokens` tokens before the end of the prompt.
    pub fn with_prompt_tail(mut self, tokens: usize) -> Self {
        self.prompt_tail = tokens;
        self
    }

    /// For a model that writes its own blocks: the reply may open its reasoning block first (free up to the close, and only one), and may
    /// open its answer. Nothing is forced: the model decides, and a reply that starts with the answer is constrained from its first token.
    /// Without a one-token close no reasoning block is allowed, since its end could not be told.
    pub fn with_own_blocks(mut self, own: OwnBlocks) -> Self {
        self.own = own;
        if self.phase == Phase::Answer {
            self.phase = self.lead(self.close.is_some());
        }
        self
    }

    /// The phase before the answer: a lead when some block may open, else the answer itself.
    fn lead(&self, think: bool) -> Phase {
        let (think, answer) = (think && !self.own.think.is_empty(), !self.own.answer.is_empty());
        if think || answer {
            Phase::Lead { think, answer, matched: 0 }
        } else {
            Phase::Answer
        }
    }

    fn step(&self, phase: Phase, t: u32) -> Step {
        match phase {
            Phase::Answer => Step::Grammar,
            Phase::Thinking if Some(t) == self.close => Step::To(self.lead(false)),
            Phase::Thinking if self.own.breaks.contains(&t) => Step::Refused,
            Phase::Thinking => Step::To(Phase::Thinking),
            Phase::Lead { think, answer, matched } => {
                let think = think && self.own.think.get(matched) == Some(&t);
                let answer = answer && self.own.answer.get(matched) == Some(&t);
                let matched = matched + 1;
                match (think, answer) {
                    (true, _) if matched == self.own.think.len() => Step::To(Phase::Thinking),
                    (_, true) if matched == self.own.answer.len() => Step::To(Phase::Answer),
                    (false, false) if matched == 1 => Step::Grammar,
                    (false, false) => Step::Refused,
                    _ => Step::To(Phase::Lead { think, answer, matched }),
                }
            }
        }
    }

    /// The block tokens a lead allows next: the reasoning opening's, then the answer opening's (once when they are the same).
    fn openings(&self, think: bool, answer: bool, matched: usize) -> Vec<u32> {
        let mut v = Vec::new();
        v.extend(self.own.think.get(matched).filter(|_| think));
        v.extend(self.own.answer.get(matched).filter(|_| answer));
        v.dedup();
        v
    }

    /// Follow `path` from the committed state; returns (the phase after it, the tokens the grammar consumed) so the caller can roll back.
    fn enter(&mut self, path: &[u32]) -> Result<(Phase, usize), String> {
        let mut phase = self.phase;
        let mut n = 0;
        for &t in path {
            let refused = match self.step(phase, t) {
                Step::To(p) => {
                    phase = p;
                    continue;
                }
                Step::Grammar => self.stops.contains(&t) || t >= self.trie_vocab,
                Step::Refused => true,
            };
            if refused {
                let _ = self.m.rollback(n);
                return Err(format!("token {t} inside a verify path is not one the grammar allows"));
            }
            if let Err(e) = self.m.consume_token(t) {
                let _ = self.m.rollback(n);
                return Err(failed(&e));
            }
            phase = Phase::Answer;
            n += 1;
        }
        Ok((phase, n))
    }

    /// What may follow after `path`: the last verdict's when it was asked about the same path.
    fn next_after(&mut self, path: &[u32]) -> Result<Next, String> {
        if let Some((_, next)) = self.judged.take_if(|(at, _)| at == path) {
            return Ok(next);
        }
        let (phase, n) = self.enter(path)?;
        let next = self.next_at(phase);
        self.m.rollback(n).map_err(|e| failed(&e))?;
        next
    }

    /// What may follow at `phase`.
    fn next_at(&mut self, phase: Phase) -> Result<Next, String> {
        Ok(match phase {
            Phase::Answer => return next_in_grammar(&mut self.m, &self.stops, self.trie_vocab, Vec::new()),
            Phase::Thinking if self.own.breaks.is_empty() => Next::Any,
            Phase::Thinking => Next::AnyBut(self.own.breaks.clone()),
            Phase::Lead { think, answer, matched } => match (matched, self.openings(think, answer, matched)) {
                (0, open) => return next_in_grammar(&mut self.m, &self.stops, self.trie_vocab, open),
                (_, open) if open.len() == 1 => Next::One(open[0]),
                // inside an opening that two blocks share: only their next tokens
                (_, open) => Next::Among { grammar: SimpleVob::new(), beside: open },
            },
        })
    }
}

impl TokenConstraint for GrammarRule {
    fn prompt_tail(&self) -> usize {
        self.prompt_tail
    }

    fn verdict(&mut self, path: &[u32], ids: &[u32]) -> Result<Verdict, String> {
        let t0 = Instant::now();
        let next = self.next_after(path)?;
        match next {
            Next::One(_) => self.counters.forced.fetch_add(1, Relaxed),
            Next::Among { .. } => self.counters.filtered.fetch_add(1, Relaxed),
            Next::Any | Next::AnyBut(_) => 0,
        };
        let verdict = next.verdict(ids);
        self.judged = Some((path.to_vec(), next));
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(verdict)
    }

    fn each_allowed(&mut self, path: &[u32], vocab: usize, each: &mut dyn FnMut(u32)) -> Result<(), String> {
        let t0 = Instant::now();
        self.next_after(path)?.each(vocab, each);
        self.counters.full_rows.fetch_add(1, Relaxed);
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    fn valid_prefix(&mut self, drafts: &[u32]) -> usize {
        let t0 = Instant::now();
        let mut phase = self.phase;
        let mut consumed = 0;
        let mut k = 0;
        for &t in drafts {
            match self.step(phase, t) {
                Step::To(p) => {
                    phase = p;
                    k += 1;
                    continue;
                }
                Step::Grammar => phase = Phase::Answer,
                Step::Refused => break,
            }
            if self.stops.contains(&t) {
                // the end is a valid draft when the grammar is complete; nothing follows it
                if self.m.is_accepting().unwrap_or(false) {
                    k += 1;
                }
                break;
            }
            // an id past the tokenizer (a padded logits column) is never allowed, and the matcher must not see it
            if t >= self.trie_vocab {
                break;
            }
            match self.m.try_consume_tokens(&[t]) {
                Ok(1) => {
                    consumed += 1;
                    k += 1;
                }
                _ => break,
            }
        }
        let _ = self.m.rollback(consumed);
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        k
    }

    fn commit(&mut self, token: u32) -> Result<(), String> {
        self.judged = None;
        match self.step(self.phase, token) {
            Step::To(p) => {
                self.phase = p;
                return Ok(());
            }
            Step::Grammar => self.phase = Phase::Answer,
            Step::Refused => return Err(format!("token {token} is not one the grammar allows")),
        }
        if self.stops.contains(&token) {
            return Ok(());
        }
        if token >= self.trie_vocab {
            return Err(format!("token {token} is not one the grammar allows"));
        }
        let t0 = Instant::now();
        let r = self.m.consume_token(token).map_err(|e| failed(&e));
        self.counters.grammar_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A byte-level vocabulary: ids 0..=255 are the bytes, then a few multi-byte tokens, then two special tokens (ids 262, 263; 263 ends
    /// the reply).
    fn env() -> GrammarEnv {
        let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for w in ["{\"", "\":", "true", "false", "name", "\"}"] {
            words.push(w.as_bytes().to_vec());
        }
        words.push(b"\xFF<think_end>".to_vec());
        words.push(b"\xFF<eot>".to_vec());
        GrammarEnv::from_words(words, 263).unwrap()
    }

    fn rule(f: &ResponseFormat, in_reasoning: bool) -> GrammarRule {
        let e = env();
        let m = e.compile(f.grammar().unwrap(), "response_format").unwrap();
        GrammarRule::new(m, &e, in_reasoning, Some(262), vec![263], Default::default())
    }

    fn schema() -> ResponseFormat {
        ResponseFormat::parse(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}}}}))
        .unwrap()
    }

    fn all() -> Vec<u32> {
        (0..264).collect()
    }

    /// Every id [`TokenConstraint::each_allowed`] gives after `path`, in order, for a row of `vocab` logits.
    fn allowed(r: &mut GrammarRule, path: &[u32], vocab: usize) -> Vec<u32> {
        let mut v = Vec::new();
        r.each_allowed(path, vocab, &mut |t| v.push(t)).unwrap();
        v.sort_unstable();
        v
    }

    /// Drive `rule` greedily over a preference order: at each step the first id of `prefer` the verdict keeps, else the lowest id the rule
    /// allows.
    fn drive(r: &mut GrammarRule, prefer: &[u32], max: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for _ in 0..max {
            let t = match r.verdict(&[], prefer).unwrap() {
                Verdict::Free => prefer[0],
                Verdict::Forced(t) => t,
                Verdict::Allowed { keep, more } => {
                    prefer.iter().zip(&keep).find(|(_, &k)| k).map(|(&t, _)| t).unwrap_or_else(|| {
                        assert!(more, "no token is allowed");
                        allowed(r, &[], 264)[0]
                    })
                }
            };
            r.commit(t).unwrap();
            out.push(t);
            if t == 263 {
                break;
            }
        }
        out
    }

    #[test]
    fn a_schema_reply_is_valid_json_and_ends_with_the_end_of_turn() {
        let mut r = rule(&schema(), false);
        // the model "prefers" prose; the grammar turns it into the object
        let prefer: Vec<u32> = b"Sure! {\"ok\": true}".iter().map(|&b| b as u32).chain([263]).collect();
        let out = drive(&mut r, &prefer, 64);
        assert_eq!(out.last(), Some(&263));
        let text: Vec<u8> = out[..out.len() - 1].iter().flat_map(|&t| env().token_bytes(t)).collect();
        let v: Value = serde_json::from_slice(&text).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&text)));
        assert!(v["ok"].is_boolean(), "{v}");
    }

    #[test]
    fn nothing_is_constrained_inside_the_reasoning_block() {
        let mut r = rule(&schema(), true);
        assert_eq!(r.verdict(&[], &all()).unwrap(), Verdict::Free);
        // the close inside a path starts the grammar for the rows after it
        assert!(matches!(r.verdict(&[b'x' as u32, 262], &all()).unwrap(), Verdict::Allowed { .. } | Verdict::Forced(_)));
        r.commit(b'x' as u32).unwrap();
        assert_eq!(r.verdict(&[], &all()).unwrap(), Verdict::Free);
        r.commit(262).unwrap();
        assert_ne!(r.verdict(&[], &all()).unwrap(), Verdict::Free);
    }

    /// The vocabulary of [`env`] and the control tokens of a model that writes its own blocks.
    const CLOSE: u32 = 262;
    const END: u32 = 263;
    const THINK: u32 = 264;
    const CALLS: u32 = 265;
    const MODEL: u32 = 266;
    const TEXT: u32 = 267;

    fn own_env() -> GrammarEnv {
        let e = env();
        let mut words: Vec<Vec<u8>> = (0..264).map(|t| e.token_bytes(t)).collect();
        for w in ["<think>", "<calls>", "<model>", "<text>"] {
            words.push([b"\xFF", w.as_bytes()].concat());
        }
        GrammarEnv::from_words(words, END).unwrap()
    }

    /// One opening token, no answer opening, a token that ends the block for the reader (the `mistral_v15` shape).
    fn one_token() -> OwnBlocks {
        OwnBlocks { think: vec![THINK], answer: vec![], breaks: vec![CALLS] }
    }

    /// Both blocks open with a shared token and one of their own (the `inkling2` shape).
    fn two_tokens() -> OwnBlocks {
        OwnBlocks { think: vec![MODEL, THINK], answer: vec![MODEL, TEXT], breaks: vec![MODEL, TEXT, CALLS] }
    }

    fn own_rule_of(grammar: TopLevelGrammar, in_reasoning: bool, close: Option<u32>, own: OwnBlocks) -> GrammarRule {
        let e = own_env();
        let m = e.compile(grammar, "response_format").unwrap();
        GrammarRule::new(m, &e, in_reasoning, close, vec![END], Default::default()).with_own_blocks(own)
    }

    fn own_rule(own: OwnBlocks) -> GrammarRule {
        own_rule_of(schema().grammar().unwrap(), false, Some(CLOSE), own)
    }

    fn own_all() -> Vec<u32> {
        (0..268).collect()
    }

    /// The ids a verdict over the whole vocabulary keeps.
    fn kept(v: Verdict) -> Vec<u32> {
        kept_of(v, &own_all())
    }

    /// The ids a verdict on the candidates `shown` keeps.
    fn kept_of(v: Verdict, shown: &[u32]) -> Vec<u32> {
        match v {
            Verdict::Allowed { keep, .. } => shown.iter().zip(keep).filter(|(_, k)| *k).map(|(&t, _)| t).collect(),
            Verdict::Forced(t) => vec![t],
            Verdict::Free => shown.to_vec(),
        }
    }

    fn bytes(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    /// What the grammar alone allows first.
    fn json_start() -> Vec<u32> {
        kept(own_rule(OwnBlocks::default()).verdict(&[], &own_all()).unwrap())
    }

    #[test]
    fn a_model_that_opens_its_own_reasoning_may_do_so_before_the_json() {
        let mut r = own_rule(one_token());
        let start = json_start();
        assert!(!start.is_empty() && start.iter().all(|&t| t < CLOSE), "{start:?}");
        // the opening or the JSON, also where neither is a candidate
        assert_eq!(kept(r.verdict(&[], &own_all()).unwrap()), [start.clone(), vec![THINK]].concat());
        let none = Verdict::Allowed { keep: vec![false; 3], more: true };
        assert_eq!(r.verdict(&[], &[b'S' as u32, CALLS, END]).unwrap(), none);
        assert_eq!(allowed(&mut r, &[], 268), [start.clone(), vec![THINK]].concat());
        // free inside the block, then the grammar from its first token: no second block
        for t in [THINK, b'x' as u32, THINK, b'{' as u32] {
            r.commit(t).unwrap();
            assert_eq!(r.verdict(&[], &bytes("any text")).unwrap(), Verdict::Free);
        }
        r.commit(CLOSE).unwrap();
        assert_eq!(kept(r.verdict(&[], &own_all()).unwrap()), start);
        assert_eq!(r.valid_prefix(&[THINK]), 0);
        assert!(r.commit(THINK).is_err());
    }

    #[test]
    fn a_reply_that_starts_with_the_answer_opens_no_reasoning_later() {
        for first in [b'{' as u32, b'\n' as u32] {
            let mut r = own_rule(one_token());
            assert_eq!(r.valid_prefix(&[first, THINK]), 1);
            r.commit(first).unwrap();
            assert!(!kept(r.verdict(&[], &own_all()).unwrap()).contains(&THINK));
        }
        // a reply whose block the prompt opened is free from the start and has no opening of its own
        let mut r = own_rule_of(schema().grammar().unwrap(), true, Some(CLOSE), one_token());
        assert_eq!(r.verdict(&[], &bytes("x")).unwrap(), Verdict::Free);
        assert_eq!(kept(r.verdict(&[CLOSE], &own_all()).unwrap()), json_start());
        // without a one-token close the block's end could not be told: none is allowed
        let mut r = own_rule_of(schema().grammar().unwrap(), false, None, one_token());
        assert_eq!(kept(r.verdict(&[], &own_all()).unwrap()), json_start());
    }

    #[test]
    fn a_token_that_ends_the_block_for_the_reader_is_refused_inside_it() {
        let mut r = own_rule(one_token());
        r.commit(THINK).unwrap();
        assert_eq!(r.verdict(&[], &bytes("xyz")).unwrap(), Verdict::Free);
        let v = r.verdict(&[], &[CALLS, b'x' as u32, CLOSE, END]).unwrap();
        assert_eq!(v, Verdict::Allowed { keep: vec![false, true, true, true], more: true });
        assert_eq!(r.valid_prefix(&[b'x' as u32, CALLS, b'y' as u32]), 1);
        assert!(r.verdict(&[CALLS], &own_all()).is_err());
        assert!(r.commit(CALLS).is_err());
    }

    #[test]
    fn an_opening_beside_a_single_json_token_is_not_overruled_by_it() {
        let one = || TopLevelGrammar::from_lark("start: \"{\"".into());
        let mut plain = own_rule_of(one(), false, Some(CLOSE), OwnBlocks::default());
        assert_eq!(plain.verdict(&[], &own_all()).unwrap(), Verdict::Forced(b'{' as u32));
        let mut r = own_rule_of(one(), false, Some(CLOSE), one_token());
        assert_eq!(kept(r.verdict(&[], &own_all()).unwrap()), [b'{' as u32, THINK]);
        assert_eq!(r.verdict(&[THINK, CLOSE], &own_all()).unwrap(), Verdict::Forced(b'{' as u32));
    }

    #[test]
    fn openings_of_two_tokens_are_followed_token_by_token() {
        let start = json_start();
        let mut r = own_rule(two_tokens());
        let at = |r: &mut GrammarRule, path: &[u32]| kept(r.verdict(path, &own_all()).unwrap());
        // a block or the bare answer; inside the shared opening only the two blocks
        assert_eq!(at(&mut r, &[]), [start.clone(), vec![MODEL]].concat());
        assert_eq!(at(&mut r, &[MODEL]), [THINK, TEXT]);
        let v = r.verdict(&[MODEL], &[b'n' as u32]).unwrap();
        assert_eq!(v, Verdict::Allowed { keep: vec![false], more: true });
        assert_eq!(allowed(&mut r, &[MODEL], 268), [THINK, TEXT]);
        assert_eq!(at(&mut r, &[MODEL, TEXT]), start);
        // (not even a token the JSON could start with)
        assert_eq!((r.valid_prefix(&[MODEL, b'n' as u32]), r.valid_prefix(&[MODEL, b'{' as u32])), (1, 1));
        assert!(r.verdict(&[MODEL, b'{' as u32], &own_all()).is_err());
        // after the reasoning: the answer, with or without its opening, and no second reasoning block
        let thought = [MODEL, THINK, b'x' as u32, CLOSE];
        assert_eq!(at(&mut r, &thought), [start.clone(), vec![MODEL]].concat());
        assert_eq!(r.verdict(&[&thought[..], &[MODEL]].concat(), &own_all()).unwrap(), Verdict::Forced(TEXT));
        assert_eq!(at(&mut r, &[&thought[..], &[MODEL, TEXT]].concat()), start);
        assert_eq!(r.valid_prefix(&[&thought[..], &[MODEL, THINK]].concat()), thought.len() + 1);
    }

    /// The rule's state is a function of the committed tokens alone: what may follow is the same however they are split into committed tokens
    /// and a drafted path, and judging a path leaves the committed state alone. This is what makes a drafted reply the serial one.
    #[test]
    fn a_drafted_path_is_judged_as_the_committed_tokens_are() {
        let json = bytes("{\"ok\": true}");
        let whole = |head: &[u32]| [head, &json].concat();
        let x = b'x' as u32;
        for (own, replies) in [
            (one_token(), vec![whole(&[]), whole(&[THINK, x, x, CLOSE]), whole(&[THINK, CLOSE, b'\n' as u32])]),
            (
                two_tokens(),
                vec![
                    whole(&[]),
                    whole(&[MODEL, TEXT]),
                    whole(&[MODEL, THINK, x, CLOSE, MODEL, TEXT]),
                    whole(&[MODEL, THINK, CLOSE]),
                ],
            ),
        ] {
            for reply in replies {
                let mut r = own_rule(own.clone());
                // judged[end]: what may follow the first `end` tokens, once for every number of them committed (the last: all of them)
                let mut judged: Vec<Vec<Verdict>> = vec![Vec::new(); reply.len() + 1];
                for committed in 0..=reply.len() {
                    assert_eq!(r.valid_prefix(&reply[committed..]), reply.len() - committed, "{reply:?} from {committed}");
                    for end in committed..=reply.len() {
                        judged[end].push(r.verdict(&reply[committed..end], &own_all()).unwrap());
                    }
                    if let Some(&t) = reply.get(committed) {
                        r.commit(t).unwrap();
                    }
                }
                for (end, verdicts) in judged.iter().enumerate() {
                    let serial = verdicts.last().unwrap();
                    assert!(verdicts.iter().all(|v| v == serial), "{reply:?} at {end}: {verdicts:?}");
                    match reply.get(end) {
                        Some(t) => assert!(kept(serial.clone()).contains(t), "{reply:?} at {end}: {serial:?}"),
                        None => assert_eq!(*serial, Verdict::Forced(END)),
                    }
                }
            }
        }
    }

    /// What a row read in full may take is what a verdict over the whole vocabulary keeps, each token once and none past the logits' width,
    /// whether the rule was just asked about the same path or not. A verdict says `more` whenever it was not shown all of it, and only then
    /// where the grammar judges (inside a reasoning block it does not count).
    #[test]
    fn a_row_read_in_full_offers_what_a_verdict_over_the_whole_vocabulary_keeps() {
        let x = b'x' as u32;
        let reply = |head: &[u32]| [head, &bytes("{\"ok\": true}")].concat();
        let (mut whole, mut part) = (0, 0);
        for (own, replies) in [
            (OwnBlocks::default(), vec![reply(&[])]),
            (one_token(), vec![reply(&[THINK, x, CLOSE])]),
            (two_tokens(), vec![reply(&[MODEL, THINK, x, CLOSE, MODEL, TEXT]), reply(&[MODEL, TEXT])]),
        ] {
            for reply in replies {
                let mut r = own_rule(own.clone());
                for end in 0..=reply.len() {
                    let path = &reply[..end];
                    let everything = kept(r.verdict(path, &own_all()).unwrap());
                    assert_eq!(allowed(&mut r, path, 268), everything, "{reply:?} at {end}, just judged");
                    let _ = r.verdict(&[], &own_all()).unwrap();
                    assert_eq!(allowed(&mut r, path, 268), everything, "{reply:?} at {end}, judged elsewhere");
                    let below: Vec<u32> = everything.iter().copied().filter(|&t| t < 200).collect();
                    assert_eq!(allowed(&mut r, path, 200), below, "{reply:?} at {end}, 200 logits");
                    for shown in [own_all(), everything.clone(), everything[1..].to_vec(), bytes("{\n tfe"), vec![THINK, END]] {
                        if let Verdict::Allowed { keep, more } = r.verdict(path, &shown).unwrap() {
                            let unseen = everything.iter().any(|t| !shown.contains(t));
                            let free = everything.contains(&x);
                            assert!(more == unseen || (free && more), "{reply:?} at {end}: more={more}, shown {shown:?}");
                            assert_eq!(keep, shown.iter().map(|t| everything.contains(t)).collect::<Vec<_>>());
                            whole += usize::from(!more);
                            part += usize::from(more);
                        }
                    }
                }
            }
        }
        assert!(whole > 20 && part > 20, "{whole} verdicts saw every allowed token, {part} did not");
    }

    #[test]
    fn a_row_judged_before_a_commit_is_not_offered_after_it() {
        let mut r = rule(&schema(), false);
        let before = kept_of(r.verdict(&[], &all()).unwrap(), &all());
        r.commit(b'{' as u32).unwrap();
        let after = allowed(&mut r, &[], 264);
        assert_ne!(after, before);
        assert_eq!(after, kept_of(r.verdict(&[], &all()).unwrap(), &all()));
    }

    #[test]
    fn verdicts_leave_the_committed_state_alone() {
        let mut r = rule(&schema(), false);
        let before = r.verdict(&[], &all()).unwrap();
        let _ = r.verdict(&[b'{' as u32, b'"' as u32], &all()).unwrap();
        assert_eq!(r.verdict(&[], &all()).unwrap(), before);
        assert_eq!(r.valid_prefix(&[b'{' as u32, b'"' as u32, b'x' as u32]), 2);
        assert_eq!(r.verdict(&[], &all()).unwrap(), before);
    }

    #[test]
    fn a_draft_run_that_ends_at_completion_and_the_end_leaves_the_state_alone() {
        let mut r = rule(&schema(), false);
        let body: Vec<u32> = br#"{"ok": true}"#.iter().map(|&b| b as u32).collect();
        let before = r.verdict(&[], &all()).unwrap();
        // the whole value, then the end, then a token past it: the end is valid only at completion and nothing follows it
        let mut drafts = body.clone();
        drafts.extend([263, b'x' as u32]);
        assert_eq!(r.valid_prefix(&drafts), body.len() + 1);
        assert_eq!(r.valid_prefix(&[263]), 0, "the end before the value is complete");
        // the path that ends exactly at completion allows the end, and only the end among stops
        match r.verdict(&body, &[263, b' ' as u32]).unwrap() {
            Verdict::Forced(263) => {}
            Verdict::Allowed { keep, .. } => assert_eq!(keep, vec![true, false]),
            v => panic!("{v:?}"),
        }
        assert_eq!(r.verdict(&[], &all()).unwrap(), before, "the committed state moved");
    }

    #[test]
    fn the_templates_separator_may_come_before_the_value_and_no_more() {
        let mut r = rule(&schema(), false);
        let ok: Vec<u32> = b"\n\n{\"ok\": true}".iter().map(|&b| b as u32).collect();
        assert_eq!(r.valid_prefix(&ok), ok.len());
        assert_eq!(r.valid_prefix(&[b'\n' as u32; 6]), 4, "at most four separator characters");
        assert_eq!(r.valid_prefix(&[b'x' as u32]), 0);
    }

    #[test]
    fn a_second_stop_id_is_never_allowed_inside_the_json() {
        let e = env();
        let m = e.compile(ResponseFormat::JsonObject.grammar().unwrap(), "response_format").unwrap();
        // the reply stops on the end of turn (263) and on a role token (262)
        let mut r = GrammarRule::new(m, &e, false, None, vec![263, 262], Default::default());
        r.commit(b'{' as u32).unwrap();
        match r.verdict(&[], &[262, 263, b'"' as u32]).unwrap() {
            Verdict::Allowed { keep, .. } => assert_eq!(keep, vec![false, false, true]),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn local_definitions_and_references_compile_and_hold() {
        let f = ResponseFormat::parse(&json!({"response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": {
            "$defs": {"Flag": {"type": "boolean"}},
            "type": "object", "properties": {"ok": {"$ref": "#/$defs/Flag"}}, "required": ["ok"], "additionalProperties": false}}}}))
        .unwrap();
        let mut r = rule(&f, false);
        let ok: Vec<u32> = br#"{"ok": false}"#.iter().map(|&b| b as u32).collect();
        assert_eq!(r.valid_prefix(&ok), ok.len());
        let bad: Vec<u32> = br#"{"ok": 1"#.iter().map(|&b| b as u32).collect();
        assert_eq!(r.valid_prefix(&bad), bad.len() - 1);
    }

    #[test]
    fn special_tokens_and_padding_columns_are_never_allowed_inside_the_json() {
        let mut r = rule(&ResponseFormat::JsonObject, false);
        r.commit(b'{' as u32).unwrap();
        r.commit(b'"' as u32).unwrap();
        let ids: Vec<u32> = vec![262, 263, 4000, b'a' as u32];
        match r.verdict(&[], &ids).unwrap() {
            Verdict::Allowed { keep, .. } => assert_eq!(keep, vec![false, false, false, true]),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn unsupported_forms_are_refused_by_name() {
        for (body, want) in [
            (json!({"type": "json_schema"}), "json_schema must be an object"),
            (json!({"type": "json_schema", "json_schema": {"name": "x", "schema": 3}}), "schema must be an object"),
            (json!({"type": "json_schema", "json_schema": {"schema": {}}}), "name must be"),
            (json!({"type": "json_schema", "json_schema": {"name": "x", "extra": 1}}), "json_schema.extra"),
            (json!({"type": "json_object", "schema": {}}), "response_format.schema"),
            (json!({"type": "regex"}), "\"regex\" is not supported"),
            (json!("json"), "must be an object"),
            (json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"x-guidance": {}}}}), "x-guidance"),
        ] {
            let e = ResponseFormat::parse(&json!({"response_format": body})).unwrap_err();
            assert_eq!(e.param.as_deref(), Some("response_format"));
            assert!(e.message.contains(want), "{body}: {}", e.message);
        }
        let bad_schema =
            ResponseFormat::JsonSchema(json!({"type": "object", "properties": {"a": {"$ref": "https://example.com/x"}}}));
        let Err(e) = env().compile(bad_schema.grammar().unwrap(), "response_format") else { panic!("a remote $ref compiled") };
        assert_eq!(e.param.as_deref(), Some("response_format"));
    }

    /// The environment, a key and its format for a one-property schema, for the cache tests that drive compiles by hand.
    fn cache_case(prop: &str) -> (Arc<GrammarEnv>, Arc<GrammarKey>, ResponseFormat) {
        let format = ResponseFormat::JsonSchema(
            json!({"type": "object", "properties": {prop: {"type": "boolean"}}, "required": [prop], "additionalProperties": false}),
        );
        let e = Arc::new(env());
        let key = Arc::new(GrammarKey::new(e.id, &format, Some(262)).unwrap());
        (e, key, format)
    }

    /// A compile of A held until released must not hold up a hit on B: B is answered while A is still compiling. Under one lock held across
    /// compiles, B waits for A and this times out.
    #[test]
    fn a_slow_compile_of_one_grammar_does_not_hold_up_a_hit_on_another() {
        use std::sync::mpsc::channel;
        use std::thread;
        use std::time::Duration;
        let cache = Arc::new(GrammarCache::new(16, 1 << 20));
        let counters = Arc::new(Counters::default());
        let (e, key_a, fa) = cache_case("a");
        let (_, key_b, fb) = cache_case("b");
        cache.get_or_compile((*key_b).clone(), &counters, || e.compile(fb.grammar().unwrap(), "response_format")).unwrap();
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel::<()>();
        let slow = {
            let (cache, counters, e) = (cache.clone(), counters.clone(), e.clone());
            thread::spawn(move || {
                cache.get_or_compile((*key_a).clone(), &counters, || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    e.compile(fa.grammar().unwrap(), "response_format")
                })
            })
        };
        started_rx.recv_timeout(Duration::from_secs(10)).expect("the slow compile of A started");
        let (answered_tx, answered_rx) = channel();
        let hit = {
            let (cache, counters) = (cache.clone(), counters.clone());
            thread::spawn(move || {
                let reply = cache.get_or_compile((*key_b).clone(), &counters, || panic!("B is cached: nothing compiles"));
                answered_tx.send(reply.is_ok()).unwrap();
            })
        };
        // A is released whether or not B answered, so nothing stays blocked on a failure.
        let answered = answered_rx.recv_timeout(Duration::from_secs(10));
        release_tx.send(()).unwrap();
        slow.join().unwrap().expect("A compiles once released");
        hit.join().unwrap();
        assert_eq!(answered, Ok(true), "a hit on B waited for the slow compile of A");
    }

    /// Racing requests for one grammar compile it once: the second waits on the first's flight (or hits its entry), never compiles again.
    #[test]
    fn racing_requests_for_one_grammar_compile_it_once() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc::channel;
        use std::thread;
        use std::time::Duration;
        let cache = Arc::new(GrammarCache::new(16, 1 << 20));
        let counters = Arc::new(Counters::default());
        let compiles = Arc::new(AtomicUsize::new(0));
        let (e, key, f) = cache_case("a");
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel::<()>();
        let leader = {
            let (cache, counters, compiles, e, key, f) =
                (cache.clone(), counters.clone(), compiles.clone(), e.clone(), key.clone(), f.clone());
            thread::spawn(move || {
                cache.get_or_compile((*key).clone(), &counters, || {
                    compiles.fetch_add(1, Relaxed);
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    e.compile(f.grammar().unwrap(), "response_format")
                })
            })
        };
        started_rx.recv_timeout(Duration::from_secs(10)).expect("the leader's compile started");
        let follower = {
            let (cache, counters, compiles, e, key, f) =
                (cache.clone(), counters.clone(), compiles.clone(), e.clone(), key.clone(), f.clone());
            thread::spawn(move || {
                cache.get_or_compile((*key).clone(), &counters, || {
                    compiles.fetch_add(1, Relaxed);
                    e.compile(f.grammar().unwrap(), "response_format")
                })
            })
        };
        release_tx.send(()).unwrap();
        leader.join().unwrap().expect("the leader's compile");
        follower.join().unwrap().expect("the follower's reply");
        assert_eq!(compiles.load(Relaxed), 1, "racing requests for one grammar compiled it more than once");
        assert_eq!(counters.grammar_cache_misses.load(Relaxed), 1);
        assert_eq!(counters.grammar_cache_hits.load(Relaxed), 1);
    }

    /// A compile that panics ends its flight, so the next request for that grammar compiles normally instead of waiting on it forever.
    #[test]
    fn a_compile_that_panics_ends_its_flight() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use std::sync::mpsc::channel;
        use std::thread;
        use std::time::Duration;
        let cache = Arc::new(GrammarCache::new(16, 1 << 20));
        let counters = Counters::default();
        let (e, key, f) = cache_case("a");
        let panicked =
            catch_unwind(AssertUnwindSafe(|| cache.get_or_compile((*key).clone(), &counters, || panic!("the compile fails"))));
        assert!(panicked.is_err());
        // on a thread, so a flight that never ends fails the test instead of hanging it
        let (done_tx, done_rx) = channel();
        let retry = {
            let (cache, key, e, f) = (cache.clone(), key.clone(), e.clone(), f.clone());
            thread::spawn(move || {
                let reply = cache
                    .get_or_compile((*key).clone(), &Counters::default(), || e.compile(f.grammar().unwrap(), "response_format"));
                done_tx.send(reply.is_ok()).unwrap();
            })
        };
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(10)), Ok(true), "the flight of the panicked compile never ended");
        retry.join().unwrap();
    }

    /// A refused grammar is an error for its request and is not kept: the next request for it compiles again.
    #[test]
    fn a_refused_grammar_is_not_kept() {
        let cache = GrammarCache::new(16, 1 << 20);
        let counters = Counters::default();
        let (e, key, f) = cache_case("a");
        let refused = cache.get_or_compile((*key).clone(), &counters, || Err(ApiError::bad("refused")));
        assert!(refused.is_err());
        assert_eq!(counters.grammar_cache_entries.load(Relaxed), 0);
        assert!(cache.get_or_compile((*key).clone(), &counters, || e.compile(f.grammar().unwrap(), "response_format")).is_ok());
        assert_eq!(counters.grammar_cache_misses.load(Relaxed), 2, "the refusal was kept, so the retry hit it");
        assert_eq!(counters.grammar_cache_hits.load(Relaxed), 0);
    }
}
