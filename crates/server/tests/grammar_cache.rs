//! The compiled-grammar cache behind `response_format` (`GrammarEnv::matcher_for`).
//!
//! Repeated requests for one schema compile it once and drive the same rule as a fresh compile, byte for byte. Distinct schemas miss
//! cleanly and keep their own grammars. Past the entry cap the least recently used grammar goes first; past the byte budget a schema is
//! served uncached. A refused schema is the same 400 every time and is never kept. Racing requests for one schema compile it once and
//! agree.
//!
//! The unit section runs on a byte-level vocabulary and needs no model files. The HTTP section (below) runs the server on the CPU mock.

use gb_engine::{TokenConstraint, Verdict};
use gb_server::structured::{
    Counters, GrammarEnv, GrammarRule, ResponseFormat, GRAMMAR_CACHE_ENTRIES, GRAMMAR_CACHE_SCHEMA_BYTES,
};
use serde_json::{json, Map, Value};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// The reply's end-of-turn id.
const END: u32 = 263;
/// The reasoning close id the rules below start at.
const CLOSE: u32 = 262;

/// A byte-level vocabulary, as the unit tests of `structured` use it: ids 0..=255 are the bytes, then six multi-byte tokens, then the two
/// special tokens (262 a reasoning close, 263 the end of the reply).
fn env() -> Arc<GrammarEnv> {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    for w in ["{\"", "\":", "true", "false", "name", "\"}"] {
        words.push(w.as_bytes().to_vec());
    }
    words.push(b"\xFF<think_end>".to_vec());
    words.push(b"\xFF<eot>".to_vec());
    Arc::new(GrammarEnv::from_words(words, END).unwrap())
}

/// The schema of an object with one boolean property `prop`, required and closed.
fn flag_schema(prop: &str) -> Value {
    let mut props = Map::new();
    props.insert(prop.to_string(), json!({"type": "boolean"}));
    json!({"type": "object", "properties": props, "required": [prop], "additionalProperties": false})
}

fn flag(prop: &str) -> ResponseFormat {
    ResponseFormat::JsonSchema(flag_schema(prop))
}

/// The reply `{"<prop>": true}` as byte tokens and the end: the preference the rules are driven by.
fn preferred(prop: &str) -> Vec<u32> {
    format!("{{\"{prop}\": true}}").bytes().map(u32::from).chain([END]).collect()
}

/// Drive `rule` greedily for at most `max` steps: at each step the first id of `prefer` the verdict allows, else the lowest id the rule
/// allows. Returns every verdict and every committed token, so two rules are equal exactly when they reply the same way.
fn drive(rule: &mut GrammarRule, prefer: &[u32], max: usize) -> (Vec<Verdict>, Vec<u32>) {
    let (mut verdicts, mut tokens) = (Vec::new(), Vec::new());
    for _ in 0..max {
        let verdict = rule.verdict(&[], prefer).expect("the verdict");
        let token = match &verdict {
            Verdict::Free => prefer[0],
            Verdict::Forced(t) => *t,
            Verdict::Allowed { keep, .. } => {
                prefer.iter().zip(keep.iter().copied()).find(|&(_, k)| k).map(|(&t, _)| t).unwrap_or_else(|| {
                    let mut lowest = END;
                    rule.each_allowed(&[], END as usize + 1, &mut |t| lowest = lowest.min(t)).expect("the allowed tokens");
                    lowest
                })
            }
        };
        rule.commit(token).expect("the commit");
        verdicts.push(verdict);
        tokens.push(token);
        if token == END {
            break;
        }
    }
    (verdicts, tokens)
}

/// A rule over a fresh compile of `format`: the reference every cached rule must equal.
fn fresh(env: &GrammarEnv, format: &ResponseFormat, close: Option<u32>) -> GrammarRule {
    let matcher = env.compile(format.grammar().expect("a structured format"), "response_format").expect("compiles");
    GrammarRule::new(matcher, env, false, close, vec![END], Default::default())
}

/// A rule over the cache's matcher for `format`.
fn cached(env: &GrammarEnv, format: &ResponseFormat, close: Option<u32>, counters: &Arc<Counters>) -> GrammarRule {
    let matcher = env
        .matcher_for(format, close, "response_format", counters)
        .expect("compiles")
        .expect("a structured format has a matcher");
    GrammarRule::new(matcher, env, false, close, vec![END], counters.clone())
}

fn refusal(r: Result<Option<llguidance::Matcher>, gb_server::api::ApiError>) -> gb_server::api::ApiError {
    match r {
        Err(e) => e,
        Ok(_) => panic!("a refused schema compiled"),
    }
}

#[test]
fn repeated_identical_schemas_compile_once_and_reply_exactly_as_a_fresh_compile() {
    let env = env();
    let format = flag("ok");
    let prefer = preferred("ok");
    let reference = drive(&mut fresh(&env, &format, Some(CLOSE)), &prefer, 64);
    assert_eq!(reference.1.last(), Some(&END), "the reference reply ends");
    let counters = Arc::new(Counters::default());
    for n in 0..6 {
        let got = drive(&mut cached(&env, &format, Some(CLOSE), &counters), &prefer, 64);
        assert_eq!(got, reference, "request {n} differs from a fresh compile");
    }
    assert_eq!(counters.grammar_compiles.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 5);
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_evictions.load(Relaxed), 0);
}

#[test]
fn a_rule_that_stopped_midway_leaves_the_cached_start_state_alone() {
    let env = env();
    let format = flag("ok");
    let prefer = preferred("ok");
    let reference = drive(&mut fresh(&env, &format, Some(CLOSE)), &prefer, 64);
    let counters = Arc::new(Counters::default());
    // a request that stops after a few committed tokens (a disconnect, say) must not move the state the next request starts from
    let partial = drive(&mut cached(&env, &format, Some(CLOSE), &counters), &prefer, 3);
    assert_eq!(partial.1.len(), 3);
    assert_eq!(drive(&mut cached(&env, &format, Some(CLOSE), &counters), &prefer, 64), reference);
    assert_eq!(counters.grammar_compiles.load(Relaxed), 1);
}

#[test]
fn distinct_schemas_miss_cleanly_and_each_keeps_its_own_grammar() {
    let env = env();
    let counters = Arc::new(Counters::default());
    let props = ["ok", "done", "flag"];
    for p in props {
        let format = flag(p);
        let got = drive(&mut cached(&env, &format, Some(CLOSE), &counters), &preferred(p), 64);
        assert_eq!(got, drive(&mut fresh(&env, &format, Some(CLOSE)), &preferred(p), 64), "{p}");
    }
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 3);
    assert_eq!(counters.grammar_compiles.load(Relaxed), 3);
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 3);
    for p in props {
        let got = drive(&mut cached(&env, &flag(p), Some(CLOSE), &counters), &preferred(p), 64);
        assert_eq!(got, drive(&mut fresh(&env, &flag(p), Some(CLOSE)), &preferred(p), 64), "{p} again");
    }
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 3);
    assert_eq!(counters.grammar_compiles.load(Relaxed), 3);
}

#[test]
fn the_reasoning_close_and_the_key_order_are_part_of_the_key() {
    let env = env();
    let counters = Arc::new(Counters::default());
    let format = flag("ok");
    let _ = cached(&env, &format, None, &counters);
    let _ = cached(&env, &format, Some(CLOSE), &counters);
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 2, "the close token keys separately");
    // the same schema with its keys in another order is another entry: the grammar is not normalized
    let reordered =
        ResponseFormat::JsonSchema(json!({"required": ["ok"], "properties": {"ok": {"type": "boolean"}}, "type": "object",
        "additionalProperties": false}));
    let _ = cached(&env, &reordered, Some(CLOSE), &counters);
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 3, "a reordered schema keys separately");
    let _ = cached(&env, &format, Some(CLOSE), &counters);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 1);
}

#[test]
fn json_object_is_cached_like_any_structured_format_and_text_is_not_a_grammar() {
    let env = env();
    let counters = Arc::new(Counters::default());
    for _ in 0..3 {
        let m = env.matcher_for(&ResponseFormat::JsonObject, None, "response_format", &counters).unwrap();
        assert!(m.is_some());
    }
    assert_eq!(counters.grammar_compiles.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 2);
    let text = env.matcher_for(&ResponseFormat::Text, None, "response_format", &counters).unwrap();
    assert!(text.is_none());
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 1, "text does not look the cache up");
}

#[test]
fn past_the_entry_cap_the_least_recently_used_grammar_is_evicted_first() {
    let env = env();
    let counters = Arc::new(Counters::default());
    let ask = |i: usize| {
        let _ = cached(&env, &flag(&format!("p{i}")), None, &counters);
    };
    let cap = GRAMMAR_CACHE_ENTRIES;
    for i in 0..cap {
        ask(i);
    }
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), cap as u64);
    assert_eq!(counters.grammar_cache_evictions.load(Relaxed), 0);
    ask(0); // a hit: 0 is now the most recently used, 1 the least
    ask(cap); // a miss past the cap: evicts 1, not the first inserted
    assert_eq!(counters.grammar_cache_evictions.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), cap as u64);
    let hits = counters.grammar_cache_hits.load(Relaxed);
    ask(0);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), hits + 1, "0 survived");
    let misses = counters.grammar_cache_misses.load(Relaxed);
    ask(1);
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), misses + 1, "1 was evicted");
    assert_eq!(counters.grammar_cache_evictions.load(Relaxed), 2);
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), cap as u64);
    assert_eq!(counters.grammar_compiles.load(Relaxed), (cap + 2) as u64);
}

#[test]
fn the_schema_byte_budget_evicts_and_a_schema_over_it_is_served_uncached() {
    let env = env();
    let counters = Arc::new(Counters::default());
    // about 1.5 MB of schema text each (a description the grammar ignores): the 4 MiB budget holds two of them
    let big = |i: usize, mb: usize| {
        let mut s = flag_schema(&format!("b{i}"));
        s["description"] = json!("x".repeat(mb));
        ResponseFormat::JsonSchema(s)
    };
    let mb = 1_500_000;
    assert!(2 * mb < GRAMMAR_CACHE_SCHEMA_BYTES && 3 * mb > GRAMMAR_CACHE_SCHEMA_BYTES);
    for i in 0..3 {
        let _ = cached(&env, &big(i, mb), None, &counters);
    }
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 2);
    assert_eq!(counters.grammar_cache_evictions.load(Relaxed), 1);
    // a schema larger than the whole budget is compiled for its request, served, and never kept
    let huge = big(9, GRAMMAR_CACHE_SCHEMA_BYTES + 1);
    let before = counters.grammar_compiles.load(Relaxed);
    for _ in 0..2 {
        let got = drive(&mut cached(&env, &huge, None, &counters), &preferred("b9"), 64);
        assert_eq!(got.1.last(), Some(&END));
    }
    assert_eq!(counters.grammar_compiles.load(Relaxed), before + 2, "compiled each time");
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 2, "the huge schema was not kept");
}

#[test]
fn a_refused_schema_is_the_same_400_as_a_direct_compile_and_is_never_kept() {
    let env = env();
    let counters = Arc::new(Counters::default());
    let refused = ResponseFormat::JsonSchema(json!({"type": "object", "properties": {"a": {"$ref": "https://example.com/a"}}}));
    let direct = env.compile(refused.grammar().unwrap(), "response_format").err().expect("the direct compile refuses");
    assert_eq!(direct.param.as_deref(), Some("response_format"));
    for _ in 0..3 {
        let e = refusal(env.matcher_for(&refused, Some(CLOSE), "response_format", &counters));
        assert_eq!(e, direct, "the cached path refuses exactly as a direct compile does");
    }
    assert_eq!(counters.grammar_compiles.load(Relaxed), 3, "a refused grammar is compiled again each time");
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 0);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 0);
    // the refusal did not disturb the cache: a good schema is still compiled once and then hit
    let _ = cached(&env, &flag("ok"), Some(CLOSE), &counters);
    let _ = cached(&env, &flag("ok"), Some(CLOSE), &counters);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_entries.load(Relaxed), 1);
}

#[test]
fn racing_requests_for_one_schema_compile_it_once_and_agree() {
    let env = env();
    let counters = Arc::new(Counters::default());
    let format = Arc::new(flag("ok"));
    let prefer = Arc::new(preferred("ok"));
    let reference = drive(&mut fresh(&env, &format, Some(CLOSE)), &prefer, 64);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (env, counters, format, prefer) = (env.clone(), counters.clone(), format.clone(), prefer.clone());
            std::thread::spawn(move || drive(&mut cached(&env, &format, Some(CLOSE), &counters), &prefer, 64))
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().expect("a request thread"), reference);
    }
    assert_eq!(counters.grammar_compiles.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_misses.load(Relaxed), 1);
    assert_eq!(counters.grammar_cache_hits.load(Relaxed), 7);
}

#[test]
fn the_cache_counters_are_rendered_for_metrics() {
    let c = Counters::default();
    c.grammar_cache_hits.store(3, Relaxed);
    c.grammar_cache_misses.store(1, Relaxed);
    c.grammar_compiles.store(1, Relaxed);
    c.grammar_cache_evictions.store(2, Relaxed);
    c.grammar_cache_entries.store(4, Relaxed);
    c.grammar_setup_ns.store(1_500_000_000, Relaxed);
    let mut out = String::new();
    c.render(&mut out);
    for line in [
        "rexl3_structured_grammar_cache_lookups_total{result=\"hit\"} 3",
        "rexl3_structured_grammar_cache_lookups_total{result=\"miss\"} 1",
        "rexl3_structured_grammar_compiles_total 1",
        "rexl3_structured_grammar_cache_evictions_total 2",
        "rexl3_structured_grammar_cache_entries 4",
        "rexl3_structured_grammar_setup_seconds_total 1.500000",
    ] {
        assert!(out.lines().any(|l| l == line), "missing {line:?} in:\n{out}");
    }
    assert!(out.contains("# TYPE rexl3_structured_grammar_cache_entries gauge"), "{out}");
}

// ---- HTTP section: the server on the CPU mock, with drafting and the prefix cache on. The local harness skips it (it needs the server's
// test helpers); the crate's CI runs all of it. ----

mod common;

use common::{chat_body, fixture_dir, http, start, Opts};
use gb_engine::mock::{ChainDrafter, MockOptions};
use gb_engine::{Drafter, Engine, EngineConfig, ServeEngine};
use gb_sched::{Admission, CostModel, ModelMemory};

const VOCAB: usize = 4096;

fn server() -> common::Server {
    let make = Arc::new(|| {
        // a step takes time, as a model's does: an engine that takes none is 64 messages ahead of the reply's reader before a busy machine
        // runs that reader, and the server then ends the reply (`flow::CAPACITY`)
        let mock = MockOptions { vocab: VOCAB, prefix_cache: 8, step_ms: 3, ..Default::default() };
        let mm = ModelMemory { weights_bytes: 0, kv_bytes_per_token: 1024, state_bytes_per_slot: 1 << 20, activation_reserve: 0 };
        let admission = Admission::new((1u64 << 20) * 1024 + 8 * (1 << 20), 0, mm, 8).unwrap();
        let engine = Engine::new(
            mock.build(VOCAB, 8),
            admission,
            EngineConfig { max_rows: 64, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (64, 2.0)]), drafting: true },
            Box::new(|| Box::new(ChainDrafter { vocab: VOCAB, corrupt_every: 3 }) as Box<dyn Drafter>),
        )
        .with_prefix_cache(gb_engine::PrefixConfig {
            policy: gb_engine::CutPolicy { min_cut: 64, tail: 8, ghost_min_gain: 256, min_gap: 0 },
            ghost_blocks: 1 << 12,
            ..Default::default()
        });
        Box::new(engine) as Box<dyn ServeEngine>
    });
    start(Opts { dir: Some(fixture_dir()), engine: Some(make), ..Default::default() })
}

/// A chat body asking for `schema` as `json_schema`, with a fixed seed so the mock's reply is reproducible.
fn ask_body(schema: &Value, seed: u64) -> Value {
    let mut b = chat_body(json!({
        "max_tokens": 96,
        "temperature": 0.0,
        "seed": seed,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    }));
    b["messages"] = json!([{"role": "user", "content": "answer as JSON"}]);
    b
}

/// One sample of `/metrics`: the value of the line that starts with `line` (include the trailing space), 0 when absent.
fn metric(port: u16, line: &str) -> u64 {
    let (status, text) = http(port, "GET", "/metrics", None);
    assert_eq!(status, 200, "{text}");
    text.lines().find_map(|l| l.strip_prefix(line)).map_or(0, |v| v.trim().parse().unwrap())
}

fn content(reply: &str) -> String {
    let v: Value = serde_json::from_str(reply).unwrap_or_else(|e| panic!("not JSON ({e}): {reply}"));
    v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
}

#[test]
fn repeated_json_schema_requests_hit_the_cache_and_reply_the_same_bytes() {
    let s = server();
    let schema = flag_schema("ok");
    let mut replies = Vec::new();
    for n in 0..5 {
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&ask_body(&schema, 7)));
        assert_eq!(status, 200, "request {n}: {text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{text}");
        replies.push(content(&text));
    }
    assert!(replies.iter().all(|r| r == &replies[0]), "{replies:?}");
    let obj: Value = serde_json::from_str(&replies[0]).unwrap();
    assert!(obj["ok"].is_boolean(), "{obj}");
    assert_eq!(metric(s.port, "rexl3_structured_grammar_compiles_total "), 1);
    assert_eq!(metric(s.port, "rexl3_structured_grammar_cache_lookups_total{result=\"miss\"} "), 1);
    assert_eq!(metric(s.port, "rexl3_structured_grammar_cache_lookups_total{result=\"hit\"} "), 4);
    assert_eq!(metric(s.port, "rexl3_structured_grammar_cache_entries "), 1);
}

#[test]
fn racing_http_requests_for_one_schema_compile_it_once_and_reply_the_same() {
    let s = server();
    let port = s.port;
    let schema = flag_schema("ok");
    let handles: Vec<_> = (0..6)
        .map(|_| {
            let body = ask_body(&schema, 9);
            std::thread::spawn(move || http(port, "POST", "/v1/chat/completions", Some(&body)))
        })
        .collect();
    let replies: Vec<String> = handles
        .into_iter()
        .map(|h| {
            let (status, text) = h.join().expect("a request thread");
            assert_eq!(status, 200, "{text}");
            content(&text)
        })
        .collect();
    assert!(replies.iter().all(|r| r == &replies[0]), "{replies:?}");
    assert_eq!(metric(port, "rexl3_structured_grammar_compiles_total "), 1);
    assert_eq!(metric(port, "rexl3_structured_grammar_cache_lookups_total{result=\"hit\"} "), 5);
}

#[test]
fn a_refused_schema_over_http_is_the_same_400_every_time_and_is_never_kept() {
    let s = server();
    let refused = json!({"type": "object", "properties": {"a": {"$ref": "https://example.com/a"}}});
    let mut messages = Vec::new();
    for _ in 0..3 {
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&ask_body(&refused, 1)));
        assert_eq!(status, 400, "{text}");
        let e: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(e["error"]["param"], "response_format", "{text}");
        messages.push(e["error"]["message"].as_str().unwrap().to_string());
    }
    assert!(messages.iter().all(|m| m == &messages[0]), "{messages:?}");
    assert_eq!(metric(s.port, "rexl3_structured_grammar_compiles_total "), 3);
    assert_eq!(metric(s.port, "rexl3_structured_grammar_cache_entries "), 0);
    let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&ask_body(&flag_schema("ok"), 1)));
    assert_eq!(status, 200, "{text}");
}
