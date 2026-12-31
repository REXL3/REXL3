//! `response_format` `json_object` and `json_schema` over HTTP, on the CPU mock with drafting and the prefix cache on: the reply is JSON the
//! schema accepts whatever the mock's logits prefer, a drafted reply equals the serial one (`"draft": false`), a cached reply equals the
//! uncached one (`"prefix_cache": false`), streaming gives the same text, and every unsupported form is a 400 that names `response_format`.

mod common;

use common::{chat_body, fixture_dir, http, start, Opts};
use gb_engine::mock::{ChainDrafter, MockOptions};
use gb_engine::{Drafter, Engine, EngineConfig, ServeEngine};
use gb_sched::{Admission, CostModel, ModelMemory};
use serde_json::{json, Value};
use std::sync::Arc;

const VOCAB: usize = 4096;

/// A server whose engine drafts (a chain drafter that is right most of the time) and keeps a prefix cache.
fn server() -> common::Server {
    server_with(true)
}

/// [`server`], whose mock reads full logits rows back only when `full_rows`.
fn server_with(full_rows: bool) -> common::Server {
    let make = Arc::new(move || {
        // a step takes time, as a model's does: an engine that takes none is 64 messages ahead of the reply's reader before a busy machine
        // runs that reader, and the server then ends the reply (`flow::CAPACITY`)
        let mock = MockOptions { vocab: VOCAB, prefix_cache: 8, no_full_rows: !full_rows, step_ms: 3, ..Default::default() };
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

fn schema() -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": true, "schema": {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "n": {"type": "integer", "minimum": 0, "maximum": 99},
            "tag": {"type": "string", "enum": ["red", "green", "blue"]}
        },
        "required": ["ok", "n", "tag"],
        "additionalProperties": false
    }}})
}

fn ask(port: u16, extra: Value) -> Value {
    let mut body = chat_body(json!({"max_tokens": 96, "response_format": schema()}));
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let (status, text) = http(port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

fn content(reply: &Value) -> String {
    reply["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
}

fn check_answer(text: &str) {
    let v: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("not JSON ({e}): {text:?}"));
    let o = v.as_object().unwrap_or_else(|| panic!("not an object: {text}"));
    assert_eq!(o.len(), 3, "{text}");
    assert!(o["ok"].is_boolean(), "{text}");
    assert!(o["n"].as_u64().is_some_and(|n| n <= 99), "{text}");
    assert!(["red", "green", "blue"].contains(&o["tag"].as_str().unwrap()), "{text}");
}

#[test]
fn a_json_schema_reply_is_valid_and_drafted_equals_serial_and_cached_equals_cold() {
    let s = server();
    for (k, temperature) in [0.0, 0.7, 1.0].into_iter().enumerate() {
        let base = json!({"temperature": temperature, "seed": 11 + k, "messages": [{"role": "user", "content": format!("{k}: give me the answer as JSON")}]});
        let drafted = ask(s.port, base.clone());
        assert_eq!(drafted["choices"][0]["finish_reason"], "stop", "{drafted}");
        check_answer(&content(&drafted));
        let mut serial = base.clone();
        serial["draft"] = json!(false);
        assert_eq!(content(&ask(s.port, serial)), content(&drafted), "temperature {temperature}: drafted != serial");
        let mut cold = base.clone();
        cold["prefix_cache"] = json!(false);
        assert_eq!(content(&ask(s.port, cold)), content(&drafted), "temperature {temperature}: cached != cold");
    }
    let (_, text) = http(s.port, "GET", "/metrics", None);
    let m = |name: &str| {
        let value = text.lines().find_map(|l| l.strip_prefix(name)).unwrap_or_else(|| panic!("no {name} in {text}"));
        value.trim().parse::<u64>().unwrap()
    };
    let (forced, filtered) =
        (m("rexl3_structured_tokens_total{kind=\"forced\"}"), m("rexl3_structured_tokens_total{kind=\"filtered\"}"));
    let full = m("rexl3_structured_full_rows_total ");
    assert!(forced > 0 && filtered >= full && full > 0, "{forced} forced, {filtered} filtered, {full} read in full");
    assert_eq!(m("rexl3_structured_tokens_total{kind=\"fallback\"}"), 0);
    assert_eq!(m("rexl3_structured_requests_total "), 9);
}

#[test]
fn the_served_response_formats_are_advertised() {
    let s = server();
    let (status, text) = http(s.port, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"][0]["response_format"], json!(["text", "json_object", "json_schema"]));
}

/// Which allowed token a reply takes is the model's choice among all of them, so a runtime that cannot read a whole row refuses a held reply
/// before it is queued, says so in `/v1/models`, and serves everything else.
#[test]
fn a_runtime_without_full_rows_refuses_a_held_reply_by_name() {
    let s = server_with(false);
    let (_, text) = http(s.port, "GET", "/v1/models", None);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((&v["data"][0]["response_format"], &v["data"][0]["tool_choice"]), (&json!(["text"]), &json!(["auto", "none"])));
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    for held in [
        json!({"response_format": schema()}),
        json!({"response_format": {"type": "json_object"}}),
        json!({"tools": tools, "tool_choice": "required"}),
    ] {
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&chat_body(held.clone())));
        assert_eq!(status, 400, "{held}: {text}");
        assert!(text.contains("response_format, a forced tool_choice") && text.contains("full logits row"), "{held}: {text}");
    }
    for free in [json!({"response_format": {"type": "text"}}), json!({"tools": tools})] {
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&chat_body(free.clone())));
        assert_eq!(status, 200, "{free}: {text}");
    }
}

#[test]
fn json_object_gives_an_object_and_streaming_gives_the_same_text() {
    let s = server();
    let mut body = chat_body(json!({"max_tokens": 64, "response_format": {"type": "json_object"}}));
    let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200, "{text}");
    let whole = content(&serde_json::from_str(&text).unwrap());
    // the separator the templates put after the reasoning close may come first
    assert!(whole.trim_start_matches([' ', '\n']).starts_with('{'), "{whole}");
    body["stream"] = json!(true);
    let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200);
    let streamed: String =
        common::sse(&text).iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect();
    assert_eq!(streamed, whole);
}

#[test]
fn unsupported_structured_forms_are_refused_by_name() {
    let s = server();
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    for (extra, path, want) in [
        (json!({"response_format": {"type": "regex"}}), "/v1/chat/completions", "not supported"),
        (
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"$ref": "https://example.com/a"}}}}}}),
            "/v1/chat/completions",
            "response_format",
        ),
        (json!({"response_format": {"type": "json_object"}, "tools": tools}), "/v1/chat/completions", "together with tools"),
        (json!({"response_format": {"type": "json_object"}}), "/v1/completions", "chat completions only"),
    ] {
        let mut body =
            if path == "/v1/completions" { common::completion_body(&[5, 6, 7], 8, false) } else { chat_body(json!({})) };
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, text) = http(s.port, "POST", path, Some(&body));
        assert_eq!(status, 400, "{extra}: {text}");
        let e: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(e["error"]["param"], "response_format", "{text}");
        assert!(e["error"]["message"].as_str().unwrap().contains(want), "{text}");
    }
    // tools with tool_choice none are no tools: the format applies
    let mut body =
        chat_body(json!({"max_tokens": 64, "response_format": {"type": "json_object"}, "tools": tools, "tool_choice": "none"}));
    body["messages"] = json!([{"role": "user", "content": "x"}]);
    let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200, "{text}");
}

/// The grammar engine's bytes of every token (`structured::GrammarEnv`, read from `tokenizer.json`) must be the bytes the server's own
/// decoder prints for it: otherwise a mask would allow text the reply does not show. Checked over pseudo-random runs of ordinary tokens
/// (runs whose bytes are not UTF-8 are decoded with replacements by both sides, so they are skipped), each after a fixed lead token so a
/// decoder that drops a leading space acts the same on both sides.
fn trie_bytes_equal_decoded_bytes(dir: &std::path::Path) -> usize {
    let tok = gb_server::tokenizer::Tok::from_dir(dir).unwrap();
    let t0 = std::time::Instant::now();
    let env = tok.grammar_env().unwrap();
    eprintln!("{}: grammar view of {} tokens built in {:.0} ms", dir.display(), tok.vocab, t0.elapsed().as_secs_f64() * 1e3);
    let ordinary: Vec<u32> = (0..tok.vocab as u32).filter(|&t| env.token_bytes(t).first().is_some_and(|&b| b != 0xFF)).collect();
    assert!(ordinary.len() > 200, "{}: only {} ordinary tokens", dir.display(), ordinary.len());
    let lead = tok.encode("x").unwrap()[0];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut checked = 0;
    for _ in 0..4000 {
        let n = 1 + (x % 6) as usize;
        let mut ids = vec![lead];
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ids.push(ordinary[(x % ordinary.len() as u64) as usize]);
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|&t| env.token_bytes(t)).collect();
        let Ok(want) = String::from_utf8(bytes) else { continue };
        assert_eq!(tok.decode(&ids, false), want, "{}: ids {ids:?}", dir.display());
        checked += 1;
    }
    checked
}

#[test]
fn grammar_token_bytes_equal_the_decoder_on_the_fixture_tokenizer() {
    let n = trie_bytes_equal_decoded_bytes(&fixture_dir());
    eprintln!("fixture: {n} runs equal");
    assert!(n > 300, "{n} runs checked");
}

#[test]
#[ignore = "needs real packs: REXL3_QWEN_DIR, REXL3_GLM_DIR, REXL3_NEMO_OMNI_DIR, REXL3_FLASH_NEXT_DIR, REXL3_MINICPM_DIR, REXL3_LING_DIR"]
fn grammar_token_bytes_equal_the_decoder_on_every_named_pack() {
    let mut ran = 0;
    for var in
        ["REXL3_QWEN_DIR", "REXL3_GLM_DIR", "REXL3_NEMO_OMNI_DIR", "REXL3_FLASH_NEXT_DIR", "REXL3_MINICPM_DIR", "REXL3_LING_DIR"]
    {
        let Some(dir) = std::env::var_os(var).map(std::path::PathBuf::from).filter(|d| d.join("tokenizer.json").exists()) else {
            eprintln!("{var}: not run");
            continue;
        };
        let n = trie_bytes_equal_decoded_bytes(&dir);
        eprintln!("{var}: {n} runs equal");
        ran += 1;
    }
    assert!(ran > 0, "no pack was named");
}

/// Thinking on with a reasoning budget: the reply starts in the reasoning block, which is free; the budget forces the close; the content
/// after it is held to the schema (the template's separator may come first). Drafted == serial and cached == cold across the hand-off.
#[test]
fn the_grammar_starts_at_the_reasoning_close_and_the_reply_stays_exact() {
    let s = server();
    for (k, budget) in [3usize, 9].into_iter().enumerate() {
        let base = json!({"reasoning_effort": "high", "max_reasoning_tokens": budget, "seed": 21 + k, "temperature": 0.6,
            "messages": [{"role": "user", "content": format!("{k}: think, then answer as JSON")}]});
        let drafted = ask(s.port, base.clone());
        let msg = &drafted["choices"][0]["message"];
        // the mock's thinking tokens are mostly ids past the fixture tokenizer (they print nothing): the count is the evidence
        assert!(msg["reasoning_content"].is_string(), "{drafted}");
        assert_eq!(drafted["usage"]["completion_tokens_details"]["reasoning_tokens"], budget + 1, "{drafted}");
        assert_eq!(drafted["choices"][0]["finish_reason"], "stop", "{drafted}");
        check_answer(content(&drafted).trim_start());
        for (flag, what) in [("draft", "drafted != serial"), ("prefix_cache", "cached != cold")] {
            let mut other = base.clone();
            other[flag] = json!(false);
            let o = ask(s.port, other);
            assert_eq!(o["choices"][0]["message"], drafted["choices"][0]["message"], "budget {budget}: {what}");
        }
    }
}

/// Sampling penalties together with a structured reply: the reply is still held to a JSON object, the penalties change it, and it is still the same
/// reply drafted or not and cached or not.
#[test]
fn penalties_with_a_json_object_keep_the_reply_valid_and_exact() {
    let s = server();
    let ask_obj = |extra: Value| -> Value {
        let mut body = chat_body(json!({"max_tokens": 96, "temperature": 1.0, "seed": 5, "return_token_ids": true,
            "response_format": {"type": "json_object"}}));
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 200, "{text}");
        serde_json::from_str(&text).unwrap()
    };
    // the grammar holds the reply to a JSON object (a reply cut by max_tokens is a prefix of one)
    let object = |reply: &Value| {
        let text = content(reply);
        assert!(text.trim_start_matches([' ', '\n']).starts_with('{'), "{text}");
        if reply["choices"][0]["finish_reason"] == "stop" {
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text:?}"));
            assert!(v.is_object(), "not an object: {text}");
        }
        text
    };
    let plain = ask_obj(json!({}));
    let plain_text = object(&plain);
    let ids: Vec<u64> = plain["choices"][0]["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    // push down a few of the tokens the plain reply chose, so the penalised reply must differ wherever the grammar leaves a choice
    let mut bias = serde_json::Map::new();
    for id in ids.iter().skip(1).take(6) {
        bias.insert(id.to_string(), json!(-100));
    }
    let mut changed = false;
    for pen in [
        json!({"presence_penalty": 1.5}),
        json!({"frequency_penalty": 2.0, "repetition_penalty": 1.4}),
        json!({"logit_bias": bias}),
    ] {
        let first = object(&ask_obj(pen.clone()));
        changed |= first != plain_text;
        let mut serial = pen.clone();
        serial["draft"] = json!(false);
        assert_eq!(object(&ask_obj(serial)), first, "{pen}: drafted != serial");
        let mut cold = pen.clone();
        cold["prefix_cache"] = json!(false);
        assert_eq!(object(&ask_obj(cold)), first, "{pen}: cached != cold");
    }
    assert!(changed, "no penalty changed the reply: the test would be vacuous");
}
