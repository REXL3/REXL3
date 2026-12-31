//! `tool_choice` `"required"` and a named function over HTTP, on the CPU mock with drafting and the prefix cache on: whatever the mock's
//! logits prefer, the reply is tool calls (never text) in the family's own syntax, the named function is the one called and is called once,
//! `parallel_tool_calls: false` gives one call, a drafted reply equals the serial one and a cached reply the uncached one, and every
//! unsupported form is a 400 that names `tool_choice`.

mod common;

use common::{chat_body, fixture_dir, http, start, Opts};
use gb_engine::mock::{ChainDrafter, MockOptions};
use gb_engine::{Drafter, Engine, EngineConfig, ServeEngine};
use gb_sched::{Admission, CostModel, ModelMemory};
use serde_json::{json, Value};
use std::sync::Arc;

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

/// Tools whose arguments are bounded (a boolean, an enum-free integer-free shape), so a random model finishes its call.
fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "set_flag", "description": "Set the flag.",
            "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]}}},
        {"type": "function", "function": {"name": "now", "description": "The time.", "parameters": {"type": "object", "properties": {}}}}
    ])
}

fn ask(port: u16, extra: Value) -> Value {
    let mut body = chat_body(json!({"max_tokens": 160, "tools": tools()}));
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let (status, text) = http(port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(status, 200, "{text}");
    serde_json::from_str(&text).unwrap()
}

fn calls(reply: &Value) -> Vec<(String, Value)> {
    reply["choices"][0]["message"]["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    let f = &c["function"];
                    (f["name"].as_str().unwrap().to_string(), serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap())
                })
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn a_forced_reply_is_tool_calls_and_drafted_equals_serial_and_cached_equals_cold() {
    let s = server();
    let mut n_calls = [0; 5];
    for (k, (choice, temperature)) in [
        (json!("required"), 0.0),
        (json!("required"), 0.8),
        (json!("required"), 1.0),
        (json!({"type": "function", "function": {"name": "set_flag"}}), 0.0),
        (json!({"type": "function", "function": {"name": "now"}}), 1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let base = json!({"tool_choice": choice, "temperature": temperature, "seed": 3 + k,
            "messages": [{"role": "user", "content": format!("{k}: do it")}]});
        let drafted = ask(s.port, base.clone());
        let ch = &drafted["choices"][0];
        // a reply that calls again until max_tokens is cut inside a call; the text it was cut in is not content
        assert!(ch["finish_reason"] == "tool_calls" || ch["finish_reason"] == "length", "{drafted}");
        assert!(ch["message"]["content"].is_null(), "text in a forced reply: {drafted}");
        let got = calls(&drafted);
        assert!(!got.is_empty(), "{drafted}");
        for (name, args) in &got {
            match name.as_str() {
                "set_flag" => assert!(args["on"].is_boolean() && args.as_object().unwrap().len() == 1, "{args}"),
                "now" => assert_eq!(args, &json!({})),
                other => panic!("called {other}"),
            }
            if let Some(want) = choice.pointer("/function/name") {
                assert_eq!(name, want.as_str().unwrap());
            }
        }
        // the mock may call again under `required`; a function called by name is called once
        if choice.is_object() {
            assert_eq!((got.len(), &ch["finish_reason"]), (1, &json!("tool_calls")), "case {k}: {drafted}");
            let mut parallel = base.clone();
            parallel["parallel_tool_calls"] = json!(true);
            assert_eq!(calls(&ask(s.port, parallel)), got, "case {k}: parallel_tool_calls true");
        }
        n_calls[k] = got.len();
        let mut serial = base.clone();
        serial["draft"] = json!(false);
        assert_eq!(calls(&ask(s.port, serial)), got, "case {k}: drafted != serial");
        let mut cold = base.clone();
        cold["prefix_cache"] = json!(false);
        assert_eq!(calls(&ask(s.port, cold)), got, "case {k}: cached != cold");
        let mut one = base.clone();
        one["parallel_tool_calls"] = json!(false);
        let one = ask(s.port, one);
        assert_eq!(one["choices"][0]["finish_reason"], "tool_calls", "{one}");
        assert!(one["choices"][0]["message"]["content"].is_null(), "{one}");
        assert_eq!(calls(&one).len(), 1, "case {k}: parallel_tool_calls false");
    }
    assert!(n_calls[..3].iter().any(|&n| n > 1), "calls of each case {n_calls:?}: nothing is shown about a second call");
}

#[test]
fn a_streamed_forced_reply_carries_its_calls_and_no_text() {
    // the line breaks before the first call and between two are not text of the reply
    let s = server();
    let tok = gb_server::tokenizer::Tok::from_dir(&fixture_dir()).unwrap();
    let mut separated = 0;
    for seed in 0..12 {
        let mut body = chat_body(json!({"max_tokens": 160, "tools": tools(), "tool_choice": "required", "temperature": 1.0,
            "seed": seed, "return_token_ids": true}));
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 200, "{text}");
        let whole: Value = serde_json::from_str(&text).unwrap();
        let ids: Vec<u32> = serde_json::from_value(whole["choices"][0]["token_ids"].clone()).unwrap();
        let written = tok.decode(&ids, true);
        separated += usize::from(written.starts_with([' ', '\n']) || written.contains("</tool_call>\n<tool_call>"));
        body["stream"] = json!(true);
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 200, "{text}");
        let (mut content, mut names) = (String::new(), Vec::new());
        for chunk in common::sse(&text) {
            let delta = &chunk["choices"][0]["delta"];
            content.push_str(delta["content"].as_str().unwrap_or_default());
            for c in delta["tool_calls"].as_array().into_iter().flatten() {
                names.extend(c["function"]["name"].as_str().map(String::from));
            }
        }
        assert_eq!(content, "", "seed {seed}: {written:?}");
        assert_eq!(names, calls(&whole).into_iter().map(|(n, _)| n).collect::<Vec<_>>(), "seed {seed}");
    }
    assert!(separated > 0, "no reply wrote a separator: this test shows nothing");
}

#[test]
fn a_model_whose_calls_have_no_grammar_refuses_both_forms_and_says_so() {
    let template = include_str!("fixtures/inkling2_chat_template.jinja");
    let format = gb_server::formats::inkling2::Inkling2Format::new(template).unwrap();
    let s = start(Opts { dir: Some(fixture_dir()), format: Some(Arc::new(format)), ..Default::default() });
    let (status, text) = http(s.port, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"][0]["tool_choice"], json!(["auto", "none"]));
    for choice in [json!("required"), json!({"type": "function", "function": {"name": "now"}})] {
        let body = chat_body(json!({"tools": tools(), "tool_choice": choice}));
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 400, "{text}");
        let e: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(e["error"]["param"], "tool_choice", "{text}");
        assert!(e["error"]["message"].as_str().unwrap().contains("tool-call syntax"), "{text}");
    }
}

#[test]
fn the_served_tool_choice_forms_are_advertised() {
    let s = server();
    let (status, text) = http(s.port, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["data"][0]["tool_choice"], json!(["auto", "none", "required", "function"]));
}

#[test]
fn unsupported_tool_choice_forms_are_refused_by_name() {
    let s = server();
    for (extra, want) in [
        (json!({"tool_choice": "any", "tools": tools()}), "not supported"),
        (json!({"tool_choice": {"type": "function", "function": {"name": "missing"}}, "tools": tools()}), "not in tools"),
        (json!({"tool_choice": "required"}), "non-empty tools"),
        (json!({"tool_choice": "required", "tools": tools(), "response_format": {"type": "json_object"}}), "forced tool_choice"),
    ] {
        let mut body = chat_body(json!({}));
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, text) = http(s.port, "POST", "/v1/chat/completions", Some(&body));
        assert_eq!(status, 400, "{extra}: {text}");
        let e: Value = serde_json::from_str(&text).unwrap();
        assert!(e["error"]["message"].as_str().unwrap().contains(want), "{text}");
        assert!(["tool_choice", "response_format"].contains(&e["error"]["param"].as_str().unwrap_or("")), "{text}");
    }
}
