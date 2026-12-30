//! Sampling penalties over HTTP on the CPU mock: accepted and applied on a runtime that reads full logits rows back, refused by field name
//! on one that does not, and counted in `/metrics`. Profile defaults for omitted fields: `tests/sampling_defaults_http.rs`.

mod common;

use common::{chat_body as chat, http, start, Opts};
use gb_engine::mock::MockOptions;
use serde_json::{json, Value};

fn server(full_rows: bool) -> common::Server {
    start(Opts { mock: MockOptions { vocab: 4096, no_full_rows: !full_rows, ..Default::default() }, ..Default::default() })
}

fn reply(port: u16, body: Value) -> (u16, Value) {
    let (st, b) = http(port, "POST", "/v1/chat/completions", Some(&body));
    (st, serde_json::from_str(&b).unwrap_or(Value::Null))
}

fn ids(v: &Value) -> Vec<u64> {
    v["choices"][0]["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()
}

fn body(extra: Value) -> Value {
    // sampled (keyed, so reproducible) and long enough that the mock's reply meets tokens it already produced,
    // but shorter than the 64 messages a reply may have waiting: the mock takes no time per token, so on a busy machine a longer reply can
    // fill that queue before it is read and end as a 503
    let mut b =
        chat(json!({"max_tokens": 48, "temperature": 1.0, "top_k": 64, "top_p": 1.0, "seed": 7, "return_token_ids": true,
        "messages": [{"role": "user", "content": "say it again and again"}]}));
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

#[test]
fn penalties_are_applied_and_counted_on_a_runtime_with_the_readback() {
    let s = server(true);
    let (_, metrics) = http(s.port, "GET", "/metrics", None);
    assert!(!metrics.contains("rexl3_penalty_rows_total"), "no penalised row yet: nothing is exported");
    let (st, plain) = reply(s.port, body(json!({})));
    assert_eq!(st, 200, "{plain}");
    let mut differs = false;
    for extra in [
        json!({"presence_penalty": 1.5}),
        json!({"frequency_penalty": 2.0, "repetition_penalty": 1.3}),
        json!({"logit_bias": {ids(&plain)[0].to_string(): -100}}),
        // values that raise tokens (every row read in full)
        json!({"presence_penalty": -1.5, "repetition_penalty": 0.8, "logit_bias": {"4000": 100}}),
    ] {
        let (st, v) = reply(s.port, body(extra.clone()));
        assert_eq!(st, 200, "{extra}: {v}");
        differs |= ids(&v) != ids(&plain);
        // the same request again is the same reply (keyed sampling, penalties a function of the tokens)
        assert_eq!(ids(&reply(s.port, body(extra.clone())).1), ids(&v), "{extra}");
    }
    assert!(differs, "no penalty changed the reply: the test would be vacuous");
    // an explicit neutral request is the unpenalised reply
    let (_, neutral) =
        reply(s.port, body(json!({"presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "logit_bias": {}})));
    assert_eq!(ids(&neutral), ids(&plain));
    // an id past the vocabulary is the engine's refusal: the message names the field
    let (st, v) = reply(s.port, body(json!({"logit_bias": {"4096": -1}})));
    assert_eq!(st, 400, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("logit_bias"), "{v}");
    let (_, metrics) = http(s.port, "GET", "/metrics", None);
    assert!(
        metrics.contains("rexl3_penalty_rows_total") && metrics.contains("rexl3_penalty_full_row_fallbacks_total"),
        "{metrics}"
    );
    // the plain completions endpoint takes them too
    let (st, b) = http(
        s.port,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt": "hello hello hello", "max_tokens": 8, "temperature": 0, "presence_penalty": 1.0})),
    );
    assert_eq!(st, 200, "{b}");
}

#[test]
fn a_runtime_without_the_readback_refuses_penalties_by_name_and_serves_neutral_ones() {
    let s = server(false);
    for (field, value) in
        [("presence_penalty", json!(1.5)), ("repetition_penalty", json!(1.05)), ("logit_bias", json!({"7": -5}))]
    {
        let (st, v) = reply(s.port, body(json!({ field: value })));
        assert_eq!(st, 400, "{field}: {v}");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(m.contains(field) && m.contains("not supported by this runtime"), "{m}");
    }
    let (st, v) = reply(s.port, body(json!({"presence_penalty": 0, "repetition_penalty": 1})));
    assert_eq!(st, 200, "{v}");
    // what is out of range is refused before any runtime sees it, with the field as `param`
    for (field, value) in [("presence_penalty", json!(-2.5)), ("repetition_penalty", json!(0)), ("logit_bias", json!({"7": 101}))]
    {
        let (st, v) = reply(s.port, body(json!({ field: value })));
        assert_eq!((st, v["error"]["param"].as_str()), (400, Some(field)), "{v}");
    }
}

#[test]
fn the_models_list_names_the_penalties_only_where_they_are_applied() {
    for (full_rows, want) in [(true, true), (false, false)] {
        let s = server(full_rows);
        let (st, b) = http(s.port, "GET", "/v1/models", None);
        assert_eq!(st, 200, "{b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        let fields: Vec<&str> = v["data"][0]["sampling"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        assert!(fields.contains(&"temperature") && fields.contains(&"top_k"), "{fields:?}");
        for f in ["presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias"] {
            assert_eq!(fields.contains(&f), want, "full_rows={full_rows}: {f} in {fields:?}");
        }
    }
}
