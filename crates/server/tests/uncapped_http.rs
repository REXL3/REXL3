//! `uncapped_top_k` over HTTP on the CPU mock: served and counted on a runtime that reads full logits rows back, refused by name on one
//! that does not (where it could change a token), listed in `/v1/models` only where served, and nothing changes for a request without it.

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
    // shorter than the 64 messages a reply may have waiting: the mock takes no time per token, so on a busy machine a longer reply can
    // fill that queue before it is read and end as a 503
    let mut b = chat(json!({"max_tokens": 48, "temperature": 1.0, "top_p": 1.0, "seed": 7, "return_token_ids": true,
        "messages": [{"role": "user", "content": "say it again and again"}]}));
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

#[test]
fn uncapped_is_served_and_counted_only_when_asked() {
    let s = server(true);
    let (_, plain) = reply(s.port, body(json!({"top_k": -1})));
    let (_, metrics) = http(s.port, "GET", "/metrics", None);
    assert!(!metrics.contains("rexl3_uncapped_rows_total"), "top_k -1 alone ran the uncapped sampler: {metrics}");
    // `top_k` -1 alone is the capped request, as before the field existed
    let (_, explicit_off) = reply(s.port, body(json!({"top_k": -1, "uncapped_top_k": false})));
    assert_eq!(ids(&explicit_off), ids(&plain));
    let (st, v) = reply(s.port, body(json!({"uncapped_top_k": true})));
    assert_eq!(st, 200, "{v}");
    // keyed: the same request is the same reply
    assert_eq!(ids(&reply(s.port, body(json!({"uncapped_top_k": true, "top_k": 0}))).1), ids(&v));
    let (_, metrics) = http(s.port, "GET", "/metrics", None);
    for m in ["rexl3_uncapped_rows_total", "rexl3_uncapped_full_row_reads_total", "rexl3_uncapped_widened_rows_total"] {
        assert!(metrics.contains(m), "{m}: {metrics}");
    }
    assert!(!metrics.contains("rexl3_penalty_rows_total"), "no penalised row ran: {metrics}");
    // a positive top_k beside it is refused by name
    let (st, v) = reply(s.port, body(json!({"uncapped_top_k": true, "top_k": 20})));
    assert_eq!((st, v["error"]["param"].as_str()), (400, Some("uncapped_top_k")), "{v}");
}

#[test]
fn a_runtime_without_the_readback_refuses_an_effective_flag_by_name() {
    let s = server(false);
    let (st, v) = reply(s.port, body(json!({"uncapped_top_k": true})));
    assert_eq!(st, 400, "{v}");
    let m = v["error"]["message"].as_str().unwrap();
    assert!(m.contains("uncapped_top_k") && m.contains("not supported by this runtime"), "{m}");
    // where it cannot change a token (greedy) it is served
    let (st, v) = reply(s.port, body(json!({"uncapped_top_k": true, "temperature": 0})));
    assert_eq!(st, 200, "{v}");
    for (full_rows, want) in [(true, true), (false, false)] {
        let s = server(full_rows);
        let (_, b) = http(s.port, "GET", "/v1/models", None);
        let v: Value = serde_json::from_str(&b).unwrap();
        let fields: Vec<&str> = v["data"][0]["sampling"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        assert_eq!(fields.contains(&"uncapped_top_k"), want, "full_rows={full_rows}: {fields:?}");
    }
}
